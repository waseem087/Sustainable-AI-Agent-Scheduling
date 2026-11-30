"""Unit, invariant, and edge-case tests for EcoTrust-DT."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecotrust_dt import (
    AIRequest,
    DataClass,
    EcoTrustScheduler,
    HashChainedAuditLog,
    LightweightDigitalTwin,
    SchedulerConfig,
    SiteSpec,
    SiteState,
)


def make_test_sites() -> dict[str, SiteState]:
    specs = [
        SiteSpec("zurich", "eu", "cloud", 4, 80.0, True, 1.2, 0.12, {"eu": 0.02, "us": 0.12}),
        SiteSpec("oregon", "us", "cloud", 4, 80.0, False, 1.2, 0.08, {"eu": 0.12, "us": 0.02}),
        SiteSpec("madrid", "eu", "cloud", 4, 40.0, True, 1.2, 0.10, {"eu": 0.03, "us": 0.13}),
    ]
    return {
        "zurich": SiteState(specs[0], available=True, drought_restricted=False, carbon_intensity=300.0, water_intensity=5.0),
        "oregon": SiteState(specs[1], available=True, drought_restricted=False, carbon_intensity=10.0, water_intensity=0.5),
        "madrid": SiteState(specs[2], available=True, drought_restricted=True, carbon_intensity=50.0, water_intensity=1.0),
    }


def make_req(
    req_id: str = "r1",
    data_class: DataClass = DataClass.CONFIDENTIAL,
    weights: tuple[float, float, float, float, float, float] = (0.35, 0.35, 0.10, 0.05, 0.10, 0.05),
) -> AIRequest:
    return AIRequest(
        request_id=req_id,
        arrival_step=0,
        arrival_s=0.0,
        src_region="eu",
        workload_type="llm_inference",
        gpu_memory_gb=24.0,
        energy_kwh=0.05,
        service_time_s=2.0,
        slo_seconds=10.0,
        data_class=data_class,
        allowed_regions=("eu",),
        requires_attestation=True,
        weights=weights,
    )


class TestEcoTrustDT(unittest.TestCase):
    def test_hard_policy_invariant_blocks_cheapest_ineligible_site(self) -> None:
        sites = make_test_sites()
        sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt"))
        sched.sync_telemetry(0.0)
        dec = sched.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
        self.assertEqual(dec.selected_site, "zurich")
        self.assertFalse(dec.policy_violation)
        self.assertIn("residency_violation", dec.rejected_reasons["oregon"])
        self.assertIn("missing_attestation", dec.rejected_reasons["oregon"])
        self.assertIn("drought_restriction", dec.rejected_reasons["madrid"])

    def test_audit_chain_detects_tampering(self) -> None:
        sites = make_test_sites()
        sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt"))
        sched.sync_telemetry(0.0)
        sched.schedule_request(make_req("r1"), 0.0)
        sched.schedule_request(make_req("r2"), 1.0)
        assert sched.audit is not None
        ok, _ = sched.audit.verify_chain()
        self.assertTrue(ok)
        sched.audit.entries[0].actual_carbon += 1.0
        ok_after, msg = sched.audit.verify_chain()
        self.assertFalse(ok_after)
        self.assertIn("Tampered", msg)

    def test_audit_jsonl_persistence_and_mutation_immunity(self) -> None:
        log = HashChainedAuditLog()
        ext_sites = ["zurich", "madrid"]
        log.append("req_a", 0, "confidential", ext_sites, 1, "zurich", True, False, 1.0, 1.1, 0.2, 0.2)
        # Mutating caller list after append must NOT corrupt audit verification
        ext_sites.append("oregon")
        ok, _ = log.verify_chain()
        self.assertTrue(ok)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "audit.jsonl"
            log.to_jsonl(p)
            reloaded = HashChainedAuditLog.from_jsonl(p)
            ok_rel, _ = reloaded.verify_chain()
            self.assertTrue(ok_rel)
            self.assertEqual(len(reloaded.entries), 1)

    def test_all_arms_execute_cleanly(self) -> None:
        arms = [
            "A1_round_robin",
            "A2_current_policy",
            "A3_ecotrust_dt",
            "A4_stale_dt",
            "A4_noisy_dt",
            "A5_carbon_only",
            "A5_water_only",
        ]
        for arm in arms:
            sites = make_test_sites()
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm))  # type: ignore[arg-type]
            for step in range(5):
                if arm != "A1_round_robin":
                    sites["zurich"].carbon_intensity += 15.0
                sched.sync_telemetry(step * 60.0)
                dec = sched.schedule_request(make_req(f"req_{step}"), step * 60.0)
                self.assertIsNotNone(dec.selected_site)
                if arm != "A1_round_robin":
                    self.assertFalse(dec.policy_violation)
            assert sched.audit is not None
            ok, _ = sched.audit.verify_chain()
            self.assertTrue(ok)

    def test_polled_telemetry_twin_tracks_inflight_queue(self) -> None:
        specs = [
            SiteSpec("zurich", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02}),
            SiteSpec("madrid", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02}),
        ]
        def mk_sites() -> dict[str, SiteState]:
            return {
                "zurich": SiteState(specs[0], True, False, 100.0, 2.0),
                "madrid": SiteState(specs[1], True, False, 105.0, 2.0),
            }
        a2 = EcoTrustScheduler(mk_sites(), SchedulerConfig(arm="A2_current_policy", polled_telemetry_mode=True))
        a3 = EcoTrustScheduler(mk_sites(), SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True))
        a2.sync_telemetry(0.0)
        a3.sync_telemetry(0.0)
        reqs = [make_req(f"burst_{i}") for i in range(6)]
        decs_a2 = [a2.schedule_request(r, 1.0) for r in reqs]
        decs_a3 = [a3.schedule_request(r, 1.0) for r in reqs]
        self.assertEqual(len({d.selected_site for d in decs_a2}), 1)
        self.assertEqual(len({d.selected_site for d in decs_a3}), 2)
        self.assertLess(max(d.total_latency_s for d in decs_a3), max(d.total_latency_s for d in decs_a2))
        self.assertGreater(sum(d.slo_met for d in decs_a3), sum(d.slo_met for d in decs_a2))

    def test_full_outage_and_empty_sites_fail_closed(self) -> None:
        sites = make_test_sites()
        for st in sites.values():
            st.available = False
        for arm in ("A1_round_robin", "A2_current_policy", "A3_ecotrust_dt"):
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm))  # type: ignore[arg-type]
            sched.sync_telemetry(0.0)
            dec = sched.schedule_request(make_req("outage_req"), 0.0)
            self.assertIsNone(dec.selected_site)
            self.assertFalse(dec.policy_violation)
            assert sched.audit is not None
            ok, _ = sched.audit.verify_chain()
            self.assertTrue(ok)

        empty_sched = EcoTrustScheduler({}, SchedulerConfig(arm="A3_ecotrust_dt"))
        empty_sched.sync_telemetry(0.0)
        dec_empty = empty_sched.schedule_request(make_req("empty_req"), 0.0)
        self.assertIsNone(dec_empty.selected_site)

    def test_unnormalized_weights_produce_identical_decisions(self) -> None:
        s1 = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm="A3_ecotrust_dt"))
        s2 = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm="A3_ecotrust_dt"))
        s1.sites["madrid"].drought_restricted = False
        s2.sites["madrid"].drought_restricted = False
        s1.sync_telemetry(0.0)
        s2.sync_telemetry(0.0)
        d1 = s1.schedule_request(make_req("r_norm", DataClass.PUBLIC, (0.35, 0.35, 0.10, 0.05, 0.10, 0.05)), 0.0)
        d2 = s2.schedule_request(make_req("r_scaled", DataClass.PUBLIC, (3.5, 3.5, 1.0, 0.5, 1.0, 0.5)), 0.0)
        self.assertEqual(d1.selected_site, d2.selected_site)

    def test_outage_site_reports_maximum_risk(self) -> None:
        sites = make_test_sites()
        twin = LightweightDigitalTwin(mode="lookahead")
        twin.sync_step(sites, 0.0)
        sites["zurich"].available = False
        pr = twin.predict_site("zurich", sites["zurich"], 60.0)
        self.assertEqual(pr["risk"], 1.0)

    def test_component_b_only_optimizes_sustainability_but_violates_policy(self) -> None:
        sites = make_test_sites()
        comp_b_only = EcoTrustScheduler(sites, SchedulerConfig(arm="A1b_dt_no_policy"))
        comp_b_only.sync_telemetry(0.0)
        dec_b = comp_b_only.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
        # Oregon has lowest carbon (10) & water (0.5) so Component B alone selects it despite EU residency/TEE requirement
        self.assertEqual(dec_b.selected_site, "oregon")
        self.assertTrue(dec_b.policy_violation)

        full_ab = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm="A3_ecotrust_dt"))
        full_ab.sync_telemetry(0.0)
        dec_ab = full_ab.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
        self.assertEqual(dec_ab.selected_site, "zurich")
        self.assertFalse(dec_ab.policy_violation)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SiteSpec("bad", "eu", "cloud", 0, 80.0, True, 1.2, 0.1, {})
        with self.assertRaises(ValueError):
            SiteSpec("bad", "eu", "cloud", 2, 80.0, True, 0.9, 0.1, {})
        with self.assertRaises(ValueError):
            make_req("bad_w", weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            LightweightDigitalTwin(ema_alpha=0.0)
        with self.assertRaises(ValueError):
            SchedulerConfig(arm="invalid_arm")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
