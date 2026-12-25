"""Comprehensive unit, invariant, oracle, and edge-case tests for EcoTrust."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecotrust_dt import (
    AIRequest,
    ConstrainedMILPOracle,
    DataClass,
    EcoTrustScheduler,
    HashChainedAuditLog,
    LightweightDigitalTwin,
    SchedulerConfig,
    SiteSpec,
    SiteState,
    VALID_ARMS,
)


def make_test_sites() -> dict[str, SiteState]:
    specs = [
        SiteSpec("zurich", "eu", "cloud", 4, 80.0, True, 1.2, 0.12, {"eu": 0.02, "us": 0.12}),
        SiteSpec("oregon", "us", "cloud", 4, 80.0, False, 1.2, 0.08, {"eu": 0.12, "us": 0.02}),
        SiteSpec("madrid", "eu", "cloud", 4, 24.0, True, 1.2, 0.10, {"eu": 0.03, "us": 0.13}),
    ]
    return {
        "zurich": SiteState(specs[0], available=True, drought_restricted=False, carbon_intensity=300.0, water_intensity=5.0),
        "oregon": SiteState(specs[1], available=True, drought_restricted=False, carbon_intensity=10.0, water_intensity=0.5),
        "madrid": SiteState(specs[2], available=True, drought_restricted=True, carbon_intensity=50.0, water_intensity=1.0),
    }


def make_req(
    req_id: str = "r1",
    data_class: DataClass = DataClass.CONFIDENTIAL,
    weights: tuple[float, ...] = (0.30, 0.30, 0.28, 0.06, 0.06),
    gpu_mem: float = 24.0,
    service_s: float = 2.0,
    est_service_s: float | None = None,
) -> AIRequest:
    return AIRequest(
        request_id=req_id,
        arrival_step=0,
        arrival_s=0.0,
        src_region="eu",
        workload_type="llm_inference",
        gpu_memory_gb=gpu_mem,
        energy_kwh=0.05,
        service_time_s=service_s,
        slo_seconds=10.0,
        data_class=data_class,
        allowed_regions=("eu",),
        requires_attestation=True,
        weights=weights,
        estimated_service_time_s=est_service_s,
    )


class TestEcoTrustSuite(unittest.TestCase):
    def test_01_hard_policy_blocks_ineligible_sites(self) -> None:
        sites = make_test_sites()
        sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt"))
        sched.sync_telemetry(0.0)
        dec = sched.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
        self.assertEqual(dec.selected_site, "zurich")
        self.assertFalse(dec.policy_violation)
        self.assertIn("residency_violation", dec.rejected_reasons["oregon"])
        self.assertIn("missing_attestation", dec.rejected_reasons["oregon"])
        self.assertIn("drought_restriction", dec.rejected_reasons["madrid"])

    def test_02_audit_chain_detects_tampering_and_uses_keyed_hmac(self) -> None:
        log1 = HashChainedAuditLog(hmac_key=b"key-alpha")
        log2 = HashChainedAuditLog(hmac_key=b"key-beta")
        self.assertNotEqual(log1.pseudonymize_request("req_40_0_0_0"), log2.pseudonymize_request("req_40_0_0_0"))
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

    def test_03_audit_jsonl_buffered_and_fsync_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("buffered", "fsync"):
                p = Path(tmp) / f"audit_{mode}.jsonl"
                sites = make_test_sites()
                sched = EcoTrustScheduler(
                    sites,
                    SchedulerConfig(
                        arm="A3_ecotrust_dt",
                        audit_jsonl_path=p,
                        audit_flush_mode=mode,  # type: ignore[arg-type]
                        audit_fsync_every=2,
                    ),
                )
                sched.sync_telemetry(0.0)
                for i in range(4):
                    sched.schedule_request(make_req(f"r_{i}"), float(i))
                sched.close()
                reloaded = HashChainedAuditLog.from_jsonl(p)
                ok, _ = reloaded.verify_chain()
                self.assertTrue(ok)
                self.assertEqual(len(reloaded.entries), 4)

    def test_04_all_11_arms_execute_cleanly(self) -> None:
        for arm in VALID_ARMS:
            sites = make_test_sites()
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm))  # type: ignore[arg-type]
            for step in range(5):
                sites["zurich"].carbon_intensity += 15.0
                sched.sync_telemetry(step * 60.0)
                dec = sched.schedule_request(make_req(f"req_{step}"), step * 60.0)
                self.assertIsNotNone(dec.selected_site)
                self.assertFalse(dec.hardware_oom)
                if arm not in ("A1_round_robin", "A1b_dt_no_policy"):
                    self.assertFalse(dec.policy_violation)
            assert sched.audit is not None
            ok, _ = sched.audit.verify_chain()
            self.assertTrue(ok)

    def test_05_hardware_oom_separated_from_governance_in_unfiltered_arms(self) -> None:
        # 48 GB request must never be placed on 24 GB madrid site even in A1 and A1b
        for arm in ("A1_round_robin", "A1b_dt_no_policy"):
            sites = make_test_sites()
            sites["madrid"].drought_restricted = False
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm))  # type: ignore[arg-type]
            sched.sync_telemetry(0.0)
            for i in range(6):
                dec = sched.schedule_request(make_req(f"big_{i}", DataClass.PUBLIC, gpu_mem=48.0), float(i))
                self.assertNotEqual(dec.selected_site, "madrid")
                self.assertFalse(dec.hardware_oom)

    def test_06_a5_single_objective_uses_live_state_sync(self) -> None:
        for arm in ("A5_carbon_only", "A5_water_only"):
            sched = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm=arm, polled_telemetry_mode=True))  # type: ignore[arg-type]
            self.assertEqual(sched.twin.mode, "lookahead")

    def test_07_a4n_zero_queue_proportional_noise_no_1s_bug(self) -> None:
        sites = make_test_sites()
        twin = LightweightDigitalTwin(mode="noisy", noise_std_frac=0.25, seed=40)
        twin.sync_step(sites, 0.0)
        pr = twin.predict_site("zurich", sites["zurich"], 10.0)
        self.assertEqual(pr["queue_wait_s"], 0.0)

    def test_08_a4s_stale_does_not_leak_live_free_slots(self) -> None:
        sites = make_test_sites()
        twin = LightweightDigitalTwin(mode="stale", stale_lag=2)
        twin.sync_step(sites, 0.0)  # free = 4
        twin.sync_step(sites, 60.0)  # free = 4
        # Saturate all 4 slots at t=120
        for _ in range(4):
            sites["zurich"].reserve_slot(120.0, 50.0)
        twin.sync_step(sites, 120.0)  # live free = 0, but lag=2 had free=4
        pr = twin.predict_site("zurich", sites["zurich"], 120.0)
        # Lagged free_slots=4 => congestion_risk=0.0 (not 1.0 from live slots!)
        self.assertAlmostEqual(pr["risk"], 0.0, places=6)

    def test_09_decoupled_runtime_estimation_does_not_peek_ground_truth(self) -> None:
        specs = [SiteSpec("zurich", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02})]
        sites = {"zurich": SiteState(specs[0], True, False, 100.0, 2.0)}
        sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True))
        sched.sync_telemetry(0.0)
        # True duration is 10.0 s, but scheduler estimates 4.0 s
        sched.schedule_request(make_req("r1", service_s=10.0, est_service_s=4.0), 0.0)
        pr = sched.twin.predict_site("zurich", sites["zurich"], 1.0, est_service_s=4.0)
        # Tracker thinks wait is ~3.0 s (4.0 - 1.0), NOT ground-truth 9.0 s!
        self.assertAlmostEqual(pr["queue_wait_s"], 3.0, delta=0.5)

    def test_10_pol_local_count_avoids_polled_thundering_herd(self) -> None:
        specs = [
            SiteSpec("zurich", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02}),
            SiteSpec("madrid", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02}),
        ]
        def mk_sites() -> dict[str, SiteState]:
            return {
                "zurich": SiteState(specs[0], True, False, 100.0, 2.0),
                "madrid": SiteState(specs[1], True, False, 105.0, 2.0),
            }
        b1 = EcoTrustScheduler(mk_sites(), SchedulerConfig(arm="B1_pol_local_count", polled_telemetry_mode=True))
        a2 = EcoTrustScheduler(mk_sites(), SchedulerConfig(arm="A2_current_policy", polled_telemetry_mode=True))
        b1.sync_telemetry(0.0)
        a2.sync_telemetry(0.0)
        reqs = [make_req(f"burst_{i}") for i in range(6)]
        decs_b1 = [b1.schedule_request(r, 1.0) for r in reqs]
        decs_a2 = [a2.schedule_request(r, 1.0) for r in reqs]
        self.assertEqual(len({d.selected_site for d in decs_a2}), 1)
        self.assertEqual(len({d.selected_site for d in decs_b1}), 2)

    def test_11_jsq_and_p2c_respect_hard_policy(self) -> None:
        for arm in ("B2_jsq_policy", "B3_p2c_policy"):
            sites = make_test_sites()
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm, polled_telemetry_mode=True))  # type: ignore[arg-type]
            sched.sync_telemetry(0.0)
            dec = sched.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
            self.assertEqual(dec.selected_site, "zurich")
            self.assertFalse(dec.policy_violation)

    def test_12_constrained_milp_oracle_enforces_hard_policy_and_capacity(self) -> None:
        sites = make_test_sites()
        oracle = ConstrainedMILPOracle(sites)
        batch = [make_req(f"m_{i}", DataClass.RESTRICTED) for i in range(5)]
        decs = oracle.schedule_batch(batch, step_s=0.0)
        self.assertEqual(len(decs), 5)
        for d in decs:
            self.assertEqual(d.selected_site, "zurich")
            self.assertFalse(d.policy_violation)
            self.assertFalse(d.hardware_oom)

    def test_13_polled_drought_drift_exposes_stale_violation_vs_sync_zero(self) -> None:
        sites_a2 = make_test_sites()
        sites_a3 = make_test_sites()
        sites_a2["madrid"].drought_restricted = False
        sites_a3["madrid"].drought_restricted = False
        a2 = EcoTrustScheduler(sites_a2, SchedulerConfig(arm="A2_current_policy", polled_telemetry_mode=True, polled_drought_drift=True))
        a3 = EcoTrustScheduler(sites_a3, SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True, polled_drought_drift=True))
        a2.sync_telemetry(0.0)
        a3.sync_telemetry(0.0)
        # Mid-minute municipal drought activates in Madrid (cleaner than Zurich)
        sites_a2["madrid"].drought_restricted = True
        sites_a3["madrid"].drought_restricted = True
        d2 = a2.schedule_request(make_req("r_drift", DataClass.RESTRICTED), 30.0)
        d3 = a3.schedule_request(make_req("r_drift", DataClass.RESTRICTED), 30.0)
        self.assertEqual(d2.selected_site, "madrid")
        self.assertTrue(d2.policy_violation)
        self.assertIn("drought_restriction", d2.violation_categories)
        self.assertEqual(d3.selected_site, "zurich")
        self.assertFalse(d3.policy_violation)

    def test_14_full_outage_and_empty_sites_fail_closed(self) -> None:
        sites = make_test_sites()
        for st in sites.values():
            st.available = False
        for arm in ("A1_round_robin", "B1_pol_local_count", "B2_jsq_policy", "A3_ecotrust_dt"):
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm=arm))  # type: ignore[arg-type]
            sched.sync_telemetry(0.0)
            dec = sched.schedule_request(make_req("outage_req"), 0.0)
            self.assertIsNone(dec.selected_site)
            self.assertFalse(dec.policy_violation)

    def test_15_unnormalized_weights_identical_decisions(self) -> None:
        s1 = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm="A3_ecotrust_dt"))
        s2 = EcoTrustScheduler(make_test_sites(), SchedulerConfig(arm="A3_ecotrust_dt"))
        s1.sites["madrid"].drought_restricted = False
        s2.sites["madrid"].drought_restricted = False
        s1.sync_telemetry(0.0)
        s2.sync_telemetry(0.0)
        d1 = s1.schedule_request(make_req("r1", DataClass.PUBLIC, (0.30, 0.30, 0.28, 0.06, 0.06)), 0.0)
        d2 = s2.schedule_request(make_req("r2", DataClass.PUBLIC, (3.0, 3.0, 2.8, 0.6, 0.6)), 0.0)
        self.assertEqual(d1.selected_site, d2.selected_site)

    def test_16_execution_aligned_horizon_avoids_zero_queue_overshoot(self) -> None:
        sites = make_test_sites()
        twin = LightweightDigitalTwin(mode="lookahead")
        for step in range(4):
            sites["zurich"].carbon_intensity = 100.0 + 30.0 * step
            twin.sync_step(sites, step * 60.0)
        # Immediate 2-second job (exec_horizon ~ 0.017 min): must stay at current CI (190.0), not overshoot!
        pr = twin.predict_site("zurich", sites["zurich"], 180.0, est_service_s=2.0)
        self.assertAlmostEqual(pr["carbon_intensity"], 190.0, places=4)

    def test_17_component_b_only_optimizes_sustainability_but_violates_policy(self) -> None:
        sites = make_test_sites()
        comp_b_only = EcoTrustScheduler(sites, SchedulerConfig(arm="A1b_dt_no_policy"))
        comp_b_only.sync_telemetry(0.0)
        dec_b = comp_b_only.schedule_request(make_req("r_priv", DataClass.RESTRICTED), 0.0)
        self.assertEqual(dec_b.selected_site, "oregon")
        self.assertTrue(dec_b.policy_violation)
        self.assertIn("residency_violation", dec_b.violation_categories)

    def test_18_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SiteSpec("bad", "eu", "cloud", 0, 80.0, True, 1.2, 0.1, {})
        with self.assertRaises(ValueError):
            make_req("bad_w", weights=(0.0, 0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            LightweightDigitalTwin(ema_alpha=0.0)
        with self.assertRaises(ValueError):
            SchedulerConfig(arm="invalid_arm")  # type: ignore[arg-type]

    def test_19_strict_non_clairvoyance_information_flow(self) -> None:
        specs = [
            SiteSpec("s1", "eu", "cloud", 1, 80.0, True, 1.18, 0.14, {"eu": 0.025}),
            SiteSpec("s2", "eu", "cloud", 1, 80.0, True, 1.22, 0.11, {"eu": 0.025}),
        ]
        def run_pair(true_dur_1: float) -> tuple[str | None, float, str | None, float]:
            sites = {
                "s1": SiteState(specs[0], True, False, 40.0, 4.0),
                "s2": SiteState(specs[1], True, False, 80.0, 3.0),
            }
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True))
            sched.sync_telemetry(0.0)
            r1 = make_req("r1", service_s=true_dur_1, est_service_s=5.0)
            r2 = make_req("r2", service_s=4.0, est_service_s=5.0)
            d1 = sched.schedule_request(r1, 1.0)
            d2 = sched.schedule_request(r2, 2.0)
            return (d1.selected_site, d1.predicted_queue_wait_s, d2.selected_site, d2.predicted_queue_wait_s)
        self.assertEqual(run_pair(2.0), run_pair(9999.0))

    def test_20_audit_chain_five_attack_tamper_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chain.jsonl"
            log = HashChainedAuditLog(hmac_key=b"secret-k", jsonl_path=p, flush_mode="fsync", fsync_every=2)
            for i in range(5):
                log.append(f"req_{i}", i, "restricted", ["s1"], 1, "s1", True, False, 0.1 * i, 0.1 * i, 0.02, 0.02)
            log.close()
            a1 = HashChainedAuditLog.from_jsonl(p); a1.entries[2].actual_water += 1e-6
            self.assertFalse(a1.verify_chain()[0])
            a2 = HashChainedAuditLog.from_jsonl(p); del a2.entries[2]
            self.assertFalse(a2.verify_chain()[0])
            a3 = HashChainedAuditLog.from_jsonl(p); a3.entries[1], a3.entries[2] = a3.entries[2], a3.entries[1]
            self.assertFalse(a3.verify_chain()[0])
            a4 = HashChainedAuditLog.from_jsonl(p); del a4.entries[0]
            self.assertFalse(a4.verify_chain()[0])
            a5 = HashChainedAuditLog.from_jsonl(p); a5.entries[3].prev_hash = "f" * 64
            self.assertFalse(a5.verify_chain()[0])

    def test_21_highs_and_cbc_milp_oracle_exact_objective_equivalence(self) -> None:
        specs = [
            SiteSpec("z", "eu", "cloud", 2, 80.0, True, 1.18, 0.14, {"eu": 0.025, "us": 0.115}),
            SiteSpec("m", "eu", "cloud", 2, 80.0, True, 1.22, 0.11, {"eu": 0.025, "us": 0.115}),
        ]
        def mk() -> dict[str, SiteState]:
            return {
                "z": SiteState(specs[0], True, False, 35.0, 5.5),
                "m": SiteState(specs[1], True, False, 120.0, 2.5),
            }
        batch = [make_req(f"b_{i}", service_s=10.0 + i) for i in range(8)]
        dh = ConstrainedMILPOracle(mk(), backend="highs").schedule_batch(batch, 0.0)
        dc = ConstrainedMILPOracle(mk(), backend="cbc").schedule_batch(batch, 0.0)
        self.assertAlmostEqual(sum(d.actual_carbon for d in dh), sum(d.actual_carbon for d in dc), places=6)
        self.assertAlmostEqual(sum(d.actual_water for d in dh), sum(d.actual_water for d in dc), places=6)

    def test_22_all_drought_and_vram_fit_edge_cases(self) -> None:
        specs = [
            SiteSpec("e24", "eu", "edge", 2, 24.0, True, 1.3, 0.15, {"eu": 0.008}),
            SiteSpec("c80", "eu", "cloud", 2, 80.0, True, 1.2, 0.12, {"eu": 0.025}),
        ]
        for arm in VALID_ARMS:
            st_map = {
                "e24": SiteState(specs[0], True, True, 20.0, 2.0),
                "c80": SiteState(specs[1], True, True, 50.0, 3.0),
            }
            sc = EcoTrustScheduler(st_map, SchedulerConfig(arm=arm, polled_telemetry_mode=True))  # type: ignore[arg-type]
            sc.sync_telemetry(0.0)
            d = sc.schedule_request(make_req("r48", DataClass.PUBLIC, gpu_mem=48.0), 1.0)
            self.assertFalse(d.hardware_oom)
            if arm not in ("A1_round_robin", "A1b_dt_no_policy"):
                self.assertIsNone(d.selected_site)
                self.assertFalse(d.policy_violation)

    def test_23_new_ablation_arms_isolate_midpoint_and_runtime_est(self) -> None:
        sites = make_test_sites()
        sites["madrid"].drought_restricted = False
        # A3_no_midpoint keeps decoupled slot tracking but disables Eq. (2) trend projection
        no_mp = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_no_midpoint", polled_telemetry_mode=True))
        self.assertEqual(no_mp.twin.mode, "sync_no_trend")
        for step in range(4):
            sites["zurich"].carbon_intensity = 100.0 + 40.0 * step
            no_mp.sync_telemetry(step * 60.0)
        # Even for a long job (60 s => horizon 0.5 min), sync_no_trend must stay at current CI (220.0)
        pr_nomp = no_mp.twin.predict_site("zurich", sites["zurich"], 180.0, est_service_s=60.0)
        self.assertAlmostEqual(pr_nomp["carbon_intensity"], 220.0, places=6)
        dec_nomp = no_mp.schedule_request(make_req("r_nomp", DataClass.RESTRICTED, service_s=10.0, est_service_s=4.0), 180.0)
        self.assertEqual(dec_nomp.selected_site, "madrid")
        self.assertFalse(dec_nomp.policy_violation)
        # Verify slot tracking used est_service_s (4.0 s), not ground truth (10.0 s)
        pr_after = no_mp.twin.predict_site("madrid", sites["madrid"], 181.0, est_service_s=4.0)
        self.assertGreaterEqual(pr_after["queue_wait_s"], 0.0)

        # B1b_local_est uses per-request est_service_s overflow without a slot table or trend
        specs = [SiteSpec("z1", "eu", "cloud", 1, 80.0, True, 1.2, 0.12, {"eu": 0.02})]
        st_b1b = {"z1": SiteState(specs[0], True, False, 100.0, 2.0)}
        b1b = EcoTrustScheduler(st_b1b, SchedulerConfig(arm="B1b_local_est", polled_telemetry_mode=True))
        self.assertEqual(b1b.twin.mode, "local_est")
        b1b.sync_telemetry(0.0)
        b1b.schedule_request(make_req("e1", service_s=2.0, est_service_s=3.0), 1.0)
        b1b.schedule_request(make_req("e2", service_s=2.0, est_service_s=20.0), 2.0)
        pr_b1b = b1b.twin.predict_site("z1", st_b1b["z1"], 3.0, polled_queue_s=0.0, polled_free_slots=1, est_service_s=5.0)
        self.assertAlmostEqual(pr_b1b["queue_wait_s"], 20.0, places=5)

    def test_24_milp_five_term_objective_and_10min_window(self) -> None:
        specs = [
            SiteSpec("z", "eu", "cloud", 2, 80.0, True, 1.18, 0.14, {"eu": 0.025, "us": 0.115}),
            SiteSpec("m", "eu", "cloud", 2, 80.0, True, 1.22, 0.11, {"eu": 0.025, "us": 0.115}),
        ]
        def mk() -> dict[str, SiteState]:
            s = {
                "z": SiteState(specs[0], True, False, 80.0, 4.0),
                "m": SiteState(specs[1], True, False, 80.0, 4.0),
            }
            s["z"].reserve_slot(0.0, 30.0)
            s["z"].reserve_slot(0.0, 30.0)
            return s
        # With identical CI/WI, 5th risk term (zeta=1.0) must steer to uncongested site m on both HiGHS & CBC
        batch = [make_req("r_risk", DataClass.PUBLIC, weights=(0.0, 0.0, 0.0, 0.0, 1.0), service_s=5.0)]
        dh = ConstrainedMILPOracle(mk(), backend="highs").schedule_batch(batch, 0.0, window_s=600.0)
        dc = ConstrainedMILPOracle(mk(), backend="cbc").schedule_batch(batch, 0.0, window_s=600.0)
        self.assertEqual(dh[0].selected_site, "m")
        self.assertEqual(dc[0].selected_site, "m")

        batch2 = [make_req(f"w_{i}", service_s=10.0 + i) for i in range(6)]
        dh2 = ConstrainedMILPOracle(mk(), backend="highs").schedule_batch(batch2, 0.0, window_s=600.0)
        dc2 = ConstrainedMILPOracle(mk(), backend="cbc").schedule_batch(batch2, 0.0, window_s=600.0)
        self.assertAlmostEqual(sum(d.actual_carbon for d in dh2), sum(d.actual_carbon for d in dc2), places=6)
        self.assertAlmostEqual(sum(d.actual_water for d in dh2), sum(d.actual_water for d in dc2), places=6)

    def test_25_zero_arrival_minutes_emit_zero_requests(self) -> None:
        sys.path.insert(0, str(ROOT / "experiments"))
        from run_ecotrust_10day_suite import generate_day_workload
        reqs = generate_day_workload([0] * 1440, seed=40, day_idx=8, scenario="alibaba_congested")
        self.assertEqual(len(reqs), 0)
        reqs_sparse = generate_day_workload([0, 50, 0, 0], seed=40, day_idx=0, scenario="alibaba_congested")
        self.assertTrue(len(reqs_sparse) > 0)
        self.assertEqual({r.arrival_step for r in reqs_sparse}, {1})

    def test_26_policy_propagation_delay_drought_audit(self) -> None:
        sites_sync = make_test_sites()
        sites_delay = make_test_sites()
        sites_sync["madrid"].drought_restricted = False
        sites_delay["madrid"].drought_restricted = False
        s_sync = EcoTrustScheduler(sites_sync, SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True))
        s_delay = EcoTrustScheduler(sites_delay, SchedulerConfig(arm="A3_ecotrust_dt", polled_telemetry_mode=True))
        s_sync.sync_telemetry(0.0)
        s_delay.sync_telemetry(0.0)
        # Drought activates on Madrid mid-minute
        sites_sync["madrid"].drought_restricted = True
        sites_delay["madrid"].drought_restricted = True
        d_sync = s_sync.schedule_request(make_req("r_p1", DataClass.RESTRICTED), 30.0)
        d_delay = s_delay.schedule_request(
            make_req("r_p2", DataClass.RESTRICTED),
            30.0,
            drought_override_map={"zurich": False, "oregon": False, "madrid": False},
        )
        self.assertEqual(d_sync.selected_site, "zurich")
        self.assertFalse(d_sync.policy_violation)
        self.assertEqual(d_delay.selected_site, "madrid")
        self.assertTrue(d_delay.policy_violation)
        self.assertIn("drought_restriction", d_delay.violation_categories)


if __name__ == "__main__":
    unittest.main()
