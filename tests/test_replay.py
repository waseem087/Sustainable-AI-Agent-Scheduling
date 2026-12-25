"""Regression tests for timing, data leakage, matching and integrity."""
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import run_ecotrust_10day_suite as suite
from test_ecotrust_dt import make_req, make_test_sites


def test_hidden_finish_times_cannot_change_heartbeat():
    def simulate(finish):
        sites = make_test_sites()
        sched = suite.EcoTrustScheduler(sites, suite.SchedulerConfig(polled_telemetry_mode=True))
        sched.sync_telemetry(0)
        sites["zurich"].slot_free_at_s = [finish] * 4
        sched.sync_telemetry(60)
        return sched.twin.predict_site("zurich", sites["zurich"], 60), sched.twin.polled_wait("zurich")
    assert simulate(70) == simulate(170)


def test_error_changes_estimates_only():
    arrivals = [12, 0, 14, 15]
    exact, noisy = [suite.generate_day_workload(arrivals, 40, 0, "borg_congested", x)
                    for x in (0, 0.60)]
    assert exact != noisy
    assert exact == [replace(r, estimated_service_time_s=r.service_time_s) for r in noisy]


def test_privacy_mix_preserves_load():
    public, restricted = [suite.generate_day_workload([15, 4], 40, 0, "borg_congested",
                          dc_weights_override=weights) for weights in ((1,0,0,0), (0,0,0,1))]
    for a, b in zip(public, restricted, strict=True):
        assert a.service_time_s == b.service_time_s
        assert a.src_region == b.src_region
        assert a.data_class != b.data_class


def test_milp_refreshes_within_window():
    sites = make_test_sites()
    sites["madrid"].drought_restricted = True
    def refresh(now):
        sites["zurich"].drought_restricted = now >= 30
    batch = [make_req("start"), replace(make_req("end"), arrival_s=35)]
    for width in (60, 600):
        model = suite.ConstrainedMILPOracle(sites)
        first, second = model.schedule_batch(batch, 0, window_s=width, refresh=refresh)
        assert first.selected_site == "zurich"
        assert second.selected_site is None
        assert model.windows[0]["status"] == "optimal"


def test_no_silent_first_site_fallback():
    model = suite.ConstrainedMILPOracle(make_test_sites())
    timeout = SimpleNamespace(x=None, status=1, message="time limit")
    with patch("ecotrust_dt.milp_oracle.milp", return_value=timeout):
        with pytest.raises(RuntimeError, match="No complete MILP"):
            model.schedule_batch([make_req()], 0)


def test_persisted_tail_requires_an_external_reference(tmp_path):
    path = tmp_path / "audit.jsonl"
    sched = suite.EcoTrustScheduler(make_test_sites(), suite.SchedulerConfig(
        audit_jsonl_path=path, audit_flush_mode="buffered"))
    for i in range(3):
        sched.schedule_request(make_req(str(i)), i)
    sched.close()
    reference = sched.audit.entries[-1].record_hash
    verified = suite.HashChainedAuditLog.from_jsonl(path)
    assert verified.verify_chain(reference, 3)[0]
    verified.entries.pop()
    assert verified.verify_chain()[0]
    assert not verified.verify_chain(expected_count=3)[0]
    assert not verified.verify_chain(expected_head=reference)[0]
    assert not verified.verify_chain(reference, 3)[0]


def test_different_valid_logs_require_a_trusted_digest(tmp_path):
    def create_log(name, last_site):
        path = tmp_path / name
        log = suite.HashChainedAuditLog(hmac_key=b"test-key", jsonl_path=path, flush_mode="buffered")
        for i, site in enumerate(["zurich", last_site]):
            log.append(request_id=str(i), step=i, data_class="public",
                       feasible_sites=["zurich", "madrid"], rejected_count=0,
                       selected_site=site, slo_met=True, policy_violation=False,
                       predicted_carbon=1.0, actual_carbon=1.0, predicted_water=0.1, actual_water=0.1)
        log.close()
        return suite.HashChainedAuditLog.from_jsonl(path)

    original = create_log("first.jsonl", "zurich")
    other = create_log("second.jsonl", "madrid")
    assert original.entries[0] == other.entries[0]
    assert original.verify_chain(expected_count=2)[0]
    assert other.verify_chain(expected_count=2)[0]
    head = original.entries[-1].record_hash
    assert original.verify_chain(expected_head=head, expected_count=2)[0]
    assert not other.verify_chain(expected_head=head, expected_count=2)[0]


def test_delay_persists_across_minute_boundary():
    day = suite.ReplayDay(0, {}, {}, {"madrid": [False, True, False]}, True)
    day.events["madrid"] = [59.98, 100]
    assert day.restricted("madrid-cloud", 60.01)
    assert not day.restricted("madrid-cloud", 60.01 - 0.05)
    assert not day.restricted("madrid-cloud", 100)


def test_quote_only_changes_client_latency_for_attested_jobs():
    def simulate(delay):
        cfg = suite.SchedulerConfig(quote_rtt_s=delay)
        sched = suite.EcoTrustScheduler(make_test_sites(), cfg)
        private = sched.schedule_request(make_req("private"), 0)
        public = sched.schedule_request(replace(make_req("public"), data_class=suite.DataClass.PUBLIC,
                                                  requires_attestation=False), 1)
        return private.total_latency_s, public.total_latency_s
    base = simulate(0)
    lag = simulate(0.1)
    assert lag[0] == pytest.approx(base[0] + 0.1)
    assert lag[1] == base[1]


def test_recheck_blocks_reservation_after_policy_change():
    def simulate(recheck):
        sites = make_test_sites()
        scheduler = suite.EcoTrustScheduler(sites, suite.SchedulerConfig(enable_audit=True))
        req = make_req("change")
        scheduler.sync_telemetry(0)

        def commit(sid):
            sites[sid].drought_restricted = True
            reasons = suite.HardPolicyFilter.check_governance(req, sites[sid])
            return 0.1, reasons if recheck else []

        decision = scheduler.schedule_request(req, 0, commit_check=commit)
        assert scheduler.audit.verify_chain(expected_count=1)[0]
        return decision, sites

    unchecked, sites = simulate(False)
    assert unchecked.policy_violation
    assert unchecked.total_latency_s == pytest.approx(
        unchecked.service_time_s + sites[unchecked.selected_site].spec.base_latency_s[make_req("change").src_region] + 0.1)
    guarded, sites = simulate(True)
    assert guarded.selected_site is None and not guarded.policy_violation
    assert all(not any(site.slot_free_at_s) for site in sites.values())


def test_arrival_lookup_keeps_midpoint_accounting():
    ci = {sid: [100.0, 160.0] + [160.0] * 1438 for sid in suite.CLOUD_MAP}
    wi = {sid: [4.0, 10.0] + [10.0] * 1438 for sid in suite.CLOUD_MAP}
    drought = {region: [False] * 1440 for region in suite.CLOUD_MAP.values()}
    day = suite.ReplayDay(0, ci, wi, drought, True)
    req = replace(make_req("test"), arrival_step=0, arrival_s=30.0, service_time_s=10.0)
    def run(instant):
        _, decisions = suite.run_online(
            day, [req], "borg_congested", "A3_queue_only", 40, arrival_lookup=instant)
        return decisions[0]
    poll, arrival = run(False), run(True)
    assert poll.predicted_carbon == pytest.approx(req.energy_kwh * 100)
    assert arrival.predicted_carbon == pytest.approx(req.energy_kwh * 130)
    assert arrival.predicted_water == pytest.approx(req.energy_kwh * 7)
    assert arrival.actual_carbon == pytest.approx(req.energy_kwh * 135)
    assert arrival.actual_water == pytest.approx(req.energy_kwh * 7.5)
    assert arrival.predicted_queue_wait_s == poll.predicted_queue_wait_s


def test_four_forecast_combinations():
    outputs = {}
    for arm in ("A3_no_midpoint", "A3_midpoint_only", "A3_queue_only", "A3_ecotrust_dt"):
        sites = make_test_sites()
        sched = suite.EcoTrustScheduler(sites, suite.SchedulerConfig(arm=arm))
        st = sites["zurich"]
        for i in range(4):
            st.carbon_intensity = 100 + i * 20
            if i == 3:
                for _ in range(20):
                    st.reserve_slot(180, 30)
            sched.sync_telemetry(i * 60)
        pred = sched.twin.predict_site("zurich", st, 180, est_service_s=60)
        outputs[arm] = (pred["carbon_intensity"] != 160, pred["queue_wait_s"] > 0.5)
    assert outputs == {"A3_no_midpoint": (False, False), "A3_midpoint_only": (True, False),
                       "A3_queue_only": (False, True), "A3_ecotrust_dt": (True, True)}


def test_azure_causal_estimator_no_future_leakage():
    import run_sensitivity as sens

    arrivals = [0.0, 10.0, 50.0, 100.0, 200.0]
    services = [5.0, 5.0, 5.0, 5.0, 5.0]
    gen_a = [300, 300, 100, 100, 100]
    gen_b = [300, 300, 9999, 9999, 9999]
    est_a = sens.causal_output_token_estimates(arrivals, services, gen_a, bootstrap_tokens=128.0, lag_s=60.0)
    est_b = sens.causal_output_token_estimates(arrivals, services, gen_b, bootstrap_tokens=128.0, lag_s=60.0)
    # First 4 arrivals (0, 10, 50, 100 s) cannot depend on request 2 (ready at 50+5+60=115 s) or later.
    assert est_a[:4] == est_b[:4]
    # First two arrivals see bootstrap 128 before request 0 completes + 60s lag (65 s).
    assert est_a[0] == 128.0 and est_a[1] == 128.0 and est_a[2] == 128.0
    # Arrival at 100 s sees requests 0 and 1 (ready at 65 s and 75 s) -> mean 300.
    assert est_a[3] == pytest.approx(300.0)
    # Arrival at 200 s sees request 2 as well, so gen_b diverges strictly after ready_time.
    assert est_b[4] > est_a[4]
