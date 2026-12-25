"""Stress policy commitment around real replay transitions with isolated synthetic requests."""
from dataclasses import replace

import numpy as np
import pandas as pd

import run_ecotrust_10day_suite as suite

# A zero-delay control, propagation alone, quote alone and both delays together.
SETTINGS = [(0, 0)] + [(p, q) for d in (10, 50, 100) for p, q in ((d, 0), (0, d), (d, d))]
OFFSETS_MS = range(-145, 150, 10)


def probe(day, request, propagation_ms, quote_ms, recheck):
    """Each probe starts with empty queues and advances to quote completion before reserving."""
    now = request.arrival_s
    sites = day.sites()
    day.refresh(sites, now)
    scheduler = suite.EcoTrustScheduler(sites, suite.SchedulerConfig(enable_audit=True))
    scheduler.sync_telemetry(now)
    visible = {sid: day.restricted(sid, now - propagation_ms / 1000) for sid in sites}
    candidate = None

    def commit(site):
        nonlocal candidate
        candidate = site
        when = now + quote_ms / 1000
        day.refresh(sites, when)
        fresh = sites[site]
        reasons = (suite.HardPolicyFilter.check_governance(request, fresh) +
                   suite.HardPolicyFilter.check_hardware_fit(request, fresh))
        return when, reasons if recheck else []

    decision = scheduler.schedule_request(request, now, env_lookup=day.lookup,
                                          drought_override_map=visible, commit_check=commit)
    scheduler.close()
    if not scheduler.audit.verify_chain(expected_count=1)[0]:
        raise ValueError("Invalid probe log")
    selected = decision.selected_site
    if selected is None and any(any(st.slot_free_at_s) for st in sites.values()):
        raise ValueError("Rejected request reserved a slot")
    expected = selected is not None and day.restricted(selected, now + quote_ms / 1000)
    if decision.policy_violation != expected or decision.hardware_oom:
        raise ValueError("Commit-time policy check disagrees with event clock")
    return dict(candidate=candidate, selected=selected, blocked=candidate is not None and selected is None,
                violation=expected, latency_s=decision.total_latency_s)


def natural_exposure(day, requests):
    """Count arrivals with at least one stale regional flag, before site selection."""
    arrivals = np.array([req.arrival_s for req in requests])
    for ms in (0, 10, 50, 100, 1000, 60000):
        different = np.zeros(len(arrivals), dtype=bool)
        onset = different.copy()
        for region, events in day.events.items():
            initial = day.drought[region][0]
            current = np.searchsorted(events, arrivals, side="right") % 2 != initial
            delayed = np.searchsorted(events, arrivals - ms / 1000, side="right") % 2 != initial
            different |= current != delayed
            onset |= current & ~delayed
        yield dict(day=day.day, delay_ms=ms, arrivals=len(arrivals),
                   differing=int(different.sum()), newly_restricted=int(onset.sum()))


def run(jobs):
    rows, exposure = [], []
    for scenario, index, seed, arrivals, *env in jobs:
        if scenario != "borg_congested" or seed != 40:
            continue
        day = suite.ReplayDay(index, *env, True)
        requests = suite.generate_day_workload(arrivals, seed, index, scenario)
        exposure.extend(natural_exposure(day, requests))
        # Mumbai has no attestation-capable site. Use the two regions with eligible TEEs.
        for region, source in (("madrid", "eu"), ("oregon", "us")):
            eligible = [r for r in requests if r.src_region == source and
                        r.data_class == suite.DataClass.CONFIDENTIAL]
            for event in day.events[region]:
                if not day.restricted(region + "-cloud", event):
                    continue
                template = min(eligible, key=lambda r: abs(r.arrival_s - event))
                for offset in OFFSETS_MS:
                    now = event + offset / 1000
                    req = replace(template, arrival_s=now, arrival_step=int(now // 60))
                    for propagation, quote in SETTINGS:
                        for recheck in (False, True):
                            row = probe(day, req, propagation, quote, recheck)
                            rows.append(dict(day=index, region=region, event_s=event, offset_ms=offset,
                                             template_id=template.request_id, propagation_ms=propagation,
                                             quote_ms=quote, recheck=recheck, **row))
    frame = pd.DataFrame(rows)
    frame.to_csv(suite.OUT_DIR / "transition_probes.csv", index=False)
    pd.DataFrame(exposure).to_csv(suite.OUT_DIR / "policy_exposure.csv", index=False)
    print(frame.groupby(["propagation_ms", "quote_ms", "recheck"]).agg(
        attempts=("offset_ms", "size"), admitted=("selected", "count"),
        blocked=("blocked", "sum"), violations=("violation", "sum")))


if __name__ == "__main__":
    run(suite.inputs()[0])
