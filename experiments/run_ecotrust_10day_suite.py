"""Causal EcoTrust replay and offline MILP benchmarks."""
from __future__ import annotations

from bisect import bisect_right
from itertools import groupby
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WW_DIR = ROOT / "baseline" / "waterwise"
OUT_DIR = ROOT / "results" / "ecotrust_v2"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(WW_DIR))

import utils as ww_utils  # noqa: E402
from ecotrust_dt import (  # noqa: E402
    AIRequest, HashChainedAuditLog, HardPolicyFilter,
    ConstrainedMILPOracle,
    DataClass,
    EcoTrustScheduler,
    SchedulerConfig,
    SiteSpec,
    SiteState,
)

CLOUD_REGIONS = ["zurich", "madrid", "oregon", "milan", "mumbai"]
CLOUD_MAP = {
    "zurich-cloud": "zurich",
    "madrid-cloud": "madrid",
    "milan-cloud": "milan",
    "oregon-cloud": "oregon",
    "mumbai-cloud": "mumbai",
    "zurich-edge": "zurich",
    "oregon-edge": "oregon",
    "mumbai-edge": "mumbai",
}

ONLINE_ARMS = [
    "A1_round_robin",
    "A1b_dt_no_policy",
    "B1_pol_local_count",
    "B1b_local_est",
    "B2_jsq_policy",
    "B3_p2c_policy",
    "A2_current_policy",
    "A3_no_midpoint",
    "A3_midpoint_only",
    "A3_queue_only",
    "A3_ecotrust_dt",
    "A4_stale_dt",
    "A4_noisy_dt",
    "A5_carbon_only",
    "A5_water_only",
]

ScenarioName = Literal["borg_moderate", "borg_congested", "alibaba_congested"]


def _interp_to_minutes(vals: list[float], step_factor: int, total_steps: int) -> list[float]:
    xs_anchors = np.arange(len(vals), dtype=float) * step_factor
    xs_target = np.arange(total_steps, dtype=float)
    return np.interp(xs_target, xs_anchors, np.array(vals, dtype=float)).tolist()


def load_10day_env_and_drought(total_steps: int = 14400) -> Tuple[
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[bool]],
    dict[str, float],
]:
    """Load 10 full days (14,400 min) of interpolated CI, WI, and WRI-Aqueduct/Meteologix drought flags.

    Drought grounding: regions with WRI Aqueduct WSF >= 0.40 (Madrid 0.4325, Oregon 0.5790,
    Mumbai 0.6649) trigger an active drought restriction whenever Meteologix wet-bulb temperature
    exceeds that region's 90th-percentile 10-day value. Low-stress watersheds (Zurich 0.065,
    Milan 0.2981) do not trigger municipal drought caps.
    """
    wsf = ww_utils.get_wsf(CLOUD_REGIONS)
    ci_m: dict[str, list[float]] = {}
    wi_m: dict[str, list[float]] = {}
    drought_m: dict[str, list[bool]] = {}
    wb_p90: dict[str, float] = {}

    for reg in CLOUD_REGIONS:
        ci_raw = [float(x.strip()) for x in (WW_DIR / "data" / "ci" / f"{reg}.txt").read_text().splitlines() if x.strip()]
        ew_raw = [float(x.strip()) for x in (WW_DIR / "data" / "ewif" / f"{reg}.txt").read_text().splitlines() if x.strip()]
        wb_raw = [float(x.strip()) for x in (WW_DIR / "data" / "wet_bulb" / f"{reg}.txt").read_text().splitlines() if x.strip()]

        s = 3.0
        factor = s / (s - 1.0)
        wue_raw = []
        for c_temp in wb_raw:
            tw = (c_temp * 9.0 / 5.0) + 32.0
            wue_raw.append(factor * (6e-5 * tw**3 - 0.01 * tw**2 + 0.61 * tw - 10.4))

        ci_series = _interp_to_minutes(ci_raw, 60, total_steps)
        ew_series = _interp_to_minutes(ew_raw, 60, total_steps)
        wb_factor = 180 if reg == "mumbai" else 60
        wue_series = _interp_to_minutes(wue_raw, wb_factor, total_steps)
        wb_series = _interp_to_minutes(wb_raw, wb_factor, total_steps)

        for sid, region in CLOUD_MAP.items():
            if region != reg:
                continue
            pue = SITE_PUE[sid]
            ci_m[sid] = [c * pue for c in ci_series]
            wi_m[sid] = [(wue + pue * ew) * (1 + wsf[reg])
                         for wue, ew in zip(wue_series, ew_series)]

        p90 = float(np.percentile(wb_series, 90.0))
        wb_p90[reg] = round(p90, 2)
        if wsf[reg] >= 0.40:
            drought_m[reg] = [wb_series[i] >= p90 for i in range(total_steps)]
        else:
            drought_m[reg] = [False] * total_steps

    return ci_m, wi_m, drought_m, wb_p90


def load_10day_arrivals(trace_name: str, total_steps: int = 14400) -> list[int]:
    trace_dir = WW_DIR / f"{trace_name}_trace"
    files = sorted(
        [f for f in trace_dir.iterdir() if f.suffix == ".csv"],
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0),
    )
    totals = np.zeros(total_steps, dtype=int)
    for fp in files:
        col = pd.read_csv(fp, header=None).iloc[:total_steps, 0].to_numpy(dtype=int)
        totals[: len(col)] += col
    return totals.tolist()


def _site_env(
    site_id: str,
    region: str,
    ci_day: dict[str, list[float]],
    wi_day: dict[str, list[float]],
    drought_day: dict[str, list[bool]],
    step: int,
    day_idx: int,
) -> Tuple[float, float, bool, bool, float]:
    sc = max(0, min(1439, step))
    cname = CLOUD_MAP[site_id]
    c_val = float(ci_day[site_id][sc])
    w_val = float(wi_day[site_id][sc])
    drought = bool(drought_day[cname][sc])
    # Scheduled maintenance / transient regional outage window rotating across days
    outage_start = 660 + (day_idx % 4) * 60
    avail = not (site_id == "oregon-cloud" and outage_start <= sc < outage_start + 60)
    # Peak EU tariff window (15:00-18:20)
    p_mult = 1.5 if (region == "eu" and 900 <= sc < 1100) else 1.0
    return c_val, w_val, avail, drought, p_mult * SITE_PUE[site_id]


def site_specs(congested: bool) -> dict[str, SiteSpec]:
    rtts = {
        "eu": {"eu": 0.025, "us": 0.115, "apac": 0.160},
        "us": {"eu": 0.115, "us": 0.025, "apac": 0.175},
        "apac": {"eu": 0.160, "us": 0.175, "apac": 0.025},
    }
    caps = (
        {
            "zurich-cloud": 4,
            "madrid-cloud": 3,
            "milan-cloud": 3,
            "oregon-cloud": 4,
            "mumbai-cloud": 3,
            "zurich-edge": 2,
            "oregon-edge": 2,
            "mumbai-edge": 2,
        }
        if congested
        else {
            "zurich-cloud": 14,
            "madrid-cloud": 12,
            "milan-cloud": 12,
            "oregon-cloud": 16,
            "mumbai-cloud": 12,
            "zurich-edge": 4,
            "oregon-edge": 4,
            "mumbai-edge": 4,
        }
    )
    # Published confidential-GPU availability: Zurich/Madrid/Oregon attested; Milan/Mumbai non-attested
    specs = [
        SiteSpec("zurich-cloud", "eu", "cloud", caps["zurich-cloud"], 80.0, True, 1.18, 0.14, rtts["eu"]),
        SiteSpec("madrid-cloud", "eu", "cloud", caps["madrid-cloud"], 80.0, True, 1.22, 0.11, rtts["eu"]),
        SiteSpec("milan-cloud", "eu", "cloud", caps["milan-cloud"], 48.0, False, 1.24, 0.12, rtts["eu"]),
        SiteSpec("oregon-cloud", "us", "cloud", caps["oregon-cloud"], 80.0, True, 1.15, 0.09, rtts["us"]),
        SiteSpec("mumbai-cloud", "apac", "cloud", caps["mumbai-cloud"], 48.0, False, 1.28, 0.08, rtts["apac"]),
        SiteSpec("zurich-edge", "eu", "edge", caps["zurich-edge"], 24.0, True, 1.32, 0.16, {"eu": 0.008, "us": 0.120, "apac": 0.165}),
        SiteSpec("oregon-edge", "us", "edge", caps["oregon-edge"], 24.0, True, 1.30, 0.11, {"eu": 0.120, "us": 0.008, "apac": 0.180}),
        SiteSpec("mumbai-edge", "apac", "edge", caps["mumbai-edge"], 24.0, False, 1.35, 0.10, {"eu": 0.165, "us": 0.180, "apac": 0.008}),
    ]
    return {spec.site_id: spec for spec in specs}


SITE_PUE = {sid: spec.pue for sid, spec in site_specs(True).items()}


def build_sites(
    ci_day: dict[str, list[float]],
    wi_day: dict[str, list[float]],
    drought_day: dict[str, list[bool]],
    day_idx: int,
    congested: bool,
) -> Dict[str, SiteState]:
    specs = site_specs(congested).values()
    states: Dict[str, SiteState] = {}
    for sp in specs:
        c_v, w_v, av, dr, pm = _site_env(sp.site_id, sp.region, ci_day, wi_day, drought_day, 0, day_idx)
        states[sp.site_id] = SiteState(sp, av, dr, c_v, w_v, pm)
    return states


def generate_day_workload(
    arrivals_day: list[int],
    seed: int,
    day_idx: int,
    scenario: ScenarioName,
    duration_noise_std: float = 0.25,
    weight_override: Tuple[float, float, float, float, float] | None = None,
    fixed_arrival_scale: float | None = None,
    dc_weights_override: Tuple[float, float, float, float] | None = None,
) -> list[AIRequest]:
    rng = random.Random(seed * 100 + day_idx)
    noise = random.Random(100000 + seed * 100 + day_idx)
    privacy = random.Random(200000 + seed * 100 + day_idx)
    reqs: list[AIRequest] = []
    data_classes = [DataClass.PUBLIC, DataClass.INTERNAL, DataClass.CONFIDENTIAL, DataClass.RESTRICTED]
    dc_weights = list(dc_weights_override) if dc_weights_override is not None else [0.35, 0.30, 0.25, 0.10]
    src_regions = ["eu", "us", "apac"]
    src_weights = [0.45, 0.35, 0.20]

    congested = scenario in ("borg_congested", "alibaba_congested")
    # Match Alibaba daily request scale to Borg congested (~12k-16k/day)
    if scenario == "alibaba_congested":
        mean_raw = max(1.0, float(np.mean(arrivals_day)))
        scale = fixed_arrival_scale if fixed_arrival_scale is not None else min(0.42, 10.2 / mean_raw)
    else:
        scale = 0.75

    req_idx = 0
    for step, raw_n in enumerate(arrivals_day):
        if raw_n <= 0:
            continue
        n = max(1, int(round(raw_n * scale)))
        if scenario == "borg_congested" and ((300 <= step < 450) or (900 <= step < 1050)):
            n = int(round(n * 2.0))
        for k in range(n):
            dc = privacy.choices(data_classes, weights=dc_weights, k=1)[0]
            attestation_draw = privacy.random()
            src = rng.choices(src_regions, weights=src_weights, k=1)[0]
            if dc in (DataClass.CONFIDENTIAL, DataClass.RESTRICTED):
                allowed = (src,)
                attest = True
            elif dc == DataClass.INTERNAL:
                allowed = (src, "eu") if src != "eu" else ("eu", "us")
                attest = attestation_draw < 0.4
            else:
                allowed = ("eu", "us", "apac")
                attest = False

            is_batch = rng.random() < 0.25
            if is_batch:
                wtype = "agent_batch_rag"
                gpu_mem = rng.choice([24.0, 48.0])
                svc_s = rng.uniform(22.0, 60.0) if congested else rng.uniform(12.0, 35.0)
                slo_s = rng.uniform(75.0, 140.0) if congested else rng.uniform(60.0, 120.0)
                energy_kwh = svc_s * (0.00032 if gpu_mem == 48.0 else 0.00022)
                w = weight_override if weight_override is not None else (0.36, 0.36, 0.14, 0.08, 0.06)
            else:
                wtype = "llm_inference"
                gpu_mem = rng.choice([16.0, 24.0])
                svc_s = rng.uniform(3.5, 11.5) if congested else rng.uniform(1.8, 7.5)
                slo_s = rng.uniform(14.0, 30.0) if congested else rng.uniform(10.0, 25.0)
                energy_kwh = svc_s * 0.00024
                w = weight_override if weight_override is not None else (0.30, 0.30, 0.28, 0.06, 0.06)

            # Realistic imperfect runtime estimate (unknown LLM output length at arrival!)
            if duration_noise_std > 0.0:
                mult = max(0.30, min(2.40, 1.0 + noise.gauss(0.0, duration_noise_std)))
                est_svc = svc_s * mult
            else:
                est_svc = svc_s

            arrival_s = step * 60.0 + (k / max(1, n)) * 59.0
            reqs.append(
                AIRequest(
                    request_id=f"d{day_idx}_s{seed}_{step}_{k}_{req_idx}",
                    arrival_step=step,
                    arrival_s=arrival_s,
                    src_region=src,
                    workload_type=wtype,
                    gpu_memory_gb=gpu_mem,
                    energy_kwh=energy_kwh,
                    service_time_s=svc_s,
                    slo_seconds=slo_s,
                    data_class=dc,
                    allowed_regions=allowed,
                    requires_attestation=attest,
                    weights=w,
                    estimated_service_time_s=est_svc,
                )
            )
            req_idx += 1
    return reqs


def _summarize_decisions(
    scenario: str,
    arm: str,
    day_idx: int,
    seed: int,
    decs: list[Any],
    dec_times_ms: list[float],
    audit_ok: bool | None,
    mae: dict[str, float],
    solve_wall_s: float = 0.0,
) -> dict[str, Any]:
    completed = [d for d in decs if d.selected_site is not None]
    n_tot = len(decs)
    n_comp = len(completed)
    lats = np.array([d.total_latency_s for d in completed], dtype=float)
    q_waits = np.array([d.queue_wait_s for d in completed], dtype=float)
    tot_c = float(sum(d.actual_carbon for d in completed))
    tot_w = float(sum(d.actual_water for d in completed))
    tot_cost = float(sum(d.cost for d in completed))
    slo_met = sum(1 for d in completed if d.slo_met)
    gov_viols = sum(1 for d in completed if d.policy_violation)
    v_res = sum(1 for d in completed if "residency_violation" in d.violation_categories)
    v_att = sum(1 for d in completed if "missing_attestation" in d.violation_categories)
    v_drt = sum(1 for d in completed if "drought_restriction" in d.violation_categories)
    v_oom = sum(1 for d in completed if d.hardware_oom)
    dt_arr = np.array(dec_times_ms, dtype=float) if dec_times_ms else np.array([0.0])

    return {
        "scenario": scenario,
        "arm": arm,
        "day": day_idx,
        "seed": seed,
        "total_requests": n_tot,
        "completed_requests": n_comp,
        "slo_met_requests": slo_met,
        "carbon_per_1k_arrivals": tot_c * 1000 / max(1, n_tot),
        "water_per_1k_arrivals": tot_w * 1000 / max(1, n_tot),
        "rejected_requests": n_tot - n_comp,
        "admission_rate_pct": round(n_comp / max(1, n_tot) * 100.0, 3),
        "slo_over_admitted_pct": round(slo_met / max(1, n_comp) * 100.0, 3),
        "effective_goodput_pct": round(slo_met / max(1, n_tot) * 100.0, 3),
        "carbon_per_1k": round(tot_c / max(1, n_comp) * 1000.0, 4),
        "water_per_1k": round(tot_w / max(1, n_comp) * 1000.0, 4),
        "cost_per_1k": round(tot_cost / max(1, n_comp) * 1000.0, 4),
        "mean_queue_wait_s": round(float(np.mean(q_waits)), 4) if n_comp else 0.0,
        "p95_latency_s": round(float(np.percentile(lats, 95)), 4) if n_comp else 0.0,
        "p99_latency_s": round(float(np.percentile(lats, 99)), 4) if n_comp else 0.0,
        "policy_violations": gov_viols,
        "viol_residency": v_res,
        "viol_attestation": v_att,
        "viol_drought": v_drt,
        "hardware_oom": v_oom,
        "audit_verified": audit_ok,
        "mae_carbon": round(mae["mae_carbon"], 6),
        "mae_water": round(mae["mae_water"], 6),
        "mae_queue_s": round(mae["mae_queue_s"], 4),
        "median_decision_ms": round(float(np.median(dt_arr)), 4),
        "p99_decision_ms": round(float(np.percentile(dt_arr, 99)), 4),
        "mean_decision_ms": round(float(np.mean(dt_arr)), 4),
        "wall_solve_s": round(solve_wall_s, 3),
    }


class ReplayDay:
    """An immutable schedule of environmental observations, independent of dispatch."""

    def __init__(self, day, ci, wi, drought, congested):
        self.day = day
        self.ci, self.wi, self.drought = ci, wi, drought
        self.congested = congested
        # Draw each transition once, independently of job times, and reuse across arms.
        rng = random.Random(17001 + day)
        self.events = {}
        for region, flags in drought.items():
            self.events[region] = [
                (m - 1 + rng.random()) * 60 for m in range(1, len(flags))
                if flags[m] != flags[m - 1]
            ]

    def sites(self):
        return build_sites(self.ci, self.wi, self.drought, self.day, self.congested)

    def restricted(self, sid, now):
        region = CLOUD_MAP[sid]
        flips = bisect_right(self.events[region], now)
        return self.drought[region][0] ^ bool(flips % 2)

    def refresh(self, sites, now):
        m = int(now // 60)
        for sid, st in sites.items():
            c, w, available, _, price = _site_env(
                sid, st.spec.region, self.ci, self.wi, self.drought, m, self.day)
            st.carbon_intensity = c
            st.water_intensity = w
            st.available = available
            st.price_multiplier = price
            st.drought_restricted = self.restricted(sid, now)

    def lookup(self, sid, now):
        minute = min(1439.0, max(0.0, now / 60))
        left = int(minute)
        right = min(1439, left + 1)
        weight = minute - left
        c, w = self.ci[sid], self.wi[sid]
        return (c[left] + weight * (c[right] - c[left]),
                w[left] + weight * (w[right] - w[left]))

    def evaluate(self, sites, requests, decisions):
        """Recompute admission violations without using mutable site flags."""
        for req, dec in zip(requests, decisions, strict=True):
            if req.request_id != dec.request_id:
                raise ValueError("Request order changed")
            sid = dec.selected_site
            if sid is None:
                continue
            spec = sites[sid].spec
            outage = 660 + (self.day % 4) * 60
            if spec.gpu_memory_gb < req.gpu_memory_gb or (
                sid == "oregon-cloud" and outage <= req.arrival_step < outage + 60
            ):
                raise ValueError(f"Hardware mismatch for {req.request_id} at {sid}")
            checks = []
            if spec.region not in req.allowed_regions:
                checks.append("residency_violation")
            needs_quote = req.requires_attestation or req.data_class in (
                DataClass.CONFIDENTIAL, DataClass.RESTRICTED)
            if needs_quote and not spec.supports_attestation:
                checks.append("missing_attestation")
            if self.restricted(sid, req.arrival_s):
                checks.append("drought_restriction")
            if checks != dec.violation_categories or bool(checks) != dec.policy_violation:
                raise ValueError(f"Audit disagreement at {req.request_id}: {checks}")


def run_online(day, reqs, scenario, arm, seed, *, delay_ms=0, quote_ms=0,
               audit_path=None, mode="memory", arrival_lookup=False):
    """Use interpolated arrival intensities only for the no-projection control."""
    if arrival_lookup and arm != "A3_queue_only":
        raise ValueError("Arrival lookup requires the queue-only predictor")
    sites = day.sites()
    sched = EcoTrustScheduler(sites, SchedulerConfig(
        arm=arm, seed=seed * 100 + day.day, enable_audit=True,
        # Hold baseline information access fixed when changing the GPU count.
        polled_telemetry_mode=True, polled_drought_drift=True,
        audit_jsonl_path=audit_path, audit_flush_mode=mode, quote_rtt_s=quote_ms / 1000,
    ))
    cursor = 0
    start = time.perf_counter()
    try:
        for step in range(1440):
            day.refresh(sites, step * 60)
            sched.sync_telemetry(step * 60)
            while cursor < len(reqs) and reqs[cursor].arrival_step == step:
                req = reqs[cursor]
                now = req.arrival_s
                for sid, st in sites.items():
                    st.drought_restricted = day.restricted(sid, now)
                    if arrival_lookup:
                        st.carbon_intensity, st.water_intensity = day.lookup(sid, now)
                delayed = None
                if delay_ms:
                    delayed = {sid: day.restricted(sid, now - delay_ms / 1000) for sid in sites}
                sched.schedule_request(req, now, env_lookup=day.lookup, drought_override_map=delayed)
                cursor += 1
    finally:
        sched.close()
    elapsed = time.perf_counter() - start
    day.evaluate(sites, reqs, sched.decisions)
    audit = sched.audit
    head = audit.entries[-1].record_hash if audit.entries else audit.GENESIS_HASH
    if audit_path is not None:
        audit = HashChainedAuditLog.from_jsonl(audit_path)
    verified, message = audit.verify_chain(head, len(reqs))
    if not verified:
        raise ValueError(message)
    mae = sched.twin.mae_summary()
    if arm == "A1_round_robin":
        mae = dict.fromkeys(mae, float("nan"))
    row = _summarize_decisions(scenario, arm, day.day, seed, sched.decisions,
                               sched.decision_times_ms, verified, mae, elapsed)
    row["audit_status"] = "persisted" if audit_path else "memory"
    if arrival_lookup:
        row["arm"] = "A3_arrival_lookup"
    row["p95_decision_ms"] = float(np.percentile(sched.decision_times_ms, 95)) if reqs else 0.0
    row["quote_requests"] = sum(
        d.selected_site is not None and HardPolicyFilter.needs_attestation(r)
        for r, d in zip(reqs, sched.decisions))
    return row, sched.decisions


def run_milp(day, reqs, scenario, seed, minutes, backend="highs"):
    sites = day.sites()
    oracle = ConstrainedMILPOracle(sites, backend=backend)
    width = minutes * 60
    def refresh(now):
        day.refresh(sites, now)

    start = time.perf_counter()
    for win, jobs in groupby(reqs, key=lambda r: r.arrival_step // minutes):
        refresh(win * width)
        oracle.schedule_batch(list(jobs), win * width, day.lookup, width, refresh)
    elapsed = time.perf_counter() - start
    day.evaluate(sites, reqs, oracle.decisions)
    arm = "M0_milp_oracle" if minutes == 1 else "M1_milp_10min"
    mae = dict.fromkeys(["mae_carbon", "mae_water", "mae_queue_s"], float("nan"))
    row = _summarize_decisions(scenario, arm, day.day, seed, oracle.decisions,
                               oracle.decision_times_ms, None, mae, elapsed)
    row["audit_status"] = "independent_policy_only"
    row["solver_s"] = sum(oracle.batch_solve_times_s)
    row["limited_windows"] = sum(w["status"] == "limit" for w in oracle.windows)
    row["windows"] = len(oracle.windows)
    row["amortized_ms_per_arrival"] = row["solver_s"] * 1000 / max(1, len(reqs))
    for metric in ("median_decision_ms", "p99_decision_ms", "mean_decision_ms"):
        row[metric] = float("nan")
    return row, oracle.decisions, oracle.windows


def _run_day_bundle(args):
    scenario, i, seed, arrivals, ci, wi, drought = args
    day = ReplayDay(i, ci, wi, drought, scenario != "borg_moderate")
    reqs = generate_day_workload(arrivals, seed, i, scenario)
    rows, assignments, solves = [], {}, []
    sites = list(day.sites())
    codes = {sid: j + 1 for j, sid in enumerate(sites)}
    codes[None] = 0
    def record(row, decisions):
        rows.append(row)
        name = row["arm"]
        if row["scenario"].endswith("_loadmatched"):
            name += "_matched"
        assignments[name] = np.fromiter((codes[d.selected_site] for d in decisions), dtype=np.uint8)

    for arm in ONLINE_ARMS:
        record(*run_online(day, reqs, scenario, arm, seed))
    admitted = assignments["A3_ecotrust_dt"] > 0
    if day.congested:
        matched = [r for r, keep in zip(reqs, admitted) if keep]
        for arm in ("A1_round_robin", "A1b_dt_no_policy"):
            record(*run_online(day, matched, scenario + "_loadmatched", arm, seed))
    windows = [1, 10] if scenario == "borg_congested" and seed == 40 else [1]
    for minutes in windows:
        row, decisions, logs = run_milp(day, reqs, scenario, seed, minutes)
        record(row, decisions)
        solves.extend(logs)
    for arm, ids in assignments.items():
        if arm.startswith(("A1", "A2", "A4_stale")):
            continue
        if not np.array_equal(admitted, ids > 0):
            raise ValueError(f"Unequal admission sets for {scenario} {i} {seed} {arm}")
    target = OUT_DIR / "blocks" / f"{scenario}_{i}_{seed}"
    np.savez_compressed(target.with_suffix(".npz"), sites=np.array(sites), **assignments)
    pd.DataFrame(solves).to_csv(target.with_suffix(".csv.gz"), index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(target.with_suffix(".tmp"), index=False)
    target.with_suffix(".tmp").replace(target.with_suffix(".csv"))
    return len(rows)


def _compute_stats_on_frame(df: pd.DataFrame, rng: np.random.Generator,
                            comparisons=None, treatment="A3_ecotrust_dt") -> pd.DataFrame:
    """Compute bootstrap 95% CIs, Hedges' g, and Holm-Bonferroni-corrected Wilcoxon tests on a dataframe."""
    comparisons = comparisons or [
        ("borg_congested", "B1_pol_local_count"),
        ("borg_congested", "B1b_local_est"),
        ("borg_congested", "B2_jsq_policy"),
        ("borg_congested", "B3_p2c_policy"),
        ("borg_congested", "A2_current_policy"),
        ("borg_congested", "A3_no_midpoint"),
        ("alibaba_congested", "B1_pol_local_count"),
        ("alibaba_congested", "B1b_local_est"),
        ("alibaba_congested", "B2_jsq_policy"),
        ("alibaba_congested", "B3_p2c_policy"),
        ("alibaba_congested", "A2_current_policy"),
        ("alibaba_congested", "A3_no_midpoint"),
    ]
    metrics = [
        "carbon_per_1k",
        "water_per_1k",
        "mean_queue_wait_s",
        "p99_latency_s",
        "slo_over_admitted_pct",
        "mae_queue_s",
    ]
    rows = []
    for sc, base_arm in comparisons:
        sub = df[df["scenario"] == sc]
        sort_cols = ["day", "seed"] if "seed" in sub.columns else ["day"]
        a3 = sub[sub["arm"] == treatment].sort_values(sort_cols)
        ab = sub[sub["arm"] == base_arm].sort_values(sort_cols)
        keys = a3[sort_cols].reset_index(drop=True)
        if len(a3) < 5 or keys.duplicated().any() or not keys.equals(ab[sort_cols].reset_index(drop=True)):
            raise ValueError(f"Missing or duplicated pairs for {sc}, {base_arm}")
        for m in metrics:
            x = a3[m].to_numpy(dtype=float)
            y = ab[m].to_numpy(dtype=float)
            diff = x - y
            mean_diff = float(np.mean(diff))
            rel_pct = (float(np.mean(x)) - float(np.mean(y))) / max(1e-9, abs(float(np.mean(y)))) * 100.0
            # Bootstrap 95% CI on paired difference
            idx = rng.integers(0, len(diff), size=(4000, len(diff)))
            boot_means = diff[idx].mean(axis=1)
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
            # Hedges' g (paired)
            sd_diff = float(np.std(diff, ddof=1))
            n = len(diff)
            j_corr = 1.0 - 3.0 / (4.0 * n - 5.0)
            hedges_g = (mean_diff / sd_diff * j_corr) if sd_diff > 1e-12 else 0.0
            # Two-sided Wilcoxon signed-rank test
            if np.allclose(diff, 0.0):
                p_raw = 1.0
            else:
                _, p_raw = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
            rows.append({
                "scenario": sc,
                "baseline": base_arm,
                "metric": m,
                "n_blocks": n,
                "base_mean": round(float(np.mean(y)), 4),
                "ecotrust_mean": round(float(np.mean(x)), 4),
                "mean_diff": round(mean_diff, 4),
                "ci95_lo": round(float(ci_lo), 4),
                "ci95_hi": round(float(ci_hi), 4),
                "rel_change_pct": round(rel_pct, 2),
                "hedges_g": round(hedges_g, 3),
                "p_raw": float(p_raw),
            })

    sdf = pd.DataFrame(rows)
    # Holm-Bonferroni correction within each (scenario, baseline) family (m = 6 metrics)
    sdf["holm_family_m"] = 0
    sdf["p_holm"] = 1.0
    for (_, _), grp in sdf.groupby(["scenario", "baseline"]):
        order = grp["p_raw"].sort_values().index.tolist()
        m_tests = len(order)
        running_max = 0.0
        for rank, idx_row in enumerate(order):
            adj = min(1.0, float(sdf.loc[idx_row, "p_raw"]) * (m_tests - rank))
            running_max = max(running_max, adj)
            sdf.loc[idx_row, "holm_family_m"] = m_tests
            sdf.loc[idx_row, "p_holm"] = running_max

    # Also report scenario-wide Holm-Bonferroni correction across all baselines x metrics
    sdf["holm_scenario_m"] = 0
    sdf["p_holm_scenario"] = 1.0
    for _, grp in sdf.groupby("scenario"):
        order = grp["p_raw"].sort_values().index.tolist()
        m_tests = len(order)
        running_max = 0.0
        for rank, idx_row in enumerate(order):
            adj = min(1.0, float(sdf.loc[idx_row, "p_raw"]) * (m_tests - rank))
            running_max = max(running_max, adj)
            sdf.loc[idx_row, "holm_scenario_m"] = m_tests
            sdf.loc[idx_row, "p_holm_scenario"] = running_max
    return sdf


def compute_robust_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute both block-level (N=30/24) and day-level (n=10/8) paired statistics."""
    rng = np.random.default_rng(2026)
    block_df = _compute_stats_on_frame(df, rng)
    metrics = [
        "carbon_per_1k",
        "water_per_1k",
        "mean_queue_wait_s",
        "p99_latency_s",
        "slo_over_admitted_pct",
        "mae_queue_s",
    ]
    day_agg = df.groupby(["scenario", "arm", "day"], as_index=False)[metrics].mean()
    day_df = _compute_stats_on_frame(day_agg, rng)
    return block_df, day_df


def inputs():
    ci, wi, dr, thresholds = load_10day_env_and_drought()
    arrays = {name: load_10day_arrivals(name) for name in ("borg", "alibaba")}
    jobs = []
    for sc in ("borg_moderate", "borg_congested", "alibaba_congested"):
        trace = arrays[sc.split("_")[0]]
        for day in range(10):
            part = slice(day * 1440, (day + 1) * 1440)
            if not sum(trace[part]):
                continue
            env = [{k: v[part] for k, v in table.items()} for table in (ci, wi, dr)]
            for seed in (40, 41, 42):
                jobs.append((sc, day, seed, trace[part], *env))
    return jobs, thresholds


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    jobs, thresholds = inputs()
    blocks = OUT_DIR / "blocks"
    blocks.mkdir(exist_ok=True, parents=True)
    if args.smoke:
        sc, i, seed, arrivals, *env = jobs[30]
        day = ReplayDay(i, *env, True)
        reqs = generate_day_workload(arrivals, seed, i, sc)[:80]
        for arm in ONLINE_ARMS:
            print(arm, run_online(day, reqs, sc, arm, seed)[0]["completed_requests"])
        for minutes in (1, 10):
            print(minutes, run_milp(day, reqs, sc, seed, minutes)[0]["completed_requests"])
        return
    started = time.perf_counter()
    paths = [blocks / f"{sc}_{i}_{seed}.csv" for sc, i, seed, *_ in jobs]
    pending = [job for job, path in zip(jobs, paths) if not (args.resume and path.exists())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_day_bundle, job): job[:3] for job in pending}
        for index, future in enumerate(as_completed(futures), 1):
            count = future.result()
            print(index, "/", len(pending), futures[future], count, round(time.perf_counter()-started), flush=True)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df.to_csv(OUT_DIR / "runs_10day.csv", index=False)
    metrics = [m for m in df.select_dtypes("number") if m not in ("day", "seed")]
    df.groupby(["scenario", "arm"])[metrics].agg(["mean", "std"]).to_csv(OUT_DIR / "summary_10day.csv")
    block, day = compute_robust_stats(df)
    block.to_csv(OUT_DIR / "wilcoxon_holm_stats.csv", index=False)
    day.to_csv(OUT_DIR / "wilcoxon_holm_daylevel.csv", index=False)
    metadata = dict(total_runs=len(df), wb_p90_c=thresholds, workers=args.workers,
                    completed_now=len(pending), elapsed_s=time.perf_counter()-started)
    (OUT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
