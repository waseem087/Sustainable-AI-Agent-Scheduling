"""Full 10-day multi-trace, Constrained-MILP Oracle, credible baselines, and sensitivity suite.

Addresses all methodological rigor requirements:
  - Uses all 10 real trace days (14,400 min / 240 hr) from vendored WaterWise datasets.
  - Grounds drought predicates in WRI Aqueduct WSF (>= 0.40) + 90th-pct Meteologix wet-bulb spikes.
  - Decouples scheduler runtime tracking from ground-truth service times (sigma_T = 0.25 default).
  - Evaluates Constrained-MILP Oracle (PuLP/CBC), Pol-LocalCount, JSQ+Policy, P2C+Policy, and ablations.
  - Reports Admission Rate (%) and SLO-over-Admitted (%) separately, plus all 3 MAEs and violation types.
  - Includes load-matched Alibaba comparison, sigma_T sweep, weight sensitivity, and JSONL/fsync overhead.
  - Computes 95% bootstrap CIs, Hedges' g effect sizes, and Holm-Bonferroni corrected Wilcoxon tests.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
import tempfile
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
    AIRequest,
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
    "B2_jsq_policy",
    "B3_p2c_policy",
    "A2_current_policy",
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
    pue = 1.2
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

        ci_m[reg] = ci_series
        wi_m[reg] = [(wue_series[i] + pue * ew_series[i]) * (1.0 + wsf[reg]) for i in range(total_steps)]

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
    c_val = float(ci_day[cname][sc])
    w_val = float(wi_day[cname][sc])
    drought = bool(drought_day[cname][sc])
    # Scheduled maintenance / transient regional outage window rotating across days
    outage_start = 660 + (day_idx % 4) * 60
    avail = not (site_id == "oregon-cloud" and outage_start <= sc < outage_start + 60)
    # Peak EU tariff window (15:00-18:20)
    p_mult = 1.5 if (region == "eu" and 900 <= sc < 1100) else 1.0
    return c_val, w_val, avail, drought, p_mult


def build_sites(
    ci_day: dict[str, list[float]],
    wi_day: dict[str, list[float]],
    drought_day: dict[str, list[bool]],
    day_idx: int,
    congested: bool,
) -> Dict[str, SiteState]:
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
    dc_weights_override: Tuple[float, float, float, float] | None = None,
) -> list[AIRequest]:
    rng = random.Random(seed * 100 + day_idx)
    reqs: list[AIRequest] = []
    data_classes = [DataClass.PUBLIC, DataClass.INTERNAL, DataClass.CONFIDENTIAL, DataClass.RESTRICTED]
    dc_weights = list(dc_weights_override) if dc_weights_override is not None else [0.35, 0.30, 0.25, 0.10]
    src_regions = ["eu", "us", "apac"]
    src_weights = [0.45, 0.35, 0.20]

    congested = scenario in ("borg_congested", "alibaba_congested")
    # Match Alibaba daily request scale to Borg congested (~12k-16k/day)
    if scenario == "alibaba_congested":
        mean_raw = max(1.0, float(np.mean(arrivals_day)))
        scale = min(0.42, 10.2 / mean_raw)
    else:
        scale = 0.75

    req_idx = 0
    for step, raw_n in enumerate(arrivals_day):
        n = max(1, int(round(raw_n * scale)))
        if scenario == "borg_congested" and ((300 <= step < 450) or (900 <= step < 1050)):
            n = int(round(n * 2.0))
        for k in range(n):
            dc = rng.choices(data_classes, weights=dc_weights, k=1)[0]
            src = rng.choices(src_regions, weights=src_weights, k=1)[0]
            if dc in (DataClass.CONFIDENTIAL, DataClass.RESTRICTED):
                allowed = (src,)
                attest = True
            elif dc == DataClass.INTERNAL:
                allowed = (src, "eu") if src != "eu" else ("eu", "us")
                attest = rng.random() < 0.4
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
                mult = max(0.30, min(2.40, 1.0 + rng.gauss(0.0, duration_noise_std)))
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
    audit_ok: bool,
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


def _run_day_bundle(args: Tuple[Any, ...]) -> list[dict[str, Any]]:
    """Worker executing all online arms (and optionally MILP oracle & load-matched A1) for one (scenario, day, seed)."""
    scenario, day_idx, seed, arrivals_day, ci_day, wi_day, drought_day, run_oracle, run_load_matched = args
    congested = scenario in ("borg_congested", "alibaba_congested")
    reqs = generate_day_workload(arrivals_day, seed=seed, day_idx=day_idx, scenario=scenario, duration_noise_std=0.25)

    by_step: dict[int, list[AIRequest]] = {}
    for r in reqs:
        by_step.setdefault(r.arrival_step, []).append(r)

    def make_env_lookup(sites: Dict[str, SiteState]):
        def env_lookup(site_id: str, exec_mid_s: float) -> Tuple[float, float]:
            st_step = max(0, min(1439, int(exec_mid_s // 60.0)))
            c_v, w_v, _, _, _ = _site_env(site_id, sites[site_id].spec.region, ci_day, wi_day, drought_day, st_step, day_idx)
            return c_v, w_v
        return env_lookup

    rows: list[dict[str, Any]] = []
    admitted_ids_policy: set[str] = set()

    for arm in ONLINE_ARMS:
        sites = build_sites(ci_day, wi_day, drought_day, day_idx, congested=congested)
        use_audit = (arm == "A3_ecotrust_dt") or (seed == 40)
        sched = EcoTrustScheduler(
            sites,
            SchedulerConfig(
                arm=arm,  # type: ignore[arg-type]
                seed=seed * 100 + day_idx,
                enable_audit=use_audit,
                polled_telemetry_mode=congested,
                polled_drought_drift=congested,
            ),
        )
        env_fn = make_env_lookup(sites)
        t_start = time.perf_counter()
        for step in range(1440):
            # Sync telemetry at start of minute BEFORE mid-minute drought drift
            for sid, st in sites.items():
                c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_day, wi_day, drought_day, step, day_idx)
                st.carbon_intensity = c_v
                st.water_intensity = w_v
                st.available = av
                st.drought_restricted = dr
                st.price_multiplier = pm
            sched.sync_telemetry(step * 60.0)
            # Check if next step activates a drought transition mid-minute (tests polled vs sync gate!)
            step_reqs = by_step.get(step, [])
            half = len(step_reqs) // 2
            for idx_r, req in enumerate(step_reqs):
                if congested and idx_r == half and step + 1 < 1440:
                    for sid, st in sites.items():
                        _, _, _, dr_next, _ = _site_env(sid, st.spec.region, ci_day, wi_day, drought_day, step + 1, day_idx)
                        if dr_next and not st.drought_restricted:
                            st.drought_restricted = True
                sched.schedule_request(req, req.arrival_s, env_lookup=env_fn)
        wall_s = time.perf_counter() - t_start
        audit_ok, _ = sched.audit.verify_chain() if sched.audit else (True, "skipped_non_audit_seed")
        if arm == "A3_ecotrust_dt":
            admitted_ids_policy = {d.request_id for d in sched.decisions if d.selected_site is not None}
        rows.append(
            _summarize_decisions(
                scenario, arm, day_idx, seed, sched.decisions, sched.decision_times_ms,
                audit_ok, sched.twin.mae_summary(), solve_wall_s=wall_s,
            )
        )

    # Load-matched Alibaba control (removes the 7.1% load-shedding confound on overloaded queues)
    if run_load_matched and admitted_ids_policy:
        matched_reqs = [r for r in reqs if r.request_id in admitted_ids_policy]
        by_step_m: dict[int, list[AIRequest]] = {}
        for r in matched_reqs:
            by_step_m.setdefault(r.arrival_step, []).append(r)
        for lm_arm in ("A1_round_robin", "A1b_dt_no_policy"):
            sites = build_sites(ci_day, wi_day, drought_day, day_idx, congested=congested)
            sched = EcoTrustScheduler(
                sites,
                SchedulerConfig(arm=lm_arm, seed=seed * 100 + day_idx, enable_audit=False, polled_telemetry_mode=congested),  # type: ignore[arg-type]
            )
            env_fn = make_env_lookup(sites)
            for step in range(1440):
                for sid, st in sites.items():
                    c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_day, wi_day, drought_day, step, day_idx)
                    st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
                sched.sync_telemetry(step * 60.0)
                for req in by_step_m.get(step, []):
                    sched.schedule_request(req, req.arrival_s, env_lookup=env_fn)
            rows.append(
                _summarize_decisions(
                    f"{scenario}_loadmatched", lm_arm, day_idx, seed,
                    sched.decisions, sched.decision_times_ms, True, sched.twin.mae_summary(),
                )
            )

    # Constrained-MILP Oracle (PuLP/CBC) on the exact same requests & grounded drought transitions
    if run_oracle:
        sites = build_sites(ci_day, wi_day, drought_day, day_idx, congested=congested)
        oracle = ConstrainedMILPOracle(sites)
        env_fn = make_env_lookup(sites)
        t_o = time.perf_counter()
        for step in range(1440):
            for sid, st in sites.items():
                c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_day, wi_day, drought_day, step, day_idx)
                st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
            oracle.schedule_batch(by_step.get(step, []), step * 60.0, env_lookup=env_fn)
        wall_o = time.perf_counter() - t_o
        rows.append(
            _summarize_decisions(
                scenario, "M0_milp_oracle", day_idx, seed,
                oracle.decisions, oracle.decision_times_ms, True,
                {"mae_carbon": 0.0, "mae_water": 0.0, "mae_queue_s": 0.0},
                solve_wall_s=wall_o,
            )
        )

    return rows


def run_sensitivity_sweeps(
    borg_arr: list[int],
    ci_all: dict[str, list[float]],
    wi_all: dict[str, list[float]],
    drought_all: dict[str, list[bool]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run (1) duration-error sigma_T sweep, (2) weight profile sweep, and (3) audit disk-I/O benchmark."""
    # 1. Service-time estimation error sweep across all 10 Borg Congested days (seed=40)
    dur_rows = []
    for sigma_t in (0.0, 0.20, 0.40, 0.60):
        for day_idx in range(10):
            s0, s1 = day_idx * 1440, (day_idx + 1) * 1440
            ci_d = {k: v[s0:s1] for k, v in ci_all.items()}
            wi_d = {k: v[s0:s1] for k, v in wi_all.items()}
            dr_d = {k: v[s0:s1] for k, v in drought_all.items()}
            reqs = generate_day_workload(borg_arr[s0:s1], seed=40, day_idx=day_idx, scenario="borg_congested", duration_noise_std=sigma_t)
            by_step: dict[int, list[AIRequest]] = {}
            for r in reqs:
                by_step.setdefault(r.arrival_step, []).append(r)
            sites = build_sites(ci_d, wi_d, dr_d, day_idx, congested=True)
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt", seed=4000 + day_idx, polled_telemetry_mode=True))
            def env_fn(site_id: str, exec_mid_s: float) -> Tuple[float, float]:
                st_s = max(0, min(1439, int(exec_mid_s // 60.0)))
                c_v, w_v, _, _, _ = _site_env(site_id, sites[site_id].spec.region, ci_d, wi_d, dr_d, st_s, day_idx)
                return c_v, w_v
            for step in range(1440):
                for sid, st in sites.items():
                    c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_d, wi_d, dr_d, step, day_idx)
                    st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
                sched.sync_telemetry(step * 60.0)
                for req in by_step.get(step, []):
                    sched.schedule_request(req, req.arrival_s, env_lookup=env_fn)
            row = _summarize_decisions("borg_congested", f"sigma_{int(sigma_t*100)}", day_idx, 40, sched.decisions, sched.decision_times_ms, True, sched.twin.mae_summary())
            row["sigma_t"] = sigma_t
            dur_rows.append(row)

    # 2. Objective weight profile sweep across all 10 Borg Congested days (seed=40)
    profiles = {
        "Carbon-Heavy (0.55/0.15/0.20)": (0.55, 0.15, 0.20, 0.05, 0.05),
        "Water-Heavy (0.15/0.55/0.20)": (0.15, 0.55, 0.20, 0.05, 0.05),
        "Balanced-Default (0.30/0.30/0.28)": (0.30, 0.30, 0.28, 0.06, 0.06),
        "Latency-Heavy (0.18/0.18/0.52)": (0.18, 0.18, 0.52, 0.06, 0.06),
        "Cost-Aware (0.25/0.25/0.22/0.22)": (0.25, 0.25, 0.22, 0.22, 0.06),
    }
    wt_rows = []
    for pname, wvec in profiles.items():
        for day_idx in range(10):
            s0, s1 = day_idx * 1440, (day_idx + 1) * 1440
            ci_d = {k: v[s0:s1] for k, v in ci_all.items()}
            wi_d = {k: v[s0:s1] for k, v in wi_all.items()}
            dr_d = {k: v[s0:s1] for k, v in drought_all.items()}
            reqs = generate_day_workload(borg_arr[s0:s1], seed=40, day_idx=day_idx, scenario="borg_congested", duration_noise_std=0.25, weight_override=wvec)
            by_step = {}
            for r in reqs:
                by_step.setdefault(r.arrival_step, []).append(r)
            sites = build_sites(ci_d, wi_d, dr_d, day_idx, congested=True)
            sched = EcoTrustScheduler(sites, SchedulerConfig(arm="A3_ecotrust_dt", seed=4000 + day_idx, polled_telemetry_mode=True))
            def env_fn(site_id: str, exec_mid_s: float) -> Tuple[float, float]:
                st_s = max(0, min(1439, int(exec_mid_s // 60.0)))
                c_v, w_v, _, _, _ = _site_env(site_id, sites[site_id].spec.region, ci_d, wi_d, dr_d, st_s, day_idx)
                return c_v, w_v
            for step in range(1440):
                for sid, st in sites.items():
                    c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_d, wi_d, dr_d, step, day_idx)
                    st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
                sched.sync_telemetry(step * 60.0)
                for req in by_step.get(step, []):
                    sched.schedule_request(req, req.arrival_s, env_lookup=env_fn)
            row = _summarize_decisions("borg_congested", pname, day_idx, 40, sched.decisions, sched.decision_times_ms, True, sched.twin.mae_summary())
            row["profile"] = pname
            wt_rows.append(row)

    # 3. Audit I/O benchmark (Day 0 Borg Congested: memory vs buffered JSONL vs batched fsync)
    io_rows = []
    ci_0 = {k: v[:1440] for k, v in ci_all.items()}
    wi_0 = {k: v[:1440] for k, v in wi_all.items()}
    dr_0 = {k: v[:1440] for k, v in drought_all.items()}
    reqs_0 = generate_day_workload(borg_arr[:1440], seed=40, day_idx=0, scenario="borg_congested", duration_noise_std=0.25)
    by_step_0: dict[int, list[AIRequest]] = {}
    for r in reqs_0:
        by_step_0.setdefault(r.arrival_step, []).append(r)

    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("memory", "buffered", "fsync"):
            sites = build_sites(ci_0, wi_0, dr_0, 0, congested=True)
            jpath = Path(tmp) / f"audit_{mode}.jsonl"
            sched = EcoTrustScheduler(
                sites,
                SchedulerConfig(
                    arm="A3_ecotrust_dt",
                    seed=40,
                    polled_telemetry_mode=True,
                    audit_jsonl_path=jpath if mode != "memory" else None,
                    audit_flush_mode=mode,  # type: ignore[arg-type]
                    audit_fsync_every=100,
                ),
            )
            for step in range(1440):
                for sid, st in sites.items():
                    c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_0, wi_0, dr_0, step, 0)
                    st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
                sched.sync_telemetry(step * 60.0)
                for req in by_step_0.get(step, []):
                    sched.schedule_request(req, req.arrival_s)
            sched.close()
            dt = np.array(sched.decision_times_ms, dtype=float)
            io_rows.append({
                "mode": mode,
                "n_records": len(dt),
                "mean_ms": round(float(np.mean(dt)), 4),
                "median_ms": round(float(np.median(dt)), 4),
                "p95_ms": round(float(np.percentile(dt, 95)), 4),
                "p99_ms": round(float(np.percentile(dt, 99)), 4),
            })

    return pd.DataFrame(dur_rows), pd.DataFrame(wt_rows), pd.DataFrame(io_rows)


def compute_robust_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute bootstrap 95% CIs, Hedges' g, and Holm-Bonferroni-corrected Wilcoxon tests."""
    rng = np.random.default_rng(2026)
    comparisons = [
        ("borg_congested", "B1_pol_local_count"),
        ("borg_congested", "B2_jsq_policy"),
        ("borg_congested", "B3_p2c_policy"),
        ("borg_congested", "A2_current_policy"),
        ("alibaba_congested", "B1_pol_local_count"),
        ("alibaba_congested", "B2_jsq_policy"),
        ("alibaba_congested", "B3_p2c_policy"),
        ("alibaba_congested", "A2_current_policy"),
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
        a3 = sub[sub["arm"] == "A3_ecotrust_dt"].sort_values(["day", "seed"])
        ab = sub[sub["arm"] == base_arm].sort_values(["day", "seed"])
        if len(a3) != len(ab) or len(a3) < 5:
            continue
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
    # Holm-Bonferroni correction within each (scenario, baseline) family
    sdf["p_holm"] = 1.0
    for (sc, base_arm), grp in sdf.groupby(["scenario", "baseline"]):
        order = grp["p_raw"].sort_values().index.tolist()
        m_tests = len(order)
        running_max = 0.0
        for rank, idx_row in enumerate(order):
            adj = min(1.0, float(sdf.loc[idx_row, "p_raw"]) * (m_tests - rank))
            running_max = max(running_max, adj)
            sdf.loc[idx_row, "p_holm"] = running_max
    return sdf


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ci_all, wi_all, drought_all, wb_p90 = load_10day_env_and_drought(14400)
    borg_arr = load_10day_arrivals("borg", 14400)
    ali_arr = load_10day_arrivals("alibaba", 14400)

    print("10-day Aqueduct/Meteologix drought thresholds (p90 wet-bulb C):", wb_p90, flush=True)
    tasks: list[Tuple[Any, ...]] = []
    seeds = [40, 41, 42]
    for sc in ("borg_moderate", "borg_congested", "alibaba_congested"):
        arr_full = ali_arr if sc == "alibaba_congested" else borg_arr
        for day_idx in range(10):
            s0, s1 = day_idx * 1440, (day_idx + 1) * 1440
            ci_d = {k: v[s0:s1] for k, v in ci_all.items()}
            wi_d = {k: v[s0:s1] for k, v in wi_all.items()}
            dr_d = {k: v[s0:s1] for k, v in drought_all.items()}
            arr_d = arr_full[s0:s1]
            for seed in seeds:
                # Run MILP Oracle on all 10 days (seed 40) across all 3 regimes!
                run_oracle = (seed == 40)
                run_lm = (sc == "alibaba_congested")
                tasks.append((sc, day_idx, seed, arr_d, ci_d, wi_d, dr_d, run_oracle, run_lm))

    print(f"Dispatching {len(tasks)} day-seed bundles across 6 worker processes...", flush=True)
    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_day_bundle, t) for t in tasks]
        for idx_done, fut in enumerate(as_completed(futs), 1):
            all_rows.extend(fut.result())
            if idx_done % 10 == 0 or idx_done == len(tasks):
                print(f"  Completed {idx_done}/{len(tasks)} bundles ({time.perf_counter()-t0:.1f}s elapsed)", flush=True)

    # Also measure exact PuLP/CBC wall-time parity on a 60-minute Borg Congested slice (Day 0)
    ci_0 = {k: v[:1440] for k, v in ci_all.items()}
    wi_0 = {k: v[:1440] for k, v in wi_all.items()}
    dr_0 = {k: v[:1440] for k, v in drought_all.items()}
    reqs_cbc = generate_day_workload(borg_arr[:1440], seed=40, day_idx=0, scenario="borg_congested", duration_noise_std=0.25)
    by_s_cbc: dict[int, list[AIRequest]] = {}
    for r in reqs_cbc:
        if r.arrival_step < 60:
            by_s_cbc.setdefault(r.arrival_step, []).append(r)
    sites_cbc = build_sites(ci_0, wi_0, dr_0, 0, congested=True)
    orc_cbc = ConstrainedMILPOracle(sites_cbc, backend="cbc")
    t_cbc = time.perf_counter()
    for step in range(60):
        for sid, st in sites_cbc.items():
            c_v, w_v, av, dr, pm = _site_env(sid, st.spec.region, ci_0, wi_0, dr_0, step, 0)
            st.carbon_intensity, st.water_intensity, st.available, st.drought_restricted, st.price_multiplier = c_v, w_v, av, dr, pm
        orc_cbc.schedule_batch(by_s_cbc.get(step, []), step * 60.0)
    cbc_60m_s = time.perf_counter() - t_cbc
    cbc_med_ms = float(np.median(orc_cbc.decision_times_ms))
    cbc_p99_ms = float(np.percentile(orc_cbc.decision_times_ms, 99))
    print(f"  PuLP/CBC 60-min parity benchmark: {cbc_60m_s:.2f}s/hr (projected {cbc_60m_s*24:.1f}s/day, med={cbc_med_ms:.2f}ms/req, p99={cbc_p99_ms:.2f}ms/req)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "runs_10day.csv", index=False)

    num_cols = [
        "admission_rate_pct",
        "slo_over_admitted_pct",
        "effective_goodput_pct",
        "carbon_per_1k",
        "water_per_1k",
        "cost_per_1k",
        "mean_queue_wait_s",
        "p95_latency_s",
        "p99_latency_s",
        "policy_violations",
        "viol_residency",
        "viol_attestation",
        "viol_drought",
        "hardware_oom",
        "mae_carbon",
        "mae_water",
        "mae_queue_s",
        "median_decision_ms",
        "p99_decision_ms",
        "wall_solve_s",
    ]
    summary = df.groupby(["scenario", "arm"], sort=False)[num_cols].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "summary_10day.csv")

    stats_df = compute_robust_stats(df)
    stats_df.to_csv(OUT_DIR / "wilcoxon_holm_stats.csv", index=False)

    print("Running sensitivity sweeps (duration noise, weights, audit disk I/O)...", flush=True)
    dur_df, wt_df, io_df = run_sensitivity_sweeps(borg_arr, ci_all, wi_all, drought_all)
    dur_df.to_csv(OUT_DIR / "sensitivity_duration.csv", index=False)
    wt_df.to_csv(OUT_DIR / "sensitivity_weights.csv", index=False)
    io_df.to_csv(OUT_DIR / "audit_io_overhead.csv", index=False)

    meta = {
        "wb_p90_c": wb_p90,
        "total_runs": len(df),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cbc_60m_s": round(cbc_60m_s, 3),
        "cbc_projected_day_s": round(cbc_60m_s * 24.0, 2),
        "cbc_med_ms_per_req": round(cbc_med_ms, 4),
        "cbc_p99_ms_per_req": round(cbc_p99_ms, 4),
    }
    (OUT_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE! Saved {len(df)} runs + stats + sensitivity sweeps to {OUT_DIR} in {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
