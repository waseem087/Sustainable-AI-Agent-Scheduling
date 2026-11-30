"""Run paired EcoTrust-DT experiments (A1-A5) across 5 seeds and 3 regimes:
1. normal: piecewise-constant WaterWise hourly telemetry, 76 GPU slots
2. stress: normal + bursts, Zurich carbon spike, Madrid drought, Oregon outage, EU price surge
3. volatile_congested: linearly interpolated real hourly CI/WI ramps, tight 23-GPU pool,
   60-second remote telemetry polling, and execution-midpoint environmental accounting.
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WW_DIR = ROOT / "baseline" / "waterwise"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(WW_DIR))

import utils as ww_utils  # noqa: E402
from ecotrust_dt import (  # noqa: E402
    AIRequest,
    DataClass,
    EcoTrustScheduler,
    SchedulerConfig,
    SiteSpec,
    SiteState,
)

OUT_DIR = ROOT / "results" / "ecotrust_dt"
ScenarioName = Literal["normal", "stress", "volatile_congested", "alibaba_congested"]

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
ARMS = [
    "A1_round_robin",
    "A1b_dt_no_policy",
    "A2_current_policy",
    "A3_ecotrust_dt",
    "A4_stale_dt",
    "A4_noisy_dt",
    "A5_carbon_only",
    "A5_water_only",
]


def load_real_env_series() -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Load real piecewise-constant regional CI and WI(WSF) series from baseline/waterwise/data."""
    ci = ww_utils.get_carbon_intensity(CLOUD_REGIONS)
    ewif = ww_utils.get_ewif(CLOUD_REGIONS)
    wue = ww_utils.get_wue(CLOUD_REGIONS)
    wsf = ww_utils.get_wsf(CLOUD_REGIONS)
    wi = ww_utils.get_wi(CLOUD_REGIONS, ewif, wsf, wue, pue=1.2)
    return ci, wi


def _interp_hourly_to_minutes(hourly_vals: list[float], step_factor: int, total_steps: int) -> list[float]:
    """Linearly interpolate real hourly anchor points into minute-resolution ramps."""
    xs_anchors = np.arange(len(hourly_vals), dtype=float) * step_factor
    xs_target = np.arange(total_steps, dtype=float)
    return np.interp(xs_target, xs_anchors, np.array(hourly_vals, dtype=float)).tolist()


def load_interpolated_env_series(steps: int = 1440) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Build smooth sub-hourly CI and WI ramps by linearly interpolating real WaterWise anchors."""
    wsf = ww_utils.get_wsf(CLOUD_REGIONS)
    pue = 1.2
    ci_interp: dict[str, list[float]] = {}
    wi_interp: dict[str, list[float]] = {}

    for reg in CLOUD_REGIONS:
        ci_raw = [float(line.strip()) for line in (WW_DIR / "data" / "ci" / f"{reg}.txt").read_text().splitlines() if line.strip()]
        ewif_raw = [float(line.strip()) for line in (WW_DIR / "data" / "ewif" / f"{reg}.txt").read_text().splitlines() if line.strip()]
        wb_raw = [float(line.strip()) for line in (WW_DIR / "data" / "wet_bulb" / f"{reg}.txt").read_text().splitlines() if line.strip()]

        wue_raw = []
        s = 3.0
        factor = s / (s - 1.0)
        for num in wb_raw:
            tw = (num * 9.0 / 5.0) + 32.0
            wue_raw.append(factor * (6e-5 * tw**3 - 0.01 * tw**2 + 0.61 * tw - 10.4))

        ci_m = _interp_hourly_to_minutes(ci_raw, 60, steps)
        ewif_m = _interp_hourly_to_minutes(ewif_raw, 60, steps)
        wb_factor = 180 if reg == "mumbai" else 60
        wue_m = _interp_hourly_to_minutes(wue_raw, wb_factor, steps)

        ci_interp[reg] = ci_m
        wi_interp[reg] = [(wue_m[i] + pue * ewif_m[i]) * (1.0 + wsf[reg]) for i in range(steps)]

    return ci_interp, wi_interp


def load_arrival_counts(steps: int = 1440, trace_name: str = "borg") -> list[int]:
    """Load real minute-level arrival counts from Borg or Alibaba trace (numerically sorted)."""
    trace_dir = WW_DIR / f"{trace_name}_trace"
    files = sorted(
        [f for f in trace_dir.iterdir() if f.suffix == ".csv"],
        key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0),
    )
    totals = np.zeros(steps, dtype=int)
    for fp in files:
        col = pd.read_csv(fp, header=None).iloc[:steps, 0].to_numpy(dtype=int)
        totals[: len(col)] += col
    return totals.tolist()


def _site_env_at_step(
    site_id: str,
    region: str,
    ci: dict[str, list[float]],
    wi: dict[str, list[float]],
    step: int,
    stress_events: bool,
) -> tuple[float, float, bool, bool, float]:
    step_c = max(0, min(len(ci["zurich"]) - 1, step))
    cname = CLOUD_MAP[site_id]
    c_val = float(ci[cname][step_c])
    w_val = float(wi[cname][step_c])
    avail = True
    drought = False
    p_mult = 1.0
    if stress_events:
        if cname == "zurich" and 400 <= step_c < 600:
            c_val *= 2.4
        if cname == "madrid" and 500 <= step_c < 800:
            drought = True
        if site_id == "oregon-cloud" and 700 <= step_c < 760:
            avail = False
        if region == "eu" and 900 <= step_c < 1100:
            p_mult = 1.5
    return c_val, w_val, avail, drought, p_mult


def build_federated_sites(
    ci: dict[str, list[float]],
    wi: dict[str, list[float]],
    step: int,
    scenario: ScenarioName,
) -> Dict[str, SiteState]:
    """Build 5 cloud regions + 3 edge sites."""
    rtts = {
        "eu": {"eu": 0.025, "us": 0.115, "apac": 0.160},
        "us": {"eu": 0.115, "us": 0.025, "apac": 0.175},
        "apac": {"eu": 0.160, "us": 0.175, "apac": 0.025},
    }
    congested = scenario in ("volatile_congested", "alibaba_congested")
    stress_events = scenario in ("stress", "volatile_congested", "alibaba_congested")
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
        c_val, w_val, avail, drought, p_mult = _site_env_at_step(
            sp.site_id, sp.region, ci, wi, step, stress_events
        )
        states[sp.site_id] = SiteState(
            spec=sp,
            available=avail,
            drought_restricted=drought,
            carbon_intensity=c_val,
            water_intensity=w_val,
            price_multiplier=p_mult,
        )
    return states


def update_site_telemetry(
    sites: Dict[str, SiteState],
    ci: dict[str, list[float]],
    wi: dict[str, list[float]],
    step: int,
    scenario: ScenarioName,
) -> None:
    stress_events = scenario in ("stress", "volatile_congested", "alibaba_congested")
    for sid, st in sites.items():
        c_val, w_val, avail, drought, p_mult = _site_env_at_step(
            sid, st.spec.region, ci, wi, step, stress_events
        )
        st.available = avail
        st.drought_restricted = drought
        st.carbon_intensity = c_val
        st.water_intensity = w_val
        st.price_multiplier = p_mult


def generate_workload(arrivals_per_min: list[int], seed: int, scenario: ScenarioName) -> list[AIRequest]:
    """Generate deterministic AI-agent workload with explicit synthetic privacy/SLO labels."""
    rng = random.Random(seed)
    reqs: list[AIRequest] = []
    data_classes = [
        DataClass.PUBLIC,
        DataClass.INTERNAL,
        DataClass.CONFIDENTIAL,
        DataClass.RESTRICTED,
    ]
    dc_weights = [0.35, 0.30, 0.25, 0.10]
    src_regions = ["eu", "us", "apac"]
    src_weights = [0.45, 0.35, 0.20]
    has_bursts = scenario in ("stress", "volatile_congested")
    heavy_service = scenario in ("volatile_congested", "alibaba_congested")
    scale = 0.36 if scenario == "alibaba_congested" else 0.75

    req_idx = 0
    for step, raw_n in enumerate(arrivals_per_min):
        n = max(1, int(round(raw_n * scale)))
        if has_bursts and ((300 <= step < 450) or (900 <= step < 1050)):
            n = int(round(n * 2.2))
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
                svc_s = rng.uniform(24.0, 65.0) if heavy_service else rng.uniform(12.0, 35.0)
                slo_s = rng.uniform(75.0, 140.0) if heavy_service else rng.uniform(60.0, 120.0)
                energy_kwh = svc_s * (0.00032 if gpu_mem == 48.0 else 0.00022)
                weights = (0.35, 0.35, 0.05, 0.10, 0.10, 0.05)
            else:
                wtype = "llm_inference"
                gpu_mem = rng.choice([16.0, 24.0])
                svc_s = rng.uniform(3.5, 11.5) if heavy_service else rng.uniform(1.8, 7.5)
                slo_s = rng.uniform(14.0, 30.0) if heavy_service else rng.uniform(10.0, 25.0)
                energy_kwh = svc_s * 0.00024
                weights = (0.28, 0.28, 0.18, 0.06, 0.14, 0.06)

            arrival_s = step * 60.0 + (k / max(1, n)) * 59.0
            reqs.append(
                AIRequest(
                    request_id=f"req_{seed}_{step}_{k}_{req_idx}",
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
                    weights=weights,
                )
            )
            req_idx += 1
    return reqs


def run_arm(
    arm: str,
    requests: list[AIRequest],
    ci: dict[str, list[float]],
    wi: dict[str, list[float]],
    seed: int,
    scenario: ScenarioName,
) -> dict[str, Any]:
    sites = build_federated_sites(ci, wi, 0, scenario=scenario)
    polled = scenario in ("volatile_congested", "alibaba_congested")
    sched = EcoTrustScheduler(
        sites,
        SchedulerConfig(arm=arm, seed=seed, polled_telemetry_mode=polled),  # type: ignore[arg-type]
    )

    stress_events = scenario in ("stress", "volatile_congested", "alibaba_congested")

    def env_lookup(site_id: str, exec_mid_s: float) -> tuple[float, float]:
        step_exec = max(0, min(1439, int(exec_mid_s // 60.0)))
        c_v, w_v, _, _, _ = _site_env_at_step(
            site_id, sites[site_id].spec.region, ci, wi, step_exec, stress_events
        )
        return c_v, w_v

    by_step: dict[int, list[AIRequest]] = {}
    for r in requests:
        by_step.setdefault(r.arrival_step, []).append(r)

    for step in range(1440):
        update_site_telemetry(sites, ci, wi, step, scenario=scenario)
        sched.sync_telemetry(step * 60.0)
        for req in by_step.get(step, []):
            sched.schedule_request(
                req,
                req.arrival_s,
                env_lookup=env_lookup if polled else None,
            )

    decs = sched.decisions
    completed = [d for d in decs if d.selected_site is not None]
    n_comp = len(completed)
    n_tot = len(decs)
    lats = np.array([d.total_latency_s for d in completed], dtype=float)
    q_waits = np.array([d.queue_wait_s for d in completed], dtype=float)
    total_c = float(sum(d.actual_carbon for d in completed))
    total_w = float(sum(d.actual_water for d in completed))
    total_cost = float(sum(d.cost for d in completed))
    slo_met = sum(1 for d in completed if d.slo_met)
    violations = sum(1 for d in completed if d.policy_violation)
    audit_ok, _ = sched.audit.verify_chain() if sched.audit else (False, "disabled")
    mae = sched.twin.mae_summary()

    return {
        "scenario": scenario,
        "arm": arm,
        "seed": seed,
        "total_requests": n_tot,
        "completed_requests": n_comp,
        "rejected_requests": n_tot - n_comp,
        "carbon_per_1k": round(total_c / max(1, n_comp) * 1000.0, 4),
        "water_per_1k": round(total_w / max(1, n_comp) * 1000.0, 4),
        "cost_per_1k": round(total_cost / max(1, n_comp) * 1000.0, 4),
        "mean_queue_wait_s": round(float(np.mean(q_waits)), 4) if n_comp else 0.0,
        "mean_latency_s": round(float(np.mean(lats)), 4) if n_comp else 0.0,
        "p50_latency_s": round(float(np.percentile(lats, 50)), 4) if n_comp else 0.0,
        "p95_latency_s": round(float(np.percentile(lats, 95)), 4) if n_comp else 0.0,
        "p99_latency_s": round(float(np.percentile(lats, 99)), 4) if n_comp else 0.0,
        "slo_attainment_pct": round(slo_met / max(1, n_tot) * 100.0, 3),
        "policy_violations": violations,
        "audit_verified": audit_ok,
        "audit_records": len(sched.audit.entries) if sched.audit else 0,
        "mae_carbon": round(mae["mae_carbon"], 6),
        "mae_water": round(mae["mae_water"], 6),
        "mae_queue_s": round(mae["mae_queue_s"], 4),
        "mean_decision_ms": round(float(np.mean(sched.decision_times_ms)), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ci_flat, wi_flat = load_real_env_series()
    ci_interp, wi_interp = load_interpolated_env_series(1440)
    borg_arrivals = load_arrival_counts(1440, "borg")
    alibaba_arrivals = load_arrival_counts(1440, "alibaba")
    seeds = [40, 41, 42, 43, 44]

    scenarios: list[ScenarioName] = ["normal", "stress", "volatile_congested", "alibaba_congested"]
    all_rows: list[dict[str, Any]] = []
    for sc_name in scenarios:
        ci_use, wi_use = (
            (ci_interp, wi_interp)
            if sc_name in ("volatile_congested", "alibaba_congested")
            else (ci_flat, wi_flat)
        )
        arr_use = alibaba_arrivals if sc_name == "alibaba_congested" else borg_arrivals
        for seed in seeds:
            reqs = generate_workload(arr_use, seed=seed, scenario=sc_name)
            print(f"Scenario={sc_name} seed={seed} requests={len(reqs)}", flush=True)
            for arm in ARMS:
                row = run_arm(arm, reqs, ci_use, wi_use, seed=seed, scenario=sc_name)
                all_rows.append(row)
                print(
                    f"  {arm:18s} | C/1k={row['carbon_per_1k']:8.3f} | W/1k={row['water_per_1k']:6.3f} "
                    f"| q={row['mean_queue_wait_s']:6.2f}s | p95={row['p95_latency_s']:6.2f}s "
                    f"| SLO={row['slo_attainment_pct']:6.2f}% | viol={row['policy_violations']:4d} | dec={row['mean_decision_ms']:.3f}ms",
                    flush=True,
                )

    runs_csv = OUT_DIR / "runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    df = pd.DataFrame(all_rows)
    num_cols = [
        "completed_requests",
        "rejected_requests",
        "carbon_per_1k",
        "water_per_1k",
        "cost_per_1k",
        "mean_queue_wait_s",
        "mean_latency_s",
        "p95_latency_s",
        "p99_latency_s",
        "slo_attainment_pct",
        "policy_violations",
        "mae_carbon",
        "mae_water",
        "mae_queue_s",
        "mean_decision_ms",
    ]
    summary = df.groupby(["scenario", "arm"], sort=False)[num_cols].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "summary_by_arm.csv")
    print(f"Saved {len(all_rows)} runs to {runs_csv}")


if __name__ == "__main__":
    main()
