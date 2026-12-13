"""Ten-day Borg Congested privacy-tier mix sensitivity sweep.

Tests invariance of EcoTrust's fail-closed governance guarantees and carbon-water
efficiency across three regulatory workload compositions (Seed 40, 10 full days):
  - Public-Heavy    (55/25/15/5  Public/Internal/Confidential/Restricted)
  - Default         (35/30/25/10 Public/Internal/Confidential/Restricted)
  - Regulated-Heavy (10/20/50/20 Public/Internal/Confidential/Restricted)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from ecotrust_dt import AIRequest, EcoTrustScheduler, SchedulerConfig  # noqa: E402
from run_ecotrust_10day_suite import (  # noqa: E402
    OUT_DIR,
    _site_env,
    _summarize_decisions,
    build_sites,
    generate_day_workload,
    load_10day_arrivals,
    load_10day_env_and_drought,
)

PRIVACY_MIXES = {
    "Public-Heavy (55/25/15/5)": (0.55, 0.25, 0.15, 0.05),
    "Default (35/30/25/10)": (0.35, 0.30, 0.25, 0.10),
    "Regulated-Heavy (10/20/50/20)": (0.10, 0.20, 0.50, 0.20),
}

ARMS = ["A3_ecotrust_dt", "B1_pol_local_count", "A1_round_robin"]


def main() -> None:
    t0 = time.perf_counter()
    ci_all, wi_all, drought_all, _ = load_10day_env_and_drought(14400)
    borg_arr = load_10day_arrivals("borg", 14400)

    rows = []
    for mix_name, dc_w in PRIVACY_MIXES.items():
        for arm in ARMS:
            for day_idx in range(10):
                s0, s1 = day_idx * 1440, (day_idx + 1) * 1440
                ci_d = {k: v[s0:s1] for k, v in ci_all.items()}
                wi_d = {k: v[s0:s1] for k, v in wi_all.items()}
                dr_d = {k: v[s0:s1] for k, v in drought_all.items()}
                reqs = generate_day_workload(
                    borg_arr[s0:s1],
                    seed=40,
                    day_idx=day_idx,
                    scenario="borg_congested",
                    duration_noise_std=0.25,
                    dc_weights_override=dc_w,
                )
                by_step: dict[int, list[AIRequest]] = {}
                for r in reqs:
                    by_step.setdefault(r.arrival_step, []).append(r)

                sites = build_sites(ci_d, wi_d, dr_d, day_idx, congested=True)
                sched = EcoTrustScheduler(
                    sites,
                    SchedulerConfig(
                        arm=arm,
                        seed=4000 + day_idx,
                        polled_telemetry_mode=True,
                    ),
                )

                def env_fn(site_id: str, exec_mid_s: float) -> Tuple[float, float]:
                    st_s = max(0, min(1439, int(exec_mid_s // 60.0)))
                    c_v, w_v, _, _, _ = _site_env(
                        site_id, sites[site_id].spec.region, ci_d, wi_d, dr_d, st_s, day_idx
                    )
                    return c_v, w_v

                for step in range(1440):
                    for sid, st in sites.items():
                        c_v, w_v, av, dr, pm = _site_env(
                            sid, st.spec.region, ci_d, wi_d, dr_d, step, day_idx
                        )
                        st.carbon_intensity = c_v
                        st.water_intensity = w_v
                        st.available = av
                        st.drought_restricted = dr
                        st.price_multiplier = pm
                    sched.sync_telemetry(step * 60.0)
                    for req in by_step.get(step, []):
                        sched.schedule_request(req, req.arrival_s, env_lookup=env_fn)

                ok_chain, _ = sched.audit.verify_chain()
                row = _summarize_decisions(
                    "borg_congested",
                    arm,
                    day_idx,
                    40,
                    sched.decisions,
                    sched.decision_times_ms,
                    ok_chain,
                    sched.twin.mae_summary(),
                )
                row["privacy_mix"] = mix_name
                rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "sensitivity_privacy_mix.csv"
    df.to_csv(out_csv, index=False)

    summary = (
        df.groupby(["privacy_mix", "arm"], sort=False)[
            [
                "carbon_per_1k",
                "water_per_1k",
                "mean_queue_wait_s",
                "admission_rate_pct",
                "slo_over_admitted_pct",
                "policy_violations",
                "hardware_oom",
                "audit_verified",
            ]
        ]
        .mean()
        .round(3)
    )
    print(f"Completed {len(df)} runs in {time.perf_counter() - t0:.1f}s -> {out_csv}\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
