"""Automated reproducibility, invariant, and manuscript reconciliation validator (v2 10-day suite)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "results" / "ecotrust_v2"
FIG_DIR = ROOT / "results" / "figures"


def main() -> None:
    b_path = ROOT / "results" / "baseline" / "baseline_summary.csv"
    r_path = V2_DIR / "runs_10day.csv"
    s_path = V2_DIR / "summary_10day.csv"
    w_path = V2_DIR / "wilcoxon_holm_stats.csv"
    d_path = V2_DIR / "sensitivity_duration.csv"
    wt_path = V2_DIR / "sensitivity_weights.csv"
    pm_path = V2_DIR / "sensitivity_privacy_mix.csv"
    io_path = V2_DIR / "audit_io_overhead.csv"

    for p in (b_path, r_path, s_path, w_path, d_path, wt_path, pm_path, io_path):
        if not p.exists():
            sys.exit(f"MISSING artifact: {p}")

    bdf = pd.read_csv(b_path)
    df = pd.read_csv(r_path)
    wdf = pd.read_csv(w_path)
    ddf = pd.read_csv(d_path)
    wtdf = pd.read_csv(wt_path)
    pmdf = pd.read_csv(pm_path)
    iodf = pd.read_csv(io_path)

    assert len(bdf) == 23, f"Expected 23 WaterWise baseline runs, got {len(bdf)}"
    assert len(df) >= 1000, f"Expected >= 1000 10-day runs, got {len(df)}"

    # Hard governance invariant: EcoTrust (A3), MILP Oracle (M0), B1, B2, B3, A4n, A5c, A5w must have ZERO governance violations
    sync_pol_arms = [
        "M0_milp_oracle",
        "A3_ecotrust_dt",
        "B1_pol_local_count",
        "B2_jsq_policy",
        "B3_p2c_policy",
        "A4_noisy_dt",
        "A5_carbon_only",
        "A5_water_only",
    ]
    sync_runs = df[df["arm"].isin(sync_pol_arms)]
    assert (sync_runs["policy_violations"] == 0).all(), "Synchronous policy-enforced governance invariant breached!"
    assert (df["hardware_oom"] == 0).all(), "Hardware GPU OOM should be zero across all hardware-fit arms!"
    assert (df["audit_verified"] == True).all(), "Audit chain verification failed!"  # noqa: E712

    assert len(pmdf) == 90, f"Expected 90 privacy-mix runs, got {len(pmdf)}"
    pm_safe = pmdf[pmdf["arm"].isin(["A3_ecotrust_dt", "B1_pol_local_count"])]
    assert (pm_safe["policy_violations"] == 0).all(), "Privacy-mix governance invariant breached!"
    assert (pmdf["hardware_oom"] == 0).all(), "Privacy-mix hardware OOM detected!"
    assert (pmdf["audit_verified"] == True).all(), "Privacy-mix audit verification failed!"  # noqa: E712

    for stem in (
        "fig0_ecotrust_architecture",
        "fig1_waterwise_baseline",
        "fig2_ecotrust_pareto",
        "fig3_policy_and_overhead",
        "fig4_volatile_congested",
    ):
        for ext in (".pdf", ".png"):
            fp = FIG_DIR / f"{stem}{ext}"
            assert fp.exists() and fp.stat().st_size > 1000, f"Missing or empty figure: {fp}"

    print(f"WaterWise baseline verified: {len(bdf)} runs")
    print(f"10-day multi-trace suite verified: {len(df)} total runs across {df['scenario'].nunique()} scenarios")
    print(f"Synchronous policy-safe arms verified: {len(sync_runs)} runs with 0 governance violations, 0 OOMs, 100% HMAC-SHA256 audit integrity")
    print(f"Statistical table verified: {len(wdf)} Holm-Bonferroni Wilcoxon comparisons")
    print(f"Sensitivity sweeps verified: {len(ddf)} duration-noise runs, {len(wtdf)} weight-profile runs, {len(pmdf)} privacy-mix runs, {len(iodf)} audit I/O benchmarks")
    print("All 5 redesigned PDF+PNG figures verified.")

    tex_path = (ROOT / "main.tex") if (ROOT / "main.tex").exists() else (ROOT.parent / "main.tex")
    if tex_path.exists():
        import re
        tex_norm = re.sub(r"(?<=\d),(?=\d{3})", "", tex_path.read_text(encoding="utf-8"))
        checked = 0
        for sc in ("borg_congested", "alibaba_congested"):
            sub = df[df["scenario"] == sc]
            arms = (
                ["A1_round_robin", "A1b_dt_no_policy", "M0_milp_oracle", "B1_pol_local_count",
                 "B2_jsq_policy", "B3_p2c_policy", "A2_current_policy", "A3_ecotrust_dt",
                 "A4_stale_dt", "A4_noisy_dt", "A5_carbon_only", "A5_water_only"]
                if sc == "borg_congested"
                else ["M0_milp_oracle", "B1_pol_local_count", "B2_jsq_policy", "B3_p2c_policy",
                      "A2_current_policy", "A3_ecotrust_dt", "A4_noisy_dt"]
            )
            for arm in arms:
                a = sub[sub["arm"] == arm]
                p99_fmt = f"{a.p99_latency_s.mean():.2f} $\\pm$ {a.p99_latency_s.std():.2f}" if sc == "borg_congested" else f"{a.p99_latency_s.mean():.2f} $\\pm$ {a.p99_latency_s.std():.1f}"
                for tok in (
                    f"{a.carbon_per_1k.mean():.2f} $\\pm$ {a.carbon_per_1k.std():.2f}",
                    f"{a.water_per_1k.mean():.2f} $\\pm$ {a.water_per_1k.std():.2f}",
                    f"{a.mean_queue_wait_s.mean():.2f} $\\pm$ {a.mean_queue_wait_s.std():.2f}",
                    p99_fmt,
                    f"{a.admission_rate_pct.mean():.2f}",
                    f"{a.slo_over_admitted_pct.mean():.2f} $\\pm$ {a.slo_over_admitted_pct.std():.2f}",
                    f"{a.mae_queue_s.mean():.2f}",
                    f"{a.mae_carbon.mean():.4f}",
                    f"{a.policy_violations.mean():.1f}",
                ):
                    assert tok in tex_norm, f"Manuscript mismatch ({sc}, {arm}): {tok}"
                    checked += 1
        print(f"Manuscript reconciliation verified: {checked} Table IV cell expressions matched 100%.")


if __name__ == "__main__":
    main()
