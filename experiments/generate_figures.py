"""Generate publication-grade IEEE figures directly from real experimental CSV logs."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"

SHORT_ARM = {
    "A1_round_robin": "A1",
    "A2_current_policy": "A2",
    "A3_ecotrust_dt": "A3",
    "A4_stale_dt": "A4s",
    "A4_noisy_dt": "A4n",
    "A5_carbon_only": "A5c",
    "A5_water_only": "A5w",
}

FULL_ARM = {
    "A1_round_robin": "A1 (Round-Robin)",
    "A2_current_policy": "A2 (Current)",
    "A3_ecotrust_dt": "A3 (EcoTrust-DT)",
    "A4_stale_dt": "A4s (Stale)",
    "A4_noisy_dt": "A4n (Noisy)",
    "A5_carbon_only": "A5c (C-Only)",
    "A5_water_only": "A5w (W-Only)",
}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.dpi": 300,
        }
    )

    # ------------------------------------------------------------------
    # Fig 1: WaterWise Baseline Reproduction (Threshold sweep + Multi-seed)
    # ------------------------------------------------------------------
    bdf = pd.read_csv(ROOT / "results" / "baseline" / "baseline_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65))

    ww_sweep = bdf[
        (bdf["trace"] == "borg")
        & (bdf["optimizer"] == "waterwise")
        & (bdf["seed"] == 40)
        & (bdf["trace_order"] == "os_listdir")
    ].sort_values("threshold")
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(
        ww_sweep["threshold"],
        ww_sweep["total_carbon"] / 1000.0,
        "o-",
        color="#1f77b4",
        label="Carbon ($\\times 10^3$)",
    )
    l2 = ax1_r.plot(
        ww_sweep["threshold"],
        ww_sweep["total_water"],
        "s--",
        color="#2ca02c",
        label="Water (units)",
    )
    ax1.set_xlabel("Delay Tolerance Threshold")
    ax1.set_ylabel("Total Carbon ($\\times 10^3$)", color="#1f77b4")
    ax1_r.set_ylabel("Total Water", color="#2ca02c")
    ax1.set_title("(a) WaterWise Delay-Threshold Sweep (Borg)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)

    ax2 = axes[1]
    groups = [
        ("Borg\nBase", bdf[(bdf["trace"] == "borg") & (bdf["optimizer"] == "base") & (bdf["trace_order"] == "os_listdir")]),
        ("Borg\nWaterWise", bdf[(bdf["trace"] == "borg") & (bdf["optimizer"] == "waterwise") & (bdf["threshold"] == 0.5) & (bdf["trace_order"] == "os_listdir")]),
        ("Alibaba\nBase", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "base")]),
        ("Alibaba\nWaterWise", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "waterwise") & (bdf["threshold"] == 0.5)]),
    ]
    x = np.arange(len(groups))
    c_means = [g[1]["carbon_per_job"].mean() for g in groups]
    c_stds = [g[1]["carbon_per_job"].std() for g in groups]
    ax2.bar(x, c_means, yerr=c_stds, capsize=3, color=["#7f7f7f", "#1f77b4", "#7f7f7f", "#1f77b4"], width=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylabel("Carbon per Completed Job")
    ax2.set_title("(b) Multi-Seed Baseline (Borg & Alibaba)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_waterwise_baseline.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_waterwise_baseline.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: EcoTrust-DT Carbon-Water Pareto & All-Regime Carbon Footprint
    # ------------------------------------------------------------------
    edf = pd.read_csv(ROOT / "results" / "ecotrust_dt" / "runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))

    ax = axes[0]
    vc_df = edf[(edf["scenario"] == "volatile_congested") & (edf["arm"] != "A1_round_robin")]
    agg = vc_df.groupby("arm", sort=False)[["carbon_per_1k", "water_per_1k"]].agg(["mean", "std"])
    colors = ["#ff7f0e", "#1f77b4", "#9467bd", "#8c564b", "#2ca02c", "#d62728"]
    markers = ["s", "o", "^", "D", "v", "P"]
    for idx, (arm, row) in enumerate(agg.iterrows()):
        ax.errorbar(
            row[("carbon_per_1k", "mean")],
            row[("water_per_1k", "mean")],
            xerr=row[("carbon_per_1k", "std")],
            yerr=row[("water_per_1k", "std")],
            fmt=markers[idx % len(markers)],
            markersize=5.5,
            capsize=3,
            color=colors[idx % len(colors)],
            label=FULL_ARM[arm],
        )
    ax.set_xlabel("Carbon per 1,000 Requests")
    ax.set_ylabel("Water per 1,000 Requests")
    ax.set_ylim(48.5, 57.5)
    ax.set_title("(a) Carbon–Water Frontier (Volatile–Congested)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.6, ncol=2, frameon=True)

    ax = axes[1]
    arms_order = list(SHORT_ARM.keys())
    x = np.arange(len(arms_order))
    w = 0.26
    norm_means = [edf[(edf["scenario"] == "normal") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    stress_means = [edf[(edf["scenario"] == "stress") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    vc_means = [edf[(edf["scenario"] == "volatile_congested") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    ax.bar(x - w, norm_means, w, label="Normal", color="#1f77b4")
    ax.bar(x, stress_means, w, label="Stress", color="#ff7f0e")
    ax.bar(x + w, vc_means, w, label="Volatile–Congested", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Carbon per 1,000 Requests")
    ax.set_title("(b) Carbon Footprint Across All Three Regimes")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ecotrust_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_ecotrust_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Policy Violations (All 3 Regimes) & Decision Overhead
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))
    ax = axes[0]
    viol_norm = [edf[(edf["scenario"] == "normal") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    viol_stress = [edf[(edf["scenario"] == "stress") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    viol_vc = [edf[(edf["scenario"] == "volatile_congested") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    ax.bar(x - w, viol_norm, w, label="Normal", color="#1f77b4")
    ax.bar(x, viol_stress, w, label="Stress", color="#ff7f0e")
    ax.bar(x + w, viol_vc, w, label="Volatile–Congested", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Mean Policy Violations / Run")
    ax.set_title("(a) Hard Policy Enforcement (0 in A2–A5w)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    ax = axes[1]
    oh_means = [edf[edf["arm"] == a]["mean_decision_ms"].mean() for a in arms_order]
    oh_stds = [edf[edf["arm"] == a]["mean_decision_ms"].std() for a in arms_order]
    ax.bar(x, oh_means, yerr=oh_stds, capsize=3, color="#2ca02c", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Mean Decision Time (ms)")
    ax.set_ylim(0, 0.165)
    ax.set_title("(b) Per-Request Scheduling Overhead")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_policy_and_overhead.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_policy_and_overhead.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Volatile & Congested Regime (A2 vs A3 vs A4s/A4n vs A5c/A5w)
    # ------------------------------------------------------------------
    vc = edf[edf["scenario"] == "volatile_congested"]
    vc_arms = [
        "A2_current_policy",
        "A3_ecotrust_dt",
        "A4_stale_dt",
        "A4_noisy_dt",
        "A5_carbon_only",
        "A5_water_only",
    ]
    vc_labels = ["A2\nCurr", "A3\nDT", "A4s\nStale", "A4n\nNoisy", "A5c\nC-Only", "A5w\nW-Only"]
    xv = np.arange(len(vc_arms))
    wv = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))

    ax = axes[0]
    p95_m = [vc[vc["arm"] == a]["p95_latency_s"].mean() for a in vc_arms]
    p95_s = [vc[vc["arm"] == a]["p95_latency_s"].std() for a in vc_arms]
    p99_m = [vc[vc["arm"] == a]["p99_latency_s"].mean() for a in vc_arms]
    p99_s = [vc[vc["arm"] == a]["p99_latency_s"].std() for a in vc_arms]
    ax.bar(xv - wv / 2, p95_m, wv, yerr=p95_s, capsize=2, label="$p_{95}$ Latency", color="#1f77b4")
    ax.bar(xv + wv / 2, p99_m, wv, yerr=p99_s, capsize=2, label="$p_{99}$ Latency", color="#d62728")
    ax.set_xticks(xv)
    ax.set_xticklabels(vc_labels)
    ax.set_ylabel("Tail Latency (s)")
    ax.set_ylim(0, 290)
    ax.set_title("(a) Tail Latency Under Congestion")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1]
    ax_r = ax.twinx()
    slo_m = [vc[vc["arm"] == a]["slo_attainment_pct"].mean() for a in vc_arms]
    slo_s = [vc[vc["arm"] == a]["slo_attainment_pct"].std() for a in vc_arms]
    c_m = [vc[vc["arm"] == a]["carbon_per_1k"].mean() for a in vc_arms]
    c_s = [vc[vc["arm"] == a]["carbon_per_1k"].std() for a in vc_arms]
    b1 = ax.bar(xv - wv / 2, slo_m, wv, yerr=slo_s, capsize=2, label="SLO Attainment (%)", color="#2ca02c")
    b2 = ax_r.bar(xv + wv / 2, c_m, wv, yerr=c_s, capsize=2, label="Carbon / 1k", color="#ff7f0e")
    ax.set_xticks(xv)
    ax.set_xticklabels(vc_labels)
    ax.set_ylabel("SLO Attainment (%)", color="#2ca02c")
    ax_r.set_ylabel("Carbon per 1,000 Req.", color="#ff7f0e")
    ax.set_ylim(75, 102)
    ax_r.set_ylim(0, 395)
    ax.set_title("(b) SLO Attainment & Carbon (Volatile–Congested)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend([b1, b2], ["SLO Attainment (%)", "Carbon / 1k"], loc="upper left", ncol=2, fontsize=6.6, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_volatile_congested.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_volatile_congested.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
