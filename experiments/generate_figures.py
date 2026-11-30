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
    "A1b_dt_no_policy": "A1b",
    "A2_current_policy": "A2",
    "A3_ecotrust_dt": "A3",
    "A4_stale_dt": "A4s",
    "A4_noisy_dt": "A4n",
    "A5_carbon_only": "A5c",
    "A5_water_only": "A5w",
}

FULL_ARM = {
    "A1_round_robin": "A1 (RR)",
    "A1b_dt_no_policy": "A1b (DT-NoPol)",
    "A2_current_policy": "A2 (Pol-Curr)",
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
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.8,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "figure.dpi": 300,
        }
    )

    # ------------------------------------------------------------------
    # Fig 1: WaterWise Baseline Reproduction (Threshold sweep + Borg & Alibaba cap=35 vs 260)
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
        label="Carbon ($\\times 10^3$ gCO$_2$e)",
    )
    l2 = ax1_r.plot(
        ww_sweep["threshold"],
        ww_sweep["total_water"],
        "s--",
        color="#2ca02c",
        label="Water (L)",
    )
    ax1.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax1.set_xlabel("Delay Tolerance Threshold ($\\theta$)")
    ax1.set_ylabel("Total Carbon ($\\times 10^3$ gCO$_2$e)", color="#1f77b4")
    ax1_r.set_ylabel("Total Water (L)", color="#2ca02c")
    ax1.set_title("(a) WaterWise Delay-Threshold Sweep (Borg)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)

    ax2 = axes[1]
    groups = [
        ("Borg\nBase", bdf[(bdf["trace"] == "borg") & (bdf["optimizer"] == "base") & (bdf["trace_order"] == "os_listdir")]),
        ("Borg\nWW", bdf[(bdf["trace"] == "borg") & (bdf["optimizer"] == "waterwise") & (bdf["threshold"] == 0.5) & (bdf["trace_order"] == "os_listdir")]),
        ("Ali-35\nBase", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "base") & (bdf["node_capacity"] == 35)]),
        ("Ali-35\nWW", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "waterwise") & (bdf["node_capacity"] == 35)]),
        ("Ali-260\nBase", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "base") & (bdf["node_capacity"] == 260)]),
        ("Ali-260\nWW", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "waterwise") & (bdf["node_capacity"] == 260)]),
    ]
    x = np.arange(len(groups))
    c_means = [g[1]["carbon_per_job"].mean() for g in groups]
    c_stds = [0.0 if len(g[1]) <= 1 else float(g[1]["carbon_per_job"].std()) for g in groups]
    ax2.bar(
        x,
        c_means,
        yerr=c_stds,
        capsize=2.5,
        color=["#7f7f7f", "#1f77b4", "#7f7f7f", "#ff7f0e", "#7f7f7f", "#2ca02c"],
        width=0.58,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.2)
    ax2.set_ylabel("Carbon per Job (gCO$_2$e/job)")
    ax2.set_title("(b) Borg & Alibaba (cap=35 vs. cap=260)")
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
    vc_df = edf[
        (edf["scenario"] == "volatile_congested")
        & (~edf["arm"].isin(["A1_round_robin", "A1b_dt_no_policy"]))
    ]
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
    ax.set_xlabel("Carbon (gCO$_2$e / 1k Req.)")
    ax.set_ylabel("Water (L / 1k Req.)")
    ax.set_ylim(48.5, 57.5)
    ax.set_title("(a) Policy-Safe Frontier (Borg Congested)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.4, ncol=2, frameon=True)

    ax = axes[1]
    arms_order = list(SHORT_ARM.keys())
    x = np.arange(len(arms_order))
    w = 0.20
    norm_m = [edf[(edf["scenario"] == "normal") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    stress_m = [edf[(edf["scenario"] == "stress") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    vc_m = [edf[(edf["scenario"] == "volatile_congested") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    ac_m = [edf[(edf["scenario"] == "alibaba_congested") & (edf["arm"] == a)]["carbon_per_1k"].mean() for a in arms_order]
    ax.bar(x - 1.5 * w, norm_m, w, label="Normal (Borg)", color="#1f77b4")
    ax.bar(x - 0.5 * w, stress_m, w, label="Stress (Borg)", color="#ff7f0e")
    ax.bar(x + 0.5 * w, vc_m, w, label="Congested (Borg)", color="#d62728")
    ax.bar(x + 1.5 * w, ac_m, w, label="Congested (Alibaba)", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Carbon (gCO$_2$e / 1k Req.)")
    ax.set_ylim(0, 1140)
    ax.set_title("(b) Carbon Across Borg & Alibaba Regimes")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.3, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ecotrust_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_ecotrust_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Policy Violations (2x2 Ablation Proof) & Decision Overhead
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))
    ax = axes[0]
    v_norm = [edf[(edf["scenario"] == "normal") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    v_vc = [edf[(edf["scenario"] == "volatile_congested") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    v_ac = [edf[(edf["scenario"] == "alibaba_congested") & (edf["arm"] == a)]["policy_violations"].mean() for a in arms_order]
    w3 = 0.25
    ax.bar(x - w3, v_norm, w3, label="Normal (Borg)", color="#1f77b4")
    ax.bar(x, v_vc, w3, label="Congested (Borg)", color="#d62728")
    ax.bar(x + w3, v_ac, w3, label="Congested (Alibaba)", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Mean Policy Violations / Run")
    ax.set_title("(a) Policy Violations (A1 & A1b vs. 0 in A2–A5w)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.5, frameon=True)

    ax = axes[1]
    oh_means = [edf[edf["arm"] == a]["mean_decision_ms"].mean() for a in arms_order]
    oh_stds = [edf[edf["arm"] == a]["mean_decision_ms"].std() for a in arms_order]
    ax.bar(x, oh_means, yerr=oh_stds, capsize=2.5, color="#2ca02c", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_ARM[a] for a in arms_order])
    ax.set_ylabel("Mean Decision Time (ms)")
    ax.set_ylim(0, 0.21)
    ax.set_title("(b) Per-Request Scheduling Overhead")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_policy_and_overhead.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_policy_and_overhead.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Borg & Alibaba Congested Regimes (Tail Latency & SLO Attainment)
    # ------------------------------------------------------------------
    vc = edf[edf["scenario"] == "volatile_congested"]
    ac = edf[edf["scenario"] == "alibaba_congested"]
    pol_arms = [
        "A2_current_policy",
        "A3_ecotrust_dt",
        "A4_stale_dt",
        "A4_noisy_dt",
        "A5_carbon_only",
        "A5_water_only",
    ]
    pol_labels = ["A2\nCurr", "A3\nDT", "A4s\nStale", "A4n\nNoisy", "A5c\nC-Only", "A5w\nW-Only"]
    xv = np.arange(len(pol_arms))
    wv = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))

    ax = axes[0]
    p95_m = [vc[vc["arm"] == a]["p95_latency_s"].mean() for a in pol_arms]
    p95_s = [vc[vc["arm"] == a]["p95_latency_s"].std() for a in pol_arms]
    p99_m = [vc[vc["arm"] == a]["p99_latency_s"].mean() for a in pol_arms]
    p99_s = [vc[vc["arm"] == a]["p99_latency_s"].std() for a in pol_arms]
    ax.bar(xv - wv / 2, p95_m, wv, yerr=p95_s, capsize=2, label="$p_{95}$ Latency", color="#1f77b4")
    ax.bar(xv + wv / 2, p99_m, wv, yerr=p99_s, capsize=2, label="$p_{99}$ Latency", color="#d62728")
    ax.set_xticks(xv)
    ax.set_xticklabels(pol_labels)
    ax.set_ylabel("Tail Latency (s)")
    ax.set_ylim(0, 290)
    ax.set_title("(a) Borg Congested Tail Latency")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1]
    slo_borg_m = [vc[vc["arm"] == a]["slo_attainment_pct"].mean() for a in pol_arms]
    slo_borg_s = [vc[vc["arm"] == a]["slo_attainment_pct"].std() for a in pol_arms]
    slo_ali_m = [ac[ac["arm"] == a]["slo_attainment_pct"].mean() for a in pol_arms]
    slo_ali_s = [ac[ac["arm"] == a]["slo_attainment_pct"].std() for a in pol_arms]
    ax.bar(xv - wv / 2, slo_borg_m, wv, yerr=slo_borg_s, capsize=2, label="Borg Congested", color="#2ca02c")
    ax.bar(xv + wv / 2, slo_ali_m, wv, yerr=slo_ali_s, capsize=2, label="Alibaba Congested", color="#9467bd")
    ax.set_xticks(xv)
    ax.set_xticklabels(pol_labels)
    ax.set_ylabel("SLO Attainment (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(b) SLO Attainment (Borg vs. Alibaba)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_volatile_congested.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_volatile_congested.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
