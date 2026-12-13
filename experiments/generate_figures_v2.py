"""Generate redesigned, publication-grade 8-page IEEE figures from 10-day & oracle CSV logs."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
PAPER_DIR = ROOT.parent  # c:\Users\DELL\Downloads\FA26_G32_7B
V2_DIR = ROOT / "results" / "ecotrust_v2"


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    if (PAPER_DIR / "main.tex").exists():
        shutil.copy2(pdf_path, PAPER_DIR / f"{stem}.pdf")
    plt.close(fig)


def _build_architecture_figure() -> None:
    """Render clean, full-width two-column planar EcoTrust architecture diagram (PDF Type-42 + 300-DPI PNG)."""
    fig, ax = plt.subplots(figsize=(7.15, 2.68))
    ax.set_xlim(-0.05, 10.05)
    ax.set_ylim(0.05, 4.52)
    ax.axis("off")

    def draw_box(
        x: float, y: float, w: float, h: float, title: str, subtitle: str,
        fc: str, ec: str, title_color: str = "#111827", ls: str = "-",
    ) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.35, linestyle=ls, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0, y + h * 0.74, title,
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=title_color, zorder=4,
        )
        ax.text(
            x + w / 2.0, y + h * 0.30, subtitle,
            ha="center", va="center", fontsize=7.8, color="#1f2937", linespacing=1.34, zorder=4,
        )

    def draw_arrow(
        p0: tuple[float, float], p1: tuple[float, float],
        color: str = "#1f2937", ls: str = "-", lw: float = 1.2, rad: float = 0.0,
    ) -> None:
        arr = FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>,head_length=4.8,head_width=2.8",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linestyle=ls, linewidth=lw, zorder=5,
        )
        ax.add_patch(arr)

    # Top row (y = 2.90 .. 4.05, h = 1.15)
    # 1. TL: AI Request r
    draw_box(
        0.15, 2.90, 2.65, 1.15,
        "1. AI-Agent Request $r$",
        "VRAM $m_r$, deadline $\\mathrm{SLO}_r$, est. $\\hat{T}_r$\nTier $d_r$, zones $R_r$, TEE flag $\\tau_r$",
        fc="#f3f4f6", ec="#4b5563",
    )
    # 2. TC: Two-Stage Fail-Closed Policy Gate
    draw_box(
        3.50, 2.90, 3.00, 1.15,
        "2. Fail-Closed Policy Gate",
        "$S_1(r): H(i,r) \\wedge G(i,r) \\wedge \\mathrm{SLO}(i,r)$\nIf $S_1=\\emptyset$, relax $\\mathrm{SLO}$ only $\\rightarrow S_2(r)$",
        fc="#eef2ff", ec="#3730a3", title_color="#1e1b4b",
    )
    # 3. TR: Scale-Invariant EcoScore
    draw_box(
        7.20, 2.90, 2.65, 1.15,
        "3. Scale-Invariant Score",
        "Fixed $(C_{\\max}, W_{\\max}, P_{\\max})$, $\\tilde{L}_{i,r}$\n$i^* = \\arg\\min_{S(r)}\\, \\mathrm{EcoScore}_{i,r}$",
        fc="#ecfdf5", ec="#047857", title_color="#064e3b",
    )

    # Bottom row (y = 0.72 .. 1.87, h = 1.15)
    # 4. BL: Decoupled State Synchronizer T
    draw_box(
        0.15, 0.72, 2.65, 1.15,
        "State Synchronizer $\\mathcal{T}$",
        "Local est. slots $\\{\\hat{t}_{i,k}\\}$ (no true $T_r$)\nMidpoint $\\Delta t_{i,r}$; 60 s poll + drought push",
        fc="#fffbeb", ec="#b45309", title_color="#78350f",
    )
    # 5. BC: Keyed HMAC-SHA256 Audit Log
    draw_box(
        3.50, 0.72, 3.00, 1.15,
        "5. Keyed HMAC-SHA256 Log",
        "$\\mathrm{HMAC}_K(r_{\\mathrm{id}})[:16]$ + $\\mathrm{prev\\_hash}$\nChained JSONL + batched $\\mathrm{fsync}$",
        fc="#fdf4ff", ec="#86198f", title_color="#581c87",
    )
    # 6. BR: GPU Cluster Dispatch & Execution
    draw_box(
        7.20, 0.72, 2.65, 1.15,
        "4. GPU Dispatch ($i^*$)",
        "Advance $\\mathcal{T}$ slot by $\\hat{T}_r$ (online)\nExecute on site $i^*$ with true $T_r$",
        fc="#eff6ff", ec="#1d4ed8", title_color="#1e3a8a",
    )

    # Planar, non-crossing arrows & labels (sized cleanly for 0.76\textwidth two-column IEEE display)
    # (a) Request -> Fail-Closed Gate
    draw_arrow((2.82, 3.48), (3.48, 3.48), color="#374151", lw=1.35)

    # (b) Fail-Closed Gate -> Scale-Invariant EcoScore (when S(r) != empty)
    draw_arrow((6.52, 3.48), (7.18, 3.48), color="#047857", lw=1.4)
    ax.text(6.85, 3.66, "$S(r)\\neq\\emptyset$", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#047857")

    # (c) Scale-Invariant EcoScore -> GPU Dispatch
    draw_arrow((8.52, 2.88), (8.52, 1.90), color="#1d4ed8", lw=1.4)
    ax.text(8.66, 2.39, "Best site $i^*$", ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1d4ed8")

    # (d) Fail-Closed Gate -> Keyed HMAC Audit Log (Fail-Closed Reject when S2(r) == empty)
    draw_arrow((5.00, 2.88), (5.00, 1.90), color="#b91c1c", ls="--", lw=1.35)
    rej_badge = FancyBboxPatch(
        (3.80, 2.21), 2.40, 0.36,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#fef2f2", edgecolor="#b91c1c", linewidth=1.0, linestyle="--", zorder=6,
    )
    ax.add_patch(rej_badge)
    ax.text(5.00, 2.39, "$S_2(r)=\\emptyset$: Fail-Closed Reject", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991b1b", zorder=7)

    # (e) GPU Dispatch -> Keyed HMAC Audit Log (Admitted placement record)
    draw_arrow((7.18, 1.30), (6.52, 1.30), color="#86198f", lw=1.35)
    ax.text(6.85, 1.47, "Log $i^*$", ha="center", va="bottom", fontsize=7.7, color="#6b21a8", fontweight="bold")

    # (f) State Synchronizer T -> Gate & EcoScore (pure orthogonal Manhattan routing, zero overlaps)
    ax.plot([1.48, 1.48, 3.14, 3.14, 3.44], [1.89, 2.39, 2.39, 3.12, 3.12], color="#b45309", lw=1.3, zorder=2)
    draw_arrow((3.32, 3.12), (3.49, 3.12), color="#b45309", lw=1.3)
    ax.text(
        2.30, 2.46, "$\\hat{q}_i$, live $G(i,r)$",
        ha="center", va="bottom", fontsize=7.7, color="#92400e", fontweight="bold",
    )

    # T -> EcoScore (clean top rail above Gate at y = 4.30 for projected CI, WI, R)
    ax.plot([0.15, 0.02, 0.02, 8.52, 8.52], [1.30, 1.30, 4.29, 4.29, 4.07], color="#b45309", lw=1.2, ls="-.", zorder=2)
    draw_arrow((8.52, 4.18), (8.52, 4.06), color="#b45309", lw=1.2)
    ax.text(5.00, 4.33, "Midpoint projections $(\\widehat{\\mathrm{CI}}_i, \\widehat{\\mathrm{WI}}_i, \\hat{q}_i, \\hat{p}_i, \\hat{R}_i)$ from $\\mathcal{T}$", ha="center", va="bottom", fontsize=7.8, color="#92400e", fontweight="bold")

    # (g) Bottom feedback rail: GPU Dispatch -> State Synchronizer T (est. T_hat slot advance + MAE feedback)
    ax.plot([8.52, 8.52, 1.48, 1.48], [0.70, 0.22, 0.22, 0.68], color="#1d4ed8", lw=1.25, ls=":", zorder=2)
    draw_arrow((1.48, 0.56), (1.48, 0.71), color="#1d4ed8", lw=1.25)
    ax.text(5.00, 0.26, "Advance local slot by $\\hat{T}_r$ (non-clairvoyant) + record $(C, W, q)$ MAE feedback", ha="center", va="bottom", fontsize=7.8, color="#1e3a8a", fontweight="bold")

    plt.tight_layout(pad=0.15)
    _save_both(fig, "fig0_ecotrust_architecture")


def main() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.4,
            "legend.fontsize": 6.6,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.4,
            "figure.dpi": 300,
        }
    )

    _build_architecture_figure()

    # ------------------------------------------------------------------
    # Fig 1: WaterWise Reproduction (Single-axis % savings + Borg/Alibaba audit)
    # ------------------------------------------------------------------
    bdf = pd.read_csv(ROOT / "results" / "baseline" / "baseline_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.25))

    borg_base = bdf[
        (bdf["trace"] == "borg") & (bdf["optimizer"] == "base") & (bdf["trace_order"] == "os_listdir")
    ]
    base_c = float(borg_base["total_carbon"].mean())
    base_w = float(borg_base["total_water"].mean())
    ww_sweep = bdf[
        (bdf["trace"] == "borg")
        & (bdf["optimizer"] == "waterwise")
        & (bdf["seed"] == 40)
        & (bdf["trace_order"] == "os_listdir")
    ].sort_values("threshold")

    c_sav = (1.0 - ww_sweep["total_carbon"] / base_c) * 100.0
    w_sav = (1.0 - ww_sweep["total_water"] / base_w) * 100.0

    ax1 = axes[0]
    ax1.plot(ww_sweep["threshold"], c_sav, "o-", color="#1f77b4", lw=1.6, ms=4.5, label="Carbon reduction (%)")
    ax1.plot(ww_sweep["threshold"], w_sav, "s--", color="#2ca02c", lw=1.6, ms=4.5, label="Water reduction (%)")
    ax1.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax1.set_ylim(10, 38)
    ax1.set_xlabel("Delay Tolerance Threshold ($\\theta$)")
    ax1.set_ylabel("Reduction vs. Base (%)")
    ax1.set_title("(a) Borg Delay Sweep (Shared Scale)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True)

    ax2 = axes[1]
    groups = [
        ("Borg\nBase\n(n=3)", borg_base),
        ("Borg\nWW\n(n=3)", bdf[(bdf["trace"] == "borg") & (bdf["optimizer"] == "waterwise") & (bdf["threshold"] == 0.5) & (bdf["trace_order"] == "os_listdir")]),
        ("Ali-35\nBase\n(n=3)", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "base") & (bdf["node_capacity"] == 35)]),
        ("Ali-35\nWW\n(n=3)", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "waterwise") & (bdf["node_capacity"] == 35)]),
        ("Ali-260\nBase\n(n=1)", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "base") & (bdf["node_capacity"] == 260)]),
        ("Ali-260\nWW\n(n=1)", bdf[(bdf["trace"] == "alibaba") & (bdf["optimizer"] == "waterwise") & (bdf["node_capacity"] == 260)]),
    ]
    x = np.arange(len(groups))
    c_means = [float(g[1]["carbon_per_job"].mean()) for g in groups]
    c_stds = [0.0 if len(g[1]) <= 1 else float(g[1]["carbon_per_job"].std()) for g in groups]
    ax2.bar(
        x, c_means, yerr=c_stds, capsize=2.5, width=0.56,
        color=["#7f7f7f", "#1f77b4", "#7f7f7f", "#ff7f0e", "#7f7f7f", "#2ca02c"],
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.8)
    ax2.set_ylabel("Carbon per Job (gCO$_2$e/job)")
    ax2.set_title("(b) Borg & Alibaba Capacity Audit")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    _save_both(fig, "fig1_waterwise_baseline")

    # ------------------------------------------------------------------
    # Load 10-day v2 outputs
    # ------------------------------------------------------------------
    df = pd.read_csv(V2_DIR / "runs_10day.csv")
    dur_df = pd.read_csv(V2_DIR / "sensitivity_duration.csv")
    io_df = pd.read_csv(V2_DIR / "audit_io_overhead.csv")

    bc = df[df["scenario"] == "borg_congested"]
    ac = df[df["scenario"] == "alibaba_congested"]

    # ------------------------------------------------------------------
    # Fig 2: Policy-Safe Carbon-Water Pareto (w/ MILP Oracle) & Duration-Error Sensitivity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35))
    ax = axes[0]
    pareto_arms = [
        ("M0_milp_oracle", "MILP-Oracle", "*", "#000000", 8.0),
        ("A3_ecotrust_dt", "EcoTrust", "o", "#1f77b4", 5.8),
        ("B1_pol_local_count", "Pol-LocalCnt", "s", "#ff7f0e", 5.0),
        ("B2_jsq_policy", "JSQ+Pol", "^", "#17becf", 5.2),
        ("B3_p2c_policy", "P2C+Pol", "D", "#e377c2", 4.8),
        ("A2_current_policy", "Pol-60sPoll", "X", "#9467bd", 5.2),
        ("A5_carbon_only", "C-Only", "v", "#2ca02c", 5.0),
        ("A5_water_only", "W-Only", "P", "#d62728", 5.0),
    ]
    for arm, lbl, mk, col, ms in pareto_arms:
        sub = bc[bc["arm"] == arm]
        if sub.empty:
            continue
        cm, cs = float(sub["carbon_per_1k"].mean()), float(sub["carbon_per_1k"].std()) / max(1.0, np.sqrt(len(sub))) * 1.96
        wm, ws = float(sub["water_per_1k"].mean()), float(sub["water_per_1k"].std()) / max(1.0, np.sqrt(len(sub))) * 1.96
        ax.errorbar(cm, wm, xerr=cs, yerr=ws, fmt=mk, color=col, markersize=ms, capsize=2.5, label=lbl, elinewidth=1.0)
    ax.set_xlabel("Carbon (gCO$_2$e / 1k Req.)")
    ax.set_ylabel("Water (L / 1k Req.)")
    ax.set_xlim(160, 505)
    ax.set_ylim(48.8, 63.0)
    ax.set_title("(a) 10-Day Policy-Safe Frontier (Borg Cong.)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(
        loc="lower left",
        fontsize=5.5,
        ncol=2,
        frameon=True,
        framealpha=0.92,
        handletextpad=0.35,
        columnspacing=0.65,
        borderpad=0.3,
    )

    # Panel (b): Service-time estimation error sweep (sigma_T = 0%..60%)
    ax = axes[1]
    sigmas = sorted(dur_df["sigma_t"].unique())
    q_m = [float(dur_df[dur_df["sigma_t"] == s]["mean_queue_wait_s"].mean()) for s in sigmas]
    q_ci = [float(dur_df[dur_df["sigma_t"] == s]["mean_queue_wait_s"].std()) / np.sqrt(10) * 1.96 for s in sigmas]
    slo_m = [float(dur_df[dur_df["sigma_t"] == s]["slo_over_admitted_pct"].mean()) for s in sigmas]
    slo_ci = [float(dur_df[dur_df["sigma_t"] == s]["slo_over_admitted_pct"].std()) / np.sqrt(10) * 1.96 for s in sigmas]
    pct_x = [int(round(s * 100)) for s in sigmas]

    slo_yerr = np.vstack([slo_ci, [min(ci, 100.0 - m) for m, ci in zip(slo_m, slo_ci)]])
    ax.errorbar(pct_x, slo_m, yerr=slo_yerr, fmt="o-", color="#1f77b4", lw=1.6, capsize=2.5, label="SLO|Admitted (%)")
    ax.set_xlabel("LLM Duration Estimation Error $\\sigma_T$ (%)")
    ax.set_ylabel("SLO over Admitted (%)", color="#1f77b4")
    ax.set_xticks(pct_x)
    ax.set_ylim(max(85.0, min(slo_m) - 2.0), 100.5)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax_r = ax.twinx()
    ax_r.errorbar(pct_x, q_m, yerr=q_ci, fmt="s--", color="#d62728", lw=1.4, capsize=2.5, label="Mean Queue (s)")
    ax_r.set_ylabel("Mean Queue Wait (s)", color="#d62728")
    ax_r.set_ylim(0.0, max(1.0, max(q_m) * 1.6))
    ax.set_title("(b) Robustness to Unknown LLM Runtimes")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=6.3, frameon=True)

    plt.tight_layout()
    _save_both(fig, "fig2_ecotrust_pareto")

    # ------------------------------------------------------------------
    # Fig 3: Governance Violation Breakdown (No Empty Zeros!) & Real Decision/I/O Overhead (Log)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.25))

    ax = axes[0]
    v_arms = [
        ("A1_round_robin", "A1\n(RR)"),
        ("A1b_dt_no_policy", "A1b\n(NoPol)"),
        ("A2_current_policy", "Pol-60s\n(Drift)"),
        ("A4_stale_dt", "Stale\n(Drift)"),
        ("A3_ecotrust_dt", "EcoTrust\n(Sync)"),
    ]
    vx = np.arange(len(v_arms))
    res_v = [float(bc[bc["arm"] == a]["viol_residency"].mean()) for a, _ in v_arms]
    att_v = [float(bc[bc["arm"] == a]["viol_attestation"].mean()) for a, _ in v_arms]
    drt_v = [float(bc[bc["arm"] == a]["viol_drought"].mean()) for a, _ in v_arms]
    ax.bar(vx, res_v, 0.55, label="Residency", color="#d62728")
    ax.bar(vx, att_v, 0.55, bottom=res_v, label="Missing TEE", color="#ff7f0e")
    ax.bar(vx, drt_v, 0.55, bottom=np.array(res_v) + np.array(att_v), label="Aqueduct Drought", color="#9467bd")
    for idx_i, (rv, av, dv) in enumerate(zip(res_v, att_v, drt_v)):
        tot = rv + av + dv
        lbl_txt = "0.0" if tot < 0.05 else (f"{tot:.1f}" if tot < 10.0 else f"{tot:.0f}")
        ax.text(idx_i, tot + max(res_v) * 0.03, lbl_txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(vx)
    ax.set_xticklabels([lbl for _, lbl in v_arms], fontsize=6.8)
    ax.set_ylabel("Predicate Breaches / Day")
    ax.set_ylim(0, max(np.array(res_v) + np.array(att_v) + np.array(drt_v)) * 1.18)
    ax.set_title("(a) Governance Breaches by Predicate (Borg)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=6.0, frameon=True)

    # Panel (b): Log-scale Per-Request Latency (Online + Disk I/O vs. MILP Oracles)
    import json
    meta = json.loads((V2_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    ax = axes[1]
    mem_med = float(io_df[io_df["mode"] == "memory"]["median_ms"].iloc[0])
    mem_p99 = float(io_df[io_df["mode"] == "memory"]["p99_ms"].iloc[0])
    buf_med = float(io_df[io_df["mode"] == "buffered"]["median_ms"].iloc[0])
    buf_p99 = float(io_df[io_df["mode"] == "buffered"]["p99_ms"].iloc[0])
    fsy_med = float(io_df[io_df["mode"] == "fsync"]["median_ms"].iloc[0])
    fsy_p99 = float(io_df[io_df["mode"] == "fsync"]["p99_ms"].iloc[0])
    orc_med = float(bc[bc["arm"] == "M0_milp_oracle"]["median_decision_ms"].mean())
    orc_p99 = float(bc[bc["arm"] == "M0_milp_oracle"]["p99_decision_ms"].mean())
    cbc_med = float(meta["cbc_med_ms_per_req"])
    cbc_p99 = float(meta["cbc_p99_ms_per_req"])

    oh_labels = ["EcoTrust\n(RAM)", "EcoTrust\n(JSONL)", "EcoTrust\n(fsync)", "MILP\n(HiGHS)", "MILP\n(CBC)"]
    meds = [mem_med, buf_med, fsy_med, orc_med, cbc_med]
    p99s = [mem_p99, buf_p99, fsy_p99, orc_p99, cbc_p99]
    ox = np.arange(len(oh_labels))
    bw = 0.36
    ax.bar(ox - bw / 2, meds, bw, label="Median (ms)", color="#2ca02c")
    ax.bar(ox + bw / 2, p99s, bw, label="$p_{99}$ (ms)", color="#1f77b4")
    ax.set_yscale("log")
    ax.set_xticks(ox)
    ax.set_xticklabels(oh_labels, fontsize=6.6)
    ax.set_ylabel("Decision Latency (ms, log)")
    ax.set_ylim(0.05, 80.0)
    ax.set_title("(b) Online + Audit I/O vs. MILP Solvers")
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=6.0, frameon=True)

    plt.tight_layout()
    _save_both(fig, "fig3_policy_and_overhead")

    # ------------------------------------------------------------------
    # Fig 4: Congested Tail Latency & Split SLO-over-Admitted (Borg vs Alibaba)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.30))
    cmp_arms = [
        ("M0_milp_oracle", "MILP\nOracle"),
        ("A3_ecotrust_dt", "EcoTrust"),
        ("B1_pol_local_count", "Local\nCnt"),
        ("B2_jsq_policy", "JSQ\n+Pol"),
        ("B3_p2c_policy", "P2C\n+Pol"),
        ("A2_current_policy", "Pol-60s"),
        ("A4_stale_dt", "Stale"),
    ]
    cx = np.arange(len(cmp_arms))
    cw = 0.36

    ax = axes[0]
    p95_m = [float(bc[bc["arm"] == a]["p95_latency_s"].mean()) for a, _ in cmp_arms]
    p95_e = [float(bc[bc["arm"] == a]["p95_latency_s"].std()) / np.sqrt(max(1, len(bc[bc["arm"] == a]))) * 1.96 for a, _ in cmp_arms]
    p99_m = [float(bc[bc["arm"] == a]["p99_latency_s"].mean()) for a, _ in cmp_arms]
    p99_e = [float(bc[bc["arm"] == a]["p99_latency_s"].std()) / np.sqrt(max(1, len(bc[bc["arm"] == a]))) * 1.96 for a, _ in cmp_arms]
    ax.bar(cx - cw / 2, p95_m, cw, yerr=p95_e, capsize=2, label="$p_{95}$ Latency", color="#1f77b4")
    ax.bar(cx + cw / 2, p99_m, cw, yerr=p99_e, capsize=2, label="$p_{99}$ Latency", color="#d62728")
    ax.set_yscale("log")
    ax.set_ylim(30, 1400)
    ax.set_xticks(cx)
    ax.set_xticklabels([l for _, l in cmp_arms], fontsize=6.6)
    ax.set_ylabel("Tail Latency (s, log)")
    ax.set_title("(a) Borg Congested 10-Day Tail Latency")
    ax.grid(True, axis="y", which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=6.2, frameon=True)

    ax = axes[1]
    sb_m = [float(bc[bc["arm"] == a]["slo_over_admitted_pct"].mean()) for a, _ in cmp_arms]
    sb_e = [float(bc[bc["arm"] == a]["slo_over_admitted_pct"].std()) / np.sqrt(max(1, len(bc[bc["arm"] == a]))) * 1.96 for a, _ in cmp_arms]
    sa_m = [float(ac[ac["arm"] == a]["slo_over_admitted_pct"].mean()) for a, _ in cmp_arms]
    sa_e = [float(ac[ac["arm"] == a]["slo_over_admitted_pct"].std()) / np.sqrt(max(1, len(ac[ac["arm"] == a]))) * 1.96 for a, _ in cmp_arms]
    sb_yerr = np.vstack([sb_e, [min(e, 100.0 - m) for m, e in zip(sb_m, sb_e)]])
    sa_yerr = np.vstack([sa_e, [min(e, 100.0 - m) for m, e in zip(sa_m, sa_e)]])
    ax.bar(cx - cw / 2, sb_m, cw, yerr=sb_yerr, capsize=2, label="Borg Congested", color="#2ca02c")
    ax.bar(cx + cw / 2, sa_m, cw, yerr=sa_yerr, capsize=2, label="Alibaba Congested", color="#9467bd")
    ax.set_xticks(cx)
    ax.set_xticklabels([l for _, l in cmp_arms], fontsize=6.6)
    ax.set_ylabel("SLO over Admitted (%)")
    ax.set_ylim(0, 115)
    ax.set_title("(b) SLO Attainment over Admitted Requests")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", ncol=2, fontsize=6.2, frameon=True)

    plt.tight_layout()
    _save_both(fig, "fig4_volatile_congested")
    print("Generated all 5 redesigned IEEE figures in", FIG_DIR, "and synced to", PAPER_DIR)


if __name__ == "__main__":
    main()
