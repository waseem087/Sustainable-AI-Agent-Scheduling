"""Generate uncluttered, publication-grade IEEE vector figures directly from hybrid CSV logs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = ROOT / "ecotrust_v2"
OUT = ROOT / "figures"

INK = "#142b40"
BLUE = "#245594"
GREEN = "#007159"
RUST = "#ae4a16"
AMBER = "#c47d0e"
SLATE = "#5c6f82"
PURPLE = "#6b4c9a"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": SLATE,
    "axes.titleweight": "bold",
    "axes.titlepad": 7,
    "axes.grid": True,
    "grid.color": "#dde4ea",
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
})

ECO = "A3_ecotrust_dt"


def save(fig, stem):
    OUT.mkdir(exist_ok=True, parents=True)
    for fmt in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{fmt}", bbox_inches="tight", pad_inches=0.05, dpi=320)
    plt.close(fig)


def architecture():
    """Fig. 0: Clean closed-loop EcoTrust scheduling pipeline with generous box padding."""
    fig, ax = plt.subplots(figsize=(7.45, 2.35))
    ax.set(xlim=(0, 12.8), ylim=(-0.48, 4.10))
    ax.axis("off")

    bw, bh = 3.62, 1.28

    def box(x, y, title, detail, tone, fill):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), bw, bh,
                boxstyle="round,pad=0.06,rounding_size=0.10",
                lw=1.05, ec=tone, fc=fill,
            )
        )
        ax.text(x + bw / 2, y + 0.92, title, ha="center", va="center", weight="bold", fontsize=7.5, color=tone)
        ax.text(x + bw / 2, y + 0.39, detail, ha="center", va="center", fontsize=6.6, color=INK, linespacing=1.28)

    def arrow(start, end, ls="-", color=INK):
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="-|>", lw=1.05, ls=ls, color=color, shrinkA=0, shrinkB=0),
        )

    blue_bg, mint_bg, rust_bg = "#f1f6fc", "#edf8f4", "#fff5ec"
    x1, x2, x3 = 0.15, 4.59, 9.03
    yt, yb = 2.62, 0.36
    box(x1, yt, "1. Request & Heartbeat", "Estimated runtime, deadline,\nobservable free slots & backlog", BLUE, blue_bg)
    box(x2, yt, "2. Fail-Closed Policy Gate", "Check residency, TEE, drought,\navailability & VRAM fit", BLUE, blue_bg)
    box(x3, yt, "3. Scale-Invariant Scorer", "Prefer deadline-feasible sites,\nminimize 5-term EcoScore", GREEN, mint_bg)

    box(x1, yb, "Local State Synchronizer", "Advance est. slots by $\\hat{T}_r$;\nreconcile every 60 s poll", GREEN, mint_bg)
    box(x2, yb, "Reject (Fail Closed)", "Only SLO screen can relax;\nhard governance never relaxes", RUST, rust_bg)
    box(x3, yb, "4. Dispatch & Audit Log", "Commit recheck, HMAC IDs,\nSHA-256 JSONL chain", BLUE, blue_bg)

    # Forward pipeline arrows
    arrow((x1 + bw + 0.08, yt + bh / 2), (x2 - 0.08, yt + bh / 2))
    arrow((x2 + bw + 0.08, yt + bh / 2), (x3 - 0.08, yt + bh / 2))
    # Gate -> Reject
    arrow((x2 + bw / 2, yt - 0.07), (x2 + bw / 2, yb + bh + 0.07), color=RUST)
    ax.text(x2 + bw / 2 + 0.14, 2.13, "No eligible site", va="center", ha="left", fontsize=6.8, color=RUST)
    # Reject -> Audit
    arrow((x2 + bw + 0.08, yb + bh / 2), (x3 - 0.08, yb + bh / 2), color=RUST)
    ax.text((x2 + bw + x3) / 2, yb + bh / 2 + 0.15, "Log", va="bottom", ha="center", fontsize=6.7, color=RUST)
    # Scorer -> Dispatch/Audit
    arrow((x3 + bw / 2, yt - 0.07), (x3 + bw / 2, yb + bh + 0.07), color=GREEN)
    ax.text(x3 + bw / 2 + 0.14, 2.13, "Selected ($i^*$)", va="center", ha="left", fontsize=6.8, color=GREEN)
    # State Sync -> Request/Heartbeat
    arrow((x1 + bw / 2, yb + bh + 0.07), (x1 + bw / 2, yt - 0.07), color=GREEN)
    ax.text(x1 + bw / 2 + 0.14, 2.13, "Predicted $\\hat{q}_i, \\hat{R}_i$", va="center", ha="left", fontsize=6.8, color=GREEN)
    # Clean bottom feedback loop: Dispatch -> Local State Synchronizer
    ax.plot([x3 + bw / 2, x3 + bw / 2, x1 + bw / 2, x1 + bw / 2],
            [yb - 0.07, -0.18, -0.18, yb - 0.07], ls="--", lw=0.95, color=SLATE)
    arrow((x1 + bw / 2, -0.18), (x1 + bw / 2, yb - 0.07), ls="--", color=SLATE)
    ax.text(x2 + bw / 2, -0.25, "Feedback: advance estimated slot by $\\hat{T}_r$ on placement $i^*$",
            ha="center", va="top", fontsize=6.8, color=SLATE)

    save(fig, "fig0_ecotrust_architecture")


def baseline():
    """Fig. 1: Wide 1x2 WaterWise reproduction audit (file-order shift & Alibaba capacity)."""
    b = pd.read_csv(ROOT / "baseline/baseline_summary.csv")
    fig, (a, c) = plt.subplots(1, 2, figsize=(7.15, 2.60), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14)
    for ax in (a, c):
        ax.grid(axis="x", visible=False)

    groups = b.query("trace=='borg' and seed==40 and threshold==0.5").pivot(
        index="optimizer", columns="trace_order", values="total_carbon"
    ).loc[["base", "waterwise"]]
    x = np.arange(2)
    b1 = a.bar(x - 0.19, groups["os_listdir"] / 1000.0, width=0.35, color=BLUE, label="os.listdir() order")
    b2 = a.bar(x + 0.19, groups["numeric_sorted"] / 1000.0, width=0.35, color=GREEN, label="Numeric sort")
    a.bar_label(b1, fmt="%.1f", padding=2.5, fontsize=7.3)
    a.bar_label(b2, fmt="%.1f", padding=2.5, fontsize=7.3)
    a.annotate("+9.6% shift", xy=(0.19, 52.0), xytext=(0.19, 60.5),
               ha="center", fontsize=7.3, weight="bold", color=RUST,
               arrowprops=dict(arrowstyle="-|>", lw=0.85, color=RUST))
    a.set(
        xticks=x, xticklabels=["Base", "WaterWise ($\\theta=0.5$)"],
        ylabel="Daily Carbon (kg CO$_2$e)", ylim=(0, 69),
        title="(a) Borg File-Order Shift (Seed 40)",
    )
    a.legend(loc="upper right", ncol=1)

    data = b.query("trace=='alibaba' and optimizer=='waterwise'").groupby("node_capacity").completed_jobs.mean()
    pct = data / 41170.0 * 100.0
    bars = c.bar(["cap = 35\n(Documented)", "cap = 260\n(Launcher Script)"], pct.values, width=0.44, color=[RUST, GREEN])
    labels = [f"{pct.iloc[0]:.1f}%\n({int(round(data.iloc[0])):,}/41,170)",
              f"{pct.iloc[1]:.1f}%\n({int(round(data.iloc[1])):,}/41,170)"]
    c.bar_label(bars, labels=labels, padding=3.5, fontsize=7.3)
    c.set(
        ylabel="Alibaba Day-1 Completions (%)", ylim=(0, 132),
        title="(b) Alibaba Node-Capacity Difference",
    )
    save(fig, "fig1_waterwise_baseline")


def footprint(borg):
    """Fig. 2: Wide 1x2 Borg carbon-water Pareto frontier & runtime-noise sensitivity."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.15, 2.72), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14)
    means = borg.groupby("arm").mean(numeric_only=True)

    points = [
        (ECO, "EcoTrust (A3)", "D", GREEN, 60, (10, -5), "left"),
        ("M0_milp_oracle", "M0 (MILP-1m)", "X", RUST, 52, (9, -3), "left"),
        ("B1_pol_local_count", "B1", "o", SLATE, 40, (9, -5), "left"),
        ("B1b_local_est", "B1b", "^", BLUE, 44, (-7, 7), "right"),
        ("B3_p2c_policy", "P2C (B3)", "v", PURPLE, 48, (0, -14), "center"),
        ("B2_jsq_policy", "JSQ (B2)", "s", AMBER, 46, (-8, -13), "right"),
    ]
    for arm, label, mk, col, sz, offset, ha in points:
        row = means.loc[arm]
        a.scatter(row.carbon_per_1k, row.water_per_1k, s=sz, c=col, marker=mk, zorder=4, edgecolors="white", linewidths=0.5)
        a.annotate(
            label, (row.carbon_per_1k, row.water_per_1k),
            xytext=offset, textcoords="offset points",
            fontsize=7.3, weight="bold" if arm == ECO else "normal",
            color=col if arm in (ECO, "M0_milp_oracle") else INK, ha=ha,
        )
    a.annotate("Lower is better", xy=(335, 54.18), xytext=(395, 54.12),
               fontsize=7.3, style="italic", color=GREEN,
               arrowprops=dict(arrowstyle="-|>", lw=0.95, color=GREEN))
    a.set(
        title="(a) Policy-Safe Carbon–Water Trade-Off (Borg)",
        xlabel="Operational Carbon (g CO$_2$e / 1k placements)",
        ylabel="Stress-Weighted Water (L / 1k)",
        xlim=(320, 505), ylim=(53.80, 60.00),
    )

    dur = pd.read_csv(DATA / "sensitivity_duration.csv")
    summary = dur.groupby("sigma_t").slo_over_admitted_pct.agg(["mean", "min", "max"])
    x = 100.0 * summary.index.to_numpy()
    b.fill_between(x, summary["min"], summary["max"], color=BLUE, alpha=0.14, label="10-day min–max range")
    b.plot(x, summary["mean"], "o-", color=BLUE, lw=1.6, ms=5, label="10-day mean SLO")
    for xi, yi in zip(x, summary["mean"]):
        b.annotate(f"{yi:.2f}%", (xi, yi), xytext=(0, 7), textcoords="offset points",
                   ha="center", fontsize=7.2, color=INK)
    b.set(
        xticks=x, ylim=(95.5, 100.6), xlim=(-8, 66),
        title="(b) EcoTrust Runtime-Noise Sensitivity",
        xlabel="Runtime Prediction Noise $\\sigma_T$ (%)",
        ylabel="Admitted-Request SLO (%)",
    )
    b.legend(loc="lower left")
    save(fig, "fig2_ecotrust_pareto")


def governance():
    """Fig. 3: Wide 1x2 Drought-transition probes (480/delay) & local decision/audit latency."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.65), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.16)
    for ax in (a, b):
        ax.grid(axis="x", visible=False)

    probes = pd.read_csv(DATA / "transition_probes.csv")
    same = probes[probes.propagation_ms == probes.quote_ms]
    rates = same.groupby(["propagation_ms", "recheck"]).violation.mean().unstack() * 100.0
    x = np.arange(len(rates))
    a.bar(x, rates[False], width=0.50, color=RUST, label="Without commit recheck")
    a.plot(x, rates[True], "D-", ms=5.5, lw=1.5, color=GREEN, zorder=5, label="With atomic commit recheck (0%)")
    for idx, val in enumerate(rates[False]):
        y_pos = val + (3.2 if val == 0 else 1.4)
        a.text(idx, y_pos, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.3, color=INK)
    a.set(
        title="(a) Drought-Transition Probes (480/setting)",
        xlabel="WAN Propagation & Quote Delay Each (ms)",
        ylabel="Policy Violations (% of probes)",
        ylim=(-2.5, 46), xticks=x, xticklabels=rates.index.astype(str),
    )
    a.legend(loc="upper left")

    io = pd.read_csv(DATA / "audit_io_overhead.csv")
    xi = np.arange(len(io))
    b1 = b.bar(xi - 0.19, io.median_ms, 0.35, label="Median", color=GREEN)
    b2 = b.bar(xi + 0.19, io.p99_ms, 0.35, label="99th percentile ($p_{99}$)", color=BLUE)
    b.bar_label(b1, fmt="%.3f", padding=2.5, fontsize=7.0)
    b.bar_label(b2, fmt="%.3f", padding=2.5, fontsize=7.0)
    b.set(
        xticks=xi, xticklabels=["In-Memory\nSHA-256", "Buffered\nJSONL", "Batched\nfsync / 100"],
        title="(b) Local Decision & Audit I/O (14,927 rec.)",
        ylabel="Decision Time (ms)", ylim=(0, 0.80),
    )
    b.legend(loc="upper left")
    save(fig, "fig3_policy_and_overhead")


def latency(borg, ali):
    """Fig. 4: Wide 1x2 Borg tail latency across comparators & Alibaba active-day p99 breakdown."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.70), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14)
    a.grid(axis="x", visible=False)

    order = [
        ("A2_current_policy", "A2\nPol-60s", "#9aa7b4"),
        ("B1_pol_local_count", "B1\nCnt", SLATE),
        ("M0_milp_oracle", "M0\n1-min", RUST),
        (ECO, "A3\nEcoTrust", GREEN),
        ("B1b_local_est", "B1b\nEst", BLUE),
        ("B3_p2c_policy", "B3\nP2C", PURPLE),
        ("B2_jsq_policy", "B2\nJSQ", AMBER),
    ]
    av = borg.groupby("arm").p99_latency_s.mean()
    vals = [av.loc[k] for k, _, _ in order]
    x = np.arange(len(order))
    bars = a.bar(x, vals, color=[c for _, _, c in order], width=0.60)
    a.bar_label(bars, fmt="%.1f", padding=2.5, fontsize=7.0)
    a.set(
        title="(a) Congested Borg Tail Latency (10 Days)",
        ylabel="Mean Block $p_{99}$ Latency (s)",
        ylim=(0, 182), xticks=x,
    )
    a.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.1)

    series = [
        (ECO, "EcoTrust (A3)", "D", GREEN),
        ("B1_pol_local_count", "LocalCnt (B1)", "o", SLATE),
        ("B3_p2c_policy", "P2C (B3)", "v", PURPLE),
        ("B2_jsq_policy", "JSQ (B2)", "s", AMBER),
    ]
    for arm, lbl, mk, col in series:
        dvals = ali[ali.arm == arm].groupby("day").p99_latency_s.mean()
        b.plot(dvals.index + 1, dvals.values, marker=mk, ms=4.2, lw=1.35, label=lbl, color=col)
    b.annotate("Day 1\n(302 active min)", xy=(1.08, 6200), xytext=(2.15, 1150),
               fontsize=7.2, color=RUST,
               arrowprops=dict(arrowstyle="-|>", lw=0.85, color=RUST))
    b.set(
        yscale="log", xticks=range(1, 9), ylim=(42, 22000),
        xlabel="Active Alibaba Day (Days 9–10 Zero-Padded)",
        ylabel="Mean Block $p_{99}$ (s, log scale)",
        title="(b) Alibaba Active-Day Tail Latency",
    )
    b.legend(loc="upper right", ncol=2, columnspacing=0.7, handletextpad=0.3, fontsize=7.2)
    save(fig, "fig4_volatile_congested")


def azure():
    """Fig. 5: Wide 1x2 Real Microsoft Azure LLM Trace (19,366 requests) with top shared legend."""
    az = pd.read_csv(DATA / "sensitivity_azure.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.14)
    for ax in (a, b):
        ax.grid(axis="x", visible=False)

    cfgs = [
        ("8site_78gpu_v50_causal", "8-Site Mod.\n($\\rho=0.38$)"),
        ("8site_23gpu_v100_causal", "8-Site Cong.\n($\\rho=0.785$)"),
        ("5site_17gpu_v150_causal", "5-Site Cloud\n($\\rho=0.83$)"),
        ("8site_23gpu_v100_biased128", "Biased 128\n($\\rho=0.785$)"),
    ]
    arms = [
        (ECO, "EcoTrust (A3)", GREEN),
        ("B1_pol_local_count", "LocalCnt (B1)", SLATE),
        ("B1b_local_est", "LocalEst (B1b)", BLUE),
        ("B3_p2c_policy", "P2C (B3)", PURPLE),
        ("B2_jsq_policy", "JSQ (B2)", AMBER),
    ]
    x = np.arange(len(cfgs))
    w = 0.155
    handles, labels = [], []
    for idx, (arm, lbl, col) in enumerate(arms):
        offset = (idx - 2.0) * w
        sub = az[az.arm == arm].set_index("config")
        c_vals = [sub.loc[c, "carbon_per_1k"] for c, _ in cfgs]
        s_vals = [sub.loc[c, "slo_over_admitted_pct"] for c, _ in cfgs]
        bar_a = a.bar(x + offset, c_vals, width=w * 0.90, color=col, label=lbl)
        b.bar(x + offset, s_vals, width=w * 0.90, color=col)
        handles.append(bar_a)
        labels.append(lbl)

    a.set(
        xticks=x, ylabel="Operational Carbon (g CO$_2$e / 1k)", ylim=(0, 290),
        title="(a) Azure LLM Trace Replay: Carbon Footprint",
    )
    a.set_xticklabels([lbl for _, lbl in cfgs], fontsize=7.2)

    b.set(
        xticks=x, ylabel="Admitted-Request SLO (%)", ylim=(0, 112),
        title="(b) Azure LLM Trace Replay: Admitted SLO",
    )
    b.set_xticklabels([lbl for _, lbl in cfgs], fontsize=7.2)

    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False,
               columnspacing=1.0, handletextpad=0.4, fontsize=7.5)
    save(fig, "fig5_azure_llm")


def main():
    frame = pd.read_csv(DATA / "runs_10day.csv")
    borg = frame[frame.scenario == "borg_congested"]
    ali = frame[frame.scenario == "alibaba_congested"]
    architecture()
    baseline()
    footprint(borg)
    governance()
    latency(borg, ali)
    azure()
    print("Generated all 6 polished IEEE figures (PDF + PNG) in", OUT)


if __name__ == "__main__":
    main()
