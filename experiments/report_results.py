"""Regenerate manuscript text, table cells and paired ablations from saved runs."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

from run_ecotrust_10day_suite import (
    OUT_DIR, ROOT, _compute_stats_on_frame, generate_day_workload,
    load_10day_arrivals, site_specs,
)

TABLES = ROOT / "results/metrics"
BORG = "borg_congested"
ALI = "alibaba_congested"
ECO = "A3_ecotrust_dt"
B1 = "B1_pol_local_count"
B1B = "B1b_local_est"
JSQ = "B2_jsq_policy"
P2C = "B3_p2c_policy"
M0 = "M0_milp_oracle"
M1 = "M1_milp_10min"
NONE = "A3_no_midpoint"
MID = "A3_midpoint_only"
QUEUE = "A3_queue_only"
LABELS = {
    "A1_round_robin": "A1 (RR)", "A1b_dt_no_policy": "A1b (NoPol)",
    M0: "M0 (1 min)", M1: "M1 (10 min)",
    B1: "B1 (LocalCnt)", B1B: "B1b (LocalEst)", JSQ: "B2 (JSQ)", P2C: "B3 (P2C)",
    "A2_current_policy": "A2 (Pol-60s)", NONE: "A3n (slots)",
    MID: "Slots + midpoint", QUEUE: "Slots + cushion", ECO: "A3 (EcoTrust)",
    "A4_stale_dt": "A4s (Stale)", "A4_noisy_dt": "A4n (Noisy)",
    "A5_carbon_only": "A5c (C-Only)", "A5_water_only": "A5w (W-Only)",
}
METRICS = ["carbon_per_1k", "water_per_1k", "mean_queue_wait_s", "p99_latency_s",
           "admission_rate_pct", "slo_over_admitted_pct", "effective_goodput_pct", "policy_violations"]


def load(name):
    return pd.read_csv(OUT_DIR / (name + ".csv"))


def table_row(label, row):
    return " & ".join([label] + [f"{row[k]:,.2f}" for k in METRICS]) + r"\\"


def placement(data):
    lines = []
    averages = data.groupby(["scenario","arm"])[METRICS].mean()
    for scenario, label in [(BORG, "Borg, 30 blocks (M1 uses ten seed-40 days)"),
                            (ALI, "Alibaba, 24 blocks")]:
        lines.extend(["% [NEW-TEXT-REVIEW]", r"\multicolumn{9}{l}{\textit{" + label + r"}}\\"])
        for arm, name in LABELS.items():
            if (scenario, arm) not in averages.index:
                continue
            lines.append(table_row(name, averages.loc[(scenario, arm)]))
            if arm.startswith("A1"):
                lines.append(table_row(name + " matched", averages.loc[(scenario + "_loadmatched",arm)]))
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def paired(stats):
    indexed = stats.set_index(["scenario","baseline","metric"])
    lines = []
    for sc, label in [(BORG,"Borg"),(ALI,"Alibaba")]:
        for arm, short in [(B1,"B1"),(B1B,"B1b"),(JSQ,"B2"),(P2C,"B3")]:
            fields = [label, short]
            for metric in METRICS[:2]:
                r = indexed.loc[(sc,arm,metric)]
                fields += [f"{r.mean_diff:.2f} [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]",
                           f"{r.hedges_g:.2f}", f"{r.p_holm:.3f}", f"{r.p_holm_scenario:.3f}"]
            lines.append(" & ".join(fields) + r"\\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def day_tables(stats):
    """Full day-level results for all six outcomes, including the Alibaba panel."""
    names = {
        "carbon_per_1k": "Carbon (g/1,000)", "water_per_1k": "Weighted water (L/1,000)",
        "mean_queue_wait_s": "Mean queue (s)", "p99_latency_s": "p99 (s)",
        "slo_over_admitted_pct": "Admitted SLO (pp)", "mae_queue_s": "Queue MAE (s)",
    }
    lines = [
        "# Paired day-level comparisons", "",
        "Each difference is EcoTrust minus the comparator, after averaging the three seeds within each day.",
        "The 95% intervals use 4,000 paired bootstrap resamples per comparison.",
        "Hedges’ g uses the standard deviation of the paired differences with a small-sample correction.",
        "The two-sided Wilcoxon tests use Holm adjustment over six outcomes per comparator and over all 36 tests per trace.",
    ]
    for scenario, title in [(BORG, "Borg"), (ALI, "Alibaba")]:
        rows = stats[stats.scenario == scenario]
        lines.extend(["", f"## {title} ({rows.n_blocks.iloc[0]} days)", "",
                      "| Comparator | Outcome | Mean difference | 95% CI | Hedges’ g | Raw p | Holm p (6) | Holm p (36) |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for r in rows.itertuples():
            arm = LABELS[r.baseline].split()[0]
            lines.append(f"| {arm} | {names[r.metric]} | {r.mean_diff:.4f} | "
                         f"[{r.ci95_lo:.4f}, {r.ci95_hi:.4f}] | {r.hedges_g:.3f} | "
                         f"{r.p_raw:.6f} | {r.p_holm:.6f} | {r.p_holm_scenario:.6f} |")
    return "\n".join(lines) + "\n"


def ablations(data):
    # Simple effects with the other factor held fixed, plus slot tracking vs B1b.
    pairs = [(MID, NONE), (QUEUE, NONE), (ECO, QUEUE), (ECO, MID), (NONE, B1B)]
    day = data.groupby(["scenario","arm","day"], as_index=False)[METRICS + ["mae_queue_s"]].mean()
    contrasts = []
    rng = np.random.default_rng(2027)
    for sc in (BORG, ALI):
        for treatment, control in pairs:
            subset = day[(day.scenario == sc) & day.arm.isin([treatment, control])].copy()
            result = _compute_stats_on_frame(subset, rng, comparisons=[(sc, control)], treatment=treatment)
            result.insert(1, "treatment", treatment)
            contrasts.append(result.drop(columns=["holm_scenario_m","p_holm_scenario"]))
    return pd.concat(contrasts, ignore_index=True)


def midpoint_stats(data):
    """Compare the forecast with the arrival-time lookup on paired days."""
    control = load("sensitivity_arrival")
    arms = data[(data.arm == ECO) & data.scenario.isin([BORG, ALI])]
    combined = pd.concat([arms, control], ignore_index=True)
    day = combined.groupby(["scenario", "arm", "day"], as_index=False)[METRICS + ["mae_queue_s"]].mean()
    contrasts = [(scenario, "A3_arrival_lookup") for scenario in (BORG, ALI)]
    results = _compute_stats_on_frame(day, np.random.default_rng(2028), comparisons=contrasts)
    results.insert(1, "treatment", ECO)
    return results.drop(columns=["holm_scenario_m", "p_holm_scenario"])


def alibaba_load():
    """Peak rolling hour of admitted work divided by nominal slot-seconds."""
    trace = load_10day_arrivals("alibaba")[:1440]
    capacity = sum(site.gpu_capacity for site in site_specs(True).values())
    ratios = []
    for seed in (40, 41, 42):
        jobs = generate_day_workload(trace, seed, 0, ALI)
        with np.load(OUT_DIR / "blocks" / f"{ALI}_0_{seed}.npz") as ledger:
            admitted = ledger[ECO] > 0
        work = np.zeros(len(trace))
        for job, keep in zip(jobs, admitted, strict=True):
            if keep:
                work[job.arrival_step] += job.service_time_s
        ratios.append(np.convolve(work, np.ones(60), mode="valid").max() / (3600 * capacity))
    return np.count_nonzero(trace), ratios


def rejection_accounting(data):
    """Pool arrivals and calculate the fallback cost that equals each comparator's drop model."""
    rows = []
    for scenario in (BORG, ALI):
        group = data[data.scenario == scenario]
        eco = group[group.arm == ECO]
        arrivals = int(eco.total_requests.sum())
        rejected = int(eco.rejected_requests.sum())
        eco_carbon = np.average(eco.carbon_per_1k_arrivals, weights=eco.total_requests)
        for arm in (ECO, B1, B1B, JSQ, P2C, M0):
            sub = group[group.arm == arm]
            if sub.total_requests.sum() != arrivals or sub.rejected_requests.sum() != rejected:
                raise ValueError(f"Admission mismatch for {scenario} {arm}")
            carbon = np.average(sub.carbon_per_1k_arrivals, weights=sub.total_requests)
            water = np.average(sub.water_per_1k_arrivals, weights=sub.total_requests)
            rows.append(dict(scenario=scenario, arm=arm, arrivals=arrivals, rejected=rejected,
                             pooled_goodput_pct=100 * sub.slo_met_requests.sum() / arrivals,
                             carbon_per_1k_arrivals=carbon, weighted_l_per_1k_arrivals=water,
                             eco_fallback_break_even_g_per_1k_rejected=(
                                 (carbon - eco_carbon) * arrivals / rejected if arm != ECO else np.nan)))
    return pd.DataFrame(rows)


def borg_rejection_regions():
    """Recover the source jurisdictions of rejected requests from the replay masks."""
    trace = load_10day_arrivals("borg")
    counts = {"us": 0, "apac": 0}
    for day in range(10):
        arrivals = trace[day * 1440:(day + 1) * 1440]
        for seed in (40, 41, 42):
            requests = generate_day_workload(arrivals, seed, day, BORG)
            with np.load(OUT_DIR / "blocks" / f"{BORG}_{day}_{seed}.npz") as ledger:
                rejected = ledger[ECO] == 0
            for req, drop in zip(requests, rejected, strict=True):
                if drop:
                    if req.data_class.value not in ("confidential", "restricted"):
                        raise ValueError("Review the rejection breakdown")
                    counts[req.src_region] += 1
    return counts


def numbers(data, stats):
    x = {}
    borg = data[data.scenario == BORG]
    avg = borg.groupby("arm").mean(numeric_only=True)
    eco = avg.loc[ECO]
    for scenario, key in [(BORG, "borgDays"), (ALI, "aliDays")]:
        daily = data[data.scenario == scenario].pivot_table(
            index="day", columns="arm", values="effective_goodput_pct", aggfunc="mean")
        if not (daily[ECO] > daily[M0]).all():
            raise ValueError(f"Review daily goodput comparison for {scenario}")
        x[key] = len(daily)
    for code, arm in [("e", ECO), ("j", JSQ), ("p",P2C), ("m",M0), ("n",NONE), ("b",B1B)]:
        for letter, metric in zip("cwqpas",METRICS[:6]):
            x[code+letter] = f"{avg.loc[arm, metric]:.2f}"
    for key, metric in zip(["carbonRange","waterRange"],METRICS[:2]):
        effects = 100*(1 - eco[metric] / avg.loc[[B1,JSQ,P2C],metric])
        if effects.min() <= 0:
            raise ValueError(f"Revise directional wording for {metric}: {effects}")
        x[key] = f"{effects.min():.1f}--{effects.max():.1f}"
    a = borg[borg.arm==ECO]
    all_eco = data[data.arm==ECO]
    pooled = rejection_accounting(data).set_index(["scenario", "arm"])
    regions = borg_rejection_regions()
    x["apacDrops"] = f"{regions['apac']:,}"
    x["usDrops"] = f"{regions['us']:,}"
    x["breakEven"] = f"{pooled.loc[(BORG, B1), 'eco_fallback_break_even_g_per_1k_rejected']:.1f}"
    x["dropW"] = f"{pooled.loc[(BORG, ECO), 'weighted_l_per_1k_arrivals']:.2f}"
    x["aliPooled"] = f"{pooled.loc[(ALI, ECO), 'pooled_goodput_pct']:.2f}"
    x["aliRejected"] = f"{pooled.loc[(ALI, ECO), 'rejected']:,}"
    x["aliTotal"] = f"{pooled.loc[(ALI, ECO), 'arrivals']:,}"
    x.update(ecoRuns=len(all_eco), ecoViol=int(all_eco.policy_violations.sum()),
             runs=f"{len(data):,}", eg=f"{eco.effective_goodput_pct:.2f}",
             total=f"{a.total_requests.sum():,}", rejected=f"{a.rejected_requests.sum():,}",
             rej=f"{100-eco.admission_rate_pct:.2f}",
             pooledGood=f"{100*a.slo_met_requests.sum()/a.total_requests.sum():.2f}",
             dropC=f"{np.average(a.carbon_per_1k_arrivals,weights=a.total_requests):.2f}")
    for key, arm in [("rrViol","A1_round_robin"),("npViol","A1b_dt_no_policy"),
                     ("a2Viol","A2_current_policy"),("staleViol","A4_stale_dt")]:
        x[key] = f"{avg.loc[arm,'policy_violations']:,.2f}"
    for prefix, subset in [("moderate",all_eco[all_eco.scenario=="borg_moderate"]),
                           ("long",borg[borg.arm==M1]), ("seed",a[a.seed==40])]:
        for suffix, metric in zip("CWS", [*METRICS[:2],"slo_over_admitted_pct"]):
            x[prefix+suffix] = f"{subset[metric].mean():.2f}"
    logs = pd.concat([pd.read_csv(OUT_DIR / "blocks" / f"{r.scenario}_{r.day}_{r.seed}.csv.gz")
                      for r in all_eco.itertuples()], ignore_index=True)
    x.update(windows=f"{int((logs.admitted > 0).sum()):,}",
             empty=f"{int((logs.admitted == 0).sum()):,}",
             limited=f"{int(data.limited_windows.sum()):,}",
             maxGap=f"{logs.gap.max() * 100:.3f}")
    ali_blocks = all_eco[all_eco.scenario == ALI]
    alibaba = ali_blocks.groupby("day").mean(numeric_only=True)
    active, ratios = alibaba_load()
    x.update(activeMinutes=active, peakLoad=f"{min(ratios):.2f}--{max(ratios):.2f}",
             aliSD=f"{ali_blocks.p99_latency_s.std():,.1f}",
             otherSD=f"{ali_blocks[ali_blocks.day != 0].p99_latency_s.std():.1f}")
    tail=alibaba.p99_latency_s
    fixed = load("sensitivity_fixed_scale")
    x.update(aliCount=f"{alibaba.total_requests.iloc[0]:,.0f}", aliPeak=f"{tail.iloc[0]:,.1f}",
             aliRange=f"{tail.iloc[1:].min():.1f}--{tail.iloc[1:].max():.1f}",
             fixedTail=f"{fixed[(fixed.arm==ECO)&(fixed.day==0)].p99_latency_s.mean():,.1f}")
    for key, sc in [("bMin",BORG),("aMin",ALI)]:
        x[key]=f"{stats[stats.scenario==sc].p_holm_scenario.min():.4f}"
    if stats.p_holm_scenario.min() < 0.05:
        raise ValueError("Review the scenario-wide significance statement")
    daily = borg.groupby(["day", "arm"])[METRICS[:2]].mean().unstack("arm")
    for metric in METRICS[:2]:
        if not daily[metric][[B1, B1B, JSQ, P2C]].gt(daily[metric][ECO], axis=0).all().all():
            raise ValueError("Review the daily Borg footprint comparison")
    contrast = midpoint_stats(data)
    outcomes = [*METRICS[:2], "slo_over_admitted_pct"]
    direct = contrast[contrast.metric.isin(outcomes)]
    poll = ablations(data)
    poll = poll[(poll.baseline == QUEUE) & poll.metric.isin(outcomes)]
    combined = pd.concat([direct, poll], ignore_index=True)
    if not ((combined.ci95_lo <= 0) & (combined.ci95_hi >= 0)).all():
        raise ValueError("Review the midpoint interpretation after the new run")
    x["midP"] = f"{combined.p_holm.min():.3f}"
    x["midG"] = f"{direct.hedges_g.abs().max():.2f}"
    x["cushionQ"]=f"{eco.mean_queue_wait_s-avg.loc[MID,'mean_queue_wait_s']:+.3f}"
    delay=load("sensitivity_policy_delay").groupby("delay_ms").sum(numeric_only=True)
    x["delayN"]=f"{int(delay.total_requests.iloc[0]):,}"
    x["delayViol"] = int(delay.loc[60000, "viol_drought"])
    exposure = load("policy_exposure").groupby("delay_ms").differing.sum()
    x["exposed"] = ", ".join(str(int(v)) for v in exposure.loc[[10, 50, 100]])
    probes = load("transition_probes")
    same = probes[probes.propagation_ms == probes.quote_ms]
    unguarded = same[~same.recheck].groupby("quote_ms").violation.agg(["sum", "size"])
    guarded = same[same.recheck].groupby("quote_ms").agg(
        blocked=("blocked", "sum"), violations=("violation", "sum"))
    if guarded.violations.any() or not guarded.blocked.eq(unguarded["sum"]).all():
        raise ValueError("Review policy recheck results")
    x["probeEvents"] = probes[["day", "region", "event_s"]].drop_duplicates().shape[0]
    x["probeN"] = int(unguarded.loc[100, "size"])
    x["probeCounts"] = ", ".join(str(int(v)) for v in unguarded.loc[[10, 50, 100], "sum"])
    x["probeRate"] = f"{100 * unguarded.loc[100,'sum'] / unguarded.loc[100,'size']:.1f}"
    azure = load("sensitivity_azure").set_index(["config", "arm"])
    trace = pd.read_csv(ROOT / "baseline/azure/AzureLLMInferenceTrace_conv.csv")
    times = pd.to_datetime(trace.TIMESTAMP)
    span = (times.max() - times.min()).total_seconds()
    slots = site_specs(True).values()
    capacity = sum(site.gpu_capacity for site in slots)
    cloud_capacity = sum(site.gpu_capacity for site in slots if site.site_type == "cloud")
    work = (trace.ContextTokens / 1000 + trace.GeneratedTokens / 100).sum()
    x.update(azureN=f"{len(trace):,}", azureLoad=f"{work / (capacity * span):.2f}",
             azureSlots=capacity, cloudSlots=cloud_capacity,
             tokenRange=f"{trace.GeneratedTokens.min()}--{trace.GeneratedTokens.max():,}")
    for cfg, suffix in [("8site_78gpu_v50_causal", "Mod"), ("8site_23gpu_v100_causal", "Eight"), ("5site_17gpu_v150_causal", "Five")]:
        for arm, prefix in [(ECO, "eco"), (B1B, "local")]:
            row = azure.loc[(cfg, arm)]
            x[prefix + suffix] = f"{row.effective_goodput_pct:.2f}"
            x[prefix + "Wait" + suffix] = f"{row.mean_queue_wait_s:,.2f}"
            x[prefix + "SLO" + suffix] = f"{row.slo_over_admitted_pct:.2f}"
    io=load("audit_io_overhead").set_index("mode")
    x.update(ioN=f"{io.n_records.iloc[0]:,}",memMed=f"{io.loc['memory','median_ms']:.3f}",
             bufMed=f"{io.loc['buffered','median_ms']:.3f}",syncMed=f"{io.loc['fsync','median_ms']:.3f}",
             syncTail=f"{io.loc['fsync','p99_ms']:.3f}")
    sigma=load("sensitivity_duration").groupby("sigma_t").slo_over_admitted_pct.mean()
    x.update(exactS=f"{sigma.iloc[0]:.2f}",noisyS=f"{sigma.iloc[-1]:.2f}")
    mix=load("sensitivity_privacy_mix")
    public=mix[mix.arm==ECO]
    rates=public.groupby("privacy_mix").admission_rate_pct.mean()
    x.update(privacyRange=f"{rates.min():.2f}--{rates.max():.2f}", privacyViol=int(public.policy_violations.sum()))
    by_mix = mix.pivot_table(index="privacy_mix", columns="arm", values="carbon_per_1k")
    savings = 100 * (1 - by_mix[ECO] / by_mix[B1])
    if savings.min() <= 0:
        raise ValueError("Review the privacy-mix carbon comparison")
    x["privacyN"] = len(mix)
    x["privacyCarbon"] = f"{savings.min():.2f}--{savings.max():.2f}"
    weights=load("sensitivity_weights").groupby("profile").mean(numeric_only=True)
    for profile, short in [("Latency","lat"),("Balanced","bal")]:
        x[short+"Q"]=f"{weights.loc[profile,'mean_queue_wait_s']:.2f}"
        x[short+"C"]=f"{weights.loc[profile,'carbon_per_1k']:.2f}"
    b=pd.read_csv(ROOT/"results/baseline/baseline_summary.csv")
    x["wwRuns"] = len(b)
    base=b.query("trace=='borg' and seed==40 and optimizer=='base'").set_index("trace_order")
    raw, ordered = base.loc["os_listdir","total_carbon"],base.loc["numeric_sorted","total_carbon"]
    x.update(baseRaw=f"{raw:,.1f}",baseSorted=f"{ordered:,.1f}",shift=f"{100*(ordered/raw-1):.1f}")
    jobs=b.query("trace=='alibaba' and node_capacity==35").groupby("optimizer").completed_jobs.mean()
    x["jointJobs"] = f"{jobs.waterwise:,.0f}"
    return x


def render():
    """Regenerate auxiliary metric fragments and CSV summaries without clobbering fix.tex/journal.tex."""
    data = load("runs_10day")
    stats = load("wilcoxon_holm_daylevel")
    _ = numbers(data, stats)  # Verify all headline invariants hold
    return {
        TABLES / "placement.tex": placement(data),
        TABLES / "paired.tex": paired(stats),
        TABLES / "paired_daylevel.md": day_tables(stats),
        OUT_DIR / "rejection_accounting.csv": rejection_accounting(data).to_csv(index=False, lineterminator="\n"),
    }


if __name__ == "__main__":
    TABLES.mkdir(exist_ok=True, parents=True)
    ablations(load("runs_10day")).to_csv(OUT_DIR/"paired_ablations.csv",index=False)
    midpoint_stats(load("runs_10day")).to_csv(OUT_DIR/"paired_midpoint.csv", index=False)
    for path, text in render().items():
        path.write_text(text,encoding="utf8")
