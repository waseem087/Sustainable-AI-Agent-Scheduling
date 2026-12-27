"""Cost of each compliance rule: 2^3 on/off replay plus Shapley split (CPU only).

Run from repo root:
  python experiments/run_compliance_cost.py --smoke
  python experiments/run_compliance_cost.py --workers 4

Rules: R = residency, A = attestation, D = drought.
Latency, carbon and water are compared on the requests admitted under all eight
settings, so the request mix stays the same. Rejection rate uses all requests.
Switching a rule off also admits more requests, which adds load for everyone.
Results are written to results/compliance_cost/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import combinations
import json
from math import factorial
import time

import numpy as np
import pandas as pd

import run_ecotrust_10day_suite as suite

RULES = ("R", "A", "D")
NAMES = {"R": "Residency", "A": "Attestation", "D": "Drought"}
ARMS = ["A3_ecotrust_dt", "B2_jsq_policy"]
SCENARIOS = ["borg_congested", "alibaba_congested"]
METRICS = [
    "rejected_pct",
    "carbon_per_1k",
    "water_per_1k",
    "mean_queue_wait_s",
    "p99_latency_s",
    "slo_met_pct",
]
SUBSETS = [frozenset(c) for k in range(4) for c in combinations(RULES, k)]
ALL_ON = frozenset(RULES)


def label(on: frozenset[str]) -> str:
    return "".join(r for r in RULES if r in on) or "none"


def relax_request(req, on: frozenset[str]):
    changes = {}
    if "R" not in on:
        changes["allowed_regions"] = ("eu", "us", "apac")
    if "A" not in on:
        changes["requires_attestation"] = False
        if req.data_class in (suite.DataClass.CONFIDENTIAL, suite.DataClass.RESTRICTED):
            changes["data_class"] = suite.DataClass.INTERNAL
    return replace(req, **changes) if changes else req


def run_block(args):
    (scenario, i, seed, arrivals, ci, wi, drought), limit = args
    full_day = suite.ReplayDay(i, ci, wi, drought, True)
    calm = {region: [False] * len(flags) for region, flags in drought.items()}
    calm_day = suite.ReplayDay(i, ci, wi, calm, True)
    reqs = suite.generate_day_workload(arrivals, seed, i, scenario)
    if limit:
        reqs = reqs[:limit]
    specs = {sid: st.spec for sid, st in full_day.sites().items()}

    rows = []
    for arm in ARMS:
        runs = {}
        for on in SUBSETS:
            day = full_day if "D" in on else calm_day
            runs[on] = suite.run_online(
                day, [relax_request(r, on) for r in reqs], scenario, arm, seed
            )[1]
        admitted_sets = {
            on: {d.request_id for d in decs if d.selected_site is not None}
            for on, decs in runs.items()
        }
        common = set.intersection(*admitted_sets.values())
        if not common:
            raise ValueError(f"Empty common admitted set: {scenario} {i} {seed} {arm}")
        all_on_admitted_match = (common == admitted_sets[ALL_ON])
        for on, decs in runs.items():
            done = [d for d in decs if d.request_id in common]
            lat = np.array([d.total_latency_s for d in done], dtype=float)
            # Violations are always judged against the ORIGINAL unrelaxed rules.
            broken = dict.fromkeys(RULES, 0)
            for req, dec in zip(reqs, decs, strict=True):
                sid = dec.selected_site
                if sid is None:
                    continue
                broken["R"] += int(specs[sid].region not in req.allowed_regions)
                broken["A"] += int(
                    suite.HardPolicyFilter.needs_attestation(req)
                    and not specs[sid].supports_attestation
                )
                broken["D"] += int(full_day.restricted(sid, req.arrival_s))
            if any(broken[r] for r in on):
                raise ValueError(
                    f"A rule that is on was broken: {scenario} {i} {seed} {arm} {label(on)}"
                )
            rows.append(
                {
                    "scenario": scenario,
                    "arm": arm,
                    "day": i,
                    "seed": seed,
                    "rules_on": label(on),
                    "total_requests": len(reqs),
                    "admitted_requests": len(admitted_sets[on]),
                    "common_requests": len(done),
                    "common_eq_all_on": bool(all_on_admitted_match),
                    "rejected_pct": 100.0 * sum(d.selected_site is None for d in decs) / len(decs),
                    "carbon_per_1k": 1000.0 * sum(d.actual_carbon for d in done) / len(done),
                    "water_per_1k": 1000.0 * sum(d.actual_water for d in done) / len(done),
                    "mean_queue_wait_s": float(np.mean([d.queue_wait_s for d in done])),
                    "p99_latency_s": float(np.percentile(lat, 99)),
                    "slo_met_pct": 100.0 * sum(d.slo_met for d in done) / len(done),
                    **{f"broken_{r}": int(broken[r]) for r in RULES},
                }
            )
    return rows


def shapley(values: dict[frozenset[str], float]) -> dict[str, float]:
    """values: {frozenset of rules on: metric}. Shares sum to all-on minus all-off."""
    n = len(RULES)
    out = {}
    for rule in RULES:
        total = 0.0
        for s in SUBSETS:
            if rule in s:
                continue
            weight = factorial(len(s)) * factorial(n - len(s) - 1) / factorial(n)
            total += weight * (values[s | {rule}] - values[s])
        out[rule] = total
    return out


def _write_table(summary: pd.DataFrame, out) -> None:
    main_arm = summary[summary.arm == "A3_ecotrust_dt"]
    lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Trace} & \textbf{Rule} & \textbf{Rej.} & \textbf{C} & \textbf{W} & \textbf{Q} & $\boldsymbol{p_{99}}$ & \textbf{SLO} \\",
        r"& & \textbf{(pp)} & \textbf{(g/1k)} & \textbf{(wL/1k)} & \textbf{(s)} & \textbf{(s)} & \textbf{(pp)} \\",
        r"\midrule",
    ]
    for si, scenario in enumerate(SCENARIOS):
        tname = scenario.split("_")[0].title()
        for rule in RULES:
            cells = main_arm[
                (main_arm.scenario == scenario) & (main_arm.rule == rule)
            ].set_index("metric")
            nums = " & ".join(f"{cells.loc[m, 'mean_share']:+.2f}" for m in METRICS)
            lines.append(f"{tname} & {NAMES[rule]} & {nums} " + r"\\")
        if si == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out / "table_compliance_cost.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()

    jobs = [j for j in suite.inputs()[0] if j[0] in SCENARIOS]
    if a.smoke:
        t0 = time.perf_counter()
        rows = run_block((jobs[0], 300))
        elapsed = time.perf_counter() - t0
        print(f"Smoke block (300 reqs x 16 replays) finished in {elapsed:.2f}s")
        print(pd.DataFrame(rows)[["arm", "rules_on", "common_eq_all_on"] + METRICS].to_string(index=False))
        return

    out = suite.ROOT / "results" / "compliance_cost"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run_block, (j, 0)) for j in jobs]
        for n, f in enumerate(as_completed(futures), 1):
            rows += f.result()
            if n % 6 == 0 or n == len(futures):
                print(f"{n}/{len(futures)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values(["scenario", "arm", "day", "seed", "rules_on"])
    df.to_csv(out / "runs.csv", index=False)

    # Seeds are averaged first: the day is the independent unit.
    cols = METRICS + [f"broken_{r}" for r in RULES]
    daily = df.groupby(["scenario", "arm", "day", "rules_on"])[cols].mean()
    daily.groupby(["scenario", "arm", "rules_on"]).mean().round(4).to_csv(out / "settings.csv")

    shares = []
    for (scenario, arm, day), g in daily.groupby(["scenario", "arm", "day"]):
        g = g.droplevel([0, 1, 2])
        for metric in METRICS:
            values = {s: float(g.loc[label(s), metric]) for s in SUBSETS}
            tot = values[ALL_ON] - values[frozenset()]
            sh = shapley(values)
            if not np.isclose(sum(sh.values()), tot, atol=1e-9):
                raise ValueError(f"Shapley efficiency check failed: {scenario} {arm} {day} {metric}")
            for rule, value in sh.items():
                shares.append(
                    {
                        "scenario": scenario,
                        "arm": arm,
                        "day": day,
                        "metric": metric,
                        "rule": rule,
                        "share": value,
                    }
                )
    shares_df = pd.DataFrame(shares)
    shares_df.to_csv(out / "shapley_daily.csv", index=False)

    rng = np.random.default_rng(2026)
    summary_rows = []
    for key, g in shares_df.groupby(["scenario", "arm", "metric", "rule"]):
        x = g["share"].to_numpy(dtype=float)
        boot = x[rng.integers(0, len(x), size=(4000, len(x)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        summary_rows.append(
            dict(
                zip(["scenario", "arm", "metric", "rule"], key),
                mean_share=float(x.mean()),
                ci95_lo=float(lo),
                ci95_hi=float(hi),
                n_days=int(len(x)),
                days_positive=int((x > 0).sum()),
            )
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "shapley_summary.csv", index=False)

    _write_table(summary_df, out)
    meta = {
        "n_blocks": int(len(jobs)),
        "n_replays": int(len(df)),
        "common_always_eq_all_on": bool(df["common_eq_all_on"].all()),
        "workers": int(a.workers),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bootstrap_resamples": 4000,
        "bootstrap_seed": 2026,
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print((out / "table_compliance_cost.tex").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
