"""Ten-minute lower bounds on the realized five-term score of admitted requests.

The MILP relaxes the order of execution. Each request selects a site and a
wait class. Short waits consume a necessary amount of capacity. The LP
certificate is evaluated from nonnegative prices, independently of the
solver's primal solution. No solver incumbent is used as a lower bound.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import heapq
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, Bounds, linprog, milp
from scipy.sparse import coo_matrix, vstack

import run_ecotrust_10day_suite as suite
from ecotrust_dt.scheduler import CI_REF_MAX, WI_REF_MAX, PRICE_REF_MAX

DURATION = 600
SHORT_WAIT = 10.0
ECO = "A3_ecotrust_dt"
M0 = "M0_milp_oracle"
M1 = "M1_milp_10min"
MINUTES = np.arange(1440, dtype=float)


def score_floor(arrival, duration, deadline, rtt, weights, carbon, water, minimum_wait):
    """Minimize the environmental and latency terms for any wait >= minimum_wait.

    The score is concave between adjacent observation times because each
    clipped affine term is concave there. Evaluate the first feasible time,
    later minute boundaries and the constant tail. After latency saturates,
    a suffix minimum replaces a scan of the rest of the day.
    """
    midpoint = arrival + duration / 2
    start = midpoint + minimum_wait
    base_latency = duration + rtt
    alpha, beta, gamma = weights[:, :3].T
    env = np.minimum(1.0, carbon / CI_REF_MAX), np.minimum(1.0, water / WI_REF_MAX)
    c = np.interp(start / 60, MINUTES, carbon)
    w = np.interp(start / 60, MINUTES, water)
    best = (alpha * np.minimum(1.0, c / CI_REF_MAX)
            + beta * np.minimum(1.0, w / WI_REF_MAX)
            + gamma * np.minimum(1.5, (base_latency + minimum_wait) / deadline))
    # Beyond the last observation, waiting cannot reduce the score.
    first = np.floor(start / 60).astype(int) + 1
    saturation = midpoint + np.maximum(minimum_wait, 1.5 * deadline - base_latency)
    last = np.minimum(1439, np.floor(saturation / 60).astype(int))
    for offset in range(max(0, int((last - first + 1).max()))):
        k = first + offset
        ix = np.flatnonzero(k <= last)
        points = k[ix]
        delay = 60 * points - midpoint[ix]
        cost = (alpha[ix] * env[0][points] + beta[ix] * env[1][points]
                + gamma[ix] * np.minimum(1.5, (base_latency[ix] + delay) / deadline[ix]))
        best[ix] = np.minimum(best[ix], cost)

    # For a saturated latency term the minimum is attained at a later knot.
    suffix_start = np.maximum(first, last + 1)
    for pair in np.unique(weights[:, :2], axis=0):
        ix = np.flatnonzero((suffix_start < 1440) & np.all(weights[:, :2] == pair, axis=1))
        if len(ix):
            suffix = np.minimum.accumulate((pair[0] * env[0] + pair[1] * env[1])[::-1])[::-1]
            best[ix] = np.minimum(best[ix], suffix[suffix_start[ix]] + 1.5 * gamma[ix])
    return best


def solve_window(short, long, work, capacity):
    """Return the integer model's lower bound and an independently feasible LP dual."""
    n, m = short.shape
    if not n:
        return 0., 0., "empty", 0.
    # If every job's cheapest class fits, it is already an integer optimum.
    cheapest = np.argmin(np.hstack([short, long]), axis=1)
    rows = np.arange(n)
    early = cheapest < m
    used = np.bincount(cheapest[early], weights=work[early], minlength=m)
    if np.all(used <= capacity):
        value = np.minimum(short, long).min(axis=1).sum()
        return value, value, "separable", 0.

    r, i = np.nonzero(np.isfinite(short))
    count = len(r)
    costs = np.r_[short[r, i], long[r, i]]
    col = np.arange(count)
    eq = coo_matrix((np.ones(2 * count), (np.tile(r, 2), np.arange(2 * count))),
                    shape=(n, 2 * count)).tocsc()
    cap = coo_matrix((work[r], (i, col)), shape=(m, 2 * count)).tocsc()
    # The LP dual uses one nonnegative price per site. Reconstruct feasible
    # request multipliers from the prices rather than trusting a primal value.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected:.*threads")
        lp = linprog(costs, A_ub=cap, b_ub=capacity, A_eq=eq, b_eq=np.ones(n),
                     method="highs", options={"threads": 1})
    if not lp.success:
        raise RuntimeError(lp.message)
    price = np.maximum(0., -lp.ineqlin.marginals)
    dual = np.minimum(short + work[:, None] * price, long).min(axis=1).sum() - capacity @ price
    if not np.isclose(dual, lp.fun, rtol=1e-8, atol=1e-7):
        raise ValueError("LP certificate disagrees with the solver")
    constraints = LinearConstraint(vstack([eq, cap]), np.r_[np.ones(n), np.full(m, -np.inf)],
                                   np.r_[np.ones(n), capacity])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected:.*threads")
        result = milp(costs, integrality=1, bounds=Bounds(0, 1), constraints=constraints,
                      options={"threads": 1, "time_limit": 0.15, "mip_rel_gap": 1e-5})
    if result.status not in (0, 1):
        raise RuntimeError(result.message)
    lower = result.mip_dual_bound
    if lower is None or not np.isfinite(lower):
        return dual, dual, "lp_only", np.nan
    # Use the strongest reported lower bound. The LP dual is independently
    # verifiable even if the integer solver stops with a nonzero gap.
    return max(dual, lower), dual, "optimal" if result.status == 0 else "limit", result.mip_gap


def day_inputs(day, requests):
    sites = day.sites()
    n, m = len(requests), len(sites)
    arrival = np.array([r.arrival_s for r in requests])
    duration = np.array([r.service_time_s for r in requests])
    deadline = np.array([r.slo_seconds for r in requests])
    memory = np.array([r.gpu_memory_gb for r in requests])
    requires = np.array([suite.HardPolicyFilter.needs_attestation(r) for r in requests])
    minute = (arrival // 60).astype(int)
    weights = np.array([suite.EcoTrustScheduler._unpack_weights(r.weights) for r in requests])
    short = np.full((n, m), np.inf)
    long = short.copy()
    rtt = np.empty((n, m))
    base = np.empty((n, m))
    capacity = np.array([s.spec.gpu_capacity for s in sites.values()])
    for j, (name, state) in enumerate(sites.items()):
        spec = state.spec
        region = suite.CLOUD_MAP[name]
        restricted = (np.searchsorted(day.events[region], arrival, side="right") % 2
                      != day.drought[region][0])
        permitted = np.array([spec.region in r.allowed_regions for r in requests])
        available = np.ones(1440, dtype=bool)
        if name == "oregon-cloud":
            start = 660 + day.day % 4 * 60
            available[start:start + 60] = False
        eligible = (permitted & ~restricted & available[minute] & (memory <= spec.gpu_memory_gb)
                    & (~requires | spec.supports_attestation))
        rtt[:, j] = [spec.base_latency_s[r.src_region] for r in requests]
        tariff = np.where((spec.region == "eu") & (minute >= 900) & (minute < 1100), 1.5, 1.)
        price = np.minimum(1., tariff * spec.pue * spec.base_price_per_kwh / PRICE_REF_MAX)
        outage = np.zeros(1440)
        for t, avail in enumerate(available):
            outage[t] = 0.2 * (not avail) + (0.8 * outage[t - 1] if t else 0.)
        base[:, j] = weights[:, 3] * price + weights[:, 4] * 0.3 * outage[minute]
        c, w = np.array(day.ci[name]), np.array(day.wi[name])
        for threshold, target in ((0., short), (SHORT_WAIT, long)):
            floor = score_floor(arrival, duration, deadline, rtt[:, j], weights, c, w, threshold)
            target[eligible, j] = (base[:, j] + floor)[eligible]
    return arrival, duration, deadline, weights, capacity, short, long, rtt, base


def executed_scores(day, values, sites, selected):
    """Replay FCFS slots to score actual placements on the same objective."""
    arrival, duration, deadline, weights, capacity, short, long, rtt, base = values
    chosen = selected.astype(int) - 1
    admitted = chosen >= 0
    if not np.array_equal(admitted, np.isfinite(short).any(axis=1)):
        raise ValueError("Admission set differs from hard eligibility")
    score = np.zeros(len(arrival))
    waits = np.zeros(len(arrival))
    for i, sid in enumerate(sites):
        ix = np.flatnonzero(chosen == i)
        if not np.isfinite(short[ix, i]).all():
            raise ValueError("Ineligible placement")
        slots = [0.] * capacity[i]
        busy = np.empty(len(ix))
        for position, k in enumerate(ix):
            now = arrival[k]
            busy[position] = sum(end > now for end in slots) / capacity[i]
            waits[k] = max(slots[0] - now, 0.)
            heapq.heapreplace(slots, now + waits[k] + duration[k])
        midpoint = (arrival[ix] + waits[ix] + duration[ix] / 2) / 60
        ci = np.interp(midpoint, MINUTES, day.ci[sid])
        wi = np.interp(midpoint, MINUTES, day.wi[sid])
        score[ix] = (base[ix, i] + weights[ix, 0] * np.minimum(1., ci / CI_REF_MAX)
                     + weights[ix, 1] * np.minimum(1., wi / WI_REF_MAX)
                     + weights[ix, 2] * np.minimum(1.5, (rtt[ix, i] + duration[ix] + waits[ix]) / deadline[ix])
                     + weights[ix, 4] * 0.7 * busy)
        floor = np.where(waits[ix] < SHORT_WAIT, short[ix, i], long[ix, i])
        if np.any(score[ix] + 1e-10 < floor):
            raise ValueError("Invalid wait-class lower bound")
    return score, waits


def evaluate(job):
    scenario, index, seed, arrivals, *env = job
    day = suite.ReplayDay(index, *env, True)
    requests = suite.generate_day_workload(arrivals, seed, index, scenario)
    values = day_inputs(day, requests)
    arrival, duration, _, _, capacity, short, long, _, _ = values
    name = f"{scenario}_{index}_{seed}"
    with np.load(suite.OUT_DIR / "blocks" / f"{name}.npz") as ledger:
        sites = list(ledger["sites"])
        if sites != list(day.sites()):
            raise ValueError("Unexpected site order")
        arms = [arm for arm in (ECO, M0, M1) if arm in ledger]
        placements = {arm: ledger[arm] for arm in arms}
    scores = {arm: executed_scores(day, values, sites, placements[arm]) for arm in arms}
    windows = []
    for start in range(0, 86400, DURATION):
        ids = np.flatnonzero((arrival >= start) & (arrival < start + DURATION) & (placements[ECO] > 0))
        work = duration[ids]
        # Any short job has completed by this time, including jobs crossing the window boundary.
        horizon = (arrival[ids] + work).max() - start + SHORT_WAIT if len(ids) else 0.
        limit = capacity * horizon
        lower, dual, status, gap = solve_window(short[ids], long[ids], work, limit)
        row = dict(scenario=scenario, day=index, seed=seed, start_s=start, admitted=len(ids),
                   lower=lower, lp_certificate=dual, status=status, solver_gap=gap)
        for arm, (score, waits) in scores.items():
            early = ids[waits[ids] < SHORT_WAIT]
            used = np.bincount(placements[arm][early] - 1, weights=duration[early], minlength=len(sites))
            if np.any(used > limit + 1e-7):
                raise ValueError("Realized short jobs violate necessary capacity")
            total = score[ids].sum()
            if total + 1e-7 < lower:
                raise ValueError(f"Invalid bound in {name} at {start}")
            row[arm] = total
        windows.append(row)
    print(name, len(requests), flush=True)
    return windows


def summarize(frame):
    rows = []
    for (sc, day, seed), subset in frame.groupby(["scenario", "day", "seed"]):
        count = int(subset.admitted.sum())
        lower = subset.lower.sum()
        for arm in (ECO, M0, M1):
            if arm not in subset or subset[arm].isna().all():
                continue
            total = subset[arm].sum()
            rows.append(dict(scenario=sc, day=day, seed=seed, arm=arm, admitted=count,
                             lower_mean=lower / count, realized_mean=total / count,
                             max_improvement_pct=100 * (total - lower) / total))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    jobs = [job for job in suite.inputs()[0] if job[0].endswith("congested")]
    if args.smoke:
        print(pd.DataFrame(evaluate(jobs[0])).describe())
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        windows = [row for group in pool.map(evaluate, jobs) for row in group]
    frame = pd.DataFrame(windows)
    frame.to_csv(suite.OUT_DIR / "bound_windows.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(suite.OUT_DIR / "bound_scores.csv", index=False)
    print(frame.status.value_counts())
    print(summary.groupby(["scenario", "arm"])[["lower_mean", "realized_mean", "max_improvement_pct"]].mean())


if __name__ == "__main__":
    main()
