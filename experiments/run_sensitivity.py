"""Paired workload sweeps and out-of-sample token trace replay."""
import argparse
import csv
import hashlib
import heapq
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import run_ecotrust_10day_suite as suite

A3 = "A3_ecotrust_dt"
COMPARATORS = [A3, "B1_pol_local_count", "B1b_local_est", "B2_jsq_policy", "B3_p2c_policy"]
WEIGHTS = {
    "Carbon": (0.55, 0.15, 0.20, 0.05, 0.05),
    "Water": (0.15, 0.55, 0.20, 0.05, 0.05),
    "Balanced": (0.30, 0.30, 0.28, 0.06, 0.06),
    "Latency": (0.18, 0.18, 0.52, 0.06, 0.06),
    "Cost": (0.25, 0.25, 0.22, 0.22, 0.06),
}
MIXES = {
    "Public": (0.55, 0.25, 0.15, 0.05),
    "Default": (0.35, 0.30, 0.25, 0.10),
    "Regulated": (0.10, 0.20, 0.50, 0.20),
}


def sweeps(job):
    scenario, i, seed, arrivals, *env = job
    day = suite.ReplayDay(i, *env, True)
    rows = []

    def workload(**options):
        return suite.generate_day_workload(arrivals, seed, i, scenario, **options)

    def measure(experiment, requests, arm=A3, **options):
        row, _ = suite.run_online(day, requests, scenario, arm, seed, **options)
        row["experiment"] = experiment
        rows.append(row)
        return row

    if scenario == "alibaba_congested":
        # Uniform thinning factor across days. Positive minutes retain at least one job.
        reqs = workload(fixed_arrival_scale=0.06)
        for arm in COMPARATORS:
            measure("fixed_scale", reqs, arm)
        return rows

    for sigma in (0, 0.2, 0.4, 0.6):
        measure("duration", workload(duration_noise_std=sigma))["sigma_t"] = sigma
    for name, weights in WEIGHTS.items():
        measure("weights", workload(weight_override=weights))["profile"] = name
    for name, mix in MIXES.items():
        reqs = workload(dc_weights_override=mix)
        for arm in (A3, "B1_pol_local_count", "A1_round_robin"):
            measure("privacy_mix", reqs, arm)["privacy_mix"] = name

    reqs = workload()
    for delay in (0, 10, 50, 100, 1000, 60000):
        row = measure("policy_delay", reqs, delay_ms=delay)
        row["delay_ms"] = delay
        row["drought_breach_pct"] = 100 * row["viol_drought"] / len(reqs)
    for quote in (0, 10, 50, 100, 1000):
        measure("quote", reqs, quote_ms=quote)["quote_ms"] = quote
    return rows


def io_benchmark(job):
    scenario, i, seed, arrivals, *env = job
    day = suite.ReplayDay(i, *env, True)
    reqs = suite.generate_day_workload(arrivals, seed, i, scenario)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("memory", "buffered", "fsync"):
            path = None if mode == "memory" else Path(tmp) / (mode + ".jsonl")
            row, _ = suite.run_online(day, reqs, scenario, A3, seed, audit_path=path, mode=mode)
            rows.append(dict(mode=mode, n_records=len(reqs), mean_ms=row["mean_decision_ms"],
                             median_ms=row["median_decision_ms"], p95_ms=row["p95_decision_ms"],
                             p99_ms=row["p99_decision_ms"], verification=row["audit_status"],
                             verified=row["audit_verified"]))
    pd.DataFrame(rows).to_csv(suite.OUT_DIR / "audit_io_overhead.csv", index=False)
    sample = [r for r in reqs if r.arrival_step < 60]
    parity = []
    for backend in ("highs", "cbc"):
        row, _, _ = suite.run_milp(day, sample, scenario, seed, 1, backend)
        row["backend"] = backend
        parity.append(row)
    pd.DataFrame(parity).to_csv(suite.OUT_DIR / "solver_slice.csv", index=False)


class CloudDay(suite.ReplayDay):
    def sites(self):
        return {sid: st for sid, st in super().sites().items() if st.spec.site_type == "cloud"}


def causal_output_token_estimates(
    arrivals_s: list[float],
    services_s: list[float],
    gen_tokens: list[int],
    bootstrap_tokens: float = 128.0,
    lag_s: float = 60.0,
) -> list[float]:
    """Strictly causal online mean of completed output token lengths (zero future leakage)."""
    completed_heap: list[tuple[float, int]] = []
    obs_sum = 0.0
    obs_count = 0
    estimates: list[float] = []
    for arr, svc, gen in zip(arrivals_s, services_s, gen_tokens, strict=True):
        while completed_heap and completed_heap[0][0] <= arr:
            _, finished_gen = heapq.heappop(completed_heap)
            obs_sum += finished_gen
            obs_count += 1
        est = (obs_sum / obs_count) if obs_count > 0 else bootstrap_tokens
        estimates.append(est)
        heapq.heappush(completed_heap, (arr + svc + lag_s, gen))
    return estimates


def run_azure_online(
    day,
    base_requests: list,
    gen_tokens: list[int],
    prefills_s: list[float],
    rate: float,
    arm: str,
    seed: int,
    est_mode: str,
    bootstrap_tokens: float = 128.0,
    lag_s: float = 60.0,
) -> dict:
    """Replay Azure trace updating the running output-length mean only after admitted completions."""
    sites = day.sites()
    sched = suite.EcoTrustScheduler(sites, suite.SchedulerConfig(
        arm=arm, seed=seed * 100 + day.day, enable_audit=True,
        polled_telemetry_mode=True, polled_drought_drift=True,
    ))
    completed_heap: list[tuple[float, int]] = []
    obs_sum = 0.0
    obs_count = 0
    reqs = []
    cursor = 0
    start = time.perf_counter()
    try:
        for step in range(1440):
            day.refresh(sites, step * 60)
            sched.sync_telemetry(step * 60)
            while cursor < len(base_requests) and base_requests[cursor].arrival_step == step:
                base = base_requests[cursor]
                now = base.arrival_s
                if est_mode == "causal_mean":
                    while completed_heap and completed_heap[0][0] <= now:
                        _, finished_gen = heapq.heappop(completed_heap)
                        obs_sum += finished_gen
                        obs_count += 1
                    etok = (obs_sum / obs_count) if obs_count > 0 else bootstrap_tokens
                else:
                    etok = 128.0
                req = replace(base, estimated_service_time_s=prefills_s[cursor] + etok / rate)
                reqs.append(req)
                for sid, st in sites.items():
                    st.drought_restricted = day.restricted(sid, now)
                dec = sched.schedule_request(req, now, env_lookup=day.lookup)
                # Release output length ONLY for admitted jobs, lag_s after client-visible completion.
                if est_mode == "causal_mean" and dec.selected_site is not None:
                    heapq.heappush(completed_heap, (now + dec.total_latency_s + lag_s, gen_tokens[cursor]))
                cursor += 1
    finally:
        sched.close()
    elapsed = time.perf_counter() - start
    day.evaluate(sites, reqs, sched.decisions)
    audit = sched.audit
    head = audit.entries[-1].record_hash if audit.entries else audit.GENESIS_HASH
    verified, message = audit.verify_chain(head, len(reqs))
    if not verified:
        raise ValueError(message)
    mae = sched.twin.mae_summary()
    if arm == "A1_round_robin":
        mae = dict.fromkeys(mae, float("nan"))
    row = suite._summarize_decisions("azure", arm, day.day, seed, sched.decisions,
                                     sched.decision_times_ms, verified, mae, elapsed)
    row["audit_status"] = "memory"
    row["p95_decision_ms"] = float(np.percentile(sched.decision_times_ms, 95)) if reqs else 0.0
    row["quote_requests"] = sum(
        d.selected_site is not None and suite.HardPolicyFilter.needs_attestation(r)
        for r, d in zip(reqs, sched.decisions))
    return row


def azure_replay(job):
    """Replay the public Microsoft Azure conversational LLM trace across realistic rho < 1 regimes.

    Evaluates 4 paired regimes (20 runs across 5 policy-safe arms):
      1. 8-site moderate (78 GPUs, v=50 tok/s, rho=0.38, completion-based causal mean estimator)
      2. 8-site congested (23 GPUs, v=100 tok/s, rho=0.79, completion-based causal mean estimator)
      3. 5-site cloud-only congested (17 GPUs, v=150 tok/s, rho=0.83, completion-based causal mean estimator)
      4. 8-site congested under-estimating prior ablation (23 GPUs, v=100 tok/s, fixed 128-token median)
    """
    _, i, seed, _, *env = job
    path = suite.ROOT / "baseline/azure/AzureLLMInferenceTrace_conv.csv"
    if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != "be1f42e58b67bd9dd19681e7cba0c1d79ef83bd99669322ec5b439acb7360035":
        raise ValueError("Unexpected Azure trace revision")
    with path.open(encoding="utf8") as file:
        trace = sorted(csv.DictReader(file), key=lambda x: x["TIMESTAMP"])
    t0 = datetime.fromisoformat(trace[0]["TIMESTAMP"])
    arrivals_s = [(datetime.fromisoformat(item["TIMESTAMP"]) - t0).total_seconds() for item in trace]
    prefills_s = [int(item["ContextTokens"]) / 1000.0 for item in trace]
    gen_tokens = [int(item["GeneratedTokens"]) for item in trace]
    # Draw geography and privacy independently of the measured token counts.
    template = suite.generate_day_workload([len(trace) * 2], seed, i, "borg_congested")

    configs = [
        ("8site_78gpu_v50_causal", suite.ReplayDay, False, 50, "causal_mean"),
        ("8site_23gpu_v100_causal", suite.ReplayDay, True, 100, "causal_mean"),
        ("5site_17gpu_v150_causal", CloudDay, True, 150, "causal_mean"),
        ("8site_23gpu_v100_biased128", suite.ReplayDay, True, 100, "fixed_128"),
    ]
    rows = []
    for cfg_name, topology, congested, rate, est_mode in configs:
        services_s = [pf + g / rate for pf, g in zip(prefills_s, gen_tokens, strict=True)]
        base_requests = []
        for j, (arr, pf, svc) in enumerate(zip(arrivals_s, prefills_s, services_s, strict=True)):
            base_requests.append(replace(
                template[j], request_id=f"azure_{j}", arrival_s=arr, arrival_step=int(arr // 60),
                workload_type="llm_inference", gpu_memory_gb=24, service_time_s=svc,
                estimated_service_time_s=pf + 128.0 / rate, energy_kwh=svc * 0.00024,
                slo_seconds=30.0, weights=WEIGHTS["Balanced"]))
        day = topology(i, *env, congested)
        total_slots = sum(st.spec.gpu_capacity for st in day.sites().values())
        span_s = max(1.0, arrivals_s[-1] - arrivals_s[0])
        rho = sum(services_s) / (span_s * total_slots)
        for arm in COMPARATORS:
            row = run_azure_online(day, base_requests, gen_tokens, prefills_s, rate, arm, seed, est_mode)
            row.update(
                config=cfg_name,
                sites=len(day.sites()),
                total_slots=total_slots,
                tokens_per_s=rate,
                estimator=est_mode,
                rho=round(rho, 3),
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(suite.OUT_DIR / "sensitivity_azure.csv", index=False)


def arrival_control(job):
    scenario, day_id, seed, arrivals, *env = job
    day = suite.ReplayDay(day_id, *env, True)
    requests = suite.generate_day_workload(arrivals, seed, day_id, scenario)
    row, decisions = suite.run_online(
        day, requests, scenario, "A3_queue_only", seed, arrival_lookup=True)
    sites = day.sites()
    codes = {sid: index for index, sid in enumerate(sites, 1)}
    codes[None] = 0
    choices = bytes(codes[d.selected_site] for d in decisions)
    path = suite.OUT_DIR / "blocks" / f"{scenario}_{day_id}_{seed}.npz"
    with np.load(path) as ledger:
        if list(ledger["sites"]) != list(sites):
            raise ValueError(f"Site order differs in {path}")
        selected = np.frombuffer(choices, dtype=np.uint8)
        if not np.array_equal(selected > 0, ledger[A3] > 0):
            raise ValueError(f"Unequal admissions for {path}")
        row["different_sites"] = int(np.count_nonzero(selected != ledger[A3]))
        row["different_from_poll"] = int(np.count_nonzero(selected != ledger["A3_queue_only"]))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--part", choices=["all", "sweeps", "azure", "io", "arrival"], default="all")
    args = parser.parse_args()
    suite.OUT_DIR.mkdir(exist_ok=True, parents=True)
    jobs, _ = suite.inputs()
    if args.part in ("arrival", "all"):
        paired = [job for job in jobs if job[0].endswith("congested")]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(arrival_control, paired))
        pd.DataFrame(rows).to_csv(suite.OUT_DIR / "sensitivity_arrival.csv", index=False)
        print(f"Completed {len(rows)} arrival-time controls", flush=True)
    jobs = [j for j in jobs if j[0].endswith("congested") and j[2] == 40]
    if args.part in ("sweeps", "all"):
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(sweeps, j): j[:3] for j in jobs}
            for fut in as_completed(futures):
                rows.extend(fut.result())
                print(futures[fut], len(rows), flush=True)
        frame = pd.DataFrame(rows).sort_values(["scenario", "day", "arm"], kind="stable")
        for name, sub in frame.groupby("experiment"):
            sub.dropna(axis=1, how="all").to_csv(suite.OUT_DIR / f"sensitivity_{name}.csv", index=False)
    if args.part in ("azure", "all"):
        azure_replay(jobs[0])
    if args.part in ("io", "all"):
        io_benchmark(jobs[0])


if __name__ == "__main__":
    main()
