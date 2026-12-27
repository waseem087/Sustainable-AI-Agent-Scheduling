"""Reproduce the PPoPP25_WaterWise baseline on the local host and summarize real logs.

Runs the unmodified WaterWise optimizers (base, carbon_opt, water_opt, waterwise)
from baseline/waterwise/ under documented hardware/software conditions, plus a
controlled diagnostic comparing default os.listdir() trace ordering vs. numeric
app1..app10 sorting.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pulp

ROOT = Path(__file__).resolve().parents[1]
WW_DIR = ROOT / "baseline" / "waterwise"
RAW_OUT_DIR = ROOT / "results" / "baseline_raw"
SUMMARY_DIR = ROOT / "results" / "baseline"


def collect_environment() -> dict[str, Any]:
    """Capture actual host hardware and Python environment metadata (Windows, macOS, Linux)."""
    cpu_name = platform.processor() or "Unknown"
    ram_gb = None
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name); "
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True,
                timeout=10,
            ).strip().splitlines()
            if len(out) >= 2:
                cpu_name = out[0].strip()
                ram_gb = float(out[1].strip())
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            cpu_name = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5
            ).strip() or cpu_name
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            )
            ram_gb = round(mem_bytes / (1024**3), 2)
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if "model name" in line:
                    cpu_name = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024**2), 2)
                    break
        except Exception:
            pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_name,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pulp": pulp.__version__,
        "solver": "PuLP PULP_CBC_CMD",
    }


def parse_waterwise_outputs(out_dir: Path, optimizer: str, threshold: float) -> dict[str, Any]:
    """Parse carbon, water, latency, and optional overhead JSON logs."""
    opt_dir = out_dir / optimizer
    if optimizer == "base":
        c_path = opt_dir / "carbon.json"
        w_path = opt_dir / "water.json"
        t_path = opt_dir / "time.json"
        oh_path = None
        cw_idx = 2
        lat_idx = 3  # base.py: (seq, dst, mean_exe, sample_exe + transfer + 60*(j - start))
    elif optimizer in ("carbon_opt", "water_opt"):
        c_path = opt_dir / f"carbon_{1 + threshold}.json"
        w_path = opt_dir / f"water_{1 + threshold}.json"
        t_path = opt_dir / f"time_{1 + threshold}.json"
        oh_path = opt_dir / f"overhead_{1 + threshold}.json"
        cw_idx = 1  # (region, value)
        lat_idx = 2  # (region, transfer+exe, transfer+exe+queue)
    else:
        c_path = opt_dir / f"carbon_{1 + threshold}.json"
        w_path = opt_dir / f"water_{1 + threshold}.json"
        t_path = opt_dir / f"time_{1 + threshold}.json"
        oh_path = opt_dir / f"overhead_{1 + threshold}.json"
        cw_idx = 2  # (seq, region, value)
        lat_idx = 4  # waterwise: index 4 includes queueing delay

    c_data = json.loads(c_path.read_text(encoding="utf-8"))
    w_data = json.loads(w_path.read_text(encoding="utf-8"))
    t_data = json.loads(t_path.read_text(encoding="utf-8"))

    carbons = [float(item[cw_idx]) for step in c_data.values() for item in step]
    waters = [float(item[cw_idx]) for step in w_data.values() for item in step]
    latencies = [float(item[lat_idx]) for step in t_data.values() for item in step]

    mean_oh_ms = None
    if oh_path and oh_path.exists():
        oh_vals = json.loads(oh_path.read_text(encoding="utf-8"))
        if oh_vals:
            mean_oh_ms = float(np.mean(oh_vals) * 1000.0)

    n_jobs = len(carbons)
    total_c = float(np.sum(carbons))
    total_w = float(np.sum(waters))
    lat_arr = np.array(latencies, dtype=float)
    return {
        "completed_jobs": n_jobs,
        "total_carbon": round(total_c, 6),
        "carbon_per_job": round(total_c / n_jobs, 6) if n_jobs else 0.0,
        "total_water": round(total_w, 6),
        "water_per_job": round(total_w / n_jobs, 6) if n_jobs else 0.0,
        "mean_latency_s": round(float(np.mean(lat_arr)), 6) if n_jobs else 0.0,
        "p95_latency_s": round(float(np.percentile(lat_arr, 95)), 6) if n_jobs else 0.0,
        "p99_latency_s": round(float(np.percentile(lat_arr, 99)), 6) if n_jobs else 0.0,
        "mean_step_overhead_ms": round(mean_oh_ms, 4) if mean_oh_ms is not None else None,
    }


def run_one(
    optimizer: str,
    trace_name: str,
    threshold: float,
    seed: int,
    time_length: int = 1440,
    node_capacity: int = 35,
    numeric_sort: bool = False,
    pin_lex: bool = False,
    reuse_cached: bool = False,
) -> dict[str, Any]:
    """Execute one WaterWise run in a clean subprocess and parse its outputs."""
    cap_suffix = "" if node_capacity == 35 else f"_cap{node_capacity}"
    tag = f"{trace_name}_{optimizer}_th{threshold}_s{seed}_{'numsort' if numeric_sort else 'listdir'}{cap_suffix}"
    run_dir = RAW_OUT_DIR / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    opt_dir = run_dir / optimizer
    expected_json = opt_dir / ("carbon.json" if optimizer == "base" else f"carbon_{1 + threshold}.json")
    if reuse_cached and expected_json.exists():
        metrics = parse_waterwise_outputs(run_dir, optimizer, threshold)
        prev_wall = 0.0
        prev_csv = SUMMARY_DIR / "baseline_summary.csv"
        if prev_csv.exists():
            prev_df = pd.read_csv(prev_csv)
            m = prev_df[
                (prev_df["trace"] == trace_name)
                & (prev_df["optimizer"] == optimizer)
                & (prev_df["threshold"] == threshold)
                & (prev_df["seed"] == seed)
                & (prev_df["trace_order"] == ("numeric_sorted" if numeric_sort else "os_listdir"))
            ]
            if "node_capacity" in prev_df.columns:
                m = m[m["node_capacity"] == node_capacity]
            if not m.empty:
                prev_wall = float(m.iloc[0]["wall_time_s"])
        return {
            "trace": trace_name,
            "optimizer": optimizer,
            "threshold": threshold,
            "seed": seed,
            "node_capacity": node_capacity,
            "time_length_min": time_length,
            "trace_order": "numeric_sorted" if numeric_sort else "os_listdir",
            "wall_time_s": round(prev_wall, 3),
            **metrics,
        }

    if numeric_sort or pin_lex:
        # Inline wrapper that overrides only utils.read_selected_traces to pin file order
        sort_expr = (
            "key=lambda x: int(re.search(r'(\\d+)', x).group(1))"
            if numeric_sort else ""
        )
        code = (
            "import os, re, pandas as pd, utils, fire, main\n"
            "from pathlib import Path\n"
            "def sorted_traces(which_trace):\n"
            "    app_lst = ['black','cache','canneal','dedup','graph','memory','serving','media','netdedup','swaptions']\n"
            "    d = f'{Path(utils.__file__).parents[0]}/{which_trace}_trace/'\n"
            f"    files = sorted([f for f in os.listdir(d) if f.endswith('.csv')], {sort_expr})\n"
            "    return [pd.read_csv(os.path.join(d, f), header=None).iloc[:, 0].tolist() for f in files], app_lst\n"
            "utils.read_selected_traces = sorted_traces\n"
            "main.read_selected_traces = sorted_traces\n"
            "fire.Fire(main.main)\n"
        )
        cmd = [
            sys.executable,
            "-c",
            code,
            f"--optimizer={optimizer}",
            f"--path={run_dir.as_posix()}",
            f"--node_capacity={node_capacity}",
            f"--trace_name={trace_name}",
            f"--threshold={threshold}",
            f"--time_length={time_length}",
            f"--seed={seed}",
        ]
    else:
        cmd = [
            sys.executable,
            "main.py",
            f"--optimizer={optimizer}",
            f"--path={run_dir.as_posix()}",
            f"--node_capacity={node_capacity}",
            f"--trace_name={trace_name}",
            f"--threshold={threshold}",
            f"--time_length={time_length}",
            f"--seed={seed}",
        ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=WW_DIR, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Run failed ({tag}):\n{proc.stderr}")

    metrics = parse_waterwise_outputs(run_dir, optimizer, threshold)
    return {
        "trace": trace_name,
        "optimizer": optimizer,
        "threshold": threshold,
        "seed": seed,
        "node_capacity": node_capacity,
        "time_length_min": time_length,
        "trace_order": "numeric_sorted" if numeric_sort else "os_listdir",
        "wall_time_s": round(wall_s, 3),
        **metrics,
    }


def main() -> None:
    reuse_cached = "--reuse-cached" in sys.argv
    pin_lex = "--pin-lex" in sys.argv
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    RAW_OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = collect_environment()
    borg_dir = WW_DIR / "borg_trace"
    raw_files = [f for f in os.listdir(borg_dir) if f.endswith(".csv")]
    env["borg_trace_files_os_listdir"] = raw_files
    env["borg_trace_files_lex"] = sorted(raw_files)
    env["borg_trace_files_numeric"] = sorted(raw_files, key=lambda x: int(re.search(r"(\d+)", x).group(1)))
    env["pin_lex"] = pin_lex
    (SUMMARY_DIR / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("Environment:", json.dumps(env))

    runs: list[tuple[str, str, float, int, bool, int]] = [
        # 1. Diagnostic: os.listdir() vs numeric sort on Borg (1 day, seed=40, th=0.5, cap=35)
        ("base", "borg", 0.5, 40, False, 35),
        ("waterwise", "borg", 0.5, 40, False, 35),
        ("base", "borg", 0.5, 40, True, 35),
        ("waterwise", "borg", 0.5, 40, True, 35),
        # 2. Threshold sweep on Borg (seed=40, default listdir, cap=35)
        ("waterwise", "borg", 0.25, 40, False, 35),
        ("waterwise", "borg", 0.75, 40, False, 35),
        ("waterwise", "borg", 1.0, 40, False, 35),
        ("carbon_opt", "borg", 0.5, 40, False, 35),
        ("water_opt", "borg", 0.5, 40, False, 35),
        # 3. Multi-seed on Borg (seeds 41, 42, cap=35)
        ("base", "borg", 0.5, 41, False, 35),
        ("waterwise", "borg", 0.5, 41, False, 35),
        ("base", "borg", 0.5, 42, False, 35),
        ("waterwise", "borg", 0.5, 42, False, 35),
        # 4. Multi-seed on Alibaba trace under README setting (node_capacity=35)
        ("base", "alibaba", 0.5, 40, False, 35),
        ("waterwise", "alibaba", 0.5, 40, False, 35),
        ("carbon_opt", "alibaba", 0.5, 40, False, 35),
        ("water_opt", "alibaba", 0.5, 40, False, 35),
        ("base", "alibaba", 0.5, 41, False, 35),
        ("waterwise", "alibaba", 0.5, 41, False, 35),
        ("base", "alibaba", 0.5, 42, False, 35),
        ("waterwise", "alibaba", 0.5, 42, False, 35),
        # 5. Diagnostic: Alibaba under run_alibaba_one_day.sh setting (node_capacity=260 vs README 35)
        ("base", "alibaba", 0.5, 40, False, 260),
        ("waterwise", "alibaba", 0.5, 40, False, 260),
    ]

    from concurrent.futures import ThreadPoolExecutor

    def run_case(case):
        opt, trace, threshold, seed, numeric, capacity = case
        row = run_one(opt, trace, threshold, seed, node_capacity=capacity,
                      numeric_sort=numeric, pin_lex=(pin_lex and not numeric), reuse_cached=reuse_cached)
        print(case, row["completed_jobs"], row["wall_time_s"], flush=True)
        return row

    # Each subprocess owns a separate output directory. Start the longest jobs first.
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {case: pool.submit(run_case, case) for case in sorted(
            runs, key=lambda r: (r[1] != "alibaba", r[0] not in ("carbon_opt", "water_opt")))}
        rows = [jobs[case].result() for case in runs]

    csv_path = SUMMARY_DIR / "baseline_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
