# EcoTrust: Fail-Closed Carbon–Water Cloud Scheduling Artifact

This repository contains the complete reproducibility artifact, codebase, datasets, verified experimental outputs, automated test suite, and publication figures for **EcoTrust**, an $O(|S|)$ fail-closed carbon- and water-aware scheduler for regulated AI-agent workloads across federated cloud–edge GPU clusters.

## Environment Setup & Verification

Tested with Python 3.14.4 (`PuLP==2.9.0` is pinned for exact CBC solver compatibility across all 39 tests):

```bash
python -m pip install -r requirements.txt
python -m pytest -v tests
python experiments/validate_results_v2.py
```

`experiments/validate_results_v2.py` programmatically verifies all 1,462 core multi-trace runs, 1,368 HMAC-SHA256 audit chains, 118,076 MILP solver windows, 7,776 certified 10-minute LP-dual lower-bound windows, 23 WaterWise reproduction runs, 20 real Microsoft Azure conversational LLM trace runs, all sensitivity and WAN transition probe sweeps, and all 6 publication figures (`fig0`–`fig5`, PDF + PNG).

## Reproducing Experiments from Scratch

```bash
python experiments/reproduce_waterwise.py
python experiments/run_ecotrust_10day_suite.py --workers 6
python experiments/clairvoyant_bound.py --workers 4
python experiments/run_sensitivity.py --workers 2
python experiments/run_policy_transitions.py
python experiments/report_results.py
python experiments/generate_figures_v2.py
python experiments/validate_results_v2.py
```

`run_sensitivity.py` also supports targeted parts via `--part sweeps`, `--part azure`, `--part arrival`, and `--part io`.

## Artifact Contents

- **Core Scheduler (`src/ecotrust_dt/`)**:
  - `policy_filter.py`: Stage-1/Stage-2 fail-closed hardware (`H`) and governance (`G`: residency, confidential-GPU attestation, WRI Aqueduct drought caps) gating.
  - `digital_twin.py`: Strictly observable 60 s heartbeat synchronizer, local slot tracker, queue-trend cushion, and execution-midpoint horizon projection.
  - `scheduler.py`: $O(|S|)$ scale-invariant five-term `EcoScore` scheduler, optional atomic `commit_check` hook, and fair policy-safe comparators (`B1`, `B1b`, `B2` JSQ+Pol, `B3` P2C+Pol, plus `2x2` ablations).
  - `milp_oracle.py`: Matched five-term windowed binary MILP benchmarks (`M0` 1-min, `M1` 10-min) with HiGHS and PuLP/CBC parity backends.
  - `audit.py`: Per-log `os.urandom(32)` keyed HMAC-SHA256 pseudonymized JSONL hash chain with batched `os.fsync()` and anchored head+count `verify_chain()`.
- **WaterWise Reproduction Audit (`results/baseline/baseline_summary.csv`)**: 23 one-day runs across Borg and Alibaba documenting the 9.6% `os.listdir()` shift, CBC vs. GLPK solver switch, 35-vs.-260 Alibaba capacity override, and zero-padded Alibaba Days 9–10.
- **Core Multi-Trace Benchmark (`results/ecotrust_v2/runs_10day.csv`, `blocks/`)**: 1,462 core runs across 10 Google Borg days ($N=30$ paired blocks) and 8 active Alibaba days ($N=24$ paired blocks), 924 synchronous policy-safe online runs (0 governance breaches, 0 OOMs, 100% HMAC chain verification), load-matched controls on both traces, and day-level paired bootstrap/Wilcoxon–Holm statistics (`wilcoxon_holm_daylevel.csv`).
- **Certified 10-Minute Lower Bound (`experiments/clairvoyant_bound.py`, `results/ecotrust_v2/bound_scores.csv`, `bound_windows.csv`)**: Wait-class LP-dual lower bound across 4,320 Borg and 3,456 Alibaba 10-minute windows verified via independent nonnegative dual prices (EcoTrust realized five-term score within 9.18% on Borg and 11.26% on Alibaba).
- **WAN Transition Probes & Audit I/O (`transition_probes.csv`, `policy_exposure.csv`, `audit_io_overhead.csv`)**: 480 targeted confidential probes per propagation/quote delay setting across 16 Madrid/Oregon drought onsets (0.00% breaches under atomic commit recheck vs. 3.75%–37.50% without recheck) and local 14,927-record HMAC JSONL latency benchmarks.
- **Real Microsoft Azure Conversational LLM Trace (`results/ecotrust_v2/sensitivity_azure.csv`)**: Out-of-sample replay of 19,366 prompts (`baseline/azure/AzureLLMInferenceTrace_conv.csv`) across 8-site moderate/congested, 5-site cloud-only, and biased-prior regimes using a strictly causal online running-mean output-length estimator.
- **Real Dual-GPU Prototype Validation (`experiments/run_real_gpu_validation.py`, `results/ecotrust_v2/real_gpu_validation_*.csv/.json`)**: Two live serving runs of FP16 `microsoft/Phi-3.5-mini-instruct` (3.8B) across two physical NVIDIA Tesla T4 GPUs (CUDA 13.0, PyTorch 2.11.0, 50 ms `pynvml` power metering) over 80 paired real Azure prompts per arm (800 total live HMAC-verified records; primary v2 run using causal wall-clock service-time estimation with `-0.046 s` bias, plus companion v1 archive), confirming 0 governance breaches under mid-run drought curtailment, top admitted SLO (`39.2%`), 13.4%–21.5% active carbon cuts vs. JSQ, 0.22–0.24 ms (0.0026%) scheduling overhead, and $R^2=0.9988$–$0.9992$ duration–energy linearity.
- **Figures (`results/figures/`)**: Six 320-DPI PDF + PNG figures (`fig0_ecotrust_architecture` through `fig5_azure_llm`) generated strictly from archived CSVs.
- **Unit & Replay Tests (`tests/`)**: 39 automated tests covering fail-closed invariants, non-clairvoyance, 5-attack tamper detection, HiGHS/CBC parity, commit rechecks, and causal Azure estimation.

## Data Attribution

- Vendored [WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) code and traces retain their upstream license in `baseline/waterwise/LICENSE` (Jiang et al., PPoPP 2025, doi:10.1145/3710848.3710891).
- Unmodified [Microsoft Azure 2023 Conversational LLM Trace](https://github.com/Azure/AzurePublicDataset) (`baseline/azure/AzureLLMInferenceTrace_conv.csv`), licensed under CC BY (Patel et al., ISCA 2024, doi:10.1109/ISCA59077.2024.00019).
