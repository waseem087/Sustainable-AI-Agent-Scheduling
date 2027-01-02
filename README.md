# EcoTrust: Fail-Closed Carbon-Water Cloud Scheduling Artifact

This repository contains the reproducibility artifact, codebase, datasets, verified experimental outputs, automated test suite, and publication figures for **EcoTrust: Fail-Closed Carbon-Water Cloud Scheduling for Regulated AI Inference Workloads**, an $O(|S|)$ fail-closed carbon- and water-aware scheduler for regulated AI inference workloads across federated cloud-edge GPU clusters.

- **Release:** [`v2.0.6`](https://github.com/waseem087/Sustainable-AI-Agent-Scheduling/releases/tag/v2.0.6)
- **Zenodo Archive (all versions / latest):** [`10.5281/zenodo.25696344`](https://doi.org/10.5281/zenodo.25696344)

## Environment Setup & Verification

Tested with Python 3.14.4 (`PuLP==2.9.0` is pinned for exact CBC solver compatibility across all 39 tests):

```bash
python -m pip install -r requirements.txt
python -m pytest -v tests
python experiments/validate_results_v2.py
```

`experiments/validate_results_v2.py` verifies all archived CSVs, hash chains, MILP windows, lower-bound windows, dual-T4 records, Shapley replays, and all 6 publication figures (`fig0`-`fig5`, PDF + PNG). In a standalone checkout it skips `fix.tex`/`journal.tex` reconciliation with an explicit message; to verify the 536 manuscript table cells too, copy `journal.tex` and `journal.pdf` into the repo root before running it.

`python -m pytest -v tests` executes all **39 automated tests** (fail-closed invariants, non-clairvoyance, 5-attack tamper detection, HiGHS/CBC parity, commit rechecks, and causal Azure estimation).

## Run Manifest

| Suite | Count | Key Script / Output |
|---|---|---|
| WaterWise reproduction audit | 23 one-day runs | `experiments/reproduce_waterwise.py`, `results/baseline/baseline_summary.csv` |
| Core multi-trace suite (Borg 10d × 3 seeds + Alibaba 8 active d × 3 seeds) | **1,462 runs** (1,368 online chains, 924 synchronous policy-safe runs) | `experiments/run_ecotrust_10day_suite.py`, `results/ecotrust_v2/runs_10day.csv` |
| MILP solver windows (`M0` 1-min + `M1` 10-min) | **118,076 total** (117,958 eligible: 117,742 optimal, 216 time-limited; 118 empty) | `results/ecotrust_v2/blocks/*.csv.gz` |
| 10-minute lower bound (wait-class LP-dual + MIP bound) | **7,776 windows** (4,320 Borg, 3,456 Alibaba) | `experiments/clairvoyant_bound.py`, `results/ecotrust_v2/bound_windows.csv` |
| WAN drought-transition probes (±145 ms, 16 onsets) | **480 probes / delay setting** | `experiments/run_policy_transitions.py`, `results/ecotrust_v2/transition_probes.csv` |
| Audit I/O microbenchmark (single-host) | **14,927 decisions / mode** | `experiments/run_sensitivity.py --part io`, `results/ecotrust_v2/audit_io_overhead.csv` |
| Microsoft Azure conversational LLM replay (19,366 reqs; 15 causal, 5 fixed 128-token) | **20 deterministic runs** (4 regimes × 5 arms) | `experiments/run_sensitivity.py --part azure`, `results/ecotrust_v2/sensitivity_azure.csv` |
| Dual-T4 live GPU validation (Kaggle `GPU T4 x2`, FP16 `Phi-3.5-mini-instruct`) | **2 runs, 800 chained records** (394 v2 + 384 v1 inferences) | `experiments/run_real_gpu_validation.py`, `results/ecotrust_v2/real_gpu_validation_*.csv`, `results/ecotrust_v2/gpu_audit_logs/` |
| $2^3$ Shapley compliance-cost attribution (`R`, `A`, `D` × `A3`/`B2`) | **864 replays** (54 blocks × 16 runs) | `experiments/run_compliance_cost.py`, `results/compliance_cost/` |

## Reproducing Experiments from Scratch

```bash
python experiments/reproduce_waterwise.py --pin-lex
python experiments/run_ecotrust_10day_suite.py --workers 6
python experiments/clairvoyant_bound.py --workers 4
python experiments/run_sensitivity.py --workers 2
python experiments/run_policy_transitions.py
python experiments/run_compliance_cost.py --workers 4
python experiments/report_results.py
python experiments/generate_figures_v2.py
python experiments/validate_results_v2.py
```

`run_sensitivity.py` also supports targeted parts via `--part sweeps`, `--part azure`, `--part arrival`, and `--part io`.

## Artifact Contents

- **Core Scheduler (`src/ecotrust_dt/`)**:
  - `policy_filter.py`: Stage-1/Stage-2 fail-closed hardware (`H`) and governance (`G`: residency, confidential-GPU attestation, modeled drought caps) gating.
  - `digital_twin.py`: Observable 60 s heartbeat synchronizer, local slot tracker, queue-trend cushion, and optional execution-midpoint horizon hook.
  - `scheduler.py`: $O(|S|)$ scale-invariant five-term `EcoScore` scheduler, optional atomic `commit_check` hook, and comparators (`B1`, `B1b`, `B2` JSQ+Pol, `B3` P2C+Pol sharing the `lookahead` synchronizer, plus `2x2` ablations).
  - `milp_oracle.py`: Matched five-term windowed binary MILP benchmarks (`M0` 1-min, `M1` 10-min) with HiGHS and PuLP/CBC parity backends.
  - `audit.py`: Plain SHA-256 JSONL hash chain with per-log `os.urandom(32)` HMAC-SHA256 pseudonymized request IDs, optional batched `os.fsync()`, and head+count `verify_chain()` (external write-once anchoring assumed, not implemented).
- **WaterWise Reproduction Audit (`results/baseline/baseline_summary.csv`, `trace_file_orders.json`, `borg_s40_order_raw.tar.gz`)**: 23 one-day runs across Borg and Alibaba documenting the **9.63%** Seed-40 shift under Windows NTFS lexicographic `os.listdir()` order (`[app10, app1, app2, ..., app9]`) versus numeric `[app1, ..., app10]` (non-lexicographic Linux `ext4` checkouts produce different shifts unless `--pin-lex` is passed), CBC vs. GLPK solver switch, undocumented 35-vs.-260 Alibaba capacity difference (possibly scaling), saturation at `cap=35`, stepwise/tuple drift, and zero-padded Alibaba Days 9-10. Raw JSON outputs for the 4 Borg Seed-40 order-comparison runs are archived in `borg_s40_order_raw.tar.gz` (2.57 MB).
- **Core Multi-Trace Benchmark (`results/ecotrust_v2/runs_10day.csv`, `blocks/`)**: 1,462 runs across 10 Borg days ($N=30$) and 8 active Alibaba days ($N=24$), load-matched controls, and day-level paired bootstrap/Wilcoxon-Holm statistics (`wilcoxon_holm_daylevel.csv`). `M1` (`MILP-10m`) runs on Borg Seed 40 only ($n=10$ days); on matched Seed-40 runs, `A3` (`337.78 g/1k`) recovers `86.9%` of `M1`'s carbon cut (`332.72 g/1k`) over `B1` (`371.29 g/1k`) with lower water (`54.79` vs. `54.89 wL/1k`; Table IV shows $n=30$ for `A3`/`B1`).
- **10-Minute Lower Bound (`bound_scores.csv`, `bound_windows.csv`)**: Wait-class lower bound across 7,776 windows (max of LP-dual certificate and MIP dual bound; mean per-block gap `9.18%` Borg, `11.26%` Alibaba; ratios of aggregate means `9.25%`, `13.14%`).
- **Azure Conversational LLM Replay (`sensitivity_azure.csv`)**: 19,366 requests (`baseline/azure/AzureLLMInferenceTrace_conv.csv`) across 4 regimes (20 runs): 15 runs across 8-site moderate/congested and 5-site cloud-only using a streaming completion-based causal running-mean estimator (updating only from admitted jobs 60 s after realized client-visible completion), plus 5 runs using a fixed under-estimating 128-token prior on 8-site congested. Under 8-site congested causal replay, `A3` reaches `96.31%` admitted SLO versus `57.70%` with the fixed 128-token prior, trailing `B2` (`99.77%`) and `B3` (`98.65%`).
- **Dual-T4 Prototype Validation (`experiments/run_real_gpu_validation.py`, `results/ecotrust_v2/gpu_audit_logs/`)**: Single-host prototype executed on Kaggle `GPU T4 x2` serving FP16 `microsoft/Phi-3.5-mini-instruct` (3.8B, CUDA 13.0, PyTorch 2.11.0+cu130, 50 ms `pynvml` power metering) with 80 requests/arm using Azure token counts + synthetic text and software-emulated attestation, drought, and WAN delays using fresh policy flags (no distributed revocation lag). JSONL logs are **dispatch logs** whose `slo_met` field reflects predicted dispatch-time deadlines (169/400 v2 and 192/400 v1 disagreements with measured CSV deadlines; Table VIII uses measured completions). Primary v2 run (`causal` estimator, `-0.046 s` bias, `SLO = 30.0 s`): 0 breaches, `39.2%` SLO (`31/79` vs. `27/79` `B1`), `-13.4%` active carbon vs. JSQ at higher $p_{99}$ (`96.48 vs. 80.59 s`), though `B1` (`51.60`) and `A2` (`61.24`) used less active carbon than `A3` (`74.17 gCO2e/1k`). Companion v1 run (executed first, `SLO = 21.8 s`, token-rate estimator): 0 breaches, `-21.5%` active carbon vs. JSQ, `34.2%` vs. `43.4%` `B1` SLO.
- **Shapley Compliance-Cost Attribution (`experiments/run_compliance_cost.py`, `results/compliance_cost/`)**: Exact $2^3$ on/off factorial replay (864 runs, 0 enabled-rule breaches) separating Residency, Attestation, and Drought across congested Borg and Alibaba for `A3` and `B2`.
- **Figures (`results/figures/`)**: Six 320-DPI PDF + PNG figures (`fig0`-`fig5`) generated strictly from archived CSVs.
- **Unit & Replay Tests (`tests/`)**: 39 automated tests covering fail-closed invariants, non-clairvoyance, 5-attack tamper detection, HiGHS/CBC parity, commit rechecks, and causal Azure estimation.

## Data Attribution & License

- Original EcoTrust code is licensed under the Apache License 2.0 (`LICENSE`).
- Vendored [WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) code and traces retain their upstream license in `baseline/waterwise/LICENSE` (Jiang et al., PPoPP 2025, doi:10.1145/3710848.3710891).
- Unmodified [Microsoft Azure 2023 Conversational LLM Trace](https://github.com/Azure/AzurePublicDataset) (`baseline/azure/AzureLLMInferenceTrace_conv.csv`), licensed under CC BY 4.0 (Patel et al., ISCA 2024, doi:10.1109/ISCA59077.2024.00019).
