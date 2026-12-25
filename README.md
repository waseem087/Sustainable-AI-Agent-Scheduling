# EcoTrust Hybrid Reproducibility & IEEE Submission Package

This folder contains the self-contained **EcoTrust Hybrid** codebase, datasets, verified experimental outputs, publication-grade IEEE figures, and both ready-to-submit IEEE manuscripts and compiled PDFs (`fix.tex`/`fix.pdf` for strict 8-page IEEE Conference; `journal.tex`/`journal.pdf` for 12-page IEEE Transactions Journal). Every number in both manuscripts is programmatically reconciled against the executed CSVs in `results/`.

## Manuscripts & Compiled PDFs

- **`fix.tex` / `fix.pdf`** — Strict **8-page** IEEEtran conference paper (`\documentclass[conference]{IEEEtran}`, 4 tables, 4 high-impact PDF figures, 32 IEEE appearance-ordered references, ~214-word abstract, zero spacing overrides, symmetrically balanced final page via `\IEEEtriggeratref{21}`).
- **`journal.tex` / `journal.pdf`** — Comprehensive **12-page** IEEEtran Transactions journal paper (`\documentclass[journal]{IEEEtran}`, 7 tables including Table VI Day-Level Paired Statistics and Table VII Real Azure LLM Trace, all 6 PDF figures, 48 IEEE appearance-ordered references, ~218-word abstract, `\IEEEPARstart` drop cap, running header, and 3 `\begin{IEEEbiographynophoto}` author biographies).
- Both `.tex` files use pure 7-bit ASCII LaTeX and dual-compatible IEEE Times Roman configuration (`\ifXeTeX` loads `TeX Gyre Termes` on Tectonic/XeLaTeX while Overleaf `pdfLaTeX` uses native `IEEEtran` Times automatically).
- Search for `% [NEW-TEXT-REVIEW]` in `fix.tex` and `journal.tex` to locate every new or modified prose block for Turnitin humanization review before submission. For double-blind tracks, uncomment the anonymized `\author` block in the preamble and anonymize the GitHub link at the end of Section I.

## Verification & Reproduction

From this directory (`hybrid/`), with dependencies installed from `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python -m pytest -v tests
python experiments/validate_results_v2.py
```

`experiments/validate_results_v2.py` verifies all 1,462 core runs, 118,076 MILP windows, 23 raw WaterWise outputs, all sensitivity/probe/Azure sweeps, all 6 figures, **100% table-cell reconciliation** (`334` cells in `fix.tex`, `465` cells in `journal.tex`), **and strict IEEE desk-reject checks** (0 non-ASCII characters, 0 out-of-order citations, 0 unreferenced tables/figures/equations/propositions, 0 spacing overrides, `<= 250`-word abstract without URLs, 0 UK spellings/contractions, accurate boldfacing, exact 8-page `fix.pdf` & 12-page `journal.pdf`).

To recompile PDFs locally with Tectonic (or upload `.tex` + `results/figures/fig*.pdf` to Overleaf `pdfLaTeX`):

```powershell
tectonic fix.tex
tectonic journal.tex
```

To rerun experiments and regenerate figures from scratch:

```powershell
python experiments/reproduce_waterwise.py
python experiments/run_ecotrust_10day_suite.py --workers 6
python experiments/run_sensitivity.py --workers 2
python experiments/run_policy_transitions.py
python experiments/report_results.py
python experiments/generate_figures_v2.py
python experiments/validate_results_v2.py
```

The sweep script supports `--part sweeps`, `--part azure`, `--part arrival`, and `--part io`.

## Evidence Summary

- **WaterWise audit (`results/baseline/baseline_summary.csv`, `results/baseline_raw/`)**: 23 one-day runs across Borg and Alibaba verifying the 9.6% `os.listdir()` shift, PuLP/CBC vs. GLPK mismatch, 35-vs.-260 capacity override, and zero-padded Alibaba Days 9–10 (4-worker host wall times).
- **Core multi-trace benchmark (`results/ecotrust_v2/runs_10day.csv`, `blocks/`)**: 1,462 core runs across all 10 Google Borg days ($N=30$ paired blocks) and all 8 active Alibaba days ($N=24$ paired blocks), 118,076 MILP windows (117,958 eligible, max relative MIP gap 0.161%, zero fallbacks), 924 synchronous policy-safe online runs (0 governance breaches, 0 OOMs, 100% HMAC chain verification), full $2\times 2$ midpoint/queue-cushion ablations (`A3n`, `A3m`, `A3q`, `A3`) plus arrival-lookup controls (`sensitivity_arrival.csv`, `paired_midpoint.csv`), and load-matched controls on both traces.
- **Targeted drought-transition & audit I/O sweeps (`transition_probes.csv`, `policy_exposure.csv`, `audit_io_overhead.csv`)**: 480 targeted confidential probes per propagation/quote delay setting across 16 Madrid/Oregon drought onsets demonstrating 0.00% violations under atomic commit recheck vs. 3.75%–37.50% without recheck; local single-host decision + HMAC-SHA256 JSONL timing across 14,927 Borg records with disk-reloaded head+count verification.
- **Out-of-sample real Microsoft Azure conversational LLM trace (`results/ecotrust_v2/sensitivity_azure.csv`)**: 19,366 real conversational prompts from Microsoft Azure (`baseline/azure/AzureLLMInferenceTrace_conv.csv`, Patel et al., ISCA 2024) replayed across 8-site moderate ($\rho=0.38$), 8-site congested ($\rho=0.78$), 5-site cloud-only ($\rho=0.83$), and biased fixed-128-token prior regimes using a strictly causal online running-mean output-length estimator (`causal_output_token_estimates`, verified by `test_azure_causal_estimator_no_future_leakage`).
- **Figures (`results/figures/`)**: Six 320-DPI publication-grade IEEE figures (`fig0_ecotrust_architecture` through `fig5_azure_llm`, PDF + PNG) generated strictly from `results/`.

## Data Attribution

- Vendored [WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) code and traces retain their upstream license in `baseline/waterwise/LICENSE` (Jiang et al., PPoPP 2025, doi:10.1145/3710848.3710891).
- Unmodified [Microsoft Azure 2023 Conversational LLM Trace](https://github.com/Azure/AzurePublicDataset) (`baseline/azure/AzureLLMInferenceTrace_conv.csv`), licensed under CC BY (Patel et al., ISCA 2024, doi:10.1109/ISCA59077.2024.00019).
