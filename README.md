# EcoTrust-DT: Sustainable AI-Agent Scheduling

Reproducible research codebase, 12-step reproduction-to-innovation workflow artifacts, and IEEE conference manuscript for **EcoTrust-DT: Policy-Enforced Carbon- and Water-Aware Scheduling with Lightweight Digital-Twin Lookahead for AI-Agent Workloads**.

- **Environment Setup (Windows, macOS Intel/Apple Silicon, Linux):** [SETUP.md](SETUP.md)
- **Complete 12-Step Research Workflow & Dataset/Reproduction Report:** [docs/RESEARCH_WORKFLOW_REPORT.md](docs/RESEARCH_WORKFLOW_REPORT.md)

## Repository Structure
- `baseline/waterwise/` — Official `PPoPP25_WaterWise` baseline (`Apache-2.0`, Jiang et al., PPoPP '25, DOI: `10.1145/3710848.3710891`).
- `src/ecotrust_dt/` — Proposed EcoTrust-DT framework (`HardPolicyFilter`, `LightweightDigitalTwin`, `EcoTrustScheduler`, `HashChainedAuditLog`).
- `tests/` — Automated unit, invariant, and $2 \times 2$ ablation tests (`test_ecotrust_dt.py`, `10` tests).
- `experiments/` — Reproducible runners and validators (`reproduce_waterwise.py`, `run_ecotrust_experiments.py`, `generate_figures.py`, `validate_results.py`).
- `results/` — Machine-generated CSV/JSON summaries (`results/baseline/`, `results/ecotrust_dt/`) and publication figures (`results/figures/`).
- `docs/RESEARCH_WORKFLOW_REPORT.md` — Detailed documentation of datasets, original-vs-reproduced baseline audit, research gap, $2 \times 2$ component ablations, and Borg + Alibaba final comparison.
- `main.tex` — IEEE conference manuscript (`\documentclass[conference]{IEEEtran}`, 39 Crossref-verified DOI references) built strictly from verified local results.

## Step-by-Step Procedure to Reproduce All Results (Windows, macOS, & Linux)

> **Note:** Activate your virtual environment first (see [SETUP.md](SETUP.md)). On macOS/Linux without an active `venv`, use `python3` in place of `python`. All commands use POSIX forward slashes (`/`), which work across `zsh`/`bash` (macOS/Linux), PowerShell, and modern Windows `python`.

### 1. Run Unit, Invariant, & $2 \times 2$ Component Ablation Tests (~0.02 s)
Verifies hard policy enforcement (`0` violations by construction), Component-B-only violation exposure (`A1b_dt_no_policy`), SHA-256 audit-chain tamper detection, JSONL audit persistence, full-outage fail-closed handling, weight auto-normalization, parameter validation, and all 8 scheduler arms (`10` tests):
```bash
python -m unittest discover -s tests -v
```

### 2. Validate All Saved Artifacts, Paired $t$-Tests, & Manuscript Tables (~1 s)
Cross-checks all 23 WaterWise baseline runs, all 160 EcoTrust-DT runs (`0` policy violations across all 120 `A2`–`A5` runs, `100%` SHA-256 audit verification), exports `paired_ttests_volatile_congested.csv` and `paired_ttests_alibaba_congested.csv`, verifies all 4 PDF/PNG figures, and reconciles every table cell in `main.tex`:
```bash
python experiments/validate_results.py
```

### 3. Reproduce All 160 Paired EcoTrust-DT Runs Across Borg & Alibaba (~3–4 min)
Runs all 8 arms (`A1`, `A1b`, `A2`, `A3`, `A4s`, `A4n`, `A5c`, `A5w`) across 5 seeds (`40–44`) in 4 operating regimes (`normal`, `stress`, `volatile_congested` [Google Borg], and `alibaba_congested` [Alibaba Cloud]):
```bash
python experiments/run_ecotrust_experiments.py
```
Outputs:
- `results/ecotrust_dt/runs.csv` (all 160 individual runs)
- `results/ecotrust_dt/summary_by_arm.csv` (5-seed `mean` and `std` per arm/scenario)
- `results/ecotrust_dt/paired_ttests_volatile_congested.csv` & `paired_ttests_alibaba_congested.csv`

### 4. Regenerate All 4 Paper Figures (~3 s)
Generates `fig1_waterwise_baseline.pdf/.png`, `fig2_ecotrust_pareto.pdf/.png`, `fig3_policy_and_overhead.pdf/.png`, and `fig4_volatile_congested.pdf/.png`:
```bash
python experiments/generate_figures.py
```

### 5. Reproduce the Official `PPoPP25_WaterWise` Baseline (23 Runs)
- **Quick Live Demo (~60 s, 1-day Borg `base` + `waterwise`, `seed=40`, `threshold=0.5`):**
  ```bash
  cd baseline/waterwise
  python main.py --optimizer=base --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  python main.py --optimizer=waterwise --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  cd ../..
  ```
- **Full 23-Run Suite (Borg + Alibaba `cap=35` & `cap=260` + threshold sweep + `os.listdir()` vs. numeric sort):**
  ```bash
  python experiments/reproduce_waterwise.py
  ```
  Outputs:
  - `results/baseline/environment.json`
  - `results/baseline/baseline_summary.csv`

## Baseline Attribution
`baseline/waterwise/` preserves the official [PPoPP25_WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) artifact under its original Apache-2.0 license (`baseline/waterwise/LICENSE`).
