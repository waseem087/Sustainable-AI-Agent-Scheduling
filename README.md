# EcoTrust-DT: Sustainable AI-Agent Scheduling

Reproducible research codebase and IEEE conference manuscript for **EcoTrust-DT: Policy-Enforced Carbon- and Water-Aware Scheduling with Lightweight Digital-Twin Lookahead for AI-Agent Workloads**.

For environment installation instructions, see [SETUP.md](SETUP.md).

## Repository Structure
- `baseline/waterwise/` — Official `PPoPP25_WaterWise` baseline (`Apache-2.0`, Jiang et al., PPoPP '25, DOI: `10.1145/3710848.3710891`).
- `src/ecotrust_dt/` — Proposed EcoTrust-DT framework (`HardPolicyFilter`, `LightweightDigitalTwin`, `EcoTrustScheduler`, `HashChainedAuditLog`).
- `tests/` — Automated unit and invariant tests (`test_ecotrust_dt.py`).
- `experiments/` — Reproducible runners (`reproduce_waterwise.py`, `run_ecotrust_experiments.py`, `generate_figures.py`).
- `results/` — Machine-generated CSV/JSON summaries (`results/baseline/`, `results/ecotrust_dt/`) and figures (`results/figures/`).
- `main.tex` — IEEE conference manuscript (`\documentclass[conference]{IEEEtran}`) built strictly from verified local results.

## Step-by-Step Procedure to Reproduce All Results (Windows, macOS, & Linux)

> **Note:** Activate your virtual environment first (see [SETUP.md](SETUP.md)). On macOS/Linux without an active `venv`, use `python3` in place of `python`. All commands use POSIX forward slashes (`/`), which work across `zsh`/`bash` (macOS/Linux), PowerShell, and modern Windows `python`.

### 1. Run Unit, Invariant, & Edge-Case Tests (~0.02 s)
Verifies hard policy enforcement (`0` violations by construction), SHA-256 audit-chain tamper detection, JSONL audit persistence, full-outage fail-closed handling, weight auto-normalization, parameter validation, and all 7 scheduler arms (`9` tests):
```bash
python -m unittest discover -s tests -v
```

### 2. Validate All Saved Artifacts & Paired $t$-Tests (~1 s)
Cross-checks all 21 baseline runs, all 105 EcoTrust-DT runs (`0` policy violations, `100%` audit verification), exports `results/ecotrust_dt/paired_ttests_volatile_congested.csv`, and verifies all 4 PDF/PNG figures:
```bash
python experiments/validate_results.py
```

### 3. Reproduce All 105 Paired EcoTrust-DT Runs (~2–3 min)
Runs arms `A1`–`A5` across 5 seeds (`40–44`) in `normal` (12,558 requests), `stress` (15,430 requests), and `volatile_congested` (15,430 requests, 23 GPU slots, interpolated real hourly ramps, 60 s remote telemetry polling):
```bash
python experiments/run_ecotrust_experiments.py
```
Outputs:
- `results/ecotrust_dt/runs.csv` (all 105 individual runs)
- `results/ecotrust_dt/summary_by_arm.csv` (5-seed `mean` and `std` per arm/scenario)
- `results/ecotrust_dt/paired_ttests_volatile_congested.csv` (paired two-tailed $t$-tests)

### 4. Regenerate All 4 Paper Figures (~3 s)
Generates `fig1_waterwise_baseline.pdf/.png`, `fig2_ecotrust_pareto.pdf/.png`, `fig3_policy_and_overhead.pdf/.png`, and `fig4_volatile_congested.pdf/.png`:
```bash
python experiments/generate_figures.py
```

### 5. Reproduce the Official `PPoPP25_WaterWise` Baseline
- **Quick Live Demo (~60 s, 1-day Borg `base` + `waterwise`, `seed=40`, `threshold=0.5`):**
  ```bash
  cd baseline/waterwise
  python main.py --optimizer=base --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  python main.py --optimizer=waterwise --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  cd ../..
  ```
- **Full 21-Run Suite (~30–35 min, Borg + Alibaba + threshold sweep + `os.listdir()` vs. numeric sort):**
  ```bash
  python experiments/reproduce_waterwise.py
  ```
  Outputs:
  - `results/baseline/environment.json`
  - `results/baseline/baseline_summary.csv`

## Baseline Attribution
`baseline/waterwise/` preserves the official [PPoPP25_WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) artifact under its original Apache-2.0 license (`baseline/waterwise/LICENSE`).
