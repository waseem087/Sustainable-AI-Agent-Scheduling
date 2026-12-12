# EcoTrust-DT: Sustainable Cloud-Edge AI-Agent Scheduling

Official open-source implementation and experimental reproducibility artifact for **EcoTrust-DT: Digital Sustainability for Cloud--Edge AI-Agent Workloads via Policy-Enforced Carbon--Water Scheduling and Digital-Twin Lookahead**.

- **Environment & Cross-Platform Setup (Windows, macOS Intel/Apple Silicon, Linux):** [SETUP.md](SETUP.md)

## Repository Structure
- `src/ecotrust_dt/` — EcoTrust-DT scheduling and governance framework (`HardPolicyFilter`, `LightweightDigitalTwin`, `EcoTrustScheduler`, `HashChainedAuditLog`).
- `experiments/` — Experiment runners, baseline reproduction harness, figure generator, and statistical validator (`reproduce_waterwise.py`, `run_ecotrust_experiments.py`, `generate_figures.py`, `validate_results.py`).
- `tests/` — Automated unit, invariant, and $2 \times 2$ factorial ablation tests (`test_ecotrust_dt.py`, `10` tests).
- `results/` — Machine-generated CSV/JSON summaries (`results/baseline/`, `results/ecotrust_dt/`) and publication vector/raster figures (`results/figures/`).
- `baseline/waterwise/` — Vendored `PPoPP25_WaterWise` baseline artifact (`Apache-2.0`, Jiang et al., ACM SIGPLAN PPoPP '25, DOI: `10.1145/3710848.3710891`).

## Reproducing All Experimental Results (Windows, macOS, & Linux)

> **Note:** Activate your virtual environment first (see [SETUP.md](SETUP.md)). On macOS/Linux outside an active `venv`, substitute `python3` for `python`.

### 1. Run Unit, Invariant, & $2 \times 2$ Ablation Tests (~0.02 s)
Verifies fail-closed policy enforcement (`0` violations by construction), unfiltered twin violation exposure (`A1b_dt_no_policy`), SHA-256 audit-chain tamper detection, JSONL audit persistence, full-outage handling, weight normalization, parameter validation, and all 8 scheduler arms (`10` tests):
```bash
python -m unittest discover -s tests -v
```

### 2. Validate Saved Artifacts, Paired $t$-Tests, & Figures (~1 s)
Cross-checks all 23 WaterWise baseline runs, all 160 EcoTrust-DT runs (`0` policy violations across all 120 `A2`–`A5w` runs, `100%` SHA-256 chain verification), exports `paired_ttests_volatile_congested.csv` and `paired_ttests_alibaba_congested.csv`, and verifies all 4 PDF/PNG figures:
```bash
python experiments/validate_results.py
```

### 3. Execute All 160 Paired EcoTrust-DT Runs Across Borg & Alibaba (~3–4 min)
Runs all 8 experimental arms (`A1`, `A1b`, `A2`, `A3`, `A4s`, `A4n`, `A5c`, `A5w`) across 5 seeds (`40–44`) in 4 operating regimes (`normal`, `stress`, `volatile_congested` [Google Borg], and `alibaba_congested` [Alibaba Cloud]):
```bash
python experiments/run_ecotrust_experiments.py
```
Outputs:
- `results/ecotrust_dt/runs.csv` (all 160 individual runs)
- `results/ecotrust_dt/summary_by_arm.csv` (5-seed `mean` and `std` per arm/regime)
- `results/ecotrust_dt/paired_ttests_volatile_congested.csv` & `paired_ttests_alibaba_congested.csv`

### 4. Regenerate Publication Figures (~3 s)
Generates `fig1_waterwise_baseline.pdf/.png`, `fig2_ecotrust_pareto.pdf/.png`, `fig3_policy_and_overhead.pdf/.png`, and `fig4_volatile_congested.pdf/.png`:
```bash
python experiments/generate_figures.py
```

### 5. Reproduce the `PPoPP25_WaterWise` Baseline (23 Runs)
- **Quick 1-Day Demo (~60 s, Borg `base` + `waterwise`, `seed=40`, `threshold=0.5`):**
  ```bash
  cd baseline/waterwise
  python main.py --optimizer=base --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  python main.py --optimizer=waterwise --path=../../results/demo_run --node_capacity=35 --trace_name=borg --threshold=0.5 --time_length=1440 --seed=40
  cd ../..
  ```
- **Full 23-Run Baseline Audit Suite (Borg + Alibaba `cap=35` & `cap=260` + delay-tolerance sweep + `os.listdir()` vs. numeric sort):**
  ```bash
  python experiments/reproduce_waterwise.py
  ```
  Outputs:
  - `results/baseline/environment.json`
  - `results/baseline/baseline_summary.csv`

## Baseline Attribution
`baseline/waterwise/` preserves the official [PPoPP25_WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) artifact under its original Apache-2.0 license (`baseline/waterwise/LICENSE`).
