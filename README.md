# EcoTrust — Reproducibility Artifact

Source package, test suite, and benchmark runners for **EcoTrust** (fail-closed carbon/water online placement for AI-agent GPU workloads).

![EcoTrust Architecture](results/figures/fig0_ecotrust_architecture.png)

- Setup instructions: [SETUP.md](SETUP.md)

## Directory Layout
- `src/ecotrust_dt/` — Core library (`HardPolicyFilter`, `StateSynchronizer` / `LightweightDigitalTwin`, `EcoTrustScheduler`, `ConstrainedMILPOracle`, `HashChainedAuditLog`).
- `experiments/` — Benchmark drivers, plotting script, and artifact checker:
  - `reproduce_waterwise.py` (23-run `PPoPP25_WaterWise` baseline audit)
  - `run_ecotrust_10day_suite.py` (1,080-run 10-day Borg + Alibaba + per-minute MILP-oracle suite + sensitivity sweeps)
  - `run_privacy_sensitivity_v2.py` (90-run 10-day Borg privacy-tier mix sensitivity sweep)
  - `generate_figures_v2.py` (TrueType vector PDF + PNG figure builder)
  - `validate_results_v2.py` (CSV invariant + Table IV cell reconciler)
- `tests/test_ecotrust_dt.py` — 22 automated unit, non-clairvoyance, MILP-parity, drought-drift, and HMAC-chain tests.
- `results/baseline/` & `results/ecotrust_v2/` — Saved CSV/JSON outputs; `results/figures/` — PDF/PNG figures.
- `baseline/waterwise/` — Vendored `PPoPP25_WaterWise` codebase (`Apache-2.0`, Jiang et al., PPoPP '25, `10.1145/3710848.3710891`).

## Quick Verification & Reproduction

1. **Run all 22 unit & invariant tests (<1 s):**
   ```bash
   python -m pytest -v tests/test_ecotrust_dt.py
   ```
2. **Validate all saved CSVs, invariants, figures, & manuscript Table IV cells (~1 s):**
   ```bash
   python experiments/validate_results_v2.py
   ```
3. **Regenerate all 5 vector PDF/PNG figures (~3 s):**
   ```bash
   python experiments/generate_figures_v2.py
   ```
4. **Execute full 1,080-run 10-day multi-trace + Per-Minute Constrained-MILP Oracle suite (~18 min on 6 workers):**
   ```bash
   python experiments/run_ecotrust_10day_suite.py
   ```
5. **Execute 90-run 10-day privacy-tier mix sensitivity sweep (~2 min):**
   ```bash
   python experiments/run_privacy_sensitivity_v2.py
   ```
6. **Reproduce 23-run WaterWise baseline audit:**
   ```bash
   python experiments/reproduce_waterwise.py
   ```

## License & Baseline Attribution
`baseline/waterwise/` retains the upstream [PPoPP25_WaterWise](https://github.com/LukeJYK/PPoPP25_WaterWise) code under Apache-2.0 (`baseline/waterwise/LICENSE`).
