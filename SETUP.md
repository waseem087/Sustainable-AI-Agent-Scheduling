# Setup Guide — EcoTrust

This guide explains how to set up the Python environment, install dependencies, and verify all experimental artifacts across Windows, macOS, and Linux.

## 1. Prerequisites
- **Operating Systems:** Windows 10/11, macOS (Apple Silicon `M1`–`M4` and Intel), and Linux (`x86_64` / `aarch64`)
- **Python:** 3.10+ (reference evaluation host: Python 3.14.4, Windows 11, Intel Core i7-8665U, 15.82 GiB RAM)
- **Git:** 2.x+

## 2. Clone and Install Dependencies
```bash
git clone https://github.com/waseem087/Sustainable-AI-Agent-Scheduling.git
cd Sustainable-AI-Agent-Scheduling
```

Create and activate a virtual environment:

**Windows (Command Prompt / PowerShell):**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux (`zsh` / `bash`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
*(Once `.venv` is activated, `python` points to `.venv/bin/python` on macOS/Linux as well as Windows; if running outside a virtual environment on macOS/Linux, substitute `python3` for `python`.)*

## 3. Verify Installation & Saved Artifacts
Run the automated unit, invariant, and edge-case tests (`22` tests):
```bash
python -m unittest discover -s tests -v
```
You should see `Ran 22 tests ... OK`.

Then run the end-to-end artifact and statistical validator:
```bash
python experiments/validate_results_v2.py
```

## 4. Cross-Platform & Apple Silicon Notes (`baseline/waterwise/`)
- **EcoTrust (`src/ecotrust_dt/`, `tests/`, `run_ecotrust_10day_suite.py`, `generate_figures_v2.py`, `validate_results_v2.py`)** is pure Python/NumPy/SciPy and runs natively with identical deterministic outputs across **Windows, macOS (Intel & Apple Silicon), and Linux**.
- **`baseline/waterwise/`** contains the unmodified `PPoPP25_WaterWise` artifact (`Apache-2.0`), which uses `PuLP`'s bundled CBC MILP solver (`PULP_CBC_CMD`). On Apple Silicon Macs (`arm64`), if Rosetta 2 is not installed (`softwareupdate --install-rosetta`), install native ARM64 CBC via Homebrew (`brew install coin-or-tools/coinor/cbc`) so `PuLP` finds `cbc` on `PATH`.
- `baseline/waterwise/data/transfer.json` is loaded relative to `baseline/waterwise/`. When running `baseline/waterwise/main.py` directly, execute it from inside `baseline/waterwise/` (or use `experiments/reproduce_waterwise.py`, which handles working directories automatically on all OSes).
