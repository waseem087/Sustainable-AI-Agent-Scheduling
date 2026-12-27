# Complete 12-Step Research Workflow & Reproducibility Log

This engineering log links each stage of our reproduction-first methodology to tracked source modules, datasets, benchmark scripts, automated checks, and CSV summaries inside this repository.

> **Archival Note:** Tables and run counts in Steps 9–11 below reflect an earlier preliminary snapshot (`1,080` + `90` runs) retained for engineering provenance. For the final published counts (`1,462` core runs, `7,776` bound windows, `20` completion-based Azure runs, `800` dual-T4 records, and `864` Shapley compliance-cost replays), see [README.md](../README.md) and `results/ecotrust_v2/runs_10day.csv`.

---

## Steps 1–2: Reference Selection & Reproducibility Audit

- **Upstream Study:** Y. Jiang, R. Basu Roy, R. Kanakagiri, and D. Tiwari, *WaterWise: Co-optimizing Carbon- and Water-Footprint Toward Environmentally Sustainable Cloud Computing*, *Proc. 30th ACM SIGPLAN PPoPP*, 2025, pp. 297–311 (`10.1145/3710848.3710891`).
- **Vendored Artifact:** `baseline/waterwise/` (cloned from `https://github.com/LukeJYK/PPoPP25_WaterWise`, retaining `baseline/waterwise/LICENSE` under Apache-2.0).

| Pre-Check Item | Status | Repository Artifact |
| :--- | :--- | :--- |
| Upstream source & license | Intact | `baseline/waterwise/main.py`, `utils.py`, `optimizer/` |
| Launcher scripts & config | Intact | `run_borg.sh`, `run_alibaba.sh`, `run_alibaba_one_day.sh`, `run_motivation.sh` |
| Bundled workload & grid traces | Intact | `borg_trace/`, `alibaba_trace/`, `data/{ci,ewif,wet_bulb}/`, `data/*.json` |
| Solver & runtime dependencies | Verified | `numpy`, `pandas`, `pulp`, `scipy`, `matplotlib`, `pytest` (CPU-only) |
| Published reference figures | Intact | `baseline/waterwise/evaluations/{fig5,fig9,fig10,fig11,fig13}.pdf` |

---

## Step 3: Input Traces & Environmental Series (`baseline/waterwise/`)

| Dataset / Trace | Source Origin | Size & Granularity | Usage in `EcoTrust` (`experiments/run_ecotrust_10day_suite.py`) |
| :--- | :--- | :--- | :--- |
| **Google Borg Arrivals** | `borg_trace/app1..app10_instances.csv` | `10` CSVs × `14,400` rows (`144,000` rows total; `234,765` 10-day jobs; `16,707` on Day 1) | Replayed across all `10` days (`240` hr) with `0.75×` base scaling (`Borg Moderate`) and twice-daily `2.0×` spikes (`Borg Congested`). |
| **Alibaba GPU/VM Arrivals** | `alibaba_trace/app1..app10_instances.csv` | `10` CSVs × `14,400` rows (`144,000` rows total; `1,967,979` 10-day jobs; `41,170` on Day 1) | Per-day factor `min(0.42, 10.2 / mean_raw)` keeps heavy micro-burst variance while matching congested daily request scale. |
| **Carbon Intensity (`CI`)** | `data/ci/*.txt` (Electricity Maps) | `5` sites × `240` hourly readings | Interpolated linearly across `14,400` min (`60×` repeated in baseline; Zurich `29.8` to Mumbai `687.0 gCO2e/kWh` 10-day means). |
| **Electricity Water (`EWIF`)** | `data/ewif/*.txt` (Electricity Maps) | `5` sites × `240` hourly readings | Combined via `(WUE + PUE * EWIF) * (1 + WSF)`; linear minute ramps under EcoTrust runs (`PUE = 1.2` baseline, per-site `PUE` `1.15–1.35` in v2). |
| **Wet-Bulb Temperature** | `data/wet_bulb/*.txt` (Meteologix) | `240` points (`60×` repeat; `180×` Mumbai) | Drives cubic `WUE` (`s=3`) and grounds municipal drought cutoffs (`90th` percentile threshold: Madrid `19.32°C`, Oregon `17.59°C`, Mumbai `27.04°C`). |
| **Stress & Hardware Metadata** | Aqueduct `WSF`, adequacy, cloud TEE rollouts | `8` cloud–edge sites across `eu`, `us`, `apac` | Grounded drought (`WSF >= 0.40`), legal residency zones, and attestation support (`Zurich`, `Madrid`, `Oregon` = Yes; `Milan`, `Mumbai` = No); data classes & runtime noise sampled per trace day. |

---

## Step 4: Baseline Audit Findings

Running `WaterWise` via a 10-minute sliding-window MILP assumes uniform zone eligibility, omits hardware enclave checks, repeats hourly environmental inputs `60×`, and leaves five code-level behaviors undocumented:
1. `utils.py` iterates raw `os.listdir()`, ordering `app10_instances.csv` ahead of `app2_instances.csv` and shifting Day-1 Seed-40 Borg Base carbon by **`9.63%`** (`47,285.4` numeric vs. `43,131.8 gCO2e`; `+10.14%` vs. 3-seed mean `42,933.9 gCO2e`).
2. Optimizer wrappers import `pulp.PULP_CBC_CMD` (**CBC**) while documentation cites **GLPK**.
3. Baseline documentation states `node_capacity=35`, whereas `run_alibaba.sh` and `run_alibaba_one_day.sh` pass `--node_capacity=260`.
4. `CI` and `EWIF` series duplicate hourly values identically `60×` (`180×` for Mumbai wet-bulb).
5. Output tuple positions vary between `base` (`idx 3`), `waterwise` (`idx 4`), and single-objective scripts (`idx 2`).

---

## Steps 5–6: Baseline Reproduction (`23` Runs, `results/baseline/`)

- **Host Platform (`results/baseline/environment.json`):** Windows 11 (`Windows-11-10.0.26200-SP0`, `AMD64`), Intel Core `i7-8665U @ 1.90 GHz` (`8` logical CPUs), `15.82 GiB` RAM; Python `3.14.4`, NumPy `2.4.6`, pandas `3.0.3`, PuLP `2.9.0` (`CBC`), SciPy `1.17.1`. Cross-platform notes cover macOS (`arm64` / `x86_64`) and Linux in `SETUP.md`.

| Reproduced Configuration | Published Reference Trend | Local 1-Day `baseline_summary.csv` | Root Cause / Observation |
| :--- | :--- | :--- | :--- |
| Borg `listdir`, `cap=35` (`n=3`, `θ=0.5`) | `~28.0%` C / `~17.9%` W (10d) | **`-29.80%` C** (`42,933.9 -> 30,140.5`), **`-20.40%` W** (`1,059.4 -> 843.3`), wall `3.00 -> 82.70 s` | Day-1 window vs. 10-day curve + CBC tie-breaking. |
| Borg numeric sort, `cap=35` (`θ=0.5`) | Unreported (`listdir` default) | **`-31.34%` C** (`47,285.4 -> 32,467.1`), **`-20.31%` W** (`1,140.1 -> 908.6`), wall `3.33 -> 85.21 s` | Numeric `app1..app10` order shifts Borg Base by `9.63%` (Seed 40). |
| Alibaba `listdir`, `cap=35` (`n=3`, `θ=0.5`) | `~16.9%` C / `~14.6%` W (`cap=260`) | `15,134 -> 14,855` jobs, **`-10.7%/job` C** (`40,790.7 -> 35,736.5`), **`-4.8%/job` W**, wall `35.93 -> 137.60 s` | `cap=35` causes severe queue backlog; `carbon_opt`/`water_opt` stall (`12,562`/`12,569` jobs in `598.12`/`571.31 s`). |
| Alibaba `listdir`, `cap=260` (`seed=40`, `θ=0.5`) | Matches `run_alibaba*.sh` override | **`41,170 / 41,170` jobs**, **`-21.66%` C** (`110,379.5 -> 86,472.6`), **`-12.18%` W** (`3,032.7 -> 2,663.5`), wall `9.39 -> 77.62 s` | `7.4×` capacity override clears saturation backlog. |

---

## Steps 7–8: Research Gaps Addressed in v2

1. **Missing Compliance Guarantees:** Weighted penalties cannot block residency breaches, missing TEEs, or acute municipal drought caps when grid intensities swing sharply.
2. **No Tamper-Evident Audit Log:** Regulated AI services require privacy-preserving cryptographic provenance (pseudonymous IDs, no stored prompts) over every admit and reject event.
3. **Intra-Poll Thundering Herds & High MILP Latency:** Periodic batch solvers incur `24–598 s`/day wall time while reactive 60-second pollers saturate low-carbon nodes during bursts and admit drought drift between polls.
4. **Fair Baselines & Full-Horizon Validation:** Evaluating online policies demands head-to-head testing against policy-guarded local-count (`B1`), Join-Shortest-Queue (`B2`), Power-of-Two-Choices (`B3`), and an exact per-minute MILP benchmark (`M0`) across `10` full days.

---

## Steps 9–11: `EcoTrust` v2 Architecture & Experimental Suite (Preliminary `1,080` + `90`-Run Snapshot — Superseded)

### Package Structure (`src/ecotrust_dt/`)
- `models.py`: Immutable site specifications (`gpu_capacity`, `gpu_memory_gb`, `supports_attestation`, `pue`, tariffs, inter-zone RTT) and request governance metadata.
- `policy_filter.py` (`HardPolicyFilter`): Separates VRAM/availability check `H(i,r)` from hard residency/attestation/drought predicate `G(i,r)`; enforces two-stage selection (`S_1` strict SLO, `S_2` relaxes SLO only) with fail-closed rejection and separate OOM accounting.
- `digital_twin.py` (`StateSynchronizer` / `LightweightDigitalTwin`): Non-clairvoyant per-site slot estimator advanced using estimated runtime $\hat{T}_r$ (default `25%` clipped noise), reconciled on 60-second heartbeats, with execution-midpoint trend projection ($\Delta t_{i,r} \le 5.0$ min, `15`-step deque, `ema_alpha=0.40`, `trend_beta=0.25`).
- `scheduler.py` (`EcoTrustScheduler`): Fixed domain-calibrated normalization (`CI_REF_MAX=750`, `WI_REF_MAX=25`, `PRICE_REF_MAX=0.25`) across `11` comparative online arms (`O(|S| + max_i C_i)` time).
- `audit.py` (`HashChainedAuditLog`): Keyed `HMAC-SHA256` (`HMAC_K(r_id)[:16]`) linked by canonical `SHA-256` `prev_hash` records, supporting in-memory, buffered JSONL, and batched `fsync` modes (`verify_chain()` integrity).
- `milp_oracle.py` (`ConstrainedMILPOracle`): Myopic per-minute binary MILP oracle (`HiGHS` via `scipy.optimize.milp` and `PuLP/CBC` parity) subject to `F(i,r)=1` and per-minute GPU slot-second capacity slack.

### Main 10-Day Evaluation (`results/ecotrust_v2/runs_10day.csv`, `N = 30` Paired Blocks)

| Scenario & Arm | Carbon (`gCO2e/1k`) | Water (`L/1k`) | Mean Queue (`s`) | $p_{99}$ Lat. (`s`) | Admit (`%`) | SLO\|Adm (`%`) | Gov. Breaches/d |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Borg Moderate** — `A1` (RR) | `589.01 ± 40.25` | `38.19 ± 1.52` | `0.00 ± 0.00` | `34.15 ± 0.08` | `100.00` | `100.00 ± 0.00` | `6,914.4` |
| **Borg Moderate** — **`A3` (EcoTrust)** | **`206.29 ± 44.56`** | **`30.06 ± 2.15`** | **`0.00 ± 0.00`** | **`34.12 ± 0.08`** | **`91.66`** | **`100.00 ± 0.00`** | **`0.0`** |
| **Borg Congested** — `A1` (RR) | `998.00 ± 66.72` | `64.96 ± 2.68` | `0.37 ± 0.24` | `59.01 ± 0.32` | `100.00` | `99.23 ± 0.48` | `8,398.0` |
| **Borg Congested** — `M0` (MILP, `n=10`) | `314.46 ± 55.89` | `54.10 ± 3.78` | `3.28 ± 2.02` | `87.07 ± 52.55` | `91.56` | `95.41 ± 2.14` | `0.0` |
| **Borg Congested** — `B1` (`Pol-LocalCnt`) | `333.92 ± 57.23` | `55.38 ± 3.64` | `1.73 ± 0.89` | `79.03 ± 15.20` | `91.57` | `98.37 ± 1.03` | `0.0` |
| **Borg Congested** — `B2` (`JSQ+Pol`) | `413.26 ± 77.31` | `59.17 ± 4.38` | `0.32 ± 0.10` | `58.83 ± 0.17` | `91.57` | `99.62 ± 0.17` | `0.0` |
| **Borg Congested** — `B3` (`P2C+Pol`) | `365.68 ± 60.38` | `58.34 ± 4.06` | `0.57 ± 0.31` | `59.74 ± 1.38` | `91.57` | `99.33 ± 0.47` | `0.0` |
| **Borg Congested** — `A2` (`Pol-60s`) | `305.44 ± 52.03` | `54.33 ± 3.71` | `11.94 ± 4.14` | `155.51 ± 27.20` | `91.57` | `82.35 ± 5.56` | `1.0` |
| **Borg Congested** — **`A3` (EcoTrust)** | **`305.47 ± 53.43`** | **`54.25 ± 3.64`** | **`1.18 ± 0.72`** | **`69.40 ± 11.94`** | **`91.57`** | **`98.93 ± 0.84`** | **`0.0`** |
| **Alibaba Congested** — `M0` (MILP, `n=10`) | `340.51 ± 63.38` | `53.17 ± 3.85` | `80.44 ± 249.18` | `813.53 ± 2,346.1` | `91.78` | `91.88 ± 18.02` | `0.0` |
| **Alibaba Congested** — `B1` (`Pol-LocalCnt`) | `350.32 ± 61.34` | `53.95 ± 3.06` | `201.23 ± 610.86` | `1,180.37 ± 3,359.6` | `91.85` | `94.16 ± 14.71` | `0.0` |
| **Alibaba Congested** — **`A3` (EcoTrust)** | **`341.43 ± 63.54`** | **`53.26 ± 3.05`** | **`158.05 ± 480.50`** | **`1,122.22 ± 3,218.6`** | **`91.85`** | **`94.86 ± 13.81`** | **`0.0`** |

- **Additional Sweeps (`results/ecotrust_v2/`):**
  - *Runtime Noise (`sensitivity_duration.csv`, `40` runs):* Varying $\sigma_T \in [0\%, 60\%]$ changes carbon (`305.15–306.02`) and water (`54.19–54.34`) by `<0.29%`, while SLO-over-admitted stays `99.43% -> 98.15%` (`0.0` breaches).
  - *Objective Profiles (`sensitivity_weights.csv`, `50` runs):* Five weighting vectors smoothly steer carbon (`197.9–397.8`), water (`51.76–58.56`), cost (`$0.494–$0.598`), and latency (`0.41–2.86 s`).
  - *Privacy-Tier Mix (`sensitivity_privacy_mix.csv`, `90` runs):* Shifting `Public/Internal/Confidential/Restricted` shares from `55/25/15/5` to `10/20/50/20` leaves EcoTrust at `0.0` breaches (`5,851.1` to `12,990.5`/day unfiltered) and `98.90%–99.08%` SLO (`95.22%–83.03%` admitted).
  - *Audit Disk I/O (`audit_io_overhead.csv`, `14,944` records):* Median decision latency `0.094 ms` (RAM, `0.126 ms` $p_{99}$), `0.119 ms` (buffered JSONL, `0.154 ms` $p_{99}$), and `0.123 ms` (`0.701 ms` $p_{99}$ with batched `os.fsync()/100`) at `100%` chain validity.

---

## Step 12: Cross-System Synthesis & Validation Checklist

| Axis | Upstream `WaterWise` (`PPoPP '25`) | `EcoTrust` v2 (`A3`) |
| :--- | :--- | :--- |
| **Compliance & Drought Safety** | Unchecked (`5,007.4–8,398.0`/d unfiltered Borg breaches; `0.63–0.97`/d polled drought drift) | **`0.0 ± 0.0` violations** and `0` GPU OOMs across all `660` core + `60` privacy-mix synchronous runs |
| **Per-Minute Oracle Gap** | Solves `10`-min batch MILP (`77–598 s`/day) | Recovers **`97.15%`** water on Borg Moderate and **`98.51%–101.40%`** congested savings on Borg & Alibaba (`Seed 40`) |
| **Solver & Tail Speedup** | `61.46 s`/day HiGHS / `75.44 s`/day CBC on Borg; `23.78 s`/day HiGHS on Alibaba | **`6.38 s`/day** (`9.6×` / `11.8×`) on Borg and **`4.05 s`/day** (`5.9×`) on Alibaba; **`42–45×` faster $p_{99}$** even with batched `fsync` |
| **Statistical Advantage vs. Baselines** | — | Beats `B1` across all six Borg metrics ($p_{\mathrm{Holm}} < 10^{-4}$); lowers Borg carbon `16.5%–26.1%` & water `7.0%–8.3%` vs. `B2`/`B3` |
| **Automated Verification** | Reproducible via `reproduce_waterwise.py` (`23` runs) | `22/22` unit tests (`test_ecotrust_dt.py`) + `validate_results_v2.py` + `5` vector PDF/PNG figures (`results/figures/`) |

- *Scope Limitations:* Environmental signals use linearly interpolated `10`-day Electricity Maps/Meteologix series, request privacy tiers and job runtimes remain trace-synthesized (mitigated via the `90`-run mix sweep), TEE capability checks are boolean without WAN quote latency, and trials run single-host without distributed lease coordination.
