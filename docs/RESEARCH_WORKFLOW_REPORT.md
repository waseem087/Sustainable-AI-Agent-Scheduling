# Complete 12-Step Research Workflow & Reproducibility Report

This document maps every stage of the 12-step reproduction-first research workflow to concrete, verifiable artifacts, datasets, code audits, and executed experimental logs in this repository.

---

## Step 1 & Step 2: Paper Selection & Pre-Selection Reproducibility Verification

### Selected Reference Study
- **Title:** *WaterWise: Co-optimizing Carbon- and Water-Footprint Toward Environmentally Sustainable Cloud Computing*
- **Authors:** Yankai Jiang, Rohan Basu Roy, Raghavendra Kanakagiri, and Devesh Tiwari (Northeastern University)
- **Venue & Year:** *30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP '25)*, 2025, pp. 297–311
- **DOI:** `10.1145/3710848.3710891`
- **Official Repository:** `https://github.com/LukeJYK/PPoPP25_WaterWise` (Apache-2.0 license, vendored intact under `baseline/waterwise/` with `baseline/waterwise/LICENSE`)

### Reproducibility Pre-Check Matrix
| Verification Item | Status | Location / Notes |
| :--- | :--- | :--- |
| Official GitHub repository & license | Verified | `baseline/waterwise/` (`Apache-2.0`) |
| Complete optimizer source code | Verified | `baseline/waterwise/main.py`, `utils.py`, `optimizer/{base,waterwise,carbon_opt,water_opt}.py` |
| Experiment shell scripts | Verified | `run_borg.sh`, `run_alibaba.sh`, `run_alibaba_one_day.sh`, `run_motivation.sh` |
| Public datasets bundled | Verified | `borg_trace/`, `alibaba_trace/`, `data/ci/`, `data/ewif/`, `data/wet_bulb/`, `data/fun_profile.json` |
| Software & solver dependencies | Verified | `numpy`, `pandas`, `pulp` (`PULP_CBC_CMD`), `scipy`, `fire`, `matplotlib` |
| Hardware requirements | Verified | CPU-only (authors used 5-core CPU, 16 GB RAM; no proprietary GPU cluster required) |
| Published reference plots | Verified | `baseline/waterwise/evaluations/{fig5,fig9,fig10,fig11,fig13}.pdf` |

---

## Step 3: Dataset Study & Documentation

All datasets used in both the baseline reproduction and EcoTrust-DT evaluation are bundled in `baseline/waterwise/`:

| Dataset | Source | Samples / Size | Modality / Type | Key Characteristics | Split & Preprocessing |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dataset 1: Google Borg Trace** (`borg_trace/app1..app10_instances.csv`) | Google Cluster Data (`github.com/google/cluster-data`) | `10` files × `14,399` min = `143,990` rows (`234,765` 10-day jobs; `16,707` Day-1 jobs, mean `11.60` jobs/min) | Tabular time-series (integer job arrivals/min per app) | Steady multi-tenant production arrivals bound to 10 benchmark apps (`black`, `cache`, `canneal`, `dedup`, `graph`, `memory`, `serving`, `media`, `netdedup`, `swaptions`) | Replay trace (no train/test split); Day-1 slice = first `1,440` minutes. Audited both `os.listdir()` and numeric `app1..app10` sorting. |
| **Dataset 2: Alibaba VM Cloud Trace** (`alibaba_trace/app1..app10_instances.csv`) | Alibaba Cluster Trace (`github.com/alibaba/clusterdata`) | `10` files × `14,399` min = `143,990` rows (`1,967,979` 10-day jobs; `41,170` Day-1 jobs, mean `28.59` jobs/min) | Tabular time-series (integer job arrivals/min per app) | `2.46×` denser Day-1 arrivals than Borg with sharp multi-job micro-bursts that stress regional queues | Replay trace; Day-1 slice = first `1,440` minutes (`0.36×` scaled in `alibaba_congested` to `15,973` AI-agent requests matching Borg's `15,430` congested scale). |
| **Grid Carbon Intensity (`CI`)** (`data/ci/*.txt`) | Electricity Maps (`electricitymaps.com`) | `5` regions × `240` hourly points (`10` days) | Numeric time-series (`gCO2e/kWh`) | Spans low-carbon nuclear/hydro Zurich (`~86`) to coal-heavy Mumbai (`~747`) | Baseline repeats each hourly value `60×`; EcoTrust-DT tests both piecewise-flat (`normal`/`stress`) and linearly interpolated minute ramps (`congested`). |
| **Electricity Water Intensity (`EWIF`)** (`data/ewif/*.txt`) | Electricity Maps + fuel-mix water factors | `5` regions × `240` hourly points | Numeric time-series (`L/kWh`) | Captures indirect thermoelectric cooling/hydro water draw per kWh | Repeated `60×` in baseline; linearly interpolated in congested regimes. |
| **Wet-Bulb Temperature** (`data/wet_bulb/*.txt`) | Meteologix (`meteologix.com`) | `240` hourly points (`79` 3-hour points in Mumbai) | Meteorological time-series (`°C`) | Converted to `°F` to compute on-site cooling `WUE` via cubic polynomial with `s=3` | Repeated `60×` (`180×` for Mumbai) in baseline; linearly interpolated in congested regimes. |
| **Execution & Power Profiles** (`data/fun_profile.json`, `region_mix_2023.json`, `transfer.json`) | Measured on AWS `m5.metal` + Aqueduct `WSF` | `10` apps; `5` geo-distributed regions (Zurich, Madrid, Oregon, Milan, Mumbai) | JSON system/regional metadata | Execution mean/std (s), power (W), cross-region transfer overhead, and regional Water Stress Factor (`WSF`: `0.065` Zurich to `0.6649` Mumbai) | Used directly in baseline; extended in EcoTrust-DT with explicit synthetic AI-agent privacy classes (`public` 35%, `internal` 30%, `confidential` 25%, `restricted` 10%), residency rules, TEE flags, and LLM/RAG SLOs. |

---

## Step 4: Deep Understanding of the Original Paper

- **Problem Addressed & Importance:** Carbon-only cloud schedulers shift workloads to low-carbon regions that may suffer high wet-bulb temperatures or severe watershed stress (`WSF`), inadvertently increasing freshwater consumption; conversely, water-only schedulers shift jobs into fossil-heavy grids.
- **Proposed Solution & Cloud Architecture:** WaterWise dispatches batch/parallel jobs across 5 geo-distributed cloud regions using a 10-minute sliding-window Mixed-Integer Linear Program (MILP) with equal carbon/water weights ($\lambda_c = \lambda_w = 0.5$, historical reference weight $\lambda_{\mathrm{ref}} = 0.1$, $\mathrm{PUE} = 1.2$, delay-tolerance threshold $\in \{0.25, 0.5, 0.75, 1.0\}$).
- **Baselines & Metrics:** Compared against Round-Robin/Base (`base`), Carbon-Greedy LP (`carbon_opt`), and Water-Greedy LP (`water_opt`) on operational + embodied carbon, stress-adjusted water consumption, and job completion latency.
- **Assumptions & Acknowledged Limitations:** Assumes all 5 regions are legally interchangeable for every job, trusts plain-text cluster execution without TEE hardware attestation, assumes static per-hour telemetry, and solves centralized MILPs per minute.
- **Unclear / Undocumented Implementation Details Uncovered by Code Audit:**
  1. `utils.py` uses unsorted `os.listdir()`, binding `app10_instances.csv` before `app2_instances.csv` on NTFS/ext4 (`9.6%` footprint shift).
  2. Paper text states `GLPK`, whereas `optimizer/*.py` invokes PuLP's `PULP_CBC_CMD` (`CBC`) solver.
  3. `README.md` specifies `node_capacity=35` per region (`175` total), whereas `run_alibaba.sh` and `run_alibaba_one_day.sh` pass `--node_capacity=260`.
  4. Hourly `CI`/`EWIF` series are step-duplicated `60×`, creating zero intra-hour gradient.
  5. Log tuple indices differ across optimizers (`index 3` in `base`, `index 4` in `waterwise`, `index 2` in `carbon_opt`/`water_opt`).

---

## Step 5 & Step 6: Initial Reproduction Report (`Original vs. Reproduced vs. Difference`)

### Evaluation Host & Software Stack (`results/baseline/environment.json`)
- **Host OS & CPU:** Windows 11 (`Windows-11-10.0.26200-SP0`, AMD64), Intel Core `i7-8665U @ 1.90 GHz` (`8` logical CPUs), `15.82 GiB` RAM (CPU-only)
- **Software Versions:** Python `3.14.4`, NumPy `2.4.6`, pandas `3.0.3`, PuLP `2.9.0` (`PULP_CBC_CMD`), SciPy `1.17.1`, Matplotlib `3.10+`
- **Cross-Platform Support:** Verified POSIX path handling and OS hardware probes for Windows, macOS (Intel & Apple Silicon), and Linux (`SETUP.md`, `README.md`).

### Original Paper vs. Reproduced Baseline (`threshold = 0.5`, 23 Executed Runs)
| Trace & Metric (`th = 0.5`) | Original Paper (`PPoPP '25` 10-Day `fig5`/`fig9`) | Reproduced 1-Day Result (`baseline_summary.csv`) | Difference ($\Delta$) | Root-Cause Investigation |
| :--- | :--- | :--- | :--- | :--- |
| **Borg Carbon Saving (%)** (`listdir`, `cap=35`, 3 seeds) | `~28.0%` | **`29.80%`** (`42,933.93 -> 30,140.49`) | **`+1.80 pp`** | 1-day (`1,440` min) vs. 10-day (`14,400` min) grid window + `CBC` vs. `GLPK` tie-breaking. |
| **Borg Water Saving (%)** (`listdir`, `cap=35`, 3 seeds) | `~17.9%` | **`20.40%`** (`1,059.42 -> 843.32`) | **`+2.50 pp`** | Same Day-1 meteorological window; monotone threshold trend (`0.25 -> 1.0`) matches Fig. 5 exactly. |
| **Borg Carbon / Water Saving (%)** (`numeric sort`, `cap=35`) | Undocumented (`os.listdir()` assumed) | **`31.34%` C / `20.31%` W** (`47,285.44 -> 32,467.14` C) | **`+9.6%` raw footprint** | Fixing `os.listdir()` so `app2` precedes `app10` changes app-to-power binding by `9.6%`. |
| **Alibaba Carbon / Water Saving (%)** (`README cap=35`, 3 seeds) | `~16.9%` C / `~14.6%` W (published at `cap=260`) | **`12.39%` total C (`10.74%`/job) / `6.51%` total W (`4.76%`/job)** | **`-6.16 pp` C / `-9.84 pp` W** | `README.md` says `cap=35`, overloading queues (`14,855 / 41,170` jobs completed; `carbon_opt` drops to `12,562` jobs in `598.12 s`). |
| **Alibaba Carbon / Water Saving (%)** (`script cap=260`, `seed=40`) | `~16.9%` C / `~14.6%` W (`fig9.pdf`) | **`21.66%` C / `12.18%` W** (`41,170 / 41,170` jobs in `77.62 s`) | **`+4.76 pp` C / `-2.42 pp` W** | Matching `run_alibaba_one_day.sh` (`--node_capacity=260`) eliminates backlog and aligns 1-day savings with the 10-day paper curve. |

---

## Step 7 & Step 8: Identified Research Gaps & Mentor Alignment

From the 23 baseline runs and code audit, four concrete, empirically grounded gaps were established:
1. **Zero Hard Governance Enforcement:** WaterWise has no mechanism for data residency (`EU`/`US`/`APAC`), hardware TEE attestation, or emergency regional drought cutoffs; soft weights cannot guarantee zero legal violations for privacy-sensitive AI-agent prompts and RAG context.
2. **No Tamper-Evident Decision Auditability:** Regulated AI deployments require cryptographic proof of why a request was routed or rejected without logging raw user prompts.
3. **Queue Blindness Between Remote Polls & Solver Contention:** Under Alibaba bursts (`cap=35`), MILP deferral balloons solve time to `571–598 s` (`35–138 ms`/step even for `waterwise`), whereas reactive 60-second polled dispatchers pile bursts onto a single low-carbon region.
4. **Unverified Digital-Twin Claims in Prior Literature:** Existing twin schedulers rarely isolate virtual slot tracking from trend forecasting, report online `MAE`, or report flat-telemetry boundary conditions where lookahead provides zero gain.

---

## Step 9, Step 10, & Step 11: EcoTrust-DT Design, Multi-Trace Evaluation, & $2 \times 2$ Ablation

### Architectural Modules (`src/ecotrust_dt/`)
- **Component A (`HardPolicyFilter`, `policy_filter.py`):** Fail-closed pre-scoring gate $F(i,r)$ enforcing site availability, GPU memory, jurisdiction residency, TEE attestation, drought restrictions, and two-stage SLO fallback (`0` violations by construction).
- **Component B (`LightweightDigitalTwin` + `EcoScore`, `digital_twin.py`, `scheduler.py`):** Tracks live virtual GPU slot reservations between 60-second remote telemetry polls, projects 5-minute Holt/EMA carbon/water/queue trends, records live `MAE`, and ranks feasible sites via min-max normalized 6-term `EcoScore`.
- **Tamper-Evident Audit Layer (`HashChainedAuditLog`, `audit.py`):** Logs pseudonymous 16-char SHA-256 request digests and placement metrics into a verifiable JSONL hash chain (`verify_chain()`).

### Step 11 $2 \times 2$ Component Ablation Results (5 Seeds Each, `results/ecotrust_dt/runs.csv`)
| Ablation Arm | Component A (Hard Policy) | Component B (Digital Twin) | Borg Congested Carbon / 1k | Borg Congested $p_{99}$ (s) / SLO (%) | Alibaba Congested Queue (s) / SLO (%) | Policy Violations (Borg / Alibaba) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A1_round_robin`** (Baseline) | No | No | `963.55 ± 13.61` | `63.94 s` / `99.01%` | `768.08 s` / `37.63%` | `6,256.8` / `6,217.8` |
| **`A1b_dt_no_policy`** (+Comp. B only) | No | Yes | `213.83 ± 2.03` | `67.88 s` / `98.65%` | `1,225.67 s` / `15.63%` | `3,405.4` / `3,814.0` |
| **`A2_current_policy`** (+Comp. A only) | Yes | No | `228.84 ± 2.74` | `111.47 s` / `86.31%` | `419.81 s` / `33.68%` | **`0.0` / `0.0`** |
| **`A3_ecotrust_dt`** (+Comp. A + B) | **Yes** | **Yes** | **`205.94 ± 3.09`** | **`64.02 s` / `92.55%`** | **`360.51 s` / `52.27%`** | **`0.0` / `0.0`** |
| **`A4_stale_dt`** (10-step stale twin) | Yes | Lagged | `228.33 ± 2.29` | `218.70 s` / `86.18%` | `804.23 s` / `20.51%` | `0.0` / `0.0` |
| **`A4_noisy_dt`** (25% noisy twin) | Yes | Noisy | `220.43 ± 3.22` | `63.89 s` / `92.59%` | `381.49 s` / `51.79%` | `0.0` / `0.0` |
| **`A5_carbon_only`** ($\alpha=1$) | Yes | Yes (C only) | `103.77 ± 1.92` | `129.10 s` / `82.77%` | `1,027.63 s` / `34.31%` | `0.0` / `0.0` |
| **`A5_water_only`** ($\beta=1$) | Yes | Yes (W only) | `294.91 ± 3.27` | `154.87 s` / `81.62%` | `1,358.84 s` / `34.77%` | `0.0` / `0.0` |

---

## Step 12: Final System Comparison & Critical Synthesis

| Dimension | Original Paper (`WaterWise`, PPoPP '25) | Reproduced Baseline (`WaterWise` on Local Host) | Proposed Method (`EcoTrust-DT`, `A3`) |
| :--- | :--- | :--- | :--- |
| **Dataset 1 (Google Borg)** | `~28.0%` C & `~17.9%` W saving vs. Base (10d, no policy gates) | `-29.80%` C & `-20.40%` W (`listdir`); `-31.34%` C & `-20.31%` W (`num. sort`) | **Normal:** `-74.30%` C & `-20.68%` W vs. `A1`. **Congested:** `-78.63%` C & `-17.59%` W vs. `A1`; **`-10.00%` C, `-92.26%` queue wait, `-42.57%` $p_{99}$, `+6.24 pp` SLO** vs. `A2` ($p < 2\times 10^{-4}$). |
| **Dataset 2 (Alibaba Trace)** | `~16.9%` C & `~14.6%` W saving vs. Base (10d, `cap=260`, no policy gates) | `-10.74%`/job C at `README cap=35` (backlog); `-21.66%` C & `-12.18%` W at `script cap=260` | **Congested:** `-40.82%` C & `-6.81%` W vs. `A1`; **`-14.13%` queue wait, `-95.08%` queue MAE, and `+18.60 pp` SLO attainment (`33.68% -> 52.27%`, $p=2.32\times 10^{-9}$)** vs. `A2`. |
| **Policy & Privacy Violations** | Unchecked (0 residency/TEE/drought filters) | Unchecked (`4,866.6–6,256.8` violations in unfiltered dispatch) | **`0.0 ± 0.0` violations** across all 120 policy-enforced runs (fail-closed rejection of unattested confidential APAC jobs). |
| **Decision Auditability** | None | Inconsistent JSON tuples, no integrity hashes | **100% verified SHA-256 hash chain** (`verify_chain()`, pseudonymous 16-char request digests, JSONL export). |
| **Scheduling Runtime** | MILP solver (GLPK reported) | `82.71 s`/day Borg, `77.62–137.60 s`/day Alibaba (`571–598 s` single-obj LP) | **`0.131–0.161 ms` per request** (`~2.0–2.5 s` per 15k-request day on CPU, `>30×` faster wall-clock than MILP). |
| **Resource Usage** | 5-core CPU, 16 GB RAM | Intel Core i7-8665U (8 logical CPUs), 15.82 GiB RAM, CPU-only | Lightweight in-memory Python (`O(|S|)` per request, 15-step deque per site, zero external solver or GPU overhead). |

### Summary Answers to Step 12 Reflection Questions
1. **What was successfully reproduced?** All four WaterWise optimizers (`base`, `waterwise`, `carbon_opt`, `water_opt`) across Borg and Alibaba traces (`23` 1-day runs), delay-tolerance monotonicity (`0.25–1.0`), carbon–water objective tension, and Alibaba `cap=260` savings.
2. **What could not be reproduced identically & why?** Exact 10-day GLPK numbers differed by `1.8–4.8 pp` on 1-day runs due to `PULP_CBC_CMD` replacing `GLPK`, 1-day vs. 10-day trace horizon, unsorted `os.listdir()` file binding (`9.6%` shift), and the undocumented `README cap=35` vs. `run_alibaba.sh cap=260` discrepancy.
3. **What research gap was identified?** Absence of hard residency/TEE/drought compliance, absence of tamper-evident decision auditing, vulnerability to intra-poll queue saturation under bursty AI-agent traffic, and uncharacterized Digital-Twin boundary conditions.
4. **How does EcoTrust-DT address the gap & what evidence proves it works?** `HardPolicyFilter` eliminates 100% of violations (`0.0` across 120 runs vs. `1,986–6,257` in `A1`/`A1b`); `LightweightDigitalTwin` cuts queue `MAE` by `95.08%–98.16%`, cutting Borg $p_{99}$ latency by `42.57%` and carbon by `10.00%` while lifting Alibaba SLO attainment by `+18.60 pp` ($p = 2.32 \times 10^{-9}$) in `<= 0.161 ms`/request.
5. **Remaining limitations:** Environmental series are trace-driven (Electricity Maps/Meteologix) with linearly interpolated sub-hourly ramps, governance labels on public traces are synthetic, and TEE attestation is modeled as a capability flag rather than live hardware enclave quote verification.
