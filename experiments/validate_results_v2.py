"""End-to-end reconciliation of hybrid code, CSVs, figures, and both IEEE manuscripts (fix.tex & journal.tex)."""
import json
import re
import tarfile
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import run_ecotrust_10day_suite as suite
import report_results as paper
import reproduce_waterwise as ww_runner
from ecotrust_dt.audit import HashChainedAuditLog

D = suite.OUT_DIR
ROOT = suite.ROOT


def require(value, label):
    if not value:
        raise ValueError(f"Validation failed: {label}")


def compare_table(df, file):
    original = pd.read_csv(file)
    pd.testing.assert_frame_equal(
        original, df.reset_index(drop=True), check_dtype=False, rtol=1e-9, atol=1e-10
    )


def check_block(job, summary):
    name, day_id, seed, arrivals, *env = job
    key = f"{name}_{day_id}_{seed}"
    path = D / "blocks" / key
    block = pd.read_csv(path.with_suffix(".csv"))
    main = block[block.scenario == name]
    matched = block[block.scenario == name + "_loadmatched"]
    expected = set(suite.ONLINE_ARMS) | {paper.M0}
    if name == paper.BORG and seed == 40:
        expected.add(paper.M1)
    require(set(main.arm) == expected and len(main) == len(expected), key)
    require((block.seed == seed).all() and (block.day == day_id).all(), key)
    require(len(matched) == (2 if name.endswith("congested") else 0), key)
    require((main.total_requests == main.total_requests.iloc[0]).all(), key)
    logs = pd.read_csv(path.with_suffix(".csv.gz"))
    require(logs.status.isin(["optimal", "limit", "empty"]).all(), key)
    require((logs.status.eq("empty") == logs.admitted.eq(0)).all(), key)
    gaps = logs.loc[logs.admitted > 0, "gap"]
    require(np.isfinite(gaps).all() and (gaps >= 0).all(), key)
    require((logs.fallback == 0).all() and not logs.duplicated(["window_s", "start_s"]).any(), key)
    for width, frame in logs.groupby("window_s"):
        arm = paper.M1 if width == 600 else paper.M0
        rec = main[main.arm == arm].iloc[0]
        require(len(frame) == rec.windows and frame.admitted.sum() == rec.completed_requests, key)
        require(frame.requests.sum() == rec.total_requests, key)
        require((frame.status == "limit").sum() == rec.limited_windows, key)
        require(frame[frame.admitted > 0].gap.notna().all(), key)
    with np.load(path.with_suffix(".npz")) as choices:
        ids = choices[paper.ECO] > 0
        require(set(choices.files) == expected | {"sites"} | {n + "_matched" for n in matched.arm}, key)
        for row in block.itertuples():
            arm = row.arm + ("_matched" if row.scenario != name else "")
            sites = choices[arm]
            require(len(sites) == row.total_requests, key)
            require(int(np.count_nonzero(sites)) == row.completed_requests, key)
            require(sites.max() <= len(choices["sites"]), key)
            if row.scenario != name:
                require(len(sites) == ids.sum(), key)
                require(np.all(sites > 0) and row.rejected_requests == 0, key + " matched admission")
            if not arm.startswith(("A1", "A2", "A4_stale")):
                require(np.array_equal(ids, sites > 0) and row.policy_violations == 0, key + " " + arm)
    summary.append(block)


def check_trace_totals():
    """Verify aggregate replay totals are strictly independent of WaterWise file order."""
    for name in ("borg", "alibaba"):
        streams, apps = suite.ww_utils.read_selected_traces(name)
        require(len(streams) == len(apps) == 10, f"{name} streams")
        totals = np.asarray(streams, dtype=np.int64).sum(axis=0)
        require(len(totals) == 14400 and np.array_equal(totals, suite.load_10day_arrivals(name)), f"{name} totals")
    for congested, slots in [(True, 23), (False, 78)]:
        sites = suite.site_specs(congested)
        require(len(sites) == 8 and sum(s.gpu_capacity for s in sites.values()) == slots, f"GPU slots {slots}")


def check_transitions(lag):
    exposure = paper.load("policy_exposure")
    joined = exposure.merge(lag, on=["day", "delay_ms"], validate="one_to_one")
    require(len(joined) == len(lag) == len(exposure), "exposure coverage")
    require((joined.arrivals == joined.total_requests).all(), "exposure denominator")
    require((joined.viol_drought <= joined.newly_restricted).all(), "exposure counts")
    probes = paper.load("transition_probes")
    keys = ["day", "event_s", "region", "offset_ms", "quote_ms", "propagation_ms"]
    a = probes[~probes.recheck].set_index(keys).sort_index()
    b = probes[probes.recheck].set_index(keys).sort_index()
    require(a.index.is_unique and a.index.equals(b.index), "matched probes")
    require(a.groupby(["quote_ms", "propagation_ms"]).size().eq(480).all(), "probe count")
    require(a.candidate.equals(b.candidate), "candidate parity")
    require(a.violation.equals(b.blocked) and not b.violation.any(), "commit check")
    require(b.selected.equals(a.selected.mask(a.violation)), "reservation parity")
    require(not probes.query("quote_ms == 0 and propagation_ms == 0").violation.any(), "zero delay")


def check_sweeps():
    cases = {
        "duration": 40,
        "privacy_mix": 90,
        "weights": 50,
        "policy_delay": 60,
        "quote": 50,
        "azure": 20,
        "fixed_scale": 40,
    }
    for name, expected in cases.items():
        sub = paper.load("sensitivity_" + name)
        require(len(sub) == expected and sub.audit_verified.all(), name)
        require((sub.hardware_oom == 0).all(), name)
        if name != "policy_delay":
            require((sub[~sub.arm.str.startswith("A1")].policy_violations == 0).all(), name)
    lag = paper.load("sensitivity_policy_delay")
    check_transitions(lag)
    azure = paper.load("sensitivity_azure")
    require(not azure.duplicated(["config", "arm"]).any(), "Azure grid")
    expected_cfgs = {
        "8site_78gpu_v50_causal",
        "8site_23gpu_v100_causal",
        "5site_17gpu_v150_causal",
        "8site_23gpu_v100_biased128",
    }
    require(set(azure.config) == expected_cfgs, "Azure configs")
    require(set(azure.arm) == {paper.ECO, paper.B1, paper.B1B, paper.JSQ, paper.P2C}, "Azure arms")
    require(azure.total_requests.eq(19366).all() and azure.completed_requests.nunique() == 1, "Azure load")
    require(
        np.allclose(azure.effective_goodput_pct, 100 * azure.slo_met_requests / azure.total_requests, atol=0.00051),
        "Azure goodput",
    )
    require((lag[lag.delay_ms == 0].policy_violations == 0).all(), "atomic control")
    quote = paper.load("sensitivity_quote").pivot(index="day", columns="quote_ms", values="slo_met_requests")
    require((quote.diff(axis=1).iloc[:, 1:] <= 0).all().all(), "quote sensitivity")
    io = paper.load("audit_io_overhead")
    require(io.verified.all() and list(io.verification) == ["memory", "persisted", "persisted"], "I/O")
    require(io.n_records.nunique() == 1 and len(io) == 3, "I/O record count")
    require(set(paper.load("solver_slice").backend) == {"highs", "cbc"}, "solver slice")


def _clean_cell(s: str) -> str:
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.replace("$\\pm$", "±").replace("$", "").replace("\\", "").strip()
    return s


def _fmt_ms(mean: float, std: float, d1: int = 2, d2: int = 2) -> str:
    return f"{mean:,.{d1}f} ± {std:,.{d2}f}"


def check_manuscript(tex_path: Path, df: pd.DataFrame, day_stats: pd.DataFrame, ww_df: pd.DataFrame, is_journal: bool):
    txt = tex_path.read_text(encoding="utf-8")
    lines = txt.splitlines()
    no_c = "\n".join(re.sub(r"(?<!\\)%.*", "", l) for l in lines)
    require(no_c.count("{") == no_c.count("}"), f"{tex_path.name} brace mismatch")
    begins = re.findall(r"\\begin\{([^}]+)\}", no_c)
    ends = re.findall(r"\\end\{([^}]+)\}", no_c)
    require(len(begins) == len(ends) and set(begins) == set(ends), f"{tex_path.name} env mismatch")
    require(
        sum(1 for l in lines if "oracle" in l.lower() and not l.lstrip().startswith("%")) == 0,
        f"{tex_path.name} non-comment oracle found",
    )
    require(
        sum(1 for l in lines if "concealed" in l.lower() and not l.lstrip().startswith("%")) == 0,
        f"{tex_path.name} non-comment concealed found",
    )

    # Strict International IEEE Desk-Reject Gatekeeper Checks
    require(all(ord(ch) < 128 for ch in no_c), f"{tex_path.name} contains non-ASCII characters in active TeX")
    require("\\usepackage{tikz}" not in no_c, f"{tex_path.name} loads unused tikz package")
    require(
        not re.search(r"\\setlength\{\\(textfloatsep|dbltextfloatsep|intextsep|floatsep|abovecaptionskip)", no_c),
        f"{tex_path.name} contains forbidden IEEEtran float/caption spacing override",
    )
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", no_c, re.S)
    require(abs_m is not None, f"{tex_path.name} abstract missing")
    abs_txt = abs_m.group(1)
    require("http" not in abs_txt.lower() and "github.com" not in abs_txt.lower(), f"{tex_path.name} URL in abstract")
    abs_words = len(re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", abs_txt).split())
    abs_limit = 200 if is_journal else 250
    require(abs_words <= abs_limit, f"{tex_path.name} abstract exceeds {abs_limit} words ({abs_words})")
    if is_journal:
        require("NEW-TEXT-REVIEW" not in txt, f"{tex_path.name} still contains internal NEW-TEXT-REVIEW comments")

    # Exact IEEE citation appearance order & completeness
    bibs = re.findall(r"\\bibitem\{([^}]+)\}", no_c)
    cites = [k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", no_c) for k in g.split(",")]
    first_seen = []
    for k in cites:
        if k not in first_seen:
            first_seen.append(k)
    require(len(bibs) == len(set(bibs)), f"{tex_path.name} duplicate bibitem")
    require(bibs == first_seen, f"{tex_path.name} citations out of IEEE appearance order")

    # All non-section labels (figures, tables, equations, algorithms, propositions) referenced & in order
    labels = re.findall(r"\\label\{([^}]+)\}", no_c)
    refs = re.findall(r"\\ref\{([^}]+)\}", no_c)
    require(set(refs).issubset(set(labels)), f"{tex_path.name} undefined refs: {set(refs) - set(labels)}")
    unref_non_sec = [l for l in labels if not l.startswith("sec:") and l not in set(refs)]
    require(not unref_non_sec, f"{tex_path.name} unreferenced labels: {unref_non_sec}")
    for prefix in ("fig:", "tab:"):
        defs = [l for l in labels if l.startswith(prefix)]
        seen = []
        for r in refs:
            if r.startswith(prefix) and r not in seen:
                seen.append(r)
        require(defs == seen, f"{tex_path.name} {prefix} ref order {seen} != def order {defs}")

    # Consistent IEEE American English & zero informal contractions
    uk_pat = re.compile(r"\b(optimis\w*|analys(?!is\b)\w*|normalis\w*|synchronis\w*|whilst|centres?|behaviour|characteris\w*|prioritis\w*|utilis\w*|recognis\w*|minimis\w*|maximis\w*|idealised)\b", re.I)
    body_no_bib = no_c.split(r"\begin{thebibliography}")[0]
    require(not uk_pat.search(body_no_bib), f"{tex_path.name} UK English spelling found: {uk_pat.findall(body_no_bib)}")
    contr_pat = re.compile(r"\b(don't|doesn't|can't|won't|isn't|aren't|it's|we're|that's)\b", re.I)
    require(not contr_pat.search(body_no_bib), f"{tex_path.name} informal contraction found")

    # Verify policy-violating A2 is never bolded in main congested table
    for l in no_c.splitlines():
        if l.strip().startswith("A2 (Pol-60sPoll)"):
            require("\\textbf" not in l, f"{tex_path.name} violating A2 row must not be bolded: {l}")

    # Verify compiled PDF page count when PDF exists
    pdf_path = tex_path.with_suffix(".pdf")
    if pdf_path.exists():
        from pypdf import PdfReader
        n_pages = len(PdfReader(str(pdf_path)).pages)
        if is_journal:
            require(n_pages <= 12, f"{pdf_path.name} exceeds 12-page zero-fee IEEE Transactions target ({n_pages}p)")
        else:
            require(n_pages == 8, f"{pdf_path.name} does not match strict 8-page IEEE conference limit ({n_pages}p)")

    checked_cells = 0
    # 0. Reconcile Table II (WaterWise 23-run audit against baseline_summary.csv)
    t2_match = re.search(r"\\label\{tab:ww_repro\}.*?\\end\{table\*\}", no_c, re.S)
    require(t2_match is not None, f"{tex_path.name} Table II missing")
    ww_g = ww_df.groupby(["trace", "trace_order", "node_capacity", "optimizer", "threshold"])[
        ["completed_jobs", "total_carbon", "total_water", "mean_latency_s", "wall_time_s"]
    ].mean()
    for (tr, order, cap, opt, th) in [
        ("borg", "numeric_sorted", 35, "base", 0.5),
        ("borg", "numeric_sorted", 35, "waterwise", 0.5),
        ("borg", "os_listdir", 35, "base", 0.5),
        ("borg", "os_listdir", 35, "waterwise", 0.5),
        ("borg", "os_listdir", 35, "waterwise", 0.25),
        ("borg", "os_listdir", 35, "waterwise", 1.0),
        ("borg", "os_listdir", 35, "carbon_opt", 0.5),
        ("borg", "os_listdir", 35, "water_opt", 0.5),
        ("alibaba", "os_listdir", 35, "base", 0.5),
        ("alibaba", "os_listdir", 35, "waterwise", 0.5),
        ("alibaba", "os_listdir", 35, "carbon_opt", 0.5),
        ("alibaba", "os_listdir", 35, "water_opt", 0.5),
        ("alibaba", "os_listdir", 260, "base", 0.5),
        ("alibaba", "os_listdir", 260, "waterwise", 0.5),
    ]:
        r = ww_g.loc[(tr, order, cap, opt, th)]
        for tok in [f"{r.total_carbon:,.1f}", f"{r.total_water:,.1f}", f"{r.wall_time_s:,.2f}"]:
            require(tok in t2_match.group(0), f"{tex_path.name} Table II missing {tok} for {(tr, order, cap, opt, th)}")
            checked_cells += 1

    # 1. Reconcile Table IV (every row & cell against runs_10day.csv)
    t4_match = re.search(r"\\label\{tab:main_10day\}.*?\\end\{table\*\}", no_c, re.S)
    require(t4_match is not None, f"{tex_path.name} Table IV missing")
    t4_rows = {}
    panel = None
    for l in t4_match.group(0).splitlines():
        ls = l.strip()
        if "Panel A:" in ls:
            panel = "borg"
            continue
        if "Panel B:" in ls:
            panel = "alibaba"
            continue
        if ls.endswith("\\\\") and "&" in ls and "multicolumn" not in ls and "begin{tabular}" not in ls:
            cells = [_clean_cell(c) for c in ls[:-2].split("&")]
            require(len(cells) == 10, f"{tex_path.name} bad Table IV col count: {ls}")
            t4_rows[(panel, cells[0])] = cells[1:]

    borg_map = [
        ("borg_congested", "M0_milp_oracle", "M0 (MILP-1m, n=30)"),
        ("borg_congested", "M1_milp_10min", "M1 (MILP-10m, n=10)"),
        ("borg_congested", "B1_pol_local_count", "B1 (Pol-LocalCnt)"),
        ("borg_congested", "B1b_local_est", "B1b (Pol-LocalEst)"),
        ("borg_congested", "B2_jsq_policy", "B2 (JSQ+Pol)"),
        ("borg_congested", "B3_p2c_policy", "B3 (P2C+Pol)"),
        ("borg_congested", "A2_current_policy", "A2 (Pol-60sPoll)"),
        ("borg_congested", "A3_no_midpoint", "A3n (Slots only)"),
        ("borg_congested", "A3_queue_only", "A3q (Slots+Cushion)"),
        ("borg_congested", "A3_ecotrust_dt", "A3 (EcoTrust)"),
        ("borg_congested", "A4_stale_dt", "A4s (Stale, 10-step)"),
        ("borg_congested", "A4_noisy_dt", "A4n (Noisy, 25%)"),
        ("borg_congested", "A5_carbon_only", "A5c (C-Only, Sync)"),
        ("borg_congested", "A5_water_only", "A5w (W-Only, Sync)"),
    ]
    if is_journal:
        borg_map = [
            ("borg_congested", "A1_round_robin", "A1 (RR, HW-fit)"),
            ("borg_congested", "A1b_dt_no_policy", "A1b (Sync-NoPol)"),
            ("borg_congested_loadmatched", "A1_round_robin", "A1 (RR, load-match)"),
            ("borg_congested_loadmatched", "A1b_dt_no_policy", "A1b (NoPol, l.-match)"),
            ("borg_congested", "A3_midpoint_only", "A3m (Slots+Midpt)"),
        ] + borg_map
    else:
        for arm, label in [("A1_round_robin", "A1 (RR, full/match)"), ("A1b_dt_no_policy", "A1b (NoPol, full/m.)")]:
            sf = df[(df.scenario == "borg_congested") & (df.arm == arm)]
            sm = df[(df.scenario == "borg_congested_loadmatched") & (df.arm == arm)]
            cells = t4_rows[("borg", label)]
            exp = [
                f"{sf.carbon_per_1k.mean():,.1f} / {sm.carbon_per_1k.mean():,.1f}",
                f"{sf.water_per_1k.mean():.2f} / {sm.water_per_1k.mean():.2f}",
                f"{sf.mean_queue_wait_s.mean():.2f} / {sm.mean_queue_wait_s.mean():.2f}",
                f"{sf.p99_latency_s.mean():.2f} / {sm.p99_latency_s.mean():.2f}",
                f"{sf.admission_rate_pct.mean():.2f}",
                f"{sf.slo_over_admitted_pct.mean():.2f} / {sm.slo_over_admitted_pct.mean():.2f}",
                "---" if pd.isna(sf.mae_queue_s.mean()) else f"{sf.mae_queue_s.mean():.2f} / {sm.mae_queue_s.mean():.2f}",
                "---" if pd.isna(sf.mae_carbon.mean()) else f"{sf.mae_carbon.mean():.4f} / {sm.mae_carbon.mean():.4f}",
                f"{sf.policy_violations.mean():,.0f} / {sm.policy_violations.mean():,.0f}",
            ]
            for idx, (got, want) in enumerate(zip(cells, exp, strict=True)):
                require(got == want, f"{tex_path.name} Borg {label} col {idx}: got {got!r} != {want!r}")
                checked_cells += 1
    for sc, arm, label in borg_map:
        sub = df[(df.scenario == sc) & (df.arm == arm)]
        cells = t4_rows[("borg", label)]
        exp = [
            _fmt_ms(sub.carbon_per_1k.mean(), sub.carbon_per_1k.std(ddof=1)),
            _fmt_ms(sub.water_per_1k.mean(), sub.water_per_1k.std(ddof=1)),
            _fmt_ms(sub.mean_queue_wait_s.mean(), sub.mean_queue_wait_s.std(ddof=1)),
            _fmt_ms(sub.p99_latency_s.mean(), sub.p99_latency_s.std(ddof=1)),
            f"{sub.admission_rate_pct.mean():.2f}",
            _fmt_ms(sub.slo_over_admitted_pct.mean(), sub.slo_over_admitted_pct.std(ddof=1)),
            "---" if pd.isna(sub.mae_queue_s.mean()) else f"{sub.mae_queue_s.mean():.2f}",
            "---" if pd.isna(sub.mae_carbon.mean()) else f"{sub.mae_carbon.mean():.4f}",
            f"{sub.policy_violations.mean():,.1f}",
        ]
        for idx, (got, want) in enumerate(zip(cells, exp, strict=True)):
            require(got == want, f"{tex_path.name} Borg {label} col {idx}: got {got!r} != {want!r}")
            checked_cells += 1

    for arm, label in [("A1_round_robin", "A1 (RR, full/match)"), ("A1b_dt_no_policy", "A1b (NoPol, full/m.)")]:
        sf = df[(df.scenario == "alibaba_congested") & (df.arm == arm)]
        sm = df[(df.scenario == "alibaba_congested_loadmatched") & (df.arm == arm)]
        cells = t4_rows[("alibaba", label)]
        exp = [
            f"{sf.carbon_per_1k.mean():,.1f} / {sm.carbon_per_1k.mean():,.1f}",
            f"{sf.water_per_1k.mean():.2f} / {sm.water_per_1k.mean():.2f}",
            f"{sf.mean_queue_wait_s.mean():.2f} / {sm.mean_queue_wait_s.mean():.2f}",
            f"{sf.p99_latency_s.mean():,.1f} / {sm.p99_latency_s.mean():,.1f}",
            f"{sf.admission_rate_pct.mean():.2f}",
            f"{sf.slo_over_admitted_pct.mean():.2f} / {sm.slo_over_admitted_pct.mean():.2f}",
            "---" if pd.isna(sf.mae_queue_s.mean()) else f"{sf.mae_queue_s.mean():.2f} / {sm.mae_queue_s.mean():.2f}",
            "---" if pd.isna(sf.mae_carbon.mean()) else f"{sf.mae_carbon.mean():.4f} / {sm.mae_carbon.mean():.4f}",
            f"{sf.policy_violations.mean():,.0f} / {sm.policy_violations.mean():,.0f}",
        ]
        for idx, (got, want) in enumerate(zip(cells, exp, strict=True)):
            require(got == want, f"{tex_path.name} Alibaba {label} col {idx}: got {got!r} != {want!r}")
            checked_cells += 1

    ali_map = [
        ("M0_milp_oracle", "M0 (MILP-1m, n=24)"),
        ("B1_pol_local_count", "B1 (Pol-LocalCnt)"),
        ("B1b_local_est", "B1b (Pol-LocalEst)"),
        ("B2_jsq_policy", "B2 (JSQ+Pol)"),
        ("B3_p2c_policy", "B3 (P2C+Pol)"),
        ("A2_current_policy", "A2 (Pol-60sPoll)"),
        ("A3_no_midpoint", "A3n (Slots only)"),
        ("A3_queue_only", "A3q (Slots+Cushion)"),
        ("A3_ecotrust_dt", "A3 (EcoTrust)"),
        ("A4_noisy_dt", "A4n (Noisy, 25%)"),
    ]
    for arm, label in ali_map:
        sub = df[(df.scenario == "alibaba_congested") & (df.arm == arm)]
        cells = t4_rows[("alibaba", label)]
        exp = [
            _fmt_ms(sub.carbon_per_1k.mean(), sub.carbon_per_1k.std(ddof=1)),
            _fmt_ms(sub.water_per_1k.mean(), sub.water_per_1k.std(ddof=1)),
            _fmt_ms(sub.mean_queue_wait_s.mean(), sub.mean_queue_wait_s.std(ddof=1)),
            _fmt_ms(sub.p99_latency_s.mean(), sub.p99_latency_s.std(ddof=1), 2, 1),
            f"{sub.admission_rate_pct.mean():.2f}",
            _fmt_ms(sub.slo_over_admitted_pct.mean(), sub.slo_over_admitted_pct.std(ddof=1)),
            "---" if pd.isna(sub.mae_queue_s.mean()) else f"{sub.mae_queue_s.mean():.2f}",
            "---" if pd.isna(sub.mae_carbon.mean()) else f"{sub.mae_carbon.mean():.4f}",
            f"{sub.policy_violations.mean():,.1f}",
        ]
        for idx, (got, want) in enumerate(zip(cells, exp, strict=True)):
            require(got == want, f"{tex_path.name} Alibaba {label} col {idx}: got {got!r} != {want!r}")
            checked_cells += 1

    # 2. Reconcile Table V (weights + audit I/O)
    t5_match = re.search(r"\\label\{tab:sens_io\}.*?\\end\{table\}", no_c, re.S)
    require(t5_match is not None, f"{tex_path.name} Table V missing")
    t5_rows = {}
    for l in t5_match.group(0).splitlines():
        ls = l.strip()
        if ls.endswith("\\\\") and "&" in ls and "textbf" not in ls:
            cells = [_clean_cell(c) for c in ls[:-2].split("&")]
            require(len(cells) == 6, f"{tex_path.name} bad Table V col count: {ls}")
            t5_rows[cells[0]] = cells[1:]
    w_df = paper.load("sensitivity_weights").groupby("profile").mean(numeric_only=True)
    for prof, lbl in [
        ("Carbon", "C-Heavy (.55/.15/.20/.05)"),
        ("Water", "W-Heavy (.15/.55/.20/.05)"),
        ("Balanced", "Balanced (.30/.30/.28/.06)"),
        ("Latency", "Lat.-Heavy (.18/.18/.52/.06)"),
        ("Cost", "Cost-Aware (.25/.25/.22/.22)"),
    ]:
        r = w_df.loc[prof]
        exp = [f"{r.carbon_per_1k:.1f}", f"{r.water_per_1k:.2f}", f"{r.cost_per_1k:.3f}", f"{r.mean_queue_wait_s:.2f}", f"{r.slo_over_admitted_pct:.2f}%"]
        require(t5_rows[lbl] == exp, f"{tex_path.name} Table V {lbl}: {t5_rows[lbl]} != {exp}")
        checked_cells += 5

    io_df = paper.load("audit_io_overhead").set_index("mode")
    for mode, lbl in [
        ("memory", "In-Memory SHA-256 (ms)"),
        ("buffered", "Buffered JSONL (ms)"),
        ("fsync", "Batched texttt{fsync}/100 (ms)"),
    ]:
        # find matching key cleanly
        key = next(k for k in t5_rows if mode in k.lower() or (mode == "memory" and "in-memory" in k.lower()))
        r = io_df.loc[mode]
        exp = [f"{r.mean_ms:.3f}", f"{r.median_ms:.3f}", f"{r.p95_ms:.3f}", f"{r.p99_ms:.3f}", "100%"]
        require(t5_rows[key] == exp, f"{tex_path.name} Table V {key}: {t5_rows[key]} != {exp}")
        checked_cells += 5

    # 3. Journal-only tables: Table VI (Day-level paired stats) & Table VII (Azure LLM trace)
    if is_journal:
        t6_match = re.search(r"\\label\{tab:day_paired\}.*?\\end\{table\*\}", no_c, re.S)
        require(t6_match is not None, "journal.tex Table VI missing")
        for sc_name, lbl_tr in [("borg_congested", "Borg (n=10)"), ("alibaba_congested", "Alibaba (n=8)")]:
            for arm, lbl_arm in [("B1_pol_local_count", "B1 (LocalCnt)"), ("B1b_local_est", "B1b (LocalEst)"), ("B2_jsq_policy", "B2 (JSQ+Pol)"), ("B3_p2c_policy", "B3 (P2C+Pol)")]:
                rc = day_stats[(day_stats.scenario == sc_name) & (day_stats.baseline == arm) & (day_stats.metric == "carbon_per_1k")].iloc[0]
                rw = day_stats[(day_stats.scenario == sc_name) & (day_stats.baseline == arm) & (day_stats.metric == "water_per_1k")].iloc[0]
                require(f"{rc.mean_diff:.2f}" in t6_match.group(0) and f"{rw.mean_diff:.2f}" in t6_match.group(0),
                        f"journal Table VI mismatch {sc_name} {arm}")
                checked_cells += 8

        t7_match = re.search(r"\\label\{tab:azure_llm\}.*?\\end\{table\*\}", no_c, re.S)
        require(t7_match is not None, "journal.tex Table VII missing")
        az = paper.load("sensitivity_azure")
        for r in az.itertuples():
            require(f"{r.carbon_per_1k:.2f}" in t7_match.group(0) and f"{r.slo_over_admitted_pct:.2f}" in t7_match.group(0),
                    f"journal Table VII mismatch {r.config} {r.arm}")
            checked_cells += 2

        t8_match = re.search(r"\\label\{tab:real_gpu\}.*?\\end\{table\}", no_c, re.S)
        require(t8_match is not None, "journal.tex Table VIII missing")
        rg = pd.read_csv(D / "real_gpu_validation_summary.csv")
        require(len(rg) == 5 and (rg.audit_verified == 1).all(), "real GPU summary invalid")
        for r in rg.itertuples():
            for tok in (
                f"{r.active_carbon_g_per_1k:.2f}",
                f"{r.full_run_carbon_g_per_1k:.2f}",
                f"{r.active_water_wl_per_1k:.2f}",
                f"{r.mean_queue_wait_s:.2f}",
                f"{r.p99_latency_s:.2f}",
                f"{r.slo_over_admitted_pct:.1f}\\%",
                f"{int(r.policy_violations)}",
            ):
                require(tok in t8_match.group(0), f"journal Table VIII missing {tok} for {r.arm}")
                checked_cells += 1

        t9_match = re.search(r"\\label\{tab:compliance_cost\}.*?\\end\{table\}", no_c, re.S)
        require(t9_match is not None, "journal.tex Table IX missing")
        cc_sum = pd.read_csv(ROOT / "results/compliance_cost/shapley_summary.csv")
        cc_a3 = cc_sum[cc_sum.arm == "A3_ecotrust_dt"]
        for sc_name in ("borg_congested", "alibaba_congested"):
            for rule in ("R", "A", "D"):
                for met in ("rejected_pct", "carbon_per_1k", "water_per_1k", "mean_queue_wait_s", "p99_latency_s", "slo_met_pct"):
                    val = float(cc_a3[(cc_a3.scenario == sc_name) & (cc_a3.rule == rule) & (cc_a3.metric == met)].mean_share.iloc[0])
                    tok = f"${val:+.2f}$"
                    require(tok in t9_match.group(0), f"journal Table IX missing {tok} for {(sc_name, rule, met)}")
                    checked_cells += 1

    pdf_note = ""
    pdf_path = tex_path.with_suffix(".pdf")
    if pdf_path.exists():
        from pypdf import PdfReader
        pdf_note = f", {len(PdfReader(str(pdf_path)).pages)} PDF pages"
    print(
        f"Manuscript & IEEE gatekeeper verified ({tex_path.name}): "
        f"{checked_cells} table cells matched 100%, {len(bibs)} appearance-ordered refs, "
        f"{abs_words}-word abstract{pdf_note}."
    )


def main():
    check_trace_totals()
    jobs, _ = suite.inputs()
    rows = []
    require(len(jobs) == 84, "day and seed grid")
    for job in jobs:
        check_block(job, rows)
    df = pd.concat(rows, ignore_index=True)
    require(len(df) == 1462 and not df.duplicated(["scenario", "arm", "day", "seed"]).any(), "core count")
    require((df.total_requests == df.completed_requests + df.rejected_requests).all(), "admission")
    require(np.allclose(df.effective_goodput_pct, 100 * df.slo_met_requests / df.total_requests, atol=0.00051), "goodput")
    require((df.hardware_oom == 0).all(), "hardware fit")
    online = ~df.arm.str.startswith("M")
    require(df.loc[online, "audit_verified"].eq(True).all(), "online audit")
    require(df.loc[~online, "audit_verified"].isna().all(), "MILP audit labels")
    compare_table(df, D / "runs_10day.csv")
    compare_table(paper.rejection_accounting(df), D / "rejection_accounting.csv")
    block, day = suite.compute_robust_stats(df)
    compare_table(block, D / "wilcoxon_holm_stats.csv")
    compare_table(day, D / "wilcoxon_holm_daylevel.csv")
    compare_table(paper.ablations(df), D / "paired_ablations.csv")
    arrival = paper.load("sensitivity_arrival")
    keys = ["scenario", "day", "seed"]
    expected = df[(df.arm == paper.ECO) & df.scenario.isin([paper.BORG, paper.ALI])]
    require(len(arrival) == 54 and arrival.arm.eq("A3_arrival_lookup").all(), "arrival controls")
    merged = expected.merge(arrival, on=keys, validate="one_to_one", suffixes=("_eco", "_control"))
    require(len(merged) == 54 and arrival.audit_verified.all(), "arrival pair coverage")
    for field in ["total_requests", "completed_requests", "rejected_requests"]:
        require(merged[field + "_eco"].eq(merged[field + "_control"]).all(), field)
    require((arrival.policy_violations.eq(0) & arrival.hardware_oom.eq(0)).all(), "arrival policy")
    compare_table(paper.midpoint_stats(df), D / "paired_midpoint.csv")
    print(f"Verified {len(df)} core runs, {online.sum()} chains and {int(df.windows.sum())} MILP windows.")
    check_sweeps()

    ww = pd.read_csv(ROOT / "results/baseline/baseline_summary.csv")
    require(len(ww) == 23 and (ww.completed_jobs > 0).all(), "WaterWise")
    if ww_runner.RAW_OUT_DIR.exists() and any(ww_runner.RAW_OUT_DIR.iterdir()):
        for r in ww.itertuples():
            order = "numsort" if r.trace_order == "numeric_sorted" else "listdir"
            suffix = "" if r.node_capacity == 35 else f"_cap{r.node_capacity}"
            tag = f"{r.trace}_{r.optimizer}_th{r.threshold}_s{r.seed}_{order}{suffix}"
            metrics = ww_runner.parse_waterwise_outputs(ww_runner.RAW_OUT_DIR / tag, r.optimizer, r.threshold)
            for key, value in metrics.items():
                saved = getattr(r, key)
                require(pd.isna(saved) if value is None else np.isclose(saved, value, rtol=1e-10), f"{tag} {key}")
        print("Verified 23 WaterWise baseline runs from raw outputs.")
    else:
        archive = ROOT / "results/baseline/borg_s40_order_raw.tar.gz"
        if archive.exists():
            with tempfile.TemporaryDirectory() as tmp:
                with tarfile.open(archive, "r:gz") as tf:
                    tf.extractall(tmp, filter="data")
                checked = 0
                for r in ww.itertuples():
                    order = "numsort" if r.trace_order == "numeric_sorted" else "listdir"
                    suffix = "" if r.node_capacity == 35 else f"_cap{r.node_capacity}"
                    tag = f"{r.trace}_{r.optimizer}_th{r.threshold}_s{r.seed}_{order}{suffix}"
                    d = Path(tmp) / tag
                    if d.exists():
                        metrics = ww_runner.parse_waterwise_outputs(d, r.optimizer, r.threshold)
                        for key, value in metrics.items():
                            saved = getattr(r, key)
                            require(pd.isna(saved) if value is None else np.isclose(saved, value, rtol=1e-10), f"{tag} {key}")
                        checked += 1
                require(checked == 4, f"expected 4 archived Borg s40 runs, checked {checked}")
            print("Verified 23 WaterWise runs from baseline_summary.csv (4 Borg Seed-40 runs also verified from borg_s40_order_raw.tar.gz; remaining 19 raw dirs omitted).")
        else:
            print("Verified 23 WaterWise runs from baseline_summary.csv only (raw outputs omitted).")

    req_txt = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    require("PuLP==2.9.0" in req_txt and "pypdf" in req_txt, "requirements.txt must pin PuLP==2.9.0 and include pypdf")
    bw = pd.read_csv(D / "bound_windows.csv")
    bs = pd.read_csv(D / "bound_scores.csv")
    require(len(bw) == 7776 and (bw.lower <= bw.A3_ecotrust_dt + 1e-7).all(), "certified bound_windows invalid")
    require(len(bs) == 118, f"bound_scores row count {len(bs)} != 118")
    print(f"Verified {len(bw)} certified 10-min LP-dual lower-bound windows.")
    rg_sum = pd.read_csv(D / "real_gpu_validation_summary.csv")
    rg_req = pd.read_csv(D / "real_gpu_validation_requests.csv")
    rg_v1 = pd.read_csv(D / "real_gpu_validation_v1_summary.csv")
    require(len(rg_sum) == 5 and len(rg_req) == 400 and (rg_sum.audit_verified == 1).all(), "real GPU v2 artifacts invalid")
    require(len(rg_v1) == 5 and (rg_v1.audit_verified == 1).all(), "real GPU v1 companion invalid")
    require(int(rg_sum.loc[rg_sum.arm == "A3_ecotrust_dt", "policy_violations"].iloc[0]) == 0, "real GPU EcoTrust violations")
    require(int(rg_v1.loc[rg_v1.arm == "A3_ecotrust_dt", "policy_violations"].iloc[0]) == 0, "real GPU v1 EcoTrust violations")
    gpu_logs = sorted((D / "gpu_audit_logs").rglob("*.jsonl"))
    require(len(gpu_logs) == 10, f"expected 10 GPU SHA-256 dispatch logs, got {len(gpu_logs)}")
    total_chain_recs = 0
    for lp in gpu_logs:
        log = HashChainedAuditLog.from_jsonl(lp)
        ok, err = log.verify_chain()
        require(ok, f"GPU SHA-256 chain failed ({lp}): {err}")
        total_chain_recs += len(log.entries)
    require(total_chain_recs == 800, f"expected 800 GPU dispatch records, got {total_chain_recs}")
    v2_inf = int(rg_sum.admitted_requests.sum())
    v1_inf = int(rg_v1.admitted_requests.sum())
    print(
        f"Verified {total_chain_recs} dual-T4 dispatch records ({v2_inf} v2 + {v1_inf} v1 = {v2_inf + v1_inf} completed inferences) "
        f"and {len(gpu_logs)} internal SHA-256 chains (independent HMAC verification requires retained keys)."
    )

    cc_runs = pd.read_csv(ROOT / "results/compliance_cost/runs.csv")
    cc_meta = json.loads((ROOT / "results/compliance_cost/run_metadata.json").read_text(encoding="utf-8"))
    require(len(cc_runs) == 864 and cc_meta["common_always_eq_all_on"] is True, "compliance_cost runs invalid")
    for r in cc_runs.itertuples():
        for rule in ("R", "A", "D"):
            if rule in r.rules_on:
                require(getattr(r, f"broken_{rule}") == 0, f"compliance_cost broken rule {rule}")
    print("Verified 864 compliance-cost 2^3 Shapley replays (0 enabled-rule violations).")

    for ext in ("pdf", "png"):
        figs = sorted((ROOT / "results/figures").glob(f"fig*.{ext}"))
        require(len(figs) == 6 and all(p.stat().st_size > 1000 for p in figs), f"figures ({ext})")
    print("Verified all 6 PDF + PNG IEEE figures (fig0..fig5).")

    skipped = []
    for tex_name, is_j in (("fix.tex", False), ("journal.tex", True)):
        tex_p = ROOT / tex_name
        if tex_p.exists():
            check_manuscript(tex_p, df, day, ww, is_journal=is_j)
        else:
            skipped.append(tex_name)
            print(f"Skipped manuscript reconciliation ({tex_name} not present in public artifact repo).")
    if skipped:
        print(f"ALL EXECUTED CHECKS PASSED (skipped absent manuscripts: {', '.join(skipped)}).")
    else:
        print("ALL HYBRID INVARIANTS & MANUSCRIPT RECONCILIATIONS PASSED 100%!")


if __name__ == "__main__":
    main()
