"""Pre-specified robustness grid for the main (triple-difference) estimate (docs/analysis_plan.md
section 5). Each row changes exactly one choice and re-derives everything downstream of it,
including the dose threshold by the same median rule (except where the threshold IS the change).
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

from culvert_salmon import analysis as A
from culvert_salmon import config, ingest, pipeline

log = logging.getLogger(__name__)


def poisson_att(panel: pd.DataFrame, spec: str = A.MAIN) -> dict:
    """Imputation with a Poisson (exponential-mean) model for untreated outcomes, keeping zero
    counts. ATT is proportional: sum(y) / sum(mu0_hat) - 1 over treated observations, reported
    on the log scale as log(sum y / sum mu0) for comparability."""
    fe = A.FE_SPECS[spec]
    s = A.estimation_sample(panel, fe)
    u, t = s[~s["treated"]], s[s["treated"]].copy()
    fit = pf.fepois(f"abundance ~ 1 | {' + '.join(fe)}", data=u, fixef_rm="none")
    t["mu0"] = fit.predict(newdata=t, type="response")
    gen = t["rel_year"] >= t["onset"]
    return {
        "att_all": float(np.log(t["abundance"].sum() / t["mu0"].sum())),
        "att_gen": float(np.log(t.loc[gen, "abundance"].sum() / t.loc[gen, "mu0"].sum())),
        "n_stocks": s["stock_id"].nunique(),
        "n_treated_stocks": t["stock_id"].nunique(),
    }


def threshold_diagnostics(inp: dict) -> pd.DataFrame:
    """Pre-trend test and lead pattern at each threshold (no bootstrap). Added after the grid
    showed the estimate changes sign with the threshold; see analysis_plan changelog v2.3."""
    rows = []
    for label, q in [("any exposure", None), ("25th pct", 0.25), ("median (main)", 0.5), ("75th pct", 0.75)]:
        thr = 1e-9 if q is None else pipeline.median_threshold(inp, q=q)
        p = pipeline.make_panel(inp, thr)
        res, s = A.estimate(p, A.MAIN)
        pt, lead = A.pretrend_test(s, A.MAIN)
        nodip, _ = A.estimate(p[~p["rel_year"].between(-8, -4)], A.MAIN)
        t = A.impute(s, A.FE_SPECS[A.MAIN]).drop_duplicates("stock_id")
        rows.append(
            dict(
                threshold=label,
                dose_threshold=thr,
                n_treated_stocks=res["n_treated_stocks"],
                median_cohort=t["first_treat"].median(),
                att_all=res["att_all"],
                att_gen=res["att_gen"],
                pretrend_p=pt["pretrend_p"],
                mean_lead_m8_m4=lead.loc[lead["event_time"] <= -4, "Estimate"].mean(),
                mean_lead_m3_m1=lead.loc[lead["event_time"] >= -3, "Estimate"].mean(),
                att_gen_drop_dip=nodip["att_gen"],
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLES / "threshold_diagnostics.csv", index=False)
    return out


def _row(name: str, panel: pd.DataFrame, boot: bool = True, min_pre: int = 1, note: str = "") -> dict:
    res, s = A.estimate(panel, A.MAIN, min_pre=min_pre)
    row = dict(
        check=name,
        note=note,
        att_all=res["att_all"],
        att_gen=res["att_gen"],
        n_stocks=res["n_stocks"],
        n_treated_stocks=res["n_treated_stocks"],
        n_clusters=res["n_clusters"],
    )
    if boot:
        b = A.cluster_bootstrap(panel, A.MAIN, A.B_GRID, min_pre=min_pre)
        for k in ("att_all", "att_gen"):
            row[f"{k}_se"] = b[k].std()
            row[f"{k}_lo"], row[f"{k}_hi"] = b[k].quantile([0.025, 0.975])
    log.info("%-38s ATT_all %.3f ATT_gen %.3f", name, row["att_all"], row["att_gen"])
    return row


def run() -> None:
    inp = pipeline.build_inputs()
    thr = pipeline.median_threshold(inp)
    base = pipeline.make_panel(inp, thr)
    rows = [_row("Main specification", base, note=f"threshold {thr:.3f}")]

    for q, label in [
        (0.25, "Threshold: 25th percentile of exposure"),
        (0.75, "Threshold: 75th percentile of exposure"),
    ]:
        t = pipeline.median_threshold(inp, q=q)
        rows.append(_row(label, pipeline.make_panel(inp, t), note=f"threshold {t:.3f}"))
    rows.append(_row("Threshold: any exposure", pipeline.make_panel(inp, 1e-9), note="dose > 0"))

    t = pipeline.median_threshold(inp, dose_col="n_per_km")
    rows.append(
        _row(
            "Dose: corrected sites per km (no imputation)",
            pipeline.make_panel(inp, t, dose_col="n_per_km"),
            note=f"threshold {t:.4f}/km",
        )
    )
    # v3: the v2 primary dose (summed WDFW gain, 66% imputed) becomes a robustness row. Its own
    # species and gain variants are in reports/tables/v2/robustness.csv.
    t = pipeline.median_threshold(inp, dose="v2")
    rows.append(
        _row(
            "Dose: v2 summed WDFW gain (imputed)",
            pipeline.make_panel(inp, t, dose="v2"),
            note=f"threshold {t:.3f}",
        )
    )
    for opts, label in [
        ({"passability": "binary"}, "Network: every barrier blocks fully (binary)"),
        ({"unknown_status": "block"}, "Network: unknown-status sites block"),
        ({"open_from": "survey"}, "Network: open barriers block only from survey year"),
    ]:
        alt = dict(inp, net_options=opts, _treat_cache={})
        t = pipeline.median_threshold(alt)
        rows.append(_row(label, pipeline.make_panel(alt, t), note=f"threshold {t:.3f}"))
    tol = inp["net"]["tol"]
    for f, label in [(0.5, "Network: half the snap tolerance"), (2.0, "Network: double the snap tolerance")]:
        net = pipeline.network_inputs(ingest.current(), inp["barriers"], inp["geo"], tol_m=tol * f)
        alt = dict(inp, net=net, _treat_cache={})
        t = pipeline.median_threshold(alt)
        rows.append(_row(label, pipeline.make_panel(alt, t), note=f"{tol * f:.0f} m; threshold {t:.3f}"))
    alt = dict(inp, correction_year_col="correction_year_last", _treat_cache={})
    rows.append(
        _row("Timing: last correction year", pipeline.make_panel(alt, pipeline.median_threshold(alt)))
    )

    nat = pipeline.build_inputs(natural_only=True, net=inp["net"])
    rows.append(
        _row("Outcome: natural-origin series only", pipeline.make_panel(nat, pipeline.median_threshold(nat)))
    )
    rows.append(_row("Sample: >= 5 untreated years per stock", base, min_pre=5))
    # The BJS pre-trend test shows treated stocks 0.25-0.40 log points low 4-8 years before
    # treatment. Those dip years pull each stock's fixed effect down and Y(0) with it, biasing
    # the ATT upward. This row keeps them out of the untreated-outcome model.
    rows.append(
        _row(
            "First stage: drop pre-treatment dip (event years -8 to -4)",
            base[~base["rel_year"].between(-8, -4)],
            note="tests the pre-trend failure",
        )
    )
    rows.append(_row("Controls: drop low-dose stocks", base[~base["low_dose"]]))
    multi = inp["crosswalk"].dropna(subset=["wria"]).groupby("stock_id")["wria"].nunique()
    rows.append(
        _row("Sample: single-watershed stocks only", base[base["stock_id"].isin(multi[multi == 1].index)])
    )
    rows.append(
        _row(
            "Sample: drop stocks with reach-limited text",
            base[~base["reach_limited"]],
            note="text names reach endpoints/exclusions the crosswalk cannot clip",
        )
    )
    rows.append(_row("Sample: drop pink and sockeye", base[~base["species"].isin(["Pink", "Sockeye"])]))
    rows.append(
        _row(
            "Estimator: DiD (no watershed x year)",
            base.assign(),
            boot=False,
            note="see main_estimates.csv for its bootstrap",
        )
    )

    zp = pipeline.make_panel(inp, thr, keep_zeros=True)
    pr = poisson_att(zp)
    rows.append(dict(check="Outcome: Poisson incl. zero counts", note="log(sum y / sum mu0)", **pr))

    grid = pd.DataFrame(rows)
    # DiD row: re-estimate with its own fixed effects (the _row helper uses MAIN).
    res, _ = A.estimate(base, "did")
    grid.loc[grid["check"].str.startswith("Estimator: DiD"), ["att_all", "att_gen"]] = [
        res["att_all"],
        res["att_gen"],
    ]
    grid.to_csv(config.TABLES / "robustness.csv", index=False)

    loo = []
    for w in sorted(base["wria"].unique()):
        try:
            r, _ = A.estimate(base[base["wria"] != w], A.MAIN)
            loo.append(dict(dropped_wria=w, att_all=r["att_all"], att_gen=r["att_gen"]))
        except Exception as exc:
            log.warning("LOO %s failed: %s", w, exc)
    pd.DataFrame(loo).to_csv(config.TABLES / "leave_one_wria_out.csv", index=False)
    threshold_diagnostics(inp)
    plot(grid, pd.DataFrame(loo))


def plot(grid: pd.DataFrame, loo: pd.DataFrame) -> None:
    g = grid.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(g) + 1.2))
    y = np.arange(len(g))
    has = g["att_gen_lo"].notna() if "att_gen_lo" in g else pd.Series(False, index=g.index)
    ax.errorbar(
        g.loc[has, "att_gen"],
        y[has],
        xerr=[
            g.loc[has, "att_gen"] - g.loc[has, "att_gen_lo"],
            g.loc[has, "att_gen_hi"] - g.loc[has, "att_gen"],
        ],
        fmt="o",
        color="#1a73e8",
        ms=4,
        capsize=0,
    )
    ax.plot(
        g.loc[~has, "att_gen"],
        y[~has],
        "D",
        color="#9aa0a6",
        ms=4,
        label="Point estimate only (no bootstrap)",
    )
    main = grid.loc[0, "att_gen"]
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(main, color="#1a73e8", lw=0.8, ls=":")
    if not loo.empty:
        ax.axvspan(
            loo["att_gen"].min(),
            loo["att_gen"].max(),
            color="#1a73e8",
            alpha=0.08,
            label="Leave-one-watershed-out range",
        )
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_yticks(y)
    ax.set_yticklabels(g["check"], fontsize=8)
    ax.set_xlabel(
        "Effect on log spawners, one generation or more after treatment\n(95% watershed bootstrap CI)"
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "robustness.png", dpi=200)
    plt.close(fig)
