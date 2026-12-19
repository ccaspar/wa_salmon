"""Estimation, inference and diagnostics. Every choice is referenced to docs/decisions.md.

Estimator (D12): the imputation estimator of Borusyak, Jaravel & Spiess (BJS). `did2s_check`
confirms Gardner's two-stage DiD gives the same point estimate on a common sample. The
untreated-outcome model is fit on untreated observations only, so already-treated stocks never
act as controls (no "forbidden comparisons"). BJS Assumption 1' allows any fixed-effect
structure for Y(0); their own triple-difference example uses group-by-period and region-by-period
effects.

Specifications (fixed effects of the untreated-outcome model):
    did     stock + species x year                      (difference-in-differences)
    region  stock + species x year + region x year
    ddd     stock + species x year + WRIA x year        (MAIN: triple difference)

`ddd` compares, within the same watershed and year, stocks of species whose habitat was
reopened against stocks of species whose habitat was not, so any shock common to a watershed
(land use, floods, the selection of declining basins for repair) is differenced out.
"""

from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

from culvert_salmon import config

log = logging.getLogger(__name__)

FE_SPECS = {
    "did": ["stock_id", "species_year"],
    "region": ["stock_id", "species_year", "region_year"],
    "ddd": ["stock_id", "species_year", "wria_year"],
}
MAIN = "ddd"
EVENT_MAX = 15  # event times reported in the figure; pooled estimands use all post periods
LEADS = 8  # pre-periods in the BJS pre-trend test
B_MAIN, B_GRID, N_PERM = 499, 199, 499
SEED = 20261216


# ---------------------------------------------------------------- sample


def _same_component(df: pd.DataFrame, fe: list[str]) -> pd.Series:
    """Boolean mask: rows whose fixed-effect levels all lie in ONE connected component of the
    untreated observations (any component). Fixed effects are only normalised within a
    component, so a Y(0) prediction mixing levels from different components is not identified;
    within a component it is."""
    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in df.loc[~df["treated"], fe].itertuples(index=False):
        nodes = [f"{c}:{v}" for c, v in zip(fe, row, strict=False)]
        r0 = find(nodes[0])
        for n in nodes[1:]:
            parent[find(n)] = r0
    roots = pd.DataFrame(
        {c: df[c].map(lambda v, c=c: find(f"{c}:{v}") if f"{c}:{v}" in parent else None) for c in fe}
    )
    return roots.notna().all(axis=1) & roots.nunique(axis=1).eq(1)


def estimation_sample(
    panel: pd.DataFrame, fe: list[str], min_pre: int = 1, min_cell: int = 1
) -> pd.DataFrame:
    """Rows at which Y(0) is identified (D13).

    BJS identification needs every fixed-effect level of a treated observation to be estimated
    from untreated observations: each stock needs >= `min_pre` untreated years and each
    species-year / WRIA-year / region-year cell >= 1 untreated observation, all within one
    connected component. Applied repeatedly, since each drop can remove another level's support.
    """
    df = panel
    while True:
        u = df[~df["treated"]]
        keep = df["stock_id"].isin((n := u.groupby("stock_id").size())[n >= min_pre].index)
        for c in fe[1:]:
            keep &= df[c].isin((m := u.groupby(c).size())[m >= min_cell].index)
        new = df[keep]
        new = new[_same_component(new, fe)]
        if len(new) == len(df):
            return df
        df = new


# ---------------------------------------------------------------- estimator


def impute(panel: pd.DataFrame, fe: list[str], outcome: str = "log_abundance") -> pd.DataFrame:
    """Treated observations with tau = y - Y(0)_hat (BJS steps 1-2)."""
    u = panel[~panel["treated"]]
    t = panel[panel["treated"]].copy()
    fit = pf.feols(f"{outcome} ~ 1 | {' + '.join(fe)}", data=u, fixef_rm="none")
    t["y0_hat"] = fit.predict(newdata=t)
    t["tau"] = t[outcome] - t["y0_hat"]
    if t["tau"].isna().any():
        raise RuntimeError(f"{t['tau'].isna().sum()} treated rows without an imputed Y(0)")
    return t


def summarize(t: pd.DataFrame) -> dict:
    """BJS step 3 with equal weights per treated observation."""
    out = {
        "att_all": t["tau"].mean(),
        "att_gen": t.loc[t["rel_year"] >= t["onset"], "tau"].mean(),
        "n_treated_obs": len(t),
        "n_treated_stocks": t["stock_id"].nunique(),
    }
    ev = t[t["rel_year"] <= EVENT_MAX].groupby("rel_year")["tau"].mean()
    out.update({f"e{int(k)}": v for k, v in ev.items()})
    return out


def estimate(panel: pd.DataFrame, spec: str = MAIN, min_pre: int = 1) -> tuple[dict, pd.DataFrame]:
    fe = FE_SPECS[spec]
    s = estimation_sample(panel, fe, min_pre=min_pre)
    t = impute(s, fe)
    res = summarize(t)
    res.update(
        n_obs=len(s),
        n_stocks=s["stock_id"].nunique(),
        n_clusters=s["wria"].nunique(),
        n_control_stocks=s.loc[s["first_treat"] == 0, "stock_id"].nunique(),
    )
    return res, s


# ---------------------------------------------------------------- inference


def cluster_bootstrap(
    panel: pd.DataFrame, spec: str, B: int, seed: int = SEED, min_pre: int = 1
) -> pd.DataFrame:
    """Resample watersheds (the level at which treatment is assigned) with replacement and
    re-run the whole procedure, first stage included (D15)."""
    rng = np.random.default_rng(seed)
    wrias = panel["wria"].unique()
    groups = {w: g for w, g in panel.groupby("wria")}
    draws = []
    for b in range(B):
        pick = rng.choice(wrias, size=len(wrias), replace=True)
        parts = []
        for k, w in enumerate(pick):
            g = groups[w].copy()
            g["stock_id"] = g["stock_id"] + f"#{k}"
            g["wria_year"] = g["wria_year"] + f"#{k}"
            g["wria"] = f"{w}#{k}"
            parts.append(g)
        try:
            res, _ = estimate(pd.concat(parts, ignore_index=True), spec, min_pre)
            draws.append(res)
        except Exception as exc:  # a draw with no treated or no untreated support
            log.debug("bootstrap draw %d failed: %s", b, exc)
    return pd.DataFrame(draws)


def did2s_check(panel: pd.DataFrame, spec: str) -> dict:
    """Gardner two-stage DiD vs our imputation on a common sample without singleton levels
    (pyfixest's did2s drops singletons; BJS does not need to). The point estimates must agree;
    the GMM cluster-robust SE is reported next to the bootstrap SE."""
    fe = FE_SPECS[spec]
    sample = estimation_sample(panel, fe, min_pre=2, min_cell=2)
    ours = impute(sample, fe)["tau"].mean()
    df = sample.assign(treat=sample["treated"].astype(int))
    fit = pf.did2s(
        df,
        yname="log_abundance",
        first_stage=f"~ 0 | {' + '.join(FE_SPECS[spec])}",
        second_stage="~ treat",
        treatment="treat",
        cluster="wria",
    )
    tid = fit.tidy()
    return {
        "did2s_att": float(tid["Estimate"].iloc[0]),
        "did2s_se": float(tid["Std. Error"].iloc[0]),
        "imputation_att_same_sample": float(ours),
        "did2s_n": len(sample),
    }


def randomization_inference(panel: pd.DataFrame, spec: str, n_perm: int, seed: int = SEED) -> pd.DataFrame:
    """Permute treatment timing across species x watershed cells within species (D15).

    Treatment is assigned to species-watershed cells, so cohorts are permuted as whole cells;
    permuting stocks would ignore that dependence and understate the null spread.
    """
    rng = np.random.default_rng(seed)
    base = panel.drop(columns=["treated", "rel_year"])
    cells = base.drop_duplicates("stock_id")[["stock_id", "species", "wria", "first_treat"]]
    cell_cohort = cells.groupby(["species", "wria"])["first_treat"].median().round().astype(int)
    out = []
    for _ in range(n_perm):
        perm = cell_cohort.groupby(level="species", group_keys=False).apply(
            lambda s: pd.Series(rng.permutation(s.values), index=s.index)
        )
        ft = cells.set_index(["species", "wria"]).index.map(perm)
        mapping = dict(zip(cells["stock_id"], ft, strict=False))
        p = base.assign(first_treat=base["stock_id"].map(mapping))
        p["treated"] = (p["first_treat"] > 0) & (p["year"] >= p["first_treat"])
        p["rel_year"] = np.where(p["first_treat"] > 0, p["year"] - p["first_treat"], np.nan)
        try:
            res, _ = estimate(p, spec)
            out.append({"att_all": res["att_all"], "att_gen": res["att_gen"]})
        except Exception as exc:
            log.debug("permutation failed: %s", exc)
    return pd.DataFrame(out)


def pretrend_test(sample: pd.DataFrame, spec: str) -> tuple[dict, pd.DataFrame]:
    """BJS test: on untreated observations only, add lead indicators for the LEADS years
    before treatment and test them jointly (cluster-robust Wald), separately from estimation."""
    u = sample[~sample["treated"]].copy()
    names = []
    for k in range(1, LEADS + 1):
        c = f"lead{k}"
        u[c] = (u["rel_year"] == -k).astype(int)
        names.append(c)
    fit = pf.feols(
        f"log_abundance ~ {' + '.join(names)} | {' + '.join(FE_SPECS[spec])}",
        data=u,
        vcov={"CRV1": "wria"},
        fixef_rm="none",
    )
    wt = fit.wald_test()
    tid = fit.tidy().reset_index()
    tid["event_time"] = -tid["Coefficient"].str.extract(r"(\d+)")[0].astype(int)
    return {
        "pretrend_stat": float(wt.stat),
        "pretrend_p": float(wt.pvalue),
        "pretrend_dist": wt.distribution,
        "pretrend_df1": int(wt.df1),
    }, tid


def mde(se: float) -> float:
    """Minimum detectable effect at alpha = 0.05 (two-sided) and 80% power: (1.96 + 0.84) x SE
    (Bloom 1995)."""
    return 2.80 * se


# ---------------------------------------------------------------- reporting


def _pct(x: float) -> float:
    return 100 * (np.exp(x) - 1)


def run_main() -> None:
    config.TABLES.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(config.PROCESSED / "analysis_panel.parquet")
    meta = json.loads((config.PROCESSED / "build_meta.json").read_text())
    rows, events, leads = [], [], []
    for spec in ["did", "region", "ddd"]:
        res, sample = estimate(panel, spec)
        boot = cluster_bootstrap(panel, spec, B_MAIN)
        res.update(did2s_check(panel, spec))
        pt, lead_tab = pretrend_test(sample, spec)
        res.update(pt)
        for k in ("att_all", "att_gen"):
            se = boot[k].std()
            res[f"{k}_se"] = se
            res[f"{k}_lo"], res[f"{k}_hi"] = boot[k].quantile([0.025, 0.975])
            res[f"{k}_mde"] = mde(se)
            res[f"{k}_pct"] = _pct(res[k])
            res[f"{k}_mde_pct"] = _pct(mde(se))
        res["boot_draws"] = len(boot)
        # Typical treated stock: median, over the stocks that contribute imputed effects, of
        # their mean pre-treatment spawners (used to express effects in fish).
        contrib = sample.loc[sample["treated"], "stock_id"].unique()
        pre = sample[sample["stock_id"].isin(contrib) & ~sample["treated"]]
        res["median_pre_spawners"] = float(pre.groupby("stock_id")["abundance"].mean().median())
        for k in ("att_all", "att_gen"):
            for q in ("", "_lo", "_hi", "_mde"):
                v = res[f"{k}{q}"] if q != "_mde" else mde(res[f"{k}_se"])
                res[f"{k}{q}_fish"] = res["median_pre_spawners"] * (np.exp(v) - 1)
        res["spec"] = spec
        rows.append(res)
        ev = [
            dict(
                spec=spec,
                event_time=e,
                estimate=res.get(f"e{e}"),
                lo=boot[f"e{e}"].quantile(0.025) if f"e{e}" in boot else np.nan,
                hi=boot[f"e{e}"].quantile(0.975) if f"e{e}" in boot else np.nan,
            )
            for e in range(0, EVENT_MAX + 1)
        ]
        events += ev
        lead_tab["spec"] = spec
        leads.append(lead_tab)
        log.info(
            "%s: ATT_all %.3f (SE %.3f) ATT_gen %.3f (SE %.3f) pretrend p %.3f",
            spec,
            res["att_all"],
            res["att_all_se"],
            res["att_gen"],
            res["att_gen_se"],
            res["pretrend_p"],
        )

    main = pd.DataFrame(rows)
    main["dose_threshold"] = meta["dose_threshold"]
    main["dose"] = meta.get("dose", "v2")
    main.to_csv(config.TABLES / "main_estimates.csv", index=False)
    dose_comparison(main)
    pd.DataFrame(events).to_csv(config.TABLES / "event_study.csv", index=False)
    pd.concat(leads).to_csv(config.TABLES / "pretrend_leads.csv", index=False)

    ri = randomization_inference(panel, MAIN, N_PERM)
    obs = main.set_index("spec").loc[MAIN]
    ri_p = {k: float((np.abs(ri[k]) >= abs(obs[k])).mean()) for k in ("att_all", "att_gen")}
    ri.to_csv(config.TABLES / "randomization_draws.csv", index=False)
    (config.TABLES / "randomization_inference.json").write_text(
        json.dumps(dict(spec=MAIN, n_perm=len(ri), p_two_sided=ri_p), indent=1)
    )
    log.info("RI p-values (%s): %s", MAIN, ri_p)

    selection_diagnostics(panel)
    plot_event_study(pd.DataFrame(events), pd.concat(leads))


def dose_comparison(main: pd.DataFrame) -> None:
    """Main estimates under the network dose (v3) beside the frozen v2 results (same code, same
    snapshot, summed-gain dose), so what changed with the dose is one table."""
    v2_path = config.TABLES / "v2" / "main_estimates.csv"
    if not v2_path.exists():
        return
    keep = [
        "spec",
        "dose",
        "dose_threshold",
        "n_treated_stocks",
        "att_all",
        "att_all_lo",
        "att_all_hi",
        "att_gen",
        "att_gen_lo",
        "att_gen_hi",
        "att_gen_mde_pct",
        "pretrend_p",
    ]
    v2 = pd.read_csv(v2_path).assign(dose="v2 (summed WDFW gain)")
    pd.concat([main[keep], v2[keep]]).to_csv(config.TABLES / "dose_comparison.csv", index=False)


def selection_diagnostics(panel: pd.DataFrame) -> None:
    """Were declining or ESA-listed stocks treated first? (tests the selection story, D16)"""
    from culvert_salmon import ingest

    pops = pd.read_parquet(ingest.current() / "spi_populations.parquet")
    st = panel.drop_duplicates("stock_id")[["stock_id", "sasi_stock_num", "species", "first_treat"]]
    st = st.merge(
        pops[["stock_number", "esa_federal_status"]].astype(str),
        left_on="sasi_stock_num",
        right_on="stock_number",
        how="left",
    )
    st["esa_listed"] = st["esa_federal_status"].isin(["Threatened", "Endangered"])
    st["ever_treated"] = st["first_treat"] > 0
    tab = (
        st.groupby(["species", "esa_listed"])
        .agg(
            n=("stock_id", "size"),
            share_treated=("ever_treated", "mean"),
            median_cohort=("first_treat", lambda s: s[s > 0].median()),
        )
        .reset_index()
    )
    tab.to_csv(config.TABLES / "selection_esa.csv", index=False)

    # Pre-period trajectory: 10-year log-abundance slope before a reference year. For treated
    # stocks the reference is their cohort; for not-yet-treated stocks we use the same cohort
    # years (each control contributes once per cohort year), so calendar shocks are matched.
    cohorts = sorted(panel.loc[panel["first_treat"] > 0, "first_treat"].unique())
    rows = []
    for g in cohorts:
        win = panel[(panel["year"] < g) & (panel["year"] >= g - 10)]
        for sid, d in win.groupby("stock_id"):
            ft = d["first_treat"].iloc[0]
            if len(d) < 5 or (0 < ft < g):
                continue
            slope = np.polyfit(d["year"], d["log_abundance"], 1)[0]
            rows.append(
                dict(
                    cohort=g,
                    stock_id=sid,
                    species=d["species"].iloc[0],
                    treated_now=ft == g,
                    slope=slope,
                    wria=d["wria"].iloc[0],
                )
            )
    sl = pd.DataFrame(rows)
    sl.to_csv(config.TABLES / "selection_pretrend_slopes.csv", index=False)
    if not sl.empty:
        sl["cohort_species"] = sl["cohort"].astype(str) + "_" + sl["species"]
        fit = pf.feols(
            "slope ~ treated_now | cohort_species",
            data=sl.assign(treated_now=sl["treated_now"].astype(int)),
            vcov={"CRV1": "wria"},
        )
        t = fit.tidy().reset_index()
        out = dict(
            diff_slope=float(t["Estimate"].iloc[0]),
            se=float(t["Std. Error"].iloc[0]),
            p=float(t["Pr(>|t|)"].iloc[0]),
            n=len(sl),
        )
        (config.TABLES / "selection_pretrend_test.json").write_text(json.dumps(out, indent=1))


def plot_event_study(events: pd.DataFrame, leads: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    titles = {"did": "Difference-in-differences", "ddd": "Triple difference (main)"}
    for ax, spec in zip(axes, ["did", "ddd"], strict=False):
        e = events[events["spec"] == spec]
        ld = leads[leads["spec"] == spec]
        ax.errorbar(
            ld["event_time"],
            ld["Estimate"],
            yerr=1.96 * ld["Std. Error"],
            fmt="o",
            color="#9aa0a6",
            ms=4,
            label="Pre-period (BJS test regression)",
        )
        ax.errorbar(
            e["event_time"],
            e["estimate"],
            yerr=[e["estimate"] - e["lo"], e["hi"] - e["estimate"]],
            fmt="o",
            color="#1a73e8",
            ms=4,
            label="Imputed effect, 95% bootstrap CI",
        )
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(-0.5, color="black", lw=0.8, ls=":")
        ax.set_title(titles[spec], loc="left")
        ax.set_xlabel("Years since stock crossed the habitat-reopened threshold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Effect on log spawner abundance")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "event_study.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- robustness


def run_robustness() -> None:
    from culvert_salmon import robustness

    robustness.run()
