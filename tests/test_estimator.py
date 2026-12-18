"""The estimator must recover a known effect on simulated data, including when watershed-level
shocks are correlated with treatment (the selection problem the triple difference addresses)."""

import numpy as np
import pandas as pd
import pytest

from culvert_salmon import analysis as A


def simulate(effect=0.3, basin_shock=-0.5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(12):
        treated_basin = w < 6
        cohort = 2005 + (w % 3) * 2 if treated_basin else 0
        for sp in ["Coho", "Chum", "Steelhead"]:
            # only coho in treated basins get habitat reopened; chum share the basin shock
            ft = cohort if (treated_basin and sp == "Coho") else 0
            alpha = rng.normal(5, 1)
            for y in range(1995, 2020):
                trend_basin = basin_shock * (y - 1995) / 25 if treated_basin else 0.0
                y0 = alpha + 0.02 * (y - 1995) * (sp == "Coho") + trend_basin + rng.normal(0, 0.1)
                treated = ft > 0 and y >= ft
                rows.append(
                    dict(
                        stock_id=f"{w}-{sp}",
                        species=sp,
                        wria=w,
                        year=y,
                        first_treat=ft,
                        treated=treated,
                        log_abundance=y0 + effect * treated,
                        rel_year=(y - ft) if ft else np.nan,
                        onset=3,
                    )
                )
    d = pd.DataFrame(rows)
    d["abundance"] = np.exp(d["log_abundance"])
    d["species_year"] = d["species"] + "_" + d["year"].astype(str)
    d["wria_year"] = d["wria"].astype(str) + "_" + d["year"].astype(str)
    d["region"] = "R"
    d["region_year"] = "R_" + d["year"].astype(str)
    return d


def test_triple_difference_recovers_effect_despite_basin_selection():
    d = simulate()
    ddd, _ = A.estimate(d, "ddd")
    did, _ = A.estimate(d, "did")
    assert ddd["att_all"] == pytest.approx(0.3, abs=0.05)
    assert did["att_all"] < 0.15  # DiD is biased down by the basin-wide decline


def test_imputation_equals_did2s():
    d = simulate(basin_shock=0.0)
    chk = A.did2s_check(d, "ddd")
    assert chk["imputation_att_same_sample"] == pytest.approx(chk["did2s_att"], abs=1e-8)


def test_same_component_keeps_separately_identified_blocks():
    d = simulate()
    s = A.estimation_sample(d, A.FE_SPECS["did"])
    assert set(s["species"]) == {"Coho", "Chum", "Steelhead"}


def test_mde_multiplier():
    assert A.mde(0.1) == pytest.approx(0.28)
