"""Build the stock x year analysis panel with treatment intensity and cohort assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def habitat_denominator(swifd: pd.DataFrame) -> pd.DataFrame:
    """km of mapped distribution per species x WRIA (the habitat a population already has)."""
    return (
        swifd.groupby(["species", "WRIA"], as_index=False)["Length_m"]
        .sum()
        .assign(habitat_km=lambda d: d["Length_m"] / 1000)
        .rename(columns={"WRIA": "wria"})[["species", "wria", "habitat_km"]]
    )


def stock_dose(
    spi: pd.DataFrame, crosswalk: pd.DataFrame, treatment: pd.DataFrame, habitat: pd.DataFrame
) -> pd.DataFrame:
    """Crosswalk-weighted cumulative dose for every stock-year (zero where nothing was fixed)."""
    xw = crosswalk.dropna(subset=["wria"])
    years = pd.DataFrame({"year": sorted(spi["year"].unique())})
    t = xw[["stock_id", "species", "wria", "weight"]].merge(years, how="cross")
    t = t.merge(
        treatment[["species", "wria", "year", "cum_n_fixed", "cum_km_fixed"]],
        on=["species", "wria", "year"],
        how="left",
    )
    t = t.merge(habitat, on=["species", "wria"], how="left")
    t[["cum_n_fixed", "cum_km_fixed"]] = t[["cum_n_fixed", "cum_km_fixed"]].fillna(0)
    for c in ["cum_n_fixed", "cum_km_fixed", "habitat_km"]:
        t[c] = t[c] * t["weight"]
    dose = t.groupby(["stock_id", "year"], as_index=False)[
        ["cum_n_fixed", "cum_km_fixed", "habitat_km"]
    ].sum()
    dose["dose_share"] = dose["cum_km_fixed"] / dose["habitat_km"].replace(0, np.nan)
    # Count-based dose needs no habitat-gain imputation: corrected sites per km of habitat.
    dose["n_per_km"] = dose["cum_n_fixed"] / dose["habitat_km"].replace(0, np.nan)
    return dose


def build_panel(
    spi: pd.DataFrame,
    crosswalk: pd.DataFrame,
    treatment: pd.DataFrame,
    habitat: pd.DataFrame,
    dose_threshold: float,
    onset: dict[str, int],
    dose_col: str = "dose_share",
    keep_zeros: bool = False,
) -> pd.DataFrame:
    """Stock-year panel.

    A stock enters its treatment cohort (`first_treat`) in the first year `dose_col` reaches
    `dose_threshold`. Stocks never reaching it have first_treat = 0. Stocks with some dose but
    below the threshold are flagged `low_dose` so they can be dropped from the control group in
    a robustness check (they are partially treated).
    """
    dose = stock_dose(spi, crosswalk, treatment, habitat)
    panel = spi.merge(dose, on=["stock_id", "year"], how="inner")
    if not keep_zeros:  # D10: log outcome drops zero counts; the Poisson check keeps them
        panel = panel[panel["abundance"] > 0]
    panel = panel.copy()
    panel["log_abundance"] = np.log(panel["abundance"].where(panel["abundance"] > 0))
    panel["onset"] = panel["species"].map(onset)

    crossed = panel[panel[dose_col] >= dose_threshold]
    first = crossed.groupby("stock_id")["year"].min().rename("first_treat")
    panel = panel.merge(first, on="stock_id", how="left")
    panel["first_treat"] = panel["first_treat"].fillna(0).astype(int)
    max_dose = panel.groupby("stock_id")[dose_col].transform("max")
    panel["low_dose"] = (panel["first_treat"] == 0) & (max_dose > 0)
    panel["treated"] = (panel["first_treat"] > 0) & (panel["year"] >= panel["first_treat"])
    panel["rel_year"] = np.where(panel["first_treat"] > 0, panel["year"] - panel["first_treat"], np.nan)

    xw = crosswalk.dropna(subset=["wria"])
    primary = xw.sort_values("weight", ascending=False).drop_duplicates("stock_id").set_index("stock_id")
    panel["wria"] = panel["stock_id"].map(primary["wria"]).astype(int)
    panel["region"] = panel["stock_id"].map(primary["region"])
    if "reach_limited" in primary:
        panel["reach_limited"] = panel["stock_id"].map(primary["reach_limited"]).fillna(False).astype(bool)
    panel["species_year"] = panel["species"] + "_" + panel["year"].astype(str)
    panel["wria_year"] = panel["wria"].astype(str) + "_" + panel["year"].astype(str)
    panel["region_year"] = panel["region"] + "_" + panel["year"].astype(str)
    return panel
