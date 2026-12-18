"""Turn raw API pulls into tidy, analysis-ready tables.

Every rule here is a judgment call about messy administrative data, so each one is a small,
tested function rather than inline pandas.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from culvert_salmon.config import SPECIES_MAP

MIN_YEAR, MAX_YEAR = 1950, 2026
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


# ---------------------------------------------------------------- fish passage barriers


def parse_correction_years(text: str | float | None) -> list[int]:
    """'2000, 2015' -> [2000, 2015]. Sorted, de-duplicated, implausible years dropped.

    Order in the source is not chronological ('2006, 1997' occurs), so we sort.
    """
    if not isinstance(text, str):
        return []
    years = {int(y) for y in _YEAR_RE.findall(text)}
    return sorted(y for y in years if MIN_YEAR <= y <= MAX_YEAR)


def parse_species(text: str | float | None) -> list[str]:
    """' Chum, Coho, Steelhead, Resident Trout' -> ['Chum', 'Coho', 'Steelhead'] (anadromous only)."""
    if not isinstance(text, str):
        return []
    tokens = [t.strip() for t in text.split(",")]
    return sorted({SPECIES_MAP[t] for t in tokens if t in SPECIES_MAP})


def clean_fish_passage(raw: pd.DataFrame, domains: dict[str, dict[int, str]]) -> pd.DataFrame:
    """One row per FPDSI site with decoded codes and parsed treatment fields."""
    df = raw.copy()
    for col, mapping in domains.items():
        if col in df:
            df[col.removesuffix("Code") + "Label"] = df[col].map(mapping)

    years = df["BarrierCorrectionYearsText"].map(parse_correction_years)
    # First correction is the treatment date (D7a); the last one is a robustness check, since
    # 45 of 3,234 corrected sites carry several years (e.g. a fishway rebuilt later).
    df["correction_year"] = years.map(lambda ys: ys[0] if ys else np.nan).astype("Int64")
    df["correction_year_last"] = years.map(lambda ys: ys[-1] if ys else np.nan).astype("Int64")
    df["n_corrections"] = years.map(len)
    df["species"] = df["PotentialSpecies"].map(parse_species)
    df["habitat_gain_km"] = df["LinealGainMeasurement"] / 1000.0  # source unit: meters
    df["is_corrected"] = df["correction_year"].notna()
    # A site is "still a barrier" only if status says so AND it has not been corrected.
    df["is_open_barrier"] = (df["FishPassageBarrierStatusCode"] == 10) & ~df["is_corrected"]
    df["wria"] = df["WRIANumber"].astype("Int64")

    keep = [
        "SiteId",
        "SiteRecordID",
        "lat",
        "lon",
        "SiteLatitude",
        "SiteLongitude",
        "FeatureType",
        "StreamName",
        "TributaryToName",
        "wria",
        "HUC12Name",
        "CountyName",
        "OwnerTypeLabel",
        "FishPassageBarrierStatusLabel",
        "FishPassageBarrierReasonLabel",
        "PercentFishPassableLabel",
        "BarrierCorrectionTypeLabel",
        "CaseAreaFlag",
        "correction_year",
        "correction_year_last",
        "n_corrections",
        "is_corrected",
        "is_open_barrier",
        "species",
        "habitat_gain_km",
        "PriorityIndexTotalQuantity",
        "SurveyDate",
    ]
    return df[[c for c in keep if c in df.columns]]


# ---------------------------------------------------------------- SPI escapement
#
# Decision D6 (docs/decisions.md). SPI stacks many metrics per stock. The production_type code is
# NOT a reliable origin label: 3,382 rows coded "Natural" carry the methodology text "regardless of
# origin". Origin, quantity and coverage are therefore read from WDFW's methodology text, and the
# CAP definitions (NOSAEJ = natural-origin adults, jacks excluded; NOSAIJ = jacks included).

DROP_TYPES = {"PHOSEJ", "PHOSIJ", "NOBroodStockRemoved", "Unknown", "NA", "HOSA", "HOSAEJ", "HOSAIJ"}


def classify_series(data_type: str, production_type: str, method_text: str) -> dict | None:
    """Origin / quantity / coverage of one SPI metric, or None if it is not an abundance of
    naturally spawning fish (hatchery-origin counts, proportions, broodstock removals)."""
    if data_type in DROP_TYPES or production_type == "Hatchery":
        return None
    text = (method_text or "").lower()
    if "known hatchery origin" in text or "hatchery origin spawner" in text or "hatchery fish" in text:
        return None

    if (
        data_type in {"NOSAEJ", "NOSAIJ"}
        or "known natural origin" in text
        or "natural origin spawners" in text
    ):
        origin = "natural"
    elif data_type in {"TSAEJ", "TSAIJ"} or "regardless of origin" in text:
        origin = "total"
    else:
        origin = "unspecified"  # text names no origin; treated like total, never as natural

    if data_type == "Spawner Redds" or "redd" in text:
        quantity = "redds"
    elif data_type == "Escapement Fish" or "escaping" in text:
        quantity = "escapement"
    else:
        quantity = "spawners"

    coverage = "partial" if "portion" in text else "full"
    jacks = "excluded" if data_type.endswith("EJ") else ("included" if data_type.endswith("IJ") else "n/a")
    return dict(origin=origin, quantity=quantity, coverage=coverage, jacks=jacks)


# Lexicographic preference: natural origin, then whole-population coverage, then spawner counts
# over passage counts over redd indices, then adults-only, then the longest record.
_ORIGIN_RANK = {"natural": 0, "total": 1, "unspecified": 1}
_COVER_RANK = {"full": 0, "partial": 1}
_QTY_RANK = {"spawners": 0, "escapement": 1, "redds": 2}
_JACK_RANK = {"excluded": 0, "n/a": 1, "included": 2}


def select_spi_series(raw: pd.DataFrame, min_years: int = 10, natural_only: bool = False) -> pd.DataFrame:
    """Pick ONE abundance series per stock and return a stock-year panel.

    Splicing series would manufacture breaks that look like treatment effects, so each stock
    keeps the single best series by the preference order above. Stocks with fewer than
    `min_years` usable years are dropped.
    """
    df = raw.copy()
    df["year"] = pd.to_numeric(df["annual_data_yr"], errors="coerce").astype("Int64")
    df["abundance"] = pd.to_numeric(df["stock_abundance_qty"], errors="coerce")
    df["sub_population_name"] = df["sub_population_name"].fillna("")
    df["methodology_title_desc"] = df["methodology_title_desc"].fillna("")
    df = df.dropna(subset=["year", "abundance"])

    combos = df[["data_type_short_desc", "production_type_short_desc", "methodology_title_desc"]]
    combos = combos.drop_duplicates()
    labels = {tuple(r): classify_series(*r) for r in combos.itertuples(index=False, name=None)}
    key = list(
        zip(
            df["data_type_short_desc"],
            df["production_type_short_desc"],
            df["methodology_title_desc"],
            strict=False,
        )
    )
    info = pd.DataFrame([labels[k] or {} for k in key], index=df.index)
    df = df.join(info).dropna(subset=["origin"])
    if natural_only:
        df = df[df["origin"] == "natural"]

    series_id = [
        "sasi_stock_num",
        "sub_population_name",
        "data_type_short_desc",
        "production_type_short_desc",
        "methodology_title_desc",
        "dataseriesnum",
    ]
    cov = (
        df.groupby(series_id, dropna=False)
        .agg(
            n_years=("year", "nunique"),
            origin=("origin", "first"),
            quantity=("quantity", "first"),
            coverage=("coverage", "first"),
            jacks=("jacks", "first"),
        )
        .reset_index()
    )
    cov = cov[cov["n_years"] >= min_years]
    cov["rank"] = list(
        zip(
            cov["origin"].map(_ORIGIN_RANK),
            cov["coverage"].map(_COVER_RANK),
            cov["quantity"].map(_QTY_RANK),
            cov["jacks"].map(_JACK_RANK),
            -cov["n_years"],
            strict=False,
        )
    )
    best = cov.sort_values("rank").groupby(["sasi_stock_num", "sub_population_name"]).head(1)

    panel = df.merge(best[series_id], on=series_id)
    # Duplicate years inside one series are revisions; keep the latest-updated value.
    if "lastupdatedate" in panel:
        panel = panel.sort_values("lastupdatedate")
    panel = panel.groupby(["sasi_stock_num", "sub_population_name", "year"], as_index=False).agg(
        abundance=("abundance", "last"),
        stock_name=("stock_name", "first"),
        species=("species_desc", "first"),
        origin=("origin", "first"),
        quantity=("quantity", "first"),
        coverage=("coverage", "first"),
        data_type=("data_type_short_desc", "first"),
        method=("methodology_title_short_desc", "first"),
    )
    panel["sasi_stock_num"] = panel["sasi_stock_num"].astype(str)
    panel["stock_id"] = panel["sasi_stock_num"] + np.where(
        panel["sub_population_name"] != "", "|" + panel["sub_population_name"], ""
    )
    return panel.sort_values(["stock_id", "year"]).reset_index(drop=True)
