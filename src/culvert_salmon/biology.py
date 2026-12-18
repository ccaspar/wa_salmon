"""Species age at return, measured from WDFW's Coordinated Assessments age composition (D9)."""

from __future__ import annotations

import pandas as pd

from culvert_salmon import config

AGES = range(2, 9)


def age_composition(cap: pd.DataFrame) -> pd.DataFrame:
    """Mean natural-origin age composition per species, from WDFW 'best value' records whose
    age proportions sum to ~1. Returns species, n_pop_years, n_pops, mean_age, modal_age, age2..8."""
    df = cap[cap["bestvalue"] == "Yes"].copy()
    cols = [f"age{a}prop" for a in AGES]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=cols, how="all")
    df[cols] = df[cols].fillna(0)
    total = df[cols].sum(axis=1)
    df = df[(total > 0.95) & (total < 1.05)]
    df["species"] = df["commonname"].map(config.CAP_SPECIES)
    df["mean_age"] = sum(df[f"age{a}prop"] * a for a in AGES) / df[cols].sum(axis=1)
    g = df.groupby("species")
    out = g[cols].mean()
    out["modal_age"] = out[cols].idxmax(axis=1).str.extract(r"(\d)")[0].astype(int)
    out["mean_age"] = g["mean_age"].mean()
    out["n_pop_years"] = g.size()
    out["n_pops"] = g["popid"].nunique()
    out["source"] = "WDFW CAP age composition"
    return out.reset_index()


def onset_by_species(ages: pd.DataFrame) -> dict[str, int]:
    """Event time at which the dominant age class of offspring from reopened habitat returns:
    the modal age class (measured), else the cited value for species without CAP age data."""
    onset = dict(config.AGE_AT_RETURN_CITED)
    onset.update(dict(zip(ages["species"], ages["modal_age"], strict=False)))
    return onset
