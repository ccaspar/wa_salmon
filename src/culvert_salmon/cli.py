"""Pipeline entry points: `uv run culvert-salmon <step>`. Each step reads the previous step's
files, so any step can be re-run alone."""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import pandas as pd
import typer

from culvert_salmon import biology, clean, config, crosswalk, geography, ingest, panel, treatment

app = typer.Typer(add_completion=False, help=__doc__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("culvert_salmon")

SPECIES_RADIUS_M = 250  # D7: chosen from the precision/recall validation in build()


@app.command("ingest")
def ingest_cmd() -> None:
    """Download a new dated snapshot of every raw source (writes data/raw/<stamp>/)."""
    ingest.run()


def load_swifd(snapshot) -> pd.DataFrame:
    sw = pd.read_parquet(snapshot / "swifd.parquet")
    sw["species"] = sw["SPECIES"].map(config.SWIFD_SPECIES)
    sw["WRIA"] = pd.to_numeric(sw["WRIA"], errors="coerce").astype("Int64")
    return sw.dropna(subset=["species", "WRIA"])


def build_inputs(
    snapshot=None,
    radius_m: float = SPECIES_RADIUS_M,
    natural_only: bool = False,
    correction_year_col: str = "correction_year",
) -> dict:
    """Everything the panel needs, as in-memory tables (also used by the robustness grid)."""
    snapshot = snapshot or ingest.current()
    domains = {
        k: {int(c): v for c, v in m.items()}
        for k, m in json.loads((snapshot / "fish_passage_domains.json").read_text()).items()
    }
    barriers = clean.clean_fish_passage(pd.read_parquet(snapshot / "fish_passage_sites.parquet"), domains)
    geo = gpd.read_parquet(snapshot / "swifd_anadromous_geometry.parquet")
    barriers = treatment.assign_species(barriers, geo, radius_m)
    barriers = treatment.impute_gain(barriers)

    spi = clean.select_spi_series(
        pd.read_parquet(snapshot / "spi_escapement.parquet"), natural_only=natural_only
    )
    spi = spi[spi["species"].isin(set(config.SPECIES_MAP.values()))]

    sw = load_swifd(snapshot)
    members = geography.region_members(pd.read_parquet(snapshot / "region_wria_shares.parquet"))
    pops = pd.read_parquet(snapshot / "spi_populations.parquet")
    xw = crosswalk.build_crosswalk(spi, pops, sw, members)
    over = config.MANUAL / "stock_wria_overrides.csv"
    overrides = pd.read_csv(over) if over.exists() else None
    xw = crosswalk.apply_overrides(xw, overrides)
    xw["wria"] = pd.to_numeric(xw["wria"], errors="coerce").astype("Int64")

    ages = biology.age_composition(pd.read_parquet(snapshot / "cap_nosa.parquet"))
    return dict(
        barriers=barriers,
        spi=spi,
        crosswalk=xw,
        habitat=panel.habitat_denominator(sw),
        ages=ages,
        onset=biology.onset_by_species(ages),
        geo=geo,
        years=range(clean.MIN_YEAR, clean.MAX_YEAR + 1),
        correction_year_col=correction_year_col,
    )


def make_panel(
    inp: dict,
    threshold: float,
    gain_col: str = "gain_km_imputed",
    species_col: str = "species_final",
    dose_col: str = "dose_share",
    keep_zeros: bool = False,
) -> pd.DataFrame:
    treat = treatment.dose_by_species_wria_year(
        inp["barriers"],
        inp["years"],
        gain_col=gain_col,
        species_col=species_col,
        year_col=inp["correction_year_col"],
    )
    return panel.build_panel(
        inp["spi"],
        inp["crosswalk"],
        treat,
        inp["habitat"],
        threshold,
        inp["onset"],
        dose_col=dose_col,
        keep_zeros=keep_zeros,
    )


def median_threshold(inp: dict, q: float = 0.5, dose_col: str = "dose_share", **kw) -> float:
    """D11: quantile `q` of the final dose among stocks with any exposure (treatment side only)."""
    probe = make_panel(inp, threshold=float("inf"), dose_col=dose_col, **kw)
    final = probe.groupby("stock_id")[dose_col].max()
    return float(final[final > 0].quantile(q))


@app.command()
def build() -> None:
    """Clean sources, link stocks to watersheds, assign treatment, and write the panel."""
    for d in (config.INTERIM, config.PROCESSED, config.TABLES):
        d.mkdir(parents=True, exist_ok=True)
    snap = ingest.current()
    inp = build_inputs(snap)

    sites = treatment.sites_gdf(inp["barriers"][inp["barriers"]["is_corrected"]])
    treatment.species_agreement(sites, inp["geo"], [10, 25, 50, 100, 150, 250, 500]).to_csv(
        config.TABLES / "species_radius_validation.csv", index=False
    )
    # D7: which SWIFD distribution types reproduce WDFW's own species lists best.
    disttype = pd.read_parquet(snap / "swifd.parquet", columns=["OBJECTID", "DISTTYPE_DESC"])
    geo_dt = inp["geo"].merge(disttype, on="OBJECTID", how="left", validate="one_to_one")
    treatment.species_disttype_agreement(sites, geo_dt, [100, 250, 500]).to_csv(
        config.TABLES / "species_disttype_validation.csv", index=False
    )
    # D8: do observed gains differ by the cells used for imputation?
    treatment.gain_by_group(inp["barriers"]).to_csv(config.TABLES / "gain_by_group.csv", index=False)
    inp["barriers"].drop(columns=["species", "species_swifd", "species_final"]).assign(
        species_final=inp["barriers"]["species_final"].map("; ".join)
    ).to_parquet(config.INTERIM / "barriers.parquet")
    inp["spi"].to_parquet(config.INTERIM / "spi_panel.parquet")
    inp["crosswalk"].to_csv(config.INTERIM / "stock_wria_crosswalk.csv", index=False)
    inp["ages"].to_csv(config.TABLES / "age_at_return.csv", index=False)

    # D11: the dose threshold is fixed from the treatment side only, before any outcome is used.
    threshold = median_threshold(inp)
    p = make_panel(inp, threshold)
    p.attrs["dose_threshold"] = threshold
    p.to_parquet(config.PROCESSED / "analysis_panel.parquet")
    (config.PROCESSED / "build_meta.json").write_text(
        json.dumps(
            dict(
                snapshot=snap.name,
                dose_threshold=threshold,
                species_radius_m=SPECIES_RADIUS_M,
                onset=inp["onset"],
            ),
            indent=1,
        )
    )
    xw = inp["crosswalk"]
    log.info(
        "Snapshot %s | stocks %d | linked %d | panel %d (treated %d, never %d, low-dose %d) | threshold %.4f",
        snap.name,
        inp["spi"]["stock_id"].nunique(),
        xw.dropna(subset=["wria"])["stock_id"].nunique(),
        p["stock_id"].nunique(),
        p.loc[p["first_treat"] > 0, "stock_id"].nunique(),
        p.loc[(p["first_treat"] == 0) & ~p["low_dose"], "stock_id"].nunique(),
        p.loc[p["low_dose"], "stock_id"].nunique(),
        threshold,
    )


@app.command()
def estimate() -> None:
    """Main estimates, inference, MDE and diagnostics."""
    from culvert_salmon import analysis

    analysis.run_main()


@app.command()
def robustness() -> None:
    """Pre-specified robustness grid and randomization inference."""
    from culvert_salmon import analysis

    analysis.run_robustness()


if __name__ == "__main__":
    app()
