"""The build step as functions: raw snapshot -> cleaned tables -> treatment dose -> stock-year panel.

`build_inputs` assembles everything in memory once; `make_panel` turns it into a panel for a given
dose and threshold. The robustness grid calls both with one choice changed at a time. `run_build`
writes the files later steps read. Choices are referenced to docs/decisions.md (D1, D2, ...).
"""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import pandas as pd

from culvert_salmon import biology, clean, config, crosswalk, geography, ingest, network, panel, treatment

log = logging.getLogger("culvert_salmon")

SPECIES_RADIUS_M = 250  # D7: chosen from the precision/recall validation in build()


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
    net: dict | None = None,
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
    years = range(clean.MIN_YEAR, clean.MAX_YEAR + 1)
    net = net or network_inputs(snapshot, barriers, geo)
    return dict(
        barriers=barriers,
        spi=spi,
        crosswalk=xw,
        habitat=panel.habitat_denominator(sw),
        ages=ages,
        onset=biology.onset_by_species(ages),
        geo=geo,
        years=years,
        correction_year_col=correction_year_col,
        net=net,
        net_options={},
    )


def network_inputs(
    snapshot, barriers: pd.DataFrame, geo: gpd.GeoDataFrame, tol_m: float | None = None
) -> dict:
    """Routes, habitat pieces and snapped barriers for the network dose (v3, D21-D27).

    Barrier placement does not depend on the passability variant, so it is done once here;
    `tol_m` overrides the D22 snap tolerance (robustness)."""
    routes = network.load_routes(gpd.read_parquet(snapshot / "llid_routes.parquet"))
    segs = network.place_segments(geo, routes)
    cands = network.candidate_sites(barriers)
    pts = treatment.sites_gdf(cands)
    agreement = network.snap_agreement(pts, routes)
    tol_rule = network.snap_tolerance(agreement)
    tol = tol_rule if tol_m is None else tol_m
    placed = network.place_barriers(pts, routes, tol)
    net = network.Network(routes, placed)
    pieces = net.habitat_pieces(segs)
    return dict(
        routes=routes,
        segs=segs,
        cands=cands,
        plug=network.plug_in_passability(cands),
        agreement=agreement,
        tol_rule=tol_rule,
        tol=tol,
        placed=placed,
        network=net,
        pieces=pieces,
    )


def network_treatment(inp: dict, **opts) -> pd.DataFrame:
    """Network cum_km_fixed per species x WRIA x year, with v2's corrected-site counts attached
    (the count-based dose row uses them unchanged)."""
    net = inp["net"]
    b = network.passability_inputs(net["cands"], net["plug"], **opts)
    t, _, _ = network.treatment_table(
        (net["network"], net["pieces"]), b, inp["correction_year_col"], inp["years"]
    )
    counts = treatment.dose_by_species_wria_year(
        inp["barriers"], inp["years"], year_col=inp["correction_year_col"]
    )
    t["wria"] = t["wria"].astype("Int64")
    out = counts[["species", "wria", "year", "cum_n_fixed"]].merge(
        t[["species", "wria", "year", "cum_km_fixed"]], on=["species", "wria", "year"], how="outer"
    )
    return out.fillna({"cum_n_fixed": 0, "cum_km_fixed": 0.0})


def make_panel(
    inp: dict,
    threshold: float,
    gain_col: str = "gain_km_imputed",
    species_col: str = "species_final",
    dose_col: str = "dose_share",
    keep_zeros: bool = False,
    dose: str = "network",
) -> pd.DataFrame:
    """dose='network' (v3 primary, D21) or 'v2' (summed WDFW gain; gain_col/species_col apply
    only to it)."""
    if dose == "network":
        key = tuple(sorted(inp["net_options"].items())) + (inp["correction_year_col"],)
        cache = inp.setdefault("_treat_cache", {})
        if key not in cache:
            cache[key] = network_treatment(inp, **inp["net_options"])
        treat = cache[key]
    else:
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


def run_build() -> None:
    """Clean sources, link stocks to watersheds, assign treatment, and write both panels."""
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
    # v3 (D21): the network dose is primary; the v2 summed-gain panel is kept beside it.
    threshold = median_threshold(inp)
    p = make_panel(inp, threshold)
    p.attrs["dose_threshold"] = threshold
    p.to_parquet(config.PROCESSED / "analysis_panel.parquet")
    threshold_v2 = median_threshold(inp, dose="v2")
    p_v2 = make_panel(inp, threshold_v2, dose="v2")
    p_v2.to_parquet(config.PROCESSED / "analysis_panel_v2.parquet")
    from culvert_salmon import network_checks

    network_checks.run(inp, p, p_v2)
    (config.PROCESSED / "build_meta.json").write_text(
        json.dumps(
            dict(
                snapshot=snap.name,
                dose="network",
                dose_threshold=threshold,
                dose_threshold_v2=threshold_v2,
                snap_tolerance_m=inp["net"]["tol"],
                plug_in_passability=inp["net"]["plug"],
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
