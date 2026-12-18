"""Which species each barrier correction affects, and how much habitat it reopened.

Two data gaps in FPDSI are handled here, each with a rule chosen from the data (docs/decisions.md):

D7  Species. 34% of corrected sites list no PotentialSpecies. Treating that as "no species"
    would silently zero their exposure. Instead we read the anadromous species SWIFD maps on the
    stream at the site, within a radius chosen by validating SWIFD against the sites that DO
    list species (`species_agreement`).

D8  Habitat gain. Only 34% of corrected sites record potential habitat gain, and recording is
    not random: 57% of state-owned corrections vs 24% of private ones. A missing gain is
    imputed with the median observed gain in the same correction type x owner type cell
    (falling back to correction type, then overall), and every imputed value is flagged.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

METRIC_CRS = "EPSG:32610"  # UTM 10N, metres; scale error <0.1% west of the Cascades, ~0.4% at the Idaho line


def sites_gdf(barriers: pd.DataFrame) -> gpd.GeoDataFrame:
    lon = barriers["lon"].fillna(barriers["SiteLongitude"])
    lat = barriers["lat"].fillna(barriers["SiteLatitude"])
    g = gpd.GeoDataFrame(barriers, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    return g[g.geometry.is_valid & ~g.geometry.is_empty].to_crs(METRIC_CRS)


def swifd_species_near(sites: gpd.GeoDataFrame, swifd_geo: gpd.GeoDataFrame, radius_m: float) -> pd.Series:
    """For each site, the set of species whose mapped SWIFD distribution lies within radius_m."""
    near = gpd.sjoin_nearest(
        sites[["SiteId", "geometry"]],
        swifd_geo[["species", "geometry"]],
        how="inner",
        max_distance=radius_m,
        distance_col="dist_m",
    )
    # sjoin_nearest keeps only the nearest segment(s); species on other segments within the
    # radius are found with a buffered intersects join.
    buf = sites[["SiteId", "geometry"]].copy()
    buf["geometry"] = buf.geometry.buffer(radius_m)
    inter = gpd.sjoin(buf, swifd_geo[["species", "geometry"]], how="inner", predicate="intersects")
    both = pd.concat([near[["SiteId", "species"]], inter[["SiteId", "species"]]])
    return both.groupby("SiteId")["species"].agg(lambda s: sorted(set(s)))


def nearest_distance(sites: gpd.GeoDataFrame, swifd_geo: gpd.GeoDataFrame) -> pd.Series:
    j = gpd.sjoin_nearest(sites[["SiteId", "geometry"]], swifd_geo[["geometry"]], distance_col="d")
    return j.groupby("SiteId")["d"].min()


def species_agreement(
    sites: gpd.GeoDataFrame, swifd_geo: gpd.GeoDataFrame, radii: list[float]
) -> pd.DataFrame:
    """Validate SWIFD-derived species against FPDSI-listed species on sites that list them.

    precision = share of SWIFD-derived species that FPDSI also lists;
    recall    = share of FPDSI-listed species that SWIFD also finds.
    """
    listed = sites[sites["species"].str.len() > 0].set_index("SiteId")["species"].map(set)
    rows = []
    for r in radii:
        found = swifd_species_near(sites[sites["SiteId"].isin(listed.index)], swifd_geo, r).map(set)
        found = found.reindex(listed.index).map(lambda s: s if isinstance(s, set) else set())
        tp = sum(len(a & b) for a, b in zip(found, listed, strict=False))
        fp = sum(len(a - b) for a, b in zip(found, listed, strict=False))
        fn = sum(len(b - a) for a, b in zip(found, listed, strict=False))
        rows.append(
            dict(
                radius_m=r,
                precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1),
                sites_with_any=(found.map(len) > 0).mean(),
                n_sites=len(listed),
            )
        )
    out = pd.DataFrame(rows)
    out["f1"] = 2 * out.precision * out.recall / (out.precision + out.recall)
    return out


# SWIFD distribution types the WDFW manual (2019, p. 2-6) says to include in a site's species list:
# documented, presumed or potential use. It adds that species in a mainstem are assumed present
# in accessible tributaries up to their gradient limits, which is what "Gradient Accessible" maps.
MANUAL_DISTTYPES = frozenset({"Documented", "Presumed", "Potential"})
DISTTYPE_VARIANTS: dict[str, frozenset[str] | None] = {
    "all types (rule used)": None,
    "manual types only": MANUAL_DISTTYPES,
    "manual + modeled": MANUAL_DISTTYPES | {"Modeled"},
    "manual + gradient accessible": MANUAL_DISTTYPES | {"Gradient Accessible"},
    "all but historic/transported/artificial": MANUAL_DISTTYPES | {"Modeled", "Gradient Accessible"},
}


def species_disttype_agreement(
    sites: gpd.GeoDataFrame, swifd_geo: gpd.GeoDataFrame, radii: list[float]
) -> pd.DataFrame:
    """`species_agreement` repeated with SWIFD restricted to each set in DISTTYPE_VARIANTS.

    `swifd_geo` must carry `DISTTYPE_DESC`.
    """
    rows = []
    for name, keep in DISTTYPE_VARIANTS.items():
        g = swifd_geo if keep is None else swifd_geo[swifd_geo["DISTTYPE_DESC"].isin(keep)]
        rows.append(species_agreement(sites, g, radii).assign(disttypes=name))
    return pd.concat(rows, ignore_index=True)


def gain_by_group(barriers: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """Observed habitat gain (km) on corrected sites, by owner and by correction type (D8).

    One row per level: n, median. `kruskal_p` tests equal distributions across the levels of
    that variable with at least `min_n` sites (Kruskal-Wallis, so no normality is assumed).
    """
    from scipy.stats import kruskal

    obs = barriers[barriers["is_corrected"] & barriers["habitat_gain_km"].notna()]
    rows = []
    for var in ["OwnerTypeLabel", "BarrierCorrectionTypeLabel"]:
        groups = obs.groupby(var)["habitat_gain_km"]
        big = [g.to_numpy() for _, g in groups if len(g) >= min_n]
        p = kruskal(*big).pvalue
        for level, g in groups:
            rows.append(dict(variable=var, level=level, n=len(g), median_km=g.median(), kruskal_p=p))
    return pd.DataFrame(rows)


def assign_species(barriers: pd.DataFrame, swifd_geo: gpd.GeoDataFrame, radius_m: float) -> pd.DataFrame:
    """Add `species_final` and `species_source` ('listed', 'swifd', 'none')."""
    df = barriers.copy()
    sites = sites_gdf(df[df["is_corrected"]])
    near = swifd_species_near(sites, swifd_geo, radius_m)
    df["species_swifd"] = df["SiteId"].map(near)
    df["species_swifd"] = df["species_swifd"].map(lambda v: v if isinstance(v, list) else [])
    listed = df["species"].str.len() > 0
    df["species_final"] = np.where(listed, df["species"], df["species_swifd"])
    df["species_source"] = np.select(
        [listed, df["species_swifd"].str.len() > 0], ["listed", "swifd"], default="none"
    )
    return df


def impute_gain(barriers: pd.DataFrame) -> pd.DataFrame:
    """Fill missing habitat gain for corrected sites; adds `gain_km_imputed`, `gain_imputed`."""
    df = barriers.copy()
    fixed = df["is_corrected"]
    obs = df.loc[fixed & df["habitat_gain_km"].notna()]
    cell = obs.groupby(["BarrierCorrectionTypeLabel", "OwnerTypeLabel"])["habitat_gain_km"].median()
    by_type = obs.groupby("BarrierCorrectionTypeLabel")["habitat_gain_km"].median()
    overall = obs["habitat_gain_km"].median()

    def fill(r):
        if not np.isnan(r["habitat_gain_km"]):
            return r["habitat_gain_km"]
        return cell.get(
            (r["BarrierCorrectionTypeLabel"], r["OwnerTypeLabel"]),
            by_type.get(r["BarrierCorrectionTypeLabel"], overall),
        )

    df["gain_imputed"] = fixed & df["habitat_gain_km"].isna()
    df["gain_km_imputed"] = np.where(fixed, df.apply(fill, axis=1), np.nan)
    return df


def dose_by_species_wria_year(
    barriers: pd.DataFrame,
    years: range,
    gain_col: str = "gain_km_imputed",
    species_col: str = "species_final",
    year_col: str = "correction_year",
) -> pd.DataFrame:
    """Cumulative corrected sites and reopened km per species x WRIA x year."""
    fixed = barriers.loc[barriers["is_corrected"], ["SiteId", "wria", year_col, gain_col, species_col]]
    fixed = fixed.explode(species_col).dropna(subset=[species_col])
    fixed = fixed.rename(columns={species_col: "species"})
    annual = (
        fixed.groupby(["species", "wria", year_col])
        .agg(n_fixed=("SiteId", "size"), km_fixed=(gain_col, lambda s: s.fillna(0).sum()))
        .reset_index()
        .rename(columns={year_col: "year"})
    )
    grid = pd.MultiIndex.from_product(
        [annual["species"].unique(), annual["wria"].dropna().unique(), list(years)],
        names=["species", "wria", "year"],
    ).to_frame(index=False)
    out = grid.merge(annual, on=["species", "wria", "year"], how="left").fillna(
        {"n_fixed": 0, "km_fixed": 0.0}
    )
    out = out.sort_values(["species", "wria", "year"])
    g = out.groupby(["species", "wria"])
    out["cum_n_fixed"] = g["n_fixed"].cumsum()
    out["cum_km_fixed"] = g["km_fixed"].cumsum()
    return out
