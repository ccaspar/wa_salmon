import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from culvert_salmon.panel import build_panel
from culvert_salmon.treatment import (
    assign_species,
    dose_by_species_wria_year,
    impute_gain,
    sites_gdf,
    species_disttype_agreement,
)


def _barriers():
    return pd.DataFrame(
        {
            "SiteId": ["a", "b", "c"],
            "is_corrected": [True, True, False],
            "correction_year": pd.array([2005, 2010, pd.NA], dtype="Int64"),
            "species_final": [["Coho"], ["Coho"], ["Coho"]],
            "gain_km_imputed": [2.0, 2.0, np.nan],
            "wria": pd.array([1, 1, 1], dtype="Int64"),
        }
    )


def test_dose_is_cumulative():
    t = dose_by_species_wria_year(_barriers(), range(2000, 2015)).set_index("year")
    assert t.loc[2004, "cum_km_fixed"] == 0
    assert t.loc[2005, "cum_km_fixed"] == 2.0
    assert t.loc[2010, "cum_km_fixed"] == 4.0
    assert t.loc[2014, "cum_n_fixed"] == 2


def test_impute_gain_uses_type_by_owner_cells():
    b = pd.DataFrame(
        {
            "is_corrected": [True] * 5,
            "habitat_gain_km": [1.0, 3.0, 10.0, np.nan, np.nan],
            "BarrierCorrectionTypeLabel": ["bridge", "bridge", "bridge", "bridge", "fishway"],
            "OwnerTypeLabel": ["State", "State", "Private", "State", "State"],
        }
    )
    out = impute_gain(b)
    assert out.loc[3, "gain_km_imputed"] == 2.0  # median of bridge x State = (1, 3)
    assert out.loc[4, "gain_km_imputed"] == 3.0  # no fishway data -> overall median (1, 3, 10)
    assert out["gain_imputed"].tolist() == [False, False, False, True, True]


def test_assign_species_prefers_listed_then_swifd_within_radius():
    b = pd.DataFrame(
        {
            "SiteId": ["listed", "near", "far"],
            "is_corrected": [True, True, True],
            "species": [["Coho"], [], []],
            "lon": [np.nan] * 3,
            "lat": [np.nan] * 3,
            # three points ~0 m, ~100 m and ~2 km from the line, near (-122, 47)
            "SiteLongitude": [-122.0, -122.0, -122.0],
            "SiteLatitude": [47.0, 47.0009, 47.018],
        }
    )
    line = gpd.GeoSeries([LineString([(-122.01, 47.0), (-121.99, 47.0)])], crs="EPSG:4326").to_crs(
        "EPSG:32610"
    )
    geo = gpd.GeoDataFrame({"species": ["Chum"]}, geometry=line.values, crs="EPSG:32610")
    out = assign_species(b, geo, radius_m=250).set_index("SiteId")
    assert out.loc["listed", "species_final"] == ["Coho"] and out.loc["listed", "species_source"] == "listed"
    assert out.loc["near", "species_final"] == ["Chum"] and out.loc["near", "species_source"] == "swifd"
    assert out.loc["far", "species_source"] == "none"


def test_disttype_agreement_filters_swifd_by_distribution_type():
    # One site listing Coho; SWIFD maps Coho as "Gradient Accessible" and Chum as "Documented".
    b = pd.DataFrame(
        {
            "SiteId": ["s"],
            "species": [["Coho"]],
            "lon": [np.nan],
            "lat": [np.nan],
            "SiteLongitude": [-122.0],
            "SiteLatitude": [47.0],
        }
    )
    line = gpd.GeoSeries([LineString([(-122.01, 47.0), (-121.99, 47.0)])], crs="EPSG:4326").to_crs(
        "EPSG:32610"
    )
    geo = gpd.GeoDataFrame(
        {"species": ["Coho", "Chum"], "DISTTYPE_DESC": ["Gradient Accessible", "Documented"]},
        geometry=[line.iloc[0], line.iloc[0]],
        crs="EPSG:32610",
    )
    out = species_disttype_agreement(sites_gdf(b), geo, [250]).set_index("disttypes")
    # all types: finds Coho (hit) and Chum (miss); manual types only: finds Chum alone.
    assert out.loc["all types (rule used)", "recall"] == 1.0
    assert out.loc["all types (rule used)", "precision"] == 0.5
    assert out.loc["manual types only", "recall"] == 0.0
    assert out.loc["manual + gradient accessible", "recall"] == 1.0


def test_build_panel_cohorts_controls_and_low_dose():
    years = range(2000, 2015)
    spi = pd.DataFrame(
        [dict(stock_id=s, year=y, abundance=100.0, species="Coho") for s in ["T", "C", "L"] for y in years]
    )
    xw = pd.DataFrame(
        {
            "stock_id": ["T", "C", "L"],
            "species": ["Coho"] * 3,
            "wria": pd.array([1, 2, 3], dtype="Int64"),
            "weight": [1.0] * 3,
            "region": ["Puget Sound"] * 3,
        }
    )
    habitat = pd.DataFrame(
        {
            "species": ["Coho"] * 3,
            "wria": pd.array([1, 2, 3], dtype="Int64"),
            "habitat_km": [100.0, 100.0, 1000.0],
        }
    )
    b = pd.concat(
        [_barriers(), _barriers().assign(SiteId=["d", "e", "f"], wria=pd.array([3, 3, 3], dtype="Int64"))]
    )
    treat = dose_by_species_wria_year(b, years)
    p = build_panel(spi, xw, treat, habitat, dose_threshold=0.03, onset={"Coho": 3})
    st = p.drop_duplicates("stock_id").set_index("stock_id")
    assert st.loc["T", "first_treat"] == 2010  # 2% in 2005, 4% in 2010
    assert st.loc["C", "first_treat"] == 0 and not st.loc["C", "low_dose"]
    assert st.loc["L", "first_treat"] == 0 and st.loc["L", "low_dose"]  # 0.4%: exposed, below threshold
