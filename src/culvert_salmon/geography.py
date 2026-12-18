"""Which watersheds (WRIAs) lie in which salmon recovery region.

Computed from the data rather than typed in: for each recovery-region polygon we count the
SWIFD stream segments of every WRIA that intersect it, and divide by that WRIA's total segment
count. Boundary-straddling segments produce small spurious shares, so membership requires
config.REGION_MIN_SHARE (decision D5).
"""

from __future__ import annotations

import json

import pandas as pd

from culvert_salmon import config
from culvert_salmon.sources import _get_json

_COUNT = json.dumps(
    [{"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n"}]
)


def region_wria_shares() -> pd.DataFrame:
    """Long table: region, wria, share of the WRIA's SWIFD segments inside the region."""
    totals = _get_json(
        f"{config.SWIFD_URL}/query",
        {"where": "1=1", "groupByFieldsForStatistics": "WRIA", "outStatistics": _COUNT, "f": "json"},
    )
    total = {
        int(f["attributes"]["WRIA"]): f["attributes"]["n"]
        for f in totals["features"]
        if f["attributes"]["WRIA"] not in (None, "")
    }
    regions = _get_json(
        f"{config.RECOVERY_REGIONS_URL}/query",
        {
            "where": "1=1",
            "outFields": "RegionName",
            "returnGeometry": "true",
            "maxAllowableOffset": 200,
            "f": "json",
        },
    )
    rows = []
    for feat in regions["features"]:
        geom = dict(feat["geometry"], spatialReference=regions["spatialReference"])
        res = _get_json(
            f"{config.SWIFD_URL}/query",
            {
                "where": "1=1",
                "geometry": json.dumps(geom),
                "geometryType": "esriGeometryPolygon",
                "spatialRel": "esriSpatialRelIntersects",
                "groupByFieldsForStatistics": "WRIA",
                "outStatistics": _COUNT,
                "f": "json",
            },
            post=True,
        )
        for f in res["features"]:
            w = f["attributes"]["WRIA"]
            if w in (None, ""):
                continue
            rows.append(
                dict(
                    region=feat["attributes"]["RegionName"],
                    wria=int(w),
                    share=f["attributes"]["n"] / total[int(w)],
                )
            )
    return pd.DataFrame(rows)


def region_members(shares: pd.DataFrame, min_share: float = config.REGION_MIN_SHARE) -> dict:
    """{polygon region name: set of member WRIAs}."""
    keep = shares[shares["share"] >= min_share]
    return {r: set(g["wria"]) for r, g in keep.groupby("region")}
