"""Thin, retrying clients for the two public APIs we pull from: ArcGIS REST and Socrata."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

log = logging.getLogger(__name__)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "culvert-salmon-research/0.1"


@retry(stop=stop_after_attempt(5), wait=wait_exponential(min=1, max=30), reraise=True)
def _get_json(url: str, params: dict, post: bool = False) -> dict | list:
    if post:  # spatial queries carry polygon geometry too long for a URL
        resp = SESSION.post(url, data=params, timeout=300)
    else:
        resp = SESSION.get(url, params=params, timeout=120)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict) and "error" in payload:
        raise RuntimeError(f"{url}: {payload['error']}")
    return payload


# ---------------------------------------------------------------- ArcGIS REST


def arcgis_layer_meta(layer_url: str) -> dict:
    return _get_json(layer_url, {"f": "json"})


def arcgis_domains(layer_url: str) -> dict[str, dict[int, str]]:
    """Coded-value domains per field, e.g. {'FishPassageBarrierStatusCode': {10: 'Yes', ...}}."""
    meta = arcgis_layer_meta(layer_url)
    out = {}
    for f in meta.get("fields", []):
        dom = f.get("domain") or {}
        if dom.get("type") == "codedValue":
            out[f["name"]] = {c["code"]: c["name"] for c in dom["codedValues"]}
    return out


def _arcgis_pages(
    layer_url: str, where: str, out_fields: str, return_geometry: bool, page_size: int
) -> Iterator[list[dict]]:
    offset = 0
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": str(return_geometry).lower(),
            "outSR": 4326,
            "orderByFields": "OBJECTID",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "json",
        }
        payload = _get_json(f"{layer_url}/query", params)
        feats = payload.get("features", [])
        if not feats:
            return
        yield feats
        offset += len(feats)
        log.info("%s: %d rows", layer_url.rsplit("/", 3)[-3], offset)
        if not payload.get("exceededTransferLimit") and len(feats) < page_size:
            return


def arcgis_query(
    layer_url: str,
    where: str = "1=1",
    out_fields: str = "*",
    return_geometry: bool = False,
    page_size: int | None = None,
) -> pd.DataFrame:
    """Download every row of an ArcGIS layer, paging past maxRecordCount.

    Geometry (when requested) is kept only for points, as lon/lat columns; every line or
    polygon layer we use already carries the attributes we need (WRIA, length).
    """
    page_size = page_size or arcgis_layer_meta(layer_url).get("maxRecordCount", 1000)
    rows = []
    for feats in _arcgis_pages(layer_url, where, out_fields, return_geometry, page_size):
        for f in feats:
            row = dict(f["attributes"])
            geom = f.get("geometry") or {}
            if "x" in geom:
                row["lon"], row["lat"] = geom["x"], geom["y"]
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Socrata


def socrata_query(domain: str, dataset_id: str, page_size: int = 50_000, **soql) -> pd.DataFrame:
    """Download a Socrata dataset (optionally filtered with SoQL kwargs like where=...)."""
    url = f"https://{domain}/resource/{dataset_id}.json"
    frames, offset = [], 0
    while True:
        params = {f"${k}": v for k, v in soql.items()}
        params.update({"$limit": page_size, "$offset": offset, "$order": ":id"})
        page = _get_json(url, params)
        if not page:
            break
        frames.append(pd.DataFrame(page))
        offset += len(page)
        log.info("%s: %d rows", dataset_id, offset)
        if len(page) < page_size:
            break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
