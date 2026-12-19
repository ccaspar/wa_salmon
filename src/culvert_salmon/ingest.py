"""Download every raw source once, and record exactly what was downloaded.

The sources are live and change weekly (FPDSI is "updated weekly"), so a result is only
reproducible against a fixed pull. Each run writes data/raw/<snapshot>/ and a manifest with
the retrieval time, source URL, row count and SHA-256 of every file. Later steps read the
snapshot named in data/raw/CURRENT.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, MultiLineString

from culvert_salmon import config, geography, sources

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _swifd_geometry() -> gpd.GeoDataFrame:
    """Anadromous-species SWIFD segments with geometry (~52k polylines)."""
    names = "','".join(config.SWIFD_SPECIES)
    feats, offset = [], 0
    while True:
        page = sources._get_json(
            f"{config.SWIFD_URL}/query",
            {
                "where": f"SPECIES IN ('{names}')",
                "outFields": "OBJECTID,SPECIES,LLID,WRIA",
                "returnGeometry": "true",
                "outSR": 32610,
                "maxAllowableOffset": 2,
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": 2000,
                "f": "json",
            },
        )
        batch = page.get("features", [])
        if not batch:
            break
        feats += batch
        offset += len(batch)
        log.info("SWIFD geometry: %d", offset)
        if len(batch) < 2000 and not page.get("exceededTransferLimit"):
            break
    rows, geoms = [], []
    for f in feats:
        paths = (f.get("geometry") or {}).get("paths") or []
        if not paths:
            continue
        geoms.append(LineString(paths[0]) if len(paths) == 1 else MultiLineString(paths))
        rows.append(f["attributes"])
    g = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32610")
    g["species"] = g["SPECIES"].map(config.SWIFD_SPECIES)
    return g


def _llid_routes() -> gpd.GeoDataFrame:
    """Every LLID route with XY geometry, plus the first and last M-value of each part.

    M-values are kept only to orient each route from mouth to source and to order its parts;
    `network.load_routes` checks that direction against the mouth coordinate encoded in the LLID.
    """
    feats, offset = [], 0
    while True:
        page = sources._get_json(
            f"{config.LLID_ROUTES_URL}/query",
            {
                "where": "1=1",
                "outFields": "LLID,TribTo,Braid,LLID_STREAMNAME,GNIS_STREAMNAME,HUC8code,LineSourceDesc",
                "returnGeometry": "true",
                "returnM": "true",
                "outSR": 32610,
                "maxAllowableOffset": 2,
                "orderByFields": "OBJECTID",
                "resultOffset": offset,
                "resultRecordCount": 2000,
                "f": "json",
            },
        )
        batch = page.get("features", [])
        if not batch:
            break
        feats += batch
        offset += len(batch)
        log.info("LLID routes: %d", offset)
        if len(batch) < 2000 and not page.get("exceededTransferLimit"):
            break
    rows, geoms = [], []
    for f in feats:
        paths = [p for p in ((f.get("geometry") or {}).get("paths") or []) if len(p) >= 2]
        if not paths:
            continue
        xy = [[c[:2] for c in p] for p in paths]
        geoms.append(LineString(xy[0]) if len(xy) == 1 else MultiLineString(xy))
        row = dict(f["attributes"])
        row["m_first"] = [p[0][2] if len(p[0]) > 2 else None for p in paths]
        row["m_last"] = [p[-1][2] if len(p[-1]) > 2 else None for p in paths]
        rows.append(row)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:32610")


def add_routes(snapshot: Path) -> Path:
    """Add the LLID route layer to an existing snapshot, recording its own retrieval time.

    Used once for 20261217T031227Z, whose other files were pulled a day earlier: re-pulling
    everything would have replaced the data the v2 results were computed on.
    """
    g = _llid_routes()
    path = snapshot / "llid_routes.parquet"
    g.to_parquet(path)
    mpath = snapshot / "manifest.json"
    manifest = json.loads(mpath.read_text())
    manifest["files"][path.name] = dict(
        source=config.LLID_ROUTES_URL,
        rows=len(g),
        sha256=_sha256(path),
        retrieved_utc=dt.datetime.now(dt.UTC).isoformat(),
    )
    mpath.write_text(json.dumps(manifest, indent=1))
    log.info("LLID routes: %d written to %s", len(g), path)
    return path


def run() -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out = config.RAW / stamp
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, tuple[pd.DataFrame, str]] = {}

    files["fish_passage_sites"] = (
        sources.arcgis_query(config.FISH_PASSAGE_URL, return_geometry=True),
        config.FISH_PASSAGE_URL,
    )
    (out / "fish_passage_domains.json").write_text(
        json.dumps(sources.arcgis_domains(config.FISH_PASSAGE_URL), indent=1)
    )
    files["swifd"] = (
        sources.arcgis_query(
            config.SWIFD_URL,
            out_fields="OBJECTID,LLID,LLID_STRM_NAME,SPECIES,SPECIESRUN,RUNTIME_DESC,"
            "DISTTYPE_DESC,USETYPE_DESC,WRIA,HUC_8,Length_m",
        ),
        config.SWIFD_URL,
    )
    files["region_wria_shares"] = (geography.region_wria_shares(), config.RECOVERY_REGIONS_URL)
    for name, ds in [
        ("spi_escapement", config.SPI_ESCAPEMENT_ID),
        ("spi_populations", config.SPI_POPULATIONS_ID),
        ("cap_nosa", config.CAP_NOSA_ID),
    ]:
        files[name] = (
            sources.socrata_query(config.SOCRATA_DOMAIN, ds),
            f"https://{config.SOCRATA_DOMAIN}/d/{ds}",
        )

    manifest = {"snapshot": stamp, "retrieved_utc": dt.datetime.now(dt.UTC).isoformat(), "files": {}}
    for name, (df, url) in files.items():
        path = out / f"{name}.parquet"
        df.to_parquet(path)
        manifest["files"][path.name] = dict(source=url, rows=len(df), sha256=_sha256(path))
    geo = _swifd_geometry()
    gpath = out / "swifd_anadromous_geometry.parquet"
    geo.to_parquet(gpath)
    manifest["files"][gpath.name] = dict(source=config.SWIFD_URL, rows=len(geo), sha256=_sha256(gpath))
    dpath = out / "fish_passage_domains.json"
    manifest["files"][dpath.name] = dict(source=config.FISH_PASSAGE_URL, sha256=_sha256(dpath))

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    add_routes(out)
    (config.RAW / "CURRENT").write_text(stamp)
    log.info("Snapshot %s written", stamp)
    return out


def current() -> Path:
    """The snapshot directory later steps read."""
    return config.RAW / (config.RAW / "CURRENT").read_text().strip()
