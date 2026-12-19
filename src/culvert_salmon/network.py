"""River-network dose (v3): habitat km that fish can reach from the sea, year by year.

WDFW measures a correction's habitat gain up to natural limits, *including* above barriers still
in place (manual §10.2-10.3; D8). Summing those gains double-counts fixes in series and credits
fixes stranded below a barrier still in place. This module routes habitat along WDFW's LLID
stream network instead (docs/network_scope.md; decisions D21-D27):

    A(s, w, t) = sum over SWIFD habitat pieces of species s in WRIA w of
                 km x product of the passabilities of every barrier between the piece and the sea
    cum_km(s, w, t) = A(s, w, t) - A(s, w, BASELINE_YEAR)

How it works:
1. Each LLID route becomes one line oriented mouth -> source (`load_routes`). A route's parent is
   the stream it flows into (`TribTo`), and its junction is where its mouth meets the parent.
2. SWIFD segments carry their LLID, so they sit on routes as measure intervals (`place_segments`).
   FPDSI barriers have no LLID and are snapped (`place_barriers`, D22).
3. Every barrier and habitat piece gets its *nearest barrier downstream*. Following those links
   gives each one's path to the sea, so passability products are computed once per barrier
   (`chain_passability`) and shared by everything above it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiLineString, Point

from culvert_salmon import clean
from culvert_salmon.crosswalk import _usable, proper_name

log = logging.getLogger(__name__)

BASELINE_YEAR = clean.MIN_YEAR - 1  # corrections are parsed from MIN_YEAR on, as in the v2 dose
SNAP_BINS = [0, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300]  # metres (D22)
SNAP_MIN_AGREEMENT = 0.5  # D22: snap only where the nearest route is more often right than wrong


# ---------------------------------------------------------------- routes


def decode_llid(llid: str) -> tuple[float, float]:
    """LLID = longitude and latitude of the stream mouth, 4 decimals each: '1225128478056' ->
    (-122.5128, 47.8056)."""
    s = str(llid).zfill(13)
    return -float(s[:7]) / 1e4, float(s[7:]) / 1e4


def _orient(geom, m_first, m_last) -> LineString:
    """One mouth->source LineString: parts ordered by M and each part reversed if M decreases.
    Gaps between parts are bridged by a straight step (measured, so they barely move measures)."""
    parts = [geom] if isinstance(geom, LineString) else list(geom.geoms)
    mf = list(m_first) if m_first is not None else [None] * len(parts)
    ml = list(m_last) if m_last is not None else [None] * len(parts)
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in mf + ml):
        return None
    order = np.argsort([min(a, b) for a, b in zip(mf, ml, strict=True)])
    coords = []
    for i in order:
        c = list(parts[i].coords)
        if mf[i] > ml[i]:
            c = c[::-1]
        coords.extend(c if not coords or c[0] != coords[-1] else c[1:])
    return LineString(coords) if len(coords) >= 2 else None


def load_routes(raw: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Oriented routes with parent, junction measure on the parent, and QA distances."""
    r = raw.copy()
    r["LLID"] = r["LLID"].astype(str).str.strip()
    r["TribTo"] = r["TribTo"].where(r["TribTo"].notna(), None)
    r["TribTo"] = r["TribTo"].map(lambda v: str(v).strip() if v else None)
    # A few LLIDs are split over several features: merge them into one geometry first.
    if r["LLID"].duplicated().any():
        agg = r.groupby("LLID").agg(
            TribTo=("TribTo", "first"),
            Braid=("Braid", "first"),
            name=("LLID_STREAMNAME", "first"),
            gnis=("GNIS_STREAMNAME", "first"),
            m_first=("m_first", lambda s: [v for x in s for v in x]),
            m_last=("m_last", lambda s: [v for x in s for v in x]),
            geometry=("geometry", lambda s: MultiLineString([p for g in s for p in _parts(g)])),
        )
        r = gpd.GeoDataFrame(agg.reset_index(), geometry="geometry", crs=raw.crs)
    else:
        r = r.rename(columns={"LLID_STREAMNAME": "name", "GNIS_STREAMNAME": "gnis"})
    r["line"] = [_orient(g, a, b) for g, a, b in zip(r.geometry, r["m_first"], r["m_last"], strict=True)]
    # Check direction against the mouth encoded in the LLID; fall back to it where M is missing.
    mouth = gpd.GeoSeries(
        gpd.points_from_xy(*zip(*r["LLID"].map(decode_llid), strict=True)), crs=4326
    ).to_crs(r.crs)
    r["mouth_pt"] = mouth.values
    fallback = r["line"].isna()
    r.loc[fallback, "line"] = [
        _orient_by_mouth(g, m) for g, m in zip(r.geometry[fallback], r["mouth_pt"][fallback], strict=True)
    ]
    r["start_to_mouth_m"] = [
        ln.distance(m) if ln is not None else np.nan
        for ln, m in zip(
            [Point(ln.coords[0]) if ln is not None else None for ln in r["line"]], r["mouth_pt"], strict=True
        )
    ]
    r["end_to_mouth_m"] = [
        Point(ln.coords[-1]).distance(m) if ln is not None else np.nan
        for ln, m in zip(r["line"], r["mouth_pt"], strict=True)
    ]
    r["oriented_by"] = np.where(fallback, "mouth", "M")
    r = r[r["line"].notna()].copy()
    r = gpd.GeoDataFrame(r.drop(columns="geometry"), geometry="line", crs=raw.crs)
    r["length_m"] = r.geometry.length
    # D21: a few routes name each other as parent. In each cycle the longest route, the likelier
    # mainstem, loses its parent link and is treated as open to the sea.
    r["cycle_cut"] = r["LLID"].isin(cycle_cuts(r))
    r.loc[r["cycle_cut"], "TribTo"] = None
    # Junction: where a route's mouth meets its parent.
    idx = r.set_index("LLID")
    has_parent = r["TribTo"].isin(idx.index)
    starts = gpd.GeoSeries([Point(ln.coords[0]) for ln in r.geometry], crs=r.crs, index=r.index)
    parents = idx.geometry.reindex(r.loc[has_parent, "TribTo"]).values
    r["junction_m"] = np.nan
    r["junction_dist_m"] = np.nan
    r.loc[has_parent, "junction_m"] = [p.project(s) for p, s in zip(parents, starts[has_parent], strict=True)]
    r.loc[has_parent, "junction_dist_m"] = [
        p.distance(s) for p, s in zip(parents, starts[has_parent], strict=True)
    ]
    return r.drop(columns=["mouth_pt", "m_first", "m_last"]).reset_index(drop=True)


def cycle_cuts(routes: pd.DataFrame) -> set[str]:
    """The longest route in every cycle of TribTo links."""
    par = dict(zip(routes["LLID"], routes["TribTo"], strict=True))
    length = dict(zip(routes["LLID"], routes["length_m"], strict=True))
    state: dict[str, int] = {}  # 1 = on the current walk, 2 = finished
    cuts = set()
    for start in par:
        walk, cur = [], start
        while cur in par and state.get(cur, 0) == 0:
            state[cur] = 1
            walk.append(cur)
            cur = par[cur]
        if cur in par and state.get(cur) == 1:  # walked back into this walk: a cycle
            cyc = walk[walk.index(cur) :]
            cuts.add(max(cyc, key=lambda x: length[x]))
        for x in walk:
            state[x] = 2
    return cuts


def _parts(g):
    return [g] if isinstance(g, LineString) else list(g.geoms)


def _orient_by_mouth(geom, mouth: Point) -> LineString | None:
    parts = _parts(geom)
    if len(parts) > 1:
        from shapely.ops import linemerge

        merged = linemerge(parts)
        if not isinstance(merged, LineString):
            return None
        parts = [merged]
    ln = parts[0]
    a, b = Point(ln.coords[0]), Point(ln.coords[-1])
    return ln if a.distance(mouth) <= b.distance(mouth) else LineString(list(ln.coords)[::-1])


# ---------------------------------------------------------------- placing things on routes


def place_segments(swifd_geo: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> pd.DataFrame:
    """SWIFD segments as measure intervals on their own LLID route."""
    g = swifd_geo.copy()
    g["LLID"] = g["LLID"].astype(str).str.strip()
    lines = routes.set_index("LLID").geometry
    on = g["LLID"].isin(lines.index)
    g = g[on].copy()
    rl = lines.reindex(g["LLID"]).values
    first = [Point(_parts(x)[0].coords[0]) for x in g.geometry]
    last = [Point(_parts(x)[-1].coords[-1]) for x in g.geometry]
    m_a = np.array([ln.project(p) for ln, p in zip(rl, first, strict=True)])
    m_b = np.array([ln.project(p) for ln, p in zip(rl, last, strict=True)])
    off = np.array([ln.distance(x.centroid) for ln, x in zip(rl, g.geometry, strict=True)])
    out = pd.DataFrame(
        {
            "OBJECTID": g["OBJECTID"].to_numpy(),
            "species": g["species"].to_numpy(),
            "wria": pd.to_numeric(g["WRIA"], errors="coerce").astype("Int64").to_numpy(),
            "LLID": g["LLID"].to_numpy(),
            "m0": np.minimum(m_a, m_b),
            "m1": np.maximum(m_a, m_b),
            "km": g.geometry.length.to_numpy() / 1000,
            "offset_m": off,
        }
    )
    log.info(
        "SWIFD segments placed: %d of %d (%.1f%% of km)",
        len(out),
        len(swifd_geo),
        100 * out["km"].sum() / (swifd_geo.geometry.length.sum() / 1000),
    )
    return out


def snap_agreement(points: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Name agreement between FPDSI StreamName and the nearest route, by distance bin (D22).

    Only sites whose FPDSI name is a usable proper name are scored."""
    j = gpd.sjoin_nearest(
        points[["SiteId", "StreamName", "geometry"]],
        routes[["LLID", "name", "gnis", "line"]],
        distance_col="dist",
        max_distance=SNAP_BINS[-1],
    ).drop_duplicates("SiteId")
    j["fp"] = j["StreamName"].map(proper_name)
    j = j[j["fp"].map(_usable)]
    j["match"] = [_name_match(a, b, c) for a, b, c in zip(j["fp"], j["name"], j["gnis"], strict=True)]
    j["bin"] = pd.cut(j["dist"], SNAP_BINS, include_lowest=True)
    return (
        j.groupby("bin", observed=False)
        .agg(n=("match", "size"), agreement=("match", "mean"))
        .reset_index()
        .assign(bin_hi=SNAP_BINS[1:])
    )


def snap_tolerance(agreement: pd.DataFrame) -> float:
    """D22: the upper edge of the last distance bin, counting out from 0, in which the nearest
    route carries the site's own stream name at least SNAP_MIN_AGREEMENT of the time."""
    tol = 0.0
    for _, r in agreement.iterrows():
        if r["n"] == 0 or r["agreement"] < SNAP_MIN_AGREEMENT:
            break
        tol = float(r["bin_hi"])
    return tol


def _name_match(fp: str, name, gnis) -> bool:
    return any(isinstance(x, str) and proper_name(x) == fp for x in (name, gnis))


def place_barriers(points: gpd.GeoDataFrame, routes: gpd.GeoDataFrame, tol_m: float) -> pd.DataFrame:
    """Snap sites to a route within `tol_m`: a route carrying the site's stream name wins over a
    nearer one that does not (D22). Returns SiteId, LLID, measure, dist, name_match."""
    cand = gpd.sjoin(
        points[["SiteId", "StreamName", "geometry"]],
        routes[["LLID", "name", "gnis", "line"]],
        predicate="dwithin",
        distance=tol_m,
    )
    if cand.empty:
        return pd.DataFrame(columns=["SiteId", "LLID", "measure", "dist", "name_match"])
    lines = routes.geometry.to_numpy()
    cand["dist"] = [lines[i].distance(p) for i, p in zip(cand["index_right"], cand.geometry, strict=True)]
    fp = cand["StreamName"].map(proper_name)
    cand["name_match"] = [
        _usable(f) and _name_match(f, a, b) for f, a, b in zip(fp, cand["name"], cand["gnis"], strict=True)
    ]
    cand = cand.sort_values(["SiteId", "name_match", "dist"], ascending=[True, False, True])
    best = cand.drop_duplicates("SiteId").copy()
    best["measure"] = [lines[i].project(p) for i, p in zip(best["index_right"], best.geometry, strict=True)]
    return best[["SiteId", "LLID", "measure", "dist", "name_match"]].reset_index(drop=True)


# ---------------------------------------------------------------- network topology


@dataclass
class Network:
    """Barriers on routes, and each one's nearest barrier downstream."""

    routes: pd.DataFrame
    barriers: pd.DataFrame  # SiteId, LLID, measure (+ passability inputs)
    by_route: dict = field(default_factory=dict)  # LLID -> (sorted measures, barrier positions)
    parent: dict = field(default_factory=dict)  # LLID -> TribTo (only if TribTo is a route)
    junction: dict = field(default_factory=dict)
    _down_route: dict = field(default_factory=dict)

    def __post_init__(self):
        r = self.routes
        ok = r["TribTo"].isin(set(r["LLID"]))
        self.parent = dict(zip(r.loc[ok, "LLID"], r.loc[ok, "TribTo"], strict=True))
        self.junction = dict(zip(r.loc[ok, "LLID"], r.loc[ok, "junction_m"], strict=True))
        b = self.barriers.reset_index(drop=True)
        self.barriers = b
        for llid, d in b.groupby("LLID"):
            d = d.sort_values(["measure", "SiteId"])
            self.by_route[llid] = (d["measure"].to_numpy(), d.index.to_numpy())

    def last_at_or_below(self, llid: str, m: float) -> int | None:
        """Position of the barrier on `llid` nearest below measure m (inclusive), or None."""
        if llid not in self.by_route:
            return None
        ms, pos = self.by_route[llid]
        i = np.searchsorted(ms, m, side="right") - 1
        return int(pos[i]) if i >= 0 else None

    def down_of_route(self, llid: str) -> int | None:
        """Nearest barrier below the mouth of `llid`, following parents to the sea."""
        path, cur, seen, ans = [], llid, set(), None
        while True:
            if cur in self._down_route:
                ans = self._down_route[cur]
                break
            path.append(cur)
            seen.add(cur)
            p = self.parent.get(cur)
            if p is None or p in seen:
                ans = None
                break
            b = self.last_at_or_below(p, self.junction[cur])
            if b is not None:
                ans = b
                break
            cur = p
        for x in path:
            self._down_route[x] = ans
        return ans

    def barrier_parents(self) -> np.ndarray:
        """For each barrier, its nearest barrier downstream (-1 = none: open path to the sea)."""
        out = np.full(len(self.barriers), -1, dtype=int)
        for llid, (_, pos) in self.by_route.items():
            below = self.down_of_route(llid)
            for k, p in enumerate(pos):  # pos is sorted by measure along the route
                out[p] = pos[k - 1] if k > 0 else (-1 if below is None else below)
        return out

    def habitat_pieces(self, segs: pd.DataFrame) -> pd.DataFrame:
        """Split segments at barriers; each piece gets its nearest downstream barrier."""
        rows = []
        for s in segs.itertuples(index=False):
            ms, pos = self.by_route.get(s.LLID, (np.array([]), np.array([], dtype=int)))
            span = s.m1 - s.m0
            inside = ms[(ms > s.m0) & (ms < s.m1)] if len(ms) else ms
            cuts = [s.m0, *inside.tolist(), s.m1]
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                frac = (b - a) / span if span > 0 else 1.0
                d = self.last_at_or_below(s.LLID, a)
                if d is None:
                    d = self.down_of_route(s.LLID)
                rows.append((s.species, s.wria, s.LLID, a, b, s.km * frac, -1 if d is None else d))
                if span <= 0:
                    break
        return pd.DataFrame(rows, columns=["species", "wria", "LLID", "m0", "m1", "km", "down"])


def chain_passability(parent: np.ndarray, pass_by_year: np.ndarray) -> np.ndarray:
    """Product of passabilities from each barrier down to the sea, per year.

    pass_by_year: (n_barriers, n_years). Returns the same shape: row b is the share of fish
    reaching the habitat just above barrier b in each year."""
    n = len(parent)
    out = np.full_like(pass_by_year, np.nan)
    done = np.zeros(n, dtype=bool)
    for b in range(n):
        path, cur = [], b
        while cur != -1 and not done[cur]:
            path.append(cur)
            cur = parent[cur]
            if len(path) > n:  # a cycle in the data; break it as if open to the sea
                cur = -1
        acc = np.ones(pass_by_year.shape[1]) if cur == -1 else out[cur]
        for x in reversed(path):
            acc = acc * pass_by_year[x]
            out[x] = acc
            done[x] = True
    return out


# ---------------------------------------------------------------- the dose


def passability_by_year(b: pd.DataFrame, years: np.ndarray, year_col: str) -> np.ndarray:
    """(n_barriers, n_years) passability. Columns used: p_before, p_after, open_from, year_col.

    A barrier passes p_before until its correction year and p_after from then on. Before
    `open_from` (robustness: survey year) it is treated as absent (passability 1)."""
    cy = b[year_col].astype("float").fillna(np.inf).to_numpy()[:, None]
    p = np.where(years[None, :] < cy, b["p_before"].to_numpy()[:, None], b["p_after"].to_numpy()[:, None])
    of = b["open_from"].astype("float").fillna(-np.inf).to_numpy()[:, None]
    return np.where(years[None, :] < of, 1.0, p)


def accessible_km(pieces: pd.DataFrame, chain: np.ndarray, years: np.ndarray) -> pd.DataFrame:
    """A(species, wria, year): km reachable from the sea, passability-weighted."""
    g = pieces.groupby(["species", "wria", "down"], as_index=False)["km"].sum()
    ones = np.ones(len(years))
    weight = np.vstack([ones if d == -1 else chain[d] for d in g["down"]])
    a = weight * g["km"].to_numpy()[:, None]
    df = pd.DataFrame(a, columns=years)
    df[["species", "wria"]] = g[["species", "wria"]].to_numpy()
    out = df.groupby(["species", "wria"]).sum().stack().rename("A_km").reset_index()
    return out.rename(columns={"level_2": "year"})


def upstream_union_km(routes: pd.DataFrame, segs: pd.DataFrame, sites: pd.DataFrame) -> pd.Series:
    """Anadromous habitat km above each site *ignoring* other barriers: what WDFW surveys (D8).

    Habitat is the union over species of SWIFD intervals on each route (each km counted once).
    Used only to validate placement and routing against WDFW's recorded gains (check 1)."""
    iv = {}
    for llid, d in segs.groupby("LLID"):
        d = d.sort_values("m0")
        merged = []
        for a, b in zip(d["m0"], d["m1"], strict=True):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        iv[llid] = np.array(merged)
    own = {k: float((v[:, 1] - v[:, 0]).sum()) / 1000 for k, v in iv.items()}
    r = routes[["LLID", "TribTo", "junction_m"]]
    llids = set(r["LLID"])
    kids = r[r["TribTo"].isin(llids)].groupby("TribTo")
    children = {p: list(zip(d["LLID"], d["junction_m"], strict=True)) for p, d in kids}
    # Subtree totals, bottom-up (iterative post-order).
    total: dict[str, float] = {}
    for root in r["LLID"]:
        if root in total:
            continue
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node in total:
                continue
            ch = [c for c, _ in children.get(node, [])]
            if expanded:
                total[node] = own.get(node, 0.0) + sum(total.get(c, 0.0) for c in ch)
            else:
                stack.append((node, True))
                stack.extend((c, False) for c in ch if c not in total)
    out = {}
    for s in sites.itertuples(index=False):
        v = iv.get(s.LLID)
        k = 0.0
        if v is not None:
            k += float(np.clip(v[:, 1] - np.maximum(v[:, 0], s.measure), 0, None).sum()) / 1000
        k += sum(total.get(c, 0.0) for c, jm in children.get(s.LLID, []) if jm > s.measure)
        out[s.SiteId] = k
    return pd.Series(out, name="upstream_km")


# ---------------------------------------------------------------- inputs from FPDSI


def feature_class(feature_type: pd.Series) -> pd.Series:
    """'dam' if any part is a dam, else 'culvert' if any part is a culvert, else 'other'."""
    ft = feature_type.fillna("")
    return pd.Series(
        np.select([ft.str.contains("Dam"), ft.str.contains("Culvert")], ["dam", "culvert"], "other"),
        index=feature_type.index,
    )


def candidate_sites(barriers: pd.DataFrame) -> pd.DataFrame:
    """Human-made sites that could block in some year: corrected, open barriers, and (for a
    robustness row) sites of unknown status. Natural barriers are excluded: SWIFD habitat
    already ends at natural limits and they cannot be corrected (D23)."""
    b = barriers.copy()
    natural = b["FeatureType"].fillna("").str.contains("Natural Barrier")
    status = b["FishPassageBarrierStatusLabel"].fillna("missing")
    b["status_group"] = np.select(
        [b["is_corrected"], status.eq("Yes"), status.isin(["Unknown", "NA", "missing"])],
        ["corrected", "open", "unknown"],
        "passable",
    )
    b = b[~natural & b["status_group"].ne("passable")].copy()
    b["fclass"] = feature_class(b["FeatureType"])
    b["pct"] = pd.to_numeric(b["PercentFishPassableLabel"], errors="coerce") / 100
    return b


def plug_in_passability(cands: pd.DataFrame) -> dict[str, float]:
    """D24: mean recorded passability of open human-made barriers, by feature class. Used where
    passability is not recorded, including every corrected site before its correction."""
    known = cands[(cands["status_group"] == "open") & cands["pct"].notna()]
    return known.groupby("fclass")["pct"].mean().to_dict()


def passability_inputs(
    cands: pd.DataFrame,
    plug: dict,
    passability: str = "weighted",
    unknown_status: str = "passable",
    open_from: str = "always",
) -> pd.DataFrame:
    """p_before / p_after / open_from for each candidate site (D24-D26)."""
    b = cands.copy()
    plug_v = b["fclass"].map(plug)
    rec = b["pct"].fillna(plug_v)
    if unknown_status == "passable":
        b = b[b["status_group"] != "unknown"].copy()
        rec, plug_v = rec.loc[b.index], plug_v.loc[b.index]
    is_c = b["status_group"].eq("corrected")
    still = b["FishPassageBarrierStatusLabel"].eq("Yes")
    b["p_before"] = np.where(is_c, plug_v, rec)
    b["p_after"] = np.where(is_c, np.where(still, rec, 1.0), rec)
    if passability == "binary":
        b["p_before"] = 0.0
        b["p_after"] = np.where(is_c & ~still, 1.0, 0.0)
    b["open_from"] = np.nan
    if open_from == "survey":
        yr = pd.to_datetime(b["SurveyDate"], errors="coerce", format="mixed").dt.year
        b["open_from"] = np.where(is_c, np.nan, yr)
    return b


def treatment_table(
    pieces_net: tuple[Network, pd.DataFrame],
    b: pd.DataFrame,
    year_col: str,
    years: range,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """cum_km_fixed per species x WRIA x year from the routed network."""
    net, pieces = pieces_net
    pos = net.barriers.set_index("SiteId")
    bb = b.set_index("SiteId").reindex(pos.index)
    ys = np.arange(BASELINE_YEAR, max(years) + 1)
    pby = passability_by_year(bb.reset_index(), ys, year_col)
    pby = np.where(np.isnan(pby), 1.0, pby)  # sites not in this variant pass freely
    parent = net.barrier_parents()
    chain = chain_passability(parent, pby)
    a = accessible_km(pieces, chain, ys)
    base = a[a["year"] == BASELINE_YEAR].set_index(["species", "wria"])["A_km"]
    a["cum_km_fixed"] = a["A_km"] - a.set_index(["species", "wria"]).index.map(base).to_numpy()
    a = a[a["year"].isin(list(years))]
    return a[["species", "wria", "year", "A_km", "cum_km_fixed"]], chain, parent
