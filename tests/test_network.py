"""Network dose on small hand-built river trees (docs/network_scope.md, section 6 check 5).

Main stem A runs 0-1000 m from its mouth; tributary B joins A at 500 m and runs 0-800 m.
"""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString

from culvert_salmon import network as N

YEARS = range(2000, 2016)


def _routes():
    return pd.DataFrame(
        {
            "LLID": ["A", "B"],
            "TribTo": [None, "A"],
            "junction_m": [np.nan, 500.0],
        }
    )


def _segs(with_b=True):
    rows = [dict(species="Coho", wria=1, LLID="A", m0=0.0, m1=1000.0, km=1.0)]
    if with_b:
        rows.append(dict(species="Coho", wria=1, LLID="B", m0=0.0, m1=800.0, km=0.8))
    return pd.DataFrame(rows)


def _dose(barriers, segs):
    """barriers: SiteId, LLID, measure, p_before, p_after, correction_year."""
    b = barriers.assign(open_from=np.nan)
    net = N.Network(_routes(), b[["SiteId", "LLID", "measure"]])
    pieces = net.habitat_pieces(segs)
    t, _, _ = N.treatment_table((net, pieces), b, "correction_year", YEARS)
    return t.set_index("year")


def _b(rows):
    return pd.DataFrame(rows, columns=["SiteId", "LLID", "measure", "p_before", "p_after", "correction_year"])


def test_fix_opens_habitat_up_to_next_barrier_only():
    b = _b([("b1", "A", 200.0, 0.0, 1.0, 2005), ("b2", "B", 100.0, 0.0, 0.0, np.nan)])
    t = _dose(b, _segs())
    assert t.loc[2004, "A_km"] == pytest.approx(0.2)
    # A above b1 (0.8) and B below b2 (0.1) open; B above b2 (0.7) stays blocked.
    assert t.loc[2005, "A_km"] == pytest.approx(1.1)
    assert t.loc[2005, "cum_km_fixed"] == pytest.approx(0.9)


def test_partial_barrier_weights_habitat_above_it():
    b = _b([("b1", "A", 200.0, 0.0, 1.0, 2005), ("b2", "B", 100.0, 0.5, 0.5, np.nan)])
    assert _dose(b, _segs()).loc[2005, "A_km"] == pytest.approx(1.1 + 0.35)


def test_fixes_in_series_count_each_km_once():
    b = _b([("b1", "A", 200.0, 0.0, 1.0, 2005), ("b3", "A", 600.0, 0.0, 1.0, 2010)])
    t = _dose(b, _segs(with_b=False))
    assert t.loc[2005, "A_km"] == pytest.approx(0.6)
    assert t.loc[2010, "A_km"] == pytest.approx(1.0)  # summed WDFW-style gains would give 1.2


def test_fix_above_a_barrier_waits_for_the_lower_fix():
    b = _b([("b1", "A", 200.0, 0.0, 1.0, 2010), ("b3", "A", 600.0, 0.0, 1.0, 2005)])
    t = _dose(b, _segs(with_b=False))
    assert t.loc[2005, "A_km"] == pytest.approx(0.2)
    assert t.loc[2010, "A_km"] == pytest.approx(1.0)


def test_tributary_inherits_barrier_below_its_junction():
    net = N.Network(_routes(), pd.DataFrame({"SiteId": ["b1"], "LLID": ["A"], "measure": [200.0]}))
    assert net.down_of_route("B") == 0
    net2 = N.Network(_routes(), pd.DataFrame({"SiteId": ["b9"], "LLID": ["A"], "measure": [700.0]}))
    assert net2.down_of_route("B") is None  # a barrier above the junction does not block B


def test_upstream_union_counts_tributaries_above_the_site_and_overlaps_once():
    segs = pd.concat([_segs(), _segs().assign(species="Chum")])  # same km mapped for two species
    sites = pd.DataFrame({"SiteId": ["x", "y"], "LLID": ["A", "A"], "measure": [200.0, 700.0]})
    up = N.upstream_union_km(_routes(), segs, sites)
    assert up["x"] == pytest.approx(0.8 + 0.8)
    assert up["y"] == pytest.approx(0.3)


def test_orient_reverses_parts_by_m():
    g = MultiLineString([[(10, 0), (20, 0)], [(0, 0), (10, 0)]])
    ln = N._orient(g, [10.0, 0.0], [20.0, 10.0])
    assert list(ln.coords) == [(0, 0), (10, 0), (20, 0)]
    rev = N._orient(LineString([(0, 0), (5, 0)]), [5.0], [0.0])
    assert list(rev.coords) == [(5, 0), (0, 0)]


def test_decode_llid():
    assert N.decode_llid("1225128478056") == (-122.5128, 47.8056)


def test_snap_tolerance_stops_at_first_bin_below_half():
    ag = pd.DataFrame({"n": [50, 40, 30, 20], "agreement": [0.9, 0.7, 0.4, 0.8], "bin_hi": [5, 10, 15, 20]})
    assert N.snap_tolerance(ag) == 10


def test_cycle_cut_removes_longest_route_link():
    r = pd.DataFrame({"LLID": ["P", "Q", "R"], "TribTo": ["Q", "P", "P"], "length_m": [900.0, 100.0, 50.0]})
    assert N.cycle_cuts(r) == {"P"}
