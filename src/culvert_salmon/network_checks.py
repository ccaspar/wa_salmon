"""Validation of the network dose before any outcome is estimated (docs/network_scope.md, section 6).

Writes to reports/tables/:
    network_validation.json     route, placement, gain-reproduction, bounds, stranding, Elwha checks
    network_snap_agreement.csv  name agreement by snap distance (sets the D22 tolerance)
    network_gain_check.csv      WDFW recorded gain vs network upstream km, per corrected site
    network_onset_shift.csv     treatment onset per stock under the v2 and network doses
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from culvert_salmon import config, network

log = logging.getLogger(__name__)
ELWHA_WRIA = 18


def _q(s: pd.Series) -> dict:
    s = s.dropna()
    return {f"p{q}": round(float(s.quantile(q / 100)), 2) for q in (50, 90, 99)} | {"n": int(len(s))}


def run(inp: dict, p_net: pd.DataFrame, p_v2: pd.DataFrame) -> dict:
    net = inp["net"]
    routes, segs, placed, cands = net["routes"], net["segs"], net["placed"], net["cands"]
    out: dict = {}

    # 1. Routes: orientation and junctions.
    closer = (routes["start_to_mouth_m"] <= routes["end_to_mouth_m"]).mean()
    out["routes"] = dict(
        n=len(routes),
        oriented_by=routes["oriented_by"].value_counts().to_dict(),
        start_nearer_llid_mouth_than_end=round(float(closer), 4),
        start_to_mouth_m=_q(routes["start_to_mouth_m"]),
        with_parent_route=int(routes["junction_m"].notna().sum()),
        parent_cycles_cut=int(routes["cycle_cut"].sum()),
        junction_dist_m=_q(routes["junction_dist_m"]),
        junction_within_1m=round(float((routes["junction_dist_m"] <= 1).mean()), 4),
        # Orientation check that does not rely on LLID coordinates (which sit ~95 m off, as
        # NAD27-era points would): the oriented start of a tributary should touch its parent.
        start_within_5m_of_parent=round(float((routes["junction_dist_m"].dropna() <= 5).mean()), 4),
        no_parent_route_tribto=routes.loc[routes["junction_m"].isna(), "TribTo"]
        .fillna("none")
        .value_counts()
        .head(3)
        .to_dict(),
    )

    # 2. SWIFD habitat on routes.
    swifd_km = inp["geo"].geometry.length.sum() / 1000
    out["habitat"] = dict(
        swifd_segments=int(len(inp["geo"])),
        placed_segments=int(len(segs)),
        placed_km_share=round(float(segs["km"].sum() / swifd_km), 4),
        segment_offset_from_route_m=_q(segs["offset_m"]),
        pieces=int(len(net["pieces"])),
    )

    # 3. Barrier placement (D22).
    net["agreement"].to_csv(config.TABLES / "network_snap_agreement.csv", index=False)
    pl = cands[["SiteId", "status_group"]].merge(placed, on="SiteId", how="left")
    out["placement"] = dict(
        tolerance_m=net["tol"],
        tolerance_rule_m=net["tol_rule"],
        by_status={
            g: dict(
                n=int(len(d)),
                placed=int(d["LLID"].notna().sum()),
                share=round(float(d["LLID"].notna().mean()), 3),
            )
            for g, d in pl.groupby("status_group")
        },
        name_match_share_of_placed=round(float(placed["name_match"].mean()), 3),
        plug_in_passability={k: round(v, 3) for k, v in net["plug"].items()},
    )

    # 4. Reproduce WDFW's recorded gains (habitat above a site, ignoring other barriers).
    corr = cands[cands["status_group"].eq("corrected")][
        ["SiteId", "habitat_gain_km", "BarrierCorrectionTypeLabel"]
    ]
    cp = corr.merge(placed, on="SiteId")
    cp["upstream_km"] = cp["SiteId"].map(network.upstream_union_km(routes, segs, cp))
    cp.to_csv(config.TABLES / "network_gain_check.csv", index=False)
    obs = cp.dropna(subset=["habitat_gain_km"])
    rho = spearmanr(obs["habitat_gain_km"], obs["upstream_km"]).statistic if len(obs) > 2 else np.nan
    pos = obs[obs["upstream_km"] > 0]
    out["gain_reproduction"] = dict(
        n_sites_with_recorded_gain=int(len(obs)),
        spearman=round(float(rho), 3),
        share_network_zero=round(float((obs["upstream_km"] == 0).mean()), 3),
        median_ratio_network_over_wdfw_where_positive=round(
            float((pos["upstream_km"] / pos["habitat_gain_km"].replace(0, np.nan)).median()), 3
        ),
        median_wdfw_km=round(float(obs["habitat_gain_km"].median()), 3),
        median_network_km=round(float(obs["upstream_km"].median()), 3),
        corrected_placed_with_no_anadromous_habitat_upstream=round(float((cp["upstream_km"] == 0).mean()), 3),
    )

    # 5. Bounds: no stock-year can exceed 100% of mapped habitat under the network dose.
    out["bounds"] = {
        k: dict(
            max_dose_share=round(float(p["dose_share"].max()), 3),
            stocks_over_100pct=int(p.loc[p["dose_share"] > 1, "stock_id"].nunique()),
        )
        for k, p in [("network", p_net), ("v2", p_v2)]
    }

    # 6. Stranded fixes: share of fish reaching the site from the sea in the last year.
    b = network.passability_inputs(cands, net["plug"])
    _, chain, parent = network.treatment_table(
        (net["network"], net["pieces"]), b, inp["correction_year_col"], inp["years"]
    )
    nb = net["network"].barriers
    path = np.array([1.0 if p == -1 else chain[p, -1] for p in parent])
    is_corr = nb["SiteId"].isin(set(corr["SiteId"])).to_numpy()
    with_hab = nb["SiteId"].map(cp.set_index("SiteId")["upstream_km"]).fillna(0).to_numpy() > 0
    sel = is_corr & with_hab
    out["stranding"] = dict(
        corrected_placed_with_habitat_upstream=int(sel.sum()),
        path_fully_open=round(float((path[sel] >= 0.999).mean()), 3),
        path_partly_open=round(float(((path[sel] > 0.01) & (path[sel] < 0.999)).mean()), 3),
        path_blocked=round(float((path[sel] <= 0.01).mean()), 3),
        median_path_passability=round(float(np.median(path[sel])), 3) if sel.any() else None,
    )

    # 7. Elwha dam removals (2012, 2014): accessible km in WRIA 18.
    t, _, _ = network.treatment_table(
        (net["network"], net["pieces"]), b, inp["correction_year_col"], inp["years"]
    )
    el = t[(t["wria"] == ELWHA_WRIA) & t["year"].between(2010, 2015)]
    out["elwha_wria18_accessible_km"] = {
        sp: {int(y): round(float(v), 1) for y, v in zip(d["year"], d["A_km"], strict=True)}
        for sp, d in el.groupby("species")
    }

    # 8. Onset per stock under each dose.
    on = (
        p_v2.drop_duplicates("stock_id")[["stock_id", "species", "first_treat"]]
        .rename(columns={"first_treat": "first_treat_v2"})
        .merge(
            p_net.drop_duplicates("stock_id")[["stock_id", "first_treat"]].rename(
                columns={"first_treat": "first_treat_network"}
            ),
            on="stock_id",
            how="outer",
        )
    )
    on.to_csv(config.TABLES / "network_onset_shift.csv", index=False)
    both = on[(on["first_treat_v2"] > 0) & (on["first_treat_network"] > 0)]
    out["onset"] = dict(
        treated_v2=int((on["first_treat_v2"] > 0).sum()),
        treated_network=int((on["first_treat_network"] > 0).sum()),
        treated_both=int(len(both)),
        only_v2=int(((on["first_treat_v2"] > 0) & ~(on["first_treat_network"] > 0)).sum()),
        only_network=int((~(on["first_treat_v2"] > 0) & (on["first_treat_network"] > 0)).sum()),
        median_shift_years_network_minus_v2=float(
            (both["first_treat_network"] - both["first_treat_v2"]).median()
        )
        if len(both)
        else None,
        share_later_under_network=round(
            float((both["first_treat_network"] > both["first_treat_v2"]).mean()), 3
        )
        if len(both)
        else None,
    )
    (config.TABLES / "network_validation.json").write_text(json.dumps(out, indent=1, default=str))
    log.info("Network validation: %s", json.dumps(out["gain_reproduction"]))
    return out
