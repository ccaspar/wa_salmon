"""Link SPI salmon stocks to the watersheds (WRIAs) where they spawn.

Decision D4 (docs/decisions.md). The evidence is WDFW's own written description of each stock's
spawning distribution (SPI Populations, `stock_spawning_distribution`), e.g.

    "Most spawning takes place in the mainstem Naselle and the North and South Fork Naselle
     rivers. Some spawning also occurs in Alder and Brock creeks."

For each stock we find which of that species' mapped streams (SWIFD) are named in the text,
restricted to watersheds inside the stock's official salmon recovery region (D5). A stream name
can recur across watersheds ("Alder Creek"), so we anchor on the watershed(s) where the most
distinct named streams agree; see build_crosswalk for the exact rule. LLIDs (SWIFD physical
river IDs) tell one river that crosses into a neighbouring watershed from two rivers that share
a name. A tie between anchors that share no river is reported as
ambiguous, not guessed. WRIA weights are each WRIA's share of the matched mapped length.
Every link is written out with the names that produced it.

Nothing is typed in by hand: overrides in data/manual/ are applied only if a person adds them,
and each must cite its evidence.
"""

from __future__ import annotations

import re

import pandas as pd

from culvert_salmon import config

# Words dropped from SWIFD stream names to get the proper name that text would use.
_SUFFIX = r"\b(creek|cr|river|r|slough|sl|fork|fk|branch|channel|tributary|trib|outlet|inlet)\b"
_PREFIX = r"\b(north|south|east|west|middle|mf|nf|sf|ef|wf|n|s|e|w)\b"
# Proper names that are also generic geography words; a capitalized match on these is far more
# often "Lake Washington" or "Hood Canal" than a stream of that name.
_GENERIC = {
    "lake",
    "bay",
    "sound",
    "harbor",
    "canal",
    "inlet",
    "spring",
    "springs",
    "unnamed",
    "unknown",
    "trib",
    "tributary",
    "mainstem",
    "upper",
    "lower",
    "big",
    "little",
}
# Mainstem rivers excluded from matching: FPDSI holds 33 sites on the Columbia/Snake mainstems,
# 1 of them corrected, so they carry no barrier exposure while their length would dominate weights.
_MAINSTEMS = {"columbia", "snake"}
# Case-insensitive: WDFW writes both "Naselle River" and "Alder and Brock creeks".
_STREAM_NOUN = r"(?i:creeks?|rivers?|sloughs?|forks?|tributar\w*|drainages?|systems?|basins?|watersheds?)"


def _cap(name: str) -> str:
    return " ".join(w.capitalize() for w in name.split())


def proper_name(stream_name: str) -> str:
    """'North Fork Naselle River' -> 'naselle'; 'Alder Cr' -> 'alder'."""
    s = re.sub(r"[^a-z ]", " ", str(stream_name).lower())
    s = re.sub(_SUFFIX, " ", s)
    s = re.sub(_PREFIX, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _usable(name: str) -> bool:
    return bool(name) and name not in _GENERIC and name not in _MAINSTEMS


# Text that names streams WITHOUT them being spawning streams (D4b).
# (a) Exclusions: from the trigger to the end of the sentence ("excluding the upper Cascade
#     River", "up to, but not including McAllister Creek"), and whole sentences that declare
#     streams outside the stock ("Only coho spawning in Chambers Creek ... are not included").
_EXCL_CLAUSE = r"\b(excluding|except|not including)\b[^.;]*"
_EXCL_SENTENCE = r"[^.]*\b((is|are) not included|not part of|(is|are) excluded)\b[^.]*"
# (b) Reach endpoints: a stream used only to say where spawning starts or stops ("downstream
#     from the Sauk River", "from the Sauk River upstream to Newhalem").
_BOUNDARY = [
    r"\b(?:downstream|upstream)\s+(?:from|of)\s+(?:the\s+)?(?:mouth\s+of\s+(?:the\s+)?)?{n}\b",
    r"\b(?:below|above)\s+(?:the\s+)?(?:mouth\s+of\s+(?:the\s+)?)?{n}\b",
    r"\bfrom\s+(?:the\s+)?{n}\b(?=[^.]{{0,40}}?\b(?:upstream|downstream)\b)",
    r"\b(?:upstream|downstream)\s+to\s+(?:the\s+)?{n}\b",
    r"\bconfluence\s+(?:with|of)\s+(?:the\s+)?{n}\b",
    r"\bbetween\s+(?:the\s+)?(?:mouths?\s+of\s+(?:the\s+)?)?{n}\b",
    r"(?<=\bbetween\b)([^.]{{0,60}}?\band\s+(?:the\s+)?){n}\b",
]
REACH_LIMIT = r"(?i)\b(downstream|upstream|below|above|confluence|between|excluding|except|not includ)"


def strip_exclusions(text: str) -> str:
    text = re.sub(_EXCL_SENTENCE, " ", text, flags=re.I)
    return re.sub(_EXCL_CLAUSE, " ", text, flags=re.I)


def mentioned_names(text: str, candidates: set[str]) -> set[str]:
    """Candidate proper names written in `text` as a spawning stream: capitalized, and followed
    (within the same sentence) by a stream noun, or preceded by 'mainstem'.

    'Alder and Brock creeks' -> {'alder', 'brock'}; 'Lake Washington' does not match 'lake'.
    Longer names are matched first and masked, so 'White Salmon River' yields 'white salmon'
    and not also 'salmon'. Excluded streams and reach endpoints do not count (see above).
    """
    text = strip_exclusions(text)
    found = set()
    for name in sorted(filter(_usable, candidates), key=lambda n: (-len(n.split()), -len(n))):
        cap = re.escape(_cap(name))
        t = text
        for b in _BOUNDARY:
            t = re.sub(b.format(n=cap), " ", t)
        pat = rf"(\bmainstem\s+{cap}\b)|(\b{cap}\b(?=[^.]{{0,120}}?\b{_STREAM_NOUN}\b))"
        if re.search(pat, t):
            found.add(name)
        text = re.sub(rf"\b{cap}\b", " ", text)  # mask, whether a stream or an endpoint
    return found


def _connected(groups: list[set]) -> bool:
    """True if the sets form one connected component under 'shares an element'."""
    if len(groups) <= 1:
        return True
    reached, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j, g in enumerate(groups):
            if j not in reached and groups[i] & g:
                reached.add(j)
                frontier.append(j)
    return len(reached) == len(groups)


# SPI population names end in species and run descriptors ("Hoh Spring-Summer Chinook"); these
# words are not place names there, though streams with these names exist (Chinook Creek).
_POP_NAME_DESCRIPTORS = {
    "chinook",
    "coho",
    "chum",
    "pink",
    "sockeye",
    "steelhead",
    "fall",
    "summer",
    "winter",
    "spring",
    "late",
    "early",
    "tule",
    "bright",
}


# A name followed by a water-body word names that water body ("Deep South Sound", "Discovery
# Bay"), not a stream.
_WATER_BODY = (
    r"(?:\s+(?:north|south|east|west))?\s+(?:sound|bay|inlet|canal|harbor|lake|reach|passage|strait)\b"
)


def named_in_population(pop_name: str, candidates: set[str]) -> set[str]:
    """The population name ('Naselle Coho') names the home stream without a stream noun."""
    found = set()
    for n in sorted(filter(_usable, candidates), key=lambda n: (-len(n.split()), -len(n))):
        cap = rf"\b{re.escape(_cap(n))}\b"
        if re.search(cap + rf"(?i:{_WATER_BODY})", pop_name):
            pop_name = re.sub(cap, " ", pop_name)
            continue
        if n not in _POP_NAME_DESCRIPTORS and re.search(cap, pop_name):
            found.add(n)
            pop_name = re.sub(cap, " ", pop_name)
    return found


def build_crosswalk(
    stocks: pd.DataFrame,
    populations: pd.DataFrame,
    swifd: pd.DataFrame,
    members: dict[str, set[int]],
    min_weight: float = 0.05,
) -> pd.DataFrame:
    """Long table: stock_id, wria, weight, method, region, names_matched, n_names, evidence.

    stocks: stock_id, sasi_stock_num, species. populations: SPI Populations rows.
    swifd: species, LLID_STRM_NAME, WRIA, Length_m. members: region polygon -> WRIAs.
    """
    pops = populations.assign(stock_number=populations["stock_number"].astype(str))
    pops = pops.drop_duplicates("stock_number").set_index("stock_number")
    sw = swifd.assign(name=swifd["LLID_STRM_NAME"].map(proper_name))
    out = []
    for row in stocks.drop_duplicates("stock_id").itertuples():
        base = dict(stock_id=row.stock_id, species=row.species, reach_limited=False)
        if row.sasi_stock_num not in pops.index:
            out.append(base | dict(method="no_population_record"))
            continue
        pop = pops.loc[row.sasi_stock_num]
        region = pop.get("salmon_recovery_region") or ""
        polygons = config.REGION_POLYGONS.get(region)
        if not polygons:
            out.append(base | dict(method="no_region", region=region))
            continue
        allowed = set().union(*(members.get(p, set()) for p in polygons))
        pop_name = str(pop.get("population_name") or "")
        text = f"{pop_name}. {pop.get('stock_spawning_distribution') or ''}"
        base["reach_limited"] = bool(re.search(REACH_LIMIT, text))

        cand = sw[(sw["species"] == row.species) & (sw["WRIA"].isin(allowed))]
        cand_names = set(cand["name"].unique())
        names = mentioned_names(text, cand_names) | named_in_population(pop_name, cand_names)
        if not names:
            out.append(base | dict(method="no_named_stream", region=region, evidence=text[:400]))
            continue

        hit = cand[cand["name"].isin(names)]
        n_by_wria = hit.groupby("WRIA")["name"].nunique()
        # A name is unambiguous if it is one physical river (one LLID, which may cross
        # watersheds) or all its segments lie in one watershed (a river and its forks).
        per_name = hit.groupby("name").agg(n_llid=("LLID", "nunique"), n_wria=("WRIA", "nunique"))
        unique_names = set(per_name[(per_name["n_llid"] == 1) | (per_name["n_wria"] == 1)].index)
        # 1. Every watershed holding an unambiguously named stream is part of the stock's range
        #    (WDFW's text: "In the Okanogan, most spawning takes place in ...").
        anchors = set(hit.loc[hit["name"].isin(unique_names), "WRIA"])
        how = "unique_names"
        if not anchors:
            # 2. Only same-named streams: accept the watershed where most of them co-occur,
            #    if it is a strict winner (or tied watersheds share a physical river).
            anchors = set(n_by_wria[n_by_wria == n_by_wria.max()].index)
            how = "agreement"
            anchor_llids = [set(hit.loc[hit["WRIA"] == a, "LLID"]) for a in sorted(anchors)]
            if not _connected(anchor_llids):
                out.append(
                    base
                    | dict(
                        method="ambiguous",
                        region=region,
                        n_names=len(names),
                        names_matched="; ".join(sorted(names)),
                        candidate_wrias=", ".join(str(int(a)) for a in sorted(anchors)),
                        evidence=text[:400],
                    )
                )
                continue
        # Same-named streams only count inside watersheds already placed by step 1 or 2.
        kept = hit[hit["WRIA"].isin(anchors)]
        w = kept.groupby("WRIA")["Length_m"].sum()
        w = w / w.sum()
        w = w[w >= min_weight]
        w = w / w.sum()
        method = "single_name" if len(names) == 1 else "multi_name"
        for wria, weight in w.items():
            out.append(
                base
                | dict(
                    wria=int(wria),
                    weight=float(weight),
                    method=method,
                    region=region,
                    n_names=len(names),
                    names_in_wria=int(n_by_wria.get(wria, 0)),
                    placed_by=how,
                    unique_names="; ".join(
                        sorted(unique_names & set(kept.loc[kept["WRIA"] == wria, "name"]))
                    ),
                    names_matched="; ".join(sorted(names)),
                    evidence=text[:400],
                )
            )
    xw = pd.DataFrame(out)
    xw["wria"] = xw["wria"].astype("Int64")
    return xw


def apply_overrides(proposed: pd.DataFrame, overrides: pd.DataFrame | None) -> pd.DataFrame:
    """Overrides (stock_id, wria, weight, evidence) replace every proposed row for those stocks.

    A row with an empty wria excludes that stock. Rows without evidence are rejected.
    """
    if overrides is None or overrides.empty:
        return proposed
    ev = overrides["evidence"].astype(str).str.strip()
    if overrides["evidence"].isna().any() or (ev == "").any():
        raise ValueError("Every override row needs an 'evidence' citation.")
    overrides = overrides.assign(method="manual")
    kept = proposed[~proposed["stock_id"].isin(overrides["stock_id"])]
    return pd.concat([kept, overrides], ignore_index=True)
