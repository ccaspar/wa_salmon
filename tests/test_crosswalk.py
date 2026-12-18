import pandas as pd
import pytest

from culvert_salmon.crosswalk import (
    apply_overrides,
    build_crosswalk,
    mentioned_names,
    named_in_population,
    proper_name,
)


def test_proper_name():
    assert proper_name("North Fork Naselle River") == "naselle"
    assert proper_name("Alder Cr") == "alder"
    assert proper_name("White Salmon River") == "white salmon"


def test_mentioned_names_reads_lists_and_rejects_generic_words():
    text = (
        "Most spawning takes place in the mainstem Naselle and the North and South Fork "
        "Naselle rivers. Some spawning also occurs in Alder and Brock creeks. "
        "Fish also hold in Lake Washington."
    )
    cands = {"naselle", "alder", "brock", "lake", "washington", "salmon"}
    assert mentioned_names(text, cands) == {"naselle", "alder", "brock"}


def test_longer_names_mask_shorter_ones():
    assert mentioned_names("Spawning occurs in the White Salmon River.", {"white salmon", "salmon"}) == {
        "white salmon"
    }


def test_population_name_descriptors_are_not_streams():
    assert named_in_population("Hoh Spring-Summer Chinook", {"hoh", "chinook", "spring"}) == {"hoh"}


def _swifd(rows):
    return pd.DataFrame(rows, columns=["species", "LLID_STRM_NAME", "LLID", "WRIA", "Length_m"])


@pytest.fixture
def pops():
    return pd.DataFrame(
        {
            "stock_number": ["1", "2", "3"],
            "population_name": ["Gold Coho", "Bear River Coho", "Mill-Germany Coho"],
            "salmon_recovery_region": ["Puget Sound"] * 3,
            "stock_spawning_distribution": [
                "Spawning occurs in Gold and Silver creeks.",
                "Spawning occurs in the Bear River.",
                "Spawning occurs in Mill and Germany creeks.",
            ],
        }
    )


def test_build_crosswalk_places_unique_names_and_flags_homonyms(pops):
    sw = _swifd(
        [
            ("Coho", "Gold Creek", "g1", 1, 1000),
            ("Coho", "Silver Creek", "s1", 1, 1000),
            ("Coho", "Bear River", "b1", 2, 1000),
            ("Coho", "Bear River", "b2", 3, 1000),  # homonym
            ("Coho", "Mill Creek", "m1", 4, 1000),
            ("Coho", "Mill Creek", "m2", 5, 1000),
            ("Coho", "Germany Creek", "x1", 4, 1000),
            ("Coho", "Gold Creek", "g9", 9, 1000),  # outside the region: must be ignored
        ]
    )
    stocks = pd.DataFrame(
        {"stock_id": ["1", "2", "3"], "sasi_stock_num": ["1", "2", "3"], "species": ["Coho"] * 3}
    )
    members = {"Puget Sound": {1, 2, 3, 4, 5}, "Hood Canal": set()}
    xw = build_crosswalk(stocks, pops, sw, members).set_index("stock_id")
    assert xw.loc["1", "wria"] == 1 and xw.loc["1", "weight"] == 1.0  # g9 in WRIA 9 excluded
    assert xw.loc["2", "method"] == "ambiguous"  # Bear River in two watersheds, no other evidence
    assert xw.loc["3", "wria"] == 4  # 'Germany' is unique, so the WRIA 5 Mill Creek is dropped


def test_overrides_need_evidence():
    prop = pd.DataFrame({"stock_id": ["1"], "wria": [1], "weight": [1.0]})
    with pytest.raises(ValueError):
        apply_overrides(
            prop, pd.DataFrame({"stock_id": ["1"], "wria": [2], "weight": [1.0], "evidence": [""]})
        )
    ok = apply_overrides(
        prop,
        pd.DataFrame({"stock_id": ["1"], "wria": [2], "weight": [1.0], "evidence": ["WDFW SaSI 2002 p.12"]}),
    )
    assert ok["wria"].tolist() == [2]
