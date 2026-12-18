import pandas as pd
import pytest

from culvert_salmon.clean import (
    classify_series,
    parse_correction_years,
    parse_species,
    select_spi_series,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        (" 2005", [2005]),
        (" 2000, 2015", [2000, 2015]),
        (" 2006, 1997", [1997, 2006]),  # source order is not chronological
        (" 2013, 2013", [2013]),
        (" 1899, 2031", []),  # outside plausible range
        (None, []),
        (float("nan"), []),
    ],
)
def test_parse_correction_years(text, expected):
    assert parse_correction_years(text) == expected


def test_parse_species_keeps_anadromous_only():
    assert parse_species(" Chum, Coho, Steelhead, Resident Trout") == ["Chum", "Coho", "Steelhead"]
    assert parse_species(" SR Cutthroat, Resident Trout") == []
    assert parse_species(None) == []


def test_classify_reads_origin_from_methodology_not_production_code():
    # Real SPI combination: coded "Natural" but the methodology says "regardless of origin".
    c = classify_series(
        "Spawner Fish",
        "Natural",
        "Expanded estimate or census of the total number of fish of a stock "
        "spawning in the wild, regardless of origin.",
    )
    assert c["origin"] == "total"
    c = classify_series(
        "Spawner Fish", "Natural", "fish spawning in the wild that are of known natural origin."
    )
    assert c["origin"] == "natural"
    assert classify_series("Spawner Fish", "Natural", "an index count")["origin"] == "unspecified"
    assert classify_series("NOSAEJ", "Natural", "NOSA excluding jacks")["jacks"] == "excluded"
    assert classify_series("HOSAEJ", "Hatchery", "hatchery origin spawner abundance") is None
    assert classify_series("PHOSIJ", "NA", "Proportion of hatchery origin spawners") is None
    part = classify_series("Spawner Fish", "Natural", "count that represents only a portion of the stock")
    assert part["coverage"] == "partial"
    assert classify_series("Spawner Redds", "Natural", "Cumulative total of redds")["quantity"] == "redds"


def _rows(stock, dtype, ptype, method, years, value=100.0, series=1):
    return [
        dict(
            sasi_stock_num=stock,
            sub_population_name=None,
            dataseriesnum=series,
            species_desc="Coho",
            stock_name=f"S{stock}",
            annual_data_yr=str(y),
            stock_abundance_qty=str(value),
            data_type_short_desc=dtype,
            production_type_short_desc=ptype,
            methodology_title_desc=method,
            methodology_title_short_desc="m",
        )
        for y in years
    ]


def test_select_prefers_natural_and_never_splices():
    raw = pd.DataFrame(
        _rows("1", "NOSAEJ", "Natural", "NOSA excluding jacks", range(2000, 2015), 50)
        + _rows("1", "TSAEJ", "Natural", "total spawner abundance", range(1990, 2020), 500)
        + _rows("2", "Spawner Fish", "Natural", "regardless of origin", range(2000, 2020), 70)
        + _rows("3", "NOSAEJ", "Natural", "NOSA excluding jacks", range(2000, 2005))  # too short
    )
    out = select_spi_series(raw, min_years=10)
    s1 = out[out["stock_id"] == "1"]
    assert set(s1["origin"]) == {"natural"} and (s1["abundance"] == 50).all()
    assert s1["year"].min() == 2000  # the longer total-origin series was not spliced in
    assert set(out[out["stock_id"] == "2"]["origin"]) == {"total"}
    assert "3" not in set(out["stock_id"])
    assert "2" not in set(select_spi_series(raw, natural_only=True)["stock_id"])
