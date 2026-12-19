"""Paths and source endpoints. Every external URL the project touches lives here.

Every constant that is a modeling choice is justified in docs/decisions.md under the ID given
in its comment (D1, D2, ...).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANUAL = DATA / "manual"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

# ---------------------------------------------------------------- sources
# WDFW Fish Passage and Diversion Screening Inventory (FPDSI), public subset.
FISH_PASSAGE_URL = (
    "https://services8.arcgis.com/rGGrs6HCnw87OFOT/ArcGIS/rest/services/WDFW_FishPassageSite/FeatureServer/0"
)
# WDFW Statewide Integrated Fish Distribution: stream segments by species, tagged with WRIA.
SWIFD_URL = "https://geodataservices.wdfw.wa.gov/arcgis/rest/services/MapServices/SWIFD/MapServer/0"
# WDFW whole-stream routes (LLID), coincident with NHD 1:24k flowlines, each naming the stream it
# flows into (TribTo). SWIFD is built on these IDs. Source of the river network (D21).
LLID_ROUTES_URL = (
    "https://services.arcgis.com/rcya3vExsaVBGUDp/ArcGIS/rest/services/LLID_Routes/FeatureServer/0"
)
# Governor's Salmon Recovery Office regions, as served by WDFW.
RECOVERY_REGIONS_URL = (
    "https://geodataservices.wdfw.wa.gov/arcgis/rest/services/ApplicationServices/SalmonRecovery/MapServer/0"
)

SOCRATA_DOMAIN = "data.wa.gov"
SPI_ESCAPEMENT_ID = "65me-p2av"  # SPI escapement and pHOS, one row per stock-year-metric
SPI_POPULATIONS_ID = "ncqh-ypvf"  # SPI populations: recovery region, written spawning distribution
CAP_NOSA_ID = "x25s-cxg8"  # Coordinated Assessments NOSA with WDFW "best value" flag and age mix
SPAWNING_SURVEYS_ID = "97am-y7xm"  # reach-level surveys, run year 2023+ only (validation)

# ---------------------------------------------------------------- scope
# Anadromous salmon and steelhead (D3). FPDSI species names -> SPI species_desc.
SPECIES_MAP = {
    "Chinook": "Chinook",
    "Coho": "Coho",
    "Chum": "Chum",
    "Pink": "Pink",
    "Sockeye": "Sockeye",
    "Steelhead": "Steelhead",
}
SWIFD_SPECIES = {
    "Chinook Salmon": "Chinook",
    "Coho Salmon": "Coho",
    "Chum Salmon": "Chum",
    "Pink Salmon": "Pink",
    "Sockeye Salmon": "Sockeye",
    "Steelhead Trout": "Steelhead",
}
CAP_SPECIES = {
    "Chinook salmon": "Chinook",
    "Coho salmon": "Coho",
    "Chum salmon": "Chum",
    "Sockeye salmon": "Sockeye",
    "Steelhead": "Steelhead",
}

# SPI region label -> recovery-region polygons it may draw watersheds from (D5). SPI files most
# Hood Canal stocks under "Puget Sound", so Puget Sound stocks may use the Hood Canal polygon too.
REGION_POLYGONS = {
    "Puget Sound": ["Puget Sound", "Hood Canal"],
    "Hood Canal": ["Hood Canal", "Puget Sound"],
    "Washington Coastal": ["Coastal"],
    "Lower Columbia River": ["Lower Columbia"],
    "Middle Columbia River": ["Mid Columbia"],
    "Upper Columbia River": ["Upper Columbia"],
    "Snake River": ["Snake River"],
    "Northeast Washington": ["Northeast Washington"],
}
# A watershed belongs to a region if at least this share of its SWIFD segments intersect the
# region polygon (D5). Observed shares are bimodal: boundary noise <= 4.5%, members >= 6%.
REGION_MIN_SHARE = 0.05

# Age at return used only to define the pre-specified "after one generation" estimand (D9).
# Coho, Chinook, chum, steelhead are measured from WDFW CAP age composition at runtime; these
# two species have no CAP age data, so the cited values are used.
AGE_AT_RETURN_CITED = {
    "Pink": 2,  # NOAA Fisheries & WDFW species pages: two-year life cycle
    "Sockeye": 4,  # NOAA Fisheries: "Age 4 is more common in the Pacific Northwest"
}
