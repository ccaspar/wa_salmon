# Did fixing culverts bring salmon back?

**A causal study of 3,234 fish-passage barrier corrections in Washington (1955–2023) and the
salmon and steelhead populations that spawn above them.**

Washington is replacing thousands of road culverts that block migrating fish, much of the work
under a 2013 federal court injunction. This project asks whether reopened habitat shows up as
more fish returning to spawn. It also asks how confident public data lets anyone be about the
answer.


## Result

![Event study](reports/figures/event_study.png)

**Main estimate** (triple difference; effect one generation or more after treatment):

| | Log points | Percent |
|---|---|---|
| Estimate | +0.06 | +6% |
| 95% bootstrap CI | −0.42 to +0.65 | −34% to +92% |
| Minimum detectable effect (80% power) | | +107% |

- Randomization-inference p = 0.81.
- 128 treated populations contribute effects, 183 never cross the threshold, and there are 37
  watershed clusters.


- **The estimate is fragile.**
  - Across 17 bootstrapped robustness rows, point estimates range from −29% to +118%, and 16 of
    the 17 CIs include zero.
  - The sign depends mostly on the treatment threshold: any exposure gives +100%, the 25th
    percentile +118%, the median +6%, the 75th percentile −18%.
  - The pre-trend test fails at 3 of those 4 thresholds
    ([threshold_diagnostics.csv](reports/tables/threshold_diagnostics.csv)).
  - Full grid: [robustness.png](reports/figures/robustness.png).


## Challenges

| Problem | What the data showed | Handling |
|---|---|---|
| Spawner series have stock names but no geography | — | Link stocks to watersheds using WDFW's own written spawning descriptions, matched to mapped streams. Exclusions ("except the Baker River") and reach endpoints ("downstream from the Sauk") are parsed. Ambiguous stocks are left out, not guessed. Every link ships with its evidence sentence (D4). |
| `production_type = "Natural"` does not mean natural-origin | 3,382 such rows say "regardless of origin" | Origin is read from methodology text and CAP definitions. Series are never spliced (D6). |
| 34% of corrected barriers list no species | They would silently get zero dose | Use mapped fish distribution within 250 m. The radius was chosen by validating precision and recall against the 2,143 sites that do list species. WDFW's manual defines the field as *potential* use, and including SWIFD's "gradient accessible" segments matches WDFW's own lists best (D7). |
| 66% of habitat-gain values are missing, not at random | Observed for 57% of State sites vs 24% of Private | Impute within correction type × owner, whose medians differ (p < 0.01). Robustness rows use observed-only and count-based dose (D8). |
| Habitat gain counts habitat above barriers still in place | WDFW's manual surveys gain to natural limits; dose exceeds 100% of mapped habitat for 15 stocks | Documented as an upper bound. The count-based dose row does not use gain (D8). |
| When could an effect first appear? | Modal age at return from WDFW CAP data: coho 3, Chinook 4, chum 4, steelhead 5 | The headline estimand starts one generation after treatment (D9). |
| Staggered treatment, heterogeneous effects | — | Borusyak–Jaravel–Spiess imputation estimator (D12), checked against `did2s`: same point estimate on a common sample. |
| Basins chosen for repair because they were declining | The pre-trend test rejects | Triple difference with watershed × year fixed effects (D14). Selection diagnostics (D16) and a dip sensitivity row (D19). |
| 37 clusters | — | Watershed cluster bootstrap of the whole procedure, plus randomization inference over species × watershed cells (D15). |
| A threshold could be tuned to the result | — | The threshold is the median exposure, fixed from treatment data only. 25th/75th percentile and any-exposure rows (D11). |

## Reproduce


```bash
make setup        # Python 3.12 environment
make all          # snapshot -> build -> estimate -> robustness  (~40 min, mostly bootstrap)
make test lint
```


## Repository map

```
src/culvert_salmon/
  sources.py     paged, retrying ArcGIS REST and Socrata clients
  ingest.py      dated raw-data snapshots with checksums
  clean.py       barrier decoding; SPI series classification and one-series-per-stock selection
  geography.py   which watersheds belong to each recovery region (measured from polygons)
  crosswalk.py   stock -> watershed links from WDFW spawning descriptions
  treatment.py   species at each barrier, habitat-gain imputation, cumulative dose
  biology.py     age at return from CAP age composition
  panel.py       stock-year panel, cohorts, low-dose flags
  analysis.py    imputation estimator, bootstrap, randomization inference, pre-trend and MDE
  robustness.py  pre-specified robustness grid, leave-one-watershed-out
  cli.py         `culvert-salmon ingest | build | estimate | robustness`
data/manual/     crosswalk overrides (empty; each row must cite evidence)
data/reference/  WDFW Fish Passage manual, 2019 (`make manual`; not committed)
docs/            brief, decision log, analysis plan, network-routing scope
notebooks/       eda.ipynb: exploratory figures and findings (`make eda`)
reports/         figures and every table cited in the docs
tests/           unit tests, including recovery of a known effect from simulated data
```

## Data

All of it is public

| Dataset | Publisher | Provides |
|---|---|---|
| [Fish Passage and Diversion Screening Inventory](https://services8.arcgis.com/rGGrs6HCnw87OFOT/ArcGIS/rest/services/WDFW_FishPassageSite/FeatureServer/0) | WDFW | 60,381 sites: status, correction years, habitat gain, species |
| [Salmonid Population Indicators: escapement](https://data.wa.gov/d/65me-p2av) and [populations](https://data.wa.gov/d/ncqh-ypvf) | WDFW | annual spawners; recovery region and spawning description per stock |
| [Coordinated Assessments NOSA](https://data.wa.gov/d/x25s-cxg8) | WDFW | age at return |
| [Statewide Integrated Fish Distribution](https://geodataservices.wdfw.wa.gov/arcgis/rest/services/MapServices/SWIFD/MapServer/0) | WDFW | mapped habitat by species on 73,000 stream segments |
| Salmon Recovery Regions | GSRO | region polygons |
| [Fish Passage Inventory, Assessment, and Prioritization Manual](https://wdfw.wa.gov/sites/default/files/publications/02061/Fish%20Passage%20Inventory%2C%20Assessment%2C%20and%20Prioritization%20Manual.pdf) (2019) | WDFW | field definitions, habitat survey protocol, Priority Index; checked by SHA-256 |

## Open items

- **Network routing.** Route habitat gain along the stream network, so a correction below an
  uncorrected barrier counts as zero and repairs in series stop double-counting. The WDFW manual
  confirms both problems exist in the published gains (D8). Scoped in [docs/network_scope.md](docs/network_scope.md): WDFW's
  `LLID_Routes` layer supplies the topology, and SWIFD already uses its stream IDs.
- **Habitat denominator.** Test dropping the 6.1% of mapped habitat that SWIFD marks historic,
  transported or artificial.
- **Reach clipping.** Clip the reaches of the 106 stocks whose description names reach limits.
- **2023+ survey validation.** Check whether spawners use the reopened reaches.
