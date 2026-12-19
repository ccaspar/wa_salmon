.PHONY: setup data routes manual build estimate robustness eda all test lint

setup:       ## install the environment (Python 3.12 via uv)
	uv sync --python 3.12

data:        ## take a new dated snapshot of every raw source (data/raw/<stamp>/)
	uv run culvert-salmon ingest

routes:      ## add WDFW's LLID route layer (~63 MB parquet) to the current snapshot (D21)
	uv run culvert-salmon ingest-routes

MANUAL_URL = https://wdfw.wa.gov/sites/default/files/publications/02061/Fish%20Passage%20Inventory%2C%20Assessment%2C%20and%20Prioritization%20Manual.pdf
MANUAL = data/reference/wdfw_manual/fish_passage_manual.pdf

manual:      ## WDFW Fish Passage manual, 2019 (13.8 MB; reference only, cited in docs/decisions.md)
	mkdir -p $(dir $(MANUAL))
	curl -sSL -o $(MANUAL) "$(MANUAL_URL)"
	echo "edd4273554e1494e197070dee5708fb41657676214b3f6b3c571149357d0300d  $(MANUAL)" | shasum -a 256 -c

build:       ## clean, crosswalk, species/gain assignment, analysis panel
	uv run culvert-salmon build

estimate:    ## main estimates, bootstrap, randomization inference, MDE, figures (~15 min)
	uv run culvert-salmon estimate

robustness:  ## pre-specified robustness grid + leave-one-watershed-out (~20 min)
	uv run culvert-salmon robustness

eda:         ## run the EDA notebook in place (figures embedded; ~10 s)
	uv run jupyter-execute --inplace notebooks/eda.ipynb

all: data build estimate robustness

test:
	uv run pytest -m "not live"

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
