"""Pipeline entry points: `uv run culvert-salmon <step>`. Each step reads the previous step's
files, so any step can be re-run alone."""

from __future__ import annotations

import logging

import typer

from culvert_salmon import ingest

app = typer.Typer(add_completion=False, help=__doc__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@app.command("ingest")
def ingest_cmd() -> None:
    """Download a new dated snapshot of every raw source (writes data/raw/<stamp>/)."""
    ingest.run()


@app.command("ingest-routes")
def ingest_routes_cmd() -> None:
    """Add WDFW's LLID route layer (~200k streams) to the current snapshot (D21)."""
    ingest.add_routes(ingest.current())


@app.command()
def build() -> None:
    """Clean sources, link stocks to watersheds, assign treatment, and write the panel."""
    from culvert_salmon import pipeline

    pipeline.run_build()


@app.command()
def estimate() -> None:
    """Main estimates, inference, MDE and diagnostics."""
    from culvert_salmon import analysis

    analysis.run_main()


@app.command()
def robustness() -> None:
    """Pre-specified robustness grid and randomization inference."""
    from culvert_salmon import analysis

    analysis.run_robustness()


if __name__ == "__main__":
    app()
