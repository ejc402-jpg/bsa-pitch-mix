"""Typer CLI entry point for the bsa-pitch-mix research pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from bsa_pitch_mix.config import (
    ALL_SEASONS,
    DEFAULT_CHUNK_DAYS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from bsa_pitch_mix.data.ingest import ingest_seasons, load_raw_seasons
from bsa_pitch_mix.data.preprocess import preprocess_splits

app = typer.Typer(
    name="bsa-pitch-mix",
    help="Pitch Role Optimization in MLB Statcast data (2023–2026).",
    no_args_is_help=True,
)
console = Console()


@app.command()
def ingest(
    seasons: Annotated[
        list[int] | None,
        typer.Option(
            "--season",
            "-s",
            help="Season year(s) to fetch (repeatable). Defaults to 2023–2026.",
        ),
    ] = None,
    chunk_days: Annotated[
        int,
        typer.Option("--chunk-days", help="Calendar days per Statcast query chunk (1–14)."),
    ] = DEFAULT_CHUNK_DAYS,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Re-download seasons even if cached Parquet exists."),
    ] = False,
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Directory for cached raw Statcast Parquet files."),
    ] = RAW_DATA_DIR,
) -> None:
    """Download MLB Statcast pitch-level data in chunks and cache to local Parquet."""
    target_seasons = tuple(seasons) if seasons else ALL_SEASONS
    console.print(
        f"[bold blue]Ingesting Statcast seasons[/bold blue]: {list(target_seasons)} "
        f"(chunk_days={chunk_days}, overwrite={overwrite})"
    )
    paths = ingest_seasons(
        seasons=target_seasons,
        raw_dir=raw_dir,
        chunk_days=chunk_days,
        overwrite=overwrite,
    )
    for season, path in paths.items():
        console.print(f"  [green]Cached {season}:[/green] {path}")


@app.command()
def preprocess(
    seasons: Annotated[
        list[int] | None,
        typer.Option(
            "--season",
            "-s",
            help="Cached season year(s) to load (repeatable). Defaults to 2023–2026.",
        ),
    ] = None,
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Directory containing cached raw Statcast Parquet files."),
    ] = RAW_DATA_DIR,
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Output directory for processed split Parquet files."),
    ] = PROCESSED_DATA_DIR,
) -> None:
    """Run leak-free filtering, LHP arm-side normalization, game state, and exogenous archetypes."""
    target_seasons = tuple(seasons) if seasons else ALL_SEASONS
    raw_df = load_raw_seasons(seasons=target_seasons, raw_dir=raw_dir)
    splits = preprocess_splits(raw_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
        out_path = processed_dir / f"statcast_{split_name}.parquet"
        frame.to_parquet(out_path, engine="pyarrow", index=False)
        console.print(f"  [green]Saved {split_name} ({len(frame):,} rows):[/green] {out_path}")

    console.print(
        f"[bold]Fitted training thresholds[/bold]: "
        f"arm_angle_median={splits.thresholds.arm_angle_median}, "
        f"fallback_angle_median={splits.thresholds.fallback_angle_median:.2f}°"
    )


@app.command()
def train() -> None:
    """Train Tier 0/1/2 hierarchical outcome models and calibrate on 2025 (stub)."""
    console.print("[yellow]train: Not yet implemented (scheduled for Phases 2–3).[/yellow]")


@app.command()
def optimize() -> None:
    """Solve convex simplex pitch-mix optimization via PGD and Mirror Descent (stub)."""
    console.print("[yellow]optimize: Not yet implemented (scheduled for Phase 4).[/yellow]")


@app.command()
def backtest() -> None:
    """Run out-of-sample 2026 empirical validation and case studies (stub)."""
    console.print("[yellow]backtest: Not yet implemented (scheduled for Phase 5).[/yellow]")


@app.command(name="export-viz")
def export_viz() -> None:
    """Export static PNG/SVG and interactive Plotly JSON/HTML figures (stub)."""
    console.print("[yellow]export-viz: Not yet implemented (scheduled for Phase 6).[/yellow]")


if __name__ == "__main__":
    app()
