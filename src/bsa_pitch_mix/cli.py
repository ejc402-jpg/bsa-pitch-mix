"""Typer CLI entry point for the bsa-pitch-mix research pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from bsa_pitch_mix.config import (
    ALL_SEASONS,
    DEFAULT_CHUNK_DAYS,
    MODEL_COMPARISON_METRICS_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from bsa_pitch_mix.data.ingest import ingest_seasons, load_raw_seasons
from bsa_pitch_mix.data.preprocess import preprocess_splits
from bsa_pitch_mix.models.hierarchy import XGBHierarchyConfig, train_and_evaluate_ladder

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
def train(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing statcast_{train,val,test}.parquet splits.",
        ),
    ] = PROCESSED_DATA_DIR,
    metrics_path: Annotated[
        Path,
        typer.Option(
            "--metrics-path",
            help="Output JSON path for the 3-tier model comparison metrics.",
        ),
    ] = MODEL_COMPARISON_METRICS_PATH,
    calibration_method: Annotated[
        Literal["isotonic", "platt"],
        typer.Option(
            "--calibration-method",
            help="Post-hoc probability calibration method fitted on 2025 validation split.",
        ),
    ] = "isotonic",
    n_estimators: Annotated[
        int,
        typer.Option("--n-estimators", help="Number of boosting trees for Tier 2 XGBoost heads."),
    ] = 200,
    max_depth: Annotated[
        int,
        typer.Option("--max-depth", help="Maximum tree depth for Tier 2 XGBoost heads."),
    ] = 5,
) -> None:
    """Train Tier 0/1/2 hierarchical models (2023–2024), calibrate (2025), evaluate (2026)."""
    split_paths = {
        name: processed_dir / f"statcast_{name}.parquet" for name in ("train", "val", "test")
    }
    missing = [str(path) for path in split_paths.values() if not path.exists()]
    if missing:
        console.print(
            "[bold red]Missing processed split Parquet files:[/bold red] "
            + ", ".join(missing)
            + "\nRun `bsa-pitch-mix preprocess` first."
        )
        raise typer.Exit(code=1)

    train_df = pd.read_parquet(split_paths["train"], engine="pyarrow")
    val_df = pd.read_parquet(split_paths["val"], engine="pyarrow")
    test_df = pd.read_parquet(split_paths["test"], engine="pyarrow")

    console.print(
        f"[bold blue]Training 3-tier hierarchical ladder[/bold blue] "
        f"(train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}, "
        f"calibration={calibration_method})"
    )

    xgb_cfg = XGBHierarchyConfig(n_estimators=n_estimators, max_depth=max_depth)
    result = train_and_evaluate_ladder(
        train_df,
        val_df,
        test_df,
        calibration_method=calibration_method,
        xgb_config=xgb_cfg,
        metrics_output_path=metrics_path,
    )

    table = Table(title="2026 Out-of-Sample Model Comparison (Primary Tree Heads)")
    table.add_column("Model", style="cyan")
    table.add_column("Tier", justify="right")
    table.add_column("View")
    table.add_column("Log-Loss", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("RV RMSE", justify="right")

    for model_name, stats in result.report["models"].items():
        agg = stats["aggregate_primary_heads"]
        rv = stats["expected_run_value"]
        table.add_row(
            model_name,
            str(stats["tier"]),
            str(stats["feature_view"]),
            f"{agg['log_loss']:.4f}" if agg["log_loss"] is not None else "n/a",
            f"{agg['brier_score']:.4f}" if agg["brier_score"] is not None else "n/a",
            f"{agg['ece']:.4f}" if agg["ece"] is not None else "n/a",
            f"{rv['rmse']:.4f}" if rv["rmse"] is not None else "n/a",
        )

    console.print(table)
    console.print(f"[green]Saved 3-tier metrics report to:[/green] {metrics_path}")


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
