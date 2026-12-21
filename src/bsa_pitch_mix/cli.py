"""Typer CLI entry point for the bsa-pitch-mix research pipeline."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from bsa_pitch_mix.config import (
    ALL_SEASONS,
    BACKTEST_METRICS_PATH,
    BOOTSTRAP_N_RESAMPLES,
    CALIBRATED_OPT_PARAMS_PATH,
    CASE_STUDIES_PATH,
    DEFAULT_CHUNK_DAYS,
    FIGURES_DIR,
    MIN_PITCH_TYPE_COUNT,
    MIN_RELIEVER_PITCHES,
    MIN_STARTER_PITCHES,
    MODEL_COMPARISON_METRICS_PATH,
    MODELS_DIR,
    PITCHER_OPTIMALITY_CSV_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TEST_SEASONS,
    VAL_SEASONS,
)
from bsa_pitch_mix.data.ingest import ingest_seasons
from bsa_pitch_mix.data.preprocess import preprocess_seasons_to_parquet
from bsa_pitch_mix.evaluation.backtest import (
    build_season_evaluation_context,
    calibrate_optimization_hyperparameters,
    load_calibrated_params,
    load_calibration_summary,
    load_evaluation_split,
    run_out_of_sample_backtest,
)
from bsa_pitch_mix.evaluation.case_studies import generate_case_studies
from bsa_pitch_mix.models.baselines import load_modeling_split
from bsa_pitch_mix.models.hierarchy import (
    PersistedModelArtifacts,
    XGBHierarchyConfig,
    XGBoostHierarchicalModel,
    fit_training_role_standardizer,
    has_persisted_tier2_artifacts,
    load_tier2_artifacts,
    save_tier2_artifacts,
    train_and_evaluate_ladder,
)
from bsa_pitch_mix.viz.plots import export_all_figures

app = typer.Typer(
    name="bsa-pitch-mix",
    help="Pitch Role Optimization in MLB Statcast data (2023–2026).",
    no_args_is_help=True,
)
console = Console()


def _load_or_train_tier2_artifacts(
    *,
    models_dir: Path,
    processed_dir: Path,
    train_if_missing: bool,
    n_jobs: int = 4,
) -> PersistedModelArtifacts:
    """Load persisted Tier 2 models from disk, or train/persist them when requested."""
    if has_persisted_tier2_artifacts(models_dir):
        console.print(f"[blue]Loading persisted Tier 2 artifacts from:[/blue] {models_dir}")
        return load_tier2_artifacts(models_dir)

    if not train_if_missing:
        console.print(
            f"[bold red]Persisted Tier 2 model artifacts not found in {models_dir}.[/bold red]\n"
            "Run `bsa-pitch-mix train` first, or re-run with `--train-if-missing`."
        )
        raise typer.Exit(code=1)

    train_path = processed_dir / "statcast_train.parquet"
    val_path = processed_dir / "statcast_val.parquet"
    missing = [str(p) for p in (train_path, val_path) if not p.exists()]
    if missing:
        console.print(
            "[bold red]Missing processed splits for auto-training:[/bold red] "
            + ", ".join(missing)
            + "\nRun `bsa-pitch-mix preprocess` first."
        )
        raise typer.Exit(code=1)

    console.print(
        "[yellow]Persisted Tier 2 models missing — fitting Tier 2 models (2023–2024) "
        "and calibrating on 2025...[/yellow]"
    )
    train_df = load_modeling_split(train_path)
    val_df = load_modeling_split(val_path)
    xgb_cfg = XGBHierarchyConfig(tree_method="hist", n_jobs=n_jobs)

    tier2_full = (
        XGBoostHierarchicalModel(feature_view="full_context", config=xgb_cfg)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )
    gc.collect()
    tier2_shape = (
        XGBoostHierarchicalModel(feature_view="shape_only", config=xgb_cfg)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )
    gc.collect()

    role_std, state_weights = fit_training_role_standardizer(train_df, tier2_full)
    save_tier2_artifacts(
        tier2_full,
        tier2_shape,
        role_std,
        state_weights,
        models_dir=models_dir,
    )
    del train_df, val_df
    gc.collect()
    console.print(f"[green]Persisted Tier 2 artifacts to:[/green] {models_dir}")
    return PersistedModelArtifacts(
        tier2_full_context=tier2_full,
        tier2_shape_only=tier2_shape,
        role_standardizer=role_std,
        state_weights=state_weights,
    )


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
    summary = preprocess_seasons_to_parquet(
        seasons=target_seasons,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        console=console,
    )

    console.print(
        f"[bold]Fitted training thresholds[/bold]: "
        f"arm_angle_median={summary.thresholds.arm_angle_median}, "
        f"fallback_angle_median={summary.thresholds.fallback_angle_median:.2f}°"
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
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            help="Output directory for persisted Tier 2 joblib models and 2023–2024 standardizer.",
        ),
    ] = MODELS_DIR,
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
    n_jobs: Annotated[
        int,
        typer.Option("--n-jobs", help="CPU thread limit for Tier 2 XGBoost training."),
    ] = 4,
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

    train_df = load_modeling_split(split_paths["train"])
    val_df = load_modeling_split(split_paths["val"])
    test_df = load_modeling_split(split_paths["test"])

    console.print(
        f"[bold blue]Training 3-tier hierarchical ladder[/bold blue] "
        f"(train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}, "
        f"calibration={calibration_method}, tree_method=hist, n_jobs={n_jobs})"
    )

    xgb_cfg = XGBHierarchyConfig(
        n_estimators=n_estimators,
        max_depth=max_depth,
        tree_method="hist",
        n_jobs=n_jobs,
    )
    result = train_and_evaluate_ladder(
        train_df,
        val_df,
        test_df,
        calibration_method=calibration_method,
        xgb_config=xgb_cfg,
        metrics_output_path=metrics_path,
    )

    # Fit 2023-2024 RoleStandardizer and persist Tier 2 models to artifacts/models/
    del val_df, test_df
    gc.collect()
    role_std, state_weights = fit_training_role_standardizer(train_df, result.tier2_full_context)
    saved_paths = save_tier2_artifacts(
        result.tier2_full_context,
        result.tier2_shape_only,
        role_std,
        state_weights,
        models_dir=models_dir,
    )
    del train_df
    gc.collect()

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
    console.print(
        f"[green]Persisted Tier 2 artifacts ({len(saved_paths)} files) to:[/green] {models_dir}"
    )


@app.command()
def optimize(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing processed statcast_val.parquet (2025).",
        ),
    ] = PROCESSED_DATA_DIR,
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            help="Directory containing persisted Tier 2 joblib artifacts.",
        ),
    ] = MODELS_DIR,
    params_path: Annotated[
        Path,
        typer.Option(
            "--params-path",
            help="Output JSON path for frozen 2025 calibrated (lambda0, tau0, gamma_tto).",
        ),
    ] = CALIBRATED_OPT_PARAMS_PATH,
    min_starter_pitches: Annotated[
        int,
        typer.Option("--min-starter-pitches", help="Minimum regular-season pitches for Starters."),
    ] = MIN_STARTER_PITCHES,
    min_reliever_pitches: Annotated[
        int,
        typer.Option(
            "--min-reliever-pitches", help="Minimum regular-season pitches for Relievers."
        ),
    ] = MIN_RELIEVER_PITCHES,
    min_pitch_type_count: Annotated[
        int,
        typer.Option("--min-pitch-type-count", help="Minimum pitches thrown per repertoire pitch."),
    ] = MIN_PITCH_TYPE_COUNT,
    train_if_missing: Annotated[
        bool,
        typer.Option(
            "--train-if-missing",
            help="Automatically fit and persist Tier 2 models if missing in --models-dir.",
        ),
    ] = False,
) -> None:
    """Calibrate TTO regularization (lambda0, tau0, gamma_tto) strictly on 2025 validation split."""
    val_path = processed_dir / "statcast_val.parquet"
    if not val_path.exists():
        console.print(
            f"[bold red]Missing 2025 validation split:[/bold red] {val_path}\n"
            "Run `bsa-pitch-mix preprocess` first."
        )
        raise typer.Exit(code=1)

    artifacts = _load_or_train_tier2_artifacts(
        models_dir=models_dir,
        processed_dir=processed_dir,
        train_if_missing=train_if_missing,
    )

    console.print(
        "[bold blue]Building 2025 validation counterfactual context[/bold blue] "
        "(strictly zero 2026 access)..."
    )
    val_df = load_evaluation_split(val_path)
    val_ctx = build_season_evaluation_context(
        val_df,
        artifacts.tier2_full_context,
        artifacts.tier2_shape_only,
        artifacts.role_standardizer,
        state_weights=artifacts.state_weights,
        allowed_seasons=VAL_SEASONS,
        min_starter_pitches=min_starter_pitches,
        min_reliever_pitches=min_reliever_pitches,
        min_pitch_type_count=min_pitch_type_count,
    )
    del val_df
    gc.collect()

    console.print(
        f"[bold blue]Calibrating (lambda0, tau0, gamma_tto) on {len(val_ctx.pitchers)} "
        f"qualified 2025 pitchers...[/bold blue]"
    )
    cal = calibrate_optimization_hyperparameters(
        val_ctx,
        output_path=params_path,
    )

    table = Table(
        title=(
            "2025 Inverse Convex Optimization Calibration "
            f"(Top-Q RV/100 <= {cal.top_quartile_rv_per_100_cutoff:+.3f}, "
            f"median Δv={cal.median_value_spread_per_state:.4f})"
        )
    )
    table.add_column("lambda0", justify="right")
    table.add_column("tau0", justify="right")
    table.add_column("gamma_tto", justify="right")
    table.add_column("Top-Q KL", justify="right", style="cyan")
    table.add_column("Norm Ent", justify="right")
    table.add_column("Mean Max w*", justify="right")
    table.add_column("Max KKT Res", justify="right")

    ranked = sorted(
        [c for c in cal.candidates if not c.is_degenerate],
        key=lambda c: c.top_quartile_mean_kl,
    )[:8]
    for cand in ranked:
        table.add_row(
            f"{cand.params.lambda0:.4f}",
            f"{cand.params.tau0:.4f}",
            f"{cand.params.gamma_tto:.2f}",
            f"{cand.top_quartile_mean_kl:.4f}",
            f"{cand.mean_normalized_entropy:.3f}",
            f"{cand.mean_max_optimal_weight:.3f}",
            f"{cand.max_kkt_residual:.2e}",
        )

    console.print(table)
    sel = cal.selected_params
    console.print(
        f"[bold green]Frozen 2025 optimal parameters:[/bold green] "
        f"lambda0={sel.lambda0}, tau0={sel.tau0}, gamma_tto={sel.gamma_tto} "
        f"(Top-Q KL={cal.selected_top_quartile_mean_kl:.4f}, "
        f"Norm Ent={cal.selected_mean_normalized_entropy:.3f}, "
        f"max KKT={cal.selected_max_kkt_residual:.2e})"
    )
    console.print(f"[green]Saved calibrated parameters to:[/green] {params_path}")


@app.command()
def backtest(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing processed statcast_{val,test}.parquet splits.",
        ),
    ] = PROCESSED_DATA_DIR,
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            help="Directory containing persisted Tier 2 joblib artifacts.",
        ),
    ] = MODELS_DIR,
    params_path: Annotated[
        Path,
        typer.Option(
            "--params-path",
            help="Frozen 2025 calibrated parameters JSON (auto-calibrated on 2025 if missing).",
        ),
    ] = CALIBRATED_OPT_PARAMS_PATH,
    metrics_path: Annotated[
        Path,
        typer.Option(
            "--metrics-path",
            help="Output JSON path for 2026 out-of-sample backtest & 4-way ablation.",
        ),
    ] = BACKTEST_METRICS_PATH,
    pitcher_csv_path: Annotated[
        Path,
        typer.Option(
            "--pitcher-csv-path",
            help="Output CSV path for per-pitcher 2026 optimality gaps and outcomes.",
        ),
    ] = PITCHER_OPTIMALITY_CSV_PATH,
    case_studies_path: Annotated[
        Path,
        typer.Option(
            "--case-studies-path",
            help="Output JSON path for 2026 pitcher case studies.",
        ),
    ] = CASE_STUDIES_PATH,
    n_bootstrap: Annotated[
        int,
        typer.Option("--n-bootstrap", help="Number of nonparametric bootstrap resamples."),
    ] = BOOTSTRAP_N_RESAMPLES,
    min_starter_pitches: Annotated[
        int,
        typer.Option("--min-starter-pitches", help="Minimum regular-season pitches for Starters."),
    ] = MIN_STARTER_PITCHES,
    min_reliever_pitches: Annotated[
        int,
        typer.Option(
            "--min-reliever-pitches", help="Minimum regular-season pitches for Relievers."
        ),
    ] = MIN_RELIEVER_PITCHES,
    min_pitch_type_count: Annotated[
        int,
        typer.Option("--min-pitch-type-count", help="Minimum pitches thrown per repertoire pitch."),
    ] = MIN_PITCH_TYPE_COUNT,
    train_if_missing: Annotated[
        bool,
        typer.Option(
            "--train-if-missing",
            help="Automatically fit and persist Tier 2 models if missing in --models-dir.",
        ),
    ] = False,
) -> None:
    """Run frozen 2026 out-of-sample backtest, bootstrap regressions, ablation, and case studies."""
    test_path = processed_dir / "statcast_test.parquet"
    if not test_path.exists():
        console.print(
            f"[bold red]Missing 2026 test split:[/bold red] {test_path}\n"
            "Run `bsa-pitch-mix preprocess` first."
        )
        raise typer.Exit(code=1)

    artifacts = _load_or_train_tier2_artifacts(
        models_dir=models_dir,
        processed_dir=processed_dir,
        train_if_missing=train_if_missing,
    )

    val_ctx = None
    cal_summary: dict[str, object] | None = None
    val_path = processed_dir / "statcast_val.parquet"
    if params_path.exists():
        frozen_params = load_calibrated_params(params_path)
        cal_summary = load_calibration_summary(params_path)
        console.print(
            f"[blue]Loaded frozen 2025 parameters:[/blue] "
            f"lambda0={frozen_params.lambda0}, tau0={frozen_params.tau0}, "
            f"gamma_tto={frozen_params.gamma_tto}"
        )
    else:
        if not val_path.exists():
            console.print(
                f"[bold red]Missing both {params_path} and {val_path}.[/bold red]\n"
                "Run `bsa-pitch-mix preprocess` and `bsa-pitch-mix optimize` first."
            )
            raise typer.Exit(code=1)
        console.print(
            "[yellow]Frozen 2025 parameters not found — calibrating strictly on 2025...[/yellow]"
        )
        val_df = load_evaluation_split(val_path)
        val_ctx = build_season_evaluation_context(
            val_df,
            artifacts.tier2_full_context,
            artifacts.tier2_shape_only,
            artifacts.role_standardizer,
            state_weights=artifacts.state_weights,
            allowed_seasons=VAL_SEASONS,
            min_starter_pitches=min_starter_pitches,
            min_reliever_pitches=min_reliever_pitches,
            min_pitch_type_count=min_pitch_type_count,
        )
        del val_df
        gc.collect()
        cal = calibrate_optimization_hyperparameters(val_ctx, output_path=params_path)
        frozen_params = cal.selected_params
        cal_summary = cal.to_summary_dict()
        console.print(
            f"[green]Calibrated & froze 2025 parameters:[/green] "
            f"lambda0={frozen_params.lambda0}, tau0={frozen_params.tau0}, "
            f"gamma_tto={frozen_params.gamma_tto}"
        )

    console.print("[bold blue]Evaluating 2026 out-of-sample test pitchers...[/bold blue]")
    test_df = load_evaluation_split(test_path)
    test_ctx = build_season_evaluation_context(
        test_df,
        artifacts.tier2_full_context,
        artifacts.tier2_shape_only,
        artifacts.role_standardizer,
        state_weights=artifacts.state_weights,
        allowed_seasons=TEST_SEASONS,
        min_starter_pitches=min_starter_pitches,
        min_reliever_pitches=min_reliever_pitches,
        min_pitch_type_count=min_pitch_type_count,
    )
    del test_df
    gc.collect()

    bt = run_out_of_sample_backtest(
        test_ctx,
        frozen_params,
        calibration_summary=cal_summary,
        n_bootstrap=n_bootstrap,
        seed=RANDOM_SEED,
        metrics_output_path=metrics_path,
        pitcher_csv_path=pitcher_csv_path,
    )

    # Render 2026 OLS + interaction + arsenal-size controlled bootstrap table
    reg_table = Table(
        title=f"2026 Out-of-Sample RV/100 Regressions (N={len(bt.pitcher_table)}, B={n_bootstrap})"
    )
    reg_table.add_column("Model", style="cyan")
    reg_table.add_column("Term")
    reg_table.add_column("Estimate", justify="right")
    reg_table.add_column("95% Boot CI", justify="right")
    reg_table.add_column("Boot p", justify="right")

    for model_key in ("rv_per_100_base", "rv_per_100_interaction", "rv_per_100_controlled_k"):
        reg = bt.report["regressions"][model_key]
        for term, stats in reg["coefficients"].items():
            if term == "intercept":
                continue
            reg_table.add_row(
                model_key,
                term,
                f"{stats['estimate']:+.4f}",
                f"[{stats['ci_95_low']:+.4f}, {stats['ci_95_high']:+.4f}]",
                f"{stats['p_value']:.4f}",
            )
    console.print(reg_table)

    # Render 4-way ablation summary table
    abl_table = Table(title="2026 Out-of-Sample 4-Way Regularization Ablation")
    abl_table.add_column("Ablation Arm", style="cyan")
    abl_table.add_column("Mean KL Gap", justify="right")
    abl_table.add_column("Mean L1 Gap", justify="right")
    abl_table.add_column("KL Beta (RV/100)", justify="right")
    abl_table.add_column("Boot p", justify="right")
    abl_table.add_column("Max KKT", justify="right")

    for arm_name, arm in bt.report["ablation"].items():
        kl_coef = arm["ols_kl"]["coefficients"].get("optimality_gap_kl")
        beta_str = f"{kl_coef['estimate']:+.4f}" if kl_coef is not None else "n/a"
        p_str = f"{kl_coef['p_value']:.4f}" if kl_coef is not None else "n/a"
        abl_table.add_row(
            arm_name,
            f"{arm['mean_optimality_gap_kl']:.4f}",
            f"{arm['mean_optimality_gap_l1']:.4f}",
            beta_str,
            p_str,
            f"{arm['max_kkt_residual']:.2e}",
        )
    console.print(abl_table)

    # Generate case studies (loading 2025 val context only if needed as fallback)
    case_payload = generate_case_studies(
        test_ctx,
        frozen_params,
        val_context=val_ctx,
        output_path=case_studies_path,
    )
    cs_table = Table(title="2026 Pitcher Case Studies")
    cs_table.add_column("Target", style="cyan")
    cs_table.add_column("Pitcher")
    cs_table.add_column("Archetype")
    cs_table.add_column("KL Gap", justify="right")
    cs_table.add_column("L1 Gap", justify="right")
    cs_table.add_column("RV/100", justify="right")
    cs_table.add_column("Status")

    for entry in case_payload["case_studies"]:
        cs_table.add_row(
            str(entry["target_label"]),
            str(entry["player_name"]),
            str(entry["archetype"]),
            f"{entry['optimality_gap_kl']:.4f}"
            if entry["optimality_gap_kl"] is not None
            else "n/a",
            f"{entry['optimality_gap_l1']:.4f}"
            if entry["optimality_gap_l1"] is not None
            else "n/a",
            f"{entry['rv_per_100']:+.3f}",
            str(entry["status"]),
        )
    console.print(cs_table)

    console.print(
        f"[green]Saved backtest JSON:[/green] {metrics_path}\n"
        f"[green]Saved pitcher optimality CSV:[/green] {pitcher_csv_path}\n"
        f"[green]Saved case studies JSON:[/green] {case_studies_path}\n"
        f"[bold]Max 2026 KKT stationarity residual:[/bold] {bt.max_kkt_residual:.2e}"
    )


@app.command(name="export-viz")
def export_viz(
    processed_dir: Annotated[
        Path,
        typer.Option(
            "--processed-dir",
            help="Directory containing processed statcast_test.parquet (2026).",
        ),
    ] = PROCESSED_DATA_DIR,
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            help="Directory containing persisted Tier 2 joblib artifacts.",
        ),
    ] = MODELS_DIR,
    model_comparison_path: Annotated[
        Path,
        typer.Option(
            "--model-comparison-path",
            help="Path to model_comparison.json from `bsa-pitch-mix train`.",
        ),
    ] = MODEL_COMPARISON_METRICS_PATH,
    backtest_path: Annotated[
        Path,
        typer.Option(
            "--backtest-path",
            help="Path to backtest_2026.json from `bsa-pitch-mix backtest`.",
        ),
    ] = BACKTEST_METRICS_PATH,
    pitcher_csv_path: Annotated[
        Path,
        typer.Option(
            "--pitcher-csv-path",
            help="Path to pitcher_optimality_2026.csv from `bsa-pitch-mix backtest`.",
        ),
    ] = PITCHER_OPTIMALITY_CSV_PATH,
    case_studies_path: Annotated[
        Path,
        typer.Option(
            "--case-studies-path",
            help="Path to case_studies_2026.json from `bsa-pitch-mix backtest`.",
        ),
    ] = CASE_STUDIES_PATH,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Output directory for dual static PNG + interactive Plotly JSON/HTML figures.",
        ),
    ] = FIGURES_DIR,
    skip_png: Annotated[
        bool,
        typer.Option(
            "--skip-png",
            help="Export interactive Plotly JSON and HTML only (skip Kaleido PNG export).",
        ),
    ] = False,
) -> None:
    """Export all 5 figures as 300-DPI static PNGs plus interactive Plotly JSON and HTML."""
    test_path = processed_dir / "statcast_test.parquet"
    required = (
        model_comparison_path,
        backtest_path,
        pitcher_csv_path,
        case_studies_path,
        test_path,
    )
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        console.print(
            "[bold red]Missing required inputs for export-viz:[/bold red]\n  "
            + "\n  ".join(missing)
            + "\nRun `preprocess`, `train`, `optimize`, and `backtest` first."
        )
        raise typer.Exit(code=1)

    tier2_full: XGBoostHierarchicalModel | None = None
    if has_persisted_tier2_artifacts(models_dir):
        artifacts = load_tier2_artifacts(models_dir)
        tier2_full = artifacts.tier2_full_context

    console.print(
        f"[bold blue]Exporting 5 dual-output figures[/bold blue] "
        f"(output={output_dir}, png={not skip_png})..."
    )
    exported = export_all_figures(
        model_comparison_path=model_comparison_path,
        backtest_path=backtest_path,
        pitcher_csv_path=pitcher_csv_path,
        case_studies_path=case_studies_path,
        test_parquet_path=test_path,
        tier2_full_context=tier2_full,
        output_dir=output_dir,
        write_png=not skip_png,
    )

    table = Table(title="Exported Visualization Artifacts")
    table.add_column("Figure", style="cyan")
    table.add_column("Formats")
    table.add_column("Directory")
    for fig_name, paths in exported.items():
        fmt_list = ", ".join(sorted(paths.keys()))
        table.add_row(fig_name, fmt_list, str(output_dir))
    console.print(table)
    console.print(f"[green]Exported {len(exported)} figure bundles to:[/green] {output_dir}")


if __name__ == "__main__":
    app()
