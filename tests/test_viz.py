"""Unit tests for Phase 5 dual visualization builders and compact JSON/HTML exporters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typer.testing import CliRunner

from bsa_pitch_mix.cli import app
from bsa_pitch_mix.config import COUNT_BUCKETS, ROLE_FEATURE_NAMES
from bsa_pitch_mix.viz.plots import (
    BG_WHITE,
    FIGURE_NAMES,
    build_archetype_roles_figure,
    build_backtest_optimality_figure,
    build_case_studies_figure,
    build_model_calibration_figure,
    build_solver_convergence_figure,
    compute_pitch_type_role_matrix,
    export_all_figures,
    export_figure_bundle,
    format_player_name,
    sanitize_plotly_dict,
)


def _make_mock_model_comparison() -> dict[str, Any]:
    return {
        "metadata": {"n_test": 10000},
        "models": {
            "tier0_empirical_prior": {
                "tier": 0,
                "aggregate_primary_heads": {
                    "log_loss": 0.619,
                    "brier_score": 0.216,
                    "ece": 0.004,
                },
            },
            "tier1_linear_shape_only": {
                "tier": 1,
                "aggregate_primary_heads": {
                    "log_loss": 0.642,
                    "brier_score": 0.226,
                    "ece": 0.003,
                },
                "uncalibrated_aggregate_primary_heads": {"ece": 0.007},
            },
            "tier1_linear_full_context": {
                "tier": 1,
                "aggregate_primary_heads": {
                    "log_loss": 0.612,
                    "brier_score": 0.213,
                    "ece": 0.006,
                },
                "uncalibrated_aggregate_primary_heads": {"ece": 0.038},
            },
            "tier2_xgboost_shape_only": {
                "tier": 2,
                "aggregate_primary_heads": {
                    "log_loss": 0.639,
                    "brier_score": 0.225,
                    "ece": 0.003,
                },
                "uncalibrated_aggregate_primary_heads": {"ece": 0.006},
            },
            "tier2_xgboost_full_context": {
                "tier": 2,
                "aggregate_primary_heads": {
                    "log_loss": 0.419,
                    "brier_score": 0.140,
                    "ece": 0.0066,
                },
                "uncalibrated_aggregate_primary_heads": {"ece": 0.0149},
            },
        },
    }


def _make_mock_backtest_and_pitchers() -> tuple[dict[str, Any], pd.DataFrame]:
    def _coef(est: float, lo: float, hi: float, p: float) -> dict[str, float]:
        return {
            "estimate": est,
            "bootstrap_se": (hi - lo) / 3.92,
            "ci_95_low": lo,
            "ci_95_high": hi,
            "p_value": p,
        }

    report: dict[str, Any] = {
        "metadata": {
            "n_qualified_pitchers": 4,
            "n_bootstrap": 2000,
            "max_kkt_stationarity_residual": 9.5e-10,
            "frozen_2025_params": {"lambda0": 0.02, "tau0": 0.025, "gamma_tto": 0.25},
        },
        "regressions": {
            "rv_per_100_base": {
                "coefficients": {
                    "intercept": _coef(0.39, 0.17, 0.62, 0.001),
                    "stuff_proxy": _coef(0.87, 0.64, 1.12, 0.001),
                    "optimality_gap_kl": _coef(-0.23, -0.55, 0.13, 0.183),
                    "is_starter": _coef(-0.14, -0.29, -0.01, 0.041),
                    "is_finesse": _coef(0.18, 0.02, 0.33, 0.033),
                    "is_high_slot": _coef(-0.18, -0.33, -0.04, 0.009),
                }
            },
            "rv_per_100_interaction": {
                "coefficients": {
                    "optimality_gap_kl_x_is_finesse": _coef(-0.32, -1.02, 0.36, 0.379),
                }
            },
            "rv_per_100_controlled_k": {
                "coefficients": {
                    "optimality_gap_kl": _coef(-0.14, -0.48, 0.22, 0.451),
                    "n_pitch_types": _coef(-0.05, -0.13, 0.03, 0.255),
                }
            },
            "xwoba_base": {
                "coefficients": {
                    "stuff_proxy": _coef(0.037, 0.028, 0.045, 0.001),
                    "is_high_slot": _coef(-0.009, -0.014, -0.004, 0.002),
                    "optimality_gap_kl": _coef(-0.001, -0.014, 0.011, 0.854),
                }
            },
        },
        "ablation": {
            "unregularized_lp": {
                "mean_normalized_entropy": 0.0,
                "mean_optimality_gap_kl": 24.48,
            },
            "similarity_only": {
                "mean_normalized_entropy": 0.238,
                "mean_optimality_gap_kl": 18.89,
            },
            "entropy_only": {
                "mean_normalized_entropy": 0.874,
                "mean_optimality_gap_kl": 0.478,
            },
            "full_pitch_role_optimizer": {
                "mean_normalized_entropy": 0.895,
                "mean_optimality_gap_kl": 0.437,
            },
        },
    }

    pitcher_df = pd.DataFrame(
        [
            {
                "pitcher": 543243,
                "player_name": "Gray, Sonny",
                "velo_tier": "Finesse",
                "archetype": "Starter | Finesse | High Slot",
                "stuff_proxy": 0.16,
                "rv_per_100": -0.61,
                "optimality_gap_kl": 0.438,
            },
            {
                "pitcher": 657277,
                "player_name": "Webb, Logan",
                "velo_tier": "Finesse",
                "archetype": "Starter | Finesse | Mid/Low Slot",
                "stuff_proxy": -0.16,
                "rv_per_100": -0.62,
                "optimality_gap_kl": 0.249,
            },
            {
                "pitcher": 684007,
                "player_name": "Imanaga, Shota",
                "velo_tier": "Finesse",
                "archetype": "Starter | Finesse | Mid/Low Slot",
                "stuff_proxy": -0.01,
                "rv_per_100": -0.49,
                "optimality_gap_kl": 0.437,
            },
            {
                "pitcher": 623352,
                "player_name": "Hader, Josh",
                "velo_tier": "Power",
                "archetype": "Reliever | Power | Mid/Low Slot",
                "stuff_proxy": -1.39,
                "rv_per_100": -3.00,
                "optimality_gap_kl": 0.040,
            },
        ]
    )
    return report, pitcher_df


def _make_mock_case_studies() -> dict[str, Any]:
    def _entry(
        pid: int,
        name: str,
        arch: str,
        ptypes: list[str],
        obs: list[float],
        opt: list[float],
        rv100: float,
        kl: float,
    ) -> dict[str, Any]:
        k = len(ptypes)
        gram = np.eye(k) * 0.6 + np.full((k, k), 0.4)
        obs_map = dict(zip(ptypes, obs, strict=True))
        opt_map = dict(zip(ptypes, opt, strict=True))
        rv_map = {pt: -1.0 + 0.5 * i for i, pt in enumerate(ptypes)}
        buckets = {
            b: {
                "observed": obs_map,
                "optimal": opt_map,
                "expected_rv_per_100": rv_map,
                "kl_gap": kl,
                "l1_gap": 0.2,
            }
            for b in COUNT_BUCKETS
        }
        roles = {
            pt: {
                "raw": {c: 0.3 + 0.05 * i for i, c in enumerate(ROLE_FEATURE_NAMES)},
                "standardized": {c: 0.0 for c in ROLE_FEATURE_NAMES},
            }
            for pt in ptypes
        }
        return {
            "target_label": name,
            "status": "qualified_2026",
            "pitcher": pid,
            "player_name": name,
            "archetype": arch,
            "rv_per_100": rv100,
            "optimality_gap_kl": kl,
            "pitch_types": ptypes,
            "overall_observed_usage": obs_map,
            "overall_optimal_usage": opt_map,
            "overall_usage": {"observed": obs_map, "optimal": opt_map},
            "by_count_bucket": buckets,
            "functional_role_vectors": roles,
            "similarity_matrix": {
                "pitch_types": ptypes,
                "matrix": gram.tolist(),
                "sigma": 3.0,
                "min_eigenvalue": 0.6,
                "is_psd": True,
            },
        }

    return {
        "case_studies": [
            _entry(
                543243,
                "Gray, Sonny",
                "Starter | Finesse | High Slot",
                ["SI", "ST", "FC", "FF", "CU", "CH"],
                [0.22, 0.20, 0.19, 0.17, 0.16, 0.06],
                [0.08, 0.25, 0.15, 0.09, 0.22, 0.21],
                -0.61,
                0.438,
            ),
            _entry(
                657277,
                "Webb, Logan",
                "Starter | Finesse | Mid/Low Slot",
                ["SI", "CH", "ST", "FF", "FC"],
                [0.29, 0.24, 0.20, 0.14, 0.13],
                [0.12, 0.36, 0.13, 0.22, 0.17],
                -0.62,
                0.249,
            ),
            _entry(
                684007,
                "Imanaga, Shota",
                "Starter | Finesse | Mid/Low Slot",
                ["FF", "FS", "ST", "SI"],
                [0.42, 0.36, 0.16, 0.06],
                [0.20, 0.28, 0.25, 0.27],
                -0.49,
                0.437,
            ),
            _entry(
                623352,
                "Hader, Josh",
                "Reliever | Power | Mid/Low Slot",
                ["SI", "SL"],
                [0.64, 0.36],
                [0.61, 0.39],
                -3.00,
                0.040,
            ),
        ]
    }


def _make_mock_test_pitches() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    ptypes = ["FF", "SI", "SL", "CH", "ST", "FC", "CU", "FS"]
    rows = []
    for pt in ptypes:
        for _ in range(25):
            rows.append(
                {
                    "pitch_type": pt,
                    "pfx_x_arm": float(rng.normal(0.0, 0.8)),
                    "pfx_z": float(rng.normal(0.5, 0.7)),
                }
            )
    return pd.DataFrame(rows)


def _assert_valid_figure_and_json(fig: go.Figure, tmp_path: Path, name: str) -> str:
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0
    assert fig.layout.paper_bgcolor == BG_WHITE
    assert fig.layout.plot_bgcolor == BG_WHITE

    paths = export_figure_bundle(fig, tmp_path, name, write_png=False)
    assert paths["json"].exists()
    assert paths["html"].exists()

    raw_json = paths["json"].read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    parsed = json.loads(raw_json)
    assert "data" in parsed and len(parsed["data"]) > 0
    assert "layout" in parsed
    return raw_json


def test_format_player_name_and_json_sanitizer() -> None:
    """Verify human-readable name formatting and NaN/Inf stripping with 4-decimal rounding."""
    assert format_player_name("Gray, Sonny") == "Sonny Gray"
    assert format_player_name("Imanaga, Shota") == "Shota Imanaga"
    assert format_player_name("Josh Hader") == "Josh Hader"

    cleaned = sanitize_plotly_dict(
        {"a": 1.23456789, "b": float("nan"), "c": math.inf, "arr": np.array([0.12345, -np.inf])}
    )
    assert cleaned == {"a": 1.2346, "b": None, "c": None, "arr": [0.1235, None]}
    # Must serialize strictly under allow_nan=False
    json.dumps(cleaned, allow_nan=False)


def test_all_five_figure_builders_and_json_export(tmp_path: Path) -> None:
    """All 5 Phase 5 figure builders return valid Plotly figures with clean NaN-free JSON."""
    mc = _make_mock_model_comparison()
    bt, pitcher_df = _make_mock_backtest_and_pitchers()
    cs = _make_mock_case_studies()
    test_pitches = _make_mock_test_pitches()

    fig1 = build_model_calibration_figure(mc)
    _assert_valid_figure_and_json(fig1, tmp_path, "01_model_calibration")

    fig2 = build_solver_convergence_figure(bt, cs)
    _assert_valid_figure_and_json(fig2, tmp_path, "02_solver_convergence")

    role_mat = compute_pitch_type_role_matrix(test_pitches, None, case_studies=cs)
    fig3 = build_archetype_roles_figure(test_pitches, role_mat)
    _assert_valid_figure_and_json(fig3, tmp_path, "03_archetype_roles")

    fig4 = build_backtest_optimality_figure(pitcher_df, bt)
    raw4 = _assert_valid_figure_and_json(fig4, tmp_path, "04_backtest_optimality_gap")
    assert "Sonny Gray" in raw4
    assert "Josh Hader" in raw4

    fig5 = build_case_studies_figure(cs)
    raw5 = _assert_valid_figure_and_json(fig5, tmp_path, "05_case_studies")
    for expected_name in ("Sonny Gray", "Logan Webb", "Shota Imanaga", "Josh Hader"):
        assert expected_name in raw5
    # Must display human-readable names, never raw MLBAM IDs
    for mlbam_id in ("543243", "657277", "684007", "623352"):
        assert mlbam_id not in raw5


def test_export_all_figures_and_cli_skip_png(tmp_path: Path) -> None:
    """Verify export_all_figures and CLI `export-viz --skip-png` write all 5 bundles cleanly."""
    mc = _make_mock_model_comparison()
    bt, pitcher_df = _make_mock_backtest_and_pitchers()
    cs = _make_mock_case_studies()
    test_pitches = _make_mock_test_pitches()

    processed_dir = tmp_path / "processed"
    metrics_dir = tmp_path / "metrics"
    figures_dir = tmp_path / "figures"
    processed_dir.mkdir()
    metrics_dir.mkdir()

    mc_path = metrics_dir / "model_comparison.json"
    bt_path = metrics_dir / "backtest_2026.json"
    csv_path = metrics_dir / "pitcher_optimality_2026.csv"
    cs_path = metrics_dir / "case_studies_2026.json"
    test_pq = processed_dir / "statcast_test.parquet"

    mc_path.write_text(json.dumps(mc), encoding="utf-8")
    bt_path.write_text(json.dumps(bt), encoding="utf-8")
    pitcher_df.to_csv(csv_path, index=False)
    cs_path.write_text(json.dumps(cs), encoding="utf-8")
    test_pitches.to_parquet(test_pq, engine="pyarrow", index=False)

    exported = export_all_figures(
        model_comparison_path=mc_path,
        backtest_path=bt_path,
        pitcher_csv_path=csv_path,
        case_studies_path=cs_path,
        test_parquet_path=test_pq,
        output_dir=figures_dir,
        write_png=False,
    )
    assert set(exported.keys()) == set(FIGURE_NAMES)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "export-viz",
            "--processed-dir",
            str(processed_dir),
            "--models-dir",
            str(tmp_path / "missing_models"),
            "--model-comparison-path",
            str(mc_path),
            "--backtest-path",
            str(bt_path),
            "--pitcher-csv-path",
            str(csv_path),
            "--case-studies-path",
            str(cs_path),
            "--output-dir",
            str(figures_dir),
            "--skip-png",
        ],
    )
    assert res.exit_code == 0, res.output
    for fig_name in FIGURE_NAMES:
        assert (figures_dir / f"{fig_name}.plotly.json").exists()
        assert (figures_dir / f"{fig_name}.html").exists()
