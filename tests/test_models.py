"""Unit tests for Section 3 hierarchical models, calibration, LTE identity, and split isolation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from bsa_pitch_mix.cli import app
from bsa_pitch_mix.config import ALL_BINARY_HEADS, PROB_CLIP_EPS
from bsa_pitch_mix.data.preprocess import split_chronologically
from bsa_pitch_mix.models.baselines import (
    EmpiricalPriorModel,
    LinearHierarchicalModel,
    combine_expected_run_value,
    compute_brier_score,
    compute_ece,
    compute_log_loss,
    evaluate_predictions,
    extract_outcome_targets,
    load_modeling_split,
    prepare_feature_frame,
)
from bsa_pitch_mix.models.hierarchy import (
    XGBHierarchyConfig,
    XGBoostHierarchicalModel,
    train_and_evaluate_ladder,
)
from tests.fixtures.synthetic_statcast import make_hierarchical_modeling_dataset

FAST_XGB_CFG = XGBHierarchyConfig(n_estimators=15, max_depth=3, learning_rate=0.1, n_jobs=1)


@pytest.fixture(scope="module")
def splits_2023_2026() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic chronological train (2023-24), val (2025), and test (2026) splits."""
    df = make_hierarchical_modeling_dataset(n_per_season=320, seed=42)
    return split_chronologically(df)


def test_outcome_targets_form_exact_partition(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """The 5 terminal outcome leaves must be mutually exclusive and collectively exhaustive."""
    train_df, _, _ = splits_2023_2026
    targets = extract_outcome_targets(train_df)

    leaf_sum = (
        targets.is_called_strike.astype(int)
        + targets.is_ball.astype(int)
        + targets.is_whiff.astype(int)
        + targets.is_foul.astype(int)
        + targets.is_bip.astype(int)
    )
    assert np.all(leaf_sum == 1)
    # BIP role targets can only be True when is_bip is True
    assert np.all(targets.is_gb <= targets.is_bip)
    assert np.all(targets.is_pu <= targets.is_bip)
    assert np.all(targets.is_hard_hit <= targets.is_bip)


def test_analytic_law_of_total_expectation_identity() -> None:
    """Verify combine_expected_run_value matches the exact algebraic expansion."""
    p_swing = np.array([0.4, 0.6])
    p_cs = np.array([0.3, 0.5])
    p_whiff = np.array([0.25, 0.2])
    p_bip = np.array([0.5, 0.4])
    e_bip = np.array([0.12, -0.05])
    rv_cs = np.array([-0.05, -0.20])
    rv_ball = np.array([0.04, 0.22])
    rv_whiff = np.array([-0.06, -0.24])
    rv_foul = np.array([-0.03, 0.0])

    got = combine_expected_run_value(
        p_swing=p_swing,
        p_called_strike_given_take=p_cs,
        p_whiff_given_swing=p_whiff,
        p_bip_given_contact=p_bip,
        e_dre_given_bip=e_bip,
        rv_called_strike=rv_cs,
        rv_ball=rv_ball,
        rv_whiff=rv_whiff,
        rv_foul=rv_foul,
    )

    expected = (
        (1.0 - p_swing) * p_cs * rv_cs
        + (1.0 - p_swing) * (1.0 - p_cs) * rv_ball
        + p_swing * p_whiff * rv_whiff
        + p_swing * (1.0 - p_whiff) * (1.0 - p_bip) * rv_foul
        + p_swing * (1.0 - p_whiff) * p_bip * e_bip
    )
    np.testing.assert_allclose(got, expected, atol=1e-15)


def test_probability_bounds_and_lte_identity_across_all_three_tiers(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """All 3 tiers must output valid probabilities in (0, 1), simplex leaves, and exact LTE."""
    train_df, val_df, test_df = splits_2023_2026

    tier0 = EmpiricalPriorModel().fit(train_df)
    tier1_shape = (
        LinearHierarchicalModel(feature_view="shape_only")
        .fit(train_df)
        .calibrate(val_df, method="platt")
    )
    tier1_full = (
        LinearHierarchicalModel(feature_view="full_context")
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )
    tier2_shape = (
        XGBoostHierarchicalModel(feature_view="shape_only", config=FAST_XGB_CFG)
        .fit(train_df)
        .calibrate(val_df, method="platt")
    )
    tier2_full = (
        XGBoostHierarchicalModel(feature_view="full_context", config=FAST_XGB_CFG)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )

    models: list[EmpiricalPriorModel | LinearHierarchicalModel | XGBoostHierarchicalModel] = [
        tier0,
        tier1_shape,
        tier1_full,
        tier2_shape,
        tier2_full,
    ]

    for model in models:
        preds = model.predict(test_df)

        # 1. Every binary head probability strictly within [PROB_CLIP_EPS, 1 - PROB_CLIP_EPS]
        for head in ALL_BINARY_HEADS:
            p = preds.head_prediction(head)
            assert p.shape == (len(test_df),)
            assert np.all(np.isfinite(p))
            assert np.all(p >= PROB_CLIP_EPS)
            assert np.all(p <= 1.0 - PROB_CLIP_EPS)

        # 2. 5 outcome leaves lie in [0, 1] and sum to 1.0 to machine precision
        leaves = preds.leaf_probabilities()
        leaf_total = np.zeros(len(test_df), dtype=np.float64)
        for prob_vec in leaves.values():
            assert np.all(prob_vec >= 0.0)
            assert np.all(prob_vec <= 1.0)
            leaf_total += prob_vec
        np.testing.assert_allclose(leaf_total, np.ones(len(test_df)), atol=1e-12)

        # 3. Exact Law of Total Expectation identity from predicted leaves & run-value table
        assert model._rv_table is not None
        rv_leaves = model._rv_table.lookup(test_df)
        reconstructed_re = (
            leaves["called_strike"] * rv_leaves["called_strike"]
            + leaves["ball"] * rv_leaves["ball"]
            + leaves["whiff"] * rv_leaves["whiff"]
            + leaves["foul"] * rv_leaves["foul"]
            + leaves["bip"] * preds.e_dre_given_bip
        )
        np.testing.assert_allclose(preds.expected_delta_re, reconstructed_re, atol=1e-12)


def test_dual_feature_views_separation_and_location_invariance(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Shape-Only ('Stuff') must exclude location/count/TTO and raw horizontal coordinates."""
    train_df, val_df, test_df = splits_2023_2026

    shape_frame = prepare_feature_frame(train_df, "shape_only")
    full_frame = prepare_feature_frame(train_df, "full_context")

    for forbidden_raw in ("pfx_x", "release_pos_x", "plate_x"):
        assert forbidden_raw not in shape_frame.columns
        assert forbidden_raw not in full_frame.columns

    context_only_cols = ("plate_x_arm", "plate_z", "balls", "strikes", "n_thruorder_pitcher")
    for col in context_only_cols:
        assert col not in shape_frame.columns
        assert col in full_frame.columns

    # Shape-Only conditional probabilities must be invariant to perturbing pitch location
    stuff_model = (
        XGBoostHierarchicalModel(feature_view="shape_only", config=FAST_XGB_CFG)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )
    preds_orig = stuff_model.predict(test_df)

    test_relocated = test_df.copy()
    test_relocated["plate_x_arm"] = 2.5
    test_relocated["plate_z"] = 4.2
    preds_relocated = stuff_model.predict(test_relocated)

    for head in ALL_BINARY_HEADS:
        np.testing.assert_array_equal(
            preds_orig.head_prediction(head),
            preds_relocated.head_prediction(head),
        )
    np.testing.assert_array_equal(preds_orig.e_dre_given_bip, preds_relocated.e_dre_given_bip)


def test_calibration_metric_formulas_exact() -> None:
    """Verify Log-Loss, Brier Score, and ECE on analytical closed-form cases."""
    y = np.array([0, 1, 0, 1], dtype=np.int8)
    p_half = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)

    assert compute_log_loss(y, p_half) == pytest.approx(math.log(2.0), abs=1e-12)
    assert compute_brier_score(y, p_half) == pytest.approx(0.25, abs=1e-12)
    assert compute_ece(y, p_half, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Perfectly confident & wrong probabilities must give high Brier and ECE ~ 1.0
    p_wrong = np.array([0.99, 0.01, 0.99, 0.01], dtype=np.float64)
    assert compute_brier_score(y, p_wrong) == pytest.approx(0.99**2, abs=1e-12)
    assert compute_ece(y, p_wrong, n_bins=10) == pytest.approx(0.99, abs=1e-12)


def test_chronological_split_isolation_enforced(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Fitting on 2025/2026, calibrating on non-2025, or evaluating on non-2026 must raise."""
    train_df, val_df, test_df = splits_2023_2026
    train_plus_val = pd.concat([train_df, val_df], ignore_index=True)

    # 1. Fit guards reject 2025/2026 across all 3 tiers
    with pytest.raises(ValueError, match="Chronological split violation"):
        EmpiricalPriorModel().fit(train_plus_val)

    with pytest.raises(ValueError, match="Chronological split violation"):
        LinearHierarchicalModel().fit(val_df)

    with pytest.raises(ValueError, match="Chronological split violation"):
        XGBoostHierarchicalModel(config=FAST_XGB_CFG).fit(test_df)

    # 2. Calibration guards reject 2023-2024 and 2026
    tier1 = LinearHierarchicalModel().fit(train_df)
    with pytest.raises(ValueError, match="Chronological split violation"):
        tier1.calibrate(train_df)
    with pytest.raises(ValueError, match="Chronological split violation"):
        tier1.calibrate(test_df)

    tier2 = XGBoostHierarchicalModel(config=FAST_XGB_CFG).fit(train_df)
    with pytest.raises(ValueError, match="Chronological split violation"):
        tier2.calibrate(train_df)
    with pytest.raises(ValueError, match="Chronological split violation"):
        tier2.calibrate(test_df)

    # 3. Evaluation guard rejects non-2026 by default
    with pytest.raises(ValueError, match="Chronological split violation"):
        evaluate_predictions(val_df, tier2.predict(val_df, calibrated=False))

    # 4. Invariance: perturbing 2026 targets never alters trained or calibrated predictions
    res_a = train_and_evaluate_ladder(
        train_df,
        val_df,
        test_df,
        xgb_config=FAST_XGB_CFG,
    )
    test_perturbed_outcomes = test_df.copy()
    test_perturbed_outcomes["delta_run_exp"] = 5.0
    test_perturbed_outcomes["description"] = "ball"
    res_b = train_and_evaluate_ladder(
        train_df,
        val_df,
        test_perturbed_outcomes,
        xgb_config=FAST_XGB_CFG,
    )
    np.testing.assert_allclose(
        res_a.tier2_full_context.predict(test_df).expected_delta_re,
        res_b.tier2_full_context.predict(test_df).expected_delta_re,
        atol=1e-15,
    )


def test_cli_train_saves_model_comparison_json(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Verify `bsa-pitch-mix train` trains all 3 tiers and writes model_comparison.json."""
    train_df, val_df, test_df = splits_2023_2026
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True)
    train_df.to_parquet(processed_dir / "statcast_train.parquet", engine="pyarrow", index=False)
    val_df.to_parquet(processed_dir / "statcast_val.parquet", engine="pyarrow", index=False)
    test_df.to_parquet(processed_dir / "statcast_test.parquet", engine="pyarrow", index=False)

    metrics_path = tmp_path / "artifacts" / "metrics" / "model_comparison.json"
    models_dir = tmp_path / "artifacts" / "models"

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train",
            "--processed-dir",
            str(processed_dir),
            "--metrics-path",
            str(metrics_path),
            "--models-dir",
            str(models_dir),
            "--calibration-method",
            "isotonic",
            "--n-estimators",
            "15",
            "--max-depth",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert metrics_path.exists()
    assert (models_dir / "tier2_xgboost_full_context.joblib").exists()
    assert (models_dir / "tier2_xgboost_shape_only.joblib").exists()
    assert (models_dir / "role_standardizer_2023_2024.joblib").exists()
    assert (models_dir / "state_weights_2023_2024.joblib").exists()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["train_seasons"] == [2023, 2024]
    assert payload["metadata"]["val_seasons"] == [2025]
    assert payload["metadata"]["test_seasons"] == [2026]

    expected_models = {
        "tier0_empirical_prior",
        "tier1_linear_shape_only",
        "tier1_linear_full_context",
        "tier2_xgboost_shape_only",
        "tier2_xgboost_full_context",
    }
    assert set(payload["models"].keys()) == expected_models

    for model_name in expected_models:
        entry = payload["models"][model_name]
        agg = entry["aggregate_primary_heads"]
        assert 0.0 < agg["log_loss"] < 5.0
        assert 0.0 <= agg["brier_score"] <= 1.0
        assert 0.0 <= agg["ece"] <= 1.0
        assert entry["expected_run_value"]["rmse"] >= 0.0
        for head in ALL_BINARY_HEADS:
            assert head in entry["heads"]
            assert "log_loss" in entry["heads"][head]
            assert "brier_score" in entry["heads"][head]
            assert "ece" in entry["heads"][head]


def test_xgboost_low_memory_defaults_and_float32_matrices(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """XGBoost defaults must use hist, n_jobs=4, and feed float32 matrices to estimators."""
    default_cfg = XGBHierarchyConfig()
    assert default_cfg.tree_method == "hist"
    assert default_cfg.n_jobs == 4

    train_df, _, test_df = splits_2023_2026
    x_full = prepare_feature_frame(train_df, "full_context")
    for col in ("release_speed", "pfx_x_arm", "plate_x_arm", "plate_z"):
        assert x_full[col].dtype == np.float32

    cfg = XGBHierarchyConfig(n_estimators=10, max_depth=3)
    model = XGBoostHierarchicalModel(feature_view="full_context", config=cfg).fit(train_df)

    swing_pipe = model._binary_models["swing"]
    clf = swing_pipe.named_steps["clf"]
    assert clf.tree_method == "hist"
    assert clf.n_jobs == 4

    transformed = swing_pipe[:-1].transform(prepare_feature_frame(test_df, "full_context"))
    assert transformed.dtype == np.float32

    bip_pipe = model._bip_regressor
    reg = bip_pipe.named_steps["reg"]
    assert reg.tree_method == "hist"
    assert reg.n_jobs == 4
    bip_transformed = bip_pipe[:-1].transform(prepare_feature_frame(test_df, "full_context"))
    assert bip_transformed.dtype == np.float32


def test_load_modeling_split_prunes_extra_columns(
    splits_2023_2026: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """load_modeling_split must read only modeling columns and ignore unused metadata/text."""
    train_df, _, _ = splits_2023_2026
    augmented = train_df.copy()
    augmented["des"] = "unused text column"
    augmented["player_name"] = "Gray, Sonny"
    augmented["events"] = "field_out"

    split_path = tmp_path / "statcast_train.parquet"
    augmented.to_parquet(split_path, engine="pyarrow", index=False)

    loaded = load_modeling_split(split_path)
    assert "des" not in loaded.columns
    assert "player_name" not in loaded.columns
    assert "events" not in loaded.columns
    assert "release_speed" in loaded.columns
    assert loaded["release_speed"].dtype == np.float32
    assert isinstance(loaded["pitch_type"].dtype, pd.CategoricalDtype)
