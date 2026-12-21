"""Unit tests for Phase 4: counterfactual optimization, 2025 tuning, 2026 backtest, case studies."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from bsa_pitch_mix.cli import app
from bsa_pitch_mix.config import (
    COUNT_BUCKETS,
    DEFAULT_GAMMA_TTO_GRID,
    DEFAULT_LAMBDA0_GRID,
    DEFAULT_MAX_NORM_ENTROPY,
    DEFAULT_MIN_NORM_ENTROPY,
    DEFAULT_TAU0_GRID,
    ROLE_FEATURE_NAMES,
    TEST_SEASONS,
    VAL_SEASONS,
)
from bsa_pitch_mix.data.preprocess import preprocess_splits
from bsa_pitch_mix.evaluation.backtest import (
    PitcherContext,
    SeasonEvaluationContext,
    TTOHyperparameters,
    assign_count_bucket,
    build_season_evaluation_context,
    calibrate_optimization_hyperparameters,
    compute_kl_divergence_safe,
    compute_l1_tv_distance,
    fit_ols_with_bootstrap,
    run_out_of_sample_backtest,
    solve_pitcher_state_weights,
)
from bsa_pitch_mix.evaluation.case_studies import generate_case_studies
from bsa_pitch_mix.models.hierarchy import (
    XGBHierarchyConfig,
    XGBoostHierarchicalModel,
    fit_training_role_standardizer,
    has_persisted_tier2_artifacts,
    load_tier2_artifacts,
    save_tier2_artifacts,
)
from bsa_pitch_mix.models.roles import PitcherSimilarityMatrix, compute_rbf_similarity_matrix
from tests.fixtures.synthetic_statcast import make_hierarchical_modeling_dataset


def _make_evaluation_splits(
    *,
    n_per_season: int = 800,
    seed: int = 42,
    omit_imanaga_in_2026: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build deterministic 2023–2026 preprocessed splits with archetypes, xwOBA, and names."""
    df = make_hierarchical_modeling_dataset(n_per_season=n_per_season, seed=seed)

    # Map the 8 synthetic pitcher IDs (100..107) to diverse archetypes & case-study names
    # 100..103 have inning=1 (Starters), 104..107 have inning=8 (Relievers)
    name_map = {
        100: "Gray, Sonny",
        101: "Webb, Logan",
        102: "Imanaga, Shota",
        103: "Wheeler, Zack",
        104: "Clase, Emmanuel",
        105: "Hader, Josh",
        106: "Rogers, Tyler",
        107: "Scott, Tanner",
    }
    # Give distinct fastball velocities & arm angles so all 8 exogenous archetypes appear
    velo_offsets = {
        100: -3.5,  # Finesse Starter
        101: -2.8,  # Finesse Starter
        102: -3.2,  # Finesse Starter
        103: +2.5,  # Power Starter
        104: +4.0,  # Power Reliever
        105: +2.8,  # Power Reliever
        106: -4.0,  # Finesse Reliever
        107: -2.5,  # Finesse Reliever
    }
    angle_map = {
        100: 48.0,
        101: 24.0,
        102: 46.0,
        103: 52.0,
        104: 49.0,
        105: 25.0,
        106: 18.0,
        107: 45.0,
    }

    work = df.copy()
    work["player_name"] = work["pitcher"].map(name_map).astype("string")
    for pid, offset in velo_offsets.items():
        mask = work["pitcher"] == pid
        work.loc[mask, "release_speed"] = work.loc[mask, "release_speed"] + offset
        work.loc[mask, "arm_angle"] = angle_map[pid]

    # Add realistic xwOBA values on BIP / terminal pitches
    rng = np.random.default_rng(seed + 100)
    is_terminal = work["description"].isin(["hit_into_play", "called_strike", "swinging_strike"])
    xwoba_vals = np.where(
        is_terminal,
        np.clip(
            0.30
            + 0.35 * work["delta_run_exp"].to_numpy(dtype=float)
            + rng.normal(0, 0.05, len(work)),
            0.0,
            1.5,
        ),
        np.nan,
    )
    work["estimated_woba_using_speedangle"] = xwoba_vals.astype(np.float32)

    # Optionally simulate Imanaga missing 2026 threshold (injury) while qualifying in 2025
    if omit_imanaga_in_2026:
        drop_mask = (work["game_year"] == 2026) & (work["pitcher"] == 102)
        work = work.loc[~drop_mask].reset_index(drop=True)

    splits = preprocess_splits(work)
    return splits.train, splits.val, splits.test


# ---------------------------------------------------------------------------
# 1. KL / L1 Metric Identities & Count Bucket Partition
# ---------------------------------------------------------------------------
def test_kl_and_l1_metric_identities_and_zero_log_zero() -> None:
    """KL and L1 must be exact 0 at equality and handle 0 log 0 safely without NaN/Inf."""
    w = np.array([0.45, 0.30, 0.25], dtype=np.float64)
    assert compute_kl_divergence_safe(w, w) == 0.0
    assert compute_l1_tv_distance(w, w) == 0.0

    # Zero entries in w_obs: 0 * log(0 / w_star) == 0
    w_obs_sparse = np.array([0.0, 0.6, 0.4], dtype=np.float64)
    w_star = np.array([0.2, 0.5, 0.3], dtype=np.float64)
    expected_kl = 0.6 * np.log(0.6 / 0.5) + 0.4 * np.log(0.4 / 0.3)
    expected_l1 = 0.5 * (abs(0.0 - 0.2) + abs(0.6 - 0.5) + abs(0.4 - 0.3))
    assert compute_kl_divergence_safe(w_obs_sparse, w_star) == pytest.approx(expected_kl, abs=1e-14)
    assert compute_l1_tv_distance(w_obs_sparse, w_star) == pytest.approx(expected_l1, abs=1e-14)

    # Identical sparse vector (0 in both w_obs and w_star) -> exact 0.0
    assert compute_kl_divergence_safe(w_obs_sparse, w_obs_sparse) == 0.0
    assert compute_l1_tv_distance(w_obs_sparse, w_obs_sparse) == 0.0

    # Boundary w_star with zero entry where w_obs > 0 remains finite (no inf/nan)
    w_vertex = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    kl_vertex = compute_kl_divergence_safe(w_obs_sparse, w_vertex)
    assert np.isfinite(kl_vertex) and kl_vertex > 0.0
    assert 0.0 <= compute_l1_tv_distance(w_obs_sparse, w_vertex) <= 1.0


def test_assign_count_bucket_partitions_all_twelve_counts() -> None:
    """All 12 legal (balls, strikes) pairs must map cleanly to the 4 strategic buckets."""
    pairs = [(b, s) for b in range(4) for s in range(3)]
    balls = np.array([p[0] for p in pairs])
    strikes = np.array([p[1] for p in pairs])
    buckets = assign_count_bucket(balls, strikes)

    mapping = dict(zip(pairs, buckets.tolist(), strict=True))
    assert set(mapping.values()) == set(COUNT_BUCKETS)
    assert mapping[(0, 0)] == "even"
    assert mapping[(1, 1)] == "even"
    assert mapping[(0, 1)] == "ahead"
    for c in ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1)):
        assert mapping[c] == "behind"
    for c in ((0, 2), (1, 2), (2, 2), (3, 2)):
        assert mapping[c] == "two_strike"


# ---------------------------------------------------------------------------
# 2. Bootstrap CI Determinism
# ---------------------------------------------------------------------------
def test_bootstrap_ols_determinism_and_interaction_schema() -> None:
    """Fixed-seed bootstrap CIs and p-values must be bit-for-bit reproducible."""
    rng = np.random.default_rng(7)
    n = 60
    stuff = rng.normal(0.0, 1.2, size=n)
    gap = rng.uniform(0.05, 0.65, size=n)
    is_finesse = np.arange(n) % 2 == 0
    is_starter = np.arange(n) % 3 != 0
    is_high = np.arange(n) % 4 < 2
    rv = (
        0.5 * stuff
        + 1.8 * gap
        + 1.2 * gap * is_finesse.astype(float)
        + rng.normal(0.0, 0.3, size=n)
    )

    df = pd.DataFrame(
        {
            "rv_per_100": rv,
            "stuff_proxy": stuff,
            "optimality_gap_kl": gap,
            "role": np.where(is_starter, "Starter", "Reliever"),
            "velo_tier": np.where(is_finesse, "Finesse", "Power"),
            "slot_tier": np.where(is_high, "High Slot", "Mid/Low Slot"),
        }
    )

    res_a = fit_ols_with_bootstrap(
        df,
        target_col="rv_per_100",
        gap_col="optimality_gap_kl",
        include_interaction=True,
        n_bootstrap=300,
        seed=42,
    )
    res_b = fit_ols_with_bootstrap(
        df,
        target_col="rv_per_100",
        gap_col="optimality_gap_kl",
        include_interaction=True,
        n_bootstrap=300,
        seed=42,
    )
    assert res_a == res_b
    assert "optimality_gap_kl_x_is_finesse" in res_a["coefficients"]
    for stats in res_a["coefficients"].values():
        assert stats["ci_95_low"] <= stats["ci_95_high"]
        assert 0.0 < stats["p_value"] <= 1.0
        assert stats["bootstrap_se"] >= 0.0


# ---------------------------------------------------------------------------
# 3. Zero-Leakage 2025 Calibration Isolation, Persistence, 2026 Backtest & Case Studies
# ---------------------------------------------------------------------------
def test_zero_leakage_calibration_backtest_ablation_and_case_studies(tmp_path: Path) -> None:
    """Verify zero-leakage tuning, persistence, KKT < 1e-7, 4-way ablation, and case studies."""
    train_df, val_df, test_df = _make_evaluation_splits(
        n_per_season=960, seed=42, omit_imanaga_in_2026=True
    )

    fast_cfg = XGBHierarchyConfig(n_estimators=15, max_depth=3, learning_rate=0.1, n_jobs=2)
    tier2_full = (
        XGBoostHierarchicalModel(feature_view="full_context", config=fast_cfg)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )
    tier2_shape = (
        XGBoostHierarchicalModel(feature_view="shape_only", config=fast_cfg)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )

    # Fit 2023-2024 RoleStandardizer & verify joblib persistence roundtrip
    role_std, state_weights = fit_training_role_standardizer(
        train_df, tier2_full, min_pitch_count=10
    )
    models_dir = tmp_path / "models"
    assert not has_persisted_tier2_artifacts(models_dir)
    save_tier2_artifacts(tier2_full, tier2_shape, role_std, state_weights, models_dir=models_dir)
    assert has_persisted_tier2_artifacts(models_dir)
    loaded = load_tier2_artifacts(models_dir)

    # Build 2025 validation & 2026 test evaluation contexts (using synthetic volume thresholds)
    val_ctx = build_season_evaluation_context(
        val_df,
        loaded.tier2_full_context,
        loaded.tier2_shape_only,
        loaded.role_standardizer,
        state_weights=loaded.state_weights,
        allowed_seasons=VAL_SEASONS,
        min_starter_pitches=50,
        min_reliever_pitches=50,
        min_pitch_type_count=5,
    )
    test_ctx = build_season_evaluation_context(
        test_df,
        loaded.tier2_full_context,
        loaded.tier2_shape_only,
        loaded.role_standardizer,
        state_weights=loaded.state_weights,
        allowed_seasons=TEST_SEASONS,
        min_starter_pitches=50,
        min_reliever_pitches=50,
        min_pitch_type_count=5,
    )
    assert len(val_ctx.pitchers) == 8
    assert len(test_ctx.pitchers) == 7  # Imanaga omitted in 2026

    # Chronological isolation guards: cannot tune on 2026, cannot backtest on 2025
    with pytest.raises(ValueError, match="Chronological split violation"):
        calibrate_optimization_hyperparameters(test_ctx)

    dummy_params = TTOHyperparameters(0.02, 0.02, 0.25)
    with pytest.raises(ValueError, match="Chronological split violation"):
        run_out_of_sample_backtest(val_ctx, dummy_params, n_bootstrap=50)

    # Tune strictly on 2025 via Inverse Convex Optimization
    cal = calibrate_optimization_hyperparameters(
        val_ctx,
        lambda0_grid=(0.005, 0.02),
        tau0_grid=(0.003, 0.012),
        gamma_tto_grid=(0.0, 0.25),
        output_path=tmp_path / "calibrated_params.json",
    )
    assert cal.val_seasons == (2025,)
    assert cal.selected_max_kkt_residual < 1e-7
    assert cal.median_value_spread_per_state > 0.0
    assert cal.n_top_quartile_pitchers >= 1
    assert (tmp_path / "calibrated_params.json").exists()

    # Run frozen 2026 out-of-sample backtest + 4-way ablation + controlled_k regressions
    bt_json = tmp_path / "backtest_2026.json"
    bt_csv = tmp_path / "pitcher_optimality_2026.csv"
    bt = run_out_of_sample_backtest(
        test_ctx,
        cal.selected_params,
        calibration_summary=cal.to_summary_dict(),
        n_bootstrap=200,
        seed=42,
        metrics_output_path=bt_json,
        pitcher_csv_path=bt_csv,
    )
    assert bt.max_kkt_residual < 1e-7
    assert bt_json.exists()
    assert bt_csv.exists()

    report = json.loads(bt_json.read_text(encoding="utf-8"))
    assert report["metadata"]["test_seasons"] == [2026]
    assert report["metadata"]["max_kkt_stationarity_residual"] < 1e-7
    assert report["metadata"]["median_value_spread_per_state"] == pytest.approx(
        cal.median_value_spread_per_state, abs=1e-12
    )
    assert report["metadata"]["calibration_2025_summary"]["objective"] == (
        "inverse_convex_optimization_top_quartile_kl"
    )
    assert set(report["ablation"].keys()) == {
        "unregularized_lp",
        "entropy_only",
        "similarity_only",
        "full_pitch_role_optimizer",
    }
    for arm_name, arm in report["ablation"].items():
        assert arm["max_kkt_residual"] < 1e-7, f"Ablation {arm_name} failed KKT tolerance"

    assert "rv_per_100_base" in report["regressions"]
    assert "rv_per_100_interaction" in report["regressions"]
    assert "rv_per_100_controlled_k" in report["regressions"]
    assert "n_pitch_types" in report["regressions"]["rv_per_100_controlled_k"]["coefficients"]
    assert report["regressions"]["xwoba_base"] is not None
    assert report["regressions"]["xwoba_interaction"] is not None
    assert report["regressions"]["xwoba_controlled_k"] is not None
    assert "n_pitch_types" in report["regressions"]["xwoba_controlled_k"]["coefficients"]

    # Case studies: Gray & Webb in 2026, Imanaga via 2025 fallback, plus Power Reliever
    cs_path = tmp_path / "case_studies_2026.json"
    cs_payload = generate_case_studies(
        test_ctx,
        cal.selected_params,
        val_context=val_ctx,
        output_path=cs_path,
    )
    assert cs_path.exists()
    studies = cs_payload["case_studies"]
    assert len(studies) == 4
    by_target = {s["target_label"]: s for s in studies}

    assert by_target["Gray, Sonny"]["status"] == "qualified_2026"
    assert by_target["Webb, Logan"]["status"] == "qualified_2026"
    assert by_target["Imanaga, Shota"]["status"] == "fallback_2025_validation"
    assert by_target["Top Power Reliever (2026)"]["role"] == "Reliever"
    assert by_target["Top Power Reliever (2026)"]["velo_tier"] == "Power"

    for entry in studies:
        assert entry["max_kkt_residual"] < 1e-7
        assert entry["similarity_matrix"]["is_psd"] is True
        assert entry["similarity_matrix"]["min_eigenvalue"] >= -1e-10
        assert set(entry["by_count_bucket"].keys()) == set(COUNT_BUCKETS)
        assert set(entry["by_platoon"].keys()) == {"opposite_hand", "same_hand"}
        assert set(entry["overall_observed_usage"].keys()) == set(entry["pitch_types"])
        assert set(entry["overall_optimal_usage"].keys()) == set(entry["pitch_types"])
        assert sum(entry["overall_observed_usage"].values()) == pytest.approx(1.0, abs=1e-9)
        assert sum(entry["overall_optimal_usage"].values()) == pytest.approx(1.0, abs=1e-9)
        for pt in entry["pitch_types"]:
            assert set(entry["functional_role_vectors"][pt]["raw"].keys()) == set(
                ROLE_FEATURE_NAMES
            )


def test_inverse_optimization_recovers_top_quartile_params_and_enforces_entropy_band() -> None:
    """Verify inverse optimization minimizes top-quartile KL and rejects vertex/uniform collapse."""
    assert DEFAULT_LAMBDA0_GRID == (0.002, 0.005, 0.01, 0.02, 0.04)
    assert DEFAULT_TAU0_GRID == (0.001, 0.003, 0.006, 0.012, 0.025)
    assert DEFAULT_GAMMA_TTO_GRID == (0.0, 0.25, 0.5)
    assert DEFAULT_MIN_NORM_ENTROPY == 0.55
    assert DEFAULT_MAX_NORM_ENTROPY == 0.90

    # Construct a controlled 8-pitcher 2025 cohort where the top-quartile (2 best RV/100)
    # pitchers throw the exact optimal mix of (lambda0=0.01, tau0=0.006, gamma_tto=0.25),
    # while the remaining 6 pitchers throw uniform mixes.
    true_params = TTOHyperparameters(lambda0=0.01, tau0=0.006, gamma_tto=0.25)
    z_mat = np.array(
        [
            [1.2, 0.5, -0.4, 0.2, 0.3, -0.1],
            [-0.8, 0.9, 1.1, -0.5, -0.2, 0.6],
            [-0.4, -0.6, 0.2, 1.3, -0.8, 0.4],
            [0.3, -1.1, -0.7, -0.9, 1.0, -0.7],
        ],
        dtype=np.float64,
    )
    gram, sigma, psd = compute_rbf_similarity_matrix(z_mat)
    ptypes = ("FF", "SL", "SI", "CH")
    states = (("ahead", 1, 1), ("even", 0, 2), ("two_strike", 1, 3))
    v_map = {
        ("ahead", 1, 1): np.array([-0.018, -0.008, -0.002, 0.006], dtype=np.float64),
        ("even", 0, 2): np.array([-0.010, -0.014, 0.001, 0.009], dtype=np.float64),
        ("two_strike", 1, 3): np.array([-0.006, -0.022, 0.004, 0.012], dtype=np.float64),
    }

    # Precompute the true optimal mix for the top-quartile pitchers
    template_sim = PitcherSimilarityMatrix(
        pitcher=1,
        pitch_types=ptypes,
        pitch_counts=(200, 150, 100, 80),
        role_vectors=z_mat,
        similarity_vectors=z_mat,
        gram_matrix=gram,
        sigma=sigma,
        psd_check=psd,
    )
    dummy_ctx = PitcherContext(
        pitcher=1,
        player_name="Elite, Pitcher",
        season=2025,
        role="Starter",
        velo_tier="Finesse",
        slot_tier="High Slot",
        archetype="Starter | Finesse | High Slot",
        n_pitches=530,
        n_qualified_pitches=530,
        rv_per_100=-2.0,
        xwoba=0.280,
        stuff_proxy=-0.5,
        similarity=template_sim,
        raw_role_vectors={pt: {c: 0.5 for c in ROLE_FEATURE_NAMES} for pt in ptypes},
        z_role_vectors={pt: {c: 0.0 for c in ROLE_FEATURE_NAMES} for pt in ptypes},
        v_by_state=v_map,
        w_obs_by_state={st: np.full(4, 0.25) for st in states},
        state_counts={st: 100 for st in states},
        state_probs={st: 1.0 / 3.0 for st in states},
    )
    true_w_by_state, _ = solve_pitcher_state_weights(dummy_ctx, true_params, states=states)

    pitchers: dict[int, PitcherContext] = {}
    for idx in range(8):
        pid = 200 + idx
        is_top_q = idx < 2  # bottom 25% of rv_per_100
        rv_val = -2.5 + 0.2 * idx if is_top_q else 0.5 + 0.3 * idx
        w_obs = true_w_by_state if is_top_q else {st: np.full(4, 0.25) for st in states}
        sim = PitcherSimilarityMatrix(
            pitcher=pid,
            pitch_types=ptypes,
            pitch_counts=(200, 150, 100, 80),
            role_vectors=z_mat,
            similarity_vectors=z_mat,
            gram_matrix=gram,
            sigma=sigma,
            psd_check=psd,
        )
        pitchers[pid] = PitcherContext(
            pitcher=pid,
            player_name=f"Pitcher, Test{idx}",
            season=2025,
            role="Starter" if idx < 4 else "Reliever",
            velo_tier="Finesse" if idx % 2 == 0 else "Power",
            slot_tier="High Slot" if idx % 4 < 2 else "Mid/Low Slot",
            archetype="Starter | Finesse | High Slot",
            n_pitches=530,
            n_qualified_pitches=530,
            rv_per_100=rv_val,
            xwoba=0.310,
            stuff_proxy=0.0,
            similarity=sim,
            raw_role_vectors={pt: {c: 0.5 for c in ROLE_FEATURE_NAMES} for pt in ptypes},
            z_role_vectors={pt: {c: 0.0 for c in ROLE_FEATURE_NAMES} for pt in ptypes},
            v_by_state=v_map,
            w_obs_by_state=w_obs,
            state_counts={st: 100 for st in states},
            state_probs={st: 1.0 / 3.0 for st in states},
        )

    val_ctx = SeasonEvaluationContext(
        seasons=(2025,),
        pitchers=pitchers,
        role_profiles=pd.DataFrame(),
    )

    cal = calibrate_optimization_hyperparameters(
        val_ctx,
        lambda0_grid=(0.002, 0.01),
        tau0_grid=(0.0005, 0.006, 0.50),  # includes vertex collapse & uniform collapse!
        gamma_tto_grid=(0.0, 0.25),
    )

    # Exact recovery of top-quartile parameters inside the [0.55, 0.90] entropy band
    assert cal.selected_params == true_params
    assert cal.selected_top_quartile_mean_kl < 1e-10
    assert (
        DEFAULT_MIN_NORM_ENTROPY <= cal.selected_mean_normalized_entropy <= DEFAULT_MAX_NORM_ENTROPY
    )
    assert cal.selected_max_kkt_residual < 1e-7
    assert cal.n_top_quartile_pitchers == 2
    assert cal.median_value_spread_per_state == pytest.approx(0.024, abs=1e-12)

    # Verify both degeneracy guards fired accurately
    reasons = {c.degeneracy_reason for c in cal.candidates}
    assert "vertex_collapse" in reasons
    assert "uniform_collapse" in reasons


def test_cli_optimize_and_backtest_end_to_end(tmp_path: Path) -> None:
    """Verify CLI `train` -> `optimize` -> `backtest` runs cleanly from persisted models."""
    train_df, val_df, test_df = _make_evaluation_splits(
        n_per_season=960, seed=99, omit_imanaga_in_2026=False
    )
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    metrics_dir = tmp_path / "metrics"
    processed_dir.mkdir(parents=True)

    train_df.to_parquet(processed_dir / "statcast_train.parquet", engine="pyarrow", index=False)
    val_df.to_parquet(processed_dir / "statcast_val.parquet", engine="pyarrow", index=False)
    test_df.to_parquet(processed_dir / "statcast_test.parquet", engine="pyarrow", index=False)

    runner = CliRunner()

    # 1. Train & persist models
    train_res = runner.invoke(
        app,
        [
            "train",
            "--processed-dir",
            str(processed_dir),
            "--metrics-path",
            str(metrics_dir / "model_comparison.json"),
            "--models-dir",
            str(models_dir),
            "--n-estimators",
            "15",
            "--max-depth",
            "3",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    assert has_persisted_tier2_artifacts(models_dir)

    # 2. Optimize (2025 validation calibration)
    params_path = metrics_dir / "calibrated_optimization_params_2025.json"
    opt_res = runner.invoke(
        app,
        [
            "optimize",
            "--processed-dir",
            str(processed_dir),
            "--models-dir",
            str(models_dir),
            "--params-path",
            str(params_path),
            "--min-starter-pitches",
            "50",
            "--min-reliever-pitches",
            "50",
            "--min-pitch-type-count",
            "5",
        ],
    )
    assert opt_res.exit_code == 0, opt_res.output
    assert params_path.exists()

    # 3. Backtest (2026 OOS + ablation + case studies)
    bt_path = metrics_dir / "backtest_2026.json"
    csv_path = metrics_dir / "pitcher_optimality_2026.csv"
    cs_path = metrics_dir / "case_studies_2026.json"
    bt_res = runner.invoke(
        app,
        [
            "backtest",
            "--processed-dir",
            str(processed_dir),
            "--models-dir",
            str(models_dir),
            "--params-path",
            str(params_path),
            "--metrics-path",
            str(bt_path),
            "--pitcher-csv-path",
            str(csv_path),
            "--case-studies-path",
            str(cs_path),
            "--n-bootstrap",
            "100",
            "--min-starter-pitches",
            "50",
            "--min-reliever-pitches",
            "50",
            "--min-pitch-type-count",
            "5",
        ],
    )
    assert bt_res.exit_code == 0, bt_res.output
    assert bt_path.exists()
    assert csv_path.exists()
    assert cs_path.exists()
