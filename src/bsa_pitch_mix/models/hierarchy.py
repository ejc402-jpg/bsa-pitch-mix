"""Tier 2 calibrated XGBoost conditional probability hierarchy and 3-tier ladder runner."""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from bsa_pitch_mix.config import (
    ALL_BINARY_HEADS,
    ECE_NUM_BINS,
    MIN_PITCH_TYPE_COUNT,
    MODELS_DIR,
    PHYSICAL_SIMILARITY_COLUMNS,
    RANDOM_SEED,
    ROLE_FEATURE_NAMES,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from bsa_pitch_mix.models.baselines import (
    CalibrationMethod,
    ConstantBinaryModel,
    ConstantRegressorModel,
    CountRunValueTable,
    EmpiricalPriorModel,
    FeatureView,
    Float32Caster,
    FloatArray,
    HierarchicalPredictions,
    LinearHierarchicalModel,
    ProbabilityCalibrator,
    build_feature_transformer,
    clip_probabilities,
    combine_expected_run_value,
    evaluate_predictions,
    extract_outcome_targets,
    prepare_feature_frame,
    validate_season_split,
)
from bsa_pitch_mix.models.roles import (
    RoleStandardizer,
    compute_functional_role_profiles,
    compute_state_weights,
)


@dataclass(frozen=True)
class XGBHierarchyConfig:
    """Hyperparameters for Tier 2 XGBoost conditional classifiers and BIP regressor."""

    n_estimators: int = 200
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    tree_method: str = "hist"
    random_state: int = RANDOM_SEED
    n_jobs: int = 4


class XGBoostHierarchicalModel:
    """Tier 2 calibrated XGBoost conditional pitch-outcome probability tree.

    Models:
      1. P(swing | p, s)                    — all pitches
      2. P(called_strike | take, p, s)      — taken pitches only
      3. P(whiff | swing, p, s)             — swung pitches only
      4. P(bip | contact, p, s)             — non-whiff swings (BIP vs. foul)
      5. E[delta_RE_bip | bip, p, s]        — regression on delta_run_exp
      6. P(GB | bip, p, s)                  — ground-ball role head
      7. P(PU | bip, p, s)                  — pop-up role head
      8. P(HardHit | bip, p, s)             — hard-hit (>= 95 mph EV) role head

    Combines heads 1–5 via the Law of Total Expectation into expected run value
    ``E[delta_RE | p, s]``. Supports both ``"shape_only"`` ("Stuff") and
    ``"full_context"`` feature views, fits strictly on 2023–2024, and calibrates
    probabilities strictly on 2025.
    """

    tier: int = 2

    def __init__(
        self,
        *,
        feature_view: FeatureView = "full_context",
        config: XGBHierarchyConfig | None = None,
    ) -> None:
        if feature_view not in ("shape_only", "full_context"):
            raise ValueError(f"Unsupported feature_view '{feature_view}'.")
        self.feature_view: FeatureView = feature_view
        self.config: XGBHierarchyConfig = config or XGBHierarchyConfig()

        self._binary_models: dict[str, Any] = {}
        self._bip_regressor: Any = None
        self._rv_table: CountRunValueTable | None = None
        self._calibrators: dict[str, ProbabilityCalibrator] = {}
        self.fitted_seasons: tuple[int, ...] = ()
        self.calibrated_seasons: tuple[int, ...] = ()
        self.calibration_method: CalibrationMethod | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True once all XGBoost heads and terminal run values are fitted."""
        return self._rv_table is not None and self._bip_regressor is not None

    @property
    def is_calibrated(self) -> bool:
        """Return True once all 7 binary heads have 2025 validation calibrators."""
        return len(self._calibrators) == len(ALL_BINARY_HEADS)

    def _make_classifier(self) -> XGBClassifier:
        cfg = self.config
        return XGBClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            min_child_weight=cfg.min_child_weight,
            reg_lambda=cfg.reg_lambda,
            tree_method=cfg.tree_method,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )

    def _make_regressor(self) -> XGBRegressor:
        cfg = self.config
        return XGBRegressor(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            min_child_weight=cfg.min_child_weight,
            reg_lambda=cfg.reg_lambda,
            tree_method=cfg.tree_method,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
    ) -> XGBoostHierarchicalModel:
        """Fit all XGBoost conditional heads strictly on training seasons (2023–2024)."""
        self.fitted_seasons = validate_season_split(
            train_df, allowed_seasons, "XGBoostHierarchicalModel.fit"
        )
        targets = extract_outcome_targets(train_df)
        self._rv_table = CountRunValueTable.fit(train_df, targets)
        x_all = prepare_feature_frame(train_df, self.feature_view, numeric_dtype=np.float32)

        self._binary_models = {}
        for head in ALL_BINARY_HEADS:
            mask, y_target = targets.head_mask_and_target(head)
            x_sub = x_all if bool(np.all(mask)) else x_all.loc[mask]
            y_sub = y_target[mask]
            if len(y_sub) == 0:
                self._binary_models[head] = ConstantBinaryModel(0.5)
            elif len(np.unique(y_sub)) < 2:
                self._binary_models[head] = ConstantBinaryModel(float(np.mean(y_sub)))
            else:
                pipe = Pipeline(
                    steps=[
                        (
                            "preprocess",
                            build_feature_transformer(
                                self.feature_view,
                                scale_numeric=False,
                                output_dtype=np.float32,
                            ),
                        ),
                        ("to_float32", Float32Caster()),
                        ("clf", self._make_classifier()),
                    ]
                )
                pipe.fit(x_sub, y_sub)
                self._binary_models[head] = pipe

        bip_mask = targets.is_bip & np.isfinite(targets.delta_run_exp)
        x_bip = x_all.loc[bip_mask]
        y_bip = targets.delta_run_exp[bip_mask].astype(np.float32)
        if len(y_bip) < 2:
            mean_val = float(np.mean(y_bip)) if len(y_bip) == 1 else 0.0
            self._bip_regressor = ConstantRegressorModel(mean_val)
        else:
            reg_pipe = Pipeline(
                steps=[
                    (
                        "preprocess",
                        build_feature_transformer(
                            self.feature_view,
                            scale_numeric=False,
                            output_dtype=np.float32,
                        ),
                    ),
                    ("to_float32", Float32Caster()),
                    ("reg", self._make_regressor()),
                ]
            )
            reg_pipe.fit(x_bip, y_bip)
            self._bip_regressor = reg_pipe

        del x_all, x_bip, y_bip
        gc.collect()

        self._calibrators = {}
        self.calibrated_seasons = ()
        self.calibration_method = None
        return self

    def calibrate(
        self,
        val_df: pd.DataFrame,
        *,
        method: CalibrationMethod = "isotonic",
        allowed_seasons: tuple[int, ...] = VAL_SEASONS,
    ) -> XGBoostHierarchicalModel:
        """Fit post-hoc probability calibrators strictly on validation split (2025)."""
        if not self.is_fitted:
            raise RuntimeError("XGBoostHierarchicalModel must be fitted before calibrate().")
        self.calibrated_seasons = validate_season_split(
            val_df, allowed_seasons, "XGBoostHierarchicalModel.calibrate"
        )

        targets = extract_outcome_targets(val_df)
        raw_preds = self.predict(val_df, calibrated=False)

        calibrators: dict[str, ProbabilityCalibrator] = {}
        for head in ALL_BINARY_HEADS:
            mask, y_target = targets.head_mask_and_target(head)
            cal = ProbabilityCalibrator(method=method)
            cal.fit(raw_preds.head_prediction(head)[mask], y_target[mask])
            calibrators[head] = cal

        self._calibrators = calibrators
        self.calibration_method = method
        return self

    def predict(self, df: pd.DataFrame, *, calibrated: bool = True) -> HierarchicalPredictions:
        """Predict conditional probabilities and Law of Total Expectation run values."""
        if not self.is_fitted or self._rv_table is None:
            raise RuntimeError("XGBoostHierarchicalModel must be fitted before calling predict().")

        x_all = prepare_feature_frame(df, self.feature_view, numeric_dtype=np.float32)
        probs: dict[str, FloatArray] = {}
        for head in ALL_BINARY_HEADS:
            raw_p = np.asarray(
                self._binary_models[head].predict_proba(x_all)[:, 1],
                dtype=np.float64,
            )
            raw_p = clip_probabilities(raw_p)
            if calibrated and head in self._calibrators:
                probs[head] = self._calibrators[head].transform(raw_p)
            else:
                probs[head] = raw_p

        e_dre_bip = np.asarray(self._bip_regressor.predict(x_all), dtype=np.float64)
        rv_leaves = self._rv_table.lookup(df)

        expected_re = combine_expected_run_value(
            p_swing=probs["swing"],
            p_called_strike_given_take=probs["called_strike"],
            p_whiff_given_swing=probs["whiff"],
            p_bip_given_contact=probs["bip"],
            e_dre_given_bip=e_dre_bip,
            rv_called_strike=rv_leaves["called_strike"],
            rv_ball=rv_leaves["ball"],
            rv_whiff=rv_leaves["whiff"],
            rv_foul=rv_leaves["foul"],
        )

        return HierarchicalPredictions(
            p_swing=probs["swing"],
            p_called_strike_given_take=probs["called_strike"],
            p_whiff_given_swing=probs["whiff"],
            p_bip_given_contact=probs["bip"],
            e_dre_given_bip=e_dre_bip,
            p_gb_given_bip=probs["gb"],
            p_pu_given_bip=probs["pu"],
            p_hard_hit_given_bip=probs["hard_hit"],
            expected_delta_re=expected_re,
        )


# ---------------------------------------------------------------------------
# 3-Tier Baseline Ladder Training, Calibration & Out-of-Sample Evaluation
# ---------------------------------------------------------------------------
@dataclass
class LadderComparisonResult:
    """Trained 3-tier model ladder and out-of-sample 2026 evaluation report."""

    report: dict[str, Any]
    tier0: EmpiricalPriorModel
    tier1_shape_only: LinearHierarchicalModel
    tier1_full_context: LinearHierarchicalModel
    tier2_shape_only: XGBoostHierarchicalModel
    tier2_full_context: XGBoostHierarchicalModel


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC-8259 JSON serialization."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def train_and_evaluate_ladder(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    calibration_method: CalibrationMethod = "isotonic",
    xgb_config: XGBHierarchyConfig | None = None,
    n_bins: int = ECE_NUM_BINS,
    metrics_output_path: Path | None = None,
) -> LadderComparisonResult:
    """Train Tier 0/1/2 models on 2023–2024, calibrate on 2025, and evaluate on 2026.

    Evaluates both Shape-Only ("Stuff") and Full Context views for Tier 1 and Tier 2,
    logging Log-Loss, Brier Score, ECE, and expected run-value RMSE/MAE.
    """
    train_seasons = validate_season_split(
        train_df, TRAIN_SEASONS, "train_and_evaluate_ladder:train"
    )
    val_seasons = validate_season_split(val_df, VAL_SEASONS, "train_and_evaluate_ladder:val")
    test_seasons = validate_season_split(test_df, TEST_SEASONS, "train_and_evaluate_ladder:test")

    # Tier 0: empirical (count, pitch_type) prior
    tier0 = EmpiricalPriorModel().fit(train_df)
    tier0_test = evaluate_predictions(test_df, tier0.predict(test_df), n_bins=n_bins)

    # Tier 1: regularized Logistic / Ridge (Shape-Only and Full Context)
    tier1_shape = (
        LinearHierarchicalModel(feature_view="shape_only")
        .fit(train_df)
        .calibrate(val_df, method=calibration_method)
    )
    gc.collect()
    tier1_full = (
        LinearHierarchicalModel(feature_view="full_context")
        .fit(train_df)
        .calibrate(val_df, method=calibration_method)
    )
    gc.collect()

    # Tier 2: calibrated XGBoost hierarchy (Shape-Only and Full Context)
    tier2_shape = (
        XGBoostHierarchicalModel(feature_view="shape_only", config=xgb_config)
        .fit(train_df)
        .calibrate(val_df, method=calibration_method)
    )
    gc.collect()
    tier2_full = (
        XGBoostHierarchicalModel(feature_view="full_context", config=xgb_config)
        .fit(train_df)
        .calibrate(val_df, method=calibration_method)
    )
    gc.collect()

    models_report: dict[str, Any] = {
        "tier0_empirical_prior": {
            "tier": 0,
            "feature_view": tier0.feature_view,
            "calibrated": False,
            **tier0_test,
        },
    }

    calibrated_specs: list[tuple[str, LinearHierarchicalModel | XGBoostHierarchicalModel]] = [
        ("tier1_linear_shape_only", tier1_shape),
        ("tier1_linear_full_context", tier1_full),
        ("tier2_xgboost_shape_only", tier2_shape),
        ("tier2_xgboost_full_context", tier2_full),
    ]
    for name, model in calibrated_specs:
        cal_eval = evaluate_predictions(
            test_df, model.predict(test_df, calibrated=True), n_bins=n_bins
        )
        raw_eval = evaluate_predictions(
            test_df, model.predict(test_df, calibrated=False), n_bins=n_bins
        )
        models_report[name] = {
            "tier": model.tier,
            "feature_view": model.feature_view,
            "calibrated": model.is_calibrated,
            "calibration_method": model.calibration_method,
            **cal_eval,
            "uncalibrated_aggregate_primary_heads": raw_eval["aggregate_primary_heads"],
        }

    report: dict[str, Any] = _sanitize_for_json(
        {
            "metadata": {
                "train_seasons": list(train_seasons),
                "val_seasons": list(val_seasons),
                "test_seasons": list(test_seasons),
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "n_test": int(len(test_df)),
                "calibration_method": calibration_method,
                "ece_num_bins": n_bins,
            },
            "models": models_report,
        }
    )

    if metrics_output_path is not None:
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return LadderComparisonResult(
        report=report,
        tier0=tier0,
        tier1_shape_only=tier1_shape,
        tier1_full_context=tier1_full,
        tier2_shape_only=tier2_shape,
        tier2_full_context=tier2_full,
    )


# ---------------------------------------------------------------------------
# Model & RoleStandardizer Persistence (artifacts/models/, gitignored)
# ---------------------------------------------------------------------------
TIER2_FULL_FILENAME: str = "tier2_xgboost_full_context.joblib"
TIER2_SHAPE_FILENAME: str = "tier2_xgboost_shape_only.joblib"
ROLE_STANDARDIZER_FILENAME: str = "role_standardizer_2023_2024.joblib"
STATE_WEIGHTS_FILENAME: str = "state_weights_2023_2024.joblib"


@dataclass(frozen=True)
class PersistedModelArtifacts:
    """Loaded Tier 2 XGBoost models and frozen 2023–2024 role standardization metadata."""

    tier2_full_context: XGBoostHierarchicalModel
    tier2_shape_only: XGBoostHierarchicalModel
    role_standardizer: RoleStandardizer
    state_weights: dict[tuple[int, ...], float]


def fit_training_role_standardizer(
    train_df: pd.DataFrame,
    tier2_full_context: XGBoostHierarchicalModel,
    *,
    min_pitch_count: int = MIN_PITCH_TYPE_COUNT,
    allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
) -> tuple[RoleStandardizer, dict[tuple[int, ...], float]]:
    """Fit ``RoleStandardizer`` and empirical state weights strictly on 2023–2024 training data."""
    validate_season_split(train_df, allowed_seasons, "fit_training_role_standardizer")
    state_weights = compute_state_weights(train_df)
    train_preds = tier2_full_context.predict(train_df, calibrated=True)

    profiles = compute_functional_role_profiles(
        train_df,
        train_preds,
        min_pitch_count=min_pitch_count,
        state_weights=state_weights,
    )
    if profiles.empty and min_pitch_count > 1:
        profiles = compute_functional_role_profiles(
            train_df,
            train_preds,
            min_pitch_count=1,
            state_weights=state_weights,
        )

    available_phys = tuple(c for c in PHYSICAL_SIMILARITY_COLUMNS if c in profiles.columns)
    scale_cols = (*ROLE_FEATURE_NAMES, *available_phys)
    standardizer = RoleStandardizer.fit(
        profiles,
        scale_cols,
        allowed_seasons=allowed_seasons,
        enforce_split=True,
    )
    del train_preds, profiles
    gc.collect()
    return standardizer, state_weights


def _dump_joblib_atomic(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    joblib.dump(obj, tmp, compress=3)
    tmp.replace(path)
    return path


def has_persisted_tier2_artifacts(models_dir: Path = MODELS_DIR) -> bool:
    """Return True if all Tier 2 joblib artifacts and 2023–2024 standardizer exist on disk."""
    required = (
        models_dir / TIER2_FULL_FILENAME,
        models_dir / TIER2_SHAPE_FILENAME,
        models_dir / ROLE_STANDARDIZER_FILENAME,
        models_dir / STATE_WEIGHTS_FILENAME,
    )
    return all(path.exists() for path in required)


def save_tier2_artifacts(
    tier2_full_context: XGBoostHierarchicalModel,
    tier2_shape_only: XGBoostHierarchicalModel,
    role_standardizer: RoleStandardizer,
    state_weights: dict[tuple[int, ...], float],
    *,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Path]:
    """Persist Tier 2 models and frozen 2023–2024 RoleStandardizer via joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)
    return {
        "tier2_full_context": _dump_joblib_atomic(
            tier2_full_context, models_dir / TIER2_FULL_FILENAME
        ),
        "tier2_shape_only": _dump_joblib_atomic(
            tier2_shape_only, models_dir / TIER2_SHAPE_FILENAME
        ),
        "role_standardizer": _dump_joblib_atomic(
            role_standardizer, models_dir / ROLE_STANDARDIZER_FILENAME
        ),
        "state_weights": _dump_joblib_atomic(state_weights, models_dir / STATE_WEIGHTS_FILENAME),
    }


def load_tier2_artifacts(models_dir: Path = MODELS_DIR) -> PersistedModelArtifacts:
    """Load persisted Tier 2 models and frozen 2023–2024 RoleStandardizer from disk."""
    full_path = models_dir / TIER2_FULL_FILENAME
    shape_path = models_dir / TIER2_SHAPE_FILENAME
    std_path = models_dir / ROLE_STANDARDIZER_FILENAME
    weights_path = models_dir / STATE_WEIGHTS_FILENAME

    missing = [str(p) for p in (full_path, shape_path, std_path, weights_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing persisted Tier 2 model artifacts: "
            + ", ".join(missing)
            + ". Run `bsa-pitch-mix train` first."
        )

    tier2_full = joblib.load(full_path)
    tier2_shape = joblib.load(shape_path)
    role_std = joblib.load(std_path)
    state_weights = joblib.load(weights_path)
    return PersistedModelArtifacts(
        tier2_full_context=tier2_full,
        tier2_shape_only=tier2_shape,
        role_standardizer=role_std,
        state_weights=state_weights,
    )
