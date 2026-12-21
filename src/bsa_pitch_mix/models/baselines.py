"""Tier 0/1 baselines, outcome targets, Law of Total Expectation, calibration, and metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bsa_pitch_mix.config import (
    ALL_BINARY_HEADS,
    BIP_DESCRIPTIONS,
    CALLED_STRIKE_DESCRIPTIONS,
    ECE_NUM_BINS,
    FULL_CONTEXT_CATEGORICAL_FEATURES,
    FULL_CONTEXT_NUMERIC_FEATURES,
    HARD_HIT_EXIT_VELO_MPH,
    PRIMARY_BINARY_HEADS,
    PROB_CLIP_EPS,
    RANDOM_SEED,
    SHAPE_ONLY_CATEGORICAL_FEATURES,
    SHAPE_ONLY_NUMERIC_FEATURES,
    SWING_DESCRIPTIONS,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
    WHIFF_DESCRIPTIONS,
)
from bsa_pitch_mix.data.preprocess import compute_fallback_arm_angle, downcast_dataframe

FeatureView = Literal["shape_only", "full_context"]
CalibrationMethod = Literal["isotonic", "platt"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

# Minimal columns needed by Tier 0/1/2 hierarchical models, role standardization, and evaluation
MODEL_REQUIRED_COLUMNS: tuple[str, ...] = (
    "pitcher",
    "game_year",
    *FULL_CONTEXT_NUMERIC_FEATURES,
    *FULL_CONTEXT_CATEGORICAL_FEATURES,
    "release_pos_x",
    "zone",
    "description",
    "bb_type",
    "launch_speed",
    "launch_angle",
    "delta_run_exp",
    "is_swing",
    "is_called_strike",
    "is_whiff",
    "is_bip",
    "is_gb",
    "is_pu",
    "is_hard_hit",
)


def load_modeling_split(
    path: Path,
    *,
    columns: Sequence[str] = MODEL_REQUIRED_COLUMNS,
) -> pd.DataFrame:
    """Load only the modeling columns present in a processed Parquet split and downcast."""
    if not path.exists():
        raise FileNotFoundError(f"Processed split Parquet file not found: {path}")
    available = set(pq.ParquetFile(path).schema.names)
    selected = list(dict.fromkeys(col for col in columns if col in available))
    df = pd.read_parquet(path, columns=selected, engine="pyarrow")
    return downcast_dataframe(df, inplace=True)


# ---------------------------------------------------------------------------
# Chronological Split Guard
# ---------------------------------------------------------------------------
def validate_season_split(
    df: pd.DataFrame,
    allowed_seasons: tuple[int, ...],
    context: str,
) -> tuple[int, ...]:
    """Ensure a DataFrame contains only seasons belonging to its designated chronological split."""
    if df.empty:
        raise ValueError(f"{context} received an empty DataFrame.")
    if "game_year" not in df.columns:
        raise ValueError(f"{context} requires a 'game_year' column for chronological isolation.")

    observed = tuple(sorted(int(y) for y in df["game_year"].dropna().unique()))
    if not observed:
        raise ValueError(f"{context} has no valid non-null 'game_year' values.")

    disallowed = [year for year in observed if year not in allowed_seasons]
    if disallowed:
        raise ValueError(
            f"Chronological split violation in {context}: received seasons {disallowed}, "
            f"but only {list(allowed_seasons)} are permitted."
        )
    return observed


# ---------------------------------------------------------------------------
# Outcome Target Extraction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OutcomeTargets:
    """Aligned binary targets, conditioning masks, and run-value targets for pitch outcomes."""

    is_swing: BoolArray
    is_take: BoolArray
    is_called_strike: BoolArray
    is_ball: BoolArray
    is_whiff: BoolArray
    is_contact: BoolArray
    is_bip: BoolArray
    is_foul: BoolArray
    is_gb: BoolArray
    gb_mask: BoolArray
    is_pu: BoolArray
    pu_mask: BoolArray
    is_hard_hit: BoolArray
    hard_hit_mask: BoolArray
    delta_run_exp: FloatArray

    def head_mask_and_target(self, head: str) -> tuple[BoolArray, NDArray[np.int8]]:
        """Return ``(conditioning_mask, binary_target)`` for any binary head in the hierarchy."""
        mapping: dict[str, tuple[BoolArray, BoolArray]] = {
            "swing": (np.ones_like(self.is_swing, dtype=bool), self.is_swing),
            "called_strike": (self.is_take, self.is_called_strike),
            "whiff": (self.is_swing, self.is_whiff),
            "bip": (self.is_contact, self.is_bip),
            "gb": (self.gb_mask, self.is_gb),
            "pu": (self.pu_mask, self.is_pu),
            "hard_hit": (self.hard_hit_mask, self.is_hard_hit),
        }
        if head not in mapping:
            raise ValueError(f"Unknown binary head '{head}'. Expected one of {ALL_BINARY_HEADS}.")
        mask, target = mapping[head]
        return mask, target.astype(np.int8)


def _series_lower_isin(series: pd.Series, targets: frozenset[str]) -> BoolArray:
    """Case/whitespace-insensitive set membership without expanding categoricals to strings."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        matched_cats = np.array(
            [str(cat).strip().lower() in targets for cat in cats],
            dtype=bool,
        )
        codes = series.cat.codes.to_numpy()
        out = np.zeros(len(codes), dtype=bool)
        valid = codes >= 0
        if bool(np.any(valid)):
            out[valid] = matched_cats[codes[valid]]
        return out
    return np.asarray(
        series.astype("string").str.strip().str.lower().isin(targets).fillna(False),
        dtype=np.bool_,
    )


def extract_outcome_targets(df: pd.DataFrame) -> OutcomeTargets:
    """Derive mutually consistent hierarchical outcome indicators from Statcast columns.

    Supports both raw Statcast columns (``description``, ``bb_type``, ``launch_speed``,
    ``launch_angle``) and precomputed boolean/int indicator columns (``is_swing``, etc.).
    """
    n = len(df)
    if "delta_run_exp" not in df.columns:
        raise ValueError("extract_outcome_targets requires 'delta_run_exp' column.")

    desc_series: pd.Series | None = df["description"] if "description" in df.columns else None

    if "is_swing" in df.columns:
        is_swing = df["is_swing"].astype(bool).to_numpy(dtype=bool)
    elif desc_series is not None:
        is_swing = _series_lower_isin(desc_series, SWING_DESCRIPTIONS)
    else:
        raise ValueError("extract_outcome_targets requires 'description' or 'is_swing'.")

    is_take = ~is_swing

    if "is_called_strike" in df.columns:
        is_called_strike = is_take & df["is_called_strike"].astype(bool).to_numpy(dtype=bool)
    elif desc_series is not None:
        is_called_strike = is_take & _series_lower_isin(desc_series, CALLED_STRIKE_DESCRIPTIONS)
    else:
        raise ValueError("extract_outcome_targets requires 'description' or 'is_called_strike'.")

    is_ball = is_take & (~is_called_strike)

    if "is_whiff" in df.columns:
        is_whiff = is_swing & df["is_whiff"].astype(bool).to_numpy(dtype=bool)
    elif desc_series is not None:
        is_whiff = is_swing & _series_lower_isin(desc_series, WHIFF_DESCRIPTIONS)
    else:
        raise ValueError("extract_outcome_targets requires 'description' or 'is_whiff'.")

    is_contact = is_swing & (~is_whiff)

    if "is_bip" in df.columns:
        is_bip = is_contact & df["is_bip"].astype(bool).to_numpy(dtype=bool)
    elif desc_series is not None:
        is_bip = is_contact & _series_lower_isin(desc_series, BIP_DESCRIPTIONS)
    else:
        raise ValueError("extract_outcome_targets requires 'description' or 'is_bip'.")

    is_foul = is_contact & (~is_bip)

    # Batted-ball role targets (conditioned on BIP)
    bb_series: pd.Series | None = df["bb_type"] if "bb_type" in df.columns else None
    launch_angle = (
        pd.to_numeric(df["launch_angle"], errors="coerce")
        if "launch_angle" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=np.float32)
    )
    launch_speed = (
        pd.to_numeric(df["launch_speed"], errors="coerce")
        if "launch_speed" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=np.float32)
    )

    has_bb = (
        bb_series.notna().to_numpy(dtype=bool) if bb_series is not None else np.zeros(n, dtype=bool)
    )
    has_la = launch_angle.notna().to_numpy(dtype=bool)

    if "is_gb" in df.columns:
        gb_known = df["is_gb"].notna().to_numpy(dtype=bool)
        is_gb = is_bip & df["is_gb"].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        gb_known = has_bb | has_la
        gb_from_bb = (
            _series_lower_isin(bb_series, frozenset({"ground_ball"}))
            if bb_series is not None
            else np.zeros(n, dtype=bool)
        )
        gb_from_la = (launch_angle < 10.0).fillna(False).to_numpy(dtype=bool)
        is_gb = is_bip & np.where(has_bb, gb_from_bb, gb_from_la)
    gb_mask = is_bip & gb_known

    if "is_pu" in df.columns:
        pu_known = df["is_pu"].notna().to_numpy(dtype=bool)
        is_pu = is_bip & df["is_pu"].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        pu_known = has_bb | has_la
        pu_from_bb = (
            _series_lower_isin(bb_series, frozenset({"popup"}))
            if bb_series is not None
            else np.zeros(n, dtype=bool)
        )
        pu_from_la = (launch_angle >= 50.0).fillna(False).to_numpy(dtype=bool)
        is_pu = is_bip & np.where(has_bb, pu_from_bb, pu_from_la)
    pu_mask = is_bip & pu_known

    if "is_hard_hit" in df.columns:
        hh_known = df["is_hard_hit"].notna().to_numpy(dtype=bool)
        is_hard_hit = is_bip & df["is_hard_hit"].fillna(False).astype(bool).to_numpy(dtype=bool)
    else:
        hh_known = launch_speed.notna().to_numpy(dtype=bool)
        is_hard_hit = is_bip & (launch_speed >= HARD_HIT_EXIT_VELO_MPH).fillna(False).to_numpy(
            dtype=bool
        )
    hard_hit_mask = is_bip & hh_known

    delta_run_exp = pd.to_numeric(df["delta_run_exp"], errors="coerce").to_numpy(dtype=np.float64)
    if len(delta_run_exp) != n:
        raise ValueError("Mismatched delta_run_exp length.")

    return OutcomeTargets(
        is_swing=is_swing,
        is_take=is_take,
        is_called_strike=is_called_strike,
        is_ball=is_ball,
        is_whiff=is_whiff,
        is_contact=is_contact,
        is_bip=is_bip,
        is_foul=is_foul,
        is_gb=is_gb,
        gb_mask=gb_mask,
        is_pu=is_pu,
        pu_mask=pu_mask,
        is_hard_hit=is_hard_hit,
        hard_hit_mask=hard_hit_mask,
        delta_run_exp=delta_run_exp,
    )


# ---------------------------------------------------------------------------
# Count-Conditioned Terminal Run Values & Law of Total Expectation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CountRunValueTable:
    """Empirical count-conditioned mean ``delta_run_exp`` for the four non-BIP leaves."""

    by_count: dict[str, dict[tuple[int, int], float]]
    global_means: dict[str, float]

    @classmethod
    def fit(cls, df: pd.DataFrame, targets: OutcomeTargets) -> CountRunValueTable:
        """Fit terminal non-BIP run values on the training split."""
        balls = df["balls"].astype(int).to_numpy()
        strikes = df["strikes"].astype(int).to_numpy()
        dre = targets.delta_run_exp

        leaf_masks: dict[str, BoolArray] = {
            "called_strike": targets.is_called_strike,
            "ball": targets.is_ball,
            "whiff": targets.is_whiff,
            "foul": targets.is_foul,
        }

        by_count: dict[str, dict[tuple[int, int], float]] = {}
        global_means: dict[str, float] = {}

        for leaf, mask in leaf_masks.items():
            valid = mask & np.isfinite(dre)
            global_mean = float(np.mean(dre[valid])) if bool(np.any(valid)) else 0.0
            global_means[leaf] = global_mean

            leaf_table: dict[tuple[int, int], float] = {}
            if bool(np.any(valid)):
                sub = pd.DataFrame(
                    {
                        "balls": balls[valid],
                        "strikes": strikes[valid],
                        "dre": dre[valid],
                    }
                )
                grouped = sub.groupby(["balls", "strikes"])["dre"].mean()
                for key, val in grouped.items():
                    b_val, s_val = cast(tuple[int, int], key)
                    leaf_table[(int(b_val), int(s_val))] = float(val)
            by_count[leaf] = leaf_table

        return cls(by_count=by_count, global_means=global_means)

    def lookup(self, df: pd.DataFrame) -> dict[str, FloatArray]:
        """Look up count-conditioned terminal run values for each pitch row."""
        balls = df["balls"].astype(int).to_numpy()
        strikes = df["strikes"].astype(int).to_numpy()
        out: dict[str, FloatArray] = {}
        for leaf in ("called_strike", "ball", "whiff", "foul"):
            table = self.by_count[leaf]
            default_val = self.global_means[leaf]
            out[leaf] = np.fromiter(
                (
                    table.get((int(b), int(s)), default_val)
                    for b, s in zip(balls, strikes, strict=True)
                ),
                dtype=np.float64,
                count=len(df),
            )
        return out


def combine_expected_run_value(
    *,
    p_swing: FloatArray,
    p_called_strike_given_take: FloatArray,
    p_whiff_given_swing: FloatArray,
    p_bip_given_contact: FloatArray,
    e_dre_given_bip: FloatArray,
    rv_called_strike: FloatArray,
    rv_ball: FloatArray,
    rv_whiff: FloatArray,
    rv_foul: FloatArray,
) -> FloatArray:
    """Combine conditional pitch-tree heads into expected run value via Law of Total Expectation.

    Leaf partition of the pitch outcome space:
      P(CS)   = (1 - P(swing)) * P(CS | take)
      P(Ball) = (1 - P(swing)) * (1 - P(CS | take))
      P(Whiff)= P(swing) * P(whiff | swing)
      P(Foul) = P(swing) * (1 - P(whiff | swing)) * (1 - P(bip | contact))
      P(BIP)  = P(swing) * (1 - P(whiff | swing)) * P(bip | contact)
    """
    p_take = 1.0 - p_swing
    p_contact = p_swing * (1.0 - p_whiff_given_swing)

    p_cs_leaf = p_take * p_called_strike_given_take
    p_ball_leaf = p_take * (1.0 - p_called_strike_given_take)
    p_whiff_leaf = p_swing * p_whiff_given_swing
    p_foul_leaf = p_contact * (1.0 - p_bip_given_contact)
    p_bip_leaf = p_contact * p_bip_given_contact

    expected_re: FloatArray = (
        p_cs_leaf * rv_called_strike
        + p_ball_leaf * rv_ball
        + p_whiff_leaf * rv_whiff
        + p_foul_leaf * rv_foul
        + p_bip_leaf * e_dre_given_bip
    )
    return expected_re.astype(np.float64)


@dataclass(frozen=True)
class HierarchicalPredictions:
    """Structured predictions for every head of the conditional pitch outcome tree."""

    p_swing: FloatArray
    p_called_strike_given_take: FloatArray
    p_whiff_given_swing: FloatArray
    p_bip_given_contact: FloatArray
    e_dre_given_bip: FloatArray
    p_gb_given_bip: FloatArray
    p_pu_given_bip: FloatArray
    p_hard_hit_given_bip: FloatArray
    expected_delta_re: FloatArray

    def head_prediction(self, head: str) -> FloatArray:
        """Return the prediction vector for a named binary head."""
        mapping: dict[str, FloatArray] = {
            "swing": self.p_swing,
            "called_strike": self.p_called_strike_given_take,
            "whiff": self.p_whiff_given_swing,
            "bip": self.p_bip_given_contact,
            "gb": self.p_gb_given_bip,
            "pu": self.p_pu_given_bip,
            "hard_hit": self.p_hard_hit_given_bip,
        }
        if head not in mapping:
            raise ValueError(f"Unknown binary head '{head}'.")
        return mapping[head]

    def leaf_probabilities(self) -> dict[str, FloatArray]:
        """Return the 5 mutually exclusive, collectively exhaustive outcome leaf probabilities."""
        p_take = 1.0 - self.p_swing
        p_contact = self.p_swing * (1.0 - self.p_whiff_given_swing)
        return {
            "called_strike": p_take * self.p_called_strike_given_take,
            "ball": p_take * (1.0 - self.p_called_strike_given_take),
            "whiff": self.p_swing * self.p_whiff_given_swing,
            "foul": p_contact * (1.0 - self.p_bip_given_contact),
            "bip": p_contact * self.p_bip_given_contact,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Export all conditional predictions and expected run values as a DataFrame."""
        return pd.DataFrame(
            {
                "p_swing": self.p_swing,
                "p_called_strike_given_take": self.p_called_strike_given_take,
                "p_whiff_given_swing": self.p_whiff_given_swing,
                "p_bip_given_contact": self.p_bip_given_contact,
                "e_dre_given_bip": self.e_dre_given_bip,
                "p_gb_given_bip": self.p_gb_given_bip,
                "p_pu_given_bip": self.p_pu_given_bip,
                "p_hard_hit_given_bip": self.p_hard_hit_given_bip,
                "expected_delta_re": self.expected_delta_re,
            }
        )


# ---------------------------------------------------------------------------
# Probability Calibration (2025 Validation Split)
# ---------------------------------------------------------------------------
def clip_probabilities(probs: FloatArray, eps: float = PROB_CLIP_EPS) -> FloatArray:
    """Clip probabilities into ``[eps, 1 - eps]`` for numerical stability."""
    return cast(FloatArray, np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps))


class ProbabilityCalibrator:
    """Post-hoc binary probability calibrator supporting Isotonic and Platt scaling."""

    def __init__(self, method: CalibrationMethod = "isotonic") -> None:
        if method not in ("isotonic", "platt"):
            raise ValueError(f"Unsupported calibration method '{method}'.")
        self.method: CalibrationMethod = method
        self._isotonic: IsotonicRegression | None = None
        self._platt: LogisticRegression | None = None
        self._identity: bool = True

    def fit(self, raw_probs: FloatArray, y_true: NDArray[np.int8]) -> ProbabilityCalibrator:
        """Fit calibrator mapping raw predicted probabilities to empirical frequencies."""
        p = clip_probabilities(raw_probs)
        y = np.asarray(y_true, dtype=np.int8)
        if len(y) < 2 or len(np.unique(y)) < 2:
            self._identity = True
            return self

        self._identity = False
        if self.method == "isotonic":
            iso = IsotonicRegression(
                y_min=PROB_CLIP_EPS,
                y_max=1.0 - PROB_CLIP_EPS,
                out_of_bounds="clip",
            )
            iso.fit(p, y.astype(np.float64))
            self._isotonic = iso
            self._platt = None
        else:
            platt = LogisticRegression(alpha=1e-6, max_iter=1000, random_state=RANDOM_SEED)
            platt.fit(logit(p).reshape(-1, 1), y)
            self._platt = platt
            self._isotonic = None
        return self

    def transform(self, raw_probs: FloatArray) -> FloatArray:
        """Map raw probabilities through the fitted calibrator."""
        p = clip_probabilities(raw_probs)
        if self._identity:
            return p
        if self.method == "isotonic" and self._isotonic is not None:
            calibrated = np.asarray(self._isotonic.predict(p), dtype=np.float64)
            return clip_probabilities(calibrated)
        if self.method == "platt" and self._platt is not None:
            logits = self._platt.decision_function(logit(p).reshape(-1, 1))
            calibrated = np.asarray(expit(logits), dtype=np.float64)
            return clip_probabilities(calibrated)
        return p


# ---------------------------------------------------------------------------
# Calibration & Run-Value Evaluation Metrics (MATH 170A)
# ---------------------------------------------------------------------------
def compute_log_loss(y_true: NDArray[np.int8], y_prob: FloatArray) -> float:
    """Compute binary cross-entropy (Log-Loss) with safe probability clipping."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probabilities(y_prob)
    if len(y) == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_brier_score(y_true: NDArray[np.int8], y_prob: FloatArray) -> float:
    """Compute mean squared probability error (Brier Score)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probabilities(y_prob)
    if len(y) == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def compute_ece(
    y_true: NDArray[np.int8],
    y_prob: FloatArray,
    *,
    n_bins: int = ECE_NUM_BINS,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probabilities(y_prob)
    n = len(y)
    if n == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        left = bin_edges[idx]
        right = bin_edges[idx + 1]
        if idx == n_bins - 1:
            in_bin = (p >= left) & (p <= right)
        else:
            in_bin = (p >= left) & (p < right)
        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(y[in_bin]))
            conf = float(np.mean(p[in_bin]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: NDArray[np.int8],
    y_prob: FloatArray,
    *,
    n_bins: int = ECE_NUM_BINS,
) -> dict[str, float | int]:
    """Compute Log-Loss, Brier Score, ECE, and sample count for a binary head."""
    return {
        "log_loss": compute_log_loss(y_true, y_prob),
        "brier_score": compute_brier_score(y_true, y_prob),
        "ece": compute_ece(y_true, y_prob, n_bins=n_bins),
        "n_samples": int(len(y_true)),
    }


def compute_regression_metrics(y_true: FloatArray, y_pred: FloatArray) -> dict[str, float | int]:
    """Compute RMSE, MAE, and calibration means for continuous run-value predictions."""
    y = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(y) & np.isfinite(pred)
    y = y[valid]
    pred = pred[valid]
    if len(y) == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "mean_predicted": float("nan"),
            "mean_actual": float("nan"),
            "n_samples": 0,
        }
    err = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mean_predicted": float(np.mean(pred)),
        "mean_actual": float(np.mean(y)),
        "n_samples": int(len(y)),
    }


def _aggregate_binary_metrics(
    head_metrics: dict[str, dict[str, float | int]],
    heads: tuple[str, ...],
) -> dict[str, float | int]:
    """Sample-weighted average of Log-Loss, Brier Score, and ECE across selected heads."""
    total_n = 0
    weighted_ll = 0.0
    weighted_brier = 0.0
    weighted_ece = 0.0

    for head in heads:
        m = head_metrics[head]
        n = int(m["n_samples"])
        if n > 0:
            total_n += n
            weighted_ll += n * float(m["log_loss"])
            weighted_brier += n * float(m["brier_score"])
            weighted_ece += n * float(m["ece"])

    if total_n == 0:
        return {
            "log_loss": float("nan"),
            "brier_score": float("nan"),
            "ece": float("nan"),
            "total_samples": 0,
        }
    return {
        "log_loss": weighted_ll / total_n,
        "brier_score": weighted_brier / total_n,
        "ece": weighted_ece / total_n,
        "total_samples": total_n,
    }


def evaluate_predictions(
    df: pd.DataFrame,
    predictions: HierarchicalPredictions,
    *,
    allowed_seasons: tuple[int, ...] = TEST_SEASONS,
    enforce_split: bool = True,
    n_bins: int = ECE_NUM_BINS,
) -> dict[str, Any]:
    """Evaluate hierarchical probability calibration and expected run value on a split."""
    if enforce_split:
        validate_season_split(df, allowed_seasons, "evaluate_predictions")

    targets = extract_outcome_targets(df)
    head_metrics: dict[str, dict[str, float | int]] = {}
    for head in ALL_BINARY_HEADS:
        mask, y_target = targets.head_mask_and_target(head)
        y_sub = y_target[mask]
        p_sub = predictions.head_prediction(head)[mask]
        head_metrics[head] = compute_binary_metrics(y_sub, p_sub, n_bins=n_bins)

    bip_metrics = compute_regression_metrics(
        targets.delta_run_exp[targets.is_bip],
        predictions.e_dre_given_bip[targets.is_bip],
    )
    rv_metrics = compute_regression_metrics(
        targets.delta_run_exp,
        predictions.expected_delta_re,
    )

    return {
        "heads": head_metrics,
        "delta_re_bip": bip_metrics,
        "expected_run_value": rv_metrics,
        "aggregate_primary_heads": _aggregate_binary_metrics(head_metrics, PRIMARY_BINARY_HEADS),
        "aggregate_all_binary_heads": _aggregate_binary_metrics(head_metrics, ALL_BINARY_HEADS),
    }


# ---------------------------------------------------------------------------
# Feature View Extraction & Preprocessing (Shape-Only vs. Full Context)
# ---------------------------------------------------------------------------
def get_feature_columns(feature_view: FeatureView) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(numeric_columns, categorical_columns)`` for the chosen feature view."""
    if feature_view == "shape_only":
        return SHAPE_ONLY_NUMERIC_FEATURES, SHAPE_ONLY_CATEGORICAL_FEATURES
    if feature_view == "full_context":
        return FULL_CONTEXT_NUMERIC_FEATURES, FULL_CONTEXT_CATEGORICAL_FEATURES
    raise ValueError(
        f"Invalid feature_view '{feature_view}'. Expected 'shape_only' or 'full_context'."
    )


class Float32Caster(BaseEstimator, TransformerMixin):
    """Cast transformed 2D feature matrices to contiguous ``float32`` ndarrays."""

    def fit(self, x: Any, y: Any = None) -> Float32Caster:
        """Mark transformer as fitted for scikit-learn Pipeline compatibility."""
        self.is_fitted_: bool = True
        return self

    def transform(self, x: Any) -> NDArray[np.float32]:
        """Return a C-contiguous ``float32`` array."""
        return np.ascontiguousarray(x, dtype=np.float32)


def prepare_feature_frame(
    df: pd.DataFrame,
    feature_view: FeatureView,
    *,
    numeric_dtype: type[np.floating[Any]] = np.float32,
) -> pd.DataFrame:
    """Build a clean feature DataFrame for either Shape-Only ('Stuff') or Full Context view.

    Uses arm-normalized horizontal coordinates exclusively (never raw ``pfx_x``,
    ``release_pos_x``, or ``plate_x``) and fills missing ``arm_angle`` values with
    the handedness-invariant ``atan2(release_pos_z, |release_pos_x_arm|)`` fallback.
    Numeric columns default to ``float32`` for low-memory training.
    """
    num_cols, cat_cols = get_feature_columns(feature_view)
    out = pd.DataFrame(index=df.index)

    # Compute fallback arm angle when needed without touching raw coordinates
    fallback_angle: pd.Series | None = None
    if "release_pos_z" in df.columns and (
        "release_pos_x_arm" in df.columns or "release_pos_x" in df.columns
    ):
        fallback_angle = compute_fallback_arm_angle(df)

    for col in num_cols:
        if col == "arm_angle":
            if "arm_angle" in df.columns:
                series = pd.to_numeric(df["arm_angle"], errors="coerce")
                if fallback_angle is not None:
                    series = series.fillna(fallback_angle)
            elif fallback_angle is not None:
                series = fallback_angle
            else:
                series = pd.Series(np.nan, index=df.index, dtype=numeric_dtype)
            out[col] = series.astype(numeric_dtype)
        elif col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(numeric_dtype)
        else:
            # Optional Statcast fields (e.g. release_spin_rate, release_extension)
            out[col] = np.full(len(df), np.nan, dtype=numeric_dtype)

    for col in cat_cols:
        if col not in df.columns:
            raise ValueError(
                f"prepare_feature_frame({feature_view!r}) missing required column '{col}'."
            )
        out[col] = df[col].astype("string").fillna("UNKNOWN").astype(object)

    return out


def build_feature_transformer(
    feature_view: FeatureView,
    *,
    scale_numeric: bool = True,
    output_dtype: type[np.floating[Any]] = np.float32,
) -> ColumnTransformer:
    """Construct an unfitted sklearn ColumnTransformer for the requested feature view."""
    num_cols, cat_cols = get_feature_columns(feature_view)

    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=output_dtype),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), list(num_cols)),
            ("cat", cat_pipeline, list(cat_cols)),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Constant Fallback Estimators (single-class / empty-subset safety)
# ---------------------------------------------------------------------------
class ConstantBinaryModel:
    """Fallback binary model predicting a constant probability when a head has one class."""

    def __init__(self, prob: float) -> None:
        self.prob: float = float(np.clip(prob, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS))

    def predict_proba(self, x: Any) -> FloatArray:
        """Return ``(n, 2)`` class probability matrix."""
        n = len(x)
        p1 = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class ConstantRegressorModel:
    """Fallback regressor predicting a constant mean value."""

    def __init__(self, value: float) -> None:
        self.value: float = float(value)

    def predict(self, x: Any) -> FloatArray:
        """Return ``(n,)`` constant prediction vector."""
        return np.full(len(x), self.value, dtype=np.float64)


# ---------------------------------------------------------------------------
# Tier 0: Empirical (count, pitch_type) Prior
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _EmpiricalHeadTable:
    """Smoothed hierarchical empirical table over ``(balls, strikes, pitch_type)``."""

    global_mean: float
    by_pitch_type: dict[str, float]
    by_count_pitch: dict[tuple[int, int, str], float]
    is_probability: bool

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        values: FloatArray,
        *,
        smoothing: float,
        is_probability: bool,
    ) -> _EmpiricalHeadTable:
        """Fit hierarchical empirical Bayes table with fallback from (b, s, k) -> k -> global."""
        if len(values) == 0:
            default_val = 0.5 if is_probability else 0.0
            return cls(
                global_mean=default_val,
                by_pitch_type={},
                by_count_pitch={},
                is_probability=is_probability,
            )

        global_mean = float(np.mean(values))
        if is_probability:
            global_mean = float(np.clip(global_mean, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS))

        work = pd.DataFrame(
            {
                "balls": df["balls"].astype(int).to_numpy(),
                "strikes": df["strikes"].astype(int).to_numpy(),
                "pitch_type": df["pitch_type"].astype(str).to_numpy(),
                "val": values,
            }
        )

        # Level 1: pitch_type smoothed toward global_mean
        by_pitch: dict[str, float] = {}
        pitch_agg = work.groupby("pitch_type")["val"].agg(["sum", "count"])
        for ptype, row in pitch_agg.iterrows():
            est = (float(row["sum"]) + smoothing * global_mean) / (float(row["count"]) + smoothing)
            if is_probability:
                est = float(np.clip(est, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS))
            by_pitch[str(ptype)] = float(est)

        # Level 2: (balls, strikes, pitch_type) smoothed toward pitch_type prior
        by_cp: dict[tuple[int, int, str], float] = {}
        cp_agg = work.groupby(["balls", "strikes", "pitch_type"])["val"].agg(["sum", "count"])
        for key, row in cp_agg.iterrows():
            b_val, s_val, ptype_val = cast(tuple[int, int, str], key)
            ptype_str = str(ptype_val)
            prior = by_pitch.get(ptype_str, global_mean)
            est = (float(row["sum"]) + smoothing * prior) / (float(row["count"]) + smoothing)
            if is_probability:
                est = float(np.clip(est, PROB_CLIP_EPS, 1.0 - PROB_CLIP_EPS))
            by_cp[(int(b_val), int(s_val), ptype_str)] = float(est)

        return cls(
            global_mean=global_mean,
            by_pitch_type=by_pitch,
            by_count_pitch=by_cp,
            is_probability=is_probability,
        )

    def predict(self, df: pd.DataFrame) -> FloatArray:
        """Predict smoothed empirical values for each row in ``df``."""
        balls = df["balls"].astype(int).to_numpy()
        strikes = df["strikes"].astype(int).to_numpy()
        ptypes = df["pitch_type"].astype(str).to_numpy()

        preds = np.fromiter(
            (
                self.by_count_pitch.get(
                    (int(b), int(s), p),
                    self.by_pitch_type.get(p, self.global_mean),
                )
                for b, s, p in zip(balls, strikes, ptypes, strict=True)
            ),
            dtype=np.float64,
            count=len(df),
        )
        if self.is_probability:
            return clip_probabilities(preds)
        return preds


class EmpiricalPriorModel:
    """Tier 0 baseline: smoothed empirical ``(count, pitch_type)`` conditional prior."""

    tier: int = 0
    feature_view: str = "count_pitch_prior"

    def __init__(self, *, smoothing: float = 10.0) -> None:
        if smoothing < 0.0:
            raise ValueError(f"smoothing must be >= 0, got {smoothing}.")
        self.smoothing: float = smoothing
        self._binary_tables: dict[str, _EmpiricalHeadTable] = {}
        self._bip_re_table: _EmpiricalHeadTable | None = None
        self._rv_table: CountRunValueTable | None = None
        self.fitted_seasons: tuple[int, ...] = ()

    @property
    def is_fitted(self) -> bool:
        """Return True once all empirical tables have been fitted on training data."""
        return self._rv_table is not None and self._bip_re_table is not None

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
    ) -> EmpiricalPriorModel:
        """Fit Tier 0 empirical priors strictly on training seasons (2023–2024)."""
        self.fitted_seasons = validate_season_split(
            train_df, allowed_seasons, "EmpiricalPriorModel.fit"
        )
        targets = extract_outcome_targets(train_df)
        self._rv_table = CountRunValueTable.fit(train_df, targets)

        self._binary_tables = {}
        for head in ALL_BINARY_HEADS:
            mask, y_target = targets.head_mask_and_target(head)
            self._binary_tables[head] = _EmpiricalHeadTable.fit(
                train_df.loc[mask],
                y_target[mask].astype(np.float64),
                smoothing=self.smoothing,
                is_probability=True,
            )

        bip_mask = targets.is_bip & np.isfinite(targets.delta_run_exp)
        self._bip_re_table = _EmpiricalHeadTable.fit(
            train_df.loc[bip_mask],
            targets.delta_run_exp[bip_mask],
            smoothing=self.smoothing,
            is_probability=False,
        )
        return self

    def predict(self, df: pd.DataFrame) -> HierarchicalPredictions:
        """Predict conditional probabilities and Law of Total Expectation run value."""
        if not self.is_fitted or self._rv_table is None or self._bip_re_table is None:
            raise RuntimeError("EmpiricalPriorModel must be fitted before calling predict().")

        probs = {head: self._binary_tables[head].predict(df) for head in ALL_BINARY_HEADS}
        e_dre_bip = self._bip_re_table.predict(df)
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
# Tier 1: Regularized Logistic / Ridge Hierarchical Model
# ---------------------------------------------------------------------------
class LinearHierarchicalModel:
    """Tier 1 baseline: regularized L2 Logistic Regression + Ridge regression hierarchy."""

    tier: int = 1

    def __init__(
        self,
        *,
        feature_view: FeatureView = "full_context",
        l2_alpha: float = 1.0,
        ridge_alpha: float = 10.0,
        max_iter: int = 1000,
        random_state: int = RANDOM_SEED,
    ) -> None:
        if feature_view not in ("shape_only", "full_context"):
            raise ValueError(f"Unsupported feature_view '{feature_view}'.")
        self.feature_view: FeatureView = feature_view
        self.l2_alpha: float = l2_alpha
        self.ridge_alpha: float = ridge_alpha
        self.max_iter: int = max_iter
        self.random_state: int = random_state

        self._binary_models: dict[str, Any] = {}
        self._bip_regressor: Any = None
        self._rv_table: CountRunValueTable | None = None
        self._calibrators: dict[str, ProbabilityCalibrator] = {}
        self.fitted_seasons: tuple[int, ...] = ()
        self.calibrated_seasons: tuple[int, ...] = ()
        self.calibration_method: CalibrationMethod | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True once all linear heads are fitted on training data."""
        return self._rv_table is not None and self._bip_regressor is not None

    @property
    def is_calibrated(self) -> bool:
        """Return True once post-hoc probability calibrators are fitted on 2025 validation."""
        return len(self._calibrators) == len(ALL_BINARY_HEADS)

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
    ) -> LinearHierarchicalModel:
        """Fit Tier 1 Logistic/Ridge heads strictly on training seasons (2023–2024)."""
        self.fitted_seasons = validate_season_split(
            train_df, allowed_seasons, "LinearHierarchicalModel.fit"
        )
        targets = extract_outcome_targets(train_df)
        self._rv_table = CountRunValueTable.fit(train_df, targets)
        x_all = prepare_feature_frame(train_df, self.feature_view)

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
                            build_feature_transformer(self.feature_view, scale_numeric=True),
                        ),
                        (
                            "clf",
                            LogisticRegression(
                                alpha=self.l2_alpha,
                                max_iter=self.max_iter,
                                random_state=self.random_state,
                            ),
                        ),
                    ]
                )
                pipe.fit(x_sub, y_sub)
                self._binary_models[head] = pipe

        bip_mask = targets.is_bip & np.isfinite(targets.delta_run_exp)
        x_bip = x_all.loc[bip_mask]
        y_bip = targets.delta_run_exp[bip_mask]
        if len(y_bip) < 2:
            mean_val = float(np.mean(y_bip)) if len(y_bip) == 1 else 0.0
            self._bip_regressor = ConstantRegressorModel(mean_val)
        else:
            reg_pipe = Pipeline(
                steps=[
                    (
                        "preprocess",
                        build_feature_transformer(self.feature_view, scale_numeric=True),
                    ),
                    (
                        "reg",
                        Ridge(alpha=self.ridge_alpha, random_state=self.random_state),
                    ),
                ]
            )
            reg_pipe.fit(x_bip, y_bip)
            self._bip_regressor = reg_pipe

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
    ) -> LinearHierarchicalModel:
        """Fit post-hoc probability calibrators strictly on validation split (2025)."""
        if not self.is_fitted:
            raise RuntimeError("LinearHierarchicalModel must be fitted before calibrate().")
        self.calibrated_seasons = validate_season_split(
            val_df, allowed_seasons, "LinearHierarchicalModel.calibrate"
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
            raise RuntimeError("LinearHierarchicalModel must be fitted before calling predict().")

        x_all = prepare_feature_frame(df, self.feature_view)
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
