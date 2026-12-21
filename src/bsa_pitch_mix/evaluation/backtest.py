"""Section 6: Counterfactual pitch-value optimization, 2025 calibration, 2026 OOS backtest."""

from __future__ import annotations

import gc
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import KFold

from bsa_pitch_mix.config import (
    BOOTSTRAP_N_RESAMPLES,
    COUNT_BUCKET_REPRESENTATIVE,
    COUNT_BUCKETS,
    DEFAULT_GAMMA_TTO_GRID,
    DEFAULT_KKT_TOL,
    DEFAULT_LAMBDA0_GRID,
    DEFAULT_MAX_NORM_ENTROPY,
    DEFAULT_MIN_NORM_ENTROPY,
    DEFAULT_TAU0_GRID,
    MAX_TTO,
    MIN_PITCH_TYPE_COUNT,
    MIN_RELIEVER_PITCHES,
    MIN_REPERTOIRE_SIZE,
    MIN_STARTER_PITCHES,
    MIN_TTO,
    RANDOM_SEED,
    ROLE_FEATURE_NAMES,
    ROLE_RELIEVER,
    ROLE_STARTER,
    SLOT_HIGH,
    TEST_SEASONS,
    TOP_QUARTILE_RUN_PREVENTION_FRAC,
    VAL_SEASONS,
    VELO_FINESSE,
)
from bsa_pitch_mix.models.baselines import (
    MODEL_REQUIRED_COLUMNS,
    load_modeling_split,
    validate_season_split,
)
from bsa_pitch_mix.models.hierarchy import XGBoostHierarchicalModel, _sanitize_for_json
from bsa_pitch_mix.models.roles import (
    PitcherSimilarityMatrix,
    RoleStandardizer,
    build_pitcher_similarity_matrices,
    compute_functional_role_profiles,
)
from bsa_pitch_mix.optimization.simplex import shannon_entropy
from bsa_pitch_mix.optimization.solvers import (
    solve_mirror_descent_batch,
    solve_pgd,
    verify_kkt_conditions,
)

FloatArray = NDArray[np.float64]
GameState = tuple[str, int, int]  # (count_bucket, same_hand, tto)

ALL_CANONICAL_STATES: tuple[GameState, ...] = tuple(
    (bucket, same_hand, tto)
    for bucket in COUNT_BUCKETS
    for same_hand in (0, 1)
    for tto in (1, 2, 3)
)

EVALUATION_REQUIRED_COLUMNS: tuple[str, ...] = (
    *MODEL_REQUIRED_COLUMNS,
    "player_name",
    "role",
    "velo_tier",
    "slot_tier",
    "archetype",
    "estimated_woba_using_speedangle",
    "woba_value",
    "events",
)

_REPRESENTATIVE_NUMERIC_COLS: tuple[str, ...] = (
    "release_speed",
    "pfx_x_arm",
    "pfx_z",
    "release_spin_rate",
    "release_extension",
    "release_pos_x_arm",
    "release_pos_z",
    "arm_angle",
    "plate_x_arm",
    "plate_z",
)


def load_evaluation_split(path: Path) -> pd.DataFrame:
    """Load only the pruned columns needed for counterfactual optimization and backtesting."""
    return load_modeling_split(path, columns=EVALUATION_REQUIRED_COLUMNS)


def assign_count_bucket(
    balls: NDArray[Any] | pd.Series,
    strikes: NDArray[Any] | pd.Series,
) -> NDArray[Any]:
    """Map pitch counts ``(balls, strikes)`` into 4 non-sparse strategic regimes.

    Partition of all 12 legal MLB counts:
      - ``"two_strike"``: ``strikes == 2`` (0-2, 1-2, 2-2, 3-2)
      - ``"even"``: ``balls == strikes`` and ``strikes < 2`` (0-0, 1-1)
      - ``"ahead"``: ``strikes > balls`` and ``strikes < 2`` (0-1)
      - ``"behind"``: ``balls > strikes`` and ``strikes < 2`` (1-0, 2-0, 2-1, 3-0, 3-1)
    """
    b = np.asarray(balls, dtype=np.int16)
    s = np.asarray(strikes, dtype=np.int16)
    out = np.full(b.shape, "behind", dtype=object)
    out[(s < 2) & (s > b)] = "ahead"
    out[(s < 2) & (b == s)] = "even"
    out[s == 2] = "two_strike"
    return out


def compute_kl_divergence_safe(
    w_obs: NDArray[np.floating[Any]],
    w_star: NDArray[np.floating[Any]],
    *,
    eps: float = 1e-15,
) -> float:
    """Compute ``D_KL(w_obs || w_star)`` using ``0 log 0 = 0`` and exact zero at equality."""
    p = np.asarray(w_obs, dtype=np.float64)
    q = np.asarray(w_star, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1 or p.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {p.shape} vs {q.shape}.")
    if bool(np.array_equal(p, q)):
        return 0.0
    pos = p > 0.0
    if not bool(np.any(pos)):
        return 0.0
    p_pos = p[pos]
    q_pos = np.maximum(q[pos], eps)
    val = float(np.sum(p_pos * (np.log(p_pos) - np.log(q_pos))))
    return max(0.0, val)


def compute_l1_tv_distance(
    w_obs: NDArray[np.floating[Any]],
    w_star: NDArray[np.floating[Any]],
) -> float:
    """Compute Total Variation distance ``0.5 * ||w_obs - w_star||_1`` in ``[0, 1]``."""
    p = np.asarray(w_obs, dtype=np.float64)
    q = np.asarray(w_star, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1 or p.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {p.shape} vs {q.shape}.")
    return 0.5 * float(np.sum(np.abs(p - q)))


@dataclass(frozen=True)
class TTOHyperparameters:
    """TTO-scaled regularization schedule ``lam(t) = lam0 * (1 + gamma * (t - 1))``."""

    lambda0: float
    tau0: float
    gamma_tto: float

    def lambda_for_tto(self, tto: int) -> float:
        """Return pitch-similarity penalty ``lambda(t)`` for TTO ``t in {1, 2, 3}``."""
        t = min(max(int(tto), MIN_TTO), MAX_TTO)
        return float(self.lambda0) * (1.0 + float(self.gamma_tto) * float(t - 1))

    def tau_for_tto(self, tto: int) -> float:
        """Return entropic unpredictability weight ``tau(t)`` for TTO ``t in {1, 2, 3}``."""
        t = min(max(int(tto), MIN_TTO), MAX_TTO)
        return float(self.tau0) * (1.0 + float(self.gamma_tto) * float(t - 1))

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters and implied TTO 1/2/3 schedule to a JSON-safe dict."""
        return {
            "lambda0": float(self.lambda0),
            "tau0": float(self.tau0),
            "gamma_tto": float(self.gamma_tto),
            "schedule_by_tto": {
                str(t): {
                    "lambda": self.lambda_for_tto(t),
                    "tau": self.tau_for_tto(t),
                }
                for t in (1, 2, 3)
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TTOHyperparameters:
        """Deserialize ``TTOHyperparameters`` from a JSON dictionary."""
        return cls(
            lambda0=float(payload["lambda0"]),
            tau0=float(payload["tau0"]),
            gamma_tto=float(payload["gamma_tto"]),
        )


@dataclass(frozen=True)
class PitcherContext:
    """Precomputed repertoire, similarity matrix, counterfactual run values, and observed usage."""

    pitcher: int
    player_name: str
    season: int
    role: str
    velo_tier: str
    slot_tier: str
    archetype: str
    n_pitches: int
    n_qualified_pitches: int
    rv_per_100: float
    xwoba: float | None
    stuff_proxy: float
    similarity: PitcherSimilarityMatrix
    raw_role_vectors: dict[str, dict[str, float]]
    z_role_vectors: dict[str, dict[str, float]]
    v_by_state: dict[GameState, FloatArray]
    w_obs_by_state: dict[GameState, FloatArray]
    state_counts: dict[GameState, int]
    state_probs: dict[GameState, float]


@dataclass(frozen=True)
class SeasonEvaluationContext:
    """Precomputed pitcher-level optimization contexts for a single chronological split."""

    seasons: tuple[int, ...]
    pitchers: dict[int, PitcherContext]
    role_profiles: pd.DataFrame


@dataclass(frozen=True)
class CalibrationCandidateMetrics:
    """2025 validation inverse-optimization diagnostics for one ``(lambda0, tau0, gamma_tto)``."""

    params: TTOHyperparameters
    top_quartile_mean_kl: float
    cv_rmse: float
    max_kkt_residual: float
    mean_max_optimal_weight: float
    mean_normalized_entropy: float
    mean_gap_kl: float
    mean_gap_l1: float
    is_degenerate: bool
    degeneracy_reason: str | None = None


@dataclass(frozen=True)
class CalibrationResult:
    """Frozen 2025 inverse-optimization hyperparameters and grid-search diagnostics."""

    selected_params: TTOHyperparameters
    selected_top_quartile_mean_kl: float
    selected_mean_normalized_entropy: float
    selected_cv_rmse: float
    selected_max_kkt_residual: float
    val_seasons: tuple[int, ...]
    n_val_pitchers: int
    n_top_quartile_pitchers: int
    top_quartile_rv_per_100_cutoff: float
    median_value_spread_per_state: float
    entropy_band: tuple[float, float]
    candidates: tuple[CalibrationCandidateMetrics, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact 2025 inverse-optimization summary for backtest metadata."""
        n_non_degen = sum(1 for c in self.candidates if not c.is_degenerate)
        return cast(
            dict[str, Any],
            _sanitize_for_json(
                {
                    "objective": "inverse_convex_optimization_top_quartile_kl",
                    "val_seasons": list(self.val_seasons),
                    "n_val_pitchers": int(self.n_val_pitchers),
                    "n_top_quartile_pitchers": int(self.n_top_quartile_pitchers),
                    "top_quartile_rv_per_100_cutoff": self.top_quartile_rv_per_100_cutoff,
                    "median_value_spread_per_state": self.median_value_spread_per_state,
                    "entropy_band": [float(self.entropy_band[0]), float(self.entropy_band[1])],
                    "n_grid_candidates": len(self.candidates),
                    "n_non_degenerate_candidates": int(n_non_degen),
                    "selected": {
                        **self.selected_params.to_dict(),
                        "top_quartile_mean_kl": self.selected_top_quartile_mean_kl,
                        "mean_normalized_entropy": self.selected_mean_normalized_entropy,
                        "cv_rmse": self.selected_cv_rmse,
                        "max_kkt_residual": self.selected_max_kkt_residual,
                    },
                }
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full calibration result including per-candidate grid diagnostics."""
        summary = self.to_summary_dict()
        summary["grid_results"] = _sanitize_for_json(
            [
                {
                    "lambda0": c.params.lambda0,
                    "tau0": c.params.tau0,
                    "gamma_tto": c.params.gamma_tto,
                    "top_quartile_mean_kl": c.top_quartile_mean_kl,
                    "cv_rmse": c.cv_rmse,
                    "max_kkt_residual": c.max_kkt_residual,
                    "mean_max_optimal_weight": c.mean_max_optimal_weight,
                    "mean_normalized_entropy": c.mean_normalized_entropy,
                    "mean_gap_kl": c.mean_gap_kl,
                    "mean_gap_l1": c.mean_gap_l1,
                    "is_degenerate": c.is_degenerate,
                    "degeneracy_reason": c.degeneracy_reason,
                }
                for c in self.candidates
            ]
        )
        return summary


@dataclass(frozen=True)
class BacktestResult:
    """Full 2026 out-of-sample backtest report, pitcher optimality table, and 4-way ablation."""

    report: dict[str, Any]
    pitcher_table: pd.DataFrame
    max_kkt_residual: float


def save_calibrated_params(result: CalibrationResult, path: Path) -> Path:
    """Write frozen 2025 calibrated optimization hyperparameters to JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_calibrated_params(path: Path) -> TTOHyperparameters:
    """Load frozen 2025 calibrated optimization hyperparameters from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Calibrated optimization parameters not found at {path}. "
            "Run `bsa-pitch-mix optimize` first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = payload["selected"] if "selected" in payload else payload
    return TTOHyperparameters.from_dict(selected)


def load_calibration_summary(path: Path) -> dict[str, Any]:
    """Load the compact 2025 calibration summary (excluding full grid rows) from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Calibrated optimization parameters not found at {path}. "
            "Run `bsa-pitch-mix optimize` first."
        )
    payload = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    return {k: v for k, v in payload.items() if k != "grid_results"}


def compute_median_value_spread_per_state(context: SeasonEvaluationContext) -> float:
    """Compute median ``max(v) - min(v)`` (runs/pitch) across all observed pitcher-states."""
    spreads: list[float] = []
    for p_ctx in context.pitchers.values():
        for st in p_ctx.state_probs:
            v = p_ctx.v_by_state[st]
            if v.size >= 2:
                spreads.append(float(np.max(v) - np.min(v)))
    if not spreads:
        return 0.0
    return float(np.median(spreads))


def _modal_string(series: pd.Series, default: str) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return default
    mode = non_null.mode()
    if mode.empty:
        return str(non_null.iloc[0])
    return str(mode.iloc[0])


def build_season_evaluation_context(
    df: pd.DataFrame,
    tier2_full_context: XGBoostHierarchicalModel,
    tier2_shape_only: XGBoostHierarchicalModel,
    role_standardizer: RoleStandardizer,
    *,
    state_weights: dict[tuple[int, ...], float] | None = None,
    allowed_seasons: tuple[int, ...] | None = None,
    min_starter_pitches: int = MIN_STARTER_PITCHES,
    min_reliever_pitches: int = MIN_RELIEVER_PITCHES,
    min_pitch_type_count: int = MIN_PITCH_TYPE_COUNT,
    min_repertoire_size: int = MIN_REPERTOIRE_SIZE,
    sigma: float | None = None,
) -> SeasonEvaluationContext:
    """Build counterfactual pitch values, PSD similarity matrices, and observed usage for a split.

    Filters to qualified pitchers (``>= min_starter_pitches`` for Starters,
    ``>= min_reliever_pitches`` for Relievers) and pitch types thrown at least
    ``min_pitch_type_count`` times (requiring ``K_p >= min_repertoire_size``).
    Uses the frozen 2023–2024 ``role_standardizer`` so 2025/2026 evaluation never
    leaks into scaling parameters.
    """
    if allowed_seasons is not None:
        observed_seasons = validate_season_split(
            df, allowed_seasons, "build_season_evaluation_context"
        )
    else:
        if df.empty or "game_year" not in df.columns:
            raise ValueError(
                "build_season_evaluation_context requires non-empty df with game_year."
            )
        observed_seasons = tuple(sorted(int(y) for y in df["game_year"].dropna().unique()))

    required = ("pitcher", "pitch_type", "balls", "strikes", "same_hand", "n_thruorder_pitcher")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"build_season_evaluation_context missing required columns: {missing}")

    # 1. Identify qualified pitchers by role-specific volume threshold
    total_counts = df.groupby("pitcher", observed=True).size()
    if "role" in df.columns:
        pitcher_roles = (
            df.groupby("pitcher", observed=True)["role"]
            .agg(lambda s: _modal_string(s, ROLE_RELIEVER))
            .to_dict()
        )
    else:
        pitcher_roles = {int(cast(Any, pid)): ROLE_STARTER for pid in total_counts.index}

    qualified_pitcher_ids: set[int] = set()
    for pid_raw, count_val in total_counts.items():
        pid = int(cast(Any, pid_raw))
        role_str = str(pitcher_roles.get(pid, ROLE_RELIEVER))
        threshold = min_starter_pitches if role_str == ROLE_STARTER else min_reliever_pitches
        if int(count_val) >= threshold:
            qualified_pitcher_ids.add(pid)

    if not qualified_pitcher_ids:
        return SeasonEvaluationContext(
            seasons=observed_seasons,
            pitchers={},
            role_profiles=pd.DataFrame(),
        )

    qual_df = df.loc[df["pitcher"].isin(qualified_pitcher_ids)].reset_index(drop=True)

    # 2. Out-of-sample predictions from frozen Tier 2 Full Context and Shape-Only ("Stuff") models
    full_preds = tier2_full_context.predict(qual_df, calibrated=True)
    shape_preds = tier2_shape_only.predict(qual_df, calibrated=True)

    # 3. 6D functional role vectors & PSD RBF Gram matrices using frozen 2023-2024 standardizer
    role_profiles = compute_functional_role_profiles(
        qual_df,
        full_preds,
        min_pitch_count=min_pitch_type_count,
        state_weights=state_weights,
        standardizer=role_standardizer,
    )
    if role_profiles.empty:
        del qual_df, full_preds, shape_preds
        gc.collect()
        return SeasonEvaluationContext(
            seasons=observed_seasons,
            pitchers={},
            role_profiles=role_profiles,
        )

    # Require at least min_repertoire_size qualifying pitch types per pitcher
    rep_sizes = role_profiles.groupby("pitcher").size()
    multi_pitch_ids = {
        int(cast(Any, pid)) for pid, k_cnt in rep_sizes.items() if int(k_cnt) >= min_repertoire_size
    }
    role_profiles = role_profiles.loc[role_profiles["pitcher"].isin(multi_pitch_ids)].reset_index(
        drop=True
    )
    if role_profiles.empty:
        del qual_df, full_preds, shape_preds
        gc.collect()
        return SeasonEvaluationContext(
            seasons=observed_seasons,
            pitchers={},
            role_profiles=role_profiles,
        )

    sim_matrices = build_pitcher_similarity_matrices(
        role_profiles,
        sigma=sigma,
        include_physical=True,
    )

    # Filter pitch table to surviving qualified pitchers and compute pitcher-level outcome summaries
    qual_df = qual_df.assign(
        _shape_expected_dre=shape_preds.expected_delta_re.astype(np.float64),
        _count_bucket=assign_count_bucket(qual_df["balls"], qual_df["strikes"]),
        _tto=np.clip(
            pd.to_numeric(qual_df["n_thruorder_pitcher"], errors="coerce")
            .fillna(1)
            .to_numpy(dtype=np.int8),
            MIN_TTO,
            MAX_TTO,
        ),
        _same_hand=pd.to_numeric(qual_df["same_hand"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int8),
        _pitch_type_str=qual_df["pitch_type"].astype("string"),
    )
    del full_preds, shape_preds
    gc.collect()

    qual_df = qual_df.loc[qual_df["pitcher"].isin(multi_pitch_ids)].reset_index(drop=True)

    # 4. Build representative physical + location profile per qualified (pitcher, pitch_type)
    #    and evaluate tier2_full_context across all 24 canonical states in one batched call.
    qual_pairs = set(
        zip(
            role_profiles["pitcher"].to_numpy(dtype=np.int64),
            role_profiles["pitch_type"].astype(str).to_numpy(),
            strict=True,
        )
    )
    pair_mask = np.fromiter(
        (
            (int(p), str(pt)) in qual_pairs
            for p, pt in zip(
                qual_df["pitcher"].to_numpy(dtype=np.int64),
                qual_df["_pitch_type_str"].to_numpy(),
                strict=True,
            )
        ),
        dtype=bool,
        count=len(qual_df),
    )
    rep_df = qual_df.loc[pair_mask]

    present_num_cols = [c for c in _REPRESENTATIVE_NUMERIC_COLS if c in rep_df.columns]
    rep_numeric = rep_df.groupby(["pitcher", "_pitch_type_str"], observed=True, as_index=False)[
        present_num_cols
    ].mean()
    rep_throws = (
        rep_df.groupby(["pitcher", "_pitch_type_str"], observed=True)["p_throws"]
        .agg(lambda s: _modal_string(s, "R"))
        .reset_index()
    )
    rep_profiles = rep_numeric.merge(
        rep_throws, on=["pitcher", "_pitch_type_str"], how="inner"
    ).rename(columns={"_pitch_type_str": "pitch_type"})

    # Expand representative profiles over all 24 canonical states
    n_rep = len(rep_profiles)
    n_states = len(ALL_CANONICAL_STATES)
    cf_base = rep_profiles.loc[np.repeat(np.arange(n_rep), n_states)].reset_index(drop=True)
    state_buckets = np.tile([s[0] for s in ALL_CANONICAL_STATES], n_rep)
    state_same_hand = np.tile([s[1] for s in ALL_CANONICAL_STATES], n_rep).astype(np.int8)
    state_tto = np.tile([s[2] for s in ALL_CANONICAL_STATES], n_rep).astype(np.int8)
    state_balls = np.tile(
        [COUNT_BUCKET_REPRESENTATIVE[s[0]][0] for s in ALL_CANONICAL_STATES], n_rep
    ).astype(np.int8)
    state_strikes = np.tile(
        [COUNT_BUCKET_REPRESENTATIVE[s[0]][1] for s in ALL_CANONICAL_STATES], n_rep
    ).astype(np.int8)

    cf_base["same_hand"] = state_same_hand
    cf_base["n_thruorder_pitcher"] = state_tto
    cf_base["balls"] = state_balls
    cf_base["strikes"] = state_strikes

    cf_preds = tier2_full_context.predict(cf_base, calibrated=True)
    cf_dre = np.asarray(cf_preds.expected_delta_re, dtype=np.float64)
    del cf_preds
    gc.collect()

    # Index counterfactual expected run values: (pitcher, pitch_type, state) -> E[delta_RE]
    cf_lookup: dict[tuple[int, str, GameState], float] = {}
    cf_pitchers = cf_base["pitcher"].to_numpy(dtype=np.int64)
    cf_ptypes = cf_base["pitch_type"].astype(str).to_numpy()
    for idx in range(len(cf_base)):
        st: GameState = (
            str(state_buckets[idx]),
            int(state_same_hand[idx]),
            int(state_tto[idx]),
        )
        cf_lookup[(int(cf_pitchers[idx]), str(cf_ptypes[idx]), st)] = float(cf_dre[idx])
    del cf_base, cf_dre
    gc.collect()

    # Pre-index raw and standardized 6D role vectors per (pitcher, pitch_type)
    raw_role_lookup: dict[tuple[int, str], dict[str, float]] = {}
    z_role_lookup: dict[tuple[int, str], dict[str, float]] = {}
    for _, r_row in role_profiles.iterrows():
        key = (int(r_row["pitcher"]), str(r_row["pitch_type"]))
        raw_role_lookup[key] = {col: float(r_row[col]) for col in ROLE_FEATURE_NAMES}
        z_role_lookup[key] = {
            col: float(r_row[f"z_{col}"])
            for col in ROLE_FEATURE_NAMES
            if f"z_{col}" in role_profiles.columns
        }

    # Determine xwOBA source column cleanly
    xwoba_col: str | None = None
    if "estimated_woba_using_speedangle" in qual_df.columns and bool(
        qual_df["estimated_woba_using_speedangle"].notna().any()
    ):
        xwoba_col = "estimated_woba_using_speedangle"
    elif "woba_value" in qual_df.columns and bool(qual_df["woba_value"].notna().any()):
        xwoba_col = "woba_value"

    # 5. Assemble PitcherContext objects
    pitcher_contexts: dict[int, PitcherContext] = {}
    season_label = observed_seasons[-1]

    for pid, grp in qual_df.groupby("pitcher", observed=True, sort=True):
        pitcher_id = int(cast(Any, pid))
        if pitcher_id not in sim_matrices:
            continue
        sim = sim_matrices[pitcher_id]
        ptypes = sim.pitch_types
        k_p = len(ptypes)
        ptype_to_idx = {pt: i for i, pt in enumerate(ptypes)}

        # Pitcher metadata & season outcomes (over all season pitches for that pitcher)
        p_name = (
            _modal_string(grp["player_name"], f"Pitcher {pitcher_id}")
            if "player_name" in grp.columns
            else f"Pitcher {pitcher_id}"
        )
        p_role = (
            _modal_string(grp["role"], ROLE_RELIEVER) if "role" in grp.columns else ROLE_STARTER
        )
        p_velo = (
            _modal_string(grp["velo_tier"], VELO_FINESSE)
            if "velo_tier" in grp.columns
            else VELO_FINESSE
        )
        p_slot = (
            _modal_string(grp["slot_tier"], SLOT_HIGH) if "slot_tier" in grp.columns else SLOT_HIGH
        )
        p_arch = (
            _modal_string(grp["archetype"], f"{p_role} | {p_velo} | {p_slot}")
            if "archetype" in grp.columns
            else f"{p_role} | {p_velo} | {p_slot}"
        )

        rv_per_100 = 100.0 * float(
            np.nanmean(pd.to_numeric(grp["delta_run_exp"], errors="coerce").to_numpy(dtype=float))
        )
        stuff_proxy = 100.0 * float(np.nanmean(grp["_shape_expected_dre"].to_numpy(dtype=float)))
        xwoba_val: float | None = None
        if xwoba_col is not None:
            xw_series = pd.to_numeric(grp[xwoba_col], errors="coerce").dropna()
            if not xw_series.empty:
                xwoba_val = float(xw_series.mean())

        # Counterfactual v_p(s) aligned to sim.pitch_types across all 24 canonical states
        v_by_state: dict[GameState, FloatArray] = {}
        for st in ALL_CANONICAL_STATES:
            v_vec = np.array(
                [cf_lookup[(pitcher_id, pt, st)] for pt in ptypes],
                dtype=np.float64,
            )
            v_by_state[st] = v_vec

        # Observed usage w_obs_p(s) and state frequencies pi_p(s) over qualifying pitch types
        grp_qual = grp.loc[grp["_pitch_type_str"].isin(ptypes)]
        state_counts: dict[GameState, int] = {}
        w_obs_by_state: dict[GameState, FloatArray] = {}
        for st_key, st_grp in grp_qual.groupby(
            ["_count_bucket", "_same_hand", "_tto"], observed=True
        ):
            bkt, sh, tto_val = cast(tuple[str, int, int], st_key)
            st_tuple: GameState = (str(bkt), int(sh), int(tto_val))
            counts_vec = np.zeros(k_p, dtype=np.float64)
            for pt_val, cnt in st_grp["_pitch_type_str"].value_counts().items():
                idx_p = ptype_to_idx.get(str(pt_val))
                if idx_p is not None:
                    counts_vec[idx_p] = float(cnt)
            total_st = float(np.sum(counts_vec))
            if total_st > 0.0:
                state_counts[st_tuple] = int(total_st)
                w_obs_by_state[st_tuple] = counts_vec / total_st

        total_qual = sum(state_counts.values())
        if total_qual == 0:
            continue
        state_probs = {st: float(cnt) / float(total_qual) for st, cnt in state_counts.items()}

        pitcher_contexts[pitcher_id] = PitcherContext(
            pitcher=pitcher_id,
            player_name=p_name,
            season=season_label,
            role=p_role,
            velo_tier=p_velo,
            slot_tier=p_slot,
            archetype=p_arch,
            n_pitches=int(len(grp)),
            n_qualified_pitches=int(total_qual),
            rv_per_100=rv_per_100,
            xwoba=xwoba_val,
            stuff_proxy=stuff_proxy,
            similarity=sim,
            raw_role_vectors={pt: raw_role_lookup[(pitcher_id, pt)] for pt in ptypes},
            z_role_vectors={pt: z_role_lookup[(pitcher_id, pt)] for pt in ptypes},
            v_by_state=v_by_state,
            w_obs_by_state=w_obs_by_state,
            state_counts=state_counts,
            state_probs=state_probs,
        )

    del qual_df, rep_df, rep_profiles
    gc.collect()

    return SeasonEvaluationContext(
        seasons=observed_seasons,
        pitchers=pitcher_contexts,
        role_profiles=role_profiles,
    )


def solve_pitcher_state_weights(
    pitcher_ctx: PitcherContext,
    params: TTOHyperparameters,
    *,
    states: Sequence[GameState] | None = None,
    tol: float = 1e-9,
    max_iter: int = 10_000,
    solve_cache: dict[tuple[int, GameState, float, float], tuple[FloatArray, float]] | None = None,
) -> tuple[dict[GameState, FloatArray], float]:
    """Solve optimal pitch-usage weights ``w^*_p(s)`` for a pitcher across selected states.

    Uses ``solve_mirror_descent`` for ``tau > 0``, ``solve_pgd(..., step_strategy="armijo")``
    for the boundary QP regime ``(lam > 0, tau == 0)``, and the exact LP vertex minimizer
    for ``(lam == 0, tau == 0)``. Returns ``(weights_by_state, max_kkt_stationarity_residual)``.
    """
    target_states = tuple(states) if states is not None else tuple(pitcher_ctx.state_probs.keys())
    gram = pitcher_ctx.similarity.gram_matrix
    k = len(pitcher_ctx.similarity.pitch_types)

    w_star_by_state: dict[GameState, FloatArray] = {}
    max_kkt = 0.0

    # Collect uncached strictly-interior (tau > 0) states for a single vectorized batch solve
    batch_states: list[GameState] = []
    batch_vs: list[FloatArray] = []
    batch_lams: list[float] = []
    batch_taus: list[float] = []

    for st in target_states:
        v = pitcher_ctx.v_by_state[st]
        tto = st[2]
        lam = params.lambda_for_tto(tto)
        tau = params.tau_for_tto(tto)

        cache_key = (pitcher_ctx.pitcher, st, lam, tau)
        if solve_cache is not None and cache_key in solve_cache:
            w_opt, stat_res = solve_cache[cache_key]
            w_star_by_state[st] = w_opt
            if stat_res > max_kkt:
                max_kkt = stat_res
        elif tau > 0.0:
            batch_states.append(st)
            batch_vs.append(v)
            batch_lams.append(lam)
            batch_taus.append(tau)
        else:
            if lam == 0.0:
                # Exact LP vertex minimizer: put mass 1.0 on minimum expected run value pitch
                w_opt = np.zeros(k, dtype=np.float64)
                w_opt[int(np.argmin(v))] = 1.0
                kkt = verify_kkt_conditions(w_opt, v, gram, lam, tau, tol=DEFAULT_KKT_TOL)
                stat_res = kkt.stationarity_residual
            else:
                res = solve_pgd(
                    v,
                    gram,
                    lam,
                    tau,
                    step_strategy="armijo",
                    max_iter=max_iter,
                    tol=tol,
                )
                w_opt = res.weights
                stat_res = res.kkt.stationarity_residual
            if solve_cache is not None:
                solve_cache[cache_key] = (w_opt, stat_res)
            w_star_by_state[st] = w_opt
            if stat_res > max_kkt:
                max_kkt = stat_res

    if batch_states:
        w_batch, stat_batch = solve_mirror_descent_batch(
            np.vstack(batch_vs),
            gram,
            np.asarray(batch_lams, dtype=np.float64),
            np.asarray(batch_taus, dtype=np.float64),
            max_iter=max_iter,
            tol=tol,
        )
        for idx, st in enumerate(batch_states):
            w_opt = w_batch[idx]
            stat_res = float(stat_batch[idx])
            if solve_cache is not None:
                solve_cache[(pitcher_ctx.pitcher, st, batch_lams[idx], batch_taus[idx])] = (
                    w_opt,
                    stat_res,
                )
            w_star_by_state[st] = w_opt
            if stat_res > max_kkt:
                max_kkt = stat_res

    return w_star_by_state, max_kkt


def evaluate_context_for_params(
    context: SeasonEvaluationContext,
    params: TTOHyperparameters,
    *,
    tol: float = 1e-9,
    max_iter: int = 10_000,
    solve_cache: dict[tuple[int, GameState, float, float], tuple[FloatArray, float]] | None = None,
) -> tuple[pd.DataFrame, float, float, float]:
    """Solve all qualified pitchers in ``context`` and compute state-weighted KL/L1 gaps.

    Returns ``(pitcher_df, max_kkt_residual, mean_max_optimal_weight, mean_normalized_entropy)``.
    """
    rows: list[dict[str, Any]] = []
    max_kkt_all = 0.0
    weighted_max_w_sum = 0.0
    weighted_norm_ent_sum = 0.0
    n_pitchers = 0

    for pid in sorted(context.pitchers.keys()):
        p_ctx = context.pitchers[pid]
        w_star_map, p_max_kkt = solve_pitcher_state_weights(
            p_ctx,
            params,
            tol=tol,
            max_iter=max_iter,
            solve_cache=solve_cache,
        )
        if p_max_kkt > max_kkt_all:
            max_kkt_all = p_max_kkt

        k_p = len(p_ctx.similarity.pitch_types)
        max_ent = float(np.log(float(k_p))) if k_p > 1 else 1.0

        gap_kl = 0.0
        gap_l1 = 0.0
        opt_ent = 0.0
        obs_ent = 0.0
        max_w_avg = 0.0

        for st, pi_s in p_ctx.state_probs.items():
            w_obs = p_ctx.w_obs_by_state[st]
            w_star = w_star_map[st]
            gap_kl += pi_s * compute_kl_divergence_safe(w_obs, w_star)
            gap_l1 += pi_s * compute_l1_tv_distance(w_obs, w_star)
            opt_ent += pi_s * shannon_entropy(w_star)
            obs_ent += pi_s * shannon_entropy(w_obs)
            max_w_avg += pi_s * float(np.max(w_star))

        weighted_max_w_sum += max_w_avg
        weighted_norm_ent_sum += opt_ent / max_ent
        n_pitchers += 1

        rows.append(
            {
                "pitcher": p_ctx.pitcher,
                "player_name": p_ctx.player_name,
                "season": p_ctx.season,
                "role": p_ctx.role,
                "velo_tier": p_ctx.velo_tier,
                "slot_tier": p_ctx.slot_tier,
                "archetype": p_ctx.archetype,
                "n_pitches": p_ctx.n_pitches,
                "n_qualified_pitches": p_ctx.n_qualified_pitches,
                "n_pitch_types": k_p,
                "rv_per_100": p_ctx.rv_per_100,
                "xwoba": p_ctx.xwoba if p_ctx.xwoba is not None else np.nan,
                "stuff_proxy": p_ctx.stuff_proxy,
                "optimality_gap_kl": gap_kl,
                "optimality_gap_l1": gap_l1,
                "mean_optimal_entropy": opt_ent,
                "mean_observed_entropy": obs_ent,
                "mean_max_optimal_weight": max_w_avg,
            }
        )

    table = pd.DataFrame(rows)
    mean_max_w = weighted_max_w_sum / float(n_pitchers) if n_pitchers > 0 else 0.0
    mean_norm_ent = weighted_norm_ent_sum / float(n_pitchers) if n_pitchers > 0 else 0.0
    return table, max_kkt_all, mean_max_w, mean_norm_ent


def _build_ols_design_matrix(
    df: pd.DataFrame,
    *,
    gap_col: str = "optimality_gap_kl",
    include_interaction: bool = False,
    include_arsenal_size: bool = False,
) -> tuple[FloatArray, list[str]]:
    """Build OLS design matrix for stuff_proxy, gap, archetypes, and optional controls."""
    n = len(df)
    is_starter = (df["role"].astype(str) == ROLE_STARTER).to_numpy(dtype=np.float64)
    is_finesse = (df["velo_tier"].astype(str) == VELO_FINESSE).to_numpy(dtype=np.float64)
    is_high_slot = (df["slot_tier"].astype(str) == SLOT_HIGH).to_numpy(dtype=np.float64)
    stuff = pd.to_numeric(df["stuff_proxy"], errors="coerce").to_numpy(dtype=np.float64)
    gap = pd.to_numeric(df[gap_col], errors="coerce").to_numpy(dtype=np.float64)

    cols: list[tuple[str, FloatArray]] = [
        ("intercept", np.ones(n, dtype=np.float64)),
        ("stuff_proxy", stuff),
        (gap_col, gap),
        ("is_starter", is_starter),
        ("is_finesse", is_finesse),
        ("is_high_slot", is_high_slot),
    ]
    if include_arsenal_size:
        arsenal_k = pd.to_numeric(df["n_pitch_types"], errors="coerce").to_numpy(dtype=np.float64)
        cols.append(("n_pitch_types", arsenal_k))
    if include_interaction:
        cols.append((f"{gap_col}_x_is_finesse", gap * is_finesse))

    names = [name for name, _ in cols]
    x_mat = np.column_stack([arr for _, arr in cols])
    return x_mat.astype(np.float64), names


def _cv_ols_rmse(
    df: pd.DataFrame,
    *,
    target_col: str = "rv_per_100",
    gap_col: str = "optimality_gap_kl",
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> float:
    """Compute deterministic K-fold CV RMSE for OLS predicting ``target_col``."""
    valid = df.dropna(subset=[target_col, "stuff_proxy", gap_col]).reset_index(drop=True)
    n = len(valid)
    if n < 3:
        return float("inf")

    x_mat, _ = _build_ols_design_matrix(valid, gap_col=gap_col, include_interaction=False)
    y = pd.to_numeric(valid[target_col], errors="coerce").to_numpy(dtype=np.float64)

    k_folds = min(n_splits, n)
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
    sq_errors: list[float] = []
    for train_idx, val_idx in kf.split(x_mat):
        beta, _, _, _ = np.linalg.lstsq(x_mat[train_idx], y[train_idx], rcond=None)
        preds = x_mat[val_idx] @ beta
        sq_errors.extend(((preds - y[val_idx]) ** 2).tolist())
    return float(np.sqrt(np.mean(sq_errors)))


def fit_ols_with_bootstrap(
    df: pd.DataFrame,
    *,
    target_col: str,
    gap_col: str = "optimality_gap_kl",
    include_interaction: bool = False,
    include_arsenal_size: bool = False,
    n_bootstrap: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fit OLS regression with deterministic nonparametric bootstrap 95% CIs and p-values."""
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}.")

    required_cols = [target_col, "stuff_proxy", gap_col]
    if include_arsenal_size:
        required_cols.append("n_pitch_types")
    valid = df.dropna(subset=required_cols).reset_index(drop=True)
    n = len(valid)
    if n < 3:
        return {
            "target": target_col,
            "gap_column": gap_col,
            "include_interaction": include_interaction,
            "include_arsenal_size": include_arsenal_size,
            "n_obs": n,
            "r_squared": None,
            "adj_r_squared": None,
            "rmse": None,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "coefficients": {},
        }

    x_mat, names = _build_ols_design_matrix(
        valid,
        gap_col=gap_col,
        include_interaction=include_interaction,
        include_arsenal_size=include_arsenal_size,
    )
    y = pd.to_numeric(valid[target_col], errors="coerce").to_numpy(dtype=np.float64)

    beta_hat, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    y_hat = x_mat @ beta_hat
    residuals = y - y_hat
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    p_non_intercept = len(names) - 1
    adj_r2 = (
        1.0 - (1.0 - r2) * (n - 1) / (n - p_non_intercept - 1)
        if n > p_non_intercept + 1
        else float("nan")
    )
    rmse = float(np.sqrt(ss_res / float(n)))

    # Nonparametric pairs bootstrap (deterministic with fixed seed)
    rng = np.random.default_rng(seed)
    boot_betas = np.empty((n_bootstrap, len(names)), dtype=np.float64)
    for b_idx in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        b_coef, _, _, _ = np.linalg.lstsq(x_mat[sample_idx], y[sample_idx], rcond=None)
        boot_betas[b_idx] = b_coef

    coefficients: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        samples = boot_betas[:, j]
        ci_low = float(np.quantile(samples, 0.025))
        ci_high = float(np.quantile(samples, 0.975))
        se = float(np.std(samples, ddof=1)) if n_bootstrap > 1 else 0.0
        # Two-sided sign-bootstrap p-value bounded in (0, 1]
        p_le = float(1 + int(np.sum(samples <= 0.0))) / float(n_bootstrap + 1)
        p_ge = float(1 + int(np.sum(samples >= 0.0))) / float(n_bootstrap + 1)
        p_val = min(1.0, 2.0 * min(p_le, p_ge))
        coefficients[name] = {
            "estimate": float(beta_hat[j]),
            "bootstrap_se": se,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "p_value": p_val,
        }

    return {
        "target": target_col,
        "gap_column": gap_col,
        "include_interaction": include_interaction,
        "include_arsenal_size": include_arsenal_size,
        "n_obs": int(n),
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "rmse": rmse,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "coefficients": coefficients,
    }


def calibrate_optimization_hyperparameters(
    val_context: SeasonEvaluationContext,
    *,
    lambda0_grid: Sequence[float] = DEFAULT_LAMBDA0_GRID,
    tau0_grid: Sequence[float] = DEFAULT_TAU0_GRID,
    gamma_tto_grid: Sequence[float] = DEFAULT_GAMMA_TTO_GRID,
    allowed_seasons: tuple[int, ...] = VAL_SEASONS,
    min_norm_entropy: float = DEFAULT_MIN_NORM_ENTROPY,
    max_norm_entropy: float = DEFAULT_MAX_NORM_ENTROPY,
    top_quartile_frac: float = TOP_QUARTILE_RUN_PREVENTION_FRAC,
    kkt_tol: float = DEFAULT_KKT_TOL,
    cv_splits: int = 5,
    seed: int = RANDOM_SEED,
    output_path: Path | None = None,
) -> CalibrationResult:
    """Tune ``(lambda0, tau0, gamma_tto)`` strictly on 2025 via Inverse Convex Optimization.

    Minimizes mean state-weighted ``D_KL(w_obs || w*)`` across top-quartile
    run-preventing 2025 pitchers (bottom 25% of 2025 ``rv_per_100``), subject to
    a non-degeneracy band rejecting both vertex collapse
    (``mean_normalized_entropy < min_norm_entropy``) and uniform collapse
    (``mean_normalized_entropy > max_norm_entropy``), as well as any KKT violation.
    """
    disallowed = [s for s in val_context.seasons if s not in allowed_seasons]
    if disallowed or not val_context.seasons:
        raise ValueError(
            f"Chronological split violation in calibrate_optimization_hyperparameters: "
            f"received seasons {list(val_context.seasons)}, but only {list(allowed_seasons)} "
            "are permitted for hyperparameter calibration."
        )
    if not val_context.pitchers:
        raise ValueError("Cannot calibrate optimization hyperparameters on 0 qualified pitchers.")
    if not (0.0 <= min_norm_entropy < max_norm_entropy <= 1.0):
        raise ValueError(
            f"Require 0 <= min_norm_entropy < max_norm_entropy <= 1, "
            f"got [{min_norm_entropy}, {max_norm_entropy}]."
        )
    if not (0.0 < top_quartile_frac <= 1.0):
        raise ValueError(f"top_quartile_frac must lie in (0, 1], got {top_quartile_frac}.")

    median_spread = compute_median_value_spread_per_state(val_context)

    # Identify top-quartile run-preventing 2025 pitchers (lowest 25% rv_per_100)
    all_rvs = np.array(
        [p_ctx.rv_per_100 for p_ctx in val_context.pitchers.values()],
        dtype=np.float64,
    )
    rv_cutoff = float(np.quantile(all_rvs, top_quartile_frac))
    top_q_ids = {
        pid for pid, p_ctx in val_context.pitchers.items() if p_ctx.rv_per_100 <= rv_cutoff
    }
    if not top_q_ids:
        best_pid = min(val_context.pitchers, key=lambda pid: val_context.pitchers[pid].rv_per_100)
        top_q_ids = {best_pid}

    solve_cache: dict[tuple[int, GameState, float, float], tuple[FloatArray, float]] = {}
    candidates: list[CalibrationCandidateMetrics] = []

    for lam0 in lambda0_grid:
        for tau0 in tau0_grid:
            for gamma in gamma_tto_grid:
                params = TTOHyperparameters(
                    lambda0=float(lam0),
                    tau0=float(tau0),
                    gamma_tto=float(gamma),
                )
                table, max_kkt, mean_max_w, mean_norm_ent = evaluate_context_for_params(
                    val_context,
                    params,
                    solve_cache=solve_cache,
                )
                top_q_mask = table["pitcher"].isin(top_q_ids)
                top_q_kl = float(table.loc[top_q_mask, "optimality_gap_kl"].mean())
                cv_rmse = _cv_ols_rmse(
                    table,
                    target_col="rv_per_100",
                    gap_col="optimality_gap_kl",
                    n_splits=cv_splits,
                    seed=seed,
                )

                degen_reason: str | None = None
                if not np.isfinite(top_q_kl):
                    degen_reason = "non_finite"
                elif max_kkt >= kkt_tol:
                    degen_reason = "kkt_violation"
                elif mean_norm_ent < min_norm_entropy:
                    degen_reason = "vertex_collapse"
                elif mean_norm_ent > max_norm_entropy:
                    degen_reason = "uniform_collapse"

                candidates.append(
                    CalibrationCandidateMetrics(
                        params=params,
                        top_quartile_mean_kl=top_q_kl,
                        cv_rmse=cv_rmse,
                        max_kkt_residual=max_kkt,
                        mean_max_optimal_weight=mean_max_w,
                        mean_normalized_entropy=mean_norm_ent,
                        mean_gap_kl=float(table["optimality_gap_kl"].mean()),
                        mean_gap_l1=float(table["optimality_gap_l1"].mean()),
                        is_degenerate=(degen_reason is not None),
                        degeneracy_reason=degen_reason,
                    )
                )

    valid_candidates = [c for c in candidates if not c.is_degenerate]
    if valid_candidates:
        best = min(
            valid_candidates,
            key=lambda c: (
                c.top_quartile_mean_kl,
                c.params.lambda0,
                c.params.tau0,
                c.params.gamma_tto,
            ),
        )
    else:
        # Graceful fallback (e.g. narrow synthetic grid): nearest candidate to entropy band
        converged = [
            c
            for c in candidates
            if np.isfinite(c.top_quartile_mean_kl) and c.max_kkt_residual < kkt_tol
        ]
        if not converged:
            raise RuntimeError("All hyperparameter calibration candidates failed KKT convergence.")

        def _band_distance(ent: float) -> float:
            if ent < min_norm_entropy:
                return min_norm_entropy - ent
            if ent > max_norm_entropy:
                return ent - max_norm_entropy
            return 0.0

        best = min(
            converged,
            key=lambda c: (
                _band_distance(c.mean_normalized_entropy),
                c.top_quartile_mean_kl,
            ),
        )

    result = CalibrationResult(
        selected_params=best.params,
        selected_top_quartile_mean_kl=best.top_quartile_mean_kl,
        selected_mean_normalized_entropy=best.mean_normalized_entropy,
        selected_cv_rmse=best.cv_rmse,
        selected_max_kkt_residual=best.max_kkt_residual,
        val_seasons=val_context.seasons,
        n_val_pitchers=len(val_context.pitchers),
        n_top_quartile_pitchers=len(top_q_ids),
        top_quartile_rv_per_100_cutoff=rv_cutoff,
        median_value_spread_per_state=median_spread,
        entropy_band=(float(min_norm_entropy), float(max_norm_entropy)),
        candidates=tuple(candidates),
    )
    if output_path is not None:
        save_calibrated_params(result, output_path)
    return result


def _compute_archetype_summaries(table: pd.DataFrame) -> dict[str, Any]:
    """Summarize 2026 optimality gaps and run prevention by exogenous archetype and velo tier."""
    by_archetype: dict[str, dict[str, Any]] = {}
    for arch, grp in table.groupby("archetype", sort=True):
        arch_name = str(arch)
        kl = grp["optimality_gap_kl"].to_numpy(dtype=np.float64)
        rv = grp["rv_per_100"].to_numpy(dtype=np.float64)
        corr: float | None = None
        if len(grp) >= 3 and float(np.std(kl)) > 1e-12 and float(np.std(rv)) > 1e-12:
            corr = float(np.corrcoef(kl, rv)[0, 1])
        xw = grp["xwoba"].dropna()
        by_archetype[arch_name] = {
            "n_pitchers": int(len(grp)),
            "mean_rv_per_100": float(grp["rv_per_100"].mean()),
            "mean_xwoba": float(xw.mean()) if not xw.empty else None,
            "mean_stuff_proxy": float(grp["stuff_proxy"].mean()),
            "mean_optimality_gap_kl": float(grp["optimality_gap_kl"].mean()),
            "mean_optimality_gap_l1": float(grp["optimality_gap_l1"].mean()),
            "corr_kl_rv_per_100": corr,
        }

    by_velo_tier: dict[str, dict[str, Any]] = {}
    for tier, grp in table.groupby("velo_tier", sort=True):
        tier_name = str(tier)
        kl = grp["optimality_gap_kl"].to_numpy(dtype=np.float64)
        rv = grp["rv_per_100"].to_numpy(dtype=np.float64)
        corr = None
        if len(grp) >= 3 and float(np.std(kl)) > 1e-12 and float(np.std(rv)) > 1e-12:
            corr = float(np.corrcoef(kl, rv)[0, 1])
        xw = grp["xwoba"].dropna()
        by_velo_tier[tier_name] = {
            "n_pitchers": int(len(grp)),
            "mean_rv_per_100": float(grp["rv_per_100"].mean()),
            "mean_xwoba": float(xw.mean()) if not xw.empty else None,
            "mean_stuff_proxy": float(grp["stuff_proxy"].mean()),
            "mean_optimality_gap_kl": float(grp["optimality_gap_kl"].mean()),
            "mean_optimality_gap_l1": float(grp["optimality_gap_l1"].mean()),
            "corr_kl_rv_per_100": corr,
        }

    return {"by_archetype": by_archetype, "by_velo_tier": by_velo_tier}


def run_out_of_sample_backtest(
    test_context: SeasonEvaluationContext,
    calibrated_params: TTOHyperparameters,
    *,
    calibration_summary: dict[str, Any] | None = None,
    allowed_seasons: tuple[int, ...] = TEST_SEASONS,
    n_bootstrap: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = RANDOM_SEED,
    kkt_tol: float = DEFAULT_KKT_TOL,
    metrics_output_path: Path | None = None,
    pitcher_csv_path: Path | None = None,
) -> BacktestResult:
    """Run the frozen 2026 out-of-sample backtest, bootstrap regressions, and 4-way ablation."""
    disallowed = [s for s in test_context.seasons if s not in allowed_seasons]
    if disallowed or not test_context.seasons:
        raise ValueError(
            f"Chronological split violation in run_out_of_sample_backtest: "
            f"received seasons {list(test_context.seasons)}, but only {list(allowed_seasons)} "
            "are permitted."
        )
    if not test_context.pitchers:
        raise ValueError("Cannot run 2026 backtest on 0 qualified pitchers.")

    median_spread_2026 = compute_median_value_spread_per_state(test_context)
    median_spread_2025 = (
        float(calibration_summary["median_value_spread_per_state"])
        if calibration_summary is not None
        and calibration_summary.get("median_value_spread_per_state") is not None
        else None
    )

    # 1. Full Pitch-Role Optimizer evaluation using frozen 2025 parameters
    pitcher_table, max_kkt, mean_max_w, mean_norm_ent = evaluate_context_for_params(
        test_context, calibrated_params
    )
    if max_kkt >= kkt_tol:
        raise RuntimeError(
            f"2026 optimization exceeded KKT stationarity tolerance: "
            f"max_kkt={max_kkt:.3e} >= {kkt_tol:.1e}."
        )

    # 2. OLS Regressions + Nonparametric Bootstrap (2,000 resamples)
    regressions: dict[str, Any] = {
        "rv_per_100_base": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_kl",
            include_interaction=False,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "rv_per_100_interaction": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_kl",
            include_interaction=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "rv_per_100_controlled_k": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_kl",
            include_interaction=False,
            include_arsenal_size=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "rv_per_100_controlled_k_interaction": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_kl",
            include_interaction=True,
            include_arsenal_size=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "rv_per_100_l1_base": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_l1",
            include_interaction=False,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "rv_per_100_l1_interaction": fit_ols_with_bootstrap(
            pitcher_table,
            target_col="rv_per_100",
            gap_col="optimality_gap_l1",
            include_interaction=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }

    has_xwoba = bool(pitcher_table["xwoba"].notna().sum() >= 3)
    if has_xwoba:
        regressions["xwoba_base"] = fit_ols_with_bootstrap(
            pitcher_table,
            target_col="xwoba",
            gap_col="optimality_gap_kl",
            include_interaction=False,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        regressions["xwoba_interaction"] = fit_ols_with_bootstrap(
            pitcher_table,
            target_col="xwoba",
            gap_col="optimality_gap_kl",
            include_interaction=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        regressions["xwoba_controlled_k"] = fit_ols_with_bootstrap(
            pitcher_table,
            target_col="xwoba",
            gap_col="optimality_gap_kl",
            include_interaction=False,
            include_arsenal_size=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        regressions["xwoba_controlled_k_interaction"] = fit_ols_with_bootstrap(
            pitcher_table,
            target_col="xwoba",
            gap_col="optimality_gap_kl",
            include_interaction=True,
            include_arsenal_size=True,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
    else:
        regressions["xwoba_base"] = None
        regressions["xwoba_interaction"] = None
        regressions["xwoba_controlled_k"] = None
        regressions["xwoba_controlled_k_interaction"] = None

    # 3. 4-Way Regularization Ablation on 2026 OOS
    ablation_specs: tuple[tuple[str, TTOHyperparameters], ...] = (
        ("unregularized_lp", TTOHyperparameters(0.0, 0.0, 0.0)),
        (
            "entropy_only",
            TTOHyperparameters(0.0, calibrated_params.tau0, calibrated_params.gamma_tto),
        ),
        (
            "similarity_only",
            TTOHyperparameters(calibrated_params.lambda0, 0.0, calibrated_params.gamma_tto),
        ),
        ("full_pitch_role_optimizer", calibrated_params),
    )

    ablation_report: dict[str, Any] = {}
    for arm_name, arm_params in ablation_specs:
        if arm_name == "full_pitch_role_optimizer":
            arm_df = pitcher_table
            arm_kkt = max_kkt
            arm_max_w = mean_max_w
            arm_norm_ent = mean_norm_ent
            arm_ols_kl = regressions["rv_per_100_base"]
            arm_ols_l1 = regressions["rv_per_100_l1_base"]
        else:
            arm_df, arm_kkt, arm_max_w, arm_norm_ent = evaluate_context_for_params(
                test_context, arm_params
            )
            arm_ols_kl = fit_ols_with_bootstrap(
                arm_df,
                target_col="rv_per_100",
                gap_col="optimality_gap_kl",
                include_interaction=False,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            arm_ols_l1 = fit_ols_with_bootstrap(
                arm_df,
                target_col="rv_per_100",
                gap_col="optimality_gap_l1",
                include_interaction=False,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

        ablation_report[arm_name] = {
            "params": arm_params.to_dict(),
            "max_kkt_residual": arm_kkt,
            "mean_max_optimal_weight": arm_max_w,
            "mean_normalized_entropy": arm_norm_ent,
            "mean_optimality_gap_kl": float(arm_df["optimality_gap_kl"].mean()),
            "mean_optimality_gap_l1": float(arm_df["optimality_gap_l1"].mean()),
            "rv_per_100_cv_rmse_kl": _cv_ols_rmse(
                arm_df, target_col="rv_per_100", gap_col="optimality_gap_kl", seed=seed
            ),
            "rv_per_100_cv_rmse_l1": _cv_ols_rmse(
                arm_df, target_col="rv_per_100", gap_col="optimality_gap_l1", seed=seed
            ),
            "ols_kl": arm_ols_kl,
            "ols_l1": arm_ols_l1,
        }

    # 4. Assemble full JSON report
    report: dict[str, Any] = _sanitize_for_json(
        {
            "metadata": {
                "test_seasons": list(test_context.seasons),
                "n_qualified_pitchers": int(len(pitcher_table)),
                "n_starters": int((pitcher_table["role"] == ROLE_STARTER).sum()),
                "n_relievers": int((pitcher_table["role"] == ROLE_RELIEVER).sum()),
                "has_xwoba": has_xwoba,
                "n_bootstrap": int(n_bootstrap),
                "random_seed": int(seed),
                "max_kkt_stationarity_residual": max_kkt,
                "mean_max_optimal_weight": mean_max_w,
                "mean_normalized_entropy": mean_norm_ent,
                "median_value_spread_per_state": (
                    median_spread_2025 if median_spread_2025 is not None else median_spread_2026
                ),
                "median_value_spread_per_state_2026": median_spread_2026,
                "frozen_2025_params": calibrated_params.to_dict(),
                "calibration_2025_summary": calibration_summary,
            },
            "summary": {
                "mean_rv_per_100": float(pitcher_table["rv_per_100"].mean()),
                "mean_xwoba": (
                    float(pitcher_table["xwoba"].dropna().mean()) if has_xwoba else None
                ),
                "mean_stuff_proxy": float(pitcher_table["stuff_proxy"].mean()),
                "mean_optimality_gap_kl": float(pitcher_table["optimality_gap_kl"].mean()),
                "mean_optimality_gap_l1": float(pitcher_table["optimality_gap_l1"].mean()),
            },
            "regressions": regressions,
            "archetype_summaries": _compute_archetype_summaries(pitcher_table),
            "ablation": ablation_report,
        }
    )

    if metrics_output_path is not None:
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = metrics_output_path.parent / f".{metrics_output_path.name}.tmp"
        tmp_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp_json.replace(metrics_output_path)

    if pitcher_csv_path is not None:
        pitcher_csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = pitcher_csv_path.parent / f".{pitcher_csv_path.name}.tmp"
        pitcher_table.sort_values("optimality_gap_kl", ascending=True).to_csv(tmp_csv, index=False)
        tmp_csv.replace(pitcher_csv_path)

    return BacktestResult(
        report=report,
        pitcher_table=pitcher_table,
        max_kkt_residual=max_kkt,
    )
