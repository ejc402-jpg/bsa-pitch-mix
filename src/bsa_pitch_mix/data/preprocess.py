"""Statcast preprocessing: filtering, LHP sign flip, game-state features, and archetypes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bsa_pitch_mix.config import (
    FASTBALL_PITCH_TYPES,
    HORIZONTAL_ARM_COORD_MAP,
    INVALID_PITCH_TYPES,
    MAX_BALLS,
    MAX_STRIKES,
    MAX_TTO,
    MIN_BALLS,
    MIN_STRIKES,
    MIN_TTO,
    POWER_VELO_THRESHOLD_MPH,
    REGULAR_SEASON_GAME_TYPE,
    REQUIRED_NON_NULL_COLUMNS,
    ROLE_RELIEVER,
    ROLE_STARTER,
    SLOT_HIGH,
    SLOT_MID_LOW,
    STARTER_RATE_THRESHOLD,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
    VALID_HANDEDNESS,
    VELO_FINESSE,
    VELO_POWER,
)

ARCHETYPE_COLUMNS: tuple[str, ...] = ("role", "velo_tier", "slot_tier", "archetype")


@dataclass(frozen=True)
class ArchetypeThresholds:
    """Exogenous archetype thresholds fitted strictly on training seasons."""

    arm_angle_median: float | None
    fallback_angle_median: float
    velo_threshold_mph: float = POWER_VELO_THRESHOLD_MPH
    starter_rate_threshold: float = STARTER_RATE_THRESHOLD
    fitted_seasons: tuple[int, ...] = TRAIN_SEASONS


@dataclass(frozen=True)
class ChronologicalSplits:
    """Leak-free preprocessed chronological train/validation/test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    thresholds: ArchetypeThresholds


def _require_columns(df: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    """Raise a descriptive ValueError if any required columns are absent."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}")


def filter_valid_pitches(df: pd.DataFrame) -> pd.DataFrame:
    """Filter raw Statcast pitches to valid regular-season observations.

    Enforces:
    - Regular season games only (``game_type == "R"``)
    - Valid ``pitch_type`` (drops nulls, blanks, and ``PO``, ``IN``, ``EP``, ``CS``)
    - Non-null core pitch & outcome fields (``release_speed``, ``pfx_x``, ``pfx_z``,
      ``plate_x``, ``plate_z``, ``delta_run_exp``) plus handedness and count fields
    - Valid handedness (``p_throws``, ``stand`` in ``{"L", "R"}``) and legal counts
    """
    required = (
        "game_type",
        *REQUIRED_NON_NULL_COLUMNS,
        "p_throws",
        "stand",
        "balls",
        "strikes",
        "n_thruorder_pitcher",
    )
    _require_columns(df, required, "filter_valid_pitches")

    out = df.copy()

    # Standardize string columns before filtering
    game_type = out["game_type"].astype("string").str.strip().str.upper()
    pitch_type = out["pitch_type"].astype("string").str.strip().str.upper()
    p_throws = out["p_throws"].astype("string").str.strip().str.upper()
    stand = out["stand"].astype("string").str.strip().str.upper()

    out["game_type"] = game_type
    out["pitch_type"] = pitch_type
    out["p_throws"] = p_throws
    out["stand"] = stand

    non_null_cols = [
        *REQUIRED_NON_NULL_COLUMNS,
        "p_throws",
        "stand",
        "balls",
        "strikes",
        "n_thruorder_pitcher",
    ]
    non_null_mask = out[non_null_cols].notna().all(axis=1)

    valid_mask = (
        non_null_mask
        & (out["game_type"] == REGULAR_SEASON_GAME_TYPE)
        & (out["pitch_type"] != "")
        & (~out["pitch_type"].isin(INVALID_PITCH_TYPES))
        & out["p_throws"].isin(VALID_HANDEDNESS)
        & out["stand"].isin(VALID_HANDEDNESS)
        & out["balls"].between(MIN_BALLS, MAX_BALLS)
        & out["strikes"].between(MIN_STRIKES, MAX_STRIKES)
        & (out["n_thruorder_pitcher"] >= MIN_TTO)
    )

    return out.loc[valid_mask].reset_index(drop=True)


def normalize_handedness_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Apply orthogonal LHP sign reflection to horizontal Statcast coordinates.

    For left-handed pitchers (``p_throws == "L"``), multiplies ``pfx_x``,
    ``release_pos_x``, and ``plate_x`` by ``-1`` to create ``pfx_x_arm``,
    ``release_pos_x_arm``, and ``plate_x_arm``. Raw columns are preserved.
    """
    required = ("p_throws", *(src for src, _ in HORIZONTAL_ARM_COORD_MAP))
    _require_columns(df, required, "normalize_handedness_coordinates")

    out = df.copy()
    handedness = out["p_throws"].astype("string").str.strip().str.upper()
    invalid_mask = ~handedness.isin(VALID_HANDEDNESS)
    if bool(invalid_mask.any()):
        bad_values = sorted(str(v) for v in handedness.loc[invalid_mask].unique())
        raise ValueError(
            f"normalize_handedness_coordinates encountered invalid p_throws values: {bad_values}"
        )

    sign = np.where(handedness.to_numpy() == "L", -1.0, 1.0)
    for src_col, dst_col in HORIZONTAL_ARM_COORD_MAP:
        # Adding 0.0 normalizes IEEE -0.0 to +0.0 for exact LHP/RHP symmetry
        out[dst_col] = out[src_col].astype(float) * sign + 0.0

    return out


def add_game_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add standardized game-state columns ``(balls, strikes, same_hand, n_thruorder_pitcher)``."""
    required = ("balls", "strikes", "p_throws", "stand", "n_thruorder_pitcher")
    _require_columns(df, required, "add_game_state_features")

    out = df.copy()
    p_throws = out["p_throws"].astype("string").str.strip().str.upper()
    stand = out["stand"].astype("string").str.strip().str.upper()

    out["balls"] = out["balls"].astype(np.int64)
    out["strikes"] = out["strikes"].astype(np.int64)
    out["same_hand"] = (p_throws == stand).astype(np.int8)
    out["n_thruorder_pitcher"] = (
        out["n_thruorder_pitcher"].astype(np.int64).clip(lower=MIN_TTO, upper=MAX_TTO)
    )
    return out


def compute_fallback_arm_angle(df: pd.DataFrame) -> pd.Series:
    """Compute handedness-invariant fallback arm angle in degrees via ``atan2(z, |x|)``."""
    x_col = "release_pos_x_arm" if "release_pos_x_arm" in df.columns else "release_pos_x"
    _require_columns(df, ("release_pos_z", x_col), "compute_fallback_arm_angle")

    z_vals = df["release_pos_z"].astype(float).to_numpy()
    abs_x_vals = np.abs(df[x_col].astype(float).to_numpy())
    angles_deg = np.degrees(np.arctan2(z_vals, abs_x_vals))
    return pd.Series(angles_deg, index=df.index, dtype=float, name="fallback_arm_angle")


def compute_pitcher_exogenous_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate strictly exogenous pitcher-season profile features.

    Grouped by ``(pitcher, game_year)`` so multi-season frames never leak future
    season information into earlier seasons. Uses only exogenous physical and
    usage-role attributes (no outcome stats such as K%, GB%, FB%, or run values).
    """
    x_col = "release_pos_x_arm" if "release_pos_x_arm" in df.columns else "release_pos_x"
    required = (
        "pitcher",
        "game_year",
        "game_pk",
        "inning",
        "pitch_type",
        "release_speed",
        "release_pos_z",
        x_col,
    )
    _require_columns(df, required, "compute_pitcher_exogenous_profiles")

    if df.empty:
        return pd.DataFrame(
            columns=[
                "pitcher",
                "game_year",
                "games_pitched",
                "games_started",
                "starter_rate",
                "primary_fastball_type",
                "primary_fastball_velo",
                "mean_arm_angle",
                "mean_fallback_arm_angle",
            ]
        )

    work = df.copy()
    work["_fallback_arm_angle"] = compute_fallback_arm_angle(work)
    if "arm_angle" in work.columns:
        work["_arm_angle"] = pd.to_numeric(work["arm_angle"], errors="coerce")
    else:
        work["_arm_angle"] = np.nan

    # 1. Role: fraction of appearances beginning in inning 1
    appearances = (
        work.groupby(["pitcher", "game_year", "game_pk"], as_index=False)["inning"]
        .min()
        .rename(columns={"inning": "first_inning"})
    )
    appearances["started_game"] = (appearances["first_inning"] == 1).astype(np.int64)
    role_stats = appearances.groupby(["pitcher", "game_year"], as_index=False).agg(
        games_pitched=("game_pk", "count"),
        games_started=("started_game", "sum"),
    )
    role_stats["starter_rate"] = role_stats["games_started"] / role_stats["games_pitched"]

    # 2. Primary fastball velocity (modal pitch among FF/SI/FC; fallback to fastest pitch type)
    pitch_stats = work.groupby(["pitcher", "game_year", "pitch_type"], as_index=False).agg(
        pitch_count=("release_speed", "count"),
        mean_velo=("release_speed", "mean"),
    )
    pitch_stats["is_fastball"] = pitch_stats["pitch_type"].isin(FASTBALL_PITCH_TYPES)

    # Sort so row 0 per (pitcher, game_year) is:
    # - Fastball preferred over non-fastball
    # - Among fastballs: highest pitch_count, tie-broken by highest mean_velo, then pitch_type
    # - Among non-fastballs (fallback if no fastballs): highest mean_velo, then pitch_count
    fb_stats = (
        pitch_stats.loc[pitch_stats["is_fastball"]]
        .sort_values(
            by=["pitcher", "game_year", "pitch_count", "mean_velo", "pitch_type"],
            ascending=[True, True, False, False, True],
        )
        .drop_duplicates(subset=["pitcher", "game_year"], keep="first")
    )
    fallback_velo = pitch_stats.sort_values(
        by=["pitcher", "game_year", "mean_velo", "pitch_count", "pitch_type"],
        ascending=[True, True, False, False, True],
    ).drop_duplicates(subset=["pitcher", "game_year"], keep="first")
    velo_stats = (
        pd.concat([fb_stats, fallback_velo], ignore_index=True)
        .drop_duplicates(subset=["pitcher", "game_year"], keep="first")[
            ["pitcher", "game_year", "pitch_type", "mean_velo"]
        ]
        .rename(
            columns={
                "pitch_type": "primary_fastball_type",
                "mean_velo": "primary_fastball_velo",
            }
        )
    )

    # 3. Arm slot: Statcast arm_angle mean + handedness-invariant fallback angle mean
    slot_stats = work.groupby(["pitcher", "game_year"], as_index=False).agg(
        mean_arm_angle=("_arm_angle", "mean"),
        mean_fallback_arm_angle=("_fallback_arm_angle", "mean"),
    )

    profiles = role_stats.merge(velo_stats, on=["pitcher", "game_year"], how="inner").merge(
        slot_stats, on=["pitcher", "game_year"], how="inner"
    )
    return profiles


def fit_archetype_thresholds(
    train_df: pd.DataFrame,
    *,
    allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
    velo_threshold_mph: float = POWER_VELO_THRESHOLD_MPH,
    starter_rate_threshold: float = STARTER_RATE_THRESHOLD,
) -> ArchetypeThresholds:
    """Fit arm-slot median thresholds strictly on training seasons (2023–2024).

    Raises ``ValueError`` if ``train_df`` is empty or contains any season outside
    ``allowed_seasons`` to enforce zero chronological leakage.
    """
    _require_columns(train_df, ("game_year",), "fit_archetype_thresholds")
    if train_df.empty:
        raise ValueError("Cannot fit archetype thresholds on an empty training DataFrame.")

    observed_seasons = tuple(sorted(int(y) for y in train_df["game_year"].dropna().unique()))
    disallowed = [season for season in observed_seasons if season not in allowed_seasons]
    if disallowed:
        raise ValueError(
            "Chronological data leakage detected: fit_archetype_thresholds received "
            f"non-training seasons {disallowed}. Allowed training seasons: {list(allowed_seasons)}."
        )

    profiles = compute_pitcher_exogenous_profiles(train_df)
    valid_arm_angles = profiles["mean_arm_angle"].dropna()
    arm_angle_median: float | None = (
        float(valid_arm_angles.median()) if not valid_arm_angles.empty else None
    )

    valid_fallback = profiles["mean_fallback_arm_angle"].dropna()
    if valid_fallback.empty:
        raise ValueError(
            "Unable to compute fallback_angle_median: all release coordinates are null."
        )
    fallback_angle_median = float(valid_fallback.median())

    return ArchetypeThresholds(
        arm_angle_median=arm_angle_median,
        fallback_angle_median=fallback_angle_median,
        velo_threshold_mph=velo_threshold_mph,
        starter_rate_threshold=starter_rate_threshold,
        fitted_seasons=observed_seasons,
    )


def assign_archetypes(df: pd.DataFrame, thresholds: ArchetypeThresholds) -> pd.DataFrame:
    """Assign the 8 exogenous pitcher archetypes using pre-fitted training thresholds.

    Cells (2 x 2 x 2 = 8):
    - ``role``: ``Starter`` vs. ``Reliever``
    - ``velo_tier``: ``Power`` (>= 95.0 mph primary fastball) vs. ``Finesse`` (< 95.0 mph)
    - ``slot_tier``: ``High Slot`` vs. ``Mid/Low Slot`` (training median on ``arm_angle``,
      falling back to training median on ``atan2(release_pos_z, |release_pos_x|)`` when missing)
    - ``archetype``: ``"{role} | {velo_tier} | {slot_tier}"``
    """
    out = df.drop(columns=[c for c in ARCHETYPE_COLUMNS if c in df.columns]).copy()
    if out.empty:
        for col in ARCHETYPE_COLUMNS:
            out[col] = pd.Series(dtype="string")
        return out

    profiles = compute_pitcher_exogenous_profiles(out)
    profiles["role"] = np.where(
        profiles["starter_rate"] >= thresholds.starter_rate_threshold,
        ROLE_STARTER,
        ROLE_RELIEVER,
    )
    profiles["velo_tier"] = np.where(
        profiles["primary_fastball_velo"] >= thresholds.velo_threshold_mph,
        VELO_POWER,
        VELO_FINESSE,
    )

    use_statcast_angle = profiles["mean_arm_angle"].notna() & (
        thresholds.arm_angle_median is not None
    )
    if thresholds.arm_angle_median is not None:
        is_high_statcast = profiles["mean_arm_angle"] >= thresholds.arm_angle_median
    else:
        is_high_statcast = pd.Series(False, index=profiles.index)

    is_high_fallback = profiles["mean_fallback_arm_angle"] >= thresholds.fallback_angle_median
    is_high_slot = np.where(use_statcast_angle, is_high_statcast, is_high_fallback)
    profiles["slot_tier"] = np.where(is_high_slot, SLOT_HIGH, SLOT_MID_LOW)

    profiles["archetype"] = (
        profiles["role"] + " | " + profiles["velo_tier"] + " | " + profiles["slot_tier"]
    )

    original_index = out.index
    merged = out.merge(
        profiles[["pitcher", "game_year", *ARCHETYPE_COLUMNS]],
        on=["pitcher", "game_year"],
        how="left",
        validate="many_to_one",
    )
    merged.index = original_index
    return merged


def split_chronologically(
    df: pd.DataFrame,
    *,
    train_seasons: tuple[int, ...] = TRAIN_SEASONS,
    val_seasons: tuple[int, ...] = VAL_SEASONS,
    test_seasons: tuple[int, ...] = TEST_SEASONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partition pitches strictly by ``game_year`` into disjoint train/val/test frames."""
    _require_columns(df, ("game_year",), "split_chronologically")

    train_set = set(train_seasons)
    val_set = set(val_seasons)
    test_set = set(test_seasons)
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Train, validation, and test season splits must be mutually disjoint.")

    train_df = df.loc[df["game_year"].isin(train_seasons)].reset_index(drop=True).copy()
    val_df = df.loc[df["game_year"].isin(val_seasons)].reset_index(drop=True).copy()
    test_df = df.loc[df["game_year"].isin(test_seasons)].reset_index(drop=True).copy()
    return train_df, val_df, test_df


def clean_and_featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Run pure row-wise Statcast filtering, handedness normalization, and game-state features."""
    filtered = filter_valid_pitches(df)
    normalized = normalize_handedness_coordinates(filtered)
    featurized = add_game_state_features(normalized)
    return featurized


def preprocess_splits(df: pd.DataFrame) -> ChronologicalSplits:
    """Execute end-to-end leak-free preprocessing across chronological splits.

    Fits archetype slot-tier medians exclusively on ``TRAIN_SEASONS`` (2023–2024)
    and transforms train, validation (2025), and test (2026) independently.
    """
    featurized = clean_and_featurize(df)
    train_raw, val_raw, test_raw = split_chronologically(featurized)

    thresholds = fit_archetype_thresholds(train_raw)
    train_out = assign_archetypes(train_raw, thresholds)
    val_out = assign_archetypes(val_raw, thresholds)
    test_out = assign_archetypes(test_raw, thresholds)

    return ChronologicalSplits(
        train=train_out,
        val=val_out,
        test=test_out,
        thresholds=thresholds,
    )
