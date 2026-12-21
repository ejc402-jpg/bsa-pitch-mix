"""Statcast preprocessing: low-memory column pruning, LHP sign flip, game state, and archetypes."""

from __future__ import annotations

import gc
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rich.console import Console

from bsa_pitch_mix.config import (
    ALL_SEASONS,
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
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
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

# Strictly pruned raw Statcast columns needed for filtering, LHP arm-side
# normalization, game state, exogenous archetypes, hierarchical outcome targets,
# functional roles, and out-of-sample backtesting. Explicitly excludes `des` and
# ~87 unused tracking/score/deprecated columns.
REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    # Pitch & appearance identifiers / chronological split keys
    "pitcher",
    "player_name",
    "game_year",
    "game_pk",
    "at_bat_number",
    "pitch_number",
    "game_type",
    "inning",
    # Pitch classification, handedness, and game state
    "pitch_type",
    "p_throws",
    "stand",
    "balls",
    "strikes",
    "n_thruorder_pitcher",
    # Pitch physics & release ("Shape-Only" / Stuff features + arm-side normalization)
    "release_speed",
    "release_spin_rate",
    "release_extension",
    "pfx_x",
    "pfx_z",
    "release_pos_x",
    "release_pos_z",
    "arm_angle",
    # Pitch location ("Full Context" features + strike zone / chase)
    "plate_x",
    "plate_z",
    "zone",
    # Outcomes & targets (hierarchical heads, functional roles, RV/100, xwOBA)
    "description",
    "events",
    "bb_type",
    "launch_speed",
    "launch_angle",
    "delta_run_exp",
    "estimated_woba_using_speedangle",
)

ARCHETYPE_COLUMNS: tuple[str, ...] = ("role", "velo_tier", "slot_tier", "archetype")

LOW_CARDINALITY_CATEGORY_COLUMNS: tuple[str, ...] = (
    "pitch_type",
    "p_throws",
    "stand",
    "events",
    "description",
    "bb_type",
    "game_type",
    "player_name",
    *ARCHETYPE_COLUMNS,
)

_INT8_COLUMNS: frozenset[str] = frozenset(
    {
        "balls",
        "strikes",
        "n_thruorder_pitcher",
        "same_hand",
        "inning",
        "pitch_number",
        "zone",
    }
)
_INT16_COLUMNS: frozenset[str] = frozenset({"game_year", "at_bat_number"})
_INT32_COLUMNS: frozenset[str] = frozenset({"pitcher", "game_pk"})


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


@dataclass(frozen=True)
class SeasonPreprocessStats:
    """Per-season row count, timing, and memory telemetry."""

    season: int
    rows_loaded: int
    rows_kept: int
    elapsed_seconds: float
    rss_mb: float


@dataclass(frozen=True)
class SplitPreprocessSummary:
    """Summary returned after streaming low-memory preprocessing to Parquet splits."""

    split_paths: dict[str, Path]
    split_row_counts: dict[str, int]
    season_stats: tuple[SeasonPreprocessStats, ...]
    thresholds: ArchetypeThresholds


def _require_columns(df: pd.DataFrame, columns: Sequence[str], context: str) -> None:
    """Raise a descriptive ValueError if any required columns are absent."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {missing}")


def _get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def load_raw_parquet_columns(
    path: Path,
    columns: Sequence[str] = REQUIRED_RAW_COLUMNS,
) -> pd.DataFrame:
    """Read only the available subset of ``columns`` from a Statcast Parquet file.

    Inspects ``pyarrow.parquet.ParquetFile(path).schema.names`` first so missing
    optional columns (such as ``arm_angle`` on older/synthetic files) never crash.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw Statcast Parquet file not found: {path}")
    available = set(pq.ParquetFile(path).schema.names)
    selected = list(dict.fromkeys(col for col in columns if col in available))
    return pd.read_parquet(path, columns=selected, engine="pyarrow")


def _downcast_integer_series(series: pd.Series, min_bits: int = 8) -> pd.Series:
    """Downcast an integer-valued Series safely without overflowing bounds."""
    numeric = pd.to_numeric(series, errors="coerce")
    has_na = bool(numeric.isna().any())

    if numeric.dropna().empty:
        target_nullable = {8: "Int8", 16: "Int16", 32: "Int32"}.get(min_bits, "Int64")
        target_numpy: str = {8: "int8", 16: "int16", 32: "int32"}.get(min_bits, "int64")
        return numeric.astype(target_nullable if has_na else target_numpy)

    min_val = float(numeric.min())
    max_val = float(numeric.max())

    for bits, lo, hi, np_dtype, pd_dtype in (
        (8, -128, 127, np.int8, "Int8"),
        (16, -32768, 32767, np.int16, "Int16"),
        (32, -2147483648, 2147483647, np.int32, "Int32"),
    ):
        if bits >= min_bits and min_val >= lo and max_val <= hi:
            if has_na:
                return numeric.round().astype(pd_dtype)
            return numeric.astype(np_dtype)

    return numeric.round().astype("Int64") if has_na else numeric.astype(np.int64)


def downcast_dataframe(df: pd.DataFrame, *, inplace: bool = False) -> pd.DataFrame:
    """Downcast numeric columns to float32/int16/int8/int32 and low-cardinality strings to category.

    Preserves exact column semantics while cutting DataFrame memory by ~60–75%
    compared to default float64/Int64/string representations.
    """
    out = df if inplace else df.copy()
    category_set = set(LOW_CARDINALITY_CATEGORY_COLUMNS)

    for col in out.columns:
        series = out[col]
        if col in category_set:
            if isinstance(series.dtype, pd.CategoricalDtype):
                out[col] = series.cat.remove_unused_categories()
            else:
                out[col] = series.astype("category").cat.remove_unused_categories()
        elif col in _INT8_COLUMNS:
            out[col] = _downcast_integer_series(series, min_bits=8)
        elif col in _INT16_COLUMNS:
            out[col] = _downcast_integer_series(series, min_bits=16)
        elif col in _INT32_COLUMNS:
            out[col] = _downcast_integer_series(series, min_bits=32)
        elif pd.api.types.is_float_dtype(series.dtype):
            out[col] = series.astype(np.float32)
        elif pd.api.types.is_integer_dtype(series.dtype):
            out[col] = _downcast_integer_series(series, min_bits=8)

    return out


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

    # Standardize string filters without copying the full DataFrame first
    game_type = df["game_type"].astype("string").str.strip().str.upper()
    pitch_type = df["pitch_type"].astype("string").str.strip().str.upper()
    p_throws = df["p_throws"].astype("string").str.strip().str.upper()
    stand = df["stand"].astype("string").str.strip().str.upper()

    non_null_cols = [
        *REQUIRED_NON_NULL_COLUMNS,
        "p_throws",
        "stand",
        "balls",
        "strikes",
        "n_thruorder_pitcher",
    ]
    non_null_mask = df[non_null_cols].notna().all(axis=1)

    valid_mask = (
        non_null_mask
        & (game_type == REGULAR_SEASON_GAME_TYPE)
        & (pitch_type != "")
        & (~pitch_type.isin(INVALID_PITCH_TYPES))
        & p_throws.isin(VALID_HANDEDNESS)
        & stand.isin(VALID_HANDEDNESS)
        & df["balls"].between(MIN_BALLS, MAX_BALLS)
        & df["strikes"].between(MIN_STRIKES, MAX_STRIKES)
        & (df["n_thruorder_pitcher"] >= MIN_TTO)
    )
    mask_arr = valid_mask.fillna(False).to_numpy(dtype=bool)

    out = df.loc[mask_arr].copy()
    out["game_type"] = game_type.loc[mask_arr].to_numpy()
    out["pitch_type"] = pitch_type.loc[mask_arr].to_numpy()
    out["p_throws"] = p_throws.loc[mask_arr].to_numpy()
    out["stand"] = stand.loc[mask_arr].to_numpy()
    return out.reset_index(drop=True)


def normalize_handedness_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Apply orthogonal LHP sign reflection to horizontal Statcast coordinates.

    For left-handed pitchers (``p_throws == "L"``), multiplies ``pfx_x``,
    ``release_pos_x``, and ``plate_x`` by ``-1`` to create ``pfx_x_arm``,
    ``release_pos_x_arm``, and ``plate_x_arm``. Raw columns are preserved.
    """
    required = ("p_throws", *(src for src, _ in HORIZONTAL_ARM_COORD_MAP))
    _require_columns(df, required, "normalize_handedness_coordinates")

    handedness = df["p_throws"].astype("string").str.strip().str.upper()
    invalid_mask = ~handedness.isin(VALID_HANDEDNESS)
    if bool(invalid_mask.any()):
        bad_values = sorted(str(v) for v in handedness.loc[invalid_mask].unique())
        raise ValueError(
            f"normalize_handedness_coordinates encountered invalid p_throws values: {bad_values}"
        )

    out = df.copy()
    sign = np.where(handedness.to_numpy() == "L", np.float32(-1.0), np.float32(1.0))
    for src_col, dst_col in HORIZONTAL_ARM_COORD_MAP:
        # Adding +0.0 normalizes IEEE -0.0 to +0.0 for exact LHP/RHP symmetry
        vals = out[src_col].to_numpy(dtype=np.float32, na_value=np.nan)
        out[dst_col] = (vals * sign + np.float32(0.0)).astype(np.float32)

    return out


def add_game_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add standardized game-state columns ``(balls, strikes, same_hand, n_thruorder_pitcher)``."""
    required = ("balls", "strikes", "p_throws", "stand", "n_thruorder_pitcher")
    _require_columns(df, required, "add_game_state_features")

    out = df.copy()
    p_throws = out["p_throws"].astype("string").str.strip().str.upper()
    stand = out["stand"].astype("string").str.strip().str.upper()

    out["balls"] = out["balls"].astype(np.int8)
    out["strikes"] = out["strikes"].astype(np.int8)
    out["same_hand"] = (p_throws == stand).astype(np.int8)
    out["n_thruorder_pitcher"] = (
        out["n_thruorder_pitcher"].clip(lower=MIN_TTO, upper=MAX_TTO).astype(np.int8)
    )
    return out


def compute_fallback_arm_angle(df: pd.DataFrame) -> pd.Series:
    """Compute handedness-invariant fallback arm angle in degrees via ``atan2(z, |x|)``."""
    x_col = "release_pos_x_arm" if "release_pos_x_arm" in df.columns else "release_pos_x"
    _require_columns(df, ("release_pos_z", x_col), "compute_fallback_arm_angle")

    z_vals = df["release_pos_z"].to_numpy(dtype=np.float32, na_value=np.nan)
    abs_x_vals = np.abs(df[x_col].to_numpy(dtype=np.float32, na_value=np.nan))
    angles_deg = np.degrees(np.arctan2(z_vals, abs_x_vals)).astype(np.float32)
    return pd.Series(angles_deg, index=df.index, dtype=np.float32, name="fallback_arm_angle")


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

    # Extract only the minimal columns needed for exogenous aggregation
    work = pd.DataFrame(
        {
            "pitcher": df["pitcher"],
            "game_year": df["game_year"],
            "game_pk": df["game_pk"],
            "inning": df["inning"],
            "pitch_type": df["pitch_type"],
            "release_speed": df["release_speed"],
            "_fallback_arm_angle": compute_fallback_arm_angle(df),
            "_arm_angle": (
                pd.to_numeric(df["arm_angle"], errors="coerce").astype(np.float32)
                if "arm_angle" in df.columns
                else np.float32(np.nan)
            ),
        }
    )

    # 1. Role: fraction of appearances beginning in inning 1
    appearances = (
        work.groupby(["pitcher", "game_year", "game_pk"], observed=True, as_index=False)["inning"]
        .min()
        .rename(columns={"inning": "first_inning"})
    )
    appearances["started_game"] = (appearances["first_inning"] == 1).astype(np.int32)
    role_stats = appearances.groupby(["pitcher", "game_year"], observed=True, as_index=False).agg(
        games_pitched=("game_pk", "count"),
        games_started=("started_game", "sum"),
    )
    role_stats["starter_rate"] = role_stats["games_started"] / role_stats["games_pitched"]

    # 2. Primary fastball velocity (modal pitch among FF/SI/FC; fallback to fastest pitch type)
    pitch_stats = work.groupby(
        ["pitcher", "game_year", "pitch_type"], observed=True, as_index=False
    ).agg(
        pitch_count=("release_speed", "count"),
        mean_velo=("release_speed", "mean"),
    )
    pitch_stats["pitch_type"] = pitch_stats["pitch_type"].astype("string")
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
    slot_stats = work.groupby(["pitcher", "game_year"], observed=True, as_index=False).agg(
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
    existing_arch = [c for c in ARCHETYPE_COLUMNS if c in df.columns]
    base = df.drop(columns=existing_arch) if existing_arch else df
    if base.empty:
        out = base.copy()
        for col in ARCHETYPE_COLUMNS:
            out[col] = pd.Series(dtype="category")
        return out

    profiles = compute_pitcher_exogenous_profiles(base)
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
    for col in ARCHETYPE_COLUMNS:
        profiles[col] = profiles[col].astype("category")

    original_index = base.index
    merged = base.merge(
        profiles[["pitcher", "game_year", *ARCHETYPE_COLUMNS]],
        on=["pitcher", "game_year"],
        how="left",
        validate="many_to_one",
    )
    merged.index = original_index
    return merged


def _strip_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Remove unused categories from categorical columns so splits never leak category levels."""
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].cat.remove_unused_categories()
    return df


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

    train_df = _strip_unused_categories(
        df.loc[df["game_year"].isin(train_seasons)].reset_index(drop=True).copy()
    )
    val_df = _strip_unused_categories(
        df.loc[df["game_year"].isin(val_seasons)].reset_index(drop=True).copy()
    )
    test_df = _strip_unused_categories(
        df.loc[df["game_year"].isin(test_seasons)].reset_index(drop=True).copy()
    )
    return train_df, val_df, test_df


def clean_and_featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Run row-wise Statcast filtering, LHP normalization, game-state features, and downcasting."""
    filtered = filter_valid_pitches(df)
    normalized = normalize_handedness_coordinates(filtered)
    featurized = add_game_state_features(normalized)
    return downcast_dataframe(featurized, inplace=True)


def preprocess_splits(df: pd.DataFrame) -> ChronologicalSplits:
    """Execute end-to-end leak-free preprocessing across chronological splits.

    Fits archetype slot-tier medians exclusively on ``TRAIN_SEASONS`` (2023–2024)
    and transforms train, validation (2025), and test (2026) independently.
    """
    featurized = clean_and_featurize(df)
    train_raw, val_raw, test_raw = split_chronologically(featurized)

    thresholds = fit_archetype_thresholds(train_raw)
    train_out = downcast_dataframe(assign_archetypes(train_raw, thresholds), inplace=True)
    val_out = downcast_dataframe(assign_archetypes(val_raw, thresholds), inplace=True)
    test_out = downcast_dataframe(assign_archetypes(test_raw, thresholds), inplace=True)

    return ChronologicalSplits(
        train=train_out,
        val=val_out,
        test=test_out,
        thresholds=thresholds,
    )


def _write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    """Write a DataFrame to Parquet atomically via a temporary sibling file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    df.to_parquet(tmp_path, engine="pyarrow", index=False)
    tmp_path.replace(out_path)


def _load_and_featurize_season(
    season: int,
    *,
    raw_dir: Path,
    columns: Sequence[str],
    console: Console | None,
) -> tuple[pd.DataFrame, SeasonPreprocessStats]:
    """Load one season's pruned Parquet columns, clean/downcast, and log progress."""
    raw_path = raw_dir / f"statcast_{season}.parquet"
    t0 = time.perf_counter()
    raw_df = load_raw_parquet_columns(raw_path, columns=columns)
    rows_loaded = len(raw_df)

    season_df = clean_and_featurize(raw_df)
    del raw_df
    gc.collect()

    rows_kept = len(season_df)
    elapsed = time.perf_counter() - t0
    rss_mb = _get_process_rss_mb()
    stats = SeasonPreprocessStats(
        season=season,
        rows_loaded=rows_loaded,
        rows_kept=rows_kept,
        elapsed_seconds=elapsed,
        rss_mb=rss_mb,
    )

    if console is not None:
        keep_pct = (100.0 * rows_kept / rows_loaded) if rows_loaded > 0 else 0.0
        console.print(
            f"  [cyan]Season {season}:[/cyan] loaded {rows_loaded:,} rows -> "
            f"kept {rows_kept:,} ({keep_pct:.1f}%) | {elapsed:.2f}s | RSS {rss_mb:.1f} MiB"
        )
    return season_df, stats


def preprocess_seasons_to_parquet(
    seasons: Sequence[int] = ALL_SEASONS,
    *,
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    columns: Sequence[str] = REQUIRED_RAW_COLUMNS,
    console: Console | None = None,
) -> SplitPreprocessSummary:
    """Stream-preprocess cached raw Statcast seasons one split at a time into Parquet.

    Processes splits strictly sequentially — train (2023+2024), validation (2025),
    then test (2026) — writing each processed Parquet immediately and releasing
    memory (``del df; gc.collect()``) before loading the next split so all four
    raw seasons are never held in RAM simultaneously.
    """
    if not seasons:
        raise ValueError("seasons must be a non-empty sequence.")

    season_set = set(seasons)
    train_seasons = tuple(s for s in TRAIN_SEASONS if s in season_set)
    val_seasons = tuple(s for s in VAL_SEASONS if s in season_set)
    test_seasons = tuple(s for s in TEST_SEASONS if s in season_set)

    if not train_seasons:
        raise ValueError(
            f"At least one training season from {list(TRAIN_SEASONS)} is required to fit "
            f"exogenous archetype thresholds; received {list(seasons)}."
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    all_stats: list[SeasonPreprocessStats] = []
    split_paths: dict[str, Path] = {}
    split_row_counts: dict[str, int] = {}

    # 1. Train split (2023 + 2024): load & clean one season at a time, then fit thresholds
    if console is not None:
        console.print(
            f"[bold blue]Preprocessing train split[/bold blue] (seasons={list(train_seasons)})"
        )
    t_split = time.perf_counter()
    train_frames: list[pd.DataFrame] = []
    for season in train_seasons:
        frame, stats = _load_and_featurize_season(
            season, raw_dir=raw_dir, columns=columns, console=console
        )
        all_stats.append(stats)
        train_frames.append(frame)

    train_df = (
        train_frames[0] if len(train_frames) == 1 else pd.concat(train_frames, ignore_index=True)
    )
    del train_frames
    gc.collect()

    train_df = downcast_dataframe(train_df, inplace=True)
    thresholds = fit_archetype_thresholds(train_df, allowed_seasons=TRAIN_SEASONS)
    train_df = assign_archetypes(train_df, thresholds)
    train_df = downcast_dataframe(train_df, inplace=True)

    # Preserve empty-schema template in case val/test seasons were omitted
    empty_template = train_df.iloc[0:0].copy()

    train_path = processed_dir / "statcast_train.parquet"
    _write_parquet_atomic(train_df, train_path)
    split_paths["train"] = train_path
    split_row_counts["train"] = len(train_df)
    del train_df
    gc.collect()

    if console is not None:
        console.print(
            f"  [green]Saved train ({split_row_counts['train']:,} rows):[/green] {train_path} "
            f"| {time.perf_counter() - t_split:.2f}s | RSS {_get_process_rss_mb():.1f} MiB"
        )

    # 2. Validation (2025) and Test (2026) splits: load, transform, write, and free one by one
    for split_name, split_seasons in (("val", val_seasons), ("test", test_seasons)):
        out_path = processed_dir / f"statcast_{split_name}.parquet"
        t_split = time.perf_counter()

        if not split_seasons:
            _write_parquet_atomic(empty_template, out_path)
            split_paths[split_name] = out_path
            split_row_counts[split_name] = 0
            if console is not None:
                console.print(
                    f"  [yellow]Saved empty {split_name} split (0 rows):[/yellow] {out_path}"
                )
            continue

        if console is not None:
            console.print(
                f"[bold blue]Preprocessing {split_name} split[/bold blue] "
                f"(seasons={list(split_seasons)})"
            )

        split_frames: list[pd.DataFrame] = []
        for season in split_seasons:
            frame, stats = _load_and_featurize_season(
                season, raw_dir=raw_dir, columns=columns, console=console
            )
            all_stats.append(stats)
            split_frames.append(frame)

        split_df = (
            split_frames[0]
            if len(split_frames) == 1
            else pd.concat(split_frames, ignore_index=True)
        )
        del split_frames
        gc.collect()

        split_df = assign_archetypes(split_df, thresholds)
        split_df = downcast_dataframe(split_df, inplace=True)

        _write_parquet_atomic(split_df, out_path)
        split_paths[split_name] = out_path
        split_row_counts[split_name] = len(split_df)
        del split_df
        gc.collect()

        if console is not None:
            console.print(
                f"  [green]Saved {split_name} ({split_row_counts[split_name]:,} rows):[/green] "
                f"{out_path} | {time.perf_counter() - t_split:.2f}s | "
                f"RSS {_get_process_rss_mb():.1f} MiB"
            )

    del empty_template
    gc.collect()

    return SplitPreprocessSummary(
        split_paths=split_paths,
        split_row_counts=split_row_counts,
        season_stats=tuple(all_stats),
        thresholds=thresholds,
    )
