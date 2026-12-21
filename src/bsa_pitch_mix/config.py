"""Project-wide configuration, paths, chronological splits, and schema constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Repository & Artifact Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
FIGURES_DIR: Path = ARTIFACTS_DIR / "figures"
METRICS_DIR: Path = ARTIFACTS_DIR / "metrics"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"


@dataclass(frozen=True)
class PathConfig:
    """Resolved filesystem paths for raw data, processed splits, and artifacts."""

    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = RAW_DATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR
    artifacts_dir: Path = ARTIFACTS_DIR
    figures_dir: Path = FIGURES_DIR
    metrics_dir: Path = METRICS_DIR
    models_dir: Path = MODELS_DIR

    def raw_season_path(self, season: int) -> Path:
        """Return the cached raw Statcast Parquet path for a given season."""
        return self.raw_data_dir / f"statcast_{season}.parquet"

    def processed_split_path(self, split: str) -> Path:
        """Return the processed Parquet path for a chronological split (train/val/test)."""
        return self.processed_data_dir / f"statcast_{split}.parquet"

    def ensure_directories(self) -> None:
        """Create standard data and artifact directories if they do not exist."""
        for directory in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.artifacts_dir,
            self.figures_dir,
            self.metrics_dir,
            self.models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


DEFAULT_PATHS = PathConfig()

# ---------------------------------------------------------------------------
# Strict Chronological Splits (Zero Leakage)
# ---------------------------------------------------------------------------
TRAIN_SEASONS: tuple[int, ...] = (2023, 2024)
VAL_SEASONS: tuple[int, ...] = (2025,)
TEST_SEASONS: tuple[int, ...] = (2026,)
ALL_SEASONS: tuple[int, ...] = (*TRAIN_SEASONS, *VAL_SEASONS, *TEST_SEASONS)

# Inclusive regular-season pull windows (game_type == "R" filters out spring/postseason)
SEASON_DATE_RANGES: dict[int, tuple[str, str]] = {
    2023: ("2023-03-30", "2023-10-02"),
    2024: ("2024-03-20", "2024-10-01"),
    2025: ("2025-03-18", "2025-09-29"),
    2026: ("2026-03-25", "2026-09-30"),
}

DEFAULT_CHUNK_DAYS: int = 10
MIN_CHUNK_DAYS: int = 1
MAX_CHUNK_DAYS: int = 14

# ---------------------------------------------------------------------------
# Statcast Filtering & Feature Schema
# ---------------------------------------------------------------------------
REGULAR_SEASON_GAME_TYPE: str = "R"
INVALID_PITCH_TYPES: frozenset[str] = frozenset({"PO", "IN", "EP", "CS"})
VALID_HANDEDNESS: frozenset[str] = frozenset({"L", "R"})

REQUIRED_NON_NULL_COLUMNS: tuple[str, ...] = (
    "pitch_type",
    "release_speed",
    "pfx_x",
    "pfx_z",
    "plate_x",
    "plate_z",
    "delta_run_exp",
)

HORIZONTAL_ARM_COORD_MAP: tuple[tuple[str, str], ...] = (
    ("pfx_x", "pfx_x_arm"),
    ("release_pos_x", "release_pos_x_arm"),
    ("plate_x", "plate_x_arm"),
)

GAME_STATE_COLUMNS: tuple[str, ...] = (
    "balls",
    "strikes",
    "same_hand",
    "n_thruorder_pitcher",
)

MIN_BALLS: int = 0
MAX_BALLS: int = 3
MIN_STRIKES: int = 0
MAX_STRIKES: int = 2
MIN_TTO: int = 1
MAX_TTO: int = 3

STATCAST_DEDUP_KEYS: tuple[str, ...] = ("game_pk", "at_bat_number", "pitch_number")

# ---------------------------------------------------------------------------
# Exogenous Pitcher Archetypes (2 x 2 x 2 = 8 Non-Circular Cells)
# ---------------------------------------------------------------------------
FASTBALL_PITCH_TYPES: tuple[str, ...] = ("FF", "SI", "FC")
POWER_VELO_THRESHOLD_MPH: float = 95.0
STARTER_RATE_THRESHOLD: float = 0.5

ROLE_STARTER: str = "Starter"
ROLE_RELIEVER: str = "Reliever"
VELO_POWER: str = "Power"
VELO_FINESSE: str = "Finesse"
SLOT_HIGH: str = "High Slot"
SLOT_MID_LOW: str = "Mid/Low Slot"

ARCHETYPE_ROLES: tuple[str, str] = (ROLE_STARTER, ROLE_RELIEVER)
ARCHETYPE_VELO_TIERS: tuple[str, str] = (VELO_POWER, VELO_FINESSE)
ARCHETYPE_SLOT_TIERS: tuple[str, str] = (SLOT_HIGH, SLOT_MID_LOW)

EXOGENOUS_ARCHETYPES: tuple[str, ...] = tuple(
    f"{role} | {velo} | {slot}"
    for role in ARCHETYPE_ROLES
    for velo in ARCHETYPE_VELO_TIERS
    for slot in ARCHETYPE_SLOT_TIERS
)

# ---------------------------------------------------------------------------
# Section 3: Hierarchical Outcome Models, Feature Views & Calibration
# ---------------------------------------------------------------------------
MODEL_COMPARISON_METRICS_PATH: Path = METRICS_DIR / "model_comparison.json"

SHAPE_ONLY_NUMERIC_FEATURES: tuple[str, ...] = (
    "release_speed",
    "pfx_x_arm",
    "pfx_z",
    "release_spin_rate",
    "release_extension",
    "release_pos_x_arm",
    "release_pos_z",
    "arm_angle",
    "same_hand",
)

SHAPE_ONLY_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "pitch_type",
    "p_throws",
)

FULL_CONTEXT_EXTRA_NUMERIC_FEATURES: tuple[str, ...] = (
    "plate_x_arm",
    "plate_z",
    "balls",
    "strikes",
    "n_thruorder_pitcher",
)

FULL_CONTEXT_NUMERIC_FEATURES: tuple[str, ...] = (
    *SHAPE_ONLY_NUMERIC_FEATURES,
    *FULL_CONTEXT_EXTRA_NUMERIC_FEATURES,
)

FULL_CONTEXT_CATEGORICAL_FEATURES: tuple[str, ...] = SHAPE_ONLY_CATEGORICAL_FEATURES

SWING_DESCRIPTIONS: frozenset[str] = frozenset(
    {
        "swinging_strike",
        "swinging_strike_blocked",
        "foul",
        "foul_tip",
        "foul_bunt",
        "missed_bunt",
        "bunt_foul_tip",
        "hit_into_play",
        "hit_into_play_no_out",
        "hit_into_play_score",
    }
)
CALLED_STRIKE_DESCRIPTIONS: frozenset[str] = frozenset({"called_strike"})
WHIFF_DESCRIPTIONS: frozenset[str] = frozenset(
    {
        "swinging_strike",
        "swinging_strike_blocked",
        "foul_tip",
        "missed_bunt",
    }
)
BIP_DESCRIPTIONS: frozenset[str] = frozenset(
    {
        "hit_into_play",
        "hit_into_play_no_out",
        "hit_into_play_score",
    }
)
HARD_HIT_EXIT_VELO_MPH: float = 95.0

PRIMARY_BINARY_HEADS: tuple[str, ...] = ("swing", "called_strike", "whiff", "bip")
BIP_ROLE_BINARY_HEADS: tuple[str, ...] = ("gb", "pu", "hard_hit")
ALL_BINARY_HEADS: tuple[str, ...] = (*PRIMARY_BINARY_HEADS, *BIP_ROLE_BINARY_HEADS)

PROB_CLIP_EPS: float = 1e-6
ECE_NUM_BINS: int = 15

# ---------------------------------------------------------------------------
# Section 4–5: Functional Pitch Roles, Similarity & Optimization Defaults
# ---------------------------------------------------------------------------
ROLE_FEATURE_NAMES: tuple[str, ...] = (
    "called_strike_given_take",
    "chase_rate",
    "whiff_given_swing",
    "gb_given_bip",
    "pu_given_bip",
    "weak_contact_given_bip",
)

PHYSICAL_SIMILARITY_COLUMNS: tuple[str, ...] = (
    "release_speed",
    "pfx_x_arm",
    "pfx_z",
    "release_spin_rate",
    "release_extension",
)

STRIKE_ZONE_OUT_OF_ZONE_CODES: frozenset[int] = frozenset({11, 12, 13, 14})
STRIKE_ZONE_HALF_WIDTH_FT: float = 0.83
STRIKE_ZONE_BOT_FT: float = 1.5
STRIKE_ZONE_TOP_FT: float = 3.5

DEFAULT_PSD_TOL: float = 1e-10
DEFAULT_KKT_TOL: float = 1e-7

# ---------------------------------------------------------------------------
# Section 6: Out-of-Sample Evaluation, Calibration & Case Studies
# ---------------------------------------------------------------------------
CALIBRATED_OPT_PARAMS_PATH: Path = METRICS_DIR / "calibrated_optimization_params_2025.json"
BACKTEST_METRICS_PATH: Path = METRICS_DIR / "backtest_2026.json"
PITCHER_OPTIMALITY_CSV_PATH: Path = METRICS_DIR / "pitcher_optimality_2026.csv"
CASE_STUDIES_PATH: Path = METRICS_DIR / "case_studies_2026.json"

COUNT_BUCKETS: tuple[str, ...] = ("ahead", "even", "behind", "two_strike")
COUNT_BUCKET_REPRESENTATIVE: dict[str, tuple[int, int]] = {
    "ahead": (0, 1),
    "even": (0, 0),
    "behind": (2, 1),
    "two_strike": (1, 2),
}

DEFAULT_LAMBDA0_GRID: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.04)
DEFAULT_TAU0_GRID: tuple[float, ...] = (0.001, 0.003, 0.006, 0.012, 0.025)
DEFAULT_GAMMA_TTO_GRID: tuple[float, ...] = (0.0, 0.25, 0.5)

DEFAULT_MIN_NORM_ENTROPY: float = 0.55
DEFAULT_MAX_NORM_ENTROPY: float = 0.90
TOP_QUARTILE_RUN_PREVENTION_FRAC: float = 0.25

BOOTSTRAP_N_RESAMPLES: int = 2000
NAMED_CASE_STUDY_PITCHERS: tuple[str, ...] = (
    "Gray, Sonny",
    "Webb, Logan",
    "Imanaga, Shota",
)

# ---------------------------------------------------------------------------
# Qualification & Optimization Defaults (referenced in later phases)
# ---------------------------------------------------------------------------
MIN_PITCH_TYPE_COUNT: int = 25
MIN_REPERTOIRE_SIZE: int = 2
MIN_STARTER_PITCHES: int = 500
MIN_RELIEVER_PITCHES: int = 250
RANDOM_SEED: int = 42
