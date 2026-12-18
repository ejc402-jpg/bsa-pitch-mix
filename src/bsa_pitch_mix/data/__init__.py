"""Data ingestion and preprocessing subpackage for MLB Statcast pitch-level data."""

from bsa_pitch_mix.data.ingest import (
    fetch_statcast_season,
    generate_date_chunks,
    ingest_seasons,
    load_raw_season,
    load_raw_seasons,
)
from bsa_pitch_mix.data.preprocess import (
    ArchetypeThresholds,
    ChronologicalSplits,
    add_game_state_features,
    assign_archetypes,
    clean_and_featurize,
    compute_fallback_arm_angle,
    compute_pitcher_exogenous_profiles,
    filter_valid_pitches,
    fit_archetype_thresholds,
    normalize_handedness_coordinates,
    preprocess_splits,
    split_chronologically,
)

__all__ = [
    "ArchetypeThresholds",
    "ChronologicalSplits",
    "add_game_state_features",
    "assign_archetypes",
    "clean_and_featurize",
    "compute_fallback_arm_angle",
    "compute_pitcher_exogenous_profiles",
    "fetch_statcast_season",
    "filter_valid_pitches",
    "fit_archetype_thresholds",
    "generate_date_chunks",
    "ingest_seasons",
    "load_raw_season",
    "load_raw_seasons",
    "normalize_handedness_coordinates",
    "preprocess_splits",
    "split_chronologically",
]
