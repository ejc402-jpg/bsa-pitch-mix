"""Unit tests for Phase 1 ingestion, preprocessing, LHP/RHP symmetry, and zero leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from bsa_pitch_mix.cli import app
from bsa_pitch_mix.config import EXOGENOUS_ARCHETYPES
from bsa_pitch_mix.data.ingest import fetch_statcast_season, generate_date_chunks
from bsa_pitch_mix.data.preprocess import (
    REQUIRED_RAW_COLUMNS,
    add_game_state_features,
    assign_archetypes,
    clean_and_featurize,
    compute_fallback_arm_angle,
    downcast_dataframe,
    filter_valid_pitches,
    fit_archetype_thresholds,
    load_raw_parquet_columns,
    normalize_handedness_coordinates,
    preprocess_seasons_to_parquet,
    preprocess_splits,
)
from tests.fixtures.synthetic_statcast import (
    make_eight_archetype_cohort,
    make_multi_season_dataset,
    make_pitch_row,
)


def test_filter_valid_pitches_enforces_schema_and_regular_season() -> None:
    """Verify non-regular-season, invalid pitch types, nulls, and illegal counts are dropped."""
    rows = [
        make_pitch_row(pitch_number=1),  # valid
        make_pitch_row(pitch_number=2, game_type="S"),  # spring training -> drop
        make_pitch_row(pitch_number=3, game_type="W"),  # postseason -> drop
        make_pitch_row(pitch_number=4, pitch_type="PO"),  # pitchout -> drop
        make_pitch_row(pitch_number=5, pitch_type="IN"),  # intentional ball -> drop
        make_pitch_row(pitch_number=6, pitch_type="EP"),  # eephus -> drop
        make_pitch_row(pitch_number=7, pitch_type="CS"),  # slow curve -> drop
        make_pitch_row(pitch_number=8, pitch_type=""),  # blank -> drop
        make_pitch_row(pitch_number=9, release_speed=float("nan")),  # null speed -> drop
        make_pitch_row(pitch_number=10, delta_run_exp=float("nan")),  # null RE -> drop
        make_pitch_row(pitch_number=11, balls=4),  # invalid count -> drop
        make_pitch_row(pitch_number=12, strikes=3),  # invalid count -> drop
        make_pitch_row(pitch_number=13, pitch_type="SI", p_throws="L", stand="R"),  # valid
    ]
    raw = pd.DataFrame(rows)
    raw.loc[7, "pitch_type"] = None  # test explicit None as well
    raw_copy = raw.copy()

    filtered = filter_valid_pitches(raw)

    assert len(filtered) == 2
    assert list(filtered["pitch_number"]) == [1, 13]
    pd.testing.assert_frame_equal(raw, raw_copy)


def test_lhp_rhp_orthogonal_symmetry() -> None:
    """Mirror-image LHP and RHP pitches must map to identical normalized coordinates and slots."""
    rhp_pitch = make_pitch_row(
        pitcher=101,
        game_year=2023,
        game_pk=10,
        p_throws="R",
        stand="R",
        pfx_x=-1.15,
        pfx_z=1.40,
        release_pos_x=-2.25,
        release_pos_z=6.05,
        plate_x=0.65,
        plate_z=2.40,
        arm_angle=44.0,
    )
    lhp_mirror = make_pitch_row(
        pitcher=102,
        game_year=2023,
        game_pk=11,
        p_throws="L",
        stand="L",
        pfx_x=1.15,  # exact mirror
        pfx_z=1.40,
        release_pos_x=2.25,  # exact mirror
        release_pos_z=6.05,
        plate_x=-0.65,  # exact mirror
        plate_z=2.40,
        arm_angle=44.0,
    )
    # Also test exact zero coordinate for LHP (no -0.0 sign artifact)
    lhp_zero = make_pitch_row(
        pitcher=103,
        game_year=2023,
        game_pk=12,
        p_throws="L",
        stand="R",
        pfx_x=0.0,
        release_pos_x=0.0,
        plate_x=0.0,
    )

    df = clean_and_featurize(pd.DataFrame([rhp_pitch, lhp_mirror, lhp_zero]))

    # RHP keeps raw sign; LHP flips sign
    assert df.loc[0, "pfx_x_arm"] == pytest.approx(-1.15)
    assert df.loc[1, "pfx_x_arm"] == pytest.approx(-1.15)
    assert df.loc[0, "release_pos_x_arm"] == pytest.approx(-2.25)
    assert df.loc[1, "release_pos_x_arm"] == pytest.approx(-2.25)
    assert df.loc[0, "plate_x_arm"] == pytest.approx(0.65)
    assert df.loc[1, "plate_x_arm"] == pytest.approx(0.65)

    # Raw columns remain untouched
    assert df.loc[1, "pfx_x"] == pytest.approx(1.15)
    assert df.loc[1, "release_pos_x"] == pytest.approx(2.25)
    assert df.loc[1, "plate_x"] == pytest.approx(-0.65)

    # Mirror platoon state and fallback arm angle are identical
    assert df.loc[0, "same_hand"] == df.loc[1, "same_hand"] == 1
    fallback_angles = compute_fallback_arm_angle(df)
    assert fallback_angles.iloc[0] == pytest.approx(fallback_angles.iloc[1])

    # No IEEE -0.0 artifact
    assert not np.signbit(df.loc[2, "pfx_x_arm"])
    assert not np.signbit(df.loc[2, "plate_x_arm"])


def test_normalize_handedness_rejects_invalid_p_throws() -> None:
    """Invalid handedness values must raise ValueError instead of silently defaulting."""
    df = pd.DataFrame([make_pitch_row(p_throws="S")])
    with pytest.raises(ValueError, match="invalid p_throws"):
        normalize_handedness_coordinates(df)


def test_game_state_features_and_tto_clipping() -> None:
    """Verify same_hand encoding and TTO clipping to {1, 2, 3}."""
    rows = [
        make_pitch_row(p_throws="R", stand="R", balls=0, strikes=0, n_thruorder_pitcher=1),
        make_pitch_row(p_throws="R", stand="L", balls=3, strikes=2, n_thruorder_pitcher=2),
        make_pitch_row(p_throws="L", stand="L", balls=1, strikes=2, n_thruorder_pitcher=3),
        make_pitch_row(p_throws="L", stand="R", balls=2, strikes=1, n_thruorder_pitcher=4),
    ]
    out = add_game_state_features(pd.DataFrame(rows))

    assert list(out["same_hand"]) == [1, 0, 1, 0]
    assert list(out["balls"]) == [0, 3, 1, 2]
    assert list(out["strikes"]) == [0, 2, 2, 1]
    assert list(out["n_thruorder_pitcher"]) == [1, 2, 3, 3]


def test_eight_exogenous_archetypes_and_primary_fastball_rule() -> None:
    """All 8 exogenous archetypes are produced without circularity, using primary fastball velo."""
    cohort = clean_and_featurize(make_eight_archetype_cohort(game_year=2023))
    thresholds = fit_archetype_thresholds(cohort)
    assigned = assign_archetypes(cohort, thresholds)

    observed_archetypes = set(assigned["archetype"].unique())
    assert observed_archetypes == set(EXOGENOUS_ARCHETYPES)
    assert len(observed_archetypes) == 8

    # Check primary fastball rule: pitcher with 3x FF @ 96.5 mph and 2x FC @ 88.0 mph is Power
    fb_rows = [
        make_pitch_row(
            pitcher=500, game_year=2023, game_pk=901, pitch_type="FF", release_speed=96.5
        ),
        make_pitch_row(
            pitcher=500, game_year=2023, game_pk=901, pitch_type="FF", release_speed=96.5
        ),
        make_pitch_row(
            pitcher=500, game_year=2023, game_pk=901, pitch_type="FF", release_speed=96.5
        ),
        make_pitch_row(
            pitcher=500, game_year=2023, game_pk=901, pitch_type="FC", release_speed=88.0
        ),
        make_pitch_row(
            pitcher=500, game_year=2023, game_pk=901, pitch_type="FC", release_speed=88.0
        ),
    ]
    fb_df = assign_archetypes(clean_and_featurize(pd.DataFrame(fb_rows)), thresholds)
    assert set(fb_df["velo_tier"]) == {"Power"}

    # Non-circularity: radically changing delta_run_exp does not change archetypes
    perturbed = cohort.copy()
    perturbed["delta_run_exp"] = -9.99
    assigned_perturbed = assign_archetypes(perturbed, thresholds)
    pd.testing.assert_series_equal(assigned["archetype"], assigned_perturbed["archetype"])


def test_arm_angle_fallback_when_missing() -> None:
    """When Statcast arm_angle is absent, slot_tier falls back to atan2(z, |x|) symmetrically."""
    cohort = clean_and_featurize(make_eight_archetype_cohort(game_year=2023)).drop(
        columns=["arm_angle"]
    )
    thresholds = fit_archetype_thresholds(cohort)
    assert thresholds.arm_angle_median is None

    assigned = assign_archetypes(cohort, thresholds)
    assert set(assigned["archetype"].unique()) == set(EXOGENOUS_ARCHETYPES)


def test_zero_chronological_leakage() -> None:
    """Thresholds and train/val outputs must be invariant to future-season perturbations."""
    full_df = make_multi_season_dataset()

    # 1. Attempting to fit thresholds on 2025 or 2026 raises immediately
    with pytest.raises(ValueError, match="Chronological data leakage"):
        fit_archetype_thresholds(clean_and_featurize(full_df))

    with pytest.raises(ValueError, match="Chronological data leakage"):
        fit_archetype_thresholds(
            clean_and_featurize(full_df.loc[full_df["game_year"] == 2025].copy())
        )

    # 2. Baseline leak-free splits
    baseline = preprocess_splits(full_df)
    assert set(baseline.train["game_year"].unique()) == {2023, 2024}
    assert set(baseline.val["game_year"].unique()) == {2025}
    assert set(baseline.test["game_year"].unique()) == {2026}
    assert baseline.thresholds.fitted_seasons == (2023, 2024)

    # 3. Drastically perturb 2025 and 2026 for the SAME pitcher IDs (1..8)
    perturbed_val_test = full_df.copy()
    future_mask = perturbed_val_test["game_year"].isin([2025, 2026])
    perturbed_val_test.loc[future_mask, "arm_angle"] = 85.0
    perturbed_val_test.loc[future_mask, "release_speed"] = 104.0
    perturbed_val_test.loc[future_mask, "release_pos_z"] = 7.5
    perturbed_val_test.loc[future_mask, "inning"] = 9

    after_future_perturbation = preprocess_splits(perturbed_val_test)

    # Thresholds and train split must be bit-for-bit identical
    assert after_future_perturbation.thresholds == baseline.thresholds
    pd.testing.assert_frame_equal(after_future_perturbation.train, baseline.train)

    # 4. Perturb ONLY 2026 -> both train and val splits must remain bit-for-bit identical
    perturbed_test_only = full_df.copy()
    test_mask = perturbed_test_only["game_year"] == 2026
    perturbed_test_only.loc[test_mask, "arm_angle"] = 5.0
    perturbed_test_only.loc[test_mask, "release_speed"] = 78.0

    after_test_perturbation = preprocess_splits(perturbed_test_only)
    assert after_test_perturbation.thresholds == baseline.thresholds
    pd.testing.assert_frame_equal(after_test_perturbation.train, baseline.train)
    pd.testing.assert_frame_equal(after_test_perturbation.val, baseline.val)


def test_generate_date_chunks_and_idempotent_parquet_cache(tmp_path: Path) -> None:
    """Verify non-overlapping chunk generation, deduplication, and local Parquet caching."""
    chunks = generate_date_chunks("2024-04-01", "2024-04-25", chunk_days=10)
    assert chunks == [
        ("2024-04-01", "2024-04-10"),
        ("2024-04-11", "2024-04-20"),
        ("2024-04-21", "2024-04-25"),
    ]

    call_log: list[tuple[str, str]] = []

    def fake_fetcher(start_dt: str, end_dt: str) -> pd.DataFrame:
        call_log.append((start_dt, end_dt))
        if start_dt == "2024-04-11":
            return pd.DataFrame()  # simulate empty chunk (e.g. off days)
        # Include an intentional duplicate across chunks 1 and 3 to verify dedup
        rows = [
            make_pitch_row(game_year=2024, game_pk=500, at_bat_number=1, pitch_number=1),
            make_pitch_row(
                game_year=2024,
                game_pk=501 if start_dt == "2024-04-01" else 502,
                at_bat_number=2,
                pitch_number=1,
            ),
        ]
        return pd.DataFrame(rows)

    parquet_path = fetch_statcast_season(
        2024,
        start_date="2024-04-01",
        end_date="2024-04-25",
        raw_dir=tmp_path,
        chunk_days=10,
        sleep_seconds=0.0,
        fetcher=fake_fetcher,
    )

    assert parquet_path == tmp_path / "statcast_2024.parquet"
    assert parquet_path.exists()
    assert len(call_log) == 3

    cached = pd.read_parquet(parquet_path)
    assert len(cached) == 3  # 4 fetched rows minus 1 duplicate

    # Second call with overwrite=False must hit local cache without calling fetcher
    second_path = fetch_statcast_season(
        2024,
        start_date="2024-04-01",
        end_date="2024-04-25",
        raw_dir=tmp_path,
        chunk_days=10,
        sleep_seconds=0.0,
        fetcher=fake_fetcher,
    )
    assert second_path == parquet_path
    assert len(call_log) == 3


def test_cli_help_and_stub_commands() -> None:
    """Verify Typer CLI exposes planned commands and stubs exit cleanly."""
    runner = CliRunner()
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    for cmd in ("ingest", "preprocess", "train", "optimize", "backtest", "export-viz"):
        assert cmd in help_result.stdout

    for cmd in ("optimize", "backtest"):
        res = runner.invoke(app, [cmd, "--help"])
        assert res.exit_code == 0

    stub_res = runner.invoke(app, ["export-viz"])
    assert stub_res.exit_code == 0


def test_column_pruned_parquet_loading_excludes_des_and_handles_missing_optional(
    tmp_path: Path,
) -> None:
    """Pruned Parquet loader must exclude unused columns and tolerate missing optional columns."""
    assert "des" not in REQUIRED_RAW_COLUMNS
    assert "vx0" not in REQUIRED_RAW_COLUMNS

    cohort = make_eight_archetype_cohort(game_year=2023).drop(columns=["arm_angle"])
    cohort["des"] = "Long play-by-play description text that should never be loaded"
    cohort["vx0"] = 12.345
    cohort["fielder_2"] = 999999

    raw_path = tmp_path / "statcast_2023.parquet"
    cohort.to_parquet(raw_path, engine="pyarrow", index=False)

    loaded = load_raw_parquet_columns(raw_path)
    assert "des" not in loaded.columns
    assert "vx0" not in loaded.columns
    assert "fielder_2" not in loaded.columns
    assert "arm_angle" not in loaded.columns
    assert "release_speed" in loaded.columns
    assert len(loaded) == len(cohort)


def test_downcast_dataframe_dtypes() -> None:
    """Verify numeric downcasting (float32/int16/int8/int32) and categorical string encoding."""
    df = make_eight_archetype_cohort(game_year=2023)
    df["events"] = "strikeout"
    df["description"] = "swinging_strike"
    df["bb_type"] = "ground_ball"

    cleaned = clean_and_featurize(df)
    downcast = downcast_dataframe(cleaned)

    for float_col in ("release_speed", "pfx_x_arm", "pfx_z", "plate_x_arm", "delta_run_exp"):
        assert downcast[float_col].dtype == np.float32
    for int8_col in ("balls", "strikes", "same_hand", "n_thruorder_pitcher", "inning"):
        assert downcast[int8_col].dtype == np.int8
    assert downcast["game_year"].dtype == np.int16
    assert downcast["at_bat_number"].dtype == np.int16
    assert downcast["pitcher"].dtype == np.int32
    assert downcast["game_pk"].dtype == np.int32

    for cat_col in ("pitch_type", "p_throws", "stand", "events", "description", "bb_type"):
        assert isinstance(downcast[cat_col].dtype, pd.CategoricalDtype)


def test_streaming_preprocess_cli_and_split_equivalence(tmp_path: Path) -> None:
    """Streaming per-split preprocessing matches in-memory thresholds and emits Rich telemetry."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    full_frames: list[pd.DataFrame] = []
    for year in (2023, 2024, 2025, 2026):
        season_df = make_eight_archetype_cohort(game_year=year)
        season_df["description"] = "called_strike"
        season_df["events"] = None
        season_df["bb_type"] = None
        season_df["des"] = f"unused description text {year}"
        full_frames.append(season_df.drop(columns=["des"]))
        season_df.to_parquet(raw_dir / f"statcast_{year}.parquet", engine="pyarrow", index=False)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "preprocess",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    for year in (2023, 2024, 2025, 2026):
        assert f"Season {year}" in result.output
    assert "RSS" in result.output

    # Compare against in-memory preprocess_splits reference
    expected = preprocess_splits(pd.concat(full_frames, ignore_index=True))
    summary = preprocess_seasons_to_parquet(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    assert summary.thresholds == expected.thresholds

    for split_name, expected_df in (
        ("train", expected.train),
        ("val", expected.val),
        ("test", expected.test),
    ):
        saved = pd.read_parquet(processed_dir / f"statcast_{split_name}.parquet", engine="pyarrow")
        assert "des" not in saved.columns
        assert len(saved) == len(expected_df)
        assert saved["release_speed"].dtype == np.float32
        assert saved["balls"].dtype == np.int8
        assert isinstance(saved["pitch_type"].dtype, pd.CategoricalDtype)
        assert set(saved["archetype"].unique()) == set(EXOGENOUS_ARCHETYPES)
