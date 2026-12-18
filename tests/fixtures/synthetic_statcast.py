"""Deterministic synthetic Statcast DataFrames for testing Phase 1 preprocessing."""

from __future__ import annotations

import pandas as pd


def make_pitch_row(
    *,
    pitcher: int = 1001,
    game_year: int = 2023,
    game_pk: int = 700001,
    at_bat_number: int = 1,
    pitch_number: int = 1,
    game_type: str = "R",
    inning: int = 1,
    pitch_type: str = "FF",
    p_throws: str = "R",
    stand: str = "R",
    balls: int = 0,
    strikes: int = 0,
    n_thruorder_pitcher: int = 1,
    release_speed: float = 95.5,
    pfx_x: float = -0.85,
    pfx_z: float = 1.45,
    release_pos_x: float = -2.1,
    release_pos_z: float = 6.1,
    plate_x: float = 0.45,
    plate_z: float = 2.6,
    arm_angle: float | None = 42.0,
    delta_run_exp: float = -0.04,
) -> dict[str, object]:
    """Create a single deterministic Statcast-like pitch dictionary."""
    return {
        "pitcher": pitcher,
        "game_year": game_year,
        "game_pk": game_pk,
        "at_bat_number": at_bat_number,
        "pitch_number": pitch_number,
        "game_type": game_type,
        "inning": inning,
        "pitch_type": pitch_type,
        "p_throws": p_throws,
        "stand": stand,
        "balls": balls,
        "strikes": strikes,
        "n_thruorder_pitcher": n_thruorder_pitcher,
        "release_speed": release_speed,
        "pfx_x": pfx_x,
        "pfx_z": pfx_z,
        "release_pos_x": release_pos_x,
        "release_pos_z": release_pos_z,
        "plate_x": plate_x,
        "plate_z": plate_z,
        "arm_angle": arm_angle,
        "delta_run_exp": delta_run_exp,
    }


def make_eight_archetype_cohort(game_year: int = 2023) -> pd.DataFrame:
    """Build a deterministic 8-pitcher cohort covering all 2 x 2 x 2 exogenous archetypes.

    Pitcher IDs 1..8 map one-to-one onto:
      role (Starter/Reliever) x velo_tier (Power/Finesse) x slot_tier (High/Mid-Low).
    """
    specs: list[tuple[int, str, int, float, float, float, float]] = [
        # (pitcher_id, p_throws, start_inning, fb_velo, arm_angle, release_pos_x, release_pos_z)
        (1, "R", 1, 97.5, 52.0, -1.6, 6.4),  # Starter | Power | High Slot
        (2, "L", 1, 96.2, 26.0, 2.7, 5.4),  # Starter | Power | Mid/Low Slot
        (3, "R", 1, 92.4, 48.0, -1.7, 6.3),  # Starter | Finesse | High Slot
        (4, "L", 1, 91.0, 24.0, 2.8, 5.3),  # Starter | Finesse | Mid/Low Slot
        (5, "R", 8, 98.4, 50.0, -1.5, 6.5),  # Reliever | Power | High Slot
        (6, "L", 7, 95.8, 22.0, 2.9, 5.2),  # Reliever | Power | Mid/Low Slot
        (7, "R", 6, 93.1, 46.0, -1.8, 6.2),  # Reliever | Finesse | High Slot
        (8, "L", 9, 90.5, 20.0, 3.0, 5.1),  # Reliever | Finesse | Mid/Low Slot
    ]

    rows: list[dict[str, object]] = []
    game_pk_base = game_year * 1000
    for pid, throws, start_inning, fb_velo, angle, rel_x, rel_z in specs:
        for game_offset in range(2):
            gpk = game_pk_base + pid * 10 + game_offset
            # Two primary fastballs + one breaking ball per appearance
            for pitch_idx, (ptype, speed_delta) in enumerate(
                [("FF", 0.0), ("FF", -0.2), ("SL", -8.0)], start=1
            ):
                rows.append(
                    make_pitch_row(
                        pitcher=pid,
                        game_year=game_year,
                        game_pk=gpk,
                        at_bat_number=pitch_idx,
                        pitch_number=1,
                        inning=start_inning + (1 if pitch_idx == 3 and start_inning == 1 else 0),
                        pitch_type=ptype,
                        p_throws=throws,
                        stand=throws if pitch_idx % 2 == 1 else ("L" if throws == "R" else "R"),
                        balls=pitch_idx - 1,
                        strikes=min(pitch_idx - 1, 2),
                        n_thruorder_pitcher=min(pitch_idx, 3),
                        release_speed=fb_velo + speed_delta,
                        pfx_x=-0.9 if throws == "R" else 0.9,
                        pfx_z=1.5 if ptype == "FF" else 0.2,
                        release_pos_x=rel_x,
                        release_pos_z=rel_z,
                        plate_x=0.3 if throws == "R" else -0.3,
                        plate_z=2.5,
                        arm_angle=angle,
                        delta_run_exp=-0.03 * pitch_idx,
                    )
                )
    return pd.DataFrame(rows)


def make_multi_season_dataset() -> pd.DataFrame:
    """Build a synthetic 2023–2026 dataset spanning train, val, and test splits."""
    frames = [make_eight_archetype_cohort(year) for year in (2023, 2024, 2025, 2026)]
    return pd.concat(frames, ignore_index=True)
