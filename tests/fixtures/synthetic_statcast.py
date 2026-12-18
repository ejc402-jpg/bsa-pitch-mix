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


def make_hierarchical_modeling_dataset(
    *,
    n_per_season: int = 360,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, preprocessed 2023–2026 pitch dataset with full Statcast outcomes.

    Includes realistic pitch physics, location, game state, ``description``, ``bb_type``,
    ``launch_speed``, ``launch_angle``, and ``delta_run_exp`` across all 4 seasons so
    Tier 0/1/2 hierarchical models and 2025 calibration can be tested cleanly.
    """
    import numpy as np

    from bsa_pitch_mix.data.preprocess import clean_and_featurize

    rng = np.random.default_rng(seed)
    pitch_types = np.array(["FF", "SI", "SL", "CH", "CU"])
    rows: list[dict[str, object]] = []

    for season in (2023, 2024, 2025, 2026):
        for idx in range(n_per_season):
            p_throws = "R" if idx % 2 == 0 else "L"
            stand = "R" if rng.random() < 0.6 else "L"
            ptype = str(pitch_types[idx % len(pitch_types)])
            balls = int(rng.integers(0, 4))
            strikes = int(rng.integers(0, 3))
            tto = int(rng.integers(1, 4))

            base_velo = {"FF": 95.5, "SI": 94.0, "SL": 86.0, "CH": 85.0, "CU": 80.5}[ptype]
            velo = float(base_velo + rng.normal(0.0, 2.0))
            spin = float(2300.0 + rng.normal(0.0, 250.0))
            ext = float(6.3 + rng.normal(0.0, 0.35))
            pfx_x_arm = float(
                {"FF": -0.7, "SI": -1.3, "SL": 0.6, "CH": -1.2, "CU": 0.9}[ptype]
                + rng.normal(0.0, 0.3)
            )
            pfx_z = float(
                {"FF": 1.4, "SI": 0.7, "SL": 0.2, "CH": 0.6, "CU": -0.9}[ptype]
                + rng.normal(0.0, 0.25)
            )
            rel_x_arm = float(-2.0 + rng.normal(0.0, 0.4))
            rel_z = float(5.9 + rng.normal(0.0, 0.35))
            plate_x_arm = float(rng.normal(0.0, 0.75))
            plate_z = float(2.5 + rng.normal(0.0, 0.7))
            arm_angle = float(38.0 + rng.normal(0.0, 10.0))

            # Raw coordinates follow Statcast sign convention (flipped for LHP)
            sign = -1.0 if p_throws == "L" else 1.0
            in_zone = (abs(plate_x_arm) <= 0.83) and (1.5 <= plate_z <= 3.5)

            # Generative outcome hierarchy with signal from both shape and context
            swing_logit = (1.1 if in_zone else -0.9) + 0.35 * strikes - 0.15 * balls
            p_swing_true = 1.0 / (1.0 + np.exp(-swing_logit))
            swung = bool(rng.random() < p_swing_true)

            bb_type: str | None = None
            launch_speed: float | None = None
            launch_angle: float | None = None

            if not swung:
                cs_prob = 0.82 if in_zone else 0.08
                if rng.random() < cs_prob:
                    desc = "called_strike"
                    dre = -0.055 if strikes < 2 else -0.22
                else:
                    desc = "ball"
                    dre = 0.045 if balls < 3 else 0.24
            else:
                whiff_logit = -1.1 + 0.08 * (velo - 90.0) + (0.45 if ptype in {"SL", "CU"} else 0.0)
                if rng.random() < (1.0 / (1.0 + np.exp(-whiff_logit))):
                    desc = "swinging_strike"
                    dre = -0.06 if strikes < 2 else -0.24
                else:
                    bip_prob = 0.46 if strikes < 2 else 0.38
                    if rng.random() < bip_prob:
                        desc = "hit_into_play"
                        gb_prob = 0.58 if ptype == "SI" else 0.40
                        pu_prob = 0.16 if ptype == "FF" else 0.08
                        u = float(rng.random())
                        if u < gb_prob:
                            bb_type = "ground_ball"
                            launch_angle = float(rng.normal(2.0, 6.0))
                        elif u < gb_prob + pu_prob:
                            bb_type = "popup"
                            launch_angle = float(rng.normal(62.0, 6.0))
                        else:
                            bb_type = "line_drive" if u < 0.8 else "fly_ball"
                            launch_angle = float(rng.normal(22.0, 8.0))
                        launch_speed = float(89.5 + rng.normal(0.0, 9.0) - 0.3 * (velo - 90.0))
                        dre = float(
                            -0.08
                            + 0.015 * (launch_speed - 89.0)
                            + (0.12 if bb_type == "line_drive" else -0.05)
                            + rng.normal(0.0, 0.15)
                        )
                    else:
                        desc = "foul"
                        dre = -0.035 if strikes < 2 else 0.0

            rows.append(
                {
                    "pitcher": 100 + (idx % 8),
                    "game_year": season,
                    "game_pk": season * 10000 + (idx // 20),
                    "at_bat_number": (idx % 20) + 1,
                    "pitch_number": 1,
                    "game_type": "R",
                    "inning": 1 if (idx % 8) < 4 else 8,
                    "pitch_type": ptype,
                    "p_throws": p_throws,
                    "stand": stand,
                    "balls": balls,
                    "strikes": strikes,
                    "n_thruorder_pitcher": tto,
                    "release_speed": velo,
                    "release_spin_rate": spin,
                    "release_extension": ext,
                    "pfx_x": pfx_x_arm * sign,
                    "pfx_z": pfx_z,
                    "release_pos_x": rel_x_arm * sign,
                    "release_pos_z": rel_z,
                    "plate_x": plate_x_arm * sign,
                    "plate_z": plate_z,
                    "arm_angle": arm_angle,
                    "description": desc,
                    "bb_type": bb_type,
                    "launch_speed": launch_speed,
                    "launch_angle": launch_angle,
                    "delta_run_exp": dre,
                }
            )

    raw_df = pd.DataFrame(rows)
    return clean_and_featurize(raw_df)
