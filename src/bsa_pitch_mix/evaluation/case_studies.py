"""Section 6: Detailed 2026 pitcher case studies (Gray, Webb, Imanaga, Power Reliever)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from bsa_pitch_mix.config import (
    COUNT_BUCKETS,
    NAMED_CASE_STUDY_PITCHERS,
    ROLE_RELIEVER,
    ROLE_STARTER,
    VELO_FINESSE,
    VELO_POWER,
)
from bsa_pitch_mix.evaluation.backtest import (
    GameState,
    PitcherContext,
    SeasonEvaluationContext,
    TTOHyperparameters,
    compute_kl_divergence_safe,
    compute_l1_tv_distance,
    solve_pitcher_state_weights,
)
from bsa_pitch_mix.models.hierarchy import _sanitize_for_json

logger = logging.getLogger(__name__)


def _normalize_player_name(name: str) -> str:
    """Normalize player names so both 'Gray, Sonny' and 'Sonny Gray' match reliably."""
    cleaned = " ".join(name.strip().lower().split())
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",", maxsplit=1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return cleaned


def _find_pitcher_by_name(
    context: SeasonEvaluationContext,
    target_name: str,
) -> PitcherContext | None:
    """Find a qualified pitcher in ``context`` matching ``target_name`` case-insensitively."""
    norm_target = _normalize_player_name(target_name)
    for p_ctx in context.pitchers.values():
        if _normalize_player_name(p_ctx.player_name) == norm_target:
            return p_ctx
    return None


def _select_fallback_finesse_starter(
    context: SeasonEvaluationContext,
    used_ids: set[int],
) -> PitcherContext | None:
    """Pick the highest-volume unselected 2026 Finesse Starter (or best available fallback)."""
    remaining = [ctx for pid, ctx in context.pitchers.items() if pid not in used_ids]
    if not remaining:
        return None
    finesse_starters = [
        ctx for ctx in remaining if ctx.role == ROLE_STARTER and ctx.velo_tier == VELO_FINESSE
    ]
    if finesse_starters:
        return sorted(finesse_starters, key=lambda c: (-c.n_pitches, c.rv_per_100, c.pitcher))[0]
    starters = [ctx for ctx in remaining if ctx.role == ROLE_STARTER]
    if starters:
        return sorted(starters, key=lambda c: (-c.n_pitches, c.rv_per_100, c.pitcher))[0]
    return sorted(remaining, key=lambda c: (-c.n_pitches, c.rv_per_100, c.pitcher))[0]


def _select_top_power_reliever(
    context: SeasonEvaluationContext,
    used_ids: set[int],
) -> tuple[PitcherContext | None, str, str]:
    """Select the top-performing qualified Power Reliever in 2026 (lowest RV/100)."""
    candidates = [
        ctx
        for pid, ctx in context.pitchers.items()
        if pid not in used_ids and ctx.role == ROLE_RELIEVER and ctx.velo_tier == VELO_POWER
    ]
    if candidates:
        best = sorted(candidates, key=lambda c: (c.rv_per_100, -c.n_pitches, c.pitcher))[0]
        return (
            best,
            "qualified_2026",
            "Top-performing qualified 2026 Power Reliever ranked by lowest observed RV/100.",
        )

    relievers = [
        ctx
        for pid, ctx in context.pitchers.items()
        if pid not in used_ids and ctx.role == ROLE_RELIEVER
    ]
    if relievers:
        best = sorted(relievers, key=lambda c: (c.rv_per_100, -c.n_pitches, c.pitcher))[0]
        return (
            best,
            "fallback_2026_reliever",
            (
                "No qualified Power Reliever found; fell back to top-performing "
                "qualified 2026 Reliever."
            ),
        )

    remaining = [ctx for pid, ctx in context.pitchers.items() if pid not in used_ids]
    if remaining:
        best = sorted(remaining, key=lambda c: (c.rv_per_100, -c.n_pitches, c.pitcher))[0]
        return (
            best,
            "fallback_2026_pitcher",
            "No qualified Reliever found; fell back to top-performing remaining 2026 pitcher.",
        )
    return None, "unavailable", "No qualified 2026 pitcher available for Power Reliever case study."


def _aggregate_usage_slice(
    pitcher_ctx: PitcherContext,
    w_star_map: dict[GameState, np.ndarray],
    states: Sequence[GameState],
) -> dict[str, Any]:
    """Compute pitch-count-weighted observed vs. optimal usage and gaps over a subset of states."""
    ptypes = pitcher_ctx.similarity.pitch_types
    k = len(ptypes)
    total_count = sum(pitcher_ctx.state_counts.get(st, 0) for st in states)

    if total_count == 0:
        return {
            "n_pitches": 0,
            "state_share": 0.0,
            "observed": {pt: 0.0 for pt in ptypes},
            "optimal": {pt: 0.0 for pt in ptypes},
            "delta_optimal_minus_observed": {pt: 0.0 for pt in ptypes},
            "expected_rv_per_100": {pt: None for pt in ptypes},
            "kl_gap": None,
            "l1_gap": None,
        }

    w_obs_agg = np.zeros(k, dtype=np.float64)
    w_opt_agg = np.zeros(k, dtype=np.float64)
    v_agg = np.zeros(k, dtype=np.float64)
    kl_agg = 0.0
    l1_agg = 0.0

    for st in states:
        cnt = pitcher_ctx.state_counts.get(st, 0)
        if cnt <= 0:
            continue
        frac = float(cnt) / float(total_count)
        w_obs = pitcher_ctx.w_obs_by_state[st]
        w_opt = w_star_map[st]
        w_obs_agg += frac * w_obs
        w_opt_agg += frac * w_opt
        v_agg += frac * pitcher_ctx.v_by_state[st]
        kl_agg += frac * compute_kl_divergence_safe(w_obs, w_opt)
        l1_agg += frac * compute_l1_tv_distance(w_obs, w_opt)

    return {
        "n_pitches": int(total_count),
        "state_share": float(total_count) / float(pitcher_ctx.n_qualified_pitches),
        "observed": {pt: float(w_obs_agg[i]) for i, pt in enumerate(ptypes)},
        "optimal": {pt: float(w_opt_agg[i]) for i, pt in enumerate(ptypes)},
        "delta_optimal_minus_observed": {
            pt: float(w_opt_agg[i] - w_obs_agg[i]) for i, pt in enumerate(ptypes)
        },
        "expected_rv_per_100": {pt: float(100.0 * v_agg[i]) for i, pt in enumerate(ptypes)},
        "kl_gap": float(kl_agg),
        "l1_gap": float(l1_agg),
    }


def build_single_pitcher_case_study(
    pitcher_ctx: PitcherContext,
    params: TTOHyperparameters,
    *,
    target_label: str,
    status: str,
    note: str,
) -> dict[str, Any]:
    """Build complete usage breakdown, 6D functional role vectors, and PSD similarity matrix."""
    observed_states = tuple(sorted(pitcher_ctx.state_probs.keys()))
    w_star_map, max_kkt = solve_pitcher_state_weights(pitcher_ctx, params, states=observed_states)

    overall = _aggregate_usage_slice(pitcher_ctx, w_star_map, observed_states)

    by_count_bucket: dict[str, Any] = {}
    for bucket in COUNT_BUCKETS:
        bucket_states = [st for st in observed_states if st[0] == bucket]
        by_count_bucket[bucket] = _aggregate_usage_slice(pitcher_ctx, w_star_map, bucket_states)

    by_platoon: dict[str, Any] = {}
    for platoon_label, sh_val in (("opposite_hand", 0), ("same_hand", 1)):
        platoon_states = [st for st in observed_states if st[1] == sh_val]
        by_platoon[platoon_label] = _aggregate_usage_slice(pitcher_ctx, w_star_map, platoon_states)

    by_count_and_platoon: dict[str, Any] = {}
    for bucket in COUNT_BUCKETS:
        for platoon_label, sh_val in (("opposite_hand", 0), ("same_hand", 1)):
            cell_states = [st for st in observed_states if st[0] == bucket and st[1] == sh_val]
            by_count_and_platoon[f"{bucket}|{platoon_label}"] = _aggregate_usage_slice(
                pitcher_ctx, w_star_map, cell_states
            )

    sim = pitcher_ctx.similarity
    role_vectors = {
        pt: {
            "raw": pitcher_ctx.raw_role_vectors[pt],
            "standardized": pitcher_ctx.z_role_vectors[pt],
        }
        for pt in sim.pitch_types
    }

    return {
        "target_label": target_label,
        "status": status,
        "note": note,
        "pitcher": pitcher_ctx.pitcher,
        "player_name": pitcher_ctx.player_name,
        "season": pitcher_ctx.season,
        "role": pitcher_ctx.role,
        "velo_tier": pitcher_ctx.velo_tier,
        "slot_tier": pitcher_ctx.slot_tier,
        "archetype": pitcher_ctx.archetype,
        "n_pitches": pitcher_ctx.n_pitches,
        "n_qualified_pitches": pitcher_ctx.n_qualified_pitches,
        "rv_per_100": pitcher_ctx.rv_per_100,
        "xwoba": pitcher_ctx.xwoba,
        "stuff_proxy": pitcher_ctx.stuff_proxy,
        "optimality_gap_kl": overall["kl_gap"],
        "optimality_gap_l1": overall["l1_gap"],
        "max_kkt_residual": max_kkt,
        "pitch_types": list(sim.pitch_types),
        "pitch_counts": {
            pt: int(cnt) for pt, cnt in zip(sim.pitch_types, sim.pitch_counts, strict=True)
        },
        "functional_role_vectors": role_vectors,
        "similarity_matrix": {
            "pitch_types": list(sim.pitch_types),
            "matrix": [[float(x) for x in row] for row in sim.gram_matrix],
            "sigma": float(sim.sigma),
            "min_eigenvalue": float(sim.psd_check.min_eigenvalue),
            "max_eigenvalue": float(sim.psd_check.max_eigenvalue),
            "is_psd": bool(sim.psd_check.is_psd),
        },
        "overall_observed_usage": dict(overall["observed"]),
        "overall_optimal_usage": dict(overall["optimal"]),
        "overall_usage": overall,
        "by_count_bucket": by_count_bucket,
        "by_platoon": by_platoon,
        "by_count_bucket_and_platoon": by_count_and_platoon,
    }


def generate_case_studies(
    test_context: SeasonEvaluationContext,
    calibrated_params: TTOHyperparameters,
    *,
    val_context: SeasonEvaluationContext | None = None,
    named_pitchers: Sequence[str] = NAMED_CASE_STUDY_PITCHERS,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Generate case studies for Sonny Gray, Logan Webb, Shota Imanaga, and Top Power Reliever.

    If a named pitcher missed the 2026 pitch-count qualification threshold (e.g., injury),
    logs a clear note and gracefully falls back to their 2025 validation profile (when
    ``val_context`` is supplied) or the closest unselected qualified 2026 Finesse Starter
    so the evaluation pipeline never crashes.
    """
    studies: list[dict[str, Any]] = []
    used_2026_ids: set[int] = set()

    for target_name in named_pitchers:
        found_2026 = _find_pitcher_by_name(test_context, target_name)
        if found_2026 is not None:
            used_2026_ids.add(found_2026.pitcher)
            studies.append(
                build_single_pitcher_case_study(
                    found_2026,
                    calibrated_params,
                    target_label=target_name,
                    status="qualified_2026",
                    note=f"Qualified in 2026 regular season ({found_2026.n_pitches:,} pitches).",
                )
            )
            continue

        # Named pitcher missed 2026 qualification -> log note and apply graceful fallback
        logger.info(
            "Case study pitcher '%s' did not meet 2026 qualification threshold; "
            "checking 2025 validation and 2026 Finesse Starter fallback.",
            target_name,
        )
        found_2025 = _find_pitcher_by_name(val_context, target_name) if val_context else None
        if found_2025 is not None:
            studies.append(
                build_single_pitcher_case_study(
                    found_2025,
                    calibrated_params,
                    target_label=target_name,
                    status="fallback_2025_validation",
                    note=(
                        f"{target_name} did not meet the 2026 qualification threshold; "
                        f"reporting 2025 validation profile ({found_2025.n_pitches:,} pitches)."
                    ),
                )
            )
            continue

        fallback_ctx = _select_fallback_finesse_starter(test_context, used_2026_ids)
        if fallback_ctx is not None:
            used_2026_ids.add(fallback_ctx.pitcher)
            studies.append(
                build_single_pitcher_case_study(
                    fallback_ctx,
                    calibrated_params,
                    target_label=target_name,
                    status="fallback_2026_finesse_starter",
                    note=(
                        f"{target_name} did not meet the 2026 qualification threshold; "
                        f"substituted closest qualified 2026 Finesse Starter fallback "
                        f"({fallback_ctx.player_name}, {fallback_ctx.n_pitches:,} pitches)."
                    ),
                )
            )

    # 4th case study: top-performing qualified Power Reliever in 2026
    reliever_ctx, rel_status, rel_note = _select_top_power_reliever(test_context, used_2026_ids)
    if reliever_ctx is not None:
        used_2026_ids.add(reliever_ctx.pitcher)
        studies.append(
            build_single_pitcher_case_study(
                reliever_ctx,
                calibrated_params,
                target_label="Top Power Reliever (2026)",
                status=rel_status,
                note=rel_note,
            )
        )

    payload: dict[str, Any] = cast(
        dict[str, Any],
        _sanitize_for_json(
            {
                "metadata": {
                    "test_seasons": list(test_context.seasons),
                    "n_case_studies": len(studies),
                    "frozen_2025_params": calibrated_params.to_dict(),
                },
                "case_studies": studies,
            }
        ),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.parent / f".{output_path.name}.tmp"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(output_path)

    return payload
