"""Section 4: Standardized 6D functional pitch-role vectors & PSD RBF similarity Gram matrix S."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bsa_pitch_mix.config import (
    DEFAULT_PSD_TOL,
    MIN_PITCH_TYPE_COUNT,
    PHYSICAL_SIMILARITY_COLUMNS,
    ROLE_FEATURE_NAMES,
    STRIKE_ZONE_BOT_FT,
    STRIKE_ZONE_HALF_WIDTH_FT,
    STRIKE_ZONE_OUT_OF_ZONE_CODES,
    STRIKE_ZONE_TOP_FT,
    TRAIN_SEASONS,
)
from bsa_pitch_mix.models.baselines import HierarchicalPredictions, validate_season_split

FloatArray = NDArray[np.float64]

DEFAULT_STATE_COLUMNS: tuple[str, ...] = ("balls", "strikes", "same_hand")
FORBIDDEN_RAW_HORIZONTAL_COLUMNS: frozenset[str] = frozenset({"pfx_x", "release_pos_x", "plate_x"})


@dataclass(frozen=True)
class PSDCheckResult:
    """Spectral positive-semidefiniteness diagnostics for a Gram matrix S."""

    is_psd: bool
    min_eigenvalue: float
    max_eigenvalue: float
    symmetry_error: float


@dataclass(frozen=True)
class PitcherSimilarityMatrix:
    """PSD RBF pitch-similarity Gram matrix and metadata for one pitcher's repertoire."""

    pitcher: int
    pitch_types: tuple[str, ...]
    pitch_counts: tuple[int, ...]
    role_vectors: FloatArray
    similarity_vectors: FloatArray
    gram_matrix: FloatArray
    sigma: float
    psd_check: PSDCheckResult


@dataclass(frozen=True)
class RoleStandardizer:
    """Zero-leakage z-score standardizer for functional role and physical similarity features.

    Must be fitted strictly on training-split pitch-role profiles (2023–2024) when
    evaluating 2025/2026 pitch repertoires.
    """

    columns: tuple[str, ...]
    means: dict[str, float]
    stds: dict[str, float]
    fitted_seasons: tuple[int, ...] = ()

    @classmethod
    def fit(
        cls,
        role_df: pd.DataFrame,
        columns: Sequence[str],
        *,
        allowed_seasons: tuple[int, ...] = TRAIN_SEASONS,
        enforce_split: bool = True,
    ) -> RoleStandardizer:
        """Fit per-feature mean and standard deviation on training pitch-role rows."""
        if role_df.empty:
            raise ValueError("Cannot fit RoleStandardizer on an empty DataFrame.")
        forbidden = [col for col in columns if col in FORBIDDEN_RAW_HORIZONTAL_COLUMNS]
        if forbidden:
            raise ValueError(
                f"RoleStandardizer forbids raw horizontal columns {forbidden}; "
                "use arm-side normalized coordinates instead."
            )
        missing = [col for col in columns if col not in role_df.columns]
        if missing:
            raise ValueError(f"RoleStandardizer.fit missing columns: {missing}")

        fitted_seasons: tuple[int, ...] = ()
        if enforce_split and "game_year" in role_df.columns:
            fitted_seasons = validate_season_split(role_df, allowed_seasons, "RoleStandardizer.fit")

        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        for col in columns:
            vals = pd.to_numeric(role_df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                means[col] = 0.0
                stds[col] = 1.0
            else:
                mean_val = float(np.mean(finite))
                std_val = float(np.std(finite, ddof=0))
                means[col] = mean_val
                stds[col] = std_val if std_val > 1e-12 else 1.0

        return cls(
            columns=tuple(columns),
            means=means,
            stds=stds,
            fitted_seasons=fitted_seasons,
        )

    def transform(self, role_df: pd.DataFrame, *, prefix: str = "z_") -> pd.DataFrame:
        """Append standardized z-score columns (``{prefix}{col}``) without mutating input."""
        missing = [col for col in self.columns if col not in role_df.columns]
        if missing:
            raise ValueError(f"RoleStandardizer.transform missing columns: {missing}")

        out = role_df.copy()
        for col in self.columns:
            vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
            z_vals = np.where(
                np.isfinite(vals),
                (vals - self.means[col]) / self.stds[col],
                0.0,
            )
            out[f"{prefix}{col}"] = z_vals.astype(np.float64)
        return out


def identify_out_of_zone_mask(df: pd.DataFrame) -> NDArray[np.bool_]:
    """Return boolean mask indicating pitches located outside the strike zone.

    Uses Statcast ``zone`` codes ``{11, 12, 13, 14}`` when available, falling back
    to arm-normalized strike-zone geometry (``|plate_x_arm| > 0.83`` or
    ``plate_z`` outside ``[1.5, 3.5]``).
    """
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.bool_)

    geom_mask: NDArray[np.bool_] | None = None
    x_col = "plate_x_arm" if "plate_x_arm" in df.columns else None
    if x_col is not None and "plate_z" in df.columns:
        px = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
        pz = pd.to_numeric(df["plate_z"], errors="coerce").to_numpy(dtype=np.float64)
        geom_mask = (
            (np.abs(px) > STRIKE_ZONE_HALF_WIDTH_FT)
            | (pz < STRIKE_ZONE_BOT_FT)
            | (pz > STRIKE_ZONE_TOP_FT)
        )
        geom_mask = np.where(np.isfinite(px) & np.isfinite(pz), geom_mask, False)

    if "zone" in df.columns:
        zone_num = pd.to_numeric(df["zone"], errors="coerce").to_numpy(dtype=np.float64)
        has_zone = np.isfinite(zone_num)
        zone_ooz = np.isin(
            np.where(has_zone, zone_num, -1.0),
            list(STRIKE_ZONE_OUT_OF_ZONE_CODES),
        )
        if geom_mask is not None:
            return cast(NDArray[np.bool_], np.where(has_zone, zone_ooz, geom_mask))
        return cast(NDArray[np.bool_], np.where(has_zone, zone_ooz, False))

    if geom_mask is not None:
        return cast(NDArray[np.bool_], geom_mask)

    raise ValueError(
        "identify_out_of_zone_mask requires 'zone' or arm-normalized ('plate_x_arm', 'plate_z')."
    )


def compute_state_weights(
    df: pd.DataFrame,
    state_columns: Sequence[str] = DEFAULT_STATE_COLUMNS,
) -> dict[tuple[int, ...], float]:
    """Compute empirical state probability distribution over ``state_columns``."""
    missing = [col for col in state_columns if col not in df.columns]
    if missing:
        raise ValueError(f"compute_state_weights missing state columns: {missing}")
    if df.empty:
        raise ValueError("Cannot compute state weights on an empty DataFrame.")

    counts = df.groupby(list(state_columns), observed=True).size()
    total = float(counts.sum())
    weights: dict[tuple[int, ...], float] = {}
    for key, cnt in counts.items():
        if isinstance(key, tuple):
            state_key = tuple(int(v) for v in key)
        else:
            state_key = (int(key),)
        weights[state_key] = float(cnt) / total
    return weights


def compute_functional_role_profiles(
    df: pd.DataFrame,
    predictions: HierarchicalPredictions,
    *,
    min_pitch_count: int = MIN_PITCH_TYPE_COUNT,
    state_columns: Sequence[str] = DEFAULT_STATE_COLUMNS,
    state_weights: dict[tuple[int, ...], float] | None = None,
    physical_columns: Sequence[str] = PHYSICAL_SIMILARITY_COLUMNS,
    standardizer: RoleStandardizer | None = None,
) -> pd.DataFrame:
    """Compute 6D functional pitch-role vectors and arm-normalized physical profiles.

    For each qualified ``(pitcher, pitch_type)`` (with ``pitch_count >= min_pitch_count``),
    averages out-of-sample model predictions across standardized game states to produce:

      ``r_k = [P(called_strike | take), P(chase), P(whiff | swing),``
      ``       P(GB | bip), P(PU | bip), 1 - P(HardHit | bip)]``

    Also aggregates arm-side normalized physical features (never raw ``pfx_x``)
    and optionally appends z-scored columns (``z_*``) using ``standardizer``
    (or fits a new standardizer on the resulting profiles when ``standardizer=None``).
    """
    if len(df) != len(predictions.p_swing):
        raise ValueError(
            f"Length mismatch: df has {len(df)} rows, predictions have {len(predictions.p_swing)}."
        )
    if min_pitch_count < 1:
        raise ValueError(f"min_pitch_count must be >= 1, got {min_pitch_count}.")

    forbidden = [col for col in physical_columns if col in FORBIDDEN_RAW_HORIZONTAL_COLUMNS]
    if forbidden:
        raise ValueError(
            f"compute_functional_role_profiles forbids raw horizontal columns {forbidden}; "
            "use arm-side normalized coordinates instead."
        )

    required_base = ("pitcher", "pitch_type", *state_columns)
    missing_base = [col for col in required_base if col not in df.columns]
    if missing_base:
        raise ValueError(f"compute_functional_role_profiles missing columns: {missing_base}")

    available_phys = tuple(col for col in physical_columns if col in df.columns)
    for core_phys in ("release_speed", "pfx_x_arm", "pfx_z"):
        if core_phys not in available_phys:
            raise ValueError(
                f"compute_functional_role_profiles requires physical column '{core_phys}'."
            )

    if df.empty:
        return pd.DataFrame(
            columns=["pitcher", "pitch_type", "pitch_count", *ROLE_FEATURE_NAMES, *available_phys]
        )

    ooz_mask = identify_out_of_zone_mask(df)
    active_weights = (
        state_weights
        if state_weights is not None
        else compute_state_weights(df, state_columns=state_columns)
    )

    work_data: dict[str, Any] = {
        "pitcher": df["pitcher"].to_numpy(dtype=np.int64),
        "pitch_type": df["pitch_type"].astype("string").to_numpy(),
        "called_strike_given_take": np.asarray(
            predictions.p_called_strike_given_take, dtype=np.float64
        ),
        "p_swing": np.asarray(predictions.p_swing, dtype=np.float64),
        "chase_swing": np.where(ooz_mask, predictions.p_swing, np.nan),
        "whiff_given_swing": np.asarray(predictions.p_whiff_given_swing, dtype=np.float64),
        "gb_given_bip": np.asarray(predictions.p_gb_given_bip, dtype=np.float64),
        "pu_given_bip": np.asarray(predictions.p_pu_given_bip, dtype=np.float64),
        "weak_contact_given_bip": 1.0
        - np.asarray(predictions.p_hard_hit_given_bip, dtype=np.float64),
    }
    for s_col in state_columns:
        work_data[s_col] = pd.to_numeric(df[s_col], errors="raise").to_numpy(dtype=np.int64)
    for p_col in available_phys:
        work_data[p_col] = pd.to_numeric(df[p_col], errors="coerce").to_numpy(dtype=np.float64)
    if "game_year" in df.columns:
        work_data["game_year"] = df["game_year"].to_numpy(dtype=np.int64)

    work = pd.DataFrame(work_data)

    # Filter to qualified (pitcher, pitch_type) pairs meeting minimum pitch count
    pitch_counts = (
        work.groupby(["pitcher", "pitch_type"], observed=True, as_index=False)
        .size()
        .rename(columns={"size": "pitch_count"})
    )
    qualified = pitch_counts.loc[pitch_counts["pitch_count"] >= min_pitch_count].copy()
    if qualified.empty:
        return pd.DataFrame(
            columns=["pitcher", "pitch_type", "pitch_count", *ROLE_FEATURE_NAMES, *available_phys]
        )

    qualified_keys = set(
        zip(
            qualified["pitcher"].to_numpy(),
            qualified["pitch_type"].to_numpy(),
            strict=True,
        )
    )
    row_keep = np.fromiter(
        (
            (p, pt) in qualified_keys
            for p, pt in zip(
                work["pitcher"].to_numpy(),
                work["pitch_type"].to_numpy(),
                strict=True,
            )
        ),
        dtype=bool,
        count=len(work),
    )
    work = work.loc[row_keep].reset_index(drop=True)

    # Per-(pitcher, pitch_type, state) conditional prediction means
    state_group_cols = ["pitcher", "pitch_type", *state_columns]
    role_agg_cols = [
        "called_strike_given_take",
        "chase_swing",
        "p_swing",
        "whiff_given_swing",
        "gb_given_bip",
        "pu_given_bip",
        "weak_contact_given_bip",
    ]
    by_state = work.groupby(state_group_cols, observed=True, as_index=False)[role_agg_cols].mean()

    # Map each observed state row to its standardized state weight
    state_weight_arr = np.fromiter(
        (
            active_weights.get(tuple(int(x) for x in vals), 0.0)
            for vals in zip(*(by_state[col].to_numpy() for col in state_columns), strict=True)
        ),
        dtype=np.float64,
        count=len(by_state),
    )
    by_state["_state_weight"] = state_weight_arr

    # Overall (pitcher, pitch_type) fallback means for chase_rate when out-of-zone is sparse
    overall_chase = (
        work.groupby(["pitcher", "pitch_type"], observed=True)["chase_swing"].mean().to_dict()
    )
    overall_swing = (
        work.groupby(["pitcher", "pitch_type"], observed=True)["p_swing"].mean().to_dict()
    )

    # Aggregate state-standardized 6D functional role vectors
    role_rows: list[dict[str, Any]] = []
    for key, grp in by_state.groupby(["pitcher", "pitch_type"], observed=True, sort=True):
        pitcher_id, ptype = cast(tuple[int, str], key)
        weights = grp["_state_weight"].to_numpy(dtype=np.float64)
        if float(np.sum(weights)) <= 0.0:
            weights = np.ones(len(grp), dtype=np.float64)

        row: dict[str, Any] = {
            "pitcher": int(pitcher_id),
            "pitch_type": str(ptype),
        }
        for col in (
            "called_strike_given_take",
            "whiff_given_swing",
            "gb_given_bip",
            "pu_given_bip",
            "weak_contact_given_bip",
        ):
            vals = grp[col].to_numpy(dtype=np.float64)
            valid = np.isfinite(vals)
            w_valid = weights[valid]
            if float(np.sum(w_valid)) > 0.0:
                row[col] = float(np.sum(vals[valid] * w_valid) / np.sum(w_valid))
            else:
                row[col] = float(np.nanmean(vals)) if bool(np.any(valid)) else 0.0

        # Chase rate: state-weighted mean of out-of-zone P(swing), with clean fallback
        chase_vals = grp["chase_swing"].to_numpy(dtype=np.float64)
        chase_valid = np.isfinite(chase_vals)
        w_chase = weights[chase_valid]
        if bool(np.any(chase_valid)) and float(np.sum(w_chase)) > 0.0:
            row["chase_rate"] = float(np.sum(chase_vals[chase_valid] * w_chase) / np.sum(w_chase))
        else:
            fallback_c = overall_chase.get((pitcher_id, ptype), np.nan)
            if np.isfinite(fallback_c):
                row["chase_rate"] = float(fallback_c)
            else:
                row["chase_rate"] = float(overall_swing.get((pitcher_id, ptype), 0.0))

        role_rows.append(row)

    role_df = pd.DataFrame(role_rows)

    # Physical pitch means per (pitcher, pitch_type)
    phys_df = work.groupby(["pitcher", "pitch_type"], observed=True, as_index=False)[
        list(available_phys)
    ].mean()

    profiles = (
        qualified.merge(role_df, on=["pitcher", "pitch_type"], how="inner")
        .merge(phys_df, on=["pitcher", "pitch_type"], how="inner")
        .sort_values(["pitcher", "pitch_count", "pitch_type"], ascending=[True, False, True])
        .reset_index(drop=True)
    )

    if "game_year" in work.columns:
        unique_years = work["game_year"].unique()
        if len(unique_years) == 1:
            profiles["game_year"] = int(unique_years[0])

    # Standardize 6D functional role + physical features
    cols_to_scale = (*ROLE_FEATURE_NAMES, *available_phys)
    if standardizer is not None:
        profiles = standardizer.transform(profiles, prefix="z_")
        scaled_cols = standardizer.columns
    else:
        fitted_std = RoleStandardizer.fit(profiles, cols_to_scale, enforce_split=False)
        profiles = fitted_std.transform(profiles, prefix="z_")
        scaled_cols = fitted_std.columns

    ordered_cols = [
        "pitcher",
        "pitch_type",
        "pitch_count",
        *(["game_year"] if "game_year" in profiles.columns else []),
        *ROLE_FEATURE_NAMES,
        *available_phys,
        *(f"z_{c}" for c in scaled_cols),
    ]
    return profiles[ordered_cols]


def verify_psd_matrix(
    matrix: NDArray[np.floating[Any]],
    *,
    tol: float = DEFAULT_PSD_TOL,
    raise_on_failure: bool = True,
) -> PSDCheckResult:
    """Verify symmetry and positive semidefiniteness via minimum eigenvalue check.

    Raises ``ValueError`` when ``raise_on_failure=True`` and the matrix is not
    square, not finite, asymmetric beyond ``tol``, or has ``min_eigenvalue < -tol``.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"Expected a non-empty square 2D matrix, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Matrix contains NaN or Inf entries.")

    symmetry_error = float(np.max(np.abs(arr - arr.T)))
    sym = 0.5 * (arr + arr.T)
    eigvals = np.linalg.eigvalsh(sym)
    min_eig = float(eigvals[0])
    max_eig = float(eigvals[-1])
    is_psd = (symmetry_error <= tol) and (min_eig >= -tol)

    if raise_on_failure and not is_psd:
        raise ValueError(
            f"Gram matrix failed PSD check: min_eigenvalue={min_eig:.3e}, "
            f"symmetry_error={symmetry_error:.3e}, tol={tol:.3e}."
        )

    return PSDCheckResult(
        is_psd=is_psd,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        symmetry_error=symmetry_error,
    )


def compute_rbf_similarity_matrix(
    vectors: NDArray[np.floating[Any]],
    *,
    sigma: float | None = None,
    psd_tol: float = DEFAULT_PSD_TOL,
) -> tuple[FloatArray, float, PSDCheckResult]:
    """Construct the PSD RBF similarity Gram matrix ``S_ij = exp(-||z_i - z_j||^2 / (2 sigma^2))``.

    Parameters
    ----------
    vectors:
        2D array of shape ``(K, D)`` containing standardized role (+ physical) vectors.
    sigma:
        Positive RBF kernel bandwidth. Defaults to ``sqrt(D)`` so squared distances
        on standardized features have ``O(1)`` scale.
    psd_tol:
        Tolerance for explicit symmetry and minimum-eigenvalue PSD verification.

    Returns
    -------
    tuple[FloatArray, float, PSDCheckResult]
        ``(S, resolved_sigma, psd_check)`` with ``S`` symmetric, unit-diagonal,
        entrywise in ``(0, 1]``, and verified PSD.
    """
    z = np.asarray(vectors, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] == 0:
        raise ValueError(f"vectors must be a non-empty 2D (K, D) array, got shape {z.shape}.")
    if not bool(np.all(np.isfinite(z))):
        raise ValueError("vectors contains NaN or Inf values.")

    dim = z.shape[1]
    resolved_sigma = float(np.sqrt(dim)) if sigma is None else float(sigma)
    if not np.isfinite(resolved_sigma) or resolved_sigma <= 0.0:
        raise ValueError(f"sigma must be a finite positive float, got {resolved_sigma}.")

    # Pairwise squared Euclidean distances: ||z_i - z_j||_2^2
    diff = z[:, None, :] - z[None, :, :]
    sq_dists = np.sum(diff * diff, axis=-1)
    gram = np.exp(-sq_dists / (2.0 * resolved_sigma * resolved_sigma))
    gram = 0.5 * (gram + gram.T)
    np.fill_diagonal(gram, 1.0)

    psd_check = verify_psd_matrix(gram, tol=psd_tol, raise_on_failure=True)
    return gram.astype(np.float64), resolved_sigma, psd_check


def build_pitcher_similarity_matrices(
    role_profiles: pd.DataFrame,
    *,
    sigma: float | None = None,
    include_physical: bool = True,
    physical_columns: Sequence[str] = PHYSICAL_SIMILARITY_COLUMNS,
    psd_tol: float = DEFAULT_PSD_TOL,
) -> dict[int, PitcherSimilarityMatrix]:
    """Build verified PSD RBF similarity Gram matrices ``S`` for each pitcher."""
    z_role_cols = [f"z_{c}" for c in ROLE_FEATURE_NAMES]
    missing_role = [c for c in z_role_cols if c not in role_profiles.columns]
    if missing_role:
        raise ValueError(
            f"role_profiles missing standardized role columns {missing_role}. "
            "Run compute_functional_role_profiles() first."
        )

    sim_cols = list(z_role_cols)
    if include_physical:
        z_phys_cols = [f"z_{c}" for c in physical_columns if f"z_{c}" in role_profiles.columns]
        sim_cols.extend(z_phys_cols)

    results: dict[int, PitcherSimilarityMatrix] = {}
    for pitcher_key, grp in role_profiles.groupby("pitcher", sort=True):
        pitcher_id = int(cast(Any, pitcher_key))
        sub = grp.sort_values(["pitch_count", "pitch_type"], ascending=[False, True])
        role_vecs = sub[z_role_cols].to_numpy(dtype=np.float64)
        sim_vecs = sub[sim_cols].to_numpy(dtype=np.float64)
        gram, resolved_sigma, psd_check = compute_rbf_similarity_matrix(
            sim_vecs,
            sigma=sigma,
            psd_tol=psd_tol,
        )
        results[pitcher_id] = PitcherSimilarityMatrix(
            pitcher=pitcher_id,
            pitch_types=tuple(str(pt) for pt in sub["pitch_type"].to_numpy()),
            pitch_counts=tuple(int(c) for c in sub["pitch_count"].to_numpy()),
            role_vectors=role_vecs,
            similarity_vectors=sim_vecs,
            gram_matrix=gram,
            sigma=resolved_sigma,
            psd_check=psd_check,
        )
    return results
