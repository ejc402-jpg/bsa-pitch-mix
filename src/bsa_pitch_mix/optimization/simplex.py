"""Pure-NumPy simplex geometry: Duchi et al. (2008) O(K log K) projection & KL-Bregman step."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def project_simplex(y: NDArray[np.floating[Any]]) -> FloatArray:
    """Project a vector ``y in R^K`` onto the probability simplex ``Delta^{K-1}``.

    Implements the exact ``O(K log K)`` Euclidean projection algorithm of
    Duchi, Shalev-Shwartz, Singer & Chandra (ICML 2008):

        ``Pi_{Delta}(y) = argmin_{w >= 0, 1^T w = 1} 0.5 * ||w - y||_2^2``

    Subtracts ``max(y)`` prior to sorting (exact invariance under uniform shifts
    ``y -> y - c * 1``) to prevent floating-point cancellation for large entries.
    """
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"project_simplex expects a non-empty 1D array, got shape {arr.shape}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("project_simplex received NaN or Inf entries.")

    if arr.size == 1:
        return np.array([1.0], dtype=np.float64)

    # Shift invariance: Pi_Delta(y - c*1) == Pi_Delta(y)
    shifted = arr - float(np.max(arr))
    u = np.sort(shifted)[::-1]
    cssv = np.cumsum(u) - 1.0
    indices = np.arange(1, arr.size + 1, dtype=np.float64)
    cond = u - (cssv / indices) > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho]) / float(rho + 1)

    w = np.maximum(shifted - theta, 0.0)
    # Guard against 1e-16 rounding drift so sum(w) == 1.0 to machine precision
    total = float(np.sum(w))
    if total > 0.0:
        w = w / total
    return w.astype(np.float64)


def kl_bregman_step(
    w: NDArray[np.floating[Any]],
    grad: NDArray[np.floating[Any]],
    step_size: float,
    *,
    min_weight: float = 1e-300,
) -> FloatArray:
    """Compute one KL-Bregman / Exponentiated Gradient Mirror Descent update on ``Delta^{K-1}``.

    Solves the exact Bregman proximal subproblem:

        ``w^+ = argmin_{u in Delta^{K-1}} <grad, u - w> + (1 / eta) * D_KL(u || w)``

    which has closed-form multiplicative update
    ``w^+_k proportional to w_k * exp(-eta * grad_k)``, evaluated in log-space
    with max-shift stabilization to avoid overflow or underflow.
    """
    w_arr = np.asarray(w, dtype=np.float64)
    g_arr = np.asarray(grad, dtype=np.float64)
    if w_arr.ndim != 1 or w_arr.size == 0:
        raise ValueError(f"w must be a non-empty 1D array, got shape {w_arr.shape}.")
    if g_arr.shape != w_arr.shape:
        raise ValueError(f"Shape mismatch: w has {w_arr.shape}, grad has {g_arr.shape}.")
    if not bool(np.all(np.isfinite(w_arr))) or not bool(np.all(np.isfinite(g_arr))):
        raise ValueError("kl_bregman_step received NaN or Inf values.")
    if not np.isfinite(step_size) or step_size < 0.0:
        raise ValueError(f"step_size must be finite and >= 0, got {step_size}.")

    if w_arr.size == 1:
        return np.array([1.0], dtype=np.float64)

    log_w = np.log(np.maximum(w_arr, min_weight))
    logits = log_w - step_size * g_arr
    logits -= float(np.max(logits))
    exp_logits = np.exp(logits)
    total = float(np.sum(exp_logits))
    return (exp_logits / total).astype(np.float64)


def shannon_entropy(w: NDArray[np.floating[Any]]) -> float:
    """Compute Shannon entropy ``H(w) = -sum_{w_k > 0} w_k log(w_k)`` in nats."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"shannon_entropy expects a non-empty 1D array, got shape {arr.shape}.")
    if bool(np.any(arr < -1e-12)):
        raise ValueError(f"shannon_entropy received negative probability: min={float(np.min(arr))}")
    pos = arr > 0.0
    if not bool(np.any(pos)):
        return 0.0
    p = arr[pos]
    return float(-np.sum(p * np.log(p)))


def kl_divergence(
    p: NDArray[np.floating[Any]],
    q: NDArray[np.floating[Any]],
    *,
    eps: float = 1e-15,
) -> float:
    """Compute Kullback-Leibler divergence ``D_KL(p || q) = sum_k p_k log(p_k / q_k)`` in nats."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(
            f"Expected matching non-empty 1D arrays, got {p_arr.shape} vs {q_arr.shape}."
        )
    pos = p_arr > 0.0
    if not bool(np.any(pos)):
        return 0.0
    p_pos = p_arr[pos]
    q_safe = np.maximum(q_arr[pos], eps)
    val = float(np.sum(p_pos * (np.log(p_pos) - np.log(q_safe))))
    return max(0.0, val)


def is_on_simplex(w: NDArray[np.floating[Any]], *, tol: float = 1e-9) -> bool:
    """Return True if ``w`` lies on ``Delta^{K-1}`` within ``tol``."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return False
    return bool(np.min(arr) >= -tol and abs(float(np.sum(arr)) - 1.0) <= tol)
