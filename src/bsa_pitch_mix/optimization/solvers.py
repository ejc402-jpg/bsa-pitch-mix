"""Pure-NumPy convex simplex solvers: PGD (spectral & Armijo), Mirror Descent, and KKT verifier."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from bsa_pitch_mix.config import DEFAULT_KKT_TOL, DEFAULT_PSD_TOL
from bsa_pitch_mix.optimization.simplex import (
    kl_bregman_step,
    project_simplex,
    shannon_entropy,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
PGDStepStrategy = Literal["armijo", "spectral"]


@dataclass(frozen=True)
class KKTVerification:
    """KKT optimality diagnostics for ``min_{w in Delta^{K-1}} f(w)``.

    Lagrangian: ``L(w, nu, mu) = f(w) + nu * (1^T w - 1) - mu^T w``, with ``mu >= 0``.
    """

    primal_sum_residual: float
    primal_nonneg_violation: float
    dual_nonneg_violation: float
    complementarity_residual: float
    stationarity_residual: float
    nu: float
    mu: FloatArray
    is_optimal: bool


@dataclass(frozen=True)
class ConvergenceHistory:
    """Per-iteration convergence trace (iteration index, objective, gap, KKT residual, step)."""

    iterations: IntArray
    objectives: FloatArray
    objective_gaps: FloatArray
    stationarity_residuals: FloatArray
    step_sizes: FloatArray


@dataclass(frozen=True)
class OptimizationResult:
    """Solution, KKT verification, and convergence log from a simplex optimizer."""

    weights: FloatArray
    objective: float
    converged: bool
    num_iterations: int
    kkt: KKTVerification
    history: ConvergenceHistory
    method: str


def _validate_problem(
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    psd_tol: float = DEFAULT_PSD_TOL,
) -> tuple[FloatArray, FloatArray, float, float]:
    """Validate pitch-mix optimization inputs and verify ``S`` is symmetric PSD."""
    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.ndim != 1 or v_arr.size == 0:
        raise ValueError(f"v must be a non-empty 1D array, got shape {v_arr.shape}.")
    if not bool(np.all(np.isfinite(v_arr))):
        raise ValueError("v contains NaN or Inf values.")

    k = v_arr.size
    s_arr = np.asarray(S, dtype=np.float64)
    if s_arr.shape != (k, k):
        raise ValueError(f"S must have shape ({k}, {k}), got {s_arr.shape}.")
    if not bool(np.all(np.isfinite(s_arr))):
        raise ValueError("S contains NaN or Inf values.")

    sym_err = float(np.max(np.abs(s_arr - s_arr.T)))
    if sym_err > psd_tol:
        raise ValueError(
            f"S must be symmetric within {psd_tol:.1e}, got max|S - S^T|={sym_err:.3e}."
        )
    s_sym = 0.5 * (s_arr + s_arr.T)
    min_eig = float(np.linalg.eigvalsh(s_sym)[0])
    if min_eig < -psd_tol:
        raise ValueError(f"S must be positive semidefinite, got min_eigenvalue={min_eig:.3e}.")

    lam_f = float(lam)
    tau_f = float(tau)
    if not np.isfinite(lam_f) or lam_f < 0.0:
        raise ValueError(f"lam must be finite and >= 0, got {lam}.")
    if not np.isfinite(tau_f) or tau_f < 0.0:
        raise ValueError(f"tau must be finite and >= 0, got {tau}.")

    return v_arr, s_sym, lam_f, tau_f


def _resolve_initial_weights(
    k: int,
    w0: NDArray[np.floating[Any]] | None,
    *,
    strictly_interior: bool,
) -> FloatArray:
    """Validate or construct an initial probability vector on ``Delta^{K-1}``."""
    if w0 is None:
        return np.full(k, 1.0 / float(k), dtype=np.float64)
    w = project_simplex(np.asarray(w0, dtype=np.float64))
    if w.size != k:
        raise ValueError(f"w0 has length {w.size}, expected {k}.")
    if strictly_interior and float(np.min(w)) <= 0.0:
        # Smooth strictly interior convex combination if caller passed a boundary point
        w = 0.999 * w + 0.001 / float(k)
        w = w / float(np.sum(w))
    return w


def pitch_mix_objective(
    w: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
) -> float:
    """Evaluate ``f(w) = v^T w + (lam / 2) * w^T S w - tau * H(w)``."""
    w_arr = np.asarray(w, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    s_arr = np.asarray(S, dtype=np.float64)

    linear = float(np.dot(v_arr, w_arr))
    quad = 0.5 * float(lam) * float(w_arr @ (s_arr @ w_arr))
    ent = -float(tau) * shannon_entropy(w_arr) if tau > 0.0 else 0.0
    return linear + quad + ent


def pitch_mix_gradient(
    w: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    min_weight: float = 1e-300,
) -> FloatArray:
    """Evaluate exact gradient ``grad f(w) = v + lam * S w + tau * (1 + log w)``."""
    w_arr = np.asarray(w, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    s_arr = np.asarray(S, dtype=np.float64)

    grad = v_arr + float(lam) * (s_arr @ w_arr)
    if tau > 0.0:
        grad = grad + float(tau) * (1.0 + np.log(np.maximum(w_arr, min_weight)))
    return np.asarray(grad, dtype=np.float64)


def analytic_interior_lower_bound(
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
) -> float:
    """Compute a priori lower bound on ``min_k w^*_k`` for ``tau > 0`` via KKT stationarity.

    At optimality, ``v_i + lam*(S w^*)_i + tau*log(w^*_i)`` is constant across ``i``,
    which implies ``w^*_j / w^*_i <= exp((Delta_v + lam * Delta_S) / tau) =: R``,
    and hence ``w^*_i >= 1 / (1 + (K - 1) * R)``.
    """
    if tau <= 0.0:
        return 0.0
    v_arr = np.asarray(v, dtype=np.float64)
    s_arr = np.asarray(S, dtype=np.float64)
    k = v_arr.size
    if k == 1:
        return 1.0

    delta_v = float(np.max(v_arr) - np.min(v_arr))
    delta_s = float(np.max(s_arr) - np.min(s_arr))
    exponent = (delta_v + float(lam) * delta_s) / float(tau)
    if exponent > 700.0:
        return 0.0
    ratio = math.exp(exponent)
    return 1.0 / (1.0 + float(k - 1) * ratio)


def spectral_lipschitz_bound(
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    w_min: float | None = None,
) -> float:
    """Compute Euclidean Lipschitz constant ``L = lam * lambda_max(S) + tau / w_min``."""
    s_arr = np.asarray(S, dtype=np.float64)
    s_sym = 0.5 * (s_arr + s_arr.T)
    eig_max = max(0.0, float(np.linalg.eigvalsh(s_sym)[-1]))
    lip = float(lam) * eig_max
    if tau > 0.0:
        if w_min is None or w_min <= 0.0:
            raise ValueError(f"w_min must be > 0 when tau > 0, got {w_min}.")
        lip += float(tau) / float(w_min)
    return lip


def relative_smoothness_bound(
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
) -> float:
    """Compute tight KL-Bregman relative smoothness constant on the simplex tangent space.

    For any tangent direction ``d`` with ``1^T d = 0`` and ``c = 0.5 * (max(S) + min(S))``:
        ``d^T S d = d^T (S - c 1 1^T) d <= 0.5 * (max(S) - min(S)) * ||d||_1^2``
        ``        <= 0.5 * (max(S) - min(S)) * d^T diag(1 / w) d``
    Hence ``f`` is globally ``L_rel``-smooth relative to ``phi(w) = -H(w)`` on ``Delta^{K-1}``
    with ``L_rel = 0.5 * lam * (max(S) - min(S)) + tau``.
    """
    s_arr = np.asarray(S, dtype=np.float64)
    s_half_range = 0.5 * (float(np.max(s_arr)) - float(np.min(s_arr)))
    return float(lam) * s_half_range + float(tau)


def verify_kkt_conditions(
    w: NDArray[np.floating[Any]],
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    tol: float = DEFAULT_KKT_TOL,
    support_tol: float = 1e-12,
) -> KKTVerification:
    """Verify KKT optimality conditions for ``min_{w in Delta^{K-1}} f(w)``.

    Checks:
      1. Primal feasibility: ``|1^T w - 1| <= tol`` and ``min(w) >= -tol``
      2. Dual feasibility: ``mu >= 0`` (``min(mu) >= -tol``)
      3. Complementary slackness: ``max_k |mu_k * w_k| <= tol``
      4. Stationarity: ``||grad f(w) + nu * 1 - mu||_inf <= tol``
    """
    w_arr = np.asarray(w, dtype=np.float64)
    k = w_arr.size
    primal_sum_res = abs(float(np.sum(w_arr)) - 1.0)
    primal_nonneg_viol = max(0.0, float(-np.min(w_arr)))

    if tau > 0.0 and float(np.min(w_arr)) <= 0.0:
        return KKTVerification(
            primal_sum_residual=primal_sum_res,
            primal_nonneg_violation=primal_nonneg_viol,
            dual_nonneg_violation=0.0,
            complementarity_residual=0.0,
            stationarity_residual=float("inf"),
            nu=float("nan"),
            mu=np.zeros(k, dtype=np.float64),
            is_optimal=False,
        )

    grad = pitch_mix_gradient(w_arr, v, S, lam, tau)
    if tau > 0.0:
        support = np.ones(k, dtype=bool)
    else:
        support = w_arr > support_tol
        if not bool(np.any(support)):
            support[int(np.argmax(w_arr))] = True

    # Chebyshev-optimal equality multiplier minimizing ||grad + nu*1||_inf on support
    grad_sup = grad[support]
    nu = -0.5 * (float(np.max(grad_sup)) + float(np.min(grad_sup)))

    mu = np.zeros(k, dtype=np.float64)
    if not bool(np.all(support)):
        mu[~support] = np.maximum(0.0, grad[~support] + nu)

    dual_nonneg_viol = max(0.0, float(-np.min(mu)))
    comp_res = float(np.max(np.abs(mu * w_arr)))
    stat_res = float(np.max(np.abs(grad + nu - mu)))

    is_opt = (
        primal_sum_res <= tol
        and primal_nonneg_viol <= tol
        and dual_nonneg_viol <= tol
        and comp_res <= tol
        and stat_res <= tol
    )
    return KKTVerification(
        primal_sum_residual=primal_sum_res,
        primal_nonneg_violation=primal_nonneg_viol,
        dual_nonneg_violation=dual_nonneg_viol,
        complementarity_residual=comp_res,
        stationarity_residual=stat_res,
        nu=nu,
        mu=mu,
        is_optimal=is_opt,
    )


def _build_history(
    objectives: list[float],
    stationarities: list[float],
    step_sizes: list[float],
    f_star: float | None,
) -> ConvergenceHistory:
    obj_arr = np.asarray(objectives, dtype=np.float64)
    stat_arr = np.asarray(stationarities, dtype=np.float64)
    step_arr = np.asarray(step_sizes, dtype=np.float64)
    f_ref = float(f_star) if f_star is not None else float(np.min(obj_arr))
    gaps = np.maximum(obj_arr - f_ref, 0.0)
    return ConvergenceHistory(
        iterations=np.arange(len(obj_arr), dtype=np.int64),
        objectives=obj_arr,
        objective_gaps=gaps,
        stationarity_residuals=stat_arr,
        step_sizes=step_arr,
    )


def solve_pgd(
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    step_strategy: PGDStepStrategy = "armijo",
    step_size: float | None = None,
    w0: NDArray[np.floating[Any]] | None = None,
    max_iter: int = 10_000,
    tol: float = 1e-10,
    armijo_c: float = 1e-4,
    armijo_beta: float = 0.5,
    f_star: float | None = None,
) -> OptimizationResult:
    """Solve the strictly convex pitch-mix simplex program via Projected Gradient Descent.

    Supports:
      - ``step_strategy="armijo"``: Barzilai-Borwein trial step with Armijo backtracking
        line search on the exact Duchi ``O(K log K)`` simplex projection.
      - ``step_strategy="spectral"``: Fixed spectral Lipschitz step ``1 / L`` (or
        user-provided ``step_size``), with an automatic local-spectral interior guard
        when the global a priori lower bound ``w_min`` is extremely stiff.
    """
    if step_strategy not in ("armijo", "spectral"):
        raise ValueError(
            f"Unsupported step_strategy '{step_strategy}'. Use 'armijo' or 'spectral'."
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol}.")
    if not (0.0 < armijo_c < 1.0):
        raise ValueError(f"armijo_c must lie in (0, 1), got {armijo_c}.")
    if not (0.0 < armijo_beta < 1.0):
        raise ValueError(f"armijo_beta must lie in (0, 1), got {armijo_beta}.")
    if step_size is not None and (not np.isfinite(step_size) or step_size <= 0.0):
        raise ValueError(f"step_size must be finite and > 0, got {step_size}.")

    v_arr, s_sym, lam_f, tau_f = _validate_problem(v, S, lam, tau)
    k = v_arr.size
    w = _resolve_initial_weights(k, w0, strictly_interior=(tau_f > 0.0))

    if k == 1:
        f0 = pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)
        kkt0 = verify_kkt_conditions(w, v_arr, s_sym, lam_f, tau_f, tol=tol)
        hist = _build_history([f0], [kkt0.stationarity_residual], [0.0], f_star)
        return OptimizationResult(
            weights=w,
            objective=f0,
            converged=True,
            num_iterations=0,
            kkt=kkt0,
            history=hist,
            method=f"pgd_{step_strategy}",
        )

    eig_max = max(0.0, float(np.linalg.eigvalsh(s_sym)[-1]))

    # Precompute fixed spectral step if applicable
    fixed_eta: float | None = None
    if step_strategy == "spectral":
        if step_size is not None:
            fixed_eta = float(step_size)
        elif tau_f == 0.0:
            fixed_eta = 1.0 / max(lam_f * eig_max, 1e-12)
        else:
            w_lb = analytic_interior_lower_bound(v_arr, s_sym, lam_f, tau_f)
            if w_lb > 0.0:
                l_global = spectral_lipschitz_bound(s_sym, lam_f, tau_f, w_min=w_lb)
                if l_global / tau_f <= 5000.0:
                    fixed_eta = 1.0 / l_global

    f_curr = pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)
    grad = pitch_mix_gradient(w, v_arr, s_sym, lam_f, tau_f)
    kkt = verify_kkt_conditions(w, v_arr, s_sym, lam_f, tau_f, tol=tol)

    objectives: list[float] = [f_curr]
    stationarities: list[float] = [kkt.stationarity_residual]
    step_sizes: list[float] = [0.0]

    prev_w: FloatArray | None = None
    prev_grad: FloatArray | None = None
    converged = kkt.is_optimal
    iters = 0

    for it in range(1, max_iter + 1):
        if converged:
            break

        if step_strategy == "armijo":
            # Barzilai-Borwein trial step with spectral fallback
            if prev_w is not None and prev_grad is not None:
                dw = w - prev_w
                dg = grad - prev_grad
                denom = float(np.dot(dw, dg))
                if denom > 1e-18:
                    eta = float(np.clip(float(np.dot(dw, dw)) / denom, 1e-12, 1e4))
                else:
                    local_l = lam_f * eig_max + (
                        tau_f / max(float(np.min(w)), 1e-12) if tau_f > 0.0 else 0.0
                    )
                    eta = 1.0 / max(local_l, 1e-8)
            elif step_size is not None:
                eta = float(step_size)
            else:
                local_l = lam_f * eig_max + (
                    tau_f / max(float(np.min(w)), 1e-12) if tau_f > 0.0 else 0.0
                )
                eta = 1.0 / max(local_l, 1e-8)

            w_next = w
            f_next = f_curr
            accepted = False
            for _ in range(80):
                w_trial = project_simplex(w - eta * grad)
                if tau_f > 0.0 and float(np.min(w_trial)) <= 0.0:
                    eta *= armijo_beta
                    continue
                f_trial = pitch_mix_objective(w_trial, v_arr, s_sym, lam_f, tau_f)
                dir_deriv = float(np.dot(grad, w_trial - w))
                if f_trial <= f_curr + armijo_c * dir_deriv + 1e-15:
                    w_next = w_trial
                    f_next = f_trial
                    accepted = True
                    break
                eta *= armijo_beta

            if not accepted:
                # Reached floating-point precision floor
                break
        else:
            # Spectral step (constant 1/L when well-conditioned, local guard if stiff)
            if fixed_eta is not None:
                eta = fixed_eta
            else:
                local_l = lam_f * eig_max + (
                    tau_f / max(float(np.min(w)), 1e-12) if tau_f > 0.0 else 0.0
                )
                eta = 1.0 / max(local_l, 1e-12)

            w_next = project_simplex(w - eta * grad)
            # Interior/monotonicity safeguard if a large fixed step hits boundary w_k = 0
            if tau_f > 0.0 and float(np.min(w_next)) <= 0.0:
                for _ in range(60):
                    eta *= 0.5
                    w_next = project_simplex(w - eta * grad)
                    if float(np.min(w_next)) > 0.0:
                        break
            f_next = pitch_mix_objective(w_next, v_arr, s_sym, lam_f, tau_f)
            if f_next > f_curr + 1e-13:
                for _ in range(60):
                    eta *= 0.5
                    w_cand = project_simplex(w - eta * grad)
                    if tau_f > 0.0 and float(np.min(w_cand)) <= 0.0:
                        continue
                    f_cand = pitch_mix_objective(w_cand, v_arr, s_sym, lam_f, tau_f)
                    if f_cand <= f_curr + 1e-15:
                        w_next = w_cand
                        f_next = f_cand
                        break

        prev_w = w
        prev_grad = grad
        w = w_next
        f_curr = f_next
        grad = pitch_mix_gradient(w, v_arr, s_sym, lam_f, tau_f)
        kkt = verify_kkt_conditions(w, v_arr, s_sym, lam_f, tau_f, tol=tol)
        iters = it

        objectives.append(f_curr)
        stationarities.append(kkt.stationarity_residual)
        step_sizes.append(eta)

        if kkt.is_optimal:
            converged = True
            break

    history = _build_history(objectives, stationarities, step_sizes, f_star)
    return OptimizationResult(
        weights=w,
        objective=f_curr,
        converged=converged,
        num_iterations=iters,
        kkt=kkt,
        history=history,
        method=f"pgd_{step_strategy}",
    )


def solve_mirror_descent(
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    step_size: float | None = None,
    use_backtracking: bool = False,
    w0: NDArray[np.floating[Any]] | None = None,
    max_iter: int = 5_000,
    tol: float = 1e-10,
    armijo_c: float = 1e-4,
    armijo_beta: float = 0.5,
    f_star: float | None = None,
    record_history: bool = True,
    validate_s: bool = True,
) -> OptimizationResult:
    """Solve the convex pitch-mix simplex program via Mirror Descent (Exponentiated Gradient).

    Uses KL-Bregman multiplicative weight updates:

        ``w_k^(t+1) proportional to w_k^(t) * exp(-eta * grad_k f(w^(t)))``

    By default selects the exact global relative-smoothness step size
    ``eta = 1 / (lam * ||S||_max + tau)``, which guarantees monotonic descent
    and global linear convergence at rate ``(1 - tau / (lam * ||S||_max + tau))^t``
    independent of ``K`` and ``min_k w^*_k``.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if tol <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol}.")
    if step_size is not None and (not np.isfinite(step_size) or step_size <= 0.0):
        raise ValueError(f"step_size must be finite and > 0, got {step_size}.")

    if validate_s:
        v_arr, s_sym, lam_f, tau_f = _validate_problem(v, S, lam, tau)
    else:
        v_arr = np.asarray(v, dtype=np.float64)
        s_sym = np.asarray(S, dtype=np.float64)
        lam_f = float(lam)
        tau_f = float(tau)

    k = v_arr.size
    w = _resolve_initial_weights(k, w0, strictly_interior=True)

    if k == 1:
        f0 = pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)
        kkt0 = verify_kkt_conditions(w, v_arr, s_sym, lam_f, tau_f, tol=tol)
        hist = _build_history([f0], [kkt0.stationarity_residual], [0.0], f_star)
        return OptimizationResult(
            weights=w,
            objective=f0,
            converged=True,
            num_iterations=0,
            kkt=kkt0,
            history=hist,
            method="mirror_descent",
        )

    l_rel = relative_smoothness_bound(s_sym, lam_f, tau_f)
    base_eta = float(step_size) if step_size is not None else (1.0 / max(l_rel, 1e-12))

    # Fast log-space KL-Bregman path when fixed relative-smoothness step is used with tau > 0
    log_w = np.log(np.maximum(w, 1e-300))
    grad = v_arr + lam_f * (s_sym @ w)
    if tau_f > 0.0:
        grad = grad + tau_f * (1.0 + log_w)

    if tau_f > 0.0:
        stat_res = 0.5 * float(np.max(grad) - np.min(grad))
    else:
        stat_res = verify_kkt_conditions(
            w, v_arr, s_sym, lam_f, tau_f, tol=tol
        ).stationarity_residual

    objectives: list[float] = []
    stationarities: list[float] = []
    step_sizes: list[float] = []
    f_curr = (
        pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)
        if (record_history or use_backtracking)
        else 0.0
    )
    if record_history:
        objectives.append(f_curr)
        stationarities.append(stat_res)
        step_sizes.append(0.0)

    converged = stat_res <= tol
    iters = 0

    for it in range(1, max_iter + 1):
        if converged:
            break

        eta = base_eta
        if use_backtracking:
            w_next = w
            f_next = f_curr
            accepted = False
            for _ in range(60):
                w_trial = kl_bregman_step(w, grad, eta)
                f_trial = pitch_mix_objective(w_trial, v_arr, s_sym, lam_f, tau_f)
                dir_deriv = float(np.dot(grad, w_trial - w))
                if f_trial <= f_curr + armijo_c * dir_deriv + 1e-15:
                    w_next = w_trial
                    f_next = f_trial
                    accepted = True
                    break
                eta *= armijo_beta
            if not accepted:
                break
            w = w_next
            log_w = np.log(np.maximum(w, 1e-300))
            f_curr = f_next
        else:
            # Exact log-space KL-Bregman multiplicative update without redundant np.log calls
            logits = log_w - eta * grad
            logits -= float(np.max(logits))
            exp_logits = np.exp(logits)
            exp_sum = float(np.sum(exp_logits))
            w = exp_logits / exp_sum
            log_w = logits - math.log(exp_sum)
            if record_history:
                f_curr = pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)

        grad = v_arr + lam_f * (s_sym @ w)
        if tau_f > 0.0:
            grad = grad + tau_f * (1.0 + log_w)
            stat_res = 0.5 * float(np.max(grad) - np.min(grad))
        else:
            stat_res = verify_kkt_conditions(
                w, v_arr, s_sym, lam_f, tau_f, tol=tol
            ).stationarity_residual

        iters = it
        if record_history:
            objectives.append(f_curr)
            stationarities.append(stat_res)
            step_sizes.append(eta)

        if stat_res <= tol:
            converged = True
            break

    f_final = (
        f_curr
        if (record_history or use_backtracking)
        else pitch_mix_objective(w, v_arr, s_sym, lam_f, tau_f)
    )
    kkt = verify_kkt_conditions(w, v_arr, s_sym, lam_f, tau_f, tol=tol)
    converged = kkt.is_optimal
    if not record_history:
        objectives = [f_final]
        stationarities = [kkt.stationarity_residual]
        step_sizes = [base_eta]
    history = _build_history(objectives, stationarities, step_sizes, f_star)
    return OptimizationResult(
        weights=w,
        objective=f_final,
        converged=converged,
        num_iterations=iters,
        kkt=kkt,
        history=history,
        method="mirror_descent",
    )


def solve_mirror_descent_batch(
    V: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: NDArray[np.floating[Any]],
    tau: NDArray[np.floating[Any]],
    *,
    max_iter: int = 10_000,
    tol: float = 1e-9,
) -> tuple[FloatArray, FloatArray]:
    """Vectorized pure-NumPy Mirror Descent for ``M`` states sharing similarity matrix ``S``.

    Solves ``min_{w_m in Delta^{K-1}} v_m^T w_m + (lam_m / 2) w_m^T S w_m - tau_m H(w_m)``
    simultaneously for all ``m = 1, ..., M`` (with ``tau_m > 0``) using the exact
    simplex-tangent relative smoothness step
    ``eta_m = 1 / (0.5 * lam_m * (max(S) - min(S)) + tau_m)``.

    Returns ``(W, stationarity_residuals)`` of shapes ``(M, K)`` and ``(M,)``.
    """
    v_mat = np.asarray(V, dtype=np.float64)
    s_mat = np.asarray(S, dtype=np.float64)
    lam_vec = np.asarray(lam, dtype=np.float64)
    tau_vec = np.asarray(tau, dtype=np.float64)

    if v_mat.ndim != 2 or v_mat.shape[0] == 0 or v_mat.shape[1] == 0:
        raise ValueError(f"V must be a non-empty 2D (M, K) array, got shape {v_mat.shape}.")
    m, k = v_mat.shape
    if s_mat.shape != (k, k):
        raise ValueError(f"S must have shape ({k}, {k}), got {s_mat.shape}.")
    if lam_vec.shape != (m,) or tau_vec.shape != (m,):
        raise ValueError("lam and tau must be 1D arrays of length M.")
    if bool(np.any(tau_vec <= 0.0)):
        raise ValueError("solve_mirror_descent_batch requires strictly positive tau > 0.")

    if k == 1:
        return np.ones((m, 1), dtype=np.float64), np.zeros(m, dtype=np.float64)

    s_half_range = 0.5 * (float(np.max(s_mat)) - float(np.min(s_mat)))
    lam_col = lam_vec[:, None]
    tau_col = tau_vec[:, None]
    eta_col = 1.0 / np.maximum(lam_col * s_half_range + tau_col, 1e-12)

    w = np.full((m, k), 1.0 / float(k), dtype=np.float64)
    log_w = np.full((m, k), -math.log(float(k)), dtype=np.float64)

    grad = v_mat + lam_col * (w @ s_mat) + tau_col * (1.0 + log_w)
    stat = 0.5 * (np.max(grad, axis=1) - np.min(grad, axis=1))

    for _ in range(max_iter):
        if float(np.max(stat)) <= tol:
            break
        logits = log_w - eta_col * grad
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        exp_sum = np.sum(exp_logits, axis=1, keepdims=True)
        w = exp_logits / exp_sum
        log_w = logits - np.log(exp_sum)
        grad = v_mat + lam_col * (w @ s_mat) + tau_col * (1.0 + log_w)
        stat = 0.5 * (np.max(grad, axis=1) - np.min(grad, axis=1))

    return w.astype(np.float64), np.asarray(stat, dtype=np.float64)
