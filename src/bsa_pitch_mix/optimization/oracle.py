"""SciPy SLSQP reference oracle for numerical verification of custom simplex solvers.

Per project Invariant #5, ``scipy.optimize`` is restricted to this reference oracle
for KKT and convergence verification against the pure-NumPy solvers in ``solvers.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from bsa_pitch_mix.config import DEFAULT_KKT_TOL
from bsa_pitch_mix.optimization.simplex import project_simplex
from bsa_pitch_mix.optimization.solvers import (
    KKTVerification,
    _validate_problem,
    analytic_interior_lower_bound,
    pitch_mix_gradient,
    pitch_mix_objective,
    verify_kkt_conditions,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class OracleResult:
    """Reference solution and KKT verification returned by ``scipy.optimize`` SLSQP."""

    weights: FloatArray
    objective: float
    success: bool
    status: int
    message: str
    num_iterations: int
    kkt: KKTVerification


def solve_slsqp_oracle(
    v: NDArray[np.floating[Any]],
    S: NDArray[np.floating[Any]],
    lam: float,
    tau: float,
    *,
    w0: NDArray[np.floating[Any]] | None = None,
    ftol: float = 1e-14,
    maxiter: int = 1000,
    eps_bound: float = 1e-12,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> OracleResult:
    """Solve ``min_{w in Delta^{K-1}} v^T w + (lam / 2) w^T S w - tau H(w)`` via SciPy SLSQP."""
    v_arr, s_sym, lam_f, tau_f = _validate_problem(v, S, lam, tau)
    k = v_arr.size

    if w0 is None:
        init = np.full(k, 1.0 / float(k), dtype=np.float64)
    else:
        init = project_simplex(np.asarray(w0, dtype=np.float64))
        if init.size != k:
            raise ValueError(f"w0 has length {init.size}, expected {k}.")
        if tau_f > 0.0 and float(np.min(init)) <= 0.0:
            init = 0.999 * init + 0.001 / float(k)
            init = init / float(np.sum(init))

    if k == 1:
        w_one = np.array([1.0], dtype=np.float64)
        obj_one = pitch_mix_objective(w_one, v_arr, s_sym, lam_f, tau_f)
        kkt_one = verify_kkt_conditions(w_one, v_arr, s_sym, lam_f, tau_f, tol=kkt_tol)
        return OracleResult(
            weights=w_one,
            objective=obj_one,
            success=True,
            status=0,
            message="Trivial K=1 simplex solution.",
            num_iterations=0,
            kkt=kkt_one,
        )

    if tau_f > 0.0:
        # Keep SLSQP strictly in the open interior where log(w) is smooth
        w_lb = analytic_interior_lower_bound(v_arr, s_sym, lam_f, tau_f)
        lower = min(eps_bound, 0.1 / float(k))
        if w_lb > 0.0:
            lower = min(lower, 0.01 * w_lb)
        lower = max(lower, 1e-15)
    else:
        lower = 0.0

    bounds = [(lower, 1.0)] * k
    ones = np.ones(k, dtype=np.float64)

    # Scale objective to O(10) so SLSQP's absolute ftol check reaches full float64 precision
    # even when tau and v are small (e.g. baseball run values ~ 0.01).
    ref_scale = max(
        tau_f,
        lam_f,
        float(np.max(np.abs(v_arr))),
        1e-6,
    )
    obj_scale = min(10.0 / ref_scale, 1e4)

    def _obj(w: FloatArray) -> float:
        w_safe = np.maximum(w, 1e-300) if tau_f > 0.0 else np.maximum(w, 0.0)
        return obj_scale * pitch_mix_objective(w_safe, v_arr, s_sym, lam_f, tau_f)

    def _grad(w: FloatArray) -> FloatArray:
        w_safe = np.maximum(w, 1e-300) if tau_f > 0.0 else np.maximum(w, 0.0)
        return obj_scale * pitch_mix_gradient(w_safe, v_arr, s_sym, lam_f, tau_f)

    constraints = (
        {
            "type": "eq",
            "fun": lambda w: float(np.sum(w)) - 1.0,
            "jac": lambda _w: ones,
        },
    )

    res = minimize(
        _obj,
        init,
        method="SLSQP",
        jac=_grad,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": min(ftol, 1e-15), "maxiter": maxiter},
    )

    w_opt = np.asarray(res.x, dtype=np.float64)
    # Clean microscopic numerical drift outside [0, 1] / sum=1
    w_opt = np.maximum(w_opt, 1e-300 if tau_f > 0.0 else 0.0)
    w_opt = w_opt / float(np.sum(w_opt))

    obj_val = pitch_mix_objective(w_opt, v_arr, s_sym, lam_f, tau_f)
    kkt = verify_kkt_conditions(w_opt, v_arr, s_sym, lam_f, tau_f, tol=kkt_tol)

    return OracleResult(
        weights=w_opt,
        objective=obj_val,
        success=bool(res.success),
        status=int(res.status),
        message=str(res.message),
        num_iterations=int(res.nit),
        kkt=kkt,
    )
