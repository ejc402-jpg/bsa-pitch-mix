"""Strictly convex simplex optimization solvers, projections, KKT verification, and SLSQP oracle."""

from bsa_pitch_mix.optimization.oracle import OracleResult, solve_slsqp_oracle
from bsa_pitch_mix.optimization.simplex import (
    is_on_simplex,
    kl_bregman_step,
    kl_divergence,
    project_simplex,
    shannon_entropy,
)
from bsa_pitch_mix.optimization.solvers import (
    ConvergenceHistory,
    KKTVerification,
    OptimizationResult,
    PGDStepStrategy,
    analytic_interior_lower_bound,
    pitch_mix_gradient,
    pitch_mix_objective,
    relative_smoothness_bound,
    solve_mirror_descent,
    solve_mirror_descent_batch,
    solve_pgd,
    spectral_lipschitz_bound,
    verify_kkt_conditions,
)

__all__ = [
    "ConvergenceHistory",
    "KKTVerification",
    "OptimizationResult",
    "OracleResult",
    "PGDStepStrategy",
    "analytic_interior_lower_bound",
    "is_on_simplex",
    "kl_bregman_step",
    "kl_divergence",
    "pitch_mix_gradient",
    "pitch_mix_objective",
    "project_simplex",
    "relative_smoothness_bound",
    "shannon_entropy",
    "solve_mirror_descent",
    "solve_mirror_descent_batch",
    "solve_pgd",
    "solve_slsqp_oracle",
    "spectral_lipschitz_bound",
    "verify_kkt_conditions",
]
