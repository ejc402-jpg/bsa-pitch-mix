"""Unit tests for Phase 3: functional roles, PSD Gram matrix, simplex solvers, KKT, SLSQP oracle."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from bsa_pitch_mix.config import ROLE_FEATURE_NAMES
from bsa_pitch_mix.data.preprocess import split_chronologically
from bsa_pitch_mix.models.hierarchy import XGBHierarchyConfig, XGBoostHierarchicalModel
from bsa_pitch_mix.models.roles import (
    RoleStandardizer,
    build_pitcher_similarity_matrices,
    compute_functional_role_profiles,
    compute_rbf_similarity_matrix,
    compute_state_weights,
    verify_psd_matrix,
)
from bsa_pitch_mix.optimization.oracle import solve_slsqp_oracle
from bsa_pitch_mix.optimization.simplex import (
    is_on_simplex,
    kl_bregman_step,
    kl_divergence,
    project_simplex,
    shannon_entropy,
)
from bsa_pitch_mix.optimization.solvers import (
    pitch_mix_gradient,
    pitch_mix_objective,
    solve_mirror_descent,
    solve_pgd,
    verify_kkt_conditions,
)
from tests.fixtures.synthetic_statcast import make_hierarchical_modeling_dataset


def _make_rbf_problem(
    k: int,
    seed: int,
    *,
    duplicate_last: bool = False,
    v_scale: float = 0.05,
    sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic (v, S) optimization instance with a PSD RBF Gram matrix."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(k, 8))
    if duplicate_last and k >= 2:
        # Force rank-deficient PSD Gram matrix (two functionally identical pitches)
        z[-1] = z[-2]
    gram, _, psd = compute_rbf_similarity_matrix(z, sigma=sigma)
    assert psd.is_psd
    v = rng.normal(0.0, v_scale, size=k)
    return v, gram


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Boundary & Duchi et al. (2008) Simplex Projection
# ---------------------------------------------------------------------------
def test_custom_solvers_do_not_import_scipy() -> None:
    """Invariant #5: simplex.py and solvers.py must be implemented in pure NumPy (no scipy)."""
    opt_dir = Path(__file__).resolve().parents[1] / "src" / "bsa_pitch_mix" / "optimization"
    for filename in ("simplex.py", "solvers.py"):
        tree = ast.parse((opt_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("scipy"), f"{filename} must not import scipy"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("scipy"), f"{filename} must not import scipy"


def test_duchi_simplex_projection_exact_and_variational_optimality() -> None:
    """Verify exact Duchi O(K log K) projection on closed-form, shifted, and random vectors."""
    # Already on simplex -> fixed point
    p = np.array([0.1, 0.25, 0.4, 0.25])
    np.testing.assert_allclose(project_simplex(p), p, atol=1e-14)

    # Single dominant coordinate -> vertex
    np.testing.assert_allclose(
        project_simplex(np.array([-5.0, 10.0, -3.0])),
        np.array([0.0, 1.0, 0.0]),
        atol=1e-14,
    )

    # Known interior/boundary analytic projection
    np.testing.assert_allclose(
        project_simplex(np.array([0.7, 0.5, -0.4])),
        np.array([0.6, 0.4, 0.0]),
        atol=1e-14,
    )

    # Trivial K = 1
    np.testing.assert_allclose(project_simplex(np.array([-42.0])), np.array([1.0]), atol=1e-15)

    # Shift invariance under uniform constant offsets (respecting float64 input ULP)
    y = np.array([0.3, -1.2, 0.8, 0.1, -0.5])
    w_base = project_simplex(y)
    np.testing.assert_allclose(w_base, project_simplex(y + 1e4), atol=1e-11)
    np.testing.assert_allclose(w_base, project_simplex(y + 1e9), atol=1e-7)

    # First-order variational inequality: (w* - y)^T (u - w*) >= 0 for all u in Delta^{K-1}
    rng = np.random.default_rng(123)
    for k in (2, 5, 12):
        for _ in range(15):
            y_rand = rng.normal(0.0, 3.0, size=k)
            w_star = project_simplex(y_rand)
            assert is_on_simplex(w_star, tol=1e-12)
            for _ in range(25):
                u = rng.dirichlet(np.ones(k))
                vi_lhs = float(np.dot(w_star - y_rand, u - w_star))
                assert vi_lhs >= -1e-12


def test_kl_bregman_step_and_information_quantities() -> None:
    """Verify KL-Bregman multiplicative update, Shannon entropy, and KL divergence."""
    w = np.array([0.2, 0.3, 0.5])
    g = np.array([1.0, -0.5, 0.2])
    eta = 0.4
    w_next = kl_bregman_step(w, g, eta)
    expected = w * np.exp(-eta * g)
    expected /= np.sum(expected)
    np.testing.assert_allclose(w_next, expected, atol=1e-15)
    assert is_on_simplex(w_next, tol=1e-14)

    # Uniform distribution maximizes Shannon entropy at log(K)
    u5 = np.full(5, 0.2)
    assert shannon_entropy(u5) == pytest.approx(np.log(5.0), abs=1e-14)
    assert shannon_entropy(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-14)
    assert kl_divergence(u5, u5) == pytest.approx(0.0, abs=1e-14)
    assert kl_divergence(w_next, w) > 0.0


# ---------------------------------------------------------------------------
# 2. Section 4: Functional 6D Pitch-Role Vectors & PSD RBF Gram Matrix S
# ---------------------------------------------------------------------------
def test_functional_roles_and_psd_rbf_similarity_out_of_sample() -> None:
    """Verify 6D functional role vectors from out-of-sample predictions and PSD Gram matrices."""
    df = make_hierarchical_modeling_dataset(n_per_season=400, seed=42)
    train_df, val_df, test_df = split_chronologically(df)

    fast_cfg = XGBHierarchyConfig(n_estimators=15, max_depth=3, learning_rate=0.1, n_jobs=2)
    model = (
        XGBoostHierarchicalModel(feature_view="full_context", config=fast_cfg)
        .fit(train_df)
        .calibrate(val_df, method="isotonic")
    )

    # Compute training profiles and fit standardizer strictly on 2023-2024 (zero leakage)
    train_preds = model.predict(train_df)
    train_state_weights = compute_state_weights(train_df)
    train_profiles = compute_functional_role_profiles(
        train_df,
        train_preds,
        min_pitch_count=5,
        state_weights=train_state_weights,
    )
    scale_cols = (*ROLE_FEATURE_NAMES, "release_speed", "pfx_x_arm", "pfx_z")
    standardizer = RoleStandardizer.fit(train_profiles, scale_cols)

    # Leakage guard: fitting RoleStandardizer on 2026 test profiles must raise
    test_preds = model.predict(test_df)
    test_profiles = compute_functional_role_profiles(
        test_df,
        test_preds,
        min_pitch_count=5,
        state_weights=train_state_weights,
        standardizer=standardizer,
    )
    with pytest.raises(ValueError, match="Chronological split violation"):
        RoleStandardizer.fit(test_profiles, scale_cols)

    # Raw horizontal coordinates are strictly forbidden in role/physical similarity
    with pytest.raises(ValueError, match="forbids raw horizontal columns"):
        compute_functional_role_profiles(
            test_df,
            test_preds,
            min_pitch_count=5,
            physical_columns=("release_speed", "pfx_x", "pfx_z"),
        )

    assert not test_profiles.empty
    for role_col in ROLE_FEATURE_NAMES:
        vals = test_profiles[role_col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals <= 1.0))
        assert f"z_{role_col}" in test_profiles.columns

    # Build per-pitcher PSD RBF Gram matrices
    sim_matrices = build_pitcher_similarity_matrices(test_profiles, include_physical=True)
    assert len(sim_matrices) > 0
    for pitcher_sim in sim_matrices.values():
        gram = pitcher_sim.gram_matrix
        k = len(pitcher_sim.pitch_types)
        assert gram.shape == (k, k)
        assert pitcher_sim.role_vectors.shape == (k, 6)
        assert pitcher_sim.psd_check.is_psd
        assert pitcher_sim.psd_check.min_eigenvalue >= -1e-10
        assert pitcher_sim.psd_check.symmetry_error <= 1e-12
        np.testing.assert_allclose(np.diag(gram), np.ones(k), atol=1e-14)
        assert np.all((gram > 0.0) & (gram <= 1.0 + 1e-14))


def test_verify_psd_matrix_rejects_indefinite_and_asymmetric() -> None:
    """Explicit eigenvalue check must catch negative eigenvalues and asymmetry."""
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues: -1, 3
    with pytest.raises(ValueError, match="failed PSD check"):
        verify_psd_matrix(indefinite)

    res = verify_psd_matrix(indefinite, raise_on_failure=False)
    assert not res.is_psd
    assert res.min_eigenvalue == pytest.approx(-1.0, abs=1e-12)

    asymmetric = np.array([[1.0, 0.5], [0.2, 1.0]])
    with pytest.raises(ValueError, match="failed PSD check"):
        verify_psd_matrix(asymmetric)


# ---------------------------------------------------------------------------
# 3. Section 5: PGD, Mirror Descent, KKT Verification & SLSQP Oracle Parity
# ---------------------------------------------------------------------------
def test_analytic_gradient_matches_finite_differences() -> None:
    """Verify exact gradient grad f(w) = v + lam * S w + tau * (1 + log w) via central diffs."""
    v, gram = _make_rbf_problem(k=5, seed=7)
    lam, tau = 0.12, 0.03
    w = np.array([0.15, 0.25, 0.30, 0.10, 0.20])

    grad = pitch_mix_gradient(w, v, gram, lam, tau)
    eps = 1e-7
    fd_grad = np.zeros_like(w)
    for idx in range(len(w)):
        e_i = np.zeros_like(w)
        e_i[idx] = eps
        f_plus = pitch_mix_objective(w + e_i, v, gram, lam, tau)
        f_minus = pitch_mix_objective(w - e_i, v, gram, lam, tau)
        fd_grad[idx] = (f_plus - f_minus) / (2.0 * eps)

    np.testing.assert_allclose(grad, fd_grad, atol=1e-8, rtol=1e-7)


def test_zero_similarity_matches_closed_form_gibbs_in_one_mirror_step() -> None:
    """When lam = 0, w^* = softmax(-v / tau) and Mirror Descent converges in 1 iteration."""
    v = np.array([-0.04, -0.01, 0.02, 0.05])
    gram = np.eye(4)
    tau = 0.025

    logits = -v / tau
    logits -= np.max(logits)
    w_exact = np.exp(logits) / np.sum(np.exp(logits))

    md = solve_mirror_descent(v, gram, lam=0.0, tau=tau, tol=1e-12)
    pgd = solve_pgd(v, gram, lam=0.0, tau=tau, step_strategy="armijo", tol=1e-12)
    oracle = solve_slsqp_oracle(v, gram, lam=0.0, tau=tau)

    assert md.num_iterations == 1
    np.testing.assert_allclose(md.weights, w_exact, atol=1e-12)
    np.testing.assert_allclose(pgd.weights, w_exact, atol=1e-10)
    np.testing.assert_allclose(oracle.weights, w_exact, atol=1e-9)
    assert md.kkt.stationarity_residual < 1e-12
    assert pgd.kkt.stationarity_residual < 1e-10


@pytest.mark.parametrize(
    ("k", "seed", "lam", "tau", "duplicate_last", "v_scale"),
    [
        (3, 10, 0.05, 0.02, False, 0.03),
        (5, 20, 0.15, 0.04, False, 0.04),
        (6, 30, 0.30, 0.025, True, 0.05),  # rank-deficient PSD S (identical pitch roles)
        (4, 40, 0.02, 0.01, False, 0.02),  # low regularization (sharper usage weights)
        (7, 50, 0.50, 0.08, False, 0.08),  # high TTO regularization
        (5, 60, 0.10, 0.008, False, 0.03),  # stiff small-tau regime
    ],
)
def test_pgd_and_mirror_descent_match_slsqp_oracle_and_kkt(
    k: int,
    seed: int,
    lam: float,
    tau: float,
    duplicate_last: bool,
    v_scale: float,
) -> None:
    """PGD (Armijo & spectral) and Mirror Descent must match SLSQP < 1e-7 and KKT < 1e-7."""
    v, gram = _make_rbf_problem(k=k, seed=seed, duplicate_last=duplicate_last, v_scale=v_scale)
    oracle = solve_slsqp_oracle(v, gram, lam, tau)
    assert oracle.kkt.is_optimal
    assert oracle.kkt.stationarity_residual < 1e-7
    assert is_on_simplex(oracle.weights, tol=1e-10)

    pgd_armijo = solve_pgd(
        v,
        gram,
        lam,
        tau,
        step_strategy="armijo",
        tol=1e-10,
        f_star=oracle.objective,
    )
    pgd_spectral = solve_pgd(
        v,
        gram,
        lam,
        tau,
        step_strategy="spectral",
        max_iter=20_000,
        tol=1e-10,
        f_star=oracle.objective,
    )
    mirror = solve_mirror_descent(
        v,
        gram,
        lam,
        tau,
        max_iter=10_000,
        tol=1e-10,
        f_star=oracle.objective,
    )

    for res in (pgd_armijo, pgd_spectral, mirror):
        assert res.converged, (
            f"{res.method} did not converge (stat={res.kkt.stationarity_residual})"
        )
        # Strictly on the simplex
        assert is_on_simplex(res.weights, tol=1e-10)
        assert float(np.min(res.weights)) > 0.0

        # Match SLSQP oracle to < 1e-7
        weight_err_inf = float(np.max(np.abs(res.weights - oracle.weights)))
        weight_err_l2 = float(np.linalg.norm(res.weights - oracle.weights))
        obj_err = abs(res.objective - oracle.objective)
        assert weight_err_inf < 1e-7, f"{res.method} weight_err_inf={weight_err_inf:.3e}"
        assert weight_err_l2 < 1e-7, f"{res.method} weight_err_l2={weight_err_l2:.3e}"
        assert obj_err < 1e-10, f"{res.method} obj_err={obj_err:.3e}"

        # Independent KKT verification: primal, dual, complementarity, stationarity < 1e-7
        kkt_check = verify_kkt_conditions(res.weights, v, gram, lam, tau, tol=1e-7)
        assert kkt_check.is_optimal
        assert kkt_check.primal_sum_residual < 1e-10
        assert kkt_check.primal_nonneg_violation == 0.0
        assert kkt_check.dual_nonneg_violation == 0.0
        assert kkt_check.complementarity_residual < 1e-10
        assert kkt_check.stationarity_residual < 1e-7

        # Convergence history logs monotone decrease and vanishing objective gap
        assert len(res.history.iterations) == res.num_iterations + 1
        assert len(res.history.objective_gaps) == res.num_iterations + 1
        assert res.history.objective_gaps[-1] < 1e-9
        diffs = np.diff(res.history.objectives)
        assert np.all(diffs <= 1e-12)


def test_boundary_optimum_kkt_when_tau_is_zero() -> None:
    """When tau = 0, active boundary constraints (w_k = 0, mu_k > 0) must satisfy KKT < 1e-7."""
    # Strongly dominated 4th pitch -> optimal weight lies strictly on boundary w_3 = 0
    v = np.array([-0.10, -0.08, -0.02, 0.50])
    gram = np.array(
        [
            [1.0, 0.4, 0.1, 0.2],
            [0.4, 1.0, 0.2, 0.1],
            [0.1, 0.2, 1.0, 0.3],
            [0.2, 0.1, 0.3, 1.0],
        ]
    )
    lam = 0.25
    tau = 0.0

    oracle = solve_slsqp_oracle(v, gram, lam, tau)
    pgd = solve_pgd(v, gram, lam, tau, step_strategy="armijo", tol=1e-10)

    assert oracle.weights[3] < 1e-9
    assert pgd.weights[3] < 1e-9
    np.testing.assert_allclose(pgd.weights, oracle.weights, atol=1e-7)

    kkt = verify_kkt_conditions(pgd.weights, v, gram, lam, tau, tol=1e-7)
    assert kkt.is_optimal
    assert kkt.mu[3] > 0.0
    assert kkt.dual_nonneg_violation == 0.0
    assert kkt.complementarity_residual < 1e-10
    assert kkt.stationarity_residual < 1e-7


def test_tto_regularization_increases_entropy_and_reduces_similarity() -> None:
    """Increasing (lam(t), tau(t)) across TTO 1 -> 2 -> 3 increases mix diversity."""
    v, gram = _make_rbf_problem(k=5, seed=99, v_scale=0.05)
    tto_schedule = [(0.02, 0.01), (0.06, 0.03), (0.14, 0.07)]

    entropies: list[float] = []
    sim_penalties: list[float] = []
    for lam, tau in tto_schedule:
        sol = solve_mirror_descent(v, gram, lam, tau, tol=1e-11)
        assert sol.kkt.is_optimal
        entropies.append(shannon_entropy(sol.weights))
        sim_penalties.append(float(sol.weights @ (gram @ sol.weights)))

    assert entropies[0] < entropies[1] < entropies[2]
    assert sim_penalties[0] > sim_penalties[1] > sim_penalties[2]


def test_edge_cases_and_invalid_inputs() -> None:
    """Verify K=1 trivial repertoire and validation guards for non-PSD S and negative params."""
    v1 = np.array([-0.03])
    s1 = np.array([[1.0]])
    for sol in (
        solve_pgd(v1, s1, 0.1, 0.02),
        solve_mirror_descent(v1, s1, 0.1, 0.02),
        solve_slsqp_oracle(v1, s1, 0.1, 0.02),
    ):
        np.testing.assert_allclose(sol.weights, np.array([1.0]), atol=1e-15)
        assert sol.kkt.is_optimal

    v2 = np.array([-0.02, 0.01])
    bad_s = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_pgd(v2, bad_s, 0.1, 0.02)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_mirror_descent(v2, bad_s, 0.1, 0.02)
    with pytest.raises(ValueError, match="lam must be"):
        solve_pgd(v2, np.eye(2), -0.1, 0.02)
    with pytest.raises(ValueError, match="tau must be"):
        solve_mirror_descent(v2, np.eye(2), 0.1, -0.02)
