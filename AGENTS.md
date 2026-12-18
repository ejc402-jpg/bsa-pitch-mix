# bsa-pitch-mix — Agent Rules & Project Context

## Project Mission
Applied Mathematics + Machine Learning research library quantifying **Pitch Role Optimization** in MLB Statcast data (2023–2026):
1. Estimate out-of-sample, count-conditioned expected pitch run values $\mathbb{E}[\Delta\text{RE} \mid p, s]$ and functional pitch-role vectors via calibrated hierarchical classifiers.
2. Formulate and solve a **strictly convex simplex optimization problem** over pitch-usage weights $\mathbf{w} \in \Delta^{K-1}$ incorporating pitch-role similarity ($\frac{\lambda}{2}\mathbf{w}^\top \mathbf{S}\mathbf{w}$) and entropic unpredictability ($-\tau H(\mathbf{w})$) scaled by Times Through the Order (`n_thruorder_pitcher`).
3. Backtest out-of-sample (2026) whether pitchers—especially low-velocity/low-Stuff+ pitchers like Sonny Gray—whose observed usage sits closer to $\mathbf{w}^*$ outperform run-prevention expectations.

## Author & Coursework Anchors
Eric Cheng (UCLA CS & Applied Math). Preserve direct mathematical connections to:
- **MATH 164 (Optimization):** KKT conditions, Projected Gradient Descent (PGD), Mirror Descent (Exponentiated Gradient), strong convexity.
- **MATH 151A/B (Numerical Methods):** Armijo backtracking line search, spectral Lipschitz bounds, convergence-rate verification against `scipy.optimize` (`SLSQP`) to $< 10^{-8}$.
- **MATH 115A (Linear Algebra):** Orthogonal arm-side/glove-side sign normalization, PSD Gram similarity matrix $\mathbf{S}$, eigenvalues.
- **MATH 170A (Probability):** Law of Total Expectation factorization, probability calibration (Brier score, ECE), Shannon entropy, KL divergence.
- **COM SCI 180 / 35L:** $O(K \log K)$ Euclidean simplex projection, clean `src/` modular architecture, unit tests, CI.

## Non-Negotiable Technical Invariants
1. **No LHP/RHP Geometry Bugs:** Always normalize horizontal coordinates to arm-side/glove-side (`pfx_x_arm`, `release_pos_x_arm`, `plate_x_arm`) by multiplying by `-1` for left-handed pitchers (`p_throws == "L"`). Never average raw `pfx_x` across handedness.
2. **Strict Chronological Splits (Zero Leakage):**
   - Train: 2023–2024 regular season
   - Validation & Probability Calibration: 2025 regular season
   - Out-of-Sample Test & Backtest: 2026 regular season
   Never fit scalers, calibrators, clustering models, or classifiers on 2025/2026 data when evaluating 2026.
3. **3-Tier Baseline Ladder:** Always log metrics for Tier 0 (empirical `(count, pitch_type)` prior) and Tier 1 (regularized Logistic/Ridge regression) alongside Tier 2 (calibrated XGBoost).
4. **No Circular Archetypes:** Define pitcher archetypes strictly from exogenous constraints: Role (Starter vs. Reliever) × Velocity Tier (Power $\ge 95$ mph vs. Finesse $< 95$ mph) × Arm Slot (`arm_angle` High vs. Low/Mid). Never define archetypes by outcome stats (K%, GB%, FB%).
5. **Custom Optimization First:** Implement simplex projection, PGD, and Mirror Descent from scratch in pure NumPy inside `src/bsa_pitch_mix/optimization/`. Use `scipy.optimize` only as a test oracle for KKT/numerical verification.
6. **Dual Visualization Outputs:** Save every final figure to `artifacts/figures/` as both high-DPI static `.png`/`.svg` AND interactive Plotly `.json`/`.html` (clean light academic theme matching `ejc402-jpg.github.io`).

## Engineering & Verification Standards
- Package manager: `uv` exclusively (`uv run ...`). Never install into global Python.
- Type annotations required on all public functions (`mypy src`).
- Formatting/linting: `uv run ruff check .` and `uv run ruff format --check .`.
- Testing gate: Every phase must pass `uv run pytest -q` before moving on.
- Keep raw Statcast `.parquet` files inside `data/raw/` (gitignored). Small deterministic synthetic fixtures go in `tests/fixtures/`.
- Always read `docs/SPEC.md` before designing or modifying modules.
