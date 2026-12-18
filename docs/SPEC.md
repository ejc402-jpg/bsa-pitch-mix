# Technical Specification: Pitch Role Optimization (bsa-pitch-mix)

## 1. Repository Layout

    src/bsa_pitch_mix/
    ├── __init__.py
    ├── config.py                  # Paths, season splits, state definitions, hyperparameters
    ├── data/
    │   ├── ingest.py              # Chunked Statcast pull (2023–2026) -> cached Parquet
    │   └── preprocess.py          # Arm-side sign normalization, state features, archetype labels
    ├── models/
    │   ├── baselines.py           # Tier 0 (count/pitch prior) & Tier 1 (Logistic/Ridge)
    │   ├── hierarchy.py           # Tier 2 calibrated XGBoost conditional probability tree
    │   └── roles.py               # Functional pitch-role vectors & PSD similarity Gram matrix S
    ├── optimization/
    │   ├── simplex.py             # O(K log K) Euclidean projection & Bregman/KL softmax step
    │   ├── solvers.py             # PGD (Armijo) & Mirror Descent + KKT residual verifier
    │   └── oracle.py              # scipy.optimize SLSQP reference oracle for unit testing
    ├── evaluation/
    │   ├── backtest.py            # Out-of-sample 2026 KL/L1 optimality gap vs. RV/100 regression
    │   └── case_studies.py        # Sonny Gray, Logan Webb, Shota Imanaga, plus Power Reliever
    ├── viz/
    │   └── plots.py               # Static PNG/SVG + interactive Plotly JSON/HTML exporters
    └── cli.py                     # Typer CLI: ingest, train, optimize, backtest, export-viz

## 2. Data Schema & Preprocessing (Statcast 2023–2026)
- **Source:** MLB Statcast pitch-level data (`pybaseball.statcast`, queried in 7–14 day chunks and cached to `data/raw/statcast_{year}.parquet` for idempotency).
- **Filter:** Regular season (`game_type == "R"`), valid `pitch_type` (drop `PO`, `IN`, `EP`, `CS`, `None`), non-null `release_speed`, `pfx_x`, `pfx_z`, `plate_x`, `plate_z`, `delta_run_exp`.
- **Orthogonal Handedness Normalization:**
  For `p_throws == "L"`, multiply `pfx_x`, `release_pos_x`, and `plate_x` by `-1` so `+x` is uniformly arm-side/glove-side consistent across all pitchers.
- **Game State s:** `(balls, strikes, same_hand, n_thruorder_pitcher)`.
- **Exogenous Pitcher Archetypes (2 x 2 x 2 = 8 non-circular cells):**
  1. `role`: Starter (majority of appearances start in inning 1, or >= 50% games started) vs. Reliever.
  2. `velo_tier`: Power (mean primary fastball >= 95.0 mph) vs. Finesse (< 95.0 mph).
  3. `slot_tier`: High Slot vs. Mid/Low Slot (median split on Statcast `arm_angle`, with fallback to `atan2(release_pos_z, abs(release_pos_x))` if `arm_angle` is missing).

## 3. Hierarchical Conditional Outcome Models
For every pitch p in state s, decompose outcomes via conditional probabilities:
1. P(swing | p, s) — all pitches
2. P(called_strike | take, p, s) — taken pitches only
3. P(whiff | swing, p, s) — swung pitches only
4. P(bip | contact, p, s) — non-whiff swings (ball-in-play vs. foul)
5. E[delta_RE_bip | bip, p, s] — regression on `delta_run_exp` (plus conditional P(GB | bip), P(PU | bip), P(HardHit | bip) for the functional role vector).

Combine via Law of Total Expectation into predicted pitch run value v_k(s) = E[delta_RE | pitch k, s] (negative = better for pitcher).
- **Dual Feature Views:** Train both a **Shape-Only ("Stuff")** model (velocity, `pfx_x_arm`, `pfx_z`, spin, extension, release coords, `arm_angle`, handedness) and a **Full Context** model (adding `plate_x_arm`, `plate_z`, count, TTO) to separate physical stuff from deployment/location.
- **Calibration:** Apply Isotonic / Platt calibration on 2025 validation split; report Log-Loss, Brier Score, and ECE for Tier 0, Tier 1, and Tier 2 on 2026 test set.

## 4. Functional Role Vector & Similarity Matrix S
Each pitch type k in a pitcher's repertoire gets a standardized functional role vector r_k in R^6 averaged over standardized states:
`[P(called_strike | take), P(chase), P(whiff | swing), P(GB | bip), P(PU | bip), 1 - P(HardHit | bip)]`.
Construct the positive semidefinite (PSD) pitch-similarity Gram matrix S in R^(K x K) via an RBF kernel on standardized role + physical vectors:
S_ij = exp(-||z_i - z_j||_2^2 / (2 * sigma^2)), with S >= 0 (PSD).

## 5. Strictly Convex Simplex Optimization (MATH 164 Core)
For a pitcher with K pitches (minimum 25 pitches thrown in-season) in state s and TTO level t in {1, 2, 3}:
min_{w in Delta^{K-1}} f(w) = v(s)^T w + (lambda(t) / 2) * w^T S w - tau(t) * H(w)
where Delta^{K-1} = {w in R^K : w_k >= 0, sum_k w_k = 1}, H(w) = -sum_k w_k log(w_k), and lambda(t), tau(t) > 0 increase with TTO t.

### Solver Requirements
1. **Euclidean Simplex Projection (`simplex.py`):** Duchi et al. (2008) exact O(K log K) projection onto Delta^{K-1}.
2. **Projected Gradient Descent (`solvers.py`):** Exact gradient grad f(w) = v + lambda S w + tau (1 + log w), step size via spectral bound or Armijo backtracking, logging objective gap f(w^(t)) - f(w^*).
3. **Mirror Descent / Exponentiated Gradient (`solvers.py`):** KL-Bregman multiplicative weight updates w_k^(t+1) proportional to w_k^(t) exp(-eta * grad_k f(w^(t))).
4. **KKT Verification:** Check primal feasibility, dual non-negativity, and stationarity residual ||grad f(w^*) + nu * 1 - mu||_inf < 1e-7 against `scipy.optimize` (`SLSQP`).
5. **Regularization Calibration:** Select (lambda(t), tau(t)) strictly on the **2025 validation set** by minimizing out-of-sample pitcher run-prevention error; freeze before touching 2026.

## 6. Out-of-Sample Empirical Validation (2026 Test Set)
For every qualified 2026 pitcher (>= 500 pitches for starters, >= 250 for relievers):
- Compute **Usage Optimality Gap**: D_KL(w_obs || w^*) and L1 TV distance 0.5 * ||w_obs - w^*||_1, aggregated across game states.
- Run out-of-sample regressions of 2026 pitcher `RV/100` and `xwOBA` on `Stuff_proxy + Usage_Optimality_Gap + Archetype` (with interaction term for Finesse vs. Power pitchers) with bootstrap 95% confidence intervals.
- Generate case studies (Sonny Gray, Logan Webb, Shota Imanaga, plus a Power Reliever) comparing observed vs. optimal usage by count/platoon.
