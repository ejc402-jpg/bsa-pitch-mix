# Pitch Role Optimization (`bsa-pitch-mix`)

[![CI](https://github.com/ejc402-jpg/bsa-pitch-mix/actions/workflows/ci.yml/badge.svg)](https://github.com/ejc402-jpg/bsa-pitch-mix/actions/workflows/ci.yml)

**Applied Mathematics & Machine Learning research library quantifying MLB pitch-mix optimization across 2.85M Statcast pitches (2023–2026).**

This library combines calibrated hierarchical pitch-outcome probability trees, functional pitch-role Gram matrices, and **from-scratch pure-NumPy strictly convex simplex solvers** (Duchi $O(K \log K)$ projection, Projected Gradient Descent, and KL-Bregman Mirror Descent) to compute state-conditioned optimal pitch mixes $\mathbf{w}^*_p(s) \in \Delta^{K-1}$ and backtest them strictly out-of-sample on the 2026 MLB regular season.

---

## Executive Summary & Key Findings

1. **Calibrated Hierarchical Run-Value Modeling (2026 OOS, $N = 712{,}821$ pitches):** Decomposing each pitch via the Law of Total Expectation across 5 terminal leaves (`called_strike`, `ball`, `whiff`, `foul`, `bip`) with 2025 isotonic probability calibration cuts Tier 2 Full-Context Log-Loss from `0.6192` (empirical prior) to **`0.4192`**, Brier Score from `0.2160` to **`0.1396`**, and Expected Calibration Error (ECE) by **55.3%** (`0.0149 → 0.0066`).
2. **Exact Convex Simplex Optimization (`MATH 164` / `MATH 151A`):** Both custom pure-NumPy **PGD** (fixed spectral & Barzilai–Borwein Armijo backtracking) and **Mirror Descent** (KL-Bregman Exponentiated Gradient with tightened simplex-tangent relative smoothness step) match the SciPy `SLSQP` oracle to `< 1e-7` and achieve max KKT stationarity residual **`9.99e-10`** across all 585 qualified 2026 MLB pitchers.
3. **Regularization Ablation:** On 2026 OOS, combining pitch-role similarity ($\mathbf{S}$) with entropic unpredictability ($H(\mathbf{w})$) calibrated via 2025 inverse convex optimization cuts mean KL divergence from observed MLB usage from **`24.48`** (unregularized LP) and **`18.89`** (similarity-only) to **`0.4375`** (beating entropy-only `0.4777`).
4. **Honest Empirical Result (2026 OOS Backtest, $N = 585$ pitchers, $B = 2{,}000$ bootstrap resamples):** Controlling for exogenous archetypes, **Shape-Only Stuff** ($\hat{\beta} = +0.867$, $p = 0.001$) and **High Arm Slot** ($\hat{\beta} = -0.184$, $p = 0.009$) strongly predict 2026 run prevention (`RV/100` and `xwOBA`), whereas static state-marginal `optimality_gap_kl` yields a **statistically null effect** ($\hat{\beta} = -0.227$, 95% CI `[-0.554, +0.134]`, $p = 0.183$; arsenal-size controlled $p = 0.451$; `xwOBA` $p = 0.854$). See [Limitations & Research Discussion](#limitations--research-discussion) for why pitch sequencing, command variance, and rare-pitch selection bias dominate static usage divergence.

---

## UCLA Coursework Alignment

| Course | Mathematical Concept | Implementation in `bsa-pitch-mix` |
| :--- | :--- | :--- |
| **MATH 164** (Optimization) | KKT optimality conditions, strong & relative convexity, Projected Gradient Descent, Mirror Descent (Exponentiated Gradient) | [solvers.py](src/bsa_pitch_mix/optimization/solvers.py), [simplex.py](src/bsa_pitch_mix/optimization/simplex.py) |
| **MATH 151A/B** (Numerical Methods) | Spectral Lipschitz bounds, Barzilai–Borwein + Armijo backtracking line search, `< 1e-8` numerical verification vs. `SLSQP` oracle | [solvers.py](src/bsa_pitch_mix/optimization/solvers.py), [oracle.py](src/bsa_pitch_mix/optimization/oracle.py) |
| **MATH 115A** (Linear Algebra) | Orthogonal LHP/RHP sign reflection (`pfx_x_arm`, `release_pos_x_arm`, `plate_x_arm`), symmetric PSD RBF Gram matrix $\mathbf{S}$, `eigvalsh` spectrum checks | [preprocess.py](src/bsa_pitch_mix/data/preprocess.py), [roles.py](src/bsa_pitch_mix/models/roles.py) |
| **MATH 142** (Mathematical Modeling) | Exogenous non-circular pitcher archetypes, TTO familiarity scaling $\lambda(t), \tau(t)$, inverse convex optimization calibration | [preprocess.py](src/bsa_pitch_mix/data/preprocess.py), [backtest.py](src/bsa_pitch_mix/evaluation/backtest.py) |
| **MATH 170A** (Probability) | Law of Total Expectation outcome-tree factorization, Brier/Log-Loss/ECE calibration, Shannon entropy $H(\mathbf{w})$, KL divergence $D_{\text{KL}}(\mathbf{w}_{\text{obs}} \| \mathbf{w}^*)$ | [baselines.py](src/bsa_pitch_mix/models/baselines.py), [simplex.py](src/bsa_pitch_mix/optimization/simplex.py) |
| **COM SCI 180 / 35L** (Algorithms & SWE) | Duchi et al. (2008) exact $O(K \log K)$ simplex projection, low-memory columnar Parquet streaming, strict typing (`mypy`), CI (`ruff` + `pytest`) | [simplex.py](src/bsa_pitch_mix/optimization/simplex.py), [cli.py](src/bsa_pitch_mix/cli.py), [.github/workflows/ci.yml](.github/workflows/ci.yml) |

---

## Mathematical Formulation

### 1. Hierarchical Law of Total Expectation
For pitch $p$ thrown in game state $s = (\text{balls}, \text{strikes}, \text{same\_hand}, \text{tto})$, we factorize pitch outcomes into five mutually exclusive, collectively exhaustive terminal leaves via calibrated conditional models:

$$\mathbb{E}[\Delta\text{RE} \mid p, s] = (1 - P_{\text{sw}}) \Big[ P_{\text{cs}|\text{tk}} \, r_{\text{cs}}(c) + (1 - P_{\text{cs}|\text{tk}}) \, r_{\text{ball}}(c) \Big] + P_{\text{sw}} \Big[ P_{\text{wh}|\text{sw}} \, r_{\text{wh}}(c) + (1 - P_{\text{wh}|\text{sw}})\big((1 - P_{\text{bip}|\text{ct}}) \, r_{\text{foul}}(c) + P_{\text{bip}|\text{ct}} \, \mathbb{E}[\Delta\text{RE}_{\text{bip}} \mid p, s]\big) \Big]$$

Two feature views are trained strictly on **2023–2024** ($N = 1{,}425{,}533$) and isotonic-calibrated on **2025** ($N = 708{,}333$):
- **Shape-Only ("Stuff"):** velocity, arm-normalized movement (`pfx_x_arm`, `pfx_z`), spin, extension, release coordinates, `arm_angle`, handedness.
- **Full Context:** adds location (`plate_x_arm`, `plate_z`), count, and Times Through the Order (`n_thruorder_pitcher`).

### 2. Functional Pitch-Role Vector & PSD Similarity Matrix $\mathbf{S}$
Each qualifying pitch type $k$ ($\ge 25$ pitches) receives a state-standardized 6D functional role vector from out-of-sample predictions:

$$\mathbf{r}_k = \Big[P(\text{CS} \mid \text{take}),\; P(\text{chase}),\; P(\text{whiff} \mid \text{swing}),\; P(\text{GB} \mid \text{BIP}),\; P(\text{PU} \mid \text{BIP}),\; 1 - P(\text{HardHit} \mid \text{BIP})\Big] \in [0, 1]^6$$

Concatenating z-scored role and arm-normalized physical vectors (fitted strictly on 2023–2024) yields the symmetric positive semidefinite RBF Gram matrix:

$$S_{ij} = \exp\!\left(-\frac{\|\mathbf{z}_i - \mathbf{z}_j\|_2^2}{2\sigma^2}\right), \qquad \lambda_{\min}(\mathbf{S}) \ge 0$$

### 3. Strictly Convex Simplex Program & TTO Scaling
For a qualified pitcher with $K_p \ge 2$ pitches in non-sparse state $s = (\text{count\_bucket}, \text{same\_hand}, t)$ with $t \in \{1, 2, 3\}$:

$$\min_{\mathbf{w} \in \Delta^{K_p - 1}} f(\mathbf{w}) = \mathbf{v}_p(s)^\top \mathbf{w} + \frac{\lambda(t)}{2}\mathbf{w}^\top \mathbf{S}_p \mathbf{w} - \tau(t) H(\mathbf{w}), \qquad H(\mathbf{w}) = -\sum_{k=1}^{K_p} w_k \log w_k$$

with TTO familiarity scaling $\lambda(t) = \lambda_0(1 + \gamma_{\text{tto}}(t - 1))$ and $\tau(t) = \tau_0(1 + \gamma_{\text{tto}}(t - 1))$. Because $\nabla^2 f(\mathbf{w}) = \lambda \mathbf{S}_p + \tau \operatorname{diag}(1/w_k) \succeq \tau \mathbf{I}$, $f$ is strictly convex with a unique interior minimizer $\mathbf{w}^*$. On the simplex tangent space ($\mathbf{1}^\top \mathbf{d} = 0$), $f$ is globally $L_{\text{rel}}$-smooth relative to negative entropy with $L_{\text{rel}} = \frac{\lambda}{2}(\max S - \min S) + \tau$, yielding monotone global linear convergence for Mirror Descent (`max KKT = 9.99e-10`).

### 4. 2025 Inverse Convex Optimization Calibration (Zero 2026 Leakage)
Using the runs-per-pitch physical grid ($\lambda_0 \in \{0.002, \dots, 0.04\}$, $\tau_0 \in \{0.001, \dots, 0.025\}$, $\gamma_{\text{tto}} \in \{0, 0.25, 0.5\}$, matching the 2025 median state value spread $\Delta v = 0.0378$ runs/pitch), hyperparameters are selected strictly on **2025 validation** ($N = 578$ qualified pitchers) by minimizing mean state-weighted $D_{\text{KL}}(\mathbf{w}_{\text{obs}} \| \mathbf{w}^*)$ among top-quartile run-preventing pitchers ($\text{RV/100} \le -0.677$, $n = 145$) subject to a non-degeneracy normalized entropy band $[0.55, 0.90]$:

- **Frozen 2025 parameters:** $\lambda_0^* = 0.02$, $\tau_0^* = 0.025$, $\gamma_{\text{tto}}^* = 0.25$ (`Top-Q KL = 0.4093`, `Norm. Entropy = 0.898`, `Max KKT = 9.97e-10`).

---

## 2026 Out-of-Sample Results

### 3-Tier Hierarchical Model Ladder (2026 OOS, $N = 712{,}821$ Pitches)

| Model | Tier | Feature View | Log-Loss ↓ | Brier ↓ | Uncal. ECE | Isotonic ECE ↓ | RV RMSE ↓ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Empirical `(count, pitch)` Prior | 0 | `count_pitch_prior` | 0.6192 | 0.2160 | — | 0.0039 | 0.2210 |
| Regularized Linear (Shape) | 1 | `shape_only` | 0.6422 | 0.2260 | 0.0068 | 0.0030 | 0.2216 |
| Regularized Linear (Full) | 1 | `full_context` | 0.6118 | 0.2126 | 0.0382 | 0.0059 | 0.2218 |
| Calibrated XGBoost (Shape) | 2 | `shape_only` | 0.6394 | 0.2248 | 0.0057 | 0.0031 | 0.2215 |
| **Calibrated XGBoost (Full)** | **2** | **`full_context`** | **0.4192** | **0.1396** | 0.0149 | **0.0066** | **0.2170** |

![Model Calibration](artifacts/figures/01_model_calibration.png)

### 4-Way Regularization Ablation (2026 OOS, $N = 585$ Qualified Pitchers)

| Ablation Arm | $(\lambda_0, \tau_0, \gamma_{\text{tto}})$ | Mean Norm. Entropy | Mean Max $w^*$ | Mean KL Gap ↓ | Mean L1 Gap ↓ | Max KKT Res |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unregularized LP | $(0,\; 0,\; 0)$ | 0.000 | 1.000 | 24.4799 | 0.7418 | `0.00e+00` |
| Similarity-Only | $(0.02,\; 0,\; 0.25)$ | 0.238 | 0.837 | 18.8920 | 0.6441 | `9.97e-10` |
| Entropy-Only | $(0,\; 0.025,\; 0.25)$ | 0.874 | 0.440 | 0.4777 | 0.3658 | `2.08e-17` |
| **Full Pitch-Role Optimizer** | **$(0.02,\; 0.025,\; 0.25)$** | **0.895** | **0.420** | **0.4375** | **0.3532** | **`9.99e-10`** |

![Solver Convergence and Ablation](artifacts/figures/02_solver_convergence.png)

### Handedness-Normalized Movement & 6D Functional Pitch Roles

![Archetype Roles](artifacts/figures/03_archetype_roles.png)

### 2026 Out-of-Sample Bootstrap Regressions ($N = 585$, $B = 2{,}000$ Resamples)

Negative `RV/100` and lower `xwOBA` represent better pitcher run prevention.

| Model Specification | Term | Estimate $\hat{\beta}$ | 95% Bootstrap CI | Bootstrap $p$ |
| :--- | :--- | :---: | :---: | :---: |
| **RV/100 Base** ($R^2 = 0.120$) | `stuff_proxy` | **+0.8674** | `[+0.6392, +1.1186]` | **0.001** |
| | `is_high_slot` | **−0.1844** | `[−0.3276, −0.0391]` | **0.009** |
| | `is_finesse` | **+0.1766** | `[+0.0164, +0.3292]` | **0.033** |
| | `is_starter` | **−0.1443** | `[−0.2927, −0.0072]` | **0.041** |
| | `optimality_gap_kl` | −0.2273 | `[−0.5543, +0.1339]` | 0.183 |
| **RV/100 Interaction** ($R^2 = 0.121$) | `optimality_gap_kl × is_finesse` | −0.3227 | `[−1.0249, +0.3606]` | 0.379 |
| **RV/100 Controlled-K** ($R^2 = 0.122$) | `optimality_gap_kl` | −0.1441 | `[−0.4803, +0.2160]` | 0.451 |
| | `n_pitch_types` ($K$) | −0.0475 | `[−0.1304, +0.0320]` | 0.255 |
| **xwOBA Base** ($R^2 = 0.161$) | `stuff_proxy` | **+0.0365** | `[+0.0284, +0.0452]` | **0.001** |
| | `is_high_slot` | **−0.0086** | `[−0.0142, −0.0035]` | **0.002** |
| | `is_finesse` | **+0.0083** | `[+0.0029, +0.0141]` | **0.007** |
| | `optimality_gap_kl` | −0.0012 | `[−0.0139, +0.0110]` | 0.854 |

![2026 OOS Backtest](artifacts/figures/04_backtest_optimality_gap.png)

### 2026 Pitcher Case Studies

| Pitcher | Archetype | Pitches | RV/100 | xwOBA | Stuff Proxy | KL Gap | L1 Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sonny Gray** | Starter \| Finesse \| High Slot | 2,472 | −0.610 | 0.303 | +0.160 | 0.438 | 0.321 |
| **Logan Webb** | Starter \| Finesse \| Mid/Low Slot | 2,488 | −0.619 | 0.311 | −0.157 | 0.249 | 0.274 |
| **Shota Imanaga** | Starter \| Finesse \| Mid/Low Slot | 2,810 | −0.492 | 0.301 | −0.010 | 0.437 | 0.381 |
| **Josh Hader** *(Top Power RP)* | Reliever \| Power \| Mid/Low Slot | 676 | −3.000 | 0.215 | −1.389 | 0.040 | 0.118 |

![2026 Case Studies](artifacts/figures/05_case_studies.png)

---

## Limitations & Research Discussion

Our honest out-of-sample null result on static `optimality_gap_kl` ($p = 0.183$ on `RV/100`, $p = 0.854$ on `xwOBA`) highlights three concrete structural limitations of state-marginal pitch-mix optimization that guide future work:

1. **Command Variance & Execution Error:** Counterfactual pitch values $\mathbf{v}_p(s)$ are evaluated at each pitch type's mean location (`plate_x_arm`, `plate_z`). Pitchers with high command variance (e.g., hanging a curveball or yanking a changeup) incur asymmetric downside risk not captured by mean-location expectation.
2. **Sequencing, Tunneling & Non-i.i.d. Transitions:** Real at-bats are sequential Markov games—elevated 4-seam fastballs set up sweepers and splitters via release-point tunneling (`Sonny Gray`, `Shota Imanaga`). A static per-state simplex objective ignores pitch-to-pitch transition synergy $P(\text{whiff} \mid p_t, p_{t-1})$.
3. **Rare-Pitch Selection Bias:** Low-volume tertiary pitches (e.g., Sonny Gray's 5.7% changeup or Shota Imanaga's 1.9% slider) are deployed selectively in favorable platoon/hitter matchups, which can make their counterfactual $\mathbb{E}[\Delta\text{RE}]$ appear more attractive than it would remain if usage scaled from 5% to 20%+.

---

## Quickstart & Reproducible CLI

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.14 locked via `uv.lock`).

```bash
# 1. Install locked environment
uv sync --locked

# 2. Download 2023–2026 Statcast pitch-level data (chunked & idempotent)
uv run bsa-pitch-mix ingest

# 3. Low-memory streaming preprocessing (column pruning, LHP reflection, archetypes)
uv run bsa-pitch-mix preprocess

# 4. Train Tier 0/1/2 ladder (2023–2024), calibrate (2025), evaluate (2026), persist models
uv run bsa-pitch-mix train

# 5. Calibrate (lambda0, tau0, gamma_tto) via 2025 inverse convex optimization
uv run bsa-pitch-mix optimize

# 6. Run frozen 2026 OOS backtest, bootstrap CIs, 4-way ablation, and case studies
uv run bsa-pitch-mix backtest

# 7. Export all 5 dual static PNG + interactive Plotly JSON/HTML figures
uv run bsa-pitch-mix export-viz
```

### Verification Suite
```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

---

## Repository Structure

```text
bsa-pitch-mix/
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff, mypy, pytest)
├── docs/SPEC.md                    # Full mathematical & engineering specification
├── artifacts/
│   ├── figures/                    # 5 dual-output figures (.png, .plotly.json, .html)
│   ├── metrics/                    # 2025 calibration, 2026 backtest, ablation, case studies
│   └── models/                     # Gitignored joblib Tier 2 models & 2023–2024 standardizer
├── src/bsa_pitch_mix/
│   ├── config.py                   # Paths, chronological splits, schemas, physical grids
│   ├── cli.py                      # Typer CLI (ingest, preprocess, train, optimize, backtest, export-viz)
│   ├── data/
│   │   ├── ingest.py               # Chunked Statcast pull & schema-checked Parquet reader
│   │   └── preprocess.py           # Low-memory streaming splits, LHP sign flip, 8 exogenous archetypes
│   ├── models/
│   │   ├── baselines.py            # Tier 0 prior, Tier 1 Logistic/Ridge, LTE, calibration, ECE
│   │   ├── hierarchy.py            # Tier 2 calibrated XGBoost hierarchy & joblib persistence
│   │   └── roles.py                # 6D functional pitch-role vectors & PSD RBF Gram matrix S
│   ├── optimization/
│   │   ├── simplex.py              # Pure-NumPy Duchi O(K log K) projection & KL-Bregman step
│   │   ├── solvers.py              # Pure-NumPy PGD (Armijo/spectral), Mirror Descent, KKT verifier
│   │   └── oracle.py               # SciPy SLSQP reference oracle (unit testing & verification only)
│   ├── evaluation/
│   │   ├── backtest.py             # Counterfactual engine, 2025 inverse optimization, 2026 OOS & ablation
│   │   └── case_studies.py         # Sonny Gray, Logan Webb, Shota Imanaga, Top Power Reliever
│   └── viz/
│       └── plots.py                # Dual 300-DPI PNG + interactive Plotly JSON/HTML exporters
└── tests/                          # Unit tests (preprocess, models, optimization, evaluation, viz)
```

---

## Attribution

Initial problem formulation and baseball domain brainstorming originated with **Bruin Sports Analytics (UCLA)**; the entire mathematical framework, data pipeline, hierarchical modeling stack, pure-NumPy convex optimization library, out-of-sample validation engine, and visualization suite in this repository were designed and built independently from scratch by Eric Cheng.
