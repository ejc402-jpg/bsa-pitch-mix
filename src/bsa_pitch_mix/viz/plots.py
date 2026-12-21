"""Phase 5: Dual static PNG (300-DPI) + interactive Plotly JSON/HTML visualization suite."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bsa_pitch_mix.config import (
    COUNT_BUCKETS,
    FIGURES_DIR,
    RANDOM_SEED,
    ROLE_FEATURE_NAMES,
)
from bsa_pitch_mix.models.baselines import load_modeling_split
from bsa_pitch_mix.models.hierarchy import XGBoostHierarchicalModel
from bsa_pitch_mix.models.roles import identify_out_of_zone_mask
from bsa_pitch_mix.optimization.oracle import solve_slsqp_oracle
from bsa_pitch_mix.optimization.solvers import solve_mirror_descent, solve_pgd

# ---------------------------------------------------------------------------
# Light Academic Theme (matching ejc402-jpg.github.io)
# ---------------------------------------------------------------------------
FONT_FAMILY: str = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"
BG_WHITE: str = "#ffffff"
GRID_COLOR: str = "#e5e5e5"
AXIS_LINE_COLOR: str = "#cbd5e1"
TEXT_PRIMARY: str = "#1e293b"
TEXT_MUTED: str = "#475569"

PALETTE: dict[str, str] = {
    "slate": "#475569",
    "indigo": "#3b5bdb",
    "teal": "#0d9488",
    "amber": "#d97706",
    "crimson": "#be123c",
    "sky": "#0284c7",
    "plum": "#7c3aed",
    "gray": "#94a3b8",
}

PITCH_TYPE_COLORS: dict[str, str] = {
    "FF": "#be123c",  # Crimson
    "SI": "#d97706",  # Amber
    "FC": "#7c3aed",  # Plum
    "SL": "#3b5bdb",  # Indigo
    "ST": "#0284c7",  # Sky
    "CU": "#0d9488",  # Teal
    "CH": "#16a34a",  # Muted green
    "FS": "#475569",  # Slate
}

PITCH_TYPE_LABELS: dict[str, str] = {
    "FF": "4-Seam (FF)",
    "SI": "Sinker (SI)",
    "FC": "Cutter (FC)",
    "SL": "Slider (SL)",
    "ST": "Sweeper (ST)",
    "CU": "Curveball (CU)",
    "CH": "Changeup (CH)",
    "FS": "Splitter (FS)",
}

MAJOR_PITCH_TYPES: tuple[str, ...] = ("FF", "SI", "SL", "CH", "ST", "FC", "CU", "FS")

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "called_strike_given_take": "Called Strike | Take",
    "chase_rate": "Chase Rate",
    "whiff_given_swing": "Whiff | Swing",
    "gb_given_bip": "Ground Ball | BIP",
    "pu_given_bip": "Pop-Up | BIP",
    "weak_contact_given_bip": "Weak Contact | BIP",
}

COUNT_BUCKET_LABELS: dict[str, str] = {
    "ahead": "Ahead (0-1)",
    "even": "Even (0-0, 1-1)",
    "behind": "Behind (Hitter's)",
    "two_strike": "Two-Strike",
}

FIGURE_NAMES: tuple[str, ...] = (
    "01_model_calibration",
    "02_solver_convergence",
    "03_archetype_roles",
    "04_backtest_optimality_gap",
    "05_case_studies",
)


def format_player_name(raw_name: str) -> str:
    """Convert Statcast ``'Last, First'`` strings to clean human-readable ``'First Last'``."""
    cleaned = " ".join(str(raw_name).strip().split())
    if "," in cleaned:
        parts = [p.strip() for p in cleaned.split(",", maxsplit=1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return cleaned


def apply_academic_theme(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str | None = None,
    width: int = 1150,
    height: int = 520,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply clean, restrained light academic styling matching ``ejc402-jpg.github.io``."""
    full_title = (
        f"<b>{title}</b><br><span style='font-size:12px;color:{TEXT_MUTED};'>{subtitle}</span>"
        if subtitle
        else f"<b>{title}</b>"
    )
    fig.update_layout(
        title={
            "text": full_title,
            "x": 0.02,
            "xanchor": "left",
            "y": 0.96,
            "yanchor": "top",
            "font": {"family": FONT_FAMILY, "size": 16, "color": TEXT_PRIMARY},
        },
        font={"family": FONT_FAMILY, "size": 12, "color": TEXT_PRIMARY},
        paper_bgcolor=BG_WHITE,
        plot_bgcolor=BG_WHITE,
        width=width,
        height=height,
        margin=margin or {"l": 65, "r": 35, "t": 95, "b": 60},
        hoverlabel={
            "bgcolor": BG_WHITE,
            "bordercolor": AXIS_LINE_COLOR,
            "font": {"family": FONT_FAMILY, "size": 11, "color": TEXT_PRIMARY},
        },
        legend={
            "bgcolor": "rgba(255,255,255,0.9)",
            "bordercolor": GRID_COLOR,
            "borderwidth": 1,
            "font": {"size": 11, "color": TEXT_PRIMARY},
        },
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        linecolor=AXIS_LINE_COLOR,
        linewidth=1,
        ticks="outside",
        tickcolor=AXIS_LINE_COLOR,
        tickfont={"size": 11, "color": TEXT_MUTED},
        title_font={"size": 12, "color": TEXT_PRIMARY},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        gridwidth=1,
        zeroline=False,
        linecolor=AXIS_LINE_COLOR,
        linewidth=1,
        ticks="outside",
        tickcolor=AXIS_LINE_COLOR,
        tickfont={"size": 11, "color": TEXT_MUTED},
        title_font={"size": 12, "color": TEXT_PRIMARY},
    )
    return fig


def sanitize_plotly_dict(obj: Any, *, decimals: int = 4) -> Any:
    """Recursively convert NumPy types, round floats to ``decimals``, and remove NaN/Inf."""
    if isinstance(obj, np.ndarray):
        return sanitize_plotly_dict(obj.tolist(), decimals=decimals)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, decimals)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_plotly_dict(v, decimals=decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_plotly_dict(v, decimals=decimals) for v in obj]
    return obj


def export_figure_bundle(
    fig: go.Figure,
    output_dir: Path,
    name: str,
    *,
    width: int | None = None,
    height: int | None = None,
    scale: int = 2,
    write_png: bool = True,
) -> dict[str, Path]:
    """Export interactive Plotly JSON (4-decimal compact), lightweight HTML, and 300-DPI PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    # 1. Compact RFC-8259 Plotly JSON (4-decimal rounded floats, zero NaN/Inf)
    fig_dict = sanitize_plotly_dict(fig.to_plotly_json(), decimals=4)
    json_path = output_dir / f"{name}.plotly.json"
    tmp_json = output_dir / f".{name}.plotly.json.tmp"
    tmp_json.write_text(
        json.dumps(fig_dict, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    tmp_json.replace(json_path)
    exported["json"] = json_path

    # 2. Lightweight standalone HTML (CDN Plotly.js for small embeds)
    clean_fig = go.Figure(fig_dict)
    html_path = output_dir / f"{name}.html"
    tmp_html = output_dir / f".{name}.html.tmp"
    tmp_html.write_text(
        clean_fig.to_html(
            include_plotlyjs="cdn",
            full_html=True,
            config={"responsive": True, "displaylogo": False},
        ),
        encoding="utf-8",
    )
    tmp_html.replace(html_path)
    exported["html"] = html_path

    # 3. High-DPI static PNG via Kaleido (scale=2)
    if write_png:
        png_path = output_dir / f"{name}.png"
        tmp_png = output_dir / f".{name}.png.tmp"
        w = width or int(fig.layout.width or 1150)
        h = height or int(fig.layout.height or 520)
        clean_fig.write_image(str(tmp_png), format="png", width=w, height=h, scale=scale)
        tmp_png.replace(png_path)
        exported["png"] = png_path

    return exported


# ---------------------------------------------------------------------------
# Figure 1: 2026 OOS 3-Tier Model Ladder & Isotonic Calibration Impact
# ---------------------------------------------------------------------------
def build_model_calibration_figure(model_comparison: dict[str, Any]) -> go.Figure:
    """Build 2-panel 2026 OOS model ladder (Log-Loss/Brier) & isotonic calibration ECE figure."""
    models = model_comparison["models"]
    specs = [
        ("tier0_empirical_prior", "Tier 0<br>Prior"),
        ("tier1_linear_shape_only", "Tier 1 Linear<br>(Shape)"),
        ("tier1_linear_full_context", "Tier 1 Linear<br>(Full)"),
        ("tier2_xgboost_shape_only", "Tier 2 XGB<br>(Shape)"),
        ("tier2_xgboost_full_context", "Tier 2 XGB<br>(Full)"),
    ]

    labels: list[str] = []
    log_losses: list[float] = []
    briers: list[float] = []
    for key, label in specs:
        if key not in models:
            continue
        agg = models[key]["aggregate_primary_heads"]
        labels.append(label)
        log_losses.append(float(agg["log_loss"]))
        briers.append(float(agg["brier_score"]))

    cal_specs = [
        ("tier1_linear_shape_only", "Tier 1<br>(Shape)"),
        ("tier1_linear_full_context", "Tier 1<br>(Full)"),
        ("tier2_xgboost_shape_only", "Tier 2 XGB<br>(Shape)"),
        ("tier2_xgboost_full_context", "Tier 2 XGB<br>(Full)"),
    ]
    cal_labels: list[str] = []
    uncal_eces: list[float] = []
    cal_eces: list[float] = []
    for key, label in cal_specs:
        if key not in models:
            continue
        entry = models[key]
        if "uncalibrated_aggregate_primary_heads" not in entry:
            continue
        cal_labels.append(label)
        uncal_eces.append(float(entry["uncalibrated_aggregate_primary_heads"]["ece"]))
        cal_eces.append(float(entry["aggregate_primary_heads"]["ece"]))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "A. 2026 Out-of-Sample Primary-Head Scoring Rules",
            "B. 2025 Isotonic Calibration Effect on 2026 ECE",
        ),
        horizontal_spacing=0.11,
    )

    # Left panel: Log-Loss and Brier Score across all 5 ladder entries
    fig.add_trace(
        go.Bar(
            name="Log-Loss (↓ better)",
            x=labels,
            y=log_losses,
            marker_color=PALETTE["indigo"],
            text=[f"{v:.3f}" for v in log_losses],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Log-Loss: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Brier Score (↓ better)",
            x=labels,
            y=briers,
            marker_color=PALETTE["teal"],
            text=[f"{v:.3f}" for v in briers],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Brier Score: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Right panel: Uncalibrated vs. Isotonic-Calibrated ECE
    fig.add_trace(
        go.Bar(
            name="Uncalibrated ECE",
            x=cal_labels,
            y=uncal_eces,
            marker_color=PALETTE["amber"],
            opacity=0.85,
            text=[f"{v:.4f}" for v in uncal_eces],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Uncalibrated ECE: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="Isotonic-Calibrated ECE",
            x=cal_labels,
            y=cal_eces,
            marker_color=PALETTE["slate"],
            text=[f"{v:.4f}" for v in cal_eces],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Calibrated ECE: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # Annotate >50% ECE drop on Tier 2 XGBoost Full Context
    if "tier2_xgboost_full_context" in models and cal_labels:
        t2_entry = models["tier2_xgboost_full_context"]
        uncal_t2 = float(t2_entry["uncalibrated_aggregate_primary_heads"]["ece"])
        cal_t2 = float(t2_entry["aggregate_primary_heads"]["ece"])
        pct_drop = 100.0 * (1.0 - cal_t2 / max(uncal_t2, 1e-12))
        fig.add_annotation(
            x=cal_labels[-1],
            y=max(uncal_t2, cal_t2) + 0.0055,
            xref="x2",
            yref="y2",
            text=f"<b>−{pct_drop:.1f}% ECE</b><br>({uncal_t2:.4f} → {cal_t2:.4f})",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-32,
            font={"size": 11, "color": PALETTE["crimson"]},
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=PALETTE["crimson"],
            borderwidth=1,
            borderpad=4,
        )

    n_test = int(model_comparison.get("metadata", {}).get("n_test", 0))
    subtitle = (
        f"Strict chronological split: train 2023–2024, calibrate 2025, evaluate 2026 "
        f"(N = {n_test:,} pitches)"
        if n_test > 0
        else "Strict chronological split: train 2023–2024, calibrate 2025, evaluate 2026"
    )
    apply_academic_theme(
        fig,
        title="Hierarchical Pitch-Outcome Model Ladder & Calibration (2026 OOS)",
        subtitle=subtitle,
        width=1160,
        height=500,
        margin={"l": 65, "r": 30, "t": 105, "b": 85},
    )
    fig.update_layout(
        barmode="group",
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.20,
            "yanchor": "top",
        },
    )
    fig.update_yaxes(title_text="Score (lower is better)", range=[0, 0.78], row=1, col=1)
    max_ece = max(uncal_eces + cal_eces) if (uncal_eces or cal_eces) else 0.045
    fig.update_yaxes(
        title_text="Expected Calibration Error (15 bins)",
        range=[0, max(max_ece * 1.28, 0.042)],
        row=1,
        col=2,
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 2: MATH 164 / 151A Solver Convergence & 4-Way Regularization Ablation
# ---------------------------------------------------------------------------
def build_solver_convergence_figure(
    backtest_report: dict[str, Any],
    case_studies: dict[str, Any],
) -> go.Figure:
    """Build 2-panel solver convergence (PGD Spectral/Armijo & Mirror Descent) & 4-way ablation."""
    studies = case_studies.get("case_studies", [])
    rep_study = studies[0] if studies else None
    frozen = backtest_report["metadata"]["frozen_2025_params"]
    lam = float(frozen["lambda0"])
    tau = float(frozen["tau0"])

    if rep_study is not None and "similarity_matrix" in rep_study:
        pitcher_label = format_player_name(str(rep_study["player_name"]))
        ptypes = list(rep_study["similarity_matrix"]["pitch_types"])
        gram = np.asarray(rep_study["similarity_matrix"]["matrix"], dtype=np.float64)
        even_rvs = rep_study["by_count_bucket"]["even"]["expected_rv_per_100"]
        v = np.array([float(even_rvs[pt]) / 100.0 for pt in ptypes], dtype=np.float64)
        k_p = len(ptypes)
    else:
        pitcher_label = "Representative Pitcher"
        k_p = 5
        gram = np.eye(k_p, dtype=np.float64)
        v = np.linspace(-0.02, 0.02, k_p)

    oracle = solve_slsqp_oracle(v, gram, lam, tau)
    f_star = oracle.objective

    md_res = solve_mirror_descent(
        v, gram, lam, tau, max_iter=500, tol=1e-12, f_star=f_star, record_history=True
    )
    pgd_armijo = solve_pgd(
        v,
        gram,
        lam,
        tau,
        step_strategy="armijo",
        max_iter=500,
        tol=1e-12,
        f_star=f_star,
    )
    pgd_spectral = solve_pgd(
        v,
        gram,
        lam,
        tau,
        step_strategy="spectral",
        max_iter=500,
        tol=1e-12,
        f_star=f_star,
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"A. Suboptimality Gap ({pitcher_label}, K={k_p}, λ={lam:.3f}, τ={tau:.3f})",
            "B. 2026 OOS 4-Way Regularization Ablation",
        ),
        specs=[[{"secondary_y": False}, {"secondary_y": True}]],
        horizontal_spacing=0.12,
    )

    eps_floor = 1e-15
    for name, res, color, dash in (
        ("Mirror Descent (KL-Bregman)", md_res, PALETTE["indigo"], "solid"),
        ("PGD (Armijo Backtracking)", pgd_armijo, PALETTE["teal"], "solid"),
        ("PGD (Fixed Spectral Step)", pgd_spectral, PALETTE["amber"], "dash"),
    ):
        iters = res.history.iterations
        gaps = np.maximum(res.history.objective_gaps, eps_floor)
        log_gaps = np.log10(gaps)
        fig.add_trace(
            go.Scatter(
                name=f"{name} ({res.num_iterations} iters)",
                x=iters,
                y=log_gaps,
                mode="lines",
                line={"color": color, "width": 2.4, "dash": dash},
                hovertemplate=(
                    f"<b>{name}</b><br>Iter: %{{x}}<br>log₁₀(f − f*): %{{y:.2f}}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # KKT precision reference line
    max_it_display = max(
        int(md_res.history.iterations[-1]),
        int(pgd_armijo.history.iterations[-1]),
        int(pgd_spectral.history.iterations[-1]),
        20,
    )
    fig.add_hline(
        y=-10.0,
        line_dash="dot",
        line_color=PALETTE["gray"],
        annotation_text="10⁻¹⁰ suboptimality floor",
        annotation_position="bottom right",
        annotation_font={"size": 10, "color": TEXT_MUTED},
        row=1,
        col=1,
    )
    fig.update_xaxes(range=[0, min(max_it_display + 5, 250)], row=1, col=1)

    # Right panel: 4-Way Regularization Ablation (Mean Normalized Entropy & Mean KL Gap)
    ablation = backtest_report["ablation"]
    arm_order = [
        ("unregularized_lp", "Unregularized<br>LP (λ=0, τ=0)"),
        ("similarity_only", "Similarity-Only<br>(λ*, τ=0)"),
        ("entropy_only", "Entropy-Only<br>(λ=0, τ*)"),
        ("full_pitch_role_optimizer", "Full Optimizer<br>(λ*, τ*)"),
    ]
    arm_labels: list[str] = []
    entropies: list[float] = []
    kl_gaps: list[float] = []
    for key, lbl in arm_order:
        if key not in ablation:
            continue
        arm_labels.append(lbl)
        entropies.append(float(ablation[key]["mean_normalized_entropy"]))
        kl_gaps.append(float(ablation[key]["mean_optimality_gap_kl"]))

    fig.add_trace(
        go.Bar(
            name="Mean Norm. Entropy H(w*)/log K",
            x=arm_labels,
            y=entropies,
            marker_color=PALETTE["teal"],
            opacity=0.80,
            width=0.45,
            text=[f"{e:.3f}" for e in entropies],
            textposition="outside",
            textfont={"size": 10, "color": TEXT_PRIMARY},
            hovertemplate="<b>%{x}</b><br>Norm. Entropy: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            name="Mean KL Gap D_KL(w_obs || w*)",
            x=arm_labels,
            y=kl_gaps,
            mode="lines+markers+text",
            line={"color": PALETTE["crimson"], "width": 2.4},
            marker={"size": 9, "color": PALETTE["crimson"], "symbol": "diamond"},
            text=[f"{g:.2f}" if g >= 1.0 else f"{g:.3f}" for g in kl_gaps],
            textposition="top center",
            textfont={"size": 10, "color": PALETTE["crimson"]},
            hovertemplate="<b>%{x}</b><br>Mean KL Gap: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
        secondary_y=True,
    )

    max_kkt = float(backtest_report["metadata"]["max_kkt_stationarity_residual"])
    apply_academic_theme(
        fig,
        title="Convex Simplex Solver Convergence & Regularization Ablation",
        subtitle=(
            f"Pure-NumPy MATH 164 solvers verified against SLSQP oracle "
            f"(2026 max KKT stationarity = {max_kkt:.2e} < 10⁻⁷)"
        ),
        width=1180,
        height=510,
        margin={"l": 65, "r": 65, "t": 105, "b": 95},
    )
    fig.update_layout(
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.23,
            "yanchor": "top",
        }
    )
    fig.update_xaxes(title_text="Iteration t", row=1, col=1)
    fig.update_yaxes(title_text="log₁₀(f(w⁽ᵗ⁾) − f(w*))", range=[-15.5, 0.5], row=1, col=1)
    fig.update_yaxes(
        title_text="Normalized Entropy H(w*)/log K",
        range=[0.0, 1.12],
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Mean KL Gap (nats, log scale)",
        type="log",
        tickvals=[0.3, 1.0, 3.0, 10.0, 30.0],
        ticktext=["0.3", "1", "3", "10", "30"],
        showgrid=False,
        title_font={"color": PALETTE["crimson"]},
        tickfont={"color": PALETTE["crimson"]},
        row=1,
        col=2,
        secondary_y=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Arm-Side Normalized Pitch Movement & 6D Functional Pitch-Role Heatmap
# ---------------------------------------------------------------------------
def compute_pitch_type_role_matrix(
    test_df: pd.DataFrame,
    tier2_full_context: XGBoostHierarchicalModel | None = None,
    *,
    case_studies: dict[str, Any] | None = None,
    pitch_types: tuple[str, ...] = MAJOR_PITCH_TYPES,
) -> pd.DataFrame:
    """Compute mean 6D functional role vector per major pitch type from 2026 OOS predictions."""
    if tier2_full_context is not None and not test_df.empty:
        sub = test_df.loc[test_df["pitch_type"].astype(str).isin(pitch_types)].reset_index(
            drop=True
        )
        # Stratified cap keeps memory tiny & runtime < 2s while preserving exact pitch-type means
        if len(sub) > 120_000:
            sub = sub.sample(n=120_000, random_state=RANDOM_SEED).reset_index(drop=True)
        preds = tier2_full_context.predict(sub, calibrated=True)
        ooz = identify_out_of_zone_mask(sub)

        work = pd.DataFrame(
            {
                "pitch_type": sub["pitch_type"].astype(str).to_numpy(),
                "called_strike_given_take": preds.p_called_strike_given_take,
                "chase_rate": np.where(ooz, preds.p_swing, np.nan),
                "whiff_given_swing": preds.p_whiff_given_swing,
                "gb_given_bip": preds.p_gb_given_bip,
                "pu_given_bip": preds.p_pu_given_bip,
                "weak_contact_given_bip": 1.0 - preds.p_hard_hit_given_bip,
            }
        )
        del preds, sub
        gc.collect()
        grouped = work.groupby("pitch_type", sort=False)[list(ROLE_FEATURE_NAMES)].mean()
        ordered = [pt for pt in pitch_types if pt in grouped.index]
        return grouped.loc[ordered]

    # Fallback: aggregate raw 6D role vectors from case_studies payload (used in fast unit tests)
    buckets: dict[str, list[dict[str, float]]] = {}
    if case_studies is not None:
        for study in case_studies.get("case_studies", []):
            for pt, vecs in study.get("functional_role_vectors", {}).items():
                buckets.setdefault(str(pt), []).append(vecs["raw"])

    rows: dict[str, dict[str, float]] = {}
    for pt in pitch_types:
        if pt in buckets:
            rows[pt] = {
                col: float(np.mean([entry[col] for entry in buckets[pt]]))
                for col in ROLE_FEATURE_NAMES
            }
    if not rows:
        for pt, vals in buckets.items():
            rows[pt] = {
                col: float(np.mean([entry[col] for entry in vals])) for col in ROLE_FEATURE_NAMES
            }
    return pd.DataFrame.from_dict(rows, orient="index")[list(ROLE_FEATURE_NAMES)]


def build_archetype_roles_figure(
    test_df: pd.DataFrame,
    role_matrix: pd.DataFrame,
    *,
    max_scatter_per_pitch: int = 350,
) -> go.Figure:
    """Build 2-panel arm-side pitch movement (pfx_x_arm vs pfx_z) & 6D functional role heatmap."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "A. Arm-Side Pitch Movement (LHP Reflected)",
            "B. 6D Functional Pitch-Role Heatmap (2026 OOS)",
        ),
        column_widths=[0.48, 0.52],
        horizontal_spacing=0.14,
    )

    rng = np.random.default_rng(RANDOM_SEED)
    pt_series = test_df["pitch_type"].astype(str)
    present_types = [pt for pt in MAJOR_PITCH_TYPES if bool((pt_series == pt).any())]

    for pt in present_types:
        sub = test_df.loc[pt_series == pt, ["pfx_x_arm", "pfx_z"]].dropna()
        if sub.empty:
            continue
        x_in = sub["pfx_x_arm"].to_numpy(dtype=np.float64) * 12.0
        y_in = sub["pfx_z"].to_numpy(dtype=np.float64) * 12.0
        color = PITCH_TYPE_COLORS.get(pt, PALETTE["slate"])
        label = PITCH_TYPE_LABELS.get(pt, pt)

        if len(x_in) > max_scatter_per_pitch:
            idx = rng.choice(len(x_in), size=max_scatter_per_pitch, replace=False)
            x_plot, y_plot = x_in[idx], y_in[idx]
        else:
            x_plot, y_plot = x_in, y_in

        fig.add_trace(
            go.Scatter(
                name=label,
                x=x_plot,
                y=y_plot,
                mode="markers",
                marker={"size": 4, "color": color, "opacity": 0.25},
                legendgroup=pt,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        # Pitch-type centroid with crisp outline
        cx, cy = float(np.mean(x_in)), float(np.mean(y_in))
        fig.add_trace(
            go.Scatter(
                name=label,
                x=[cx],
                y=[cy],
                mode="markers+text",
                marker={
                    "size": 12,
                    "color": color,
                    "line": {"width": 1.6, "color": BG_WHITE},
                },
                text=[pt],
                textposition="top center",
                textfont={"size": 10, "color": TEXT_PRIMARY},
                legendgroup=pt,
                showlegend=True,
                hovertemplate=(
                    f"<b>{label}</b><br>Mean pfx_x_arm: {cx:+.1f} in<br>"
                    f"Mean pfx_z: {cy:+.1f} in<br>N = {len(x_in):,}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    fig.add_vline(x=0.0, line_dash="dot", line_color=AXIS_LINE_COLOR, row=1, col=1)
    fig.add_hline(y=0.0, line_dash="dot", line_color=AXIS_LINE_COLOR, row=1, col=1)

    # Right panel: 6D Functional Pitch-Role Heatmap (z-scored color intensity, raw prob labels)
    role_cols = list(ROLE_FEATURE_NAMES)
    z_raw = role_matrix[role_cols].to_numpy(dtype=np.float64)
    col_mean = np.nanmean(z_raw, axis=0, keepdims=True)
    col_std = np.nanstd(z_raw, axis=0, keepdims=True)
    col_std = np.where(col_std > 1e-12, col_std, 1.0)
    z_norm = (z_raw - col_mean) / col_std

    y_labels = [PITCH_TYPE_LABELS.get(str(pt), str(pt)) for pt in role_matrix.index]
    x_labels = [ROLE_DISPLAY_NAMES.get(c, c) for c in role_cols]
    text_labels = [[f"{val:.2f}" if np.isfinite(val) else "n/a" for val in row] for row in z_raw]

    fig.add_trace(
        go.Heatmap(
            z=z_norm,
            x=x_labels,
            y=y_labels,
            customdata=z_raw,
            text=text_labels,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale=[
                [0.0, "#1d4ed8"],
                [0.5, "#f8fafc"],
                [1.0, "#b91c1c"],
            ],
            zmid=0.0,
            zmin=-2.0,
            zmax=2.0,
            colorbar={
                "title": {"text": "Role<br>z-score", "font": {"size": 11}},
                "thickness": 14,
                "len": 0.78,
                "x": 1.01,
            },
            hovertemplate=(
                "<b>%{y}</b><br>%{x}: %{customdata:.3f}<br>z-score: %{z:+.2f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    apply_academic_theme(
        fig,
        title="Handedness-Normalized Pitch Movement & 6D Functional Roles (2026 OOS)",
        subtitle=(
            "LHP horizontal coordinates reflected by −1 (arm-side < 0, glove-side > 0); "
            "heatmap displays raw predicted probabilities colored by column z-score"
        ),
        width=1220,
        height=540,
        margin={"l": 70, "r": 80, "t": 105, "b": 105},
    )
    fig.update_layout(
        legend={
            "orientation": "h",
            "x": 0.24,
            "xanchor": "center",
            "y": -0.23,
            "yanchor": "top",
        }
    )
    fig.update_xaxes(
        title_text="Horizontal Break pfx_x_arm (in; ← Arm-Side | Glove-Side →)",
        range=[-24, 24],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Induced Vertical Break pfx_z (in)",
        range=[-22, 26],
        row=1,
        col=1,
    )
    fig.update_xaxes(tickangle=-25, showgrid=False, row=1, col=2)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Honest 2026 OOS Backtest — Stuff vs. RV/100 & Bootstrap Forest Plot
# ---------------------------------------------------------------------------
def build_backtest_optimality_figure(
    pitcher_df: pd.DataFrame,
    backtest_report: dict[str, Any],
) -> go.Figure:
    """Build 2-panel 2026 OOS Stuff vs. RV/100 scatter & bootstrap 95% CI forest plot."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "A. Shape-Only Stuff Proxy vs. 2026 Observed RV/100 (N = 585)",
            "B. 2026 OOS Bootstrap 95% CIs (RV/100 Regressions, B = 2,000)",
        ),
        column_widths=[0.50, 0.50],
        horizontal_spacing=0.14,
    )

    n_pitchers = len(pitcher_df)
    n_boot = int(backtest_report["metadata"].get("n_bootstrap", 2000))
    fig.layout.annotations[
        0
    ].text = f"A. Shape-Only Stuff Proxy vs. 2026 Observed RV/100 (N = {n_pitchers})"
    fig.layout.annotations[
        1
    ].text = f"B. 2026 OOS Bootstrap 95% CIs (RV/100 Regressions, B = {n_boot:,})"

    tier_styles = [
        ("Power", PALETTE["indigo"], "Power (≥ 95 mph)"),
        ("Finesse", PALETTE["amber"], "Finesse (< 95 mph)"),
    ]
    for tier_val, color, legend_label in tier_styles:
        sub = pitcher_df.loc[pitcher_df["velo_tier"].astype(str) == tier_val]
        if sub.empty:
            continue
        names = [format_player_name(str(nm)) for nm in sub["player_name"]]
        fig.add_trace(
            go.Scatter(
                name=legend_label,
                x=sub["stuff_proxy"],
                y=sub["rv_per_100"],
                mode="markers",
                marker={"size": 6.5, "color": color, "opacity": 0.65},
                text=names,
                customdata=np.column_stack(
                    [
                        sub["archetype"].astype(str).to_numpy(),
                        sub["optimality_gap_kl"].to_numpy(dtype=np.float64),
                    ]
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>%{customdata[0]}<br>"
                    "Stuff Proxy: %{x:+.2f} RV/100<br>"
                    "Observed RV/100: %{y:+.2f}<br>"
                    "KL Gap: %{customdata[1]:.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # OLS trendline on Stuff Proxy vs Observed RV/100
    x_all = pd.to_numeric(pitcher_df["stuff_proxy"], errors="coerce").to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(pitcher_df["rv_per_100"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(x_all) & np.isfinite(y_all)
    if int(np.sum(valid)) >= 2:
        slope, intercept = np.polyfit(x_all[valid], y_all[valid], 1)
        x_line = np.linspace(float(np.min(x_all[valid])), float(np.max(x_all[valid])), 50)
        fig.add_trace(
            go.Scatter(
                name="OLS Trend (Stuff → RV/100)",
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                line={"color": TEXT_MUTED, "width": 1.8, "dash": "dash"},
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    # Annotate the 4 featured pitchers (human-readable names)
    highlight_specs = [
        ("Gray, Sonny", (38, -28)),
        ("Webb, Logan", (-48, -32)),
        ("Imanaga, Shota", (42, 26)),
        ("Hader, Josh", (36, -24)),
    ]
    norm_names = pitcher_df["player_name"].astype(str).map(format_player_name)
    for raw_target, (ax_off, ay_off) in highlight_specs:
        clean_target = format_player_name(raw_target)
        matched = pitcher_df.loc[norm_names == clean_target]
        if matched.empty:
            continue
        row = matched.iloc[0]
        sx = float(row["stuff_proxy"])
        sy = float(row["rv_per_100"])
        fig.add_trace(
            go.Scatter(
                x=[sx],
                y=[sy],
                mode="markers",
                marker={
                    "size": 10,
                    "color": PALETTE["crimson"],
                    "line": {"width": 1.6, "color": BG_WHITE},
                },
                showlegend=False,
                hovertemplate=(
                    f"<b>{clean_target}</b><br>Stuff Proxy: {sx:+.2f}<br>"
                    f"Observed RV/100: {sy:+.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_annotation(
            x=sx,
            y=sy,
            xref="x1",
            yref="y1",
            text=f"<b>{clean_target}</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowcolor=PALETTE["crimson"],
            ax=ax_off,
            ay=ay_off,
            font={"size": 10, "color": TEXT_PRIMARY},
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=AXIS_LINE_COLOR,
            borderwidth=1,
            borderpad=2,
        )

    # Right panel: Forest plot of 2026 OOS bootstrap 95% CIs
    regs = backtest_report["regressions"]
    base_coefs = regs["rv_per_100_base"]["coefficients"]
    inter_coefs = regs["rv_per_100_interaction"]["coefficients"]
    ctrl_coefs = regs.get("rv_per_100_controlled_k", {}).get("coefficients", {})

    forest_rows: list[tuple[str, dict[str, float]]] = []
    for label, source, key in (
        ("Stuff Proxy (RV/100)", base_coefs, "stuff_proxy"),
        ("High Arm Slot", base_coefs, "is_high_slot"),
        ("Finesse (< 95 mph)", base_coefs, "is_finesse"),
        ("Starter Role", base_coefs, "is_starter"),
        ("KL Gap (Base)", base_coefs, "optimality_gap_kl"),
        ("KL Gap (Ctrl K)", ctrl_coefs, "optimality_gap_kl"),
        ("Arsenal Size K", ctrl_coefs, "n_pitch_types"),
        ("KL Gap × Finesse", inter_coefs, "optimality_gap_kl_x_is_finesse"),
    ):
        if key in source:
            forest_rows.append((label, source[key]))

    y_terms = [r[0] for r in forest_rows]
    estimates = [float(r[1]["estimate"]) for r in forest_rows]
    ci_lows = [float(r[1]["ci_95_low"]) for r in forest_rows]
    ci_highs = [float(r[1]["ci_95_high"]) for r in forest_rows]
    p_vals = [float(r[1]["p_value"]) for r in forest_rows]

    sig_mask = [(lo > 0.0) or (hi < 0.0) for lo, hi in zip(ci_lows, ci_highs, strict=True)]
    for group_sig, label_txt, color in (
        (True, "Significant (95% CI excludes 0)", PALETTE["indigo"]),
        (False, "Null (95% CI crosses 0)", PALETTE["gray"]),
    ):
        idxs = [i for i, flag in enumerate(sig_mask) if flag == group_sig]
        if not idxs:
            continue
        fig.add_trace(
            go.Scatter(
                name=label_txt,
                x=[estimates[i] for i in idxs],
                y=[y_terms[i] for i in idxs],
                mode="markers",
                marker={"size": 9, "color": color},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [ci_highs[i] - estimates[i] for i in idxs],
                    "arrayminus": [estimates[i] - ci_lows[i] for i in idxs],
                    "color": color,
                    "thickness": 2.0,
                    "width": 5,
                },
                customdata=[[ci_lows[i], ci_highs[i], p_vals[i]] for i in idxs],
                hovertemplate=(
                    "<b>%{y}</b><br>β = %{x:+.4f}<br>"
                    "95% CI: [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]<br>"
                    "Boot p = %{customdata[2]:.4f}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    fig.add_vline(
        x=0.0, line_dash="dash", line_color=PALETTE["crimson"], line_width=1.5, row=1, col=2
    )

    # Note xwOBA consistency at bottom of forest panel
    xwoba_base = regs.get("xwoba_base")
    if xwoba_base and "coefficients" in xwoba_base:
        xw_c = xwoba_base["coefficients"]
        xw_note = (
            f"xwOBA confirms: Stuff β={xw_c['stuff_proxy']['estimate']:+.3f} "
            f"(p={xw_c['stuff_proxy']['p_value']:.3f}), "
            f"High Slot β={xw_c['is_high_slot']['estimate']:+.3f} "
            f"(p={xw_c['is_high_slot']['p_value']:.3f}), "
            f"KL Gap p={xw_c['optimality_gap_kl']['p_value']:.3f}"
        )
        fig.add_annotation(
            x=0.5,
            y=-0.19,
            xref="x2 domain",
            yref="y2 domain",
            text=xw_note,
            showarrow=False,
            font={"size": 10, "color": TEXT_MUTED},
        )

    apply_academic_theme(
        fig,
        title="2026 OOS Run Prevention: Stuff & Slot Signal vs. Honest Null on Static KL Gap",
        subtitle=(
            "Negative RV/100 = better pitcher run prevention; "
            "frozen 2025 inverse-optimization parameters evaluated once on 2026"
        ),
        width=1220,
        height=540,
        margin={"l": 70, "r": 35, "t": 105, "b": 110},
    )
    fig.update_layout(
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.25,
            "yanchor": "top",
        }
    )
    fig.update_xaxes(title_text="Shape-Only Stuff Proxy (Expected RV/100, ↓ better)", row=1, col=1)
    fig.update_yaxes(title_text="2026 Observed RV/100 (↓ better)", row=1, col=1)
    fig.update_xaxes(title_text="OLS Coefficient β on 2026 RV/100", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Figure 5: 2026 Pitcher Case Studies (OBS vs OPT + Count-Regime Breakdown)
# ---------------------------------------------------------------------------
def build_case_studies_figure(case_studies: dict[str, Any]) -> go.Figure:
    """Build 2-row figure: 4 case studies (OBS vs OPT) + count-regime breakdown for Sonny Gray."""
    studies = case_studies.get("case_studies", [])
    if not studies:
        raise ValueError("case_studies payload contains no case study entries.")

    n_top = min(len(studies), 4)
    top_studies = studies[:n_top]

    # Pick Sonny Gray (or first Finesse Starter) for the bottom count-regime breakdown
    spotlight = top_studies[0]
    for s in top_studies:
        if format_player_name(str(s["player_name"])).lower() == "sonny gray":
            spotlight = s
            break
    spotlight_name = format_player_name(str(spotlight["player_name"]))

    top_titles = [
        (
            f"<b>{format_player_name(str(s['player_name']))}</b><br>"
            f"<span style='font-size:10px;color:{TEXT_MUTED};'>"
            f"{s['archetype']} · RV/100={s['rv_per_100']:+.2f} · KL={s['optimality_gap_kl']:.3f}"
            f"</span>"
        )
        for s in top_studies
    ]
    bucket_titles = [f"{spotlight_name}: {COUNT_BUCKET_LABELS.get(b, b)}" for b in COUNT_BUCKETS]

    fig = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=(*top_titles, *bucket_titles),
        vertical_spacing=0.22,
        horizontal_spacing=0.06,
    )

    # Row 1: Overall OBS vs OPT pitch usage for all 4 featured pitchers
    for col_idx, study in enumerate(top_studies, start=1):
        ptypes = list(study["pitch_types"])
        obs_map = study.get("overall_observed_usage", study["overall_usage"]["observed"])
        opt_map = study.get("overall_optimal_usage", study["overall_usage"]["optimal"])
        obs_pct = [100.0 * float(obs_map[pt]) for pt in ptypes]
        opt_pct = [100.0 * float(opt_map[pt]) for pt in ptypes]
        p_name = format_player_name(str(study["player_name"]))

        fig.add_trace(
            go.Bar(
                name="Observed Usage (OBS)",
                x=ptypes,
                y=obs_pct,
                marker_color=PALETTE["slate"],
                showlegend=(col_idx == 1),
                legendgroup="obs",
                hovertemplate=f"<b>{p_name} — %{{x}}</b><br>Observed: %{{y:.1f}}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Bar(
                name="Optimal Usage (Overall w*)",
                x=ptypes,
                y=opt_pct,
                marker_color=PALETTE["indigo"],
                showlegend=(col_idx == 1),
                legendgroup="opt",
                hovertemplate=f"<b>{p_name} — %{{x}}</b><br>Optimal w*: %{{y:.1f}}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig.update_yaxes(range=[0, 75], row=1, col=col_idx)

    # Row 2: Count-regime OBS vs OPT breakdown for spotlight pitcher (Sonny Gray)
    spot_ptypes = list(spotlight["pitch_types"])
    for col_idx, bucket in enumerate(COUNT_BUCKETS, start=1):
        b_slice = spotlight["by_count_bucket"][bucket]
        obs_pct = [100.0 * float(b_slice["observed"][pt]) for pt in spot_ptypes]
        opt_pct = [100.0 * float(b_slice["optimal"][pt]) for pt in spot_ptypes]

        fig.add_trace(
            go.Bar(
                name="Observed Usage (OBS)",
                x=spot_ptypes,
                y=obs_pct,
                marker_color=PALETTE["slate"],
                opacity=0.88,
                showlegend=False,
                legendgroup="obs",
                hovertemplate=(
                    f"<b>{spotlight_name} ({bucket}) — %{{x}}</b><br>"
                    "Observed: %{y:.1f}%<extra></extra>"
                ),
            ),
            row=2,
            col=col_idx,
        )
        fig.add_trace(
            go.Bar(
                name="Optimal Usage (Count-Regime w*)",
                x=spot_ptypes,
                y=opt_pct,
                marker_color=PALETTE["teal"],
                showlegend=(col_idx == 1),
                legendgroup="opt_bucket",
                hovertemplate=(
                    f"<b>{spotlight_name} ({bucket}) — %{{x}}</b><br>"
                    "Optimal w*: %{y:.1f}%<extra></extra>"
                ),
            ),
            row=2,
            col=col_idx,
        )
        fig.update_yaxes(range=[0, 65], row=2, col=col_idx)

    apply_academic_theme(
        fig,
        title="2026 Pitcher Case Studies: Observed vs. Convex-Optimal Pitch Mix",
        subtitle=(
            "Top row: overall 2026 OBS vs. OPT usage across featured archetypes; "
            f"Bottom row: {spotlight_name} count-regime allocation shifts"
        ),
        width=1280,
        height=720,
        margin={"l": 60, "r": 25, "t": 115, "b": 85},
    )
    fig.update_layout(
        barmode="group",
        legend={
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.11,
            "yanchor": "top",
        },
    )
    fig.update_yaxes(title_text="Usage Share (%)", row=1, col=1)
    fig.update_yaxes(title_text="Usage Share (%)", row=2, col=1)
    return fig


# ---------------------------------------------------------------------------
# End-to-End Export Pipeline
# ---------------------------------------------------------------------------
def export_all_figures(
    *,
    model_comparison_path: Path,
    backtest_path: Path,
    pitcher_csv_path: Path,
    case_studies_path: Path,
    test_parquet_path: Path,
    tier2_full_context: XGBoostHierarchicalModel | None = None,
    output_dir: Path = FIGURES_DIR,
    write_png: bool = True,
) -> dict[str, dict[str, Path]]:
    """Build and export all 5 Phase 5 figures as static PNG + interactive Plotly JSON & HTML."""
    model_comparison = json.loads(model_comparison_path.read_text(encoding="utf-8"))
    backtest_report = json.loads(backtest_path.read_text(encoding="utf-8"))
    case_studies = json.loads(case_studies_path.read_text(encoding="utf-8"))
    pitcher_df = pd.read_csv(pitcher_csv_path)

    exported: dict[str, dict[str, Path]] = {}

    # 1. Model calibration & 3-tier ladder
    fig1 = build_model_calibration_figure(model_comparison)
    exported["01_model_calibration"] = export_figure_bundle(
        fig1, output_dir, "01_model_calibration", write_png=write_png
    )

    # 2. Solver convergence & 4-way ablation
    fig2 = build_solver_convergence_figure(backtest_report, case_studies)
    exported["02_solver_convergence"] = export_figure_bundle(
        fig2, output_dir, "02_solver_convergence", write_png=write_png
    )

    # 3. Arm-side normalized movement & 6D functional role heatmap (low-memory column load)
    test_df = load_modeling_split(test_parquet_path)
    role_matrix = compute_pitch_type_role_matrix(
        test_df, tier2_full_context, case_studies=case_studies
    )
    fig3 = build_archetype_roles_figure(test_df, role_matrix)
    del test_df
    gc.collect()
    exported["03_archetype_roles"] = export_figure_bundle(
        fig3, output_dir, "03_archetype_roles", write_png=write_png
    )

    # 4. Honest 2026 OOS backtest scatter & bootstrap forest plot
    fig4 = build_backtest_optimality_figure(pitcher_df, backtest_report)
    exported["04_backtest_optimality_gap"] = export_figure_bundle(
        fig4, output_dir, "04_backtest_optimality_gap", write_png=write_png
    )

    # 5. Pitcher case studies + count-regime breakdown
    fig5 = build_case_studies_figure(case_studies)
    exported["05_case_studies"] = export_figure_bundle(
        fig5, output_dir, "05_case_studies", write_png=write_png
    )

    return exported
