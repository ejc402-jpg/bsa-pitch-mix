"""Dual static PNG + interactive Plotly JSON/HTML visualization suite."""

from bsa_pitch_mix.viz.plots import (
    FIGURE_NAMES,
    apply_academic_theme,
    build_archetype_roles_figure,
    build_backtest_optimality_figure,
    build_case_studies_figure,
    build_model_calibration_figure,
    build_solver_convergence_figure,
    compute_pitch_type_role_matrix,
    export_all_figures,
    export_figure_bundle,
    format_player_name,
    sanitize_plotly_dict,
)

__all__ = [
    "FIGURE_NAMES",
    "apply_academic_theme",
    "build_archetype_roles_figure",
    "build_backtest_optimality_figure",
    "build_case_studies_figure",
    "build_model_calibration_figure",
    "build_solver_convergence_figure",
    "compute_pitch_type_role_matrix",
    "export_all_figures",
    "export_figure_bundle",
    "format_player_name",
    "sanitize_plotly_dict",
]
