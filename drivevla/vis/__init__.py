"""Standalone dual-layer visualization & diagnostics (calibration overlay, HTML Worst-K report, optional Rerun)."""

from __future__ import annotations

from drivevla.vis.report import (
    VisFrame,
    export_rerun_rrd,
    generate_eval_report,
    generate_html_report,
    generate_worst_k_html,
    normalize_vis_frame,
    project_ego_points_to_camera,
    project_points_to_image,
    render_bev_svg,
    render_calib_check,
    render_calibration_overlay,
    select_worst_k_scenes,
)

__all__ = [
    "VisFrame",
    "export_rerun_rrd",
    "generate_eval_report",
    "generate_html_report",
    "generate_worst_k_html",
    "normalize_vis_frame",
    "project_ego_points_to_camera",
    "project_points_to_image",
    "render_bev_svg",
    "render_calib_check",
    "render_calibration_overlay",
    "select_worst_k_scenes",
]
