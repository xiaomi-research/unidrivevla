"""Standalone dual-layer visualization & failure-diagnosis utilities for UniDriveVLA.

Zero coupling into training/model loops:
  - Layer 0 (Day-0 sanity): `render_calibration_overlay` projects 3D GT boxes, map polylines, and
    trajectories onto multi-view cameras using `K` (or rectified `K_virtual`) via pure NumPy + PIL.
  - Layer 1 (Headless CI / server default): `generate_eval_report` & `generate_html_report` rank
    Worst-K failure scenes + stratified representative scenes and emit a zero-dependency `report.html`
    with inline SVG BEV overlays (GT, deterministic temp=0 prediction, stochastic fan, route, boxes).
  - Layer 2 (Optional interactive replay): `export_rerun_rrd` writes a synchronized Rerun `.rrd`
    recording when `rerun-sdk` is installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import html
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

BOX_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
)


@dataclass
class VisFrame:
    """Lightweight visualization payload decoupled from training/model internals."""

    token: str
    timestamp_s: float = 0.0
    cameras: List[Dict[str, Any]] = field(default_factory=list)
    gt_traj: Optional[np.ndarray] = None
    pred_traj: Optional[np.ndarray] = None
    sample_trajs_fan: Optional[np.ndarray] = None
    pred_route: Optional[np.ndarray] = None
    boxes_3d: Optional[np.ndarray] = None
    map_polylines: List[Tuple[str, np.ndarray]] = field(default_factory=list)
    speed_f32: Optional[float] = None
    target_speed_f32: Optional[float] = None
    min_ttc: Optional[float] = None
    lane_offset: Optional[float] = None
    violation_flags: List[str] = field(default_factory=list)
    reasoning_text: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)


def _as_optional_array(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    arr = np.asarray(val, dtype=np.float64)
    return arr if arr.size > 0 else None


def normalize_vis_frame(frame: Any) -> VisFrame:
    """Coerce either a `VisFrame` or a plain dict into a validated `VisFrame`."""
    if isinstance(frame, VisFrame):
        return frame
    if not isinstance(frame, Mapping):
        raise TypeError(f"Expected VisFrame or mapping, got {type(frame).__name__}")
    raw_map = frame.get("map_polylines") or frame.get("map") or []
    polylines: List[Tuple[str, np.ndarray]] = []
    for item in raw_map:
        if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str):
            pts = np.asarray(item[1], dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                polylines.append((str(item[0]), pts[:, :2]))
        else:
            pts = np.asarray(item, dtype=np.float64)
            if pts.ndim == 2 and pts.shape[1] >= 2:
                polylines.append(("map", pts[:, :2]))
    raw_metrics = frame.get("metrics") or {}
    metrics = {
        str(k): float(v)
        for k, v in raw_metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    }
    raw_score = frame.get("score")
    if (
        "score" not in metrics
        and isinstance(raw_score, (int, float))
        and not isinstance(raw_score, bool)
        and math.isfinite(float(raw_score))
    ):
        metrics["score"] = float(raw_score)
    cameras = list(frame.get("cameras") or [])
    if not cameras and frame.get("front_image") is not None:
        cameras = [{"view": "front", "image": frame["front_image"]}]
    raw_fan = frame.get("sample_trajs_fan")
    if raw_fan is None:
        raw_fan = frame.get("sample_fan")
    raw_flags = frame.get("violation_flags")
    if raw_flags is None:
        raw_flags = frame.get("violations")
    raw_reason = frame.get("reasoning_text")
    if raw_reason is None and frame.get("command") is not None:
        raw_reason = frame.get("command")
    return VisFrame(
        token=str(frame.get("token", "unknown")),
        timestamp_s=float(frame.get("timestamp_s", frame.get("timestamp", 0.0)) or 0.0),
        cameras=cameras,
        gt_traj=_as_optional_array(frame.get("gt_traj")),
        pred_traj=_as_optional_array(frame.get("pred_traj")),
        sample_trajs_fan=_as_optional_array(raw_fan),
        pred_route=_as_optional_array(frame.get("pred_route")),
        boxes_3d=_as_optional_array(frame.get("boxes_3d", frame.get("boxes"))),
        map_polylines=polylines,
        speed_f32=None if frame.get("speed_f32") is None else float(frame["speed_f32"]),
        target_speed_f32=None if frame.get("target_speed_f32") is None else float(frame["target_speed_f32"]),
        min_ttc=None if frame.get("min_ttc") is None else float(frame["min_ttc"]),
        lane_offset=None if frame.get("lane_offset") is None else float(frame["lane_offset"]),
        violation_flags=[str(f) for f in (raw_flags or [])],
        reasoning_text=None if raw_reason is None else str(raw_reason),
        metrics=metrics,
    )


def project_ego_points_to_camera(
    points_ego: np.ndarray,
    intrinsic: np.ndarray,
    sensor2ego: np.ndarray,
    image_hw: Tuple[int, int],
    *,
    min_depth: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` ego-frame 3D points onto camera pixel coordinates `(u, v)` and in-view mask."""
    pts = np.asarray(points_ego, dtype=np.float64).reshape(-1, 3)
    k_mat = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    s2e = np.asarray(sensor2ego, dtype=np.float64).reshape(4, 4)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)
    ego2cam = np.linalg.inv(s2e)
    pts_h = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    pts_cam = (pts_h @ ego2cam.T)[:, :3]
    z = pts_cam[:, 2]
    in_front = z > float(min_depth)
    safe_z = np.where(in_front, z, 1.0)
    proj = (pts_cam @ k_mat.T)
    uv = proj[:, :2] / safe_z[:, None]
    height, width = int(image_hw[0]), int(image_hw[1])
    valid = (
        in_front
        & np.isfinite(uv).all(axis=1)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(height))
    )
    return uv, valid


def _box3d_corners_ego(box: np.ndarray) -> np.ndarray:
    """Compute 8 corners `(8, 3)` in ego frame for `[x, y, z, length, width, height, yaw]`."""
    x, y, z, length, width, height, yaw = (float(v) for v in np.asarray(box, dtype=np.float64).reshape(7))
    hl, hw, hh = length / 2.0, width / 2.0, height / 2.0
    local = np.array([
        [hl, hw, -hh],
        [hl, -hw, -hh],
        [-hl, -hw, -hh],
        [-hl, hw, -hh],
        [hl, hw, hh],
        [hl, -hw, hh],
        [-hl, -hw, hh],
        [-hl, hw, hh],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ rot.T + np.array([x, y, z], dtype=np.float64)


def _to_pil_rgb(image_obj: Any) -> Image.Image:
    if isinstance(image_obj, Image.Image):
        return image_obj.convert("RGB")
    if isinstance(image_obj, (str, Path)):
        with Image.open(image_obj) as img:
            return img.convert("RGB")
    arr = np.asarray(image_obj)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _draw_projected_polyline(
    draw: ImageDraw.ImageDraw,
    pts_3d: np.ndarray,
    k_mat: np.ndarray,
    s2e: np.ndarray,
    hw: Tuple[int, int],
    color: Tuple[int, int, int],
    width: int = 3,
) -> None:
    uv, valid = project_ego_points_to_camera(pts_3d, k_mat, s2e, hw)
    for i in range(len(uv) - 1):
        if valid[i] and valid[i + 1]:
            draw.line(
                [(float(uv[i, 0]), float(uv[i, 1])), (float(uv[i + 1, 0]), float(uv[i + 1, 1]))],
                fill=color,
                width=width,
            )
    for i in range(len(uv)):
        if valid[i]:
            r = max(2, width)
            cx, cy = float(uv[i, 0]), float(uv[i, 1])
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)


def render_calibration_overlay(
    frame: Any,
    out_path: Path,
    *,
    ground_z: float = 0.0,
    cols: int = 3,
) -> Path:
    """Render a Day-0 multi-camera calibration overlay PNG projecting 3D boxes, map, and trajectories."""
    vf = normalize_vis_frame(frame)
    if not vf.cameras:
        raise ValueError("render_calibration_overlay requires at least one camera entry")

    rendered_tiles: List[Image.Image] = []
    for cam in vf.cameras:
        img = _to_pil_rgb(cam["image"] if "image" in cam else cam["path"]).copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size
        hw = (h, w)
        k_mat = np.asarray(cam["intrinsic"], dtype=np.float64).reshape(3, 3)
        s2e = np.asarray(cam["sensor2ego"], dtype=np.float64).reshape(4, 4)

        for kind, poly in vf.map_polylines:
            p2 = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(p2) >= 2:
                p3 = np.column_stack([p2, np.full(len(p2), ground_z, dtype=np.float64)])
                color = (255, 204, 0) if "divider" in kind else ((120, 200, 255) if "ped" in kind else (220, 90, 90))
                _draw_projected_polyline(draw, p3, k_mat, s2e, hw, color=color, width=2)

        if vf.boxes_3d is not None:
            for box in vf.boxes_3d.reshape(-1, 7):
                corners = _box3d_corners_ego(box)
                uv, valid = project_ego_points_to_camera(corners, k_mat, s2e, hw)
                for a, b in BOX_EDGES:
                    if valid[a] and valid[b]:
                        edge_color = (255, 110, 64) if (a in (0, 1, 4, 5) and b in (0, 1, 4, 5)) else (255, 190, 60)
                        draw.line(
                            [(float(uv[a, 0]), float(uv[a, 1])), (float(uv[b, 0]), float(uv[b, 1]))],
                            fill=edge_color,
                            width=2,
                        )

        if vf.gt_traj is not None:
            gt_xy = vf.gt_traj[:, :2]
            gt_3d = np.column_stack([gt_xy, np.full(len(gt_xy), ground_z, dtype=np.float64)])
            _draw_projected_polyline(draw, gt_3d, k_mat, s2e, hw, color=(46, 224, 130), width=3)

        if vf.pred_traj is not None:
            pr_xy = vf.pred_traj[:, :2]
            pr_3d = np.column_stack([pr_xy, np.full(len(pr_xy), ground_z, dtype=np.float64)])
            _draw_projected_polyline(draw, pr_3d, k_mat, s2e, hw, color=(56, 189, 248), width=3)

        label = f"{cam.get('view', 'cam')} ({w}x{h})"
        draw.rectangle((6, 6, min(w - 6, 12 + 7 * len(label)), 26), fill=(15, 23, 42))
        draw.text((10, 10), label, fill=(241, 245, 249))
        rendered_tiles.append(img)

    n = len(rendered_tiles)
    grid_cols = max(1, min(int(cols), n))
    grid_rows = int(math.ceil(n / float(grid_cols)))
    tile_w = max(im.width for im in rendered_tiles)
    tile_h = max(im.height for im in rendered_tiles)
    canvas = Image.new("RGB", (grid_cols * tile_w, grid_rows * tile_h), color=(15, 23, 42))
    for idx, tile in enumerate(rendered_tiles):
        r, c = divmod(idx, grid_cols)
        canvas.paste(tile, (c * tile_w, r * tile_h))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.png")
    try:
        canvas.save(tmp, format="PNG")
        os.replace(str(tmp), str(out))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out


def _compute_frame_severity(vf: VisFrame) -> Tuple[float, Dict[str, float]]:
    """Compute scalar failure severity (higher = worse) and enriched ADE/FDE metrics."""
    metrics = dict(vf.metrics)
    if vf.gt_traj is not None and vf.pred_traj is not None:
        n = min(len(vf.gt_traj), len(vf.pred_traj))
        if n > 0:
            dists = np.linalg.norm(vf.pred_traj[:n, :2] - vf.gt_traj[:n, :2], axis=1)
            if np.isfinite(dists).all():
                metrics.setdefault("ADE", float(dists.mean()))
                metrics.setdefault("FDE", float(dists[-1]))

    severity = 0.0
    if vf.violation_flags:
        severity += 1000.0 * len(vf.violation_flags)
    for score_key in ("EPDMS", "PDMS", "score", "pdm_score"):
        if score_key in metrics:
            severity += 100.0 * (1.0 - float(metrics[score_key]))
            break
    if "FDE" in metrics:
        severity += float(metrics["FDE"]) * 2.0
    if "ADE" in metrics:
        severity += float(metrics["ADE"]) * 3.0
    if vf.min_ttc is not None and math.isfinite(vf.min_ttc) and vf.min_ttc < 2.0:
        severity += 50.0 * max(0.0, 2.0 - vf.min_ttc)
    return severity, metrics


def select_worst_k_scenes(
    frames: Sequence[Any],
    *,
    worst_k: int = 12,
    stratified_k: int = 4,
) -> List[Tuple[str, VisFrame, float]]:
    """Select Top-K worst failure scenes plus stratified median/best representative scenes."""
    scored: List[Tuple[float, VisFrame]] = []
    for raw in frames:
        vf = normalize_vis_frame(raw)
        sev, enriched = _compute_frame_severity(vf)
        vf.metrics = enriched
        scored.append((sev, vf))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1].token))
    k_worst = max(0, min(int(worst_k), len(scored)))
    selected: List[Tuple[str, VisFrame, float]] = [
        ("worst", vf, sev) for sev, vf in scored[:k_worst]
    ]
    remaining = scored[k_worst:]
    k_strat = max(0, min(int(stratified_k), len(remaining)))
    if k_strat > 0:
        indices = np.linspace(0, len(remaining) - 1, num=k_strat, dtype=int).tolist()
        seen = set()
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                sev, vf = remaining[idx]
                selected.append(("stratified", vf, sev))
    return selected


def render_bev_svg(
    frame: Any,
    *,
    size_px: int = 340,
    x_range: Tuple[float, float] = (-10.0, 50.0),
    y_range: Tuple[float, float] = (-25.0, 25.0),
) -> str:
    """Render an inline ego-centric BEV SVG (ego forward = up, ego left = left)."""
    vf = normalize_vis_frame(frame)
    w = h = int(size_px)
    xmin, xmax = float(x_range[0]), float(x_range[1])
    ymin, ymax = float(y_range[0]), float(y_range[1])

    def to_svg(x_ego: float, y_ego: float) -> Tuple[float, float]:
        # Ego +x forward -> SVG up (y=0); Ego +y left -> SVG left (x=0)
        sx = (ymax - float(y_ego)) / max(ymax - ymin, 1e-6) * w
        sy = (xmax - float(x_ego)) / max(xmax - xmin, 1e-6) * h
        return sx, sy

    def poly_str(pts_xy: np.ndarray) -> str:
        coords = [to_svg(float(p[0]), float(p[1])) for p in np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)]
        return " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coords)

    elems: List[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#0f172a;border-radius:8px;border:1px solid #1e293b;">'
    ]
    # Grid lines every 10 m
    for gx in range(int(math.ceil(xmin / 10.0) * 10), int(xmax) + 1, 10):
        _, sy = to_svg(gx, 0.0)
        elems.append(f'<line x1="0" y1="{sy:.1f}" x2="{w}" y2="{sy:.1f}" stroke="#1e293b" stroke-width="1"/>')
    for gy in range(int(math.ceil(ymin / 10.0) * 10), int(ymax) + 1, 10):
        sx, _ = to_svg(0.0, gy)
        elems.append(f'<line x1="{sx:.1f}" y1="0" x2="{sx:.1f}" y2="{h}" stroke="#1e293b" stroke-width="1"/>')

    # Map polylines
    for kind, poly in vf.map_polylines:
        p2 = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        if len(p2) >= 2:
            stroke = "#eab308" if "divider" in kind else ("#38bdf8" if "ped" in kind else "#64748b")
            elems.append(f'<polyline points="{poly_str(p2)}" fill="none" stroke="{stroke}" stroke-width="1.3" opacity="0.75"/>')

    # 3D boxes in BEV
    if vf.boxes_3d is not None:
        for box in vf.boxes_3d.reshape(-1, 7):
            bx, by, _, bl, bw, _, byaw = (float(v) for v in box)
            hl, hw_b = bl / 2.0, bw / 2.0
            c, s = math.cos(byaw), math.sin(byaw)
            local = np.array([[hl, hw_b], [hl, -hw_b], [-hl, -hw_b], [-hl, hw_b]], dtype=np.float64)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            world = local @ rot.T + np.array([bx, by])
            elems.append(
                f'<polygon points="{poly_str(world)}" fill="#f97316" fill-opacity="0.22" '
                f'stroke="#fb923c" stroke-width="1.4"/>'
            )

    # Stochastic fan rollouts
    if vf.sample_trajs_fan is not None and vf.sample_trajs_fan.ndim == 3:
        for sample in vf.sample_trajs_fan:
            pts = np.vstack([np.zeros((1, 2)), sample[:, :2]])
            elems.append(
                f'<polyline points="{poly_str(pts)}" fill="none" stroke="#f59e0b" '
                f'stroke-width="1.3" opacity="0.45"/>'
            )

    # Route polyline
    if vf.pred_route is not None and len(vf.pred_route) >= 2:
        elems.append(
            f'<polyline points="{poly_str(vf.pred_route[:, :2])}" fill="none" stroke="#a855f7" '
            f'stroke-width="2.0" stroke-dasharray="4,3"/>'
        )

    # GT trajectory
    if vf.gt_traj is not None and len(vf.gt_traj) >= 1:
        pts = np.vstack([np.zeros((1, 2)), vf.gt_traj[:, :2]])
        elems.append(f'<polyline points="{poly_str(pts)}" fill="none" stroke="#22c55e" stroke-width="2.6"/>')
        for p in vf.gt_traj[:, :2]:
            cx, cy = to_svg(float(p[0]), float(p[1]))
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="#22c55e"/>')

    # Pred trajectory (temp=0 / main)
    if vf.pred_traj is not None and len(vf.pred_traj) >= 1:
        pts = np.vstack([np.zeros((1, 2)), vf.pred_traj[:, :2]])
        elems.append(f'<polyline points="{poly_str(pts)}" fill="none" stroke="#38bdf8" stroke-width="2.6"/>')
        for p in vf.pred_traj[:, :2]:
            cx, cy = to_svg(float(p[0]), float(p[1]))
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.8" fill="#38bdf8"/>')

    # Ego footprint (4.6m x 1.9m)
    ego_corners = np.array([[2.3, 0.95], [2.3, -0.95], [-2.3, -0.95], [-2.3, 0.95]], dtype=np.float64)
    elems.append(
        f'<polygon points="{poly_str(ego_corners)}" fill="#e2e8f0" fill-opacity="0.25" '
        f'stroke="#f8fafc" stroke-width="1.6"/>'
    )
    elems.append("</svg>")
    return "".join(elems)


def generate_html_report(
    frames: Sequence[Any],
    out_path: Path,
    *,
    title: str = "UniDriveVLA Evaluation Diagnostic Report",
    summary_metrics: Optional[Mapping[str, Any]] = None,
    worst_k: int = 12,
    stratified_k: int = 4,
    preserve_order: bool = False,
) -> Path:
    """Render a zero-dependency standalone `report.html` showing Worst-K + stratified BEV cards."""
    if preserve_order:
        selected: List[Tuple[str, VisFrame, float]] = []
        for raw in frames[: max(0, int(worst_k))]:
            vf = normalize_vis_frame(raw)
            sev, enriched = _compute_frame_severity(vf)
            vf.metrics = enriched
            selected.append(("worst", vf, sev))
    else:
        selected = select_worst_k_scenes(frames, worst_k=worst_k, stratified_k=stratified_k)

    summary_html = ""
    if summary_metrics:
        rows = []
        for k, v in summary_metrics.items():
            val_str = f"{v:.4f}" if isinstance(v, float) else html.escape(str(v))
            rows.append(f"<tr><td><code>{html.escape(str(k))}</code></td><td style='text-align:right'>{val_str}</td></tr>")
        summary_html = (
            "<section class='summary'><h2>Aggregate Metrics</h2>"
            "<table><thead><tr><th>Metric</th><th style='text-align:right'>Value</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></section>"
        )

    cards: List[str] = []
    for bucket, vf, severity in selected:
        svg = render_bev_svg(vf)
        badge_cls = "badge-worst" if bucket == "worst" else "badge-strat"
        chips: List[str] = [f"<span class='badge {badge_cls}'>{html.escape(bucket.upper())}</span>"]
        for flag in vf.violation_flags:
            chips.append(f"<span class='badge badge-flag'>{html.escape(flag)}</span>")
        metric_items = [f"<span><b>{html.escape(k)}</b>: {v:.3f}</span>" for k, v in sorted(vf.metrics.items())]
        if vf.speed_f32 is not None:
            metric_items.append(f"<span><b>speed</b>: {vf.speed_f32:.2f} m/s</span>")
        if vf.target_speed_f32 is not None:
            metric_items.append(f"<span><b>target_v</b>: {vf.target_speed_f32:.2f} m/s</span>")
        if vf.min_ttc is not None:
            metric_items.append(f"<span><b>min_TTC</b>: {vf.min_ttc:.2f} s</span>")
        reason_html = (
            f"<p class='reason'>{html.escape(vf.reasoning_text)}</p>"
            if vf.reasoning_text else ""
        )
        cards.append(
            "<article class='card'>"
            f"<header><div class='tok'>{html.escape(vf.token)}</div><div class='chips'>{''.join(chips)}</div></header>"
            f"<div class='bev'>{svg}</div>"
            f"<div class='metrics'>{''.join(metric_items) or f'<span>severity: {severity:.2f}</span>'}</div>"
            f"{reason_html}"
            "</article>"
        )

    doc = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#020617;color:#e2e8f0;margin:0;padding:24px;}"
        "h1{margin:0 0 8px 0;font-size:22px;} h2{font-size:16px;color:#94a3b8;}"
        ".legend{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0 20px;font-size:13px;color:#cbd5e1;}"
        ".dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;}"
        ".summary table{border-collapse:collapse;background:#0f172a;border:1px solid #1e293b;margin-bottom:20px;min-width:320px;}"
        ".summary th,.summary td{padding:6px 12px;border-bottom:1px solid #1e293b;font-size:13px;}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px;}"
        ".card{background:#0f172a;border:1px solid #1e293b;border-radius:10px;padding:12px;}"
        ".card header{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;}"
        ".tok{font-family:ui-monospace,monospace;font-size:12px;color:#cbd5e1;overflow:hidden;text-overflow:ellipsis;}"
        ".chips{display:flex;gap:4px;flex-wrap:wrap;}"
        ".badge{font-size:10px;font-weight:700;padding:2px 6px;border-radius:999px;}"
        ".badge-worst{background:#7f1d1d;color:#fecaca;} .badge-strat{background:#1e3a5f;color:#bae6fd;}"
        ".badge-flag{background:#991b1b;color:#fff;}"
        ".bev{display:flex;justify-content:center;}"
        ".metrics{display:flex;gap:10px;flex-wrap:wrap;margin-top:8px;font-size:12px;color:#94a3b8;}"
        ".reason{font-size:12px;color:#cbd5e1;background:#1e293b;padding:8px;border-radius:6px;margin:8px 0 0;}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        "<div class='legend'>"
        "<span><i class='dot' style='background:#22c55e'></i>GT Trajectory</span>"
        "<span><i class='dot' style='background:#38bdf8'></i>Pred Trajectory (det / temp=0)</span>"
        "<span><i class='dot' style='background:#f59e0b'></i>Stochastic Rollout Fan</span>"
        "<span><i class='dot' style='background:#a855f7'></i>Predicted Route</span>"
        "<span><i class='dot' style='background:#fb923c'></i>3D Boxes</span>"
        f"<span>Showing {len(selected)} / {len(frames)} scenes</span>"
        "</div>"
        f"{summary_html}"
        f"<section class='grid'>{''.join(cards)}</section>"
        "</body></html>"
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp.html")
    try:
        tmp.write_text(doc, encoding="utf-8")
        os.replace(str(tmp), str(out))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out


def generate_eval_report(
    eval_dir: Path,
    out_path: Path,
    *,
    worst_k: int = 12,
    stratified_k: int = 4,
) -> Path:
    """Discover trajectory shards (`.parquet`/`.jsonl`) and `summary.json` under `eval_dir` and write `report.html`."""
    from drivevla.eval.sharding import read_trajectories_table

    root = Path(eval_dir)
    summary_metrics: Dict[str, Any] = {}
    summary_json = root / "summary.json"
    if summary_json.is_file():
        payload = json.loads(summary_json.read_text(encoding="utf-8"))
        for bench, metric_map in (payload.get("aggregate_mean_std") or {}).items():
            for m_key, stats in metric_map.items():
                if isinstance(stats, Mapping) and "mean" in stats:
                    summary_metrics[f"{bench}/{m_key}"] = float(stats["mean"])

    shard_files = sorted(
        list(root.rglob("trajectories*.parquet")) + list(root.rglob("trajectories*.jsonl"))
    )
    frames: List[VisFrame] = []
    for shard in shard_files:
        for row in read_trajectories_table(shard):
            pred = np.asarray(json.loads(row["pred_traj_json"]), dtype=np.float64)
            extras = json.loads(row["extras_json"]) if row.get("extras_json") else {}
            flags = [row["scoring_error"]] if row.get("scoring_error") else []
            if isinstance(extras.get("violation_flags"), list):
                flags.extend(str(f) for f in extras["violation_flags"])
            frames.append(VisFrame(
                token=str(row["token"]),
                gt_traj=_as_optional_array(extras.get("gt_traj")),
                pred_traj=pred,
                sample_trajs_fan=_as_optional_array(extras.get("sample_trajs_fan")),
                pred_route=_as_optional_array(extras.get("pred_route")),
                boxes_3d=_as_optional_array(extras.get("boxes_3d")),
                speed_f32=None if extras.get("speed_f32") is None else float(extras["speed_f32"]),
                target_speed_f32=(
                    None if extras.get("pred_target_speed_scalar") is None
                    else float(np.asarray(extras["pred_target_speed_scalar"]).item())
                ),
                min_ttc=None if extras.get("min_ttc") is None else float(extras["min_ttc"]),
                violation_flags=flags,
                reasoning_text=extras.get("reasoning_text"),
                metrics=extras.get("metrics") if isinstance(extras.get("metrics"), dict) else {},
            ))

    return generate_html_report(
        frames,
        out_path,
        title=f"UniDriveVLA Diagnostic Report — {root.name}",
        summary_metrics=summary_metrics,
        worst_k=worst_k,
        stratified_k=stratified_k,
    )


def export_rerun_rrd(
    frames: Sequence[Any],
    out_path: Path,
    *,
    app_id: str = "unidrivevla_diagnostics",
) -> Path:
    """Export synchronized multi-cam + 3D/BEV + scalar + CoC timeline to a Rerun `.rrd` recording."""
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "Rerun export requires optional dependency `rerun-sdk` (`pip install rerun-sdk`)."
        ) from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rr.init(app_id, spawn=False)
    rr.save(str(out))

    for step_idx, raw in enumerate(frames):
        vf = normalize_vis_frame(raw)
        rr.set_time_sequence("frame", step_idx)
        rr.set_time_seconds("timestamp", vf.timestamp_s)

        for cam in vf.cameras:
            img = _to_pil_rgb(cam["image"] if "image" in cam else cam["path"])
            rr.log(f"cameras/{cam.get('view', 'cam')}", rr.Image(np.asarray(img, dtype=np.uint8)))

        if vf.gt_traj is not None and len(vf.gt_traj) > 0:
            pts = np.column_stack([vf.gt_traj[:, :2], np.zeros(len(vf.gt_traj))])
            rr.log("world/trajectories/gt", rr.LineStrips3D([pts], colors=[[34, 197, 94]]))
        if vf.pred_traj is not None and len(vf.pred_traj) > 0:
            pts = np.column_stack([vf.pred_traj[:, :2], np.zeros(len(vf.pred_traj))])
            rr.log("world/trajectories/pred", rr.LineStrips3D([pts], colors=[[56, 189, 248]]))
        if vf.boxes_3d is not None and len(vf.boxes_3d) > 0:
            boxes = vf.boxes_3d.reshape(-1, 7)
            rr.log("world/boxes", rr.Boxes3D(centers=boxes[:, :3], sizes=boxes[:, 3:6]))
        if vf.speed_f32 is not None:
            rr.log("scalars/speed_f32", rr.Scalar(vf.speed_f32))
        if vf.target_speed_f32 is not None:
            rr.log("scalars/target_speed_f32", rr.Scalar(vf.target_speed_f32))
        if vf.min_ttc is not None:
            rr.log("scalars/min_ttc", rr.Scalar(vf.min_ttc))
        if vf.reasoning_text:
            rr.log("text/reasoning", rr.TextDocument(vf.reasoning_text))
        if vf.violation_flags:
            rr.log("events/violations", rr.TextLog(", ".join(vf.violation_flags)))
    return out


# Cross-repo unified public API adapters
def project_points_to_image(
    points_ego: np.ndarray,
    K: np.ndarray,
    ego2cam: np.ndarray,
    *,
    min_depth_m: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` ego-frame points into `(N, 2)` pixel coordinates and front-of-camera valid mask."""
    pts = np.asarray(points_ego, dtype=np.float64).reshape(-1, 3)
    k_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    t_mat = np.asarray(ego2cam, dtype=np.float64).reshape(4, 4)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=bool)
    cam = pts @ t_mat[:3, :3].T + t_mat[:3, 3]
    z = cam[:, 2]
    valid = np.isfinite(cam).all(axis=1) & (z > float(min_depth_m))
    safe_z = np.where(valid, z, 1.0)
    proj = (cam / safe_z[:, None]) @ k_mat.T
    uv = proj[:, :2]
    valid = valid & np.isfinite(uv).all(axis=1)
    return uv, valid


def render_calib_check(
    image: Union[Image.Image, np.ndarray, str, Path],
    K: np.ndarray,
    ego2cam: np.ndarray,
    *,
    trajectory: Optional[np.ndarray] = None,
    boxes_3d: Optional[np.ndarray] = None,
    map_polylines: Optional[Sequence[Any]] = None,
    ground_z: float = 0.0,
    out_path: Optional[Union[str, Path]] = None,
) -> Image.Image:
    """Overlay ego-frame trajectory, 3D boxes, and map polylines onto a single camera image via `(K, ego2cam)`."""
    canvas = _to_pil_rgb(image).copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    def _in_bounds(u: float, v: float) -> bool:
        return -0.25 * w <= u <= 1.25 * w and -0.25 * h <= v <= 1.25 * h

    if map_polylines:
        for line in map_polylines:
            if isinstance(line, (tuple, list)) and len(line) == 2 and isinstance(line[0], str):
                kind, raw_line = line[0], line[1]
            else:
                kind, raw_line = "", line
            pts = np.asarray(raw_line, dtype=np.float64)
            if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] < 2:
                continue
            pts3 = (
                pts[:, :3]
                if pts.shape[1] >= 3
                else np.column_stack([pts[:, :2], np.full(len(pts), ground_z, dtype=np.float64)])
            )
            uv, valid = project_points_to_image(pts3, K, ego2cam)
            color = (255, 204, 0) if "divider" in kind else (60, 180, 255)
            for i in range(len(uv) - 1):
                if valid[i] and valid[i + 1] and _in_bounds(*uv[i]) and _in_bounds(*uv[i + 1]):
                    draw.line(
                        [(float(uv[i, 0]), float(uv[i, 1])), (float(uv[i + 1, 0]), float(uv[i + 1, 1]))],
                        fill=color,
                        width=2,
                    )

    if boxes_3d is not None:
        boxes_arr = np.asarray(boxes_3d, dtype=np.float64)
        if boxes_arr.size > 0:
            for box in boxes_arr.reshape(-1, 7):
                corners = _box3d_corners_ego(box)
                uv, valid = project_points_to_image(corners, K, ego2cam)
                for a, b in BOX_EDGES:
                    if valid[a] and valid[b] and _in_bounds(*uv[a]) and _in_bounds(*uv[b]):
                        draw.line(
                            [(float(uv[a, 0]), float(uv[a, 1])), (float(uv[b, 0]), float(uv[b, 1]))],
                            fill=(255, 190, 40),
                            width=2,
                        )

    if trajectory is not None:
        traj = np.asarray(trajectory, dtype=np.float64)
        if traj.ndim == 2 and len(traj) > 0 and traj.shape[1] >= 2:
            pts3 = np.column_stack([traj[:, 0], traj[:, 1], np.full(len(traj), ground_z, dtype=np.float64)])
            uv, valid = project_points_to_image(pts3, K, ego2cam)
            prev: Optional[Tuple[float, float]] = None
            for pt, ok in zip(uv, valid):
                if not ok or not _in_bounds(*pt):
                    prev = None
                    continue
                u, v = float(pt[0]), float(pt[1])
                if prev is not None:
                    draw.line([prev, (u, v)], fill=(40, 230, 90), width=3)
                draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=(40, 230, 90), outline=(10, 80, 30))
                prev = (u, v)

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix or ".png"
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp{suffix}")
        try:
            canvas.save(tmp)
            os.replace(str(tmp), str(out))
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return canvas


def generate_worst_k_html(
    records: Sequence[Any],
    output_dir: Union[str, Path],
    *,
    top_k: int = 20,
    sort_by: str = "score",
    ascending: bool = True,
    title: str = "DriveVLA Worst-K Triage Report",
) -> Path:
    """Sort and render Top-K worst scenes into ``<output_dir>/report.html`` (accepts VisFrame or dict records)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _extract_sort_value(rec: Any) -> float:
        val: Any = None
        if isinstance(rec, VisFrame):
            val = rec.metrics.get(sort_by)
            if val is None and hasattr(rec, sort_by):
                val = getattr(rec, sort_by)
        elif isinstance(rec, Mapping):
            val = rec.get(sort_by)
            if val is None and isinstance(rec.get("metrics"), Mapping):
                val = rec["metrics"].get(sort_by)
        try:
            if isinstance(val, bool) or val is None:
                raise TypeError
            f = float(val)
            return f if math.isfinite(f) else (float("-inf") if ascending else float("inf"))
        except (TypeError, ValueError):
            return float("inf") if ascending else float("-inf")

    ordered = sorted(records, key=_extract_sort_value, reverse=not ascending)[: max(0, int(top_k))]
    normalized: List[VisFrame] = []
    for idx, rec in enumerate(ordered, 1):
        if isinstance(rec, VisFrame):
            vf = rec
        elif isinstance(rec, Mapping):
            rec_dict = dict(rec)
            rec_dict.setdefault("token", f"scene_{idx:04d}")
            vf = normalize_vis_frame(rec_dict)
            raw_sort = rec_dict.get(sort_by)
            if (
                sort_by not in vf.metrics
                and isinstance(raw_sort, (int, float))
                and not isinstance(raw_sort, bool)
                and math.isfinite(float(raw_sort))
            ):
                vf.metrics[sort_by] = float(raw_sort)
        else:
            vf = normalize_vis_frame(rec)
        normalized.append(vf)

    return generate_html_report(
        normalized,
        out_dir / "report.html",
        title=title,
        worst_k=len(normalized),
        stratified_k=0,
        preserve_order=True,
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="UniDriveVLA visualization & diagnostic report CLI")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_rep = sub.add_parser("report", help="Generate standalone Worst-K report.html from an eval directory")
    p_rep.add_argument("--eval-dir", required=True, help="Evaluation output directory containing shards/summary.json")
    p_rep.add_argument("--output", required=True, help="Output HTML report path")
    p_rep.add_argument("--worst-k", type=int, default=12)
    p_rep.add_argument("--stratified-k", type=int, default=4)

    args = parser.parse_args(argv)
    if args.mode == "report":
        out = generate_eval_report(
            Path(args.eval_dir),
            Path(args.output),
            worst_k=args.worst_k,
            stratified_k=args.stratified_k,
        )
        print(f"wrote evaluation report -> {out}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
