"""Unified physical camera geometry rectification (f-theta fisheye & pinhole -> canonical virtual pinhole).

Also emits exact updated 3x3 virtual intrinsic matrices (`K_virtual`) so 3D-aware heads (e.g. Sparse4D
projection_mat) stay geometrically aligned after pixel rectification. Opt-in only (zero impact by default).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

_RADIAL_INDICES = (0, 1, 4, 5, 6, 7)
_TANGENTIAL_INDICES = (2, 3)


@dataclass(frozen=True)
class PinholeIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    radial: Tuple[float, ...] = ()
    tangential: Tuple[float, ...] = ()

    def intrinsic_matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def cache_key(self) -> tuple:
        return ("pinhole", self.width, self.height, self.fx, self.fy, self.cx, self.cy, self.radial, self.tangential)


@dataclass(frozen=True)
class FThetaIntrinsics:
    width: int
    height: int
    cx: float
    cy: float
    fw_poly: Tuple[float, ...]
    bw_poly: Tuple[float, ...] = ()

    def cache_key(self) -> tuple:
        return ("ftheta", self.width, self.height, self.cx, self.cy, self.fw_poly)


@dataclass(frozen=True)
class VirtualCameraTarget:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    radial: Tuple[float, ...] = ()
    tangential: Tuple[float, ...] = ()
    max_overscan_scale: float = 1.5
    safety_margin_px: float = 2.0

    def intrinsic_matrix(self) -> np.ndarray:
        """Return exact 3x3 virtual camera intrinsic matrix K_virtual for 3D projection alignment."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 60.0,
        *,
        radial: Sequence[float] = (),
        tangential: Sequence[float] = (),
        max_overscan_scale: float = 1.5,
        safety_margin_px: float = 2.0,
    ) -> "VirtualCameraTarget":
        if width < 1 or height < 1:
            raise ValueError(f"Target dimensions must be positive, got ({width}, {height})")
        if not (1.0 < hfov_deg < 175.0):
            raise ValueError(f"hfov_deg must lie in (1, 175), got {hfov_deg}")
        focal = (0.5 * float(width)) / math.tan(0.5 * math.radians(float(hfov_deg)))
        return cls(
            width=int(width),
            height=int(height),
            fx=focal,
            fy=focal,
            cx=(float(width) - 1.0) / 2.0,
            cy=(float(height) - 1.0) / 2.0,
            radial=tuple(float(v) for v in radial),
            tangential=tuple(float(v) for v in tangential),
            max_overscan_scale=float(max_overscan_scale),
            safety_margin_px=float(safety_margin_px),
        )

    def cache_key(self) -> tuple:
        return (
            self.width, self.height, round(self.fx, 6), round(self.fy, 6),
            round(self.cx, 6), round(self.cy, 6), self.radial, self.tangential,
            self.max_overscan_scale, self.safety_margin_px,
        )


CANONICAL_FRONT_TARGET = VirtualCameraTarget.from_fov(1920, 1080, hfov_deg=60.0)


def _distortion_vector(radial: Sequence[float], tangential: Sequence[float]) -> np.ndarray:
    dist = np.zeros(14, dtype=np.float64)
    if len(radial) > len(_RADIAL_INDICES):
        raise ValueError(f"Expected at most {len(_RADIAL_INDICES)} radial coefficients, got {len(radial)}")
    if len(tangential) > len(_TANGENTIAL_INDICES):
        raise ValueError(f"Expected at most {len(_TANGENTIAL_INDICES)} tangential coefficients, got {len(tangential)}")
    for idx, val in zip(_RADIAL_INDICES, radial):
        dist[idx] = float(val)
    for idx, val in zip(_TANGENTIAL_INDICES, tangential):
        dist[idx] = float(val)
    return dist


def _apply_brown_conrady(x: np.ndarray, y: np.ndarray, dist: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3, k4, k5, k6 = dist[:8]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = np.divide(num, den, out=np.ones_like(num), where=np.abs(den) > 1e-12)
    xy = x * y
    x_d = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    return x_d, y_d


def _undistorted_pixels(
    pixels: np.ndarray,
    focal: Tuple[float, float],
    principal: Tuple[float, float],
    dist: np.ndarray,
) -> np.ndarray:
    fx, fy = focal
    cx, cy = principal
    if cv2 is not None:
        camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        normalized = cv2.undistortPoints(
            pixels.reshape((-1, 1, 2)).astype(np.float64),
            cameraMatrix=camera_matrix,
            distCoeffs=dist,
        ).reshape((-1, 2))
        return normalized * np.array([fx, fy]) + np.array([cx, cy])
    pts = pixels.reshape((-1, 2)).astype(np.float64)
    xd = (pts[:, 0] - cx) / fx
    yd = (pts[:, 1] - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(10):
        px, py = _apply_brown_conrady(x, y, dist)
        x += xd - px
        y += yd - py
    return np.stack([x * fx + cx, y * fy + cy], axis=-1)


def _overscan_scale(
    resolution_wh: Tuple[int, int],
    focal: Tuple[float, float],
    principal: Tuple[float, float],
    dist: np.ndarray,
    safety_margin_px: float,
    max_scale: float,
) -> float:
    width, height = resolution_wh
    samples_x = np.linspace(0.0, width - 1.0, num=9, dtype=np.float64)
    samples_y = np.linspace(0.0, height - 1.0, num=9, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(samples_x, samples_y)
    undistorted = _undistorted_pixels(np.stack((grid_x, grid_y), axis=-1), focal, principal, dist)
    margin_x = max(0.0, -float(np.min(undistorted[:, 0])), float(np.max(undistorted[:, 0])) - (width - 1)) + safety_margin_px
    margin_y = max(0.0, -float(np.min(undistorted[:, 1])), float(np.max(undistorted[:, 1])) - (height - 1)) + safety_margin_px
    if margin_x <= 0.0 and margin_y <= 0.0:
        return 1.0
    scale = max(1.0 + 2.0 * margin_x / width, 1.0 + 2.0 * margin_y / height)
    return max(1.0, min(scale, max_scale))


def _remap_bilinear(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.remap(
            image, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    src_h, src_w = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int64)
    y0 = np.floor(map_y).astype(np.int64)
    x1, y1 = x0 + 1, y0 + 1
    wx = (map_x - x0).astype(np.float32)
    wy = (map_y - y0).astype(np.float32)
    valid = (map_x >= 0.0) & (map_x <= src_w - 1.0) & (map_y >= 0.0) & (map_y <= src_h - 1.0)
    x0c, x1c = np.clip(x0, 0, src_w - 1), np.clip(x1, 0, src_w - 1)
    y0c, y1c = np.clip(y0, 0, src_h - 1), np.clip(y1, 0, src_h - 1)
    if image.ndim == 3:
        wx, wy, valid = wx[..., None], wy[..., None], valid[..., None]
    out = (
        image[y0c, x0c].astype(np.float32) * (1.0 - wx) * (1.0 - wy)
        + image[y0c, x1c].astype(np.float32) * wx * (1.0 - wy)
        + image[y1c, x0c].astype(np.float32) * (1.0 - wx) * wy
        + image[y1c, x1c].astype(np.float32) * wx * wy
    )
    return np.where(valid, np.clip(np.rint(out), 0, 255), 0).astype(image.dtype)


def _distortion_maps(
    focal: Tuple[float, float],
    principal: Tuple[float, float],
    dist: np.ndarray,
    canvas_wh: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    canvas_w, canvas_h = canvas_wh
    grid_x, grid_y = np.meshgrid(np.arange(canvas_w, dtype=np.float64), np.arange(canvas_h, dtype=np.float64))
    undistorted = _undistorted_pixels(np.stack((grid_x, grid_y), axis=-1), focal, principal, dist)
    map_x = undistorted[:, 0].reshape((canvas_h, canvas_w)).astype(np.float32)
    map_y = undistorted[:, 1].reshape((canvas_h, canvas_w)).astype(np.float32)
    valid = (map_x >= -0.5) & (map_x <= canvas_w - 0.5) & (map_y >= -0.5) & (map_y <= canvas_h - 0.5)
    map_x[~valid] = -1.0
    map_y[~valid] = -1.0
    return map_x, map_y


class BaseRectifier:
    target: VirtualCameraTarget

    def rectify_array(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def virtual_intrinsic(self) -> np.ndarray:
        """Exact 3x3 virtual intrinsic matrix K_virtual matching rectified pixels."""
        return self.target.intrinsic_matrix()

    def rectify(self, image: Any) -> Any:
        try:
            from PIL import Image
            if isinstance(image, Image.Image):
                arr = np.asarray(image.convert("RGB"))
                return Image.fromarray(self.rectify_array(arr))
        except ImportError:
            pass
        return self.rectify_array(np.asarray(image))

    def rectify_with_intrinsic(self, image: Any) -> Tuple[Any, np.ndarray]:
        """Return `(rectified_image, K_virtual)` so 3D projection matrices stay exact."""
        return self.rectify(image), self.virtual_intrinsic()


class FThetaRectifier(BaseRectifier):
    def __init__(self, source: FThetaIntrinsics, target: VirtualCameraTarget) -> None:
        self.source = source
        self.target = target
        width, height = target.width, target.height
        focal = (target.fx, target.fy)
        dist = _distortion_vector(target.radial, target.tangential)
        has_distortion = bool(np.any(dist))

        scale = (
            _overscan_scale((width, height), focal, (target.cx, target.cy), dist, target.safety_margin_px, target.max_overscan_scale)
            if has_distortion else 1.0
        )
        canvas_w, canvas_h = (math.ceil(width * scale), math.ceil(height * scale)) if scale > 1.0 else (width, height)
        margin_x = round((canvas_w - width) / 2.0)
        margin_y = round((canvas_h - height) / 2.0)
        canvas_cx, canvas_cy = target.cx + margin_x, target.cy + margin_y

        grid_x, grid_y = np.meshgrid(np.arange(canvas_w, dtype=np.float64), np.arange(canvas_h, dtype=np.float64))
        rays = np.stack(((grid_x - canvas_cx) / target.fx, (grid_y - canvas_cy) / target.fy, np.ones_like(grid_x)), axis=-1)
        rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9)

        xy, z = rays[..., :2], rays[..., 2]
        xy_norm = np.linalg.norm(xy, axis=-1)
        theta = np.where(z > 0.0, np.arctan2(xy_norm, z), 0.0)
        radii = np.polynomial.polynomial.polyval(theta, np.asarray(source.fw_poly, dtype=np.float64))
        scales = np.divide(radii, xy_norm, out=np.zeros_like(radii), where=xy_norm > 1e-9)
        map_x = source.cx + xy[..., 0] * scales
        map_y = source.cy + xy[..., 1] * scales
        valid = (z > 0.0) & (map_x >= -0.5) & (map_x <= source.width - 0.5) & (map_y >= -0.5) & (map_y <= source.height - 0.5)
        self._map_x = np.where(valid, map_x, -1.0).astype(np.float32)
        self._map_y = np.where(valid, map_y, -1.0).astype(np.float32)
        self._distort_maps = _distortion_maps(focal, (canvas_cx, canvas_cy), dist, (canvas_w, canvas_h)) if has_distortion else None
        self._crop_yx = (margin_y, margin_x) if (canvas_w, canvas_h) != (width, height) else None
        self._resolution_hw = (height, width)

    def rectify_array(self, image: np.ndarray) -> np.ndarray:
        rectified = _remap_bilinear(image, self._map_x, self._map_y)
        if self._distort_maps is not None:
            rectified = _remap_bilinear(rectified, self._distort_maps[0], self._distort_maps[1])
        if self._crop_yx is not None:
            y0, x0 = self._crop_yx
            h, w = self._resolution_hw
            rectified = rectified[y0 : y0 + h, x0 : x0 + w]
        return rectified


class PinholeRectifier(BaseRectifier):
    def __init__(self, source: PinholeIntrinsics, target: VirtualCameraTarget) -> None:
        self.source = source
        self.target = target
        src_dist = _distortion_vector(source.radial, source.tangential)
        tgt_dist = _distortion_vector(target.radial, target.tangential)
        grid_x, grid_y = np.meshgrid(np.arange(target.width, dtype=np.float64), np.arange(target.height, dtype=np.float64))
        if np.any(tgt_dist):
            undist_tgt = _undistorted_pixels(
                np.stack((grid_x, grid_y), axis=-1), (target.fx, target.fy), (target.cx, target.cy), tgt_dist
            )
            nx = ((undist_tgt[:, 0] - target.cx) / target.fx).reshape((target.height, target.width))
            ny = ((undist_tgt[:, 1] - target.cy) / target.fy).reshape((target.height, target.width))
        else:
            nx = (grid_x - target.cx) / target.fx
            ny = (grid_y - target.cy) / target.fy
        dx, dy = _apply_brown_conrady(nx, ny, src_dist) if np.any(src_dist) else (nx, ny)
        map_x = source.fx * dx + source.cx
        map_y = source.fy * dy + source.cy
        valid = (map_x >= -0.5) & (map_x <= source.width - 0.5) & (map_y >= -0.5) & (map_y <= source.height - 0.5)
        self._map_x = np.where(valid, map_x, -1.0).astype(np.float32)
        self._map_y = np.where(valid, map_y, -1.0).astype(np.float32)

    def rectify_array(self, image: np.ndarray) -> np.ndarray:
        return _remap_bilinear(image, self._map_x, self._map_y)


def build_rectifier(source: Union[FThetaIntrinsics, PinholeIntrinsics], target: VirtualCameraTarget) -> BaseRectifier:
    if isinstance(source, FThetaIntrinsics):
        return FThetaRectifier(source, target)
    if isinstance(source, PinholeIntrinsics):
        return PinholeRectifier(source, target)
    raise TypeError(f"Unsupported source camera intrinsics: {type(source).__name__}")


class RectifierRegistry:
    def __init__(self, max_entries: int = 128) -> None:
        self._max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[tuple, BaseRectifier] = OrderedDict()

    def get(self, source: Union[FThetaIntrinsics, PinholeIntrinsics], target: VirtualCameraTarget) -> BaseRectifier:
        key = (source.cache_key(), target.cache_key())
        rectifier = self._cache.get(key)
        if rectifier is not None:
            self._cache.move_to_end(key)
            return rectifier
        rectifier = build_rectifier(source, target)
        self._cache[key] = rectifier
        if len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return rectifier


def _parse_target(spec: Mapping[str, Any]) -> VirtualCameraTarget:
    width, height = int(spec["width"]), int(spec["height"])
    radial = tuple(float(v) for v in spec.get("radial", ()))
    tangential = tuple(float(v) for v in spec.get("tangential", ()))
    if "hfov_deg" in spec and "fx" not in spec:
        return VirtualCameraTarget.from_fov(
            width, height, float(spec["hfov_deg"]), radial=radial, tangential=tangential,
            max_overscan_scale=float(spec.get("max_overscan_scale", 1.5)),
            safety_margin_px=float(spec.get("safety_margin_px", 2.0)),
        )
    fx = float(spec["fx"])
    return VirtualCameraTarget(
        width=width, height=height, fx=fx, fy=float(spec.get("fy", fx)),
        cx=float(spec.get("cx", (width - 1.0) / 2.0)), cy=float(spec.get("cy", (height - 1.0) / 2.0)),
        radial=radial, tangential=tangential,
        max_overscan_scale=float(spec.get("max_overscan_scale", 1.5)),
        safety_margin_px=float(spec.get("safety_margin_px", 2.0)),
    )


def _parse_source(model: str, spec: Mapping[str, Any]) -> Union[FThetaIntrinsics, PinholeIntrinsics]:
    kind = str(model).lower()
    width, height = int(spec["width"]), int(spec["height"])
    if kind == "ftheta":
        return FThetaIntrinsics(
            width=width, height=height, cx=float(spec["cx"]), cy=float(spec["cy"]),
            fw_poly=tuple(float(v) for v in spec["fw_poly"]),
            bw_poly=tuple(float(v) for v in spec.get("bw_poly", ())),
        )
    if kind == "pinhole":
        fx = float(spec["fx"])
        return PinholeIntrinsics(
            width=width, height=height, fx=fx, fy=float(spec.get("fy", fx)),
            cx=float(spec.get("cx", (width - 1.0) / 2.0)), cy=float(spec.get("cy", (height - 1.0) / 2.0)),
            radial=tuple(float(v) for v in spec.get("radial", ())),
            tangential=tuple(float(v) for v in spec.get("tangential", ())),
        )
    raise ValueError(f"Unsupported camera rectification model {model!r}; expected 'ftheta' or 'pinhole'")


def load_rectification_config(path: Path) -> Dict[str, BaseRectifier]:
    cfg_path = Path(path).expanduser().resolve()
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        import yaml
        raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Camera rectification config must be a mapping: {cfg_path}")
    default_target = _parse_target(raw["default_target"]) if "default_target" in raw else None
    cameras = raw.get("cameras")
    if not isinstance(cameras, Mapping):
        raise ValueError(f"Camera rectification config must contain a 'cameras' mapping: {cfg_path}")
    out: Dict[str, BaseRectifier] = {}
    for cam_name, entry in cameras.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid camera entry for {cam_name!r} in {cfg_path}")
        target = _parse_target(entry["target"]) if "target" in entry else default_target
        if target is None:
            raise ValueError(f"Camera {cam_name!r} has no 'target' and no 'default_target' is set")
        source = _parse_source(entry.get("model", "ftheta"), entry["source"])
        out[str(cam_name)] = build_rectifier(source, target)
    return out
