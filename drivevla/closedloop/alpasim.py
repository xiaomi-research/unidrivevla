"""AlpaSim (NVIDIA) gRPC egodriver adapter built on UniDriveVLA's `PolicyRuntime`.

Lazy-imports `grpc` and `alpasim_grpc` inside `build_alpasim_servicer` / `serve_alpasim` so
pure geometry/routing helpers and camera decoding remain testable without gRPC installed.

When camera rectification (`drivevla.data.camera_rectification`) is configured, each incoming
fisheye JPEG is rectified through `rectifier.rectify_with_intrinsic()` so UniDriveVLA's 3D
Sparse4D camera projection receives both the undistorted RGB pixels and the exact `K_virtual`.
"""

from __future__ import annotations

from concurrent import futures
import io
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_PORT = 6789
POSE_INTERVAL_US = 500_000
MIN_LOOKAHEAD_M = 10.0

# Canonical ego command order matching `drivevla.data.sample.COMMANDS[:3]`
ALPASIM_COMMANDS: Tuple[str, str, str] = ("left", "straight", "right")

# PhysicalAI-AV logical camera ids -> canonical UniDriveVLA views (mirrors `data/physicalai.py`)
PHYSICALAI_CAMERAS: Dict[str, str] = {
    "camera_front_wide_120fov": "front",
    "camera_front_tele_30fov": "front_tele",
    "camera_cross_left_120fov": "front_left",
    "camera_cross_right_120fov": "front_right",
    "camera_rear_left_70fov": "back_left",
    "camera_rear_right_70fov": "back_right",
    "camera_rear_tele_30fov": "back",
}


def quaternion_yaw(quat_wxyz: Tuple[float, float, float, float]) -> float:
    """Extract yaw angle (radians) from a `(w, x, y, z)` unit quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pose_to_matrix(
    x: float,
    y: float,
    z: float,
    quat_wxyz: Tuple[float, float, float, float],
) -> np.ndarray:
    """Build a rigid `(4, 4)` float64 transform matrix from translation and `(w, x, y, z)` quaternion."""
    w, qx, qy, qz = (float(v) for v in quat_wxyz)
    norm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    if norm <= 1e-12:
        raise ValueError("Quaternion must be non-zero")
    w, qx, qy, qz = w / norm, qx / norm, qy / norm, qz / norm
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    mat[0, 1] = 2.0 * (qx * qy - qz * w)
    mat[0, 2] = 2.0 * (qx * qz + qy * w)
    mat[1, 0] = 2.0 * (qx * qy + qz * w)
    mat[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    mat[1, 2] = 2.0 * (qy * qz - qx * w)
    mat[2, 0] = 2.0 * (qx * qz - qy * w)
    mat[2, 1] = 2.0 * (qy * qz + qx * w)
    mat[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    mat[:3, 3] = (float(x), float(y), float(z))
    return mat


def route_command_name(
    waypoints: np.ndarray,
    distance: float,
    *,
    turn_threshold_m: float = 2.0,
) -> str:
    """Determine canonical UniDriveVLA driving command (`left`/`straight`/`right`) at arc-length `distance` ahead."""
    pts = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
    ahead = pts[pts[:, 0] > 0.0]
    if len(ahead) == 0:
        return "straight"
    diffs = np.diff(np.vstack([np.zeros((1, 2), dtype=np.float64), ahead]), axis=0)
    arc = np.cumsum(np.linalg.norm(diffs, axis=1))
    idx = min(int(np.searchsorted(arc, float(distance))), len(ahead) - 1)
    lateral_y = float(ahead[idx, 1])
    if lateral_y >= turn_threshold_m:
        return "left"
    if lateral_y <= -turn_threshold_m:
        return "right"
    return "straight"


def route_command(
    waypoints: np.ndarray,
    distance: float,
    *,
    turn_threshold_m: float = 2.0,
) -> int:
    """Index into `ALPASIM_COMMANDS` (`0=left, 1=straight, 2=right`) at `distance` metres ahead."""
    return ALPASIM_COMMANDS.index(route_command_name(waypoints, distance, turn_threshold_m=turn_threshold_m))


def ego_to_world_poses(poses_ego: np.ndarray, origin_xyyaw: np.ndarray) -> np.ndarray:
    """Transform `(T, 2)` or `(T, 3)` ego-frame poses to `(T, 3)` global `(x, y, yaw)` poses."""
    arr = np.asarray(poses_ego, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected (T, >=2) ego trajectory, got shape {arr.shape}")
    if len(arr) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    ox, oy, oyaw = (float(v) for v in np.asarray(origin_xyyaw, dtype=np.float64).reshape(3))
    c, s = math.cos(oyaw), math.sin(oyaw)
    gx = ox + c * arr[:, 0] - s * arr[:, 1]
    gy = oy + s * arr[:, 0] + c * arr[:, 1]
    if arr.shape[1] >= 3:
        gyaw = (oyaw + arr[:, 2] + math.pi) % (2.0 * math.pi) - math.pi
    else:
        prev_xy = np.vstack([np.zeros((1, 2), dtype=np.float64), arr[:-1, :2]])
        delta = arr[:, :2] - prev_xy
        local_yaw = np.zeros(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            if math.hypot(float(delta[i, 0]), float(delta[i, 1])) > 1e-4:
                local_yaw[i] = math.atan2(float(delta[i, 1]), float(delta[i, 0]))
            elif i > 0:
                local_yaw[i] = local_yaw[i - 1]
        gyaw = (oyaw + local_yaw + math.pi) % (2.0 * math.pi) - math.pi
    return np.column_stack([gx, gy, gyaw])


def decode_camera_observation(
    payload: Any,
    *,
    view: str,
    rectifiers: Optional[Mapping[str, Any]] = None,
    default_intrinsic: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Decode JPEG bytes via PIL RGB and optionally rectify with exact virtual `K` preservation."""
    if isinstance(payload, tuple):
        logical_id, raw = payload
    else:
        logical_id, raw = view, payload
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    rectifier = None
    if rectifiers:
        rectifier = rectifiers.get(logical_id) or rectifiers.get(view)
    if rectifier is not None:
        if hasattr(rectifier, "rectify_with_intrinsic"):
            rect_img, k_virt = rectifier.rectify_with_intrinsic(img)
            return np.asarray(rect_img, dtype=np.uint8), np.asarray(k_virt, dtype=np.float64)
        rect_img = rectifier.rectify(img)
        k_virt = rectifier.intrinsic_matrix() if hasattr(rectifier, "intrinsic_matrix") else default_intrinsic
        return np.asarray(rect_img, dtype=np.uint8), (None if k_virt is None else np.asarray(k_virt, dtype=np.float64))
    return np.asarray(img, dtype=np.uint8), (None if default_intrinsic is None else np.asarray(default_intrinsic, dtype=np.float64))


class AlpaSimSession:
    """Per-rollout state holding latest camera observations, route waypoints, ego pose, and runtime."""

    def __init__(self, runtime: Any):
        self.runtime = runtime
        self.images: Dict[str, Tuple[str, bytes]] = {}
        self.route: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self.pose: Any = None
        self.state: Any = None


def build_alpasim_servicer(
    runtime_factory: Callable[[], Any],
    *,
    rectifiers: Optional[Mapping[str, Any]] = None,
    calibrations: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Any:
    """Construct an `alpasim_grpc` `EgodriverServiceServicer` backed by UniDriveVLA's `PolicyRuntime`."""
    try:
        from alpasim_grpc import API_VERSION_MESSAGE
        from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc
    except ImportError as exc:
        raise ImportError(
            "AlpaSim serving requires `grpcio` and `alpasim_grpc` installed in the runtime environment"
        ) from exc

    def _pose_at(x: float, y: float, z: float, yaw: float, timestamp_us: int):
        return common_pb2.PoseAtTime(
            pose=common_pb2.Pose(
                vec=common_pb2.Vec3(x=x, y=y, z=z),
                quat=common_pb2.Quat(w=math.cos(yaw / 2.0), x=0.0, y=0.0, z=math.sin(yaw / 2.0)),
            ),
            timestamp_us=int(timestamp_us),
        )

    rect_map = dict(rectifiers) if rectifiers else {}
    calib_map = {str(k): dict(v) for k, v in (calibrations or {}).items()}

    class AlpaSimEgoDriver(egodriver_pb2_grpc.EgodriverServiceServicer):
        def __init__(self):
            self._lock = threading.Lock()
            self._sessions: Dict[str, AlpaSimSession] = {}
            self._unknown_cams = set()
            self._base_runtime = runtime_factory()
            profile = self._base_runtime.profile
            self.horizon_s = float(profile.horizon * profile.pose_interval)
            self.pose_interval_us = int(round(float(profile.pose_interval) * 1_000_000))

        def start_session(self, request, context):
            runtime = runtime_factory()
            runtime.reset()
            self._sessions[request.session_uuid] = AlpaSimSession(runtime)
            return common_pb2.SessionRequestStatus()

        def close_session(self, request, context):
            self._sessions.pop(request.session_uuid, None)
            return common_pb2.Empty()

        def submit_image_observation(self, request, context):
            image = request.camera_image
            view = PHYSICALAI_CAMERAS.get(image.logical_id)
            if view is not None:
                self._sessions[request.session_uuid].images[view] = (image.logical_id, image.image_bytes)
            elif image.logical_id not in self._unknown_cams:
                self._unknown_cams.add(image.logical_id)
                logger.warning("AlpaSim camera %s has no canonical UniDriveVLA view; ignoring", image.logical_id)
            return common_pb2.Empty()

        def submit_egomotion_observation(self, request, context):
            session = self._sessions[request.session_uuid]
            for at in request.trajectory.poses:
                q = at.pose.quat
                pose_mat = pose_to_matrix(at.pose.vec.x, at.pose.vec.y, at.pose.vec.z, (q.w, q.x, q.y, q.z))
                session.runtime.history.history(at.timestamp_us * 1e-6, pose_mat)
                session.pose = at
            if request.dynamic_states:
                session.state = request.dynamic_states[-1]
            return common_pb2.Empty()

        def submit_route(self, request, context):
            self._sessions[request.session_uuid].route = np.array(
                [[w.x, w.y] for w in request.route.waypoints], dtype=np.float64
            ).reshape(-1, 2)
            return common_pb2.Empty()

        def submit_recording_ground_truth(self, request, context):
            return common_pb2.Empty()

        def drive(self, request, context):
            session = self._sessions[request.session_uuid]
            if session.pose is None or "front" not in session.images:
                return egodriver_pb2.DriveResponse()

            required_views = list(session.runtime.profile.cameras)
            if any(view not in session.images for view in required_views):
                return egodriver_pb2.DriveResponse()

            cameras_payload: Dict[str, Dict[str, Any]] = {}
            for view in required_views:
                calib = calib_map.get(view, {})
                default_k = calib.get("intrinsic")
                sensor2ego = calib.get("sensor2ego")
                if sensor2ego is None:
                    sensor2ego = np.eye(4, dtype=np.float64)
                rgb, k_mat = decode_camera_observation(
                    session.images[view],
                    view=view,
                    rectifiers=rect_map,
                    default_intrinsic=default_k,
                )
                if k_mat is None:
                    h, w = rgb.shape[:2]
                    f = float(w)
                    k_mat = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                cameras_payload[view] = {
                    "image": rgb,
                    "intrinsic": np.asarray(k_mat, dtype=np.float64),
                    "sensor2ego": np.asarray(sensor2ego, dtype=np.float64),
                }

            vel = np.full(3, np.nan, dtype=np.float32)
            acc = np.full(3, np.nan, dtype=np.float32)
            ang = np.full(3, np.nan, dtype=np.float32)
            speed = 0.0
            if session.state is not None:
                vx = float(session.state.linear_velocity.x)
                vy = float(session.state.linear_velocity.y)
                vz = float(getattr(session.state.linear_velocity, "z", 0.0))
                vel = np.array([vx, vy, vz], dtype=np.float32)
                acc = np.array([
                    float(session.state.linear_acceleration.x),
                    float(session.state.linear_acceleration.y),
                    float(getattr(session.state.linear_acceleration, "z", 0.0)),
                ], dtype=np.float32)
                speed = math.hypot(vx, vy)

            command = route_command_name(session.route, max(speed * self.horizon_s, MIN_LOOKAHEAD_M))
            current = session.pose.pose
            q = current.quat
            ego2global = pose_to_matrix(current.vec.x, current.vec.y, current.vec.z, (q.w, q.x, q.y, q.z))
            with self._lock:
                poses_ego = session.runtime.predict(
                    cameras=cameras_payload,
                    ego2global=ego2global,
                    timestamp=request.time_now_us * 1e-6,
                    command=command,
                    ego_velocity=vel,
                    ego_acceleration=acc,
                    ego_angular_velocity=ang,
                )
            origin = np.array([current.vec.x, current.vec.y, quaternion_yaw((q.w, q.x, q.y, q.z))], dtype=np.float64)
            world_poses = ego_to_world_poses(poses_ego, origin)
            trajectory = [session.pose] + [
                _pose_at(
                    float(x), float(y), float(current.vec.z), float(yaw),
                    int(request.time_now_us) + self.pose_interval_us * (k + 1),
                )
                for k, (x, y, yaw) in enumerate(world_poses)
            ]
            return egodriver_pb2.DriveResponse(trajectory=common_pb2.Trajectory(poses=trajectory))

        def get_version(self, request, context):
            return common_pb2.VersionId(version_id="drivevla", git_hash="", grpc_api_version=API_VERSION_MESSAGE)

    return AlpaSimEgoDriver()


def serve_alpasim(
    runtime_factory: Callable[[], Any],
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    rectify_config: Optional[Path] = None,
    calibrations: Optional[Mapping[str, Mapping[str, Any]]] = None,
    max_workers: int = 8,
) -> None:
    """Start the AlpaSim gRPC EgodriverService server (honors `ALPASIM_DRIVER_HOST/PORT/RECTIFY_CONFIG`)."""
    try:
        import grpc
        from alpasim_grpc.v0 import egodriver_pb2_grpc
    except ImportError as exc:
        raise ImportError(
            "AlpaSim serving requires `grpcio` and `alpasim_grpc` installed in the runtime environment"
        ) from exc

    resolved_host = os.environ.get("ALPASIM_DRIVER_HOST") or host
    resolved_port = int(os.environ.get("ALPASIM_DRIVER_PORT") or port or DEFAULT_PORT)
    rect_path = os.environ.get("ALPASIM_RECTIFY_CONFIG") or (str(rectify_config) if rectify_config else None)
    rectifiers = None
    if rect_path:
        from drivevla.data.camera_rectification import load_rectification_config
        rectifiers = load_rectification_config(Path(rect_path))
        logger.info("AlpaSim camera rectification enabled for %s from %s", sorted(rectifiers), rect_path)

    servicer = build_alpasim_servicer(runtime_factory, rectifiers=rectifiers, calibrations=calibrations)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=int(max_workers)))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(servicer, server)
    server.add_insecure_port(f"{resolved_host}:{resolved_port}")
    server.start()
    logger.info("AlpaSim egodriver listening on %s:%d", resolved_host, resolved_port)
    server.wait_for_termination()


def main(argv: Optional[Any] = None) -> int:
    import argparse
    from drivevla.serve import load_runtime

    parser = argparse.ArgumentParser(description="Serve a UniDriveVLA checkpoint through AlpaSim gRPC EgodriverService")
    parser.add_argument("--profile", default="nuscenes")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vlm-path", default=None)
    parser.add_argument("--checkpoint-frame", choices=("ego", "lidar"), default=None)
    parser.add_argument("--with-motion", action="store_true", default=None)
    parser.add_argument("--flow-noise-temperature", type=float, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--rectify-config", type=Path, default=None)
    args = parser.parse_args(argv)

    def _make_runtime():
        return load_runtime(
            profile=args.profile,
            checkpoint=args.checkpoint,
            device=args.device,
            with_motion=args.with_motion,
            vlm_path=args.vlm_path,
            checkpoint_frame=args.checkpoint_frame,
            flow_noise_temperature=args.flow_noise_temperature,
        )

    serve_alpasim(_make_runtime, host=args.host, port=args.port, rectify_config=args.rectify_config)
    return 0
