"""Torch-free JSON/HTTP boundary for the official LEAD CARLA agent and model server."""

import base64
import ipaddress
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

from unidrivevla.lead_pr10 import COMMANDS, NAV_FIELDS, VIEWS as LEAD_CAMERA_VIEWS

LEAD_PROTOCOL = "unidrivevla.lead.pr10.v2"
MAX_REQUEST_BYTES = 128 * 1024 * 1024
MAX_TOTAL_IMAGE_PIXELS = 24 * 1024 * 1024
LEAD_CAMERA_COUNT = 3
LEAD_HORIZON = 8
LEAD_POSE_INTERVAL_S = 0.25
LEAD_INPUT_HZ = 20
LEAD_TEMPORAL_RING_SIZE = int(LEAD_INPUT_HZ * LEAD_POSE_INTERVAL_S)
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _matrix(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if (array.shape != shape or not np.isfinite(array).all()
            or np.any(np.abs(array) > _FLOAT32_MAX)):
        raise ValueError(f"{name} must be a finite {shape[0]}x{shape[1]} array")
    return array


def _rigid(value, name):
    matrix = _matrix(value, (4, 4), name)
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or np.linalg.det(rotation) < 0.99):
        raise ValueError(f"{name} is not a rigid transform")
    return matrix


def _finite(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all() or (np.abs(array) > _FLOAT32_MAX).any():
        raise ValueError(f"LEAD {name} must be finite with shape {shape}")
    return array


def encode_request(features, ego2global, timestamp, command=None):
    """Send measured inputs and route-planner targets, without future labels."""
    command = features.get("command") if command is None else command
    if command not in COMMANDS:
        raise ValueError("PR10 LEAD requires a six-way navigation command")
    timestamp = float(timestamp)
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp must be finite nonnegative seconds")
    pose = _rigid(ego2global, "ego2global")
    status = _finite(features.get("ego_status"), (6,), "ego_status")
    navigation = {key: _finite(features.get(key), (2,), key).tolist() for key in NAV_FIELDS}
    cameras = features.get("cameras")
    if not isinstance(cameras, dict) or set(cameras) != set(LEAD_CAMERA_VIEWS):
        raise ValueError(f"LEAD requires calibrated cameras {list(LEAD_CAMERA_VIEWS)}")

    packed = {}
    total_pixels = 0
    for view in LEAD_CAMERA_VIEWS:
        camera = cameras[view]
        image = np.asarray(camera["image"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"LEAD {view} image must be RGB uint8 HxWx3")
        height, width = image.shape[:2]
        if (height, width) != (384, 384):
            raise ValueError(f"PR10 LEAD {view} image must be 384x384")
        total_pixels += height * width
        if total_pixels > MAX_TOTAL_IMAGE_PIXELS:
            raise ValueError("LEAD total camera pixels exceed the protocol bound")
        intrinsic = _matrix(camera["intrinsic"], (3, 3), f"{view} intrinsic")
        if (intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
                or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-5)):
            raise ValueError(f"LEAD {view} intrinsic is not a calibrated pinhole matrix")
        sensor2ego = _rigid(camera["sensor2ego"], f"{view} sensor2ego")
        packed[view] = {
            "shape": [height, width, 3],
            "rgb": base64.b64encode(np.ascontiguousarray(image).tobytes()).decode("ascii"),
            "intrinsic": intrinsic.tolist(),
            "sensor2ego": sensor2ego.tolist(),
        }
    payload = {
        "protocol": LEAD_PROTOCOL,
        "pose_interval_s": LEAD_POSE_INTERVAL_S,
        "timestamp": timestamp,
        "command": command,
        "ego2global": pose.tolist(),
        "ego_status": status.tolist(),
        **navigation,
        "cameras": packed,
    }
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("LEAD JSON request exceeds 128 MiB")
    return body


def decode_request(payload):
    """Strictly validate the server-side LEAD schema and decode lossless RGB bytes."""
    if not isinstance(payload, dict) or set(payload) != {
        "protocol", "pose_interval_s", "timestamp", "command", "ego2global", "ego_status", "cameras", *NAV_FIELDS,
    }:
        raise ValueError("LEAD request has missing or unsupported fields")
    if (payload["protocol"] != LEAD_PROTOCOL or payload["command"] not in COMMANDS
            or float(payload["pose_interval_s"]) != LEAD_POSE_INTERVAL_S):
        raise ValueError("unsupported LEAD protocol or command")
    timestamp = float(payload["timestamp"])
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp must be finite nonnegative seconds")
    pose = _rigid(payload["ego2global"], "ego2global")
    raw_cameras = payload["cameras"]
    if not isinstance(raw_cameras, dict) or set(raw_cameras) != set(LEAD_CAMERA_VIEWS):
        raise ValueError("LEAD request must contain all three calibrated PR10 camera views")

    cameras = {}
    total_pixels = 0
    for view in LEAD_CAMERA_VIEWS:
        item = raw_cameras[view]
        if not isinstance(item, dict) or set(item) != {"shape", "rgb", "intrinsic", "sensor2ego"}:
            raise ValueError(f"LEAD {view} camera has missing or unsupported fields")
        shape = item["shape"]
        if (not isinstance(shape, list) or shape != [384, 384, 3]
                or any(type(dim) is not int for dim in shape)):
            raise ValueError(f"LEAD {view} image shape is invalid or oversized")
        total_pixels += shape[0] * shape[1]
        if total_pixels > MAX_TOTAL_IMAGE_PIXELS:
            raise ValueError("LEAD total camera pixels exceed the protocol bound")
        encoded = item["rgb"]
        if not isinstance(encoded, str) or len(encoded) > ((shape[0] * shape[1] * 3 + 2) // 3) * 4 + 8:
            raise ValueError(f"LEAD {view} image encoding exceeds its shape bound")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"LEAD {view} image is not valid base64") from exc
        if len(raw) != shape[0] * shape[1] * 3:
            raise ValueError(f"LEAD {view} image byte count does not match its shape")
        image = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
        intrinsic = _matrix(item["intrinsic"], (3, 3), f"{view} intrinsic")
        if (intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
                or not np.allclose(intrinsic[2], [0, 0, 1], atol=1e-5)):
            raise ValueError(f"LEAD {view} intrinsic is invalid")
        cameras[view] = {
            "image": image,
            "intrinsic": intrinsic,
            "sensor2ego": _rigid(item["sensor2ego"], f"{view} sensor2ego"),
            "size": (shape[1], shape[0]),
        }
    return {
        "cameras": cameras,
        "ego2global": pose,
        "timestamp": timestamp,
        "command": payload["command"],
        "ego_status": _finite(payload["ego_status"], (6,), "ego_status").astype(np.float32),
        **{key: _finite(payload[key], (2,), key).astype(np.float32) for key in NAV_FIELDS},
    }


PLAN_SHAPES = {
    "traj": (8, 2),
    "pred_route": (10, 2),
    "pred_waypoints": (8, 2),
    "pred_target_speed_logits": (8,),
    "pred_target_speed_distribution": (8,),
    "pred_target_speed_scalar": (),
}


def _plan_fields(payload):
    if not isinstance(payload, dict) or set(payload) != set(PLAN_SHAPES):
        raise ValueError("PR10 LEAD plan is missing model outputs")
    plan = {key: _finite(payload[key], shape, key) for key, shape in PLAN_SHAPES.items()}
    prob = plan["pred_target_speed_distribution"]
    if (prob < 0).any() or not np.isclose(prob.sum(), 1.0, atol=1e-4) or plan["pred_target_speed_scalar"] < 0:
        raise ValueError("invalid PR10 LEAD speed prediction")
    return plan


def encode_plan(outputs):
    plan = {key: val.tolist() for key, val in _plan_fields(outputs).items()}
    return json.dumps({"pose_interval_s": LEAD_POSE_INTERVAL_S, **plan},
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_plan(payload):
    if not isinstance(payload, dict) or payload.get("pose_interval_s") != LEAD_POSE_INTERVAL_S:
        raise ValueError("unsupported PR10 LEAD inference response interval")
    return _plan_fields({key: val for key, val in payload.items() if key != "pose_interval_s"})


class LeadHTTPClient:
    """Single-client synchronous HTTP transport; inference requests are never retried."""

    def __init__(self, server_url, timeout=60.0):
        parts = urlsplit(str(server_url))
        if (parts.scheme not in {"http", "https"} or not parts.netloc or parts.username or parts.password
                or parts.path not in {"", "/"} or parts.query or parts.fragment):
            raise ValueError("LEAD server_url must be an http(s) origin without credentials, path, query, or fragment")
        host = parts.hostname or ""
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = host.lower() == "localhost"
        if not is_loopback and parts.scheme != "https":
            raise ValueError("non-loopback LEAD inference servers require HTTPS")
        self.origin = f"{parts.scheme}://{parts.netloc}"
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("LEAD HTTP timeout must be positive and finite")

    def _post(self, path, body=b""):
        request = Request(self.origin + path, data=body, method="POST",
                          headers={"Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(MAX_REQUEST_BYTES + 1)
                if len(raw) > MAX_REQUEST_BYTES:
                    raise ValueError("LEAD server response exceeds 128 MiB")
                if response.status != 200:
                    raise RuntimeError(f"LEAD server returned HTTP {response.status}")
                if response.headers.get_content_type().lower() != "application/json":
                    raise ValueError("LEAD server response Content-Type must be application/json")
                return json.loads(raw, parse_constant=_reject_json_constant)
        except HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", "replace")
            raise RuntimeError(f"LEAD server returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"could not reach LEAD inference server: {exc.reason}") from exc

    def reset(self):
        response = self._post("/reset")
        if response is not True:
            raise RuntimeError("LEAD server did not confirm episode reset")

    def predict(self, features, ego2global, timestamp, command=None):
        body = encode_request(features, ego2global, timestamp, command)
        return decode_plan(self._post("/infer", body))


def _reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r} is not allowed")
