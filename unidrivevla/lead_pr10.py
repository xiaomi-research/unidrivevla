"""The LEAD PR10 coordinate and field contract (5fce121), shared by dataset and RPC."""

import math
import json
from pathlib import Path

import numpy as np

VIEWS = ("front_left", "front", "front_right")
COMMANDS = ("left", "right", "straight", "lane_follow", "change_lane_left", "change_lane_right")
MAP_TYPES = ("Broken", "Solid", "SolidSolid", "Center")
LIDAR_TO_EGO = np.eye(4)
LIDAR_TO_EGO[:2, :2] = [[0, 1], [-1, 0]]
SPARSE4D_TO_CARLA = np.eye(4, dtype=np.float32)
SPARSE4D_TO_CARLA[:2, :2] = [[0, 1], [1, 0]]
NAV_FIELDS = ("target_point_previous", "target_point", "target_point_next")


def motion_anchor_path(path):
    """Validate the PR10 v15 object-motion anchor before constructing the head."""
    path = Path(path)
    anchors = np.load(path, mmap_mode="r", allow_pickle=False)
    shape = (9, 6, 8, 2)
    if anchors.shape != shape or not np.isfinite(anchors).all():
        raise ValueError(f"LEAD motion anchor must contain finite {shape} offsets: {path}")
    if not anchors[[0, 1, 2, 3, 7]].any(axis=(1, 2, 3)).all():
        raise ValueError(f"LEAD motion anchor has an all-zero dynamic class: {path}")
    with path.with_suffix(".json").open(encoding="utf-8") as stream:
        if json.load(stream).get("shape") != list(shape):
            raise ValueError(f"LEAD motion anchor metadata disagrees with {shape}: {path}")
    return str(path)

LEAD_CAMERA_CALIBRATION = {
    1: {
        "pos": [0.1, -0.35, 2.25],
        "rot": [0.0, 0.0, -54.5],
        "width": 384,
        "height": 384,
        "cropped_height": 384,
        "fov": 60,
    },
    2: {
        "pos": [0.35, 0.0, 2.25],
        "rot": [0.0, 0.0, 0.0],
        "width": 384,
        "height": 384,
        "cropped_height": 384,
        "fov": 60,
    },
    3: {
        "pos": [0.1, 0.35, 2.25],
        "rot": [0.0, 0.0, 54.5],
        "width": 384,
        "height": 384,
        "cropped_height": 384,
        "fov": 60,
    },
}


def pr10_camera(view, image, position, yaw_degrees, fov):
    """PR10 pinhole camera to Sparse4D, using the released extrinsic convention."""
    if image.shape != (384, 384, 3) or image.dtype != np.uint8:
        raise ValueError(f"PR10 LEAD {view} must be a 384x384 RGB image")
    fov = float(fov)
    if not 0 < fov < 180:
        raise ValueError(f"invalid LEAD camera field of view: {fov}")
    yaw = math.radians(float(yaw_degrees))
    c, s = math.cos(yaw), math.sin(yaw)
    camera_to_pr10 = np.eye(4, dtype=np.float32)
    camera_to_pr10[:3, :3] = [[-s, 0, c], [c, 0, s], [0, -1, 0]]
    camera_to_pr10[:3, 3] = position
    focal = 192 / math.tan(math.radians(fov) / 2)
    intrinsic = np.array([[focal, 0, 192], [0, focal, 192], [0, 0, 1]], dtype=np.float32)
    return dict(view=view, image=image, intrinsic=intrinsic,
                sensor2ego=SPARSE4D_TO_CARLA @ camera_to_pr10, size=(384, 384))


