"""Read LEAD infos and B2D-format maps without MMCV."""

import bisect
import json
import os
import pickle
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from drivevla.data.bench2drive import (
    connect_lanes,
    get_town_map_index,
    in_range,
    near_town_lanes,
    nearby_trigger_indices,
    to_lidar,
)


from drivevla.data.lead_contract import COMMANDS, LIDAR_TO_EGO, MAP_TYPES, NAV_FIELDS, VIEWS, lead_camera


PERTURBED = ("lidar2global", "gt_boxes", "ego_status", "ego_status_mask",
             *NAV_FIELDS, "gt_ego_fut_trajs_4hz", "gt_ego_fut_masks_4hz", "gt_route")
INFO_VERSIONS = (14, 15)


def _under(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"LEAD path escapes its declared root: {name}")
    return path


def _load_pickle(path):
    # These files must be local outputs of the trusted annotation generator.
    with open(path, "rb") as stream:
        return pickle.load(stream)


class Infos:
    def __init__(self, path, expected_version=None):
        path = Path(path).resolve()
        payload = _load_pickle(path)
        self.root = path.parent
        self.cache = OrderedDict()
        self.shards = None
        self.version = expected_version
        if isinstance(payload, list):
            self.rows = payload
            self.folders = [row["folder"] for row in self.rows]
            self.frames = [row["frame_idx"] for row in self.rows]
        else:
            if payload.get("lead_sharded_infos_version") != 1:
                raise ValueError(f"unsupported LEAD infos format: {path}")
            self.shards = payload["shards"]
            self.ends = np.cumsum([int(shard["length"]) for shard in self.shards]).tolist()
            names = payload["folder_names"]
            self.folders = [names[i] for i in payload["folder_ids"]]
            self.frames = payload["frame_idxs"]
            if (len(self.frames) != len(self.folders) or not self.ends or self.ends[-1] != len(self.folders)
                    or len(self.folders) != int(payload["num_samples"])):
                raise ValueError(f"invalid LEAD shard index: {path}")
        if not self.folders:
            raise ValueError(f"no samples in LEAD infos: {path}")
        self.version = self[0]["lead_stage1_infos_version"]

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, index):
        if self.shards is None:
            row = self.rows[index]
        else:
            row = self._sharded_row(index)
        version = row.get("lead_stage1_infos_version")
        if (version not in INFO_VERSIONS or self.version is not None and version != self.version
                or row.get("perception_coord_system") != "sparse4d_lateral_forward"
                or row.get("planning_coord_system") != "lead_forward_lateral"):
            expected = INFO_VERSIONS if self.version is None else self.version
            raise ValueError(f"expected LEAD infos version {expected} with native coordinates; "
                             f"row {index} has version {version!r}")
        return row

    def _sharded_row(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.ends, index)
        if shard not in self.cache:
            spec = self.shards[shard]
            rows = _load_pickle(_under(self.root, spec["file"]))
            if len(rows) != int(spec["length"]):
                raise ValueError(f"incorrect length in LEAD shard {spec['file']}")
            self.cache[shard] = rows
            max_cached = max(1, int(os.environ.get("LEAD_INFO_SHARD_CACHE_SIZE", "32")))
            if len(self.cache) > max_cached:
                self.cache.popitem(last=False)
        self.cache.move_to_end(shard)
        return self.cache[shard][index - (self.ends[shard - 1] if shard else 0)]


def _map_lines(town, world2lidar):
    origin = np.linalg.inv(world2lidar)[:2, 3]
    town_idx = get_town_map_index(town)
    near = near_town_lanes(town, origin, 50.0)
    lane_points = town_idx["lane_points"]
    lane_types = town["lane_types"]
    lane_topos = town["lane_topos"]
    lane_ids = town["lane_ids"]
    lines = []
    for kind in MAP_TYPES:
        chains, ids, targets = [], [], []
        for i in near:
            if lane_types[i] != kind:
                continue
            points = lane_points[i]
            if kind == "Center":
                chains.append([points])
            else:
                for target in lane_topos[i]:
                    chains.append([points])
                    ids.append([lane_ids[i]])
                    targets.append(target)
        if chains and kind != "Center":
            chains = connect_lanes(chains, ids, targets)
        for chain in chains:
            xy = to_lidar(np.concatenate(chain), world2lidar)
            edge = np.diff(np.r_[False, in_range(xy), False].astype(np.int8))
            lines.extend((kind, xy[a:b]) for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1))
                         if b - a > 1)
    trig_arrs = town_idx["trig_arrs"]
    trig_types = town["trigger_volumes_types"]
    for i in nearby_trigger_indices(town, origin, world2lidar):
        kind = trig_types[i]
        pts = trig_arrs[i]
        if kind in MAP_TYPES and len(pts) > 1:
            xy = to_lidar(pts, world2lidar)
            if in_range(xy).all():
                lines.append((kind, np.r_[xy, xy[:1]]))
    return lines


def _timed_trajectory(row):
    delta = np.asarray(row["gt_ego_fut_trajs_4hz"], dtype=np.float32)
    mask = np.asarray(row["gt_ego_fut_masks_4hz"], dtype=np.float32)
    if delta.shape != (8, 2) or mask.shape != (8,) or not (np.isfinite(delta).all() and np.isfinite(mask).all()):
        raise ValueError("LEAD 4 Hz trajectory and mask must have shape [8, 2] and [8]")
    xy = delta.cumsum(axis=0) * np.array([1, -1], dtype=np.float32)
    yaw = np.arctan2(-delta[:, 1], delta[:, 0])
    return np.column_stack((xy, yaw)), mask


class LeadInfosDataset:
    def __init__(self, info_path, data_root, map_path, perturbation_probability=0.0, *,
                 expected_infos_version=None, with_motion=False, appearance_probability=0.0):
        self.infos = Infos(info_path, expected_infos_version)
        self.data_root = Path(data_root).expanduser().resolve()
        self.maps = _load_pickle(map_path)
        self.with_motion = with_motion
        if with_motion and self.infos.version != 15:
            raise ValueError("LEAD 4 Hz object-motion training requires v15 infos")
        self.perturbation_probability = float(perturbation_probability)
        if not 0 <= self.perturbation_probability <= 1:
            raise ValueError("LEAD perturbation_probability must be in [0, 1]")
        if not 0 <= appearance_probability <= 1:
            raise ValueError("LEAD appearance_probability must be in [0, 1]")
        self.appearance = _tfv6_augmenter(appearance_probability) if appearance_probability else None
        self._index = None

    def __len__(self):
        return len(self.infos)

    def sequences(self):
        groups = []
        previous = None
        for i, folder in enumerate(self.infos.folders):
            if folder != previous:
                groups.append([])
            groups[-1].append(i)
            previous = folder
        return groups

    @staticmethod
    def _token(row):
        return f"{row['folder']}:{row['frame_idx']}"

    def __getitem__(self, index):
        row = self.infos[index]
        token = self._token(row)
        if self.perturbation_probability and np.random.random() < self.perturbation_probability:
            fields = (*PERTURBED, "gt_agent_fut_trajs") if self.with_motion else PERTURBED
            row = {**row, **{key: row[key + "_perturbed"] for key in fields},
                   "image_path": row["perturbed_image_path"]}
        path = _under(self.data_root, row["image_path"])
        strip = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if strip is None or strip.shape != (384, 1152, 3):
            raise ValueError(f"LEAD requires its 384x1152 RGB strip: {path}")
        if self.appearance is not None:
            strip = self.appearance(image=strip)
        calib = row["sensor_information"]["camera_calibration"]
        if len(calib) != 3:
            raise ValueError("LEAD needs all three calibrated views")
        cameras = []
        for i, (view, key) in enumerate(zip(VIEWS, sorted(calib, key=int))):
            cal = calib[key]
            # Zero-copy RGB view; _load_bgr_view reverses back to BGR directly into the preallocated batch buffer.
            pixels = strip[:, 384 * i:384 * (i + 1), ::-1]
            cameras.append(lead_camera(view, pixels, cal["pos"], cal["rot"][2], cal["fov"]))
        command = np.asarray(row["gt_ego_fut_cmd"], dtype=np.float32)
        if (command.shape != (6,) or not np.isin(command, [0, 1]).all() or command.sum() != 1):
            raise ValueError(f"{token}: expected the six-way navigation one-hot")
        pose = np.asarray(row["lidar2global"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{token}: invalid lidar2global")
        features = dict(cameras=cameras, coordinate_frame="lidar", native_to_ego=LIDAR_TO_EGO.copy(),
                        command=COMMANDS[int(command.argmax())], ego_status=row["ego_status"],
                        ego2global=pose, timestamp=float(row["timestamp"]), stream_id=row["folder"])
        features.update({key: row[key] for key in NAV_FIELDS})
        trajectory, mask = _timed_trajectory(row)
        boxes = np.asarray(row["gt_boxes"], dtype=np.float32).reshape(-1, 9)
        targets = dict(
            trajectory=trajectory, trajectory_mask=mask, gt_ego_fut_trajs_4hz=row["gt_ego_fut_trajs_4hz"],
            gt_route=row["gt_route"], gt_target_speed=row["gt_target_speed"], gt_brake=row["gt_brake"],
            ego_status_mask=row["ego_status_mask"], boxes=boxes[:, :7],
            box_velocity=boxes[:, 7:9], box_names=list(row["gt_names"]),
            map=_map_lines(self.maps[row["town_name"]], np.linalg.inv(pose)),
            task_valid=dict(planning=True, det=True, map=True, motion=False, occupancy=False, geometry=False),
        )
        if self.with_motion:
            count = len(boxes)
            steps = 8
            offsets = np.asarray(row["gt_agent_fut_trajs"], dtype=np.float32)
            visible = np.asarray(row["gt_agent_fut_masks"], dtype=np.float32)
            if count == 0 and not offsets.size and not visible.size:
                offsets, visible = offsets.reshape(0, steps, 2), visible.reshape(0, steps)
            if offsets.shape not in ((count, steps, 2), (count, steps * 2)) or visible.shape != (count, steps):
                raise ValueError(f"{token}: LEAD object-motion labels must have {count} actors and 8 steps")
            offsets = offsets.reshape(count, steps, 2)
            if not np.isin(visible, (0, 1)).all() or not np.isfinite(offsets[visible.astype(bool)]).all():
                raise ValueError(f"{token}: invalid LEAD object-motion mask or visible offset")
            # Canonical targets store positions. Integrate in FP64 so conversion back to native offsets is lossless
            # at ordinary map distances, including the first visible step after a gap.
            displacements = np.where(visible[..., None] > 0, offsets, 0)
            targets["agent_future"] = boxes[:, None, :2] + displacements.cumsum(axis=1, dtype=np.float64)
            targets["agent_future_mask"] = visible
            targets["task_valid"]["motion"] = True
        return features, targets, token

    def eval_info(self, token):
        if self._index is None:
            self._index = {f"{folder}:{frame}": i
                           for i, (folder, frame) in enumerate(zip(self.infos.folders, self.infos.frames))}
        row = self.infos[self._index[token]]
        trajectory, mask = _timed_trajectory(row)
        route = np.asarray(row["gt_route"], dtype=np.float32)
        return dict(trajectory=trajectory, mask=mask, sample_interval_us=250_000, route=route,
                    target_speed=float(np.asarray(row["gt_target_speed"]).item()))


def _tfv6_augmenter(probability):
    import imgaug
    from imgaug import augmenters as ia

    imgaug.imgaug.seed(0)
    return ia.Sequential([
        ia.Sometimes(probability, ia.GaussianBlur((0, 1.0))),
        ia.Sometimes(probability, ia.AdditiveGaussianNoise(loc=0, scale=(0.0, 0.05 * 255), per_channel=0.5)),
        ia.Sometimes(probability, ia.Dropout((0.01, 0.1), per_channel=0.5)),
        ia.Sometimes(probability, ia.Multiply((1 / 1.2, 1.2), per_channel=0.5)),
        ia.Sometimes(probability, ia.LinearContrast((1 / 1.2, 1.2), per_channel=0.5)),
        ia.Sometimes(probability, ia.ElasticTransformation(alpha=(0.5, 1.5), sigma=0.25)),
    ], random_order=True)


def read_action_stats(path, *, with_motion=False):
    with open(path, encoding="utf-8") as stream:
        stats = json.load(stream)
    version = stats.get("lead_stage1_infos_version")
    if type(version) is not int or version not in INFO_VERSIONS:
        raise ValueError(f"LEAD normalization stats require infos version {INFO_VERSIONS}")
    for key, value in dict(stats_version=7, planning_horizon_steps=8, planning_freq_hz=4.0).items():
        if stats.get(key) != value:
            raise ValueError(f"LEAD normalization stats require {key}={value}")
    if with_motion:
        required = dict(lead_stage1_infos_version=15, agent_motion_step_sim_frames=5, agent_motion_freq_hz=4.0,
                        agent_motion_horizon_steps=8, agent_motion_horizon_seconds=2.0,
                        planning_step_sim_frames=5, planning_horizon_seconds=2.0)
        for key, expected in required.items():
            if stats.get(key) != expected:
                raise ValueError(f"LEAD motion stats require {key}={expected}")
    mean = np.asarray(stats["delta_mu"], dtype=np.float64)
    std = np.asarray(stats["delta_std"], dtype=np.float64)
    if (mean.shape != (2,) or std.shape != (2,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("invalid LEAD delta normalization")
    return mean.tolist(), std.tolist(), version


if __name__ == "__main__":
    for values in read_action_stats(sys.argv[1]):
        print(json.dumps(values))

