"""LEAD Leaderboard front end for a separate UniDriveVLA HTTP server.

Protocol source pinned at LEAD main 3764f79698922896638638df8062f2e064034610.
Send PR10's measured status and navigation, and track its route and speed outputs.
"""

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from unidrivevla.closedloop.lead_protocol import (
    LEAD_CAMERA_COUNT,
    LEAD_HORIZON,
    LEAD_INPUT_HZ,
    LEAD_POSE_INTERVAL_S,
    LEAD_CAMERA_VIEWS,
    LeadHTTPClient,
)
from unidrivevla.closedloop.lead_pr10_control import _TFV6LateralController, _control_with_tfv6_route_speed
from unidrivevla.lead_pr10 import COMMANDS, LEAD_CAMERA_CALIBRATION, LIDAR_TO_EGO, NAV_FIELDS, pr10_camera

try:
    import carla
    from leaderboard.autoagents import autonomous_agent
    from lead.api.abstract_driving_agent import AbstractDrivingAgent
    from lead.api.py123d_log_api import (
        CAMERA_ID_BY_LEAD_INDEX,
        localized_pose_to_se3_matrix,
    )
    from lead.common.localization import gps
    from lead.common.base_agent import BaseAgent
    from lead.config import load_lead_config

    _LEAD_IMPORT_ERROR = None
except ImportError as exc:  # Permit CPU protocol tests without a CARLA/LEAD installation.
    carla = None
    autonomous_agent = SimpleNamespace(Track=SimpleNamespace(SENSORS="SENSORS"))
    AbstractDrivingAgent = object
    _LEAD_IMPORT_ERROR = exc


CAMERA_IDS = tuple(CAMERA_ID_BY_LEAD_INDEX[index] for index in range(1, 4)) if _LEAD_IMPORT_ERROR is None else ()


def _agent_config_path(value):
    raw = str(value or "")
    path = Path(raw.split("+", 1)[0]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"LEAD agent-config must be an existing YAML file: {path}")
    return path.resolve()


class UniDriveVLALEADAgent(AbstractDrivingAgent):
    """Use official LEAD sensor/localization primitives and a CPU PID frontend."""

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        if _LEAD_IMPORT_ERROR is not None:
            raise RuntimeError("LEAD/CARLA Python API is unavailable in this frontend environment") from _LEAD_IMPORT_ERROR
        import yaml

        config_path = _agent_config_path(path_to_conf_file)
        with config_path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or set(config) - {"server_url", "timeout"}:
            raise ValueError("LEAD agent-config may contain only server_url and timeout")
        if not isinstance(config.get("server_url"), str):
            raise ValueError("LEAD agent-config requires server_url")

        self.lead_config = load_lead_config()
        if len(CAMERA_IDS) != LEAD_CAMERA_COUNT or len(LEAD_CAMERA_VIEWS) != LEAD_CAMERA_COUNT:
            raise RuntimeError("LEAD camera API mapping is incomplete")
        if LEAD_HORIZON * LEAD_POSE_INTERVAL_S != 2.0:
            raise RuntimeError("LEAD profile plan must span exactly 2.0 seconds at 4 Hz")
        fps = self.lead_config.expert.simulation.carla_fps
        save_ticks = self.lead_config.expert.data_collection.data_save_freq
        if fps != LEAD_INPUT_HZ or save_ticks != 5:
            raise ValueError("LEAD adapter requires the pinned 20 Hz input and 5-tick / 4 Hz training cadence")
        self.policy = SimpleNamespace(input_cameras=list(CAMERA_IDS))
        self.step = -1
        self.initialized = False
        self.track = autonomous_agent.Track.SENSORS
        BaseAgent.setup(self, self.lead_config, sensor_agent=True, past_window_num_iterations=30)
        self.lidar_sweep_queue = deque(maxlen=0)
        self.radar_sweep_queue = deque(maxlen=0)
        self.lateral_controller = _TFV6LateralController()
        self._route_commands = self._bind_route_commands()
        self.client = LeadHTTPClient(config["server_url"], config.get("timeout", 60.0))
        self.client.reset()

    def sensors(self):
        sensors = super().sensors()
        for spec in sensors:
            camera_id = spec["id"]
            if camera_id not in {"rgb_1", "rgb_2", "rgb_3"}:
                continue
            calibration = LEAD_CAMERA_CALIBRATION[int(camera_id[-1])]
            x, y, z = calibration["pos"]
            roll, pitch, yaw = calibration["rot"]
            spec.update(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw,
                        width=384, height=384, fov=calibration["fov"])
        return sensors

    def _bind_route_commands(self):
        # The SDK planner drops RoadOptions. Keep the commands on its deduplicated index.
        points, commands = [], []
        for gps_point, command in self._global_plan:
            lat_lon = np.array([gps_point["lat"], gps_point["lon"], gps_point["z"]])
            point = gps.convert_gps_to_carla(lat_lon, self.noisy_lat_ref, self.noisy_lon_ref)
            if points and np.allclose(points[-1][:2], point[:2]):
                continue
            points.append(point)
            value = int(getattr(command, "value", command))
            commands.append(COMMANDS[value - 1] if 1 <= value <= len(COMMANDS) else "lane_follow")
        if not points:
            raise ValueError("PR10 LEAD needs a route with navigation commands")
        for distance in (5.0, 4.0):
            planner = self.gps_waypoint_planners_dict.get(distance)
            if (planner is None or planner.target_points.shape != np.shape(points)
                    or not np.allclose(planner.target_points, points)):
                raise ValueError(f"LEAD route commands cannot be aligned with the {distance:g} m planner")
        return commands

    def _pr10_navigation(self):
        controller = self.lead_config.evaluation.controller
        distance = 5.0
        points = self._plan_target_points(distance)
        if controller.sensor_agent_pop_distance_adaptive and self._points_are_dense(points):
            distance = 4.0
            points = self._plan_target_points(distance)
        if (controller.sensor_agent_skip_distant_target_point
                and np.linalg.norm(points["next_target_point"])
                > controller.sensor_agent_skip_distant_target_point_threshold):
            points["next_target_point"] = points["target_point"]
        index = self.gps_waypoint_planners_dict[distance].target_point_index
        return self._route_commands[index], dict(zip(
            NAV_FIELDS, (points["previous_target_point"], points["target_point"], points["next_target_point"])))

    def _init(self):
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

        self._vehicle = CarlaDataProvider.get_hero_actor()
        self._world = self._vehicle.get_world()
        self.initialized = True

    def set_scenario(self, scenario):
        # The official evaluator owns score/infraction accounting; this adapter does not shadow it.
        self._scenario = scenario

    def compute_control(self, prediction, features):
        steer, throttle, brake, _ = _control_with_tfv6_route_speed(
            prediction["pred_route"], prediction["pred_target_speed_scalar"],
            prediction["pred_target_speed_distribution"], features["speed"], self.lateral_controller)
        if brake < 0.05 or throttle > brake:
            brake = 0.0
        return carla.VehicleControl(steer=float(steer), throttle=float(throttle), brake=float(brake))

    def run_step(self, sensor_data, timestamp, vehicle=None):
        import cv2

        first_frame = not self.initialized
        if first_frame:
            self._init()
        self.step += 1
        imu = np.asarray(sensor_data["imu"][1], dtype=np.float32)
        cameras = {}
        for i, view in enumerate(LEAD_CAMERA_VIEWS, 1):
            raw = np.asarray(sensor_data[f"rgb_{i}"][1])
            rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
            ok, frame = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 30])
            if not ok:
                raise ValueError(f"cannot encode PR10 LEAD image {view}")
            pixels = cv2.imdecode(frame, cv2.IMREAD_COLOR)
            cal = LEAD_CAMERA_CALIBRATION[i]
            cam = pr10_camera(view, pixels, cal["pos"], cal["rot"][2], cal["fov"])
            cam["sensor2ego"] = LIDAR_TO_EGO @ cam["sensor2ego"]
            cameras[view] = cam

        sensor_data = self.tick(sensor_data)
        if first_frame:
            self.control = carla.VehicleControl(steer=0.0, throttle=0.0, brake=1.0)
            return self.control

        position = np.asarray(sensor_data["localized_position"])[:2] * [1.0, -1.0]
        current_pose = localized_pose_to_se3_matrix(position, -self.compass)
        timestamp_s = self.step / self.lead_config.expert.simulation.carla_fps
        speed = float(sensor_data["speed"])
        if imu.ndim != 1 or imu.size < 7 or not np.isfinite(imu[:6]).all():
            raise ValueError("PR10 LEAD needs measured accelerometer and gyro inputs")
        previous_control = getattr(self, "control", None)
        status = [speed, imu[0], imu[1], imu[3], imu[4], getattr(previous_control, "steer", 0.0)]
        command, navigation = self._pr10_navigation()
        features = dict(cameras=cameras, command=command, ego_status=status, **navigation)
        plan = self.client.predict(features, current_pose, timestamp_s, command=command)
        self.control = self.compute_control(plan, {"speed": speed})
        return self.control

    def destroy(self, results=None):
        client = getattr(self, "client", None)
        if client is not None:
            try:
                client.reset()
            except Exception:
                pass


def get_entry_point():
    return "UniDriveVLALEADAgent"
