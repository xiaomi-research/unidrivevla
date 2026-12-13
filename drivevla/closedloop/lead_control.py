"""upstream (5fce121) LEAD tfv6_route_speed control, shared with the released eval recipe."""

import numpy as np

TFV6_ROUTE_BRAKE_RATIO = 1.1
TFV6_STOP_PROBABILITY_THRESHOLD = 0.9
TFV6_LATERAL_KP = 3.118357247806046
TFV6_LATERAL_KD = 1.3782508892109167
TFV6_LATERAL_KI = 0.6406067986034124
TFV6_LATERAL_SPEED_SCALE = 0.9755321901954155
TFV6_LATERAL_SPEED_OFFSET = 1.9152884533402488
TFV6_LATERAL_WINDOW = 6
TFV6_STEER_CORRECTION = 3.5
TFV6_LONGITUDINAL_MAX_ACCELERATION = 1.89
TFV6_LONGITUDINAL_PARAMS = np.asarray(
    [
        1.1990342347353184, -0.8057602384167799, 1.710818710950062,
        0.921890257450335, 1.556497522998393, -0.7013479734904027,
        1.031266635497984,
    ],
    dtype=np.float64,
)


class _TFV6LateralController:
    """Python 3.8-compatible equivalent of LEAD's TFv6 lateral controller."""

    def __init__(self):
        self._window = []

    def step(
        self,
        route,
        current_speed,
        ego_vehicle_location=0.0,
        ego_vehicle_rotation=0.0,
        sensor_agent_steer_correction=True,
    ):
        route = np.asarray(route, dtype=np.float32).reshape(-1, 2)
        current_speed_kmh = float(current_speed) * 3.6
        n_lookahead = (
            np.clip(
                TFV6_LATERAL_SPEED_SCALE * current_speed_kmh
                + TFV6_LATERAL_SPEED_OFFSET,
                24,
                105,
            )
            / 10
        )
        n_lookahead = int(min(n_lookahead - 2, route.shape[0] - 1))
        curvature = float(np.mean(np.abs(np.arctan2(route[:, 1], route[:, 0]))))
        if sensor_agent_steer_correction:
            n_lookahead += int(
                np.clip(int(curvature * TFV6_STEER_CORRECTION), 0, 2)
            )

        # The curvature adjustment can push the original lookahead past the last checkpoint.
        desired_heading_vec = route[min(n_lookahead, route.shape[0] - 1)] - ego_vehicle_location
        yaw_path = np.arctan2(desired_heading_vec[1], desired_heading_vec[0])
        heading_error = (yaw_path - ego_vehicle_rotation) % (2 * np.pi)
        if heading_error >= np.pi:
            heading_error -= 2 * np.pi
        heading_error = heading_error * 180.0 / np.pi / 90.0

        self._window.append(float(heading_error))
        self._window = self._window[-TFV6_LATERAL_WINDOW:]
        derivative = (
            0.0 if len(self._window) == 1 else self._window[-1] - self._window[-2]
        )
        integral = float(np.mean(self._window))
        steering = np.clip(
            TFV6_LATERAL_KP * heading_error
            + TFV6_LATERAL_KD * derivative
            + TFV6_LATERAL_KI * integral,
            -1.0,
            1.0,
        )
        return round(float(steering), 3)


def _tfv6_get_throttle(brake, target_speed, speed):
    """Python 3.8-compatible equivalent of LEAD's TFv6 longitudinal control."""
    target_speed = float(target_speed)
    speed = float(speed)
    if target_speed < 1e-5 or brake:
        return 0.0, True
    if target_speed < 1.0 / 3.6:
        target_speed = 1.0 / 3.6

    speed_kmh = speed * 3.6
    target_speed_kmh = target_speed * 3.6
    speed_error = target_speed_kmh - speed_kmh
    if speed_error > TFV6_LONGITUDINAL_MAX_ACCELERATION:
        return 1.0, False
    if speed_kmh / target_speed_kmh > TFV6_LONGITUDINAL_PARAMS[-1]:
        return 0.0, True

    speed_error_clipped = np.clip(speed_error, 0.0, np.inf) / 100.0
    normalized_speed = speed_kmh / 100.0
    features = np.asarray(
        [
            normalized_speed,
            normalized_speed**2,
            100 * speed_error_clipped,
            speed_error_clipped**2,
            normalized_speed * speed_error_clipped,
            normalized_speed**2 * speed_error_clipped,
        ],
        dtype=np.float64,
    )
    throttle = np.clip(features @ TFV6_LONGITUDINAL_PARAMS[:-1], 0.0, 1.0)
    return float(throttle), False


def _decode_tfv6_target_speed(
    pred_target_speed,
    pred_target_speed_distribution=None,
):
    """Apply TFv6's high-confidence stop override to the decoded speed."""
    raw_target_speed = float(pred_target_speed)
    stop_probability = None
    if pred_target_speed_distribution is not None:
        distribution = np.asarray(
            pred_target_speed_distribution,
            dtype=np.float32,
        ).reshape(-1)
        if distribution.size == 0 or not np.isfinite(distribution).all():
            raise ValueError("Invalid TFv6 target-speed distribution")
        stop_probability = float(distribution[0])
    target_speed = raw_target_speed
    if (
        stop_probability is not None
        and stop_probability > TFV6_STOP_PROBABILITY_THRESHOLD
    ):
        target_speed = 0.0
    return target_speed, raw_target_speed, stop_probability


def _control_with_tfv6_route_speed(
    pred_route,
    pred_target_speed,
    pred_target_speed_distribution,
    speed,
    lateral_controller,
):
    """Apply LEAD's official TFV6 route and target-speed controller."""
    pred_route = np.asarray(pred_route, dtype=np.float32).reshape(-1, 2)
    (
        pred_target_speed,
        raw_target_speed,
        stop_probability,
    ) = _decode_tfv6_target_speed(
        pred_target_speed,
        pred_target_speed_distribution,
    )
    speed = float(speed)
    if pred_route.shape[0] < 2:
        raise ValueError(f"Expected at least 2 route points, got {pred_route.shape}")
    if not np.isfinite(pred_route).all() or not np.isfinite(pred_target_speed):
        raise ValueError("Non-finite TFV6 route or target-speed prediction")

    brake = bool(
        pred_target_speed < 0.01
        or (speed / pred_target_speed) > TFV6_ROUTE_BRAKE_RATIO
    )
    steer = lateral_controller.step(
        pred_route,
        speed,
        0.0,
        0.0,
        sensor_agent_steer_correction=True,
    )
    throttle, brake = _tfv6_get_throttle(
        brake,
        pred_target_speed,
        speed,
    )
    if brake and speed < 0.01:
        steer = 0.0
    metadata = {
        "tfv6_route_speed_speed": speed,
        "tfv6_route_speed_steer": float(steer),
        "tfv6_route_speed_throttle": float(throttle),
        "tfv6_route_speed_brake": float(brake),
        "tfv6_route_speed_target_speed": pred_target_speed,
        "tfv6_route_speed_raw_target_speed": raw_target_speed,
        "tfv6_route_speed_stop_probability": stop_probability,
        "tfv6_route_speed_route": pred_route.tolist(),
    }
    return float(steer), float(throttle), float(brake), metadata
