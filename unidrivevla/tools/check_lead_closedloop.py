"""CPU-only LEAD PR10 HTTP contract and official evaluator launcher checks."""

import copy
import json
import sys
import tempfile
from http.server import HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unidrivevla.closedloop.lead_protocol import (
    LEAD_CAMERA_VIEWS, LEAD_POSE_INTERVAL_S, PLAN_SHAPES, LeadHTTPClient,
    decode_plan, decode_request, encode_plan, encode_request,
)
from unidrivevla.lead_pr10 import LIDAR_TO_EGO, NAV_FIELDS, LEAD_CAMERA_CALIBRATION, pr10_camera


def _fixture():
    cameras = {}
    for i, view in enumerate(LEAD_CAMERA_VIEWS, 1):
        cal = LEAD_CAMERA_CALIBRATION[i]
        image = np.zeros((384, 384, 3), dtype=np.uint8)
        image[:, :, i - 1] = 240
        item = pr10_camera(view, image, cal["pos"], cal["rot"][2], cal["fov"])
        item["sensor2ego"] = LIDAR_TO_EGO @ item["sensor2ego"]
        cameras[view] = item
    pose = np.eye(4)
    pose[:3, 3] = [5, -7, 0]
    features = dict(cameras=cameras, ego_status=[4., .5, -.4, .03, -.01, .2],
                    command="right", **dict(zip(NAV_FIELDS, ([1.,-2.], [3.,4.], [5.,6.]))))
    return features, pose


def _plan_fixture():
    result = {key: np.zeros(shape, np.float32) for key, shape in PLAN_SHAPES.items()}
    result["traj"][:, 0] = np.arange(1, 9)
    result["pred_waypoints"][:, 1] = 4
    result["pred_route"][:, 1] = -2
    result["pred_target_speed_distribution"][1] = 1
    result["pred_target_speed_scalar"] = np.float32(4.)
    return result


def _must_reject(call):
    try:
        call()
    except (ValueError, TypeError):
        return
    raise AssertionError("invalid PR10 LEAD request or response was accepted")


def _check_http():
    features, pose = _fixture()
    message = json.loads(encode_request(features, pose, 1.5))
    received = decode_request(message)
    assert received["command"] == "right" and received["timestamp"] == 1.5
    np.testing.assert_equal(received["ego2global"], pose)
    np.testing.assert_allclose(received["ego_status"], features["ego_status"])
    for key in NAV_FIELDS:
        np.testing.assert_equal(received[key], features[key])
    for view in LEAD_CAMERA_VIEWS:
        np.testing.assert_equal(received["cameras"][view]["image"], features["cameras"][view]["image"])

    invalid = [
        {**message, "command": "unknown"},
        {**message, "target_point": [float("nan"), 1.]},
        {key: val for key, val in message.items() if key != "target_point_previous"},
        {**message, "ego_status": [1., 2.]},
        {**message, "future": [1., 2.]},
        {**message, "protocol": "unidrivevla.lead.v1"},
    ]
    for bad in invalid:
        _must_reject(lambda: decode_request(bad))
    for key, value in (("rgb", "not-base64!"), ("shape", [384, 383, 3]), ("sensor2ego", np.zeros((4, 4)))):
        bad = copy.deepcopy(message)
        bad["cameras"]["front"][key] = value
        _must_reject(lambda: decode_request(bad))
    _must_reject(lambda: LeadHTTPClient("http://example.com"))
    _must_reject(lambda: LeadHTTPClient("http://user@127.0.0.1"))
    _must_reject(lambda: decode_plan({"trajectory": [[0, 0]], "pose_interval_s": LEAD_POSE_INTERVAL_S}))

    from unidrivevla.closedloop.lead_server import _handler

    predicted = _plan_fixture()
    result = decode_plan(json.loads(encode_plan(predicted)))
    assert set(result) == set(predicted)
    bad = {**predicted, "pred_route": np.full((10, 2), np.inf)}
    _must_reject(lambda: encode_plan(bad))

    class Runtime:
        resets = 0

        def reset(self):
            self.resets += 1

        def predict(self, **inputs):
            assert inputs["command"] == "right" and inputs["timestamp"] == 1.5
            np.testing.assert_equal(inputs["target_point"], features["target_point"])
            return predicted

    runtime = Runtime()
    server = HTTPServer(("127.0.0.1", 0), _handler(runtime))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LeadHTTPClient(f"http://127.0.0.1:{server.server_port}", timeout=5)
        client.reset()
        assert runtime.resets == 1
        result = client.predict(features, pose, 1.5)
        for key in PLAN_SHAPES:
            np.testing.assert_equal(result[key], predicted[key])
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _check_runtime_prepare():
    import torch
    from torch import nn
    from omegaconf import OmegaConf
    from unidrivevla.adapters.unidrivevla import Profile
    from unidrivevla.closedloop.runtime import PolicyRuntime

    package = Path(__file__).resolve().parents[1]
    config = OmegaConf.load(package / "config/profile/lead.yaml")
    config.delta_mean, config.delta_std = [0., 0.], [1., 1.]
    profile = Profile.from_config(config)
    features, pose = _fixture()

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.profile = profile

        def forward(self, batch):
            assert batch["img"].shape == (1, 3, 3, 384, 384)
            assert batch["projection_mat"].shape == (1, 3, 4, 4)
            assert batch["ego_status"].shape == (1, 6)
            assert batch["gt_ego_fut_cmd"].shape == (1, 6)
            assert batch["gt_ego_fut_cmd"].argmax(dim=-1).item() == 1
            assert "hist_traj" not in batch
            np.testing.assert_equal(batch["target_point"].numpy()[0], features["target_point"])
            np.testing.assert_equal(batch["img_metas"][0]["T_global"], pose @ LIDAR_TO_EGO)
            return {key: torch.as_tensor(val).unsqueeze(0) for key, val in _plan_fixture().items()}

    result = PolicyRuntime(Policy(), "cpu").predict(
        **decode_request(json.loads(encode_request(features, pose, 1.5))))
    for key, val in _plan_fixture().items():
        np.testing.assert_equal(result[key], val)


def _check_official_runner():
    from unidrivevla.closedloop import lead_runner
    from unidrivevla.closedloop.lead_runner import _verify_lead_checkout

    def as_frontend_python(version, function, **kwargs):
        frontend_sys = SimpleNamespace(version_info=version, executable=sys.executable)
        with patch.object(lead_runner, "sys", frontend_sys):
            return function(**kwargs)

    def git_stub(sha, tracked="", submodules="  abcdef 3rd_party/leaderboard\n"):
        def run(command, **_kwargs):
            if command[-2:] == ["rev-parse", "HEAD"]:
                return SimpleNamespace(returncode=0, stdout=sha)
            if "submodule" in command:
                return SimpleNamespace(returncode=0, stdout=submodules)
            if "status" in command:
                return SimpleNamespace(returncode=0, stdout=tracked)
            return SimpleNamespace(returncode=1, stdout="")
        return run

    assert _verify_lead_checkout("fixture", "standard",
                                 runner=git_stub(lead_runner.LEAD_MAIN_SHA)) == lead_runner.LEAD_MAIN_SHA
    for sha, tracked, submodules in (
        ("wrong", "", "  abcdef 3rd_party/leaderboard\n"),
        (lead_runner.LEAD_MAIN_SHA, " M src/lead/agent.py\n", "  abcdef 3rd_party/leaderboard\n"),
        (lead_runner.LEAD_MAIN_SHA, "", "-abcdef 3rd_party/leaderboard\n"),
    ):
        try:
            _verify_lead_checkout("fixture", "standard", runner=git_stub(sha, tracked, submodules))
        except RuntimeError:
            pass
        else:
            raise AssertionError("unpinned/modified LEAD source or evaluator submodule was accepted")

    with tempfile.TemporaryDirectory(prefix="lead-runner-check-") as temporary:
        root = Path(temporary)
        lead_root, carla_root, code_root = root / "lead", root / "carla", root / "code"
        routes = root / "town13_0.xml"
        agent_config = root / "agent.yaml"
        routes.write_text('<routes><route id="town13_0"><scenario type="NoScenario" /></route></routes>',
                          encoding="utf-8")
        agent_config.write_text("server_url: http://127.0.0.1:9001\ntimeout: 60\n", encoding="utf-8")
        (carla_root / "PythonAPI" / "carla").mkdir(parents=True)
        agent = code_root / "unidrivevla" / "scripts" / "infer" / "unidrivevla_lead_agent.py"
        agent.parent.mkdir(parents=True)
        agent.write_text("# test fixture\n", encoding="utf-8")
        for variant in ("standard", "bench2drive"):
            evaluator = lead_root / "3rd_party" / "leaderboard" / variant / "leaderboard" \
                / "leaderboard" / "leaderboard_evaluator.py"
            evaluator.parent.mkdir(parents=True)
            evaluator.write_text("# test fixture\n", encoding="utf-8")
            (lead_root / "3rd_party" / "leaderboard" / variant / "scenario_runner").mkdir(parents=True)

        shared = dict(lead_root=lead_root, carla_root=carla_root, routes=routes, agent_config=agent_config,
                      code_root=code_root)
        try:
            as_frontend_python((3, 9, 18), lead_runner.build_invocation,
                               **shared, output_dir=root / "py39", mode="standard")
        except RuntimeError as exc:
            assert "Python 3.10-3.12" in str(exc)
        else:
            raise AssertionError("Python 3.9 was accepted for the official LEAD frontend")

        with patch("unidrivevla.closedloop.lead_runner._verify_lead_checkout",
                   return_value=lead_runner.LEAD_MAIN_SHA):
            standard_argv, standard_env, _, _, _ = as_frontend_python(
                (3, 10, 0), lead_runner.build_invocation,
                **shared, output_dir=root / "standard-out", mode="standard")
            assert standard_argv[1].replace("\\", "/").endswith(
                "standard/leaderboard/leaderboard/leaderboard_evaluator.py")
            assert standard_env["IS_BENCH2DRIVE"] == "0" and standard_env["SCENARIO_TYPE"] == "NoScenario"
            assert standard_env["BENCHMARK_ROUTE_ID"] == "town13"
            assert standard_argv[standard_argv.index("--track") + 1] == "SENSORS"
            assert standard_argv[standard_argv.index("--agent") + 1] == str(agent)
            b2d_argv, b2d_env, _, _, _ = as_frontend_python(
                (3, 10, 0), lead_runner.build_invocation,
                **shared, output_dir=root / "b2d-out", mode="bench2drive")
            assert b2d_argv[1].replace("\\", "/").endswith(
                "bench2drive/leaderboard/leaderboard/leaderboard_evaluator.py")
            assert b2d_env["IS_BENCH2DRIVE"] == "1"

            def success_runner(command, cwd, env, check):
                completed = {"entry_status": "Finished", "eligible": True, "_checkpoint": {
                    "progress": [1, 1], "records": [{"status": "Failed - Agent got blocked"}],
                    "global_record": {"scores": {"score_composed": 0.0, "score_route": 0.0, "score_penalty": 1.0}},
                }}
                Path(command[command.index("--checkpoint") + 1]).write_text(json.dumps(completed), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            assert as_frontend_python((3, 10, 0), lead_runner.run_evaluation,
                                      **shared, output_dir=root / "valid", runner=success_runner) == 0

            with patch("unidrivevla.closedloop.lead_runner._verify_lead_checkout",
                       side_effect=RuntimeError("unpinned")):
                try:
                    as_frontend_python((3, 10, 0), lead_runner.build_invocation,
                                       **shared, output_dir=root / "unpinned")
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("unpinned LEAD source revision was accepted")

            def failed_runner(command, cwd, env, check):
                return SimpleNamespace(returncode=17)

            assert as_frontend_python((3, 10, 0), lead_runner.run_evaluation,
                                      **shared, output_dir=root / "failed", runner=failed_runner) == 17

            def missing_score_runner(command, cwd, env, check):
                return SimpleNamespace(returncode=0)

            try:
                as_frontend_python((3, 10, 0), lead_runner.run_evaluation,
                                   **shared, output_dir=root / "missing", runner=missing_score_runner)
            except RuntimeError:
                pass
            else:
                raise AssertionError("zero exit without official score JSON was accepted")

            def invalid_score_runner(command, cwd, env, check):
                Path(command[command.index("--checkpoint") + 1]).write_text("not-json", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            try:
                as_frontend_python((3, 10, 0), lead_runner.run_evaluation,
                                   **shared, output_dir=root / "invalid", runner=invalid_score_runner)
            except RuntimeError:
                pass
            else:
                raise AssertionError("invalid official score JSON was accepted")

            reused = root / "existing"
            reused.mkdir()
            (reused / "keep.json").write_text('{"preserve":true}', encoding="utf-8")
            try:
                as_frontend_python((3, 10, 0), lead_runner.run_evaluation,
                                   **shared, output_dir=reused, runner=failed_runner)
            except FileExistsError:
                pass
            else:
                raise AssertionError("existing LEAD outputs were not protected")
            assert (reused / "keep.json").read_text(encoding="utf-8") == '{"preserve":true}'



def main():
    _check_http()
    _check_runtime_prepare()
    _check_official_runner()
    print("PASS: PR10 three-camera/status/navigation RPC, named outputs, and official evaluator launcher")


if __name__ == "__main__":
    main()
