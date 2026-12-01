"""Exercise the LEAD agent and launcher with fake official modules; no CARLA rollout or weights required."""

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    module.__path__ = []
    sys.modules[name] = module
    if "." in name:
        parent_name, child_name = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child_name, module)
    return module


def _install_official_stubs():
    _module("carla", VehicleControl=lambda **values: types.SimpleNamespace(**values))
    _module("leaderboard")
    auto = _module("leaderboard.autoagents.autonomous_agent", Track=types.SimpleNamespace(SENSORS="SENSORS"))
    _module("leaderboard.autoagents", autonomous_agent=auto)
    _module("lead")
    _module("lead.api")
    _module("lead.common")
    localization = _module("lead.common.localization")
    gps = _module("lead.common.localization.gps", convert_gps_to_carla=lambda raw, *_: raw)
    localization.gps = gps
    cfg = types.SimpleNamespace(
        expert=types.SimpleNamespace(simulation=types.SimpleNamespace(carla_fps=20),
                                     data_collection=types.SimpleNamespace(data_save_freq=5)),
        evaluation=types.SimpleNamespace(controller=types.SimpleNamespace(
            sensor_agent_pop_distance_adaptive=True, sensor_agent_skip_distant_target_point=True,
            sensor_agent_skip_distant_target_point_threshold=50.0)),
    )
    _module("lead.config", load_lead_config=lambda: cfg)
    _module("lead.api.py123d_log_api", CAMERA_ID_BY_LEAD_INDEX={1: "left", 2: "front", 3: "right"},
            localized_pose_to_se3_matrix=_pose_matrix)

    class AbstractDrivingAgent:
        def sensors(self):
            return [{"id": f"rgb_{i}"} for i in range(1, 4)]

        def _plan_target_points(self, distance):
            assert distance == 5.0
            return {"previous_target_point": np.array([-1., .5]), "target_point": np.array([6., .5]),
                    "next_target_point": np.array([15., .5])}

        @staticmethod
        def _points_are_dense(points):
            return False

    class BaseAgent:
        @staticmethod
        def setup(agent, *_args, **_kwargs):
            points = np.array([[0., 0., 0.], [7., 0., 0.], [16., 0., 0.]])
            agent.gps_waypoint_planners_dict = {
                dist: types.SimpleNamespace(target_points=points, target_point_index=1) for dist in (4.0, 5.0)
            }

    _module("lead.api.abstract_driving_agent", AbstractDrivingAgent=AbstractDrivingAgent)
    _module("lead.common.base_agent", BaseAgent=BaseAgent)


def _pose_matrix(position, yaw):
    pose = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[:2, 3] = position
    return pose


def _check_agent_entrypoint():
    _install_official_stubs()
    lead = importlib.reload(importlib.import_module("unidrivevla.closedloop.lead"))
    calls = []

    class FakeClient:
        def __init__(self, url, timeout):
            assert url == "http://127.0.0.1:9811" and timeout == 7.0
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

        def predict(self, features, pose, timestamp, *, command):
            calls.append(features)
            assert command == "right" and features["command"] == command and timestamp == 0.05
            np.testing.assert_allclose(pose, _pose_matrix([1, .5], -.25))
            np.testing.assert_equal(features["target_point"], [6., .5])
            np.testing.assert_allclose(features["ego_status"], [2., .1, .2, .3, .4, 0.])
            assert list(features["cameras"]) == ["front_left", "front", "front_right"]
            assert all(cam["image"].shape == (384,384,3) for cam in features["cameras"].values())
            return dict(traj=np.zeros((8, 2)), pred_route=np.c_[np.arange(1., 11.), np.ones(10) * 2.],
                        pred_target_speed_scalar=4., pred_target_speed_distribution=[0.,1.,0.,0.,0.,0.,0.,0.])

    lead.LeadHTTPClient = FakeClient
    agent = getattr(lead, lead.get_entry_point())()
    agent._global_plan = [
        (dict(lat=0., lon=0., z=0.), 4), (dict(lat=0., lon=0., z=0.), 5),
        (dict(lat=7., lon=0., z=0.), 2), (dict(lat=16., lon=0., z=0.), 3),
    ]
    agent.noisy_lat_ref = agent.noisy_lon_ref = 0.
    agent.compass = .25
    agent._init = lambda: setattr(agent, "initialized", True)
    agent.tick = lambda data: {**data, "speed": 2., "localized_position": [1., -.5]}
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "agent.yaml"
        config.write_text("server_url: http://127.0.0.1:9811\ntimeout: 7\n", encoding="utf-8")
        agent.setup(str(config))
        assert agent._route_commands == ["lane_follow", "right", "straight"]
        assert all(spec["width"] == 384 and spec["height"] == 384 for spec in agent.sensors())
        assert agent.client.reset_calls == 1
        packet = {"imu": (0, [.1, .2, 0., .3, .4, 0., .25]),
                  **{f"rgb_{i}": (0, np.zeros((384, 384, 4), np.uint8)) for i in range(1, 4)}}
        assert agent.run_step(packet, 0.).brake == 1.0 and not calls
        control = agent.run_step(packet, 0.05)
        assert len(calls) == 1 and control.steer > 0 and control.throttle == 1.0 and control.brake == 0.0
        # At the PR10 high-speed lookahead limit, a tight bend must still index an existing point.
        turn = lead._TFV6LateralController().step(np.c_[np.ones(10), np.arange(1., 11.)], 40.)
        assert -1.0 <= turn <= 1.0
        agent.destroy()
        assert agent.client.reset_calls == 2


def _fake_checkout(root):
    lead_root = root / "lead"
    carla_root = root / "carla"
    lead_root.joinpath("src", "lead").mkdir(parents=True)
    lead_root.joinpath("src", "lead", "__init__.py").touch()
    carla_root.joinpath("PythonAPI").mkdir(parents=True)
    routes = root / "town13_0.xml"
    routes.write_text('<routes><route id="town13_0"><scenario type="NoScenario" /></route></routes>', encoding="utf-8")
    agent_config = root / "agent.yaml"
    agent_config.write_text('server_url: "http://127.0.0.1:9001"\ntimeout: 60\n', encoding="utf-8")
    for variant in ("standard", "bench2drive"):
        variant_root = lead_root / "3rd_party" / "leaderboard" / variant
        evaluator = variant_root / "leaderboard" / "leaderboard" / "leaderboard_evaluator.py"
        evaluator.parent.mkdir(parents=True, exist_ok=True)
        evaluator.write_text(
            "import importlib, json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "agent = Path(args[args.index('--agent') + 1])\n"
            "sys.path.insert(0, str(agent.parent))\n"
            "plugin = importlib.import_module(agent.stem)\n"
            "agent_class = getattr(plugin, plugin.get_entry_point())\n"
            "checkpoint = Path(args[args.index('--checkpoint') + 1])\n"
            "record = {'argv': sys.argv, 'env': {k: os.environ.get(k) for k in ("
            "'IS_BENCH2DRIVE','SCENARIO_TYPE','BENCHMARK_ROUTE_ID','ROUTE_NUMBER','CUDA_VISIBLE_DEVICES',"
            "'CHECKPOINT_DIR','OUTPUT_DIR','EVALUATION_OUTPUT_DIR','SAVE_PATH','LEADERBOARD_ROOT',"
            "'SCENARIO_RUNNER_ROOT','ROUTES','PYTHONPATH')}, 'executable': sys.executable}\n"
            "record.update(sdk_file=importlib.import_module('lead').__file__, agent_module=agent_class.__module__)\n"
            "Path(os.environ['LEAD_FIXTURE_EVALUATOR_RECORD']).write_text(json.dumps(record), encoding='utf-8')\n"
            "rc = int(os.environ.get('LEAD_FIXTURE_EVALUATOR_RC', '0'))\n"
            "if rc: raise SystemExit(rc)\n"
            "mode = os.environ.get('LEAD_FIXTURE_SCORE_MODE', 'valid')\n"
            "n = int(args[args.index('--repetitions') + 1])\n"
            "scores = {'score_composed': 0.0, 'score_route': 0.0, 'score_penalty': 1.0}\n"
            "state = {'entry_status': 'Finished', 'eligible': True, '_checkpoint': {'progress': [n,n], "
            "'records': [{'status': 'Completed'} for _ in range(n)], 'global_record': {'scores': scores}}}\n"
            "if mode == 'unfinished': state.update(entry_status='Started', eligible=False)\n"
            "checkpoint.write_text('{invalid' if mode == 'malformed' else json.dumps(state), encoding='utf-8')\n",
            encoding="utf-8",
        )
        (variant_root / "scenario_runner").mkdir(parents=True, exist_ok=True)
    return lead_root, carla_root, routes, agent_config


def _fake_git(bin_dir):
    path = bin_dir / "git"
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['LEAD_FIXTURE_GIT_LOG'], 'a', encoding='utf-8') as f: f.write(json.dumps(args) + '\\n')\n"
        "if args[-2:] == ['rev-parse', 'HEAD']:\n"
        " print(os.environ['LEAD_FIXTURE_SHA'])\n"
        "elif 'status' in args:\n"
        " print(os.environ.get('LEAD_FIXTURE_STATUS', ''))\n"
        "elif 'submodule' in args:\n"
        " print('  0123456789abcdef0123456789abcdef01234567 ' + args[-1])\n"
        "else:\n"
        " raise SystemExit(1)\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _python_frontend(path, version_info):
    path.write_text(
        f"#!{sys.executable}\n"
        "import os, runpy, subprocess, sys\n"
        "from pathlib import Path\n"
        "if os.name == 'nt':\n"
        " # Simulate the paths and executable lookup seen by the native Linux frontend.\n"
        f" sys.path.insert(0, {str(REPO)!r})\n"
        " for name in ('LEAD_ROOT', 'CARLA_ROOT', 'ROUTES', 'LEAD_AGENT_CONFIG'):\n"
        "  value = os.environ[name]\n"
        "  if value.startswith('/') and value[2:3] == '/':\n"
        "   os.environ[name] = value[1] + ':' + value[2:]\n"
        " run_native = subprocess.run\n"
        " def run_fixture(argv, **kwargs):\n"
        "  if argv[0] == 'git':\n"
        "   argv = [sys.executable, str(Path(__file__).parent / 'bin/git'), *argv[1:]]\n"
        "  return run_native(argv, **kwargs)\n"
        " subprocess.run = run_fixture\n"
        f"sys.version_info = {version_info!r}\n"
        "if sys.argv[1:] != ['-m', 'unidrivevla.closedloop.lead_runner']:\n"
        " raise SystemExit('unexpected LEAD_PYTHON invocation')\n"
        "sys.argv = ['unidrivevla.closedloop.lead_runner']\n"
        "runpy.run_module('unidrivevla.closedloop.lead_runner', run_name='__main__', alter_sys=True)\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _check_bash_launcher():
    from unidrivevla.closedloop.lead_runner import LEAD_MAIN_SHA

    bash = shutil.which("bash")
    if not bash:
        raise RuntimeError("bash is required to execute scripts/infer/run_lead.sh")
    launcher = REPO / "unidrivevla" / "scripts" / "infer" / "run_lead.sh"
    assert launcher.is_file()
    with tempfile.TemporaryDirectory(prefix="lead-launcher-") as temporary:
        root = Path(temporary)
        lead_root, carla_root, routes, agent_config = _fake_checkout(root)
        fake_bin = root / "bin"
        fake_bin.mkdir()
        _fake_git(fake_bin)
        git_log = root / "git.jsonl"
        evaluator_record = root / "evaluator.json"
        python_310 = _python_frontend(root / "python-sim-310", (3, 10, 0, "final", 0))
        # On the documented navsim host this is the real Python 3.9 executable; other hosts simulate that gate.
        python_39 = sys.executable if sys.version_info[:2] == (3, 9) else _python_frontend(
            root / "python-sim-39", (3, 9, 0, "final", 0),
        )

        def launch(output_dir, mode, *, python_frontend=python_310, **extra_env):
            env = os.environ.copy()
            env.update({
                "PATH": str(fake_bin) + os.pathsep + env.get("PATH", ""),
                "LEAD_ROOT": str(lead_root), "CARLA_ROOT": str(carla_root),
                "ROUTES": str(routes), "LEAD_AGENT_CONFIG": str(agent_config),
                "OUTPUT_DIR": str(output_dir), "LEAD_MODE": mode,
                "LEAD_CUDA_VISIBLE_DEVICES": "7", "LEAD_PYTHON": str(python_frontend),
                "LEAD_FIXTURE_SHA": LEAD_MAIN_SHA, "LEAD_FIXTURE_GIT_LOG": str(git_log),
                "LEAD_FIXTURE_EVALUATOR_RECORD": str(evaluator_record),
            })
            env.update(extra_env)
            return subprocess.run([bash, str(launcher)], cwd=REPO, env=env, text=True, capture_output=True)

        for mode, variant, flag in (
            ("standard", "standard", "0"), ("bench2drive", "bench2drive", "1"),
        ):
            output = root / f"out-{variant}"
            result = launch(output, mode)
            assert result.returncode == 0, result.stderr
            record = json.loads(evaluator_record.read_text(encoding="utf-8"))
            argv, env = record["argv"], record["env"]
            assert Path(argv[0]).resolve() == (
                lead_root / "3rd_party" / "leaderboard" / variant / "leaderboard" / "leaderboard"
                / "leaderboard_evaluator.py"
            ).resolve()
            assert argv[argv.index("--routes") + 1] == str(routes.resolve())
            assert argv[argv.index("--track") + 1] == "SENSORS"
            entry = REPO / "unidrivevla" / "scripts" / "infer" / "unidrivevla_lead_agent.py"
            assert argv[argv.index("--agent") + 1] == str(entry.resolve())
            assert Path(record["sdk_file"]).resolve() == (lead_root / "src" / "lead" / "__init__.py").resolve()
            assert record["agent_module"] == "unidrivevla.closedloop.lead"
            assert argv[argv.index("--agent-config") + 1] == str(agent_config.resolve())
            for option, expected in (
                ("--debug", "0"), ("--resume", "0"), ("--port", "2000"),
                ("--traffic-manager-port", "8000"), ("--traffic-manager-seed", "0"),
                ("--repetitions", "1"), ("--timeout", "180.0"), ("--record", "None"),
            ):
                assert argv[argv.index(option) + 1] == expected
            assert record["executable"] == sys.executable
            assert env["IS_BENCH2DRIVE"] == flag and env["SCENARIO_TYPE"] == "NoScenario"
            assert env["BENCHMARK_ROUTE_ID"] == env["ROUTE_NUMBER"] == "town13"
            assert env["CUDA_VISIBLE_DEVICES"] == "7" and env["CHECKPOINT_DIR"] is None
            assert env["OUTPUT_DIR"] == env["EVALUATION_OUTPUT_DIR"] == env["SAVE_PATH"] == str(output.resolve())
            pythonpath = env["PYTHONPATH"].split(os.pathsep)
            assert pythonpath[:6] == [
                str(REPO.resolve()), str((lead_root / "src").resolve()),
                str((carla_root / "PythonAPI").resolve()),
                str((carla_root / "PythonAPI" / "carla").resolve()),
                str((lead_root / "3rd_party" / "leaderboard" / variant / "leaderboard").resolve()),
                str((lead_root / "3rd_party" / "leaderboard" / variant / "scenario_runner").resolve()),
            ]
            assert env["LEADERBOARD_ROOT"] == pythonpath[4]
            assert env["SCENARIO_RUNNER_ROOT"] == pythonpath[5]

        git_commands = [json.loads(line) for line in git_log.read_text(encoding="utf-8").splitlines()]
        checked_submodules = [args[-1] for args in git_commands if "submodule" in args]
        assert checked_submodules == [
            "3rd_party/leaderboard/standard", "3rd_party/leaderboard/bench2drive",
        ]

        failed = launch(root / "out-failed", "standard", LEAD_FIXTURE_EVALUATOR_RC="19")
        assert failed.returncode == 19
        assert not (root / "out-failed" / "checkpoint_endpoint.json").exists()

        malformed = launch(root / "out-malformed", "standard", LEAD_FIXTURE_SCORE_MODE="malformed")
        assert malformed.returncode == 2 and "valid score JSON" in malformed.stderr

        unfinished = launch(root / "out-unfinished", "bench2drive", LEAD_FIXTURE_SCORE_MODE="unfinished")
        assert unfinished.returncode == 2 and "did not finish an eligible evaluation" in unfinished.stderr
        assert launch(root / "out-repeated", "standard", REPETITIONS="2").returncode == 0

        preserved = root / "out-preserved"
        preserved.mkdir()
        keep = preserved / "keep.json"
        keep.write_text('{"keep":true}', encoding="utf-8")
        refusal = launch(preserved, "standard")
        assert refusal.returncode == 2 and "refusing to reuse" in refusal.stderr
        assert keep.read_text(encoding="utf-8") == '{"keep":true}'

        old_python = launch(root / "out-py39", "standard", python_frontend=python_39)
        assert old_python.returncode == 2 and "requires Python 3.10-3.12" in old_python.stderr


def main():
    _check_agent_entrypoint()
    _check_bash_launcher()
    print("PASS: PR10 LEAD setup, route command/target binding, first brake and route/speed control; bash launcher through pinned fake evaluator")
    print("Synthetic CPU frontend and launcher checks only; no CARLA rollout or official score was produced.")


if __name__ == "__main__":
    main()
