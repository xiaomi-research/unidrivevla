"""Regression tests for the vendored in-repo navsim1.1/ and navsim2.0/ (v2.2) devkits."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

NAVSIM_11 = REPO_ROOT / "navsim1.1"
NAVSIM_20 = REPO_ROOT / "navsim2.0"

TEXT_EXTENSIONS = {
    ".py", ".yaml", ".yml", ".txt", ".sh", ".md", ".cfg", ".toml", ".ini", ".json", ".rst",
}


def _load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_navsim_dataclasses(tree_root: Path):
    """Load a vendored navsim/common/dataclasses.py with minimal external stubs when nuplan is absent."""
    stubs = {}

    def _pkg(name: str, **attrs):
        mod = types.ModuleType(name)
        mod.__path__ = []
        for k, v in attrs.items():
            setattr(mod, k, v)
        stubs[name] = mod
        return mod

    class _Dummy:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    if importlib.util.find_spec("pyquaternion") is None:
        _pkg("pyquaternion", Quaternion=_Dummy)

    if importlib.util.find_spec("nuplan") is None:
        _pkg("nuplan")
        _pkg("nuplan.common")
        _pkg("nuplan.common.actor_state")
        _pkg("nuplan.common.actor_state.state_representation", StateSE2=_Dummy)
        _pkg("nuplan.common.maps")
        _pkg("nuplan.common.maps.abstract_map", AbstractMap=_Dummy)
        _pkg("nuplan.common.maps.maps_datatypes", TrafficLightStatuses=_Dummy)
        _pkg("nuplan.common.maps.nuplan_map")
        _pkg("nuplan.common.maps.nuplan_map.map_factory", get_maps_api=lambda *a, **kw: None)
        _pkg("nuplan.database")
        _pkg("nuplan.database.maps_db")
        _pkg("nuplan.database.maps_db.gpkg_mapsdb", MAP_LOCATIONS={})
        _pkg("nuplan.database.utils")
        _pkg("nuplan.database.utils.pointclouds")
        _pkg("nuplan.database.utils.pointclouds.lidar", LidarPointCloud=_Dummy)
        _pkg("nuplan.planning")
        _pkg("nuplan.planning.simulation")
        _pkg("nuplan.planning.simulation.observation")
        _pkg("nuplan.planning.simulation.observation.observation_type", DetectionsTracks=_Dummy)
        _pkg("nuplan.planning.simulation.trajectory")
        _pkg("nuplan.planning.simulation.trajectory.trajectory_sampling", TrajectorySampling=_Dummy)

    _pkg("navsim")
    _pkg("navsim.planning")
    _pkg("navsim.planning.simulation")
    _pkg("navsim.planning.simulation.planner")
    _pkg("navsim.planning.simulation.planner.pdm_planner")
    _pkg("navsim.planning.simulation.planner.pdm_planner.utils")
    _pkg(
        "navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils",
        convert_absolute_to_relative_se2_array=lambda *a, **kw: None,
    )

    mod_name = f"_vendored_dataclasses_{tree_root.name.replace('.', '_')}"
    with patch.dict(sys.modules, stubs):
        return _load_module_from_path(mod_name, tree_root / "navsim" / "common" / "dataclasses.py")


def _load_eval_navsim_module():
    """Import drivevla.eval.navsim even in lightweight CPU envs without omegaconf/torch."""
    if importlib.util.find_spec("omegaconf") is not None and importlib.util.find_spec("torch") is not None:
        import drivevla.eval.navsim as eval_navsim

        return eval_navsim

    # Bypass drivevla.eval.__init__ (which imports torch-dependent openloop evaluators) while using
    # the real drivevla.eval.registry and drivevla.eval.navsim modules.
    eval_pkg = types.ModuleType("drivevla.eval")
    eval_pkg.__path__ = [str(REPO_ROOT / "drivevla" / "eval")]
    with patch.dict(sys.modules, {"drivevla.eval": eval_pkg}):
        _load_module_from_path("drivevla.eval.registry", REPO_ROOT / "drivevla" / "eval" / "registry.py")
        return _load_module_from_path("drivevla.eval.navsim", REPO_ROOT / "drivevla" / "eval" / "navsim.py")


def test_zero_recogdrive_references():
    """Neither vendored NAVSIM tree may contain ReCogDrive files or references."""
    forbidden_rel_paths = {
        NAVSIM_11: [
            "navsim/agents/recogdrive",
            "navsim/agents/intervl_agent.py",
            "navsim/agents/qwen_agent.py",
            "navsim/planning/script/config/common/agent/recogdrive_agent.yaml",
            "navsim/planning/script/config/common/agent/recogdrive_template.yaml",
            "navsim/planning/script/config/common/agent/internvl_agent.yaml",
            "navsim/planning/script/config/common/agent/qwen_agent.yaml",
            "navsim/planning/script/config/common/preflight",
            "navsim/planning/script/run_recogdrive_infer.py",
            "navsim/planning/script/run_recogdrive_train.py",
            "navsim/planning/script/run_pdm_score_recogdrive.py",
            "navsim/planning/script/run_pdm_score_internvl.py",
            "navsim/planning/script/run_pdm_score_qwen.py",
            "navsim/planning/script/plt_all_log.py",
            "navsim/planning/script/plt_all_vis.py",
            "navsim/planning/script/run_generate_dataset.py",
            "navsim/planning/script/run_generate_dataset_pipeline.py",
        ],
        NAVSIM_20: [
            "navsim/agents/recogdrive",
            "navsim/planning/script/config/common/agent/recogdrive_agent.yaml",
            "navsim/planning/script/config/common/agent/recogdrive_template.yaml",
            "navsim/planning/script/config/common/preflight",
            "navsim/planning/script/run_recogdrive_infer.py",
            "navsim/planning/script/run_recogdrive_train.py",
        ],
    }

    recog_pat = re.compile(r"recogdrive", re.IGNORECASE)
    drivevla_pat = re.compile(r"\bdrivevla\b", re.IGNORECASE)

    for tree_root, banned in forbidden_rel_paths.items():
        assert (tree_root / "navsim").is_dir(), f"Missing vendored tree: {tree_root}"
        for rel in banned:
            assert not (tree_root / rel).exists(), f"Leftover ReCogDrive path still present: {tree_root / rel}"

        hits = []
        for path in tree_root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
                continue
            if path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            if recog_pat.search(path.name) or recog_pat.search(text):
                hits.append(f"recogdrive:{path.relative_to(REPO_ROOT)}")
            if drivevla_pat.search(text):
                hits.append(f"drivevla:{path.relative_to(REPO_ROOT)}")
        assert not hits, f"Unexpected ReCogDrive/drivevla references in {tree_root.name}: {hits}"


def test_sensor_config_load_image_path_both_trees():
    """Both navsim1.1 and navsim2.0 support SensorConfig(..., load_image_path=True) cleanly."""
    expected_cams = {"cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0"}

    for tree_root in (NAVSIM_11, NAVSIM_20):
        dc = _load_navsim_dataclasses(tree_root)
        SensorConfig = dc.SensorConfig
        Cameras = dc.Cameras

        cfg = SensorConfig(
            cam_f0=[3], cam_l0=[3], cam_l1=[3], cam_l2=[3],
            cam_r0=[3], cam_r1=[3], cam_r2=[3], cam_b0=[3],
            lidar_pc=False,
            load_image_path=True,
        )
        assert cfg.load_image_path is True
        sensors_at_3 = cfg.get_sensors_at_iteration(3)
        assert "load_image_path" not in sensors_at_3
        assert set(sensors_at_3) == expected_cams
        assert cfg.get_sensors_at_iteration(0) == []

        all_cfg = SensorConfig.build_all_sensors(include=[3], load_image_path=True)
        assert all_cfg.load_image_path is True
        all_at_3 = all_cfg.get_sensors_at_iteration(3)
        assert "load_image_path" not in all_at_3
        assert set(all_at_3) == expected_cams | {"lidar_pc"}

        no_cfg = SensorConfig.build_no_sensors()
        assert no_cfg.load_image_path is False
        assert no_cfg.get_sensors_at_iteration(3) == []

        # Verify Cameras.from_camera_dict handles both path-only and decoded-array modes.
        with tempfile.TemporaryDirectory(prefix=f"navsim-cam-{tree_root.name}-") as tmp:
            tmp_path = Path(tmp)
            cam_dict = {
                name.upper(): {
                    "data_path": f"{name}.png",
                    "sensor2lidar_rotation": np.eye(3, dtype=np.float32),
                    "sensor2lidar_translation": np.zeros(3, dtype=np.float32),
                    "cam_intrinsic": np.eye(3, dtype=np.float32),
                    "distortion": np.zeros(5, dtype=np.float32),
                }
                for name in expected_cams
            }
            # Non-existent PNG proves Image.open is NOT called when load_image_path=True.
            cams_paths = Cameras.from_camera_dict(tmp_path, cam_dict, ["cam_f0"], load_image_path=True)
            assert cams_paths.cam_f0.image == tmp_path / "cam_f0.png"
            assert cams_paths.cam_l0.image is None

            # Real PNG proves decoded array path still works when load_image_path=False.
            Image.fromarray(np.full((8, 12, 3), 77, dtype=np.uint8)).save(tmp_path / "cam_f0.png")
            cams_arrays = Cameras.from_camera_dict(tmp_path, cam_dict, ["cam_f0"], load_image_path=False)
            assert isinstance(cams_arrays.cam_f0.image, np.ndarray)
            assert cams_arrays.cam_f0.image.shape == (8, 12, 3)


def test_vendored_configs_and_scripts_hygiene():
    """Verify caching scripts, default_training.yaml, dual SceneLoader, and v2.2 assets."""
    for tree_root in (NAVSIM_11, NAVSIM_20):
        caching_src = (tree_root / "navsim" / "planning" / "script" / "run_dataset_caching.py").read_text(encoding="utf-8")
        assert 'load_image_path=getattr(agent, "load_image_path", False)' in caching_src
        assert "load_image_path=True" not in caching_src

        dataloader_src = (tree_root / "navsim" / "common" / "dataloader.py").read_text(encoding="utf-8")
        assert 'getattr(sensor_config, "load_image_path", False)' in dataloader_src

        training_yaml = yaml.safe_load(
            (tree_root / "navsim" / "planning" / "script" / "config" / "training" / "default_training.yaml").read_text(
                encoding="utf-8"
            )
        )
        assert isinstance(training_yaml, dict)
        assert "drivevla_base" not in training_yaml.get("defaults", [])
        assert "pkg://drivevla.config.hydra" not in training_yaml.get("hydra", {}).get("searchpath", [])

    # Verify v2.2 additions in navsim2.0
    assert (NAVSIM_20 / "navsim" / "planning" / "script" / "run_pdm_score_one_stage.py").is_file()
    assert (NAVSIM_20 / "navsim" / "planning" / "script" / "run_pdm_score.py").is_file()
    splits_20 = NAVSIM_20 / "navsim" / "planning" / "script" / "config" / "common" / "train_test_split"
    assert (splits_20 / "navhard_two_stage.yaml").is_file()
    assert (splits_20 / "navsafe_two_stage.yaml").is_file()
    policy_src = (
        NAVSIM_20 / "navsim" / "traffic_agents_policies" / "abstract_traffic_agents_policy.py"
    ).read_text(encoding="utf-8")
    assert re.search(r"\bnp\.bool\b", policy_src) is None


def test_standalone_setup_py():
    """Both navsim1.1/setup.py and navsim2.0/setup.py must be standalone setuptools scripts."""
    expected_versions = {NAVSIM_11: "1.1.0", NAVSIM_20: "2.2.0"}
    import setuptools

    for tree_root, expected_version in expected_versions.items():
        setup_path = tree_root / "setup.py"
        src = setup_path.read_text(encoding="utf-8")
        assert "runpy" not in src, f"{setup_path} must not forward to a parent setup.py"
        assert "parents[1]" not in src, f"{setup_path} must not reference parent directory"
        ast.parse(src, filename=str(setup_path))

        captured = {}
        orig_cwd = os.getcwd()
        try:
            with patch.object(setuptools, "setup", side_effect=lambda **kw: captured.update(kw)):
                code = compile(src, str(setup_path), "exec")
                exec(code, {"__file__": str(setup_path), "__name__": "__main__"})
        finally:
            os.chdir(orig_cwd)

        assert captured["name"] == "navsim"
        assert captured["version"] == expected_version
        assert "navsim" in captured["packages"]
        assert all(p == "navsim" or p.startswith("navsim.") for p in captured["packages"])
        assert captured["package_data"] == {"navsim": ["planning/script/config/**/*.yaml"]}
        reqs = captured["install_requires"]
        assert len(reqs) >= 20
        assert all(r and "#" not in r for r in reqs), f"Malformed requirements in {setup_path}: {reqs}"


def test_devkit_resolution_and_mismatch_guards():
    """Test default in-repo devkit auto-selection, explicit override, and NAVSIM_TREE guards."""
    from drivevla.navsim_devkit import (
        default_devkit_root,
        devkit_root,
        ensure_navsim_on_path,
        resolve_hydra_config_dir,
        resolve_navsim_tree,
    )

    def _clean_navsim_modules():
        return {k: v for k, v in sys.modules.items() if k != "navsim" and not k.startswith("navsim.")}

    def _clean_sys_path():
        blocked = {str(NAVSIM_11.resolve()), str(NAVSIM_20.resolve())}
        return [p for p in sys.path if str(Path(p).resolve()) not in blocked] if sys.path else []

    orig_path = list(sys.path)
    orig_modules = dict(sys.modules)
    try:
        # 1. Default (neither NAVSIM_TREE nor NAVSIM_DEVKIT_ROOT set) -> in-repo navsim1.1
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NAVSIM_TREE", None)
            os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
            sys.path[:] = _clean_sys_path()
            for k in list(sys.modules):
                if k == "navsim" or k.startswith("navsim."):
                    sys.modules.pop(k, None)
            assert default_devkit_root() == NAVSIM_11
            assert ensure_navsim_on_path() == NAVSIM_11
            assert devkit_root() == NAVSIM_11

        # 2. NAVSIM_TREE=2.0 -> in-repo navsim2.0
        with patch.dict(os.environ, {"NAVSIM_TREE": "2.0"}, clear=False):
            os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
            sys.path[:] = _clean_sys_path()
            for k in list(sys.modules):
                if k == "navsim" or k.startswith("navsim."):
                    sys.modules.pop(k, None)
            assert default_devkit_root() == NAVSIM_20
            assert ensure_navsim_on_path() == NAVSIM_20
            assert devkit_root() == NAVSIM_20

        # 3. Explicit NAVSIM_DEVKIT_ROOT honored when NAVSIM_TREE matches or is unset
        with patch.dict(os.environ, {"NAVSIM_DEVKIT_ROOT": str(NAVSIM_20)}, clear=False):
            os.environ.pop("NAVSIM_TREE", None)
            sys.path[:] = _clean_sys_path()
            for k in list(sys.modules):
                if k == "navsim" or k.startswith("navsim."):
                    sys.modules.pop(k, None)
            assert devkit_root() == NAVSIM_20

        # 4. NAVSIM_TREE disagrees with explicit NAVSIM_DEVKIT_ROOT -> ValueError
        with patch.dict(os.environ, {"NAVSIM_TREE": "1.1", "NAVSIM_DEVKIT_ROOT": str(NAVSIM_20)}, clear=False):
            sys.path[:] = _clean_sys_path()
            for k in list(sys.modules):
                if k == "navsim" or k.startswith("navsim."):
                    sys.modules.pop(k, None)
            try:
                devkit_root()
            except ValueError as exc:
                assert "disagrees" in str(exc)
            else:
                raise AssertionError("NAVSIM_TREE=1.1 with NAVSIM_DEVKIT_ROOT=navsim2.0 should fail")

        # 5. Invalid NAVSIM_TREE -> ValueError
        with patch.dict(os.environ, {"NAVSIM_TREE": "3.0"}, clear=False):
            os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
            try:
                ensure_navsim_on_path()
            except ValueError as exc:
                assert "NAVSIM_TREE" in str(exc)
            else:
                raise AssertionError("Invalid NAVSIM_TREE=3.0 should fail")

        # 6. Monkeypatched sys.modules["navsim"] keeps working + enforces NAVSIM_TREE guard
        with tempfile.TemporaryDirectory(prefix="navsim-stub-") as tmp:
            fake_root = Path(tmp) / "navsim1.1"
            fake_pkg = fake_root / "navsim"
            fake_pkg.mkdir(parents=True)
            fake_init = fake_pkg / "__init__.py"
            fake_init.write_text("", encoding="utf-8")
            stub = types.ModuleType("navsim")
            stub.__file__ = str(fake_init)

            with patch.dict(sys.modules, {"navsim": stub}), patch.dict(os.environ, {"NAVSIM_TREE": "1.1"}, clear=False):
                os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
                assert devkit_root() == fake_root.resolve()

            with patch.dict(sys.modules, {"navsim": stub}), patch.dict(os.environ, {"NAVSIM_TREE": "2.0"}, clear=False):
                os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
                try:
                    devkit_root()
                except ValueError as exc:
                    assert "disagrees" in str(exc)
                else:
                    raise AssertionError("NAVSIM_TREE=2.0 with imported navsim1.1 stub should fail")

        # 7. resolve_navsim_tree (including whitespace strip) and resolve_hydra_config_dir
        with patch.dict(os.environ, {"NAVSIM_TREE": " 2.0 "}, clear=False):
            os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
            sys.path[:] = _clean_sys_path()
            for k in list(sys.modules):
                if k == "navsim" or k.startswith("navsim."):
                    sys.modules.pop(k, None)
            assert resolve_navsim_tree() == "2.0"
            assert resolve_navsim_tree(" 1.1 ") == "1.1"
            cfg_11 = resolve_hydra_config_dir("1.1", "training")
            assert cfg_11.is_dir() and cfg_11 == NAVSIM_11 / "navsim" / "planning" / "script" / "config" / "training"
            cfg_20 = resolve_hydra_config_dir("2.0", "pdm_scoring")
            assert cfg_20.is_dir() and cfg_20 == NAVSIM_20 / "navsim" / "planning" / "script" / "config" / "pdm_scoring"

        # 8. Non-DEVKITS find_spec("navsim") (e.g. site-packages/navsim) must fall through to vendored navsim1.1
        with tempfile.TemporaryDirectory(prefix="site-navsim-") as tmp:
            fake_site = Path(tmp) / "site-packages" / "navsim" / "__init__.py"
            fake_site.parent.mkdir(parents=True)
            fake_site.write_text("", encoding="utf-8")
            fake_spec = types.SimpleNamespace(origin=str(fake_site))
            with patch.dict(os.environ, {}, clear=False), patch("importlib.util.find_spec", return_value=fake_spec):
                os.environ.pop("NAVSIM_TREE", None)
                os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
                sys.path[:] = _clean_sys_path()
                for k in list(sys.modules):
                    if k == "navsim" or k.startswith("navsim."):
                        sys.modules.pop(k, None)
                assert ensure_navsim_on_path() == NAVSIM_11
    finally:
        sys.path[:] = orig_path
        sys.modules.clear()
        sys.modules.update(orig_modules)


def test_scoring_entry_and_aggregate_tokens_for_vendored_trees():
    """Verify scoring_entry() and aggregate_tokens() against the real vendored trees."""
    eval_navsim = _load_eval_navsim_module()
    scoring_entry = eval_navsim.scoring_entry
    NavsimEvaluator = eval_navsim.NavsimEvaluator

    # navsim1.1 one-stage
    entry_11 = scoring_entry(NAVSIM_11, two_stage=False)
    assert entry_11 == "run_pdm_score.py"
    assert NavsimEvaluator.aggregate_tokens(None, NAVSIM_11, False, entry_11) == ("average",)

    # navsim2.0 (v2.2) one-stage
    entry_20_one = scoring_entry(NAVSIM_20, two_stage=False)
    assert entry_20_one == "run_pdm_score_one_stage.py"
    assert NavsimEvaluator.aggregate_tokens(None, NAVSIM_20, False, entry_20_one) == (
        "average_all_frames",
        "average",
    )

    # navsim2.0 (v2.2) two-stage
    entry_20_two = scoring_entry(NAVSIM_20, two_stage=True)
    assert entry_20_two == "run_pdm_score.py"
    assert NavsimEvaluator.aggregate_tokens(None, NAVSIM_20, True, entry_20_two) == (
        "pseudo_closed_loop",
        "extended_pdm_score_combined",
    )

    # Mismatched entry for navsim2.0 one-stage must raise ValueError
    try:
        NavsimEvaluator.aggregate_tokens(None, NAVSIM_20, False, "run_pdm_score.py")
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("Mismatched entry for navsim2.0 one-stage should raise ValueError")


def main():
    tests = [
        test_zero_recogdrive_references,
        test_sensor_config_load_image_path_both_trees,
        test_vendored_configs_and_scripts_hygiene,
        test_standalone_setup_py,
        test_devkit_resolution_and_mismatch_guards,
        test_scoring_entry_and_aggregate_tokens_for_vendored_trees,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK: {len(tests)}/{len(tests)} vendored NAVSIM checks passed")


if __name__ == "__main__":
    main()
