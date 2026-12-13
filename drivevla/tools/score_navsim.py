"""Run the selected official NAVSIM scorer with complete scene coverage."""

import json
import os
import random
import shlex
import sys
from importlib import import_module
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate


def prepare_coverage(cfg, split, entry, *, narrowed_filter=False, narrowed_synthetic_logs=False):
    from navsim.common.dataloader import MetricCacheLoader

    from drivevla.data.navsim import scene_loader

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    two_stage = getattr(scene_filter, "include_synthetic_scenes", False)
    if "_two_stage" in split and not two_stage:
        raise ValueError(f"NAVSIM split {split} does not enable synthetic scenes in the resolved devkit config")
    if two_stage and entry == "run_pdm_score_one_stage.py":
        raise ValueError(f"NAVSIM split {split} includes synthetic scenes and needs the two-stage scorer")
    loader = scene_loader(cfg, scene_filter, with_sensors=False)
    tokens = list(loader.tokens)
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError(f"NAVSIM split {split} requires a nonempty, unique scene token list")
    synthetic = set(loader.synthetic_scenes_tokens) if two_stage else set()
    originals = set(tokens) - synthetic
    if not originals:
        raise ValueError(f"NAVSIM split {split} loaded no original scenes")
    requested = getattr(scene_filter, "tokens", None)
    cap = getattr(scene_filter, "max_scenes", None)
    if requested is not None:
        expected = set(requested)
        required = min(len(expected), cap) if cap is not None else len(expected)
        if originals - expected or (not narrowed_filter and len(originals) < required):
            raise ValueError(f"NAVSIM split {split} loaded {len(originals)}/{required} requested original scenes "
                             f"(missing examples: {sorted(expected - originals)[:5]})")
    if (requested is None or narrowed_filter) and scene_filter.log_names and cap is None:
        present = {path.stem for path in Path(cfg.navsim_log_path).glob("*.pkl")}
        missing_logs = set(scene_filter.log_names) - present
        if missing_logs:
            raise ValueError(f"NAVSIM split {split} lacks requested logs: {sorted(missing_logs)[:5]}")
    if two_stage:
        missing_synthetic = set(scene_filter.synthetic_scene_tokens or ()) - synthetic
        if not synthetic or (missing_synthetic and not narrowed_synthetic_logs):
            raise ValueError(f"NAVSIM split {split} loaded {len(synthetic)} synthetic scenes and is missing "
                             f"{len(missing_synthetic)} requested synthetic scenes")
    missing = set(tokens) - set(MetricCacheLoader(Path(cfg.metric_cache_path)).tokens)
    if missing:
        raise ValueError(f"NAVSIM split {split}: missing metric cache for {len(missing)}/{len(tokens)} scenes "
                         f"(examples: {sorted(missing)[:5]})")
    with (Path(cfg.output_dir) / "navsim_coverage.json").open("x", encoding="utf-8") as stream:
        json.dump({"split": split, "two_stage": two_stage, "entry": entry, "tokens": tokens,
                   "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
                   "original_scenes": len(originals), "synthetic_scenes": len(synthetic),
                   "original_token_filter_size": len(set(requested)) if requested is not None else None,
                   "max_scenes": cap}, stream)


def main():
    preflight_only = "--preflight-only" in sys.argv[1:]
    if preflight_only:
        sys.argv = [sys.argv[0], *[arg for arg in sys.argv[1:] if arg != "--preflight-only"]]
    if len(sys.argv) < 2 or sys.argv[1] not in ("run_pdm_score.py", "run_pdm_score_one_stage.py"):
        raise SystemExit("choose an official NAVSIM scorer entry")
    if not preflight_only and os.environ.get("PYTHONHASHSEED") in (None, "", "random"):
        # The official scorer iterates set intersections. Python fixes their hash seed at interpreter startup.
        py = shlex.split(os.environ.get("DRIVEVLA_PYTHON", "").strip()) or [sys.executable]
        os.execvpe(py[0], [*py, str(Path(__file__).resolve()), *sys.argv[1:]],
                   {**os.environ, "PYTHONHASHSEED": "0"})
    if not preflight_only:
        import torch

        seed = int(os.environ["PYTHONHASHSEED"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    entry = sys.argv.pop(1)
    pkg_parent = str(Path(__file__).resolve().parents[2])
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)
    from drivevla.navsim_devkit import devkit_root

    root = devkit_root()
    needs_bool_alias = root.name == "navsim2.0" and "bool" not in vars(np)
    if needs_bool_alias:
        np.bool = bool  # v2.0's legacy traffic-policy type annotation is evaluated during import.
    module = import_module("navsim.planning.script." + Path(entry).stem)
    config_dir = Path(module.__file__).resolve().parent / module.CONFIG_PATH

    if preflight_only:
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from drivevla.navsim_preflight import check_navsim_preflight

        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
            cfg = compose(config_name=module.CONFIG_NAME, overrides=list(sys.argv[1:]))
        report = check_navsim_preflight(cfg)
        print(json.dumps(report, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
        return

    @hydra.main(config_path=str(config_dir), config_name=module.CONFIG_NAME, version_base=None)
    def run(cfg):
        split = HydraConfig.get().runtime.choices["train_test_split"]
        keys = {str(o).split("=", 1)[0].lstrip("+") for o in HydraConfig.get().overrides.task}
        # A narrower log/eligibility override intersects a pre-existing token list in the official loader.
        prefix = "train_test_split.scene_filter."
        narrowed = any(prefix + k in keys for k in ("log_names", "has_route", "num_history_frames",
                                                     "num_future_frames", "frame_interval"))
        prepare_coverage(cfg, split, entry, narrowed_filter=narrowed and prefix + "tokens" not in keys,
                         narrowed_synthetic_logs=prefix + "log_names" in keys and prefix + "synthetic_scene_tokens" not in keys)
        if needs_bool_alias:
            startup = Path(cfg.output_dir).resolve() / "worker_startup"
            startup.mkdir()
            (startup / "sitecustomize.py").write_text(
                "import numpy as np\nif 'bool' not in vars(np):\n    np.bool = bool\n", encoding="utf-8")
            os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(startup), os.environ.get("PYTHONPATH"))))
        module.main(cfg)

    run()


if __name__ == "__main__":
    main()
