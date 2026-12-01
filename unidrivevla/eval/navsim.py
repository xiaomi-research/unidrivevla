"""NAVSIM PDMS (1.1) / EPDMS (2.0) through each tree's own scoring entry: navtest-style splits with the one-stage
entry, the 2.0 two-stage splits (navhard_two_stage, navsafe_two_stage, ...) with the official two-stage one.

During training the trainer's model generates the trajectories on the training GPUs (like validation), second-stage
synthetic scenes included, and the official scoring runs on CPU in the background with a replay agent, so evaluation
never loads a second model onto the GPUs training uses. The final evaluation runs the trained agent once training
has ended. The agent's eval forward returns `pred_traj`, (batch, poses, 3) in the ego frame at 0.5 s spacing.
"""

import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

from omegaconf import OmegaConf

from unidrivevla.eval.registry import SubprocessEvaluator, average_row, fresh_eval_dir, register

logger = logging.getLogger(__name__)

DEVKITS = ("navsim1.1", "navsim2.0")
# One agent process: a worker pool would build one 3B model per worker.
FINAL_OVERRIDES = ["worker=sequential"]
TWO_STAGE_ENTRY = "run_pdm_score.py"  # NAVSIM 2.0 two-stage EPDMS
POSE_INTERVAL_S = 0.5
SCORE_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "score_navsim.py"


def devkit_root() -> Path:
    import navsim

    root = Path(navsim.__file__).resolve().parents[1]
    if root.name not in DEVKITS:
        raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {root}")
    tree = os.environ.get("NAVSIM_TREE")
    if tree and root.name != f"navsim{tree}":
        raise ValueError(f"NAVSIM_TREE={tree} disagrees with imported devkit {root}")
    return root


def scoring_entry(root: Path, two_stage: bool) -> str:
    """The 2.x releases that score two-stage splits keep one-stage scoring in run_pdm_score_one_stage.py; NAVSIM 1.1
    and 2.0 itself (v2.0) score with run_pdm_score.py."""
    if two_stage:
        return TWO_STAGE_ENTRY
    one_stage = root / "navsim" / "planning" / "script" / "run_pdm_score_one_stage.py"
    return one_stage.name if one_stage.is_file() else "run_pdm_score.py"


@register("navsim")
class NavsimEvaluator(SubprocessEvaluator):
    def __init__(self, cfg, section, output_dir: Path):
        super().__init__(cfg, section, output_dir)
        self.loader = None

    def split(self) -> str:
        return str(OmegaConf.select(self.section, "split") or "navtest")

    def split_overrides(self) -> List[str]:
        return [f"train_test_split={self.split()}"] + [str(o) for o in (OmegaConf.select(self.section, "split_overrides") or [])]

    def data_overrides(self) -> List[str]:
        """Shared split, data-path, and scene-filter overrides seen identically by eval_loader and the official scorer."""
        shared_prefixes = ("navsim_log_path=", "sensor_blobs_path=", "synthetic_scenes_path=", "train_test_split.")
        extra = [
            str(o) for o in (OmegaConf.select(self.section, "overrides") or [])
            if str(o).lstrip("+").startswith(shared_prefixes)
        ]
        merged: List[str] = []
        seen_keys: Dict[str, int] = {}
        for item in [*self.split_overrides(), *extra]:
            key = item.split("=", 1)[0].lstrip("+")
            if key in seen_keys:
                merged[seen_keys[key]] = item
            else:
                seen_keys[key] = len(merged)
                merged.append(item)
        return merged

    def two_stage(self, root: Path) -> bool:
        split = self.split()
        two_stage = "_two_stage" in split
        if two_stage and root.name != "navsim2.0":
            raise ValueError(f"split {split} needs the NAVSIM 2.0 devkit, found {root}")
        return two_stage

    def aggregate_tokens(self, root: Path, two_stage: bool, entry: str) -> tuple:
        """Exact official aggregate row names for the selected devkit and split protocol."""
        if type(two_stage) is not bool or entry != scoring_entry(root, two_stage):
            raise ValueError(f"NAVSIM scorer {entry!r} does not match the resolved split protocol")
        if root.name == "navsim1.1" and not two_stage:
            return ("average",)
        if root.name == "navsim2.0":
            if two_stage:
                return ("pseudo_closed_loop", "extended_pdm_score_combined")
            if entry == TWO_STAGE_ENTRY:
                # v2.0 emits a pseudo-closed-loop row even for splits with no second-stage scenes.
                return ("average_all_frames",)
            return ("average_all_frames", "average")
        raise ValueError(f"cannot pick a NAVSIM aggregate row for devkit {root}")

    def overrides(self, config_dir: Path, out_dir: Path, tag: str, agent: str) -> List[str]:
        out = [
            f"hydra.searchpath=[pkg://navsim.planning.script.config.common,file://{config_dir.resolve().as_posix()}]",
            f"agent={agent}",
            *self.split_overrides(),
            f"experiment_name={OmegaConf.select(self.cfg, 'experiment_name') or 'unidrivevla'}_{tag}",
            f"output_dir={out_dir.resolve().as_posix()}",
        ]
        metric_cache = OmegaConf.select(self.section, "metric_cache_path")
        if metric_cache:
            out.append(f"metric_cache_path={metric_cache}")
        return out + [str(o) for o in (OmegaConf.select(self.section, "overrides") or [])]

    def agent_config(self, ckpt: Path, config_dir: Path) -> None:
        """The NAVSIM wrapper around the trained policy: canonical NAVSIM features, the policy's transform and forward."""
        policy = OmegaConf.to_container(self.cfg.agent, resolve=True)
        policy["checkpoint_path"] = str(ckpt)
        policy["_recursive_"] = False
        if "profiles" in policy:
            policy["exact_resume"] = False
            policy["checkpoint_frame"] = None  # this full model export records the frame for each profile
        seed = int(OmegaConf.select(self.cfg, "seed") or 0)
        agent = {
            "_target_": "unidrivevla.adapters.navsim_agent.UniDriveVLANavsimAgent",
            "_convert_": "all",
            "policy": policy,
            "seed": seed,
        }
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(agent), config_dir / "agent" / "trained_agent.yaml")

    def child_env(self):
        env = super().child_env()
        env["PYTHONHASHSEED"] = str(int(OmegaConf.select(self.cfg, "seed") or 0) % (2**32))
        paths = (str(devkit_root()), str(SCORE_SCRIPT.parents[2]), env.get("PYTHONPATH"))
        env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
        return env

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        self.agent_config(ckpt, config_dir)
        overrides = self.overrides(config_dir, out_dir, tag, "trained_agent") + FINAL_OVERRIDES
        entry = scoring_entry(root, self.two_stage(root))
        return [sys.executable, str(SCORE_SCRIPT), entry, *overrides]

    def replay_command(self, trajectories: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create({"_target_": "unidrivevla.eval.navsim_replay.ReplayAgent",
                              "trajectories_path": str(trajectories.resolve())}),
            config_dir / "agent" / "replay_agent.yaml",
        )
        entry = scoring_entry(root, self.two_stage(root))
        return [sys.executable, str(SCORE_SCRIPT), entry, *self.overrides(config_dir, out_dir, tag, "replay_agent")]

    def release(self) -> None:
        self.loader = None  # its worker transform holds the policy

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        trajectories = self.generate(trainer, tag)
        if trainer.ctx.is_main and trajectories is not None:
            out_dir = trajectories.parent
            try:
                env = {**self.child_env(), "CUDA_VISIBLE_DEVICES": ""}
                self.launch(self.replay_command(trajectories, out_dir, tag), out_dir, tag, env)
            except Exception as exc:
                self.fail(tag, f"{type(exc).__name__}: {exc}", out_dir)
                logger.exception("NAVSIM replay evaluation %s could not start", tag)

    def eval_loader(self, trainer):
        if self.loader is None:
            from hydra import compose
            from hydra.core.hydra_config import HydraConfig

            from unidrivevla.data import make_loader
            from unidrivevla.data.navsim import navsim_loader
            from unidrivevla.data.registry import evaluation_params, with_worker_transform

            split_cfg = compose(config_name=HydraConfig.get().job.config_name, overrides=self.data_overrides())
            select_policy = getattr(trainer.agent, "policy_for_source", None)
            policy = select_policy("navsim") if callable(select_policy) else trainer.agent
            dataset = with_worker_transform(navsim_loader(split_cfg, policy, "test"), policy)
            self.loader = make_loader(dataset, evaluation_params(trainer.cfg), False, trainer.ctx.rank,
                                      trainer.ctx.world_size, pad_eval=trainer.args.strategy == "fsdp")
        return self.loader

    def generate(self, trainer, tag: str) -> Optional[Path]:
        """Trajectories of every split scene from the trainer's model, gathered into one pickle on rank 0."""
        from unidrivevla.adapters import predict

        from unidrivevla.data.registry import horizon

        select = getattr(trainer.agent, "policy_for_source", None)
        policy = select("navsim") if callable(select) else trainer.agent
        merged = predict(trainer.model, self.eval_loader(trainer), trainer.ctx, steps=horizon(policy))
        if not trainer.ctx.is_main:
            return None
        out_dir = None
        try:
            out_dir = fresh_eval_dir(self.root, tag)
            from navsim.common.dataclasses import Trajectory
            from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

            trajectories = {
                token: Trajectory(poses, TrajectorySampling(num_poses=len(poses), interval_length=POSE_INTERVAL_S))
                for token, poses in merged.items()
            }
            path = out_dir / "trajectories.pkl"
            with open(path, "xb") as stream:
                pickle.dump(trajectories, stream)
            logger.info("eval %s: %d trajectories from the training model -> %s", out_dir.name,
                        len(trajectories), path)
            return path
        except Exception as exc:
            self.fail(tag, f"{type(exc).__name__}: {exc}", out_dir)
            logger.exception("NAVSIM trajectory export %s failed", tag)
            return None

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        csvs = sorted(out_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
        if not csvs:
            raise ValueError(f"no score csv in {out_dir}")
        coverage = json.loads((out_dir / "navsim_coverage.json").read_text(encoding="utf-8"))
        if coverage["split"] != self.split():
            raise ValueError(f"NAVSIM scorer ran split {coverage['split']!r}, expected {self.split()!r}")
        root = devkit_root()
        if self.two_stage(root) and coverage["two_stage"] is not True:
            raise ValueError(f"NAVSIM split {self.split()} was not scored with synthetic scenes")
        tokens = self.aggregate_tokens(root, coverage["two_stage"], coverage["entry"])
        return {**average_row(csvs[-1], tokens, coverage["tokens"]),
                "scored_scenes": len(coverage["tokens"]), "csv": str(csvs[-1])}
