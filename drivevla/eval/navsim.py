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
import shlex
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    from omegaconf import OmegaConf
except ImportError:  # pragma: no cover - allow pure-Python helper tests without Hydra/OmegaConf
    OmegaConf = None  # type: ignore[assignment]

from drivevla.eval.registry import SubprocessEvaluator, _select, average_row, fresh_eval_dir, register
from drivevla.navsim_devkit import (
    DEFAULT_NAVSIM_TREE,
    DEVKITS,
    REPO_ROOT,
    default_devkit_root,
    devkit_root,
    ensure_navsim_on_path,
)

logger = logging.getLogger(__name__)

# One agent process: a worker pool would build one 3B model per worker.
FINAL_OVERRIDES = ["worker=sequential"]
TWO_STAGE_ENTRY = "run_pdm_score.py"  # NAVSIM 2.0 two-stage EPDMS
POSE_INTERVAL_S = 0.5
SCORE_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "score_navsim.py"


def _python_argv() -> List[str]:
    raw = os.environ.get("DRIVEVLA_PYTHON", "").strip()
    return shlex.split(raw) if raw else [sys.executable]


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
        self.shard_index = int(_select(section, "shard_index") or 0)
        self.num_shards = int(_select(section, "num_shards") or 1)
        if self.num_shards < 1 or not (0 <= self.shard_index < self.num_shards):
            raise ValueError(
                f"invalid NAVSIM shard config: shard_index={self.shard_index}, num_shards={self.num_shards}"
            )
        self.export_trajectories = bool(_select(section, "export_trajectories", default=False))
        self.final_in_process = bool(_select(section, "final_in_process", default=False))
        self.in_process = self.final_in_process

    def split(self) -> str:
        return str(_select(self.section, "split") or "navtest")

    def split_overrides(self) -> List[str]:
        return [f"train_test_split={self.split()}"] + [str(o) for o in (_select(self.section, "split_overrides") or [])]

    def data_overrides(self) -> List[str]:
        """Shared split, data-path, and scene-filter overrides seen identically by eval_loader and the official scorer."""
        shared_prefixes = ("navsim_log_path=", "sensor_blobs_path=", "synthetic_scenes_path=", "train_test_split.")
        extra = [
            str(o) for o in (_select(self.section, "overrides") or [])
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
            f"experiment_name={_select(self.cfg, 'experiment_name') or 'unidrivevla'}_{tag}",
            f"output_dir={out_dir.resolve().as_posix()}",
        ]
        metric_cache = _select(self.section, "metric_cache_path")
        if metric_cache:
            out.append(f"metric_cache_path={metric_cache}")
        return out + [str(o) for o in (_select(self.section, "overrides") or [])]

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
            "_target_": "drivevla.adapters.navsim_agent.UniDriveVLANavsimAgent",
            "_convert_": "all",
            "policy": policy,
            "seed": seed,
        }
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(agent), config_dir / "agent" / "trained_agent.yaml")

    def child_env(self):
        env = super().child_env()
        env["PYTHONHASHSEED"] = str(int(_select(self.cfg, "seed") or 0) % (2**32))
        paths = (str(devkit_root()), str(SCORE_SCRIPT.parents[2]), env.get("PYTHONPATH"))
        env["PYTHONPATH"] = os.pathsep.join(path for path in paths if path)
        return env

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        self.agent_config(ckpt, config_dir)
        overrides = self.overrides(config_dir, out_dir, tag, "trained_agent") + FINAL_OVERRIDES
        entry = scoring_entry(root, self.two_stage(root))
        return [*_python_argv(), str(SCORE_SCRIPT), entry, *overrides]

    def replay_command(self, trajectories: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create({"_target_": "drivevla.eval.navsim_replay.ReplayAgent",
                              "trajectories_path": str(trajectories.resolve())}),
            config_dir / "agent" / "replay_agent.yaml",
        )
        entry = scoring_entry(root, self.two_stage(root))
        return [*_python_argv(), str(SCORE_SCRIPT), entry, *self.overrides(config_dir, out_dir, tag, "replay_agent")]

    def release(self) -> None:
        self.loader = None  # its worker transform holds the policy

    def finish(self, final_ckpt: Optional[Path]):
        if self.in_process:
            # Final evaluation was already generated across training GPUs and queued for CPU replay.
            prev_on_end = self.on_end
            self.on_end = False
            try:
                return super().finish(None)
            finally:
                self.on_end = prev_on_end
        return super().finish(final_ckpt)

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        trajectories = self.generate(trainer, tag)
        if getattr(self, "num_shards", 1) > 1:
            if trainer.ctx.is_main:
                logger.info(
                    "NAVSIM shard %d/%d exported; skipping partial-shard official replay scoring until shards are merged",
                    getattr(self, "shard_index", 0), getattr(self, "num_shards", 1),
                )
            return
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
            from hydra import compose, initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra
            from hydra.core.hydra_config import HydraConfig

            from drivevla.data import make_loader
            from drivevla.data.navsim import navsim_loader
            from drivevla.data.registry import evaluation_params, with_worker_transform

            split_cfg = None
            if GlobalHydra.instance().is_initialized():
                try:
                    split_cfg = compose(config_name=HydraConfig.get().job.config_name, overrides=self.data_overrides())
                except ValueError:
                    GlobalHydra.instance().clear()
            if split_cfg is None:
                config_dir = Path(__file__).resolve().parents[1] / "config"
                with initialize_config_dir(config_dir=str(config_dir), version_base=None):
                    split_cfg = compose(config_name="train", overrides=["data=navsim", *self.data_overrides()])
            select_policy = getattr(trainer.agent, "policy_for_source", None)
            policy = select_policy("navsim") if callable(select_policy) else trainer.agent
            dataset = navsim_loader(split_cfg, policy, "test")
            if getattr(self, "num_shards", 1) > 1:
                from drivevla.eval.sharding import ShardedDataset
                dataset = ShardedDataset(dataset, getattr(self, "shard_index", 0), self.num_shards)
            dataset = with_worker_transform(dataset, policy)
            params = evaluation_params(trainer.cfg)
            eval_bs = _select(self.section, "batch_size")
            if eval_bs is not None:
                eval_bs = int(eval_bs)
                if eval_bs < 1:
                    raise ValueError("evaluator.batch_size must be positive")
                params["batch_size"] = eval_bs
            self.loader = make_loader(dataset, params, False, trainer.ctx.rank,
                                      trainer.ctx.world_size, pad_eval=trainer.args.strategy == "fsdp")
        return self.loader

    def generate(self, trainer, tag: str) -> Optional[Path]:
        """Trajectories of every split scene from the trainer's model, gathered into one pickle on rank 0."""
        from drivevla.adapters import predict

        from drivevla.data.registry import horizon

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
            num_shards = getattr(self, "num_shards", 1)
            shard_index = getattr(self, "shard_index", 0)
            if getattr(self, "export_trajectories", False) or num_shards > 1:
                from drivevla.eval.sharding import write_trajectories_table

                shard_name = (
                    f"trajectories_shard_{shard_index:03d}_of_{num_shards:03d}.parquet"
                    if num_shards > 1 else "trajectories.parquet"
                )
                write_trajectories_table(
                    merged, out_dir / shard_name,
                    shard_index=shard_index, num_shards=num_shards,
                    metadata={"split": self.split(), "tag": tag},
                )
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
        if coverage.get("scoring_error"):
            raise ValueError(f"NAVSIM scorer reported scoring_error: {coverage['scoring_error']}")
        if coverage["split"] != self.split():
            raise ValueError(f"NAVSIM scorer ran split {coverage['split']!r}, expected {self.split()!r}")
        root = devkit_root()
        if self.two_stage(root) and coverage["two_stage"] is not True:
            raise ValueError(f"NAVSIM split {self.split()} was not scored with synthetic scenes")
        tokens = self.aggregate_tokens(root, coverage["two_stage"], coverage["entry"])
        return {**average_row(csvs[-1], tokens, coverage["tokens"]),
                "scored_scenes": len(coverage["tokens"]), "csv": str(csvs[-1])}
