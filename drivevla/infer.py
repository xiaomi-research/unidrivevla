"""torchrun drivevla/infer.py data=navsim|nuscenes|b2d agent.checkpoint_path=CKPT [overrides]: scores a trained
checkpoint into a fresh output directory. In-process metrics run here; subprocess metrics run after GPU release."""

import gc
import os
import sys
from pathlib import Path

# Keep evaluation output separate and reject reused paths before Hydra writes config files.
if __name__ == "__main__":
    sys.path[0] = str(Path(__file__).resolve().parents[1])  # script entry point needs the package's parent
    from drivevla.navsim_devkit import ensure_navsim_on_path
    from drivevla.run_paths import prepare_run_paths

    prepare_run_paths("infer", sys.argv[1:])
    ensure_navsim_on_path()

import hydra  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from drivevla.adapters import (  # noqa: E402
    initialize_for_inference, load_checkpoint_agent_config, relocate_missing_assets,
)
from drivevla.contract import validate_runtime_contract  # noqa: E402
from drivevla.distributed import parallelize  # noqa: E402
from drivevla.train import Trainer  # noqa: E402
from drivevla.train.runtime_ops import enable_fault_diagnostics  # noqa: E402


def restore_checkpoint_agent_config(cfg: DictConfig, checkpoint: Path, vlm_path_override=None, *, task_overrides=()) -> bool:
    metadata = load_checkpoint_agent_config(checkpoint)
    if metadata is None:
        return False
    agent = OmegaConf.create(metadata)
    target = metadata["_target_"]
    data_loader = str(OmegaConf.select(cfg, "data_loader") or "")
    if target == "drivevla.adapters.multidomain.MultiProfilePolicy":
        profiles = OmegaConf.to_container(agent.profiles, resolve=True)
        sources = (OmegaConf.select(cfg, "multidomain.sources") or []) if data_loader == "multidomain" else [
            {"name": data_loader}
        ]
        missing = sorted({str(source["name"]) for source in sources} - set(profiles))
        if missing:
            raise ValueError(f"checkpoint profiles do not include inference source(s): {missing}")
        agent.exact_resume = False
    else:
        saved_profile = str(OmegaConf.select(agent, "profile.name"))
        configured_profile = str(OmegaConf.select(cfg, "profile.name") or "")
        if data_loader == "multidomain" or (configured_profile and configured_profile != saved_profile):
            raise ValueError(f"checkpoint profile {saved_profile!r} does not match data={data_loader!r}")
    for override in task_overrides:
        text = str(override)
        key, has_value, raw_value = text.partition("=")
        key = key.lstrip("+")
        if key in ("profile.inference_attn_impl", "agent.profile.inference_attn_impl"):
            if has_value and "${" not in raw_value:
                backend = raw_value.strip().strip("'\"")
            else:
                backend = OmegaConf.select(cfg, key)
            if backend not in ("eager", "sdpa"):
                raise ValueError("inference_attn_impl must be 'eager' or 'sdpa'")
            if target == "drivevla.adapters.multidomain.MultiProfilePolicy":
                for source in sources:
                    agent.profiles[source["name"]].inference_attn_impl = backend
            else:
                agent.profile.inference_attn_impl = backend
        elif key in ("profile.flow_noise_temperature", "agent.profile.flow_noise_temperature"):
            raw = raw_value.strip().strip("'\"") if (has_value and "${" not in raw_value) else OmegaConf.select(cfg, key)
            if isinstance(raw, bool):
                raise ValueError("flow_noise_temperature must be a finite non-negative float")
            try:
                temp = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("flow_noise_temperature must be a finite non-negative float") from exc
            if temp != temp or temp == float("inf") or temp < 0.0:
                raise ValueError("flow_noise_temperature must be a finite non-negative float")
            if target == "drivevla.adapters.multidomain.MultiProfilePolicy":
                for source in sources:
                    agent.profiles[source["name"]].flow_noise_temperature = temp
            else:
                agent.profile.flow_noise_temperature = temp
        elif key in ("profile.infer_use_gt_ego_status", "agent.profile.infer_use_gt_ego_status"):
            raw = raw_value.strip().strip("'\"").lower() if (has_value and "${" not in raw_value) else OmegaConf.select(cfg, key)
            if isinstance(raw, bool):
                flag = raw
            elif isinstance(raw, str) and raw in ("true", "false"):
                flag = raw == "true"
            else:
                raise ValueError("infer_use_gt_ego_status must be a boolean")
            if target == "drivevla.adapters.multidomain.MultiProfilePolicy":
                for source in sources:
                    agent.profiles[source["name"]].infer_use_gt_ego_status = flag
            else:
                agent.profile.infer_use_gt_ego_status = flag
    agent.checkpoint_path = str(checkpoint)
    if target == "drivevla.adapters.multidomain.MultiProfilePolicy" and all(
            profile.get("frame") in ("ego", "lidar") for profile in profiles.values()):
        # A scalar from the old training initializer described its source weights, not every exported profile.
        explicit_frame = any(str(o).split("=", 1)[0].lstrip("+") == "agent.checkpoint_frame" for o in task_overrides)
        agent.checkpoint_frame = OmegaConf.select(cfg, "agent.checkpoint_frame") if explicit_frame else None
    agent.train_vlm = False
    agent.gradient_checkpointing = False
    if vlm_path_override:
        agent.vlm_path = str(vlm_path_override)
    relocate_missing_assets(agent, explicit_vlm_path=vlm_path_override)
    # Trainer instantiates cfg.agent after device setup; Hydra's node-level flag keeps checkpoint data inert.
    agent._recursive_ = False
    OmegaConf.update(cfg, "agent", agent, merge=False)
    if target != "drivevla.adapters.multidomain.MultiProfilePolicy" and "profile" in agent:
        OmegaConf.update(cfg, "profile", OmegaConf.create(OmegaConf.to_container(agent.profile, resolve=True)),
                         merge=False)
    return True


def _requested_vlm_path(cfg, task_overrides, environment):
    for override in task_overrides:
        key = str(override).split("=", 1)[0].lstrip("+")
        if key == "agent.vlm_path":
            return str(OmegaConf.select(cfg, "agent.vlm_path"))
    return environment or None


@hydra.main(config_path="config", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    enable_fault_diagnostics()
    if not cfg.agent.checkpoint_path:
        raise ValueError("infer.py needs agent.checkpoint_path")
    ckpt = Path(cfg.agent.checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"inference checkpoint does not exist: {ckpt}")
    from hydra.core.hydra_config import HydraConfig

    overrides = HydraConfig.get().overrides.task
    vlm_path = _requested_vlm_path(cfg, overrides, os.environ.get("VLM_PRETRAINED_PATH"))
    if not restore_checkpoint_agent_config(cfg, ckpt, vlm_path, task_overrides=overrides):
        relocate_missing_assets(cfg.agent, explicit_vlm_path=vlm_path)
    validate_runtime_contract(cfg, mode="infer")
    trainer = Trainer(cfg)
    live = [e for e in trainer.evaluators if getattr(e, "in_process", False)]
    reference = [e for e in live if getattr(e, "use_model_init_dtypes", False)]
    ordinary = [e for e in live if e not in reference]
    if ordinary:
        initialize_for_inference(trainer.agent)
        trainer.model = parallelize(trainer.agent, trainer.args, trainer.ctx, inference=True)
        for evaluator in ordinary:
            evaluator.during_training(trainer, ckpt, "infer")
    if reference:
        if ordinary:
            trainer.release_model()
        trainer.evaluate_checkpoint_in_model_dtypes(reference, ckpt, "infer")
    trainer.model = trainer.agent = None
    for evaluator in trainer.evaluators:
        evaluator.release()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trainer.ctx.close()
    if trainer.ctx.is_main:
        for evaluator in trainer.evaluators:
            trainer.report(evaluator, evaluator.finish(ckpt))
    trainer.monitor.close()


if __name__ == "__main__":
    main()
