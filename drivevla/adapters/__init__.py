"""Adapters plug a model into the framework through one contract, so data sources and benchmarks never touch it.

A policy adapter is a torch.nn.Module with

    trajectory_sampling    num_poses and interval_length (0.5 s) of the predicted trajectory
    forward(features, targets=None, tokens=None)
                           training: an object with `.loss` (extra tensor attributes are logged);
                           eval: {"pred_traj": (batch, num_poses, 3)} ego-frame poses (x, y, heading)
    compute_loss(features, targets, predictions)   validation loss from the eval forward
    get_optimizers()       an optimizer, or {"optimizer": ..., "lr_scheduler": ...}; the scheduler advances once per epoch,
                           or every optimizer step when given as {"scheduler": ..., "interval": "step"}. A
                           get_optimizers(total_steps, steps_per_epoch) receives the training length in optimizer steps

and optionally

    worker_transform(image_augment=None, train=False)
                                           a function (features, targets) -> (features, targets) run in the dataloader
                                           workers: it turns the canonical sample of drivevla.data.sample into the
                                           model's tensors (train: the training split's preprocessing)
    initialize()                           loads weights before parallelization

Batches reach forward in their own dtype; under FSDP mixed precision the model casts its inputs itself. Data sources
emit the canonical sample and benchmarks read only `pred_traj`, so adding either leaves the model alone.
"""

import contextlib
import copy
import inspect
import logging
import os
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

REQUIRED = ("trajectory_sampling", "forward", "compute_loss", "get_optimizers")
AGENT_TARGETS = {"drivevla.adapters.unidrivevla.UniDriveVLAPolicy",
                 "drivevla.adapters.multidomain.MultiProfilePolicy"}
_LOG = logging.getLogger("drivevla.adapters")


def normalize_legacy_target(target):
    """Rewrite pre-rename `unidrivevla.*` Hydra `_target_` strings to `drivevla.*`."""
    if isinstance(target, str) and target.startswith("unidrivevla."):
        return "drivevla." + target[len("unidrivevla."):]
    return target


def relocate_missing_assets(agent_cfg, explicit_vlm_path=None, *, logger=None):
    """Allow relocated VLM and anchor directories via environment variables when saved training paths do not exist."""
    from omegaconf import OmegaConf

    log = logger or _LOG
    vlm_path = OmegaConf.select(agent_cfg, "vlm_path")
    if not explicit_vlm_path and vlm_path and not Path(str(vlm_path)).is_dir():
        env_vlm = (
            os.environ.get("DRIVEVLA_VLM_PATH")
            or os.environ.get("UNIDRIVE_VLM_PATH")
            or os.environ.get("VLM_PRETRAINED_PATH")
        )
        if env_vlm and Path(env_vlm).is_dir():
            log.info("relocating missing checkpoint vlm_path %s -> %s", vlm_path, env_vlm)
            agent_cfg.vlm_path = str(env_vlm)
    profiles = agent_cfg.profiles.values() if "profiles" in agent_cfg else (
        (agent_cfg.profile,) if "profile" in agent_cfg and agent_cfg.profile is not None else ()
    )
    for prof in profiles:
        name = str(OmegaConf.select(prof, "name") or "")
        frame = str(OmegaConf.select(prof, "frame") or "ego")
        anchors_dir = OmegaConf.select(prof, "anchors_dir")
        if anchors_dir and not Path(str(anchors_dir)).is_dir():
            candidates = []
            if name == "lead":
                root = os.environ.get("DRIVEVLA_LEAD_ANCHORS_ROOT") or os.environ.get("UNIDRIVE_LEAD_ANCHORS_ROOT")
                if root:
                    candidates.append(Path(root))
            elif frame == "lidar" and name in {"nuscenes", "b2d"}:
                root = os.environ.get("DRIVEVLA_NATIVE_ANCHORS_ROOT") or os.environ.get("UNIDRIVE_NATIVE_ANCHORS_ROOT")
                if root:
                    candidates.extend((Path(root) / "native" / name, Path(root) / name))
            else:
                root = os.environ.get("DRIVEVLA_ANCHORS_ROOT") or os.environ.get("UNIDRIVE_ANCHORS_ROOT")
                if root:
                    candidates.append(Path(root) / name)
            for candidate in candidates:
                if candidate.is_dir():
                    log.info("relocating missing anchors_dir for %s: %s -> %s", name, anchors_dir, candidate)
                    prof.anchors_dir = str(candidate)
                    anchors_dir = str(candidate)
                    break
        motion_anchor = OmegaConf.select(prof, "motion_anchor_path")
        if motion_anchor and not Path(str(motion_anchor)).is_file():
            candidates = []
            if name == "lead" and os.environ.get("LEAD_MOTION_ANCHOR"):
                candidates.append(Path(os.environ["LEAD_MOTION_ANCHOR"]))
            if anchors_dir:
                candidates.append(Path(str(anchors_dir)) / Path(str(motion_anchor)).name)
            for candidate in candidates:
                if candidate.is_file():
                    log.info("relocating missing motion_anchor_path for %s: %s -> %s", name, motion_anchor, candidate)
                    prof.motion_anchor_path = str(candidate)
                    break


def load_checkpoint_agent_config(checkpoint):
    """Return allowlisted, weights-only agent metadata; legacy checkpoints return None."""
    from drivevla.distributed.checkpoint import read_checkpoint_metadata

    saved = read_checkpoint_metadata(checkpoint)
    metadata = saved.get("agent_config") if isinstance(saved, dict) else None
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint agent_config must name a supported DriveVLA policy")
    target = normalize_legacy_target(metadata.get("_target_"))
    if target not in AGENT_TARGETS:
        raise ValueError("checkpoint agent_config must name a supported DriveVLA policy")
    if target != metadata.get("_target_"):
        metadata = dict(metadata)
        metadata["_target_"] = target
    multi = metadata["_target_"] == "drivevla.adapters.multidomain.MultiProfilePolicy"
    profile = (metadata.get("profiles") or {}).get("nuscenes") if multi else metadata.get("profile")
    options = {**metadata, **((metadata.get("head_overrides") or {}).get("nuscenes") or {})} if multi else metadata
    if (isinstance(profile, dict) and profile.get("name") == "nuscenes" and profile.get("frame") == "lidar"
            and profile.get("prefix_max_len") == 3740 and profile.get("official_attention_mask") is True
            and metadata.get("vlm_variant") == "2b" and type(metadata.get("with_motion")) is bool):
        profile.setdefault("inference_attn_impl", "sdpa" if metadata["with_motion"] else "eager")
        profile.setdefault("compile_feature_fusion", True)
    if (isinstance(profile, dict)
            and profile.get("name") == "nuscenes" and profile.get("frame") == "lidar"
            and profile.get("prefix_max_len") == 3840 and len(profile.get("status_layout") or ()) == 10
            and metadata.get("vlm_variant") in ("2b", "8b") and options.get("canbus_sft_prompt") is False
            and metadata.get("llm_wasp") and metadata.get("visual_wasp")):
        if metadata.get("with_motion") is False and options.get("coc_language_prompt") is True:
            profile.setdefault("inference_attn_impl", "eager")
            profile.setdefault("compile_feature_fusion", True)
            profile.setdefault("perception_first_token_boundary", False)
        elif (metadata.get("with_motion") is True
              and metadata.get("checkpoint_transition") in ("nusc_2b_stage2_to_stage3", "nusc_8b_stage2_to_stage3")):
            profile.setdefault("compile_feature_fusion", True)
            profile.setdefault("perception_first_token_boundary", False)
    return metadata


def initialize_for_inference(policy, *, restore_compute_dtypes=True):
    initialize = getattr(policy, "initialize", None)
    if not callable(initialize):
        return
    try:
        supports_strict = "strict" in inspect.signature(initialize).parameters
    except (TypeError, ValueError):
        supports_strict = False
    initialize(strict=True) if supports_strict else initialize()
    module = _unwrap_policy(policy)
    checkpoint_path = getattr(module, "checkpoint_path", None)
    if isinstance(module, nn.Module) and checkpoint_path:
        _restore_checkpoint_compute_parameter_dtypes(module, checkpoint_path, restore=restore_compute_dtypes)


def _restore_checkpoint_compute_parameter_dtypes(module, checkpoint_path, *, restore=True):
    """Restore saved forward dtypes after strict weight loading, without changing buffers or Parameter identity."""
    from drivevla.distributed.checkpoint import canonical, read_checkpoint_metadata

    checkpoint = read_checkpoint_metadata(checkpoint_path)
    if not isinstance(checkpoint, dict) or "compute_parameter_dtypes" not in checkpoint:
        return  # Legacy checkpoints keep the historical load_state_dict dtype behavior.
    saved = checkpoint["compute_parameter_dtypes"]
    if not isinstance(saved, dict) or any(not isinstance(name, str) for name in saved):
        raise TypeError("checkpoint compute_parameter_dtypes must be a string-keyed mapping")
    dtype_by_name = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    invalid = {name: dtype for name, dtype in saved.items()
               if not isinstance(dtype, str) or dtype not in dtype_by_name}
    if invalid:
        raise ValueError(f"checkpoint has unsupported compute parameter dtypes: {invalid}")

    parameters = {}
    identities = {}
    for name, parameter in module.named_parameters():
        if not parameter.is_floating_point():
            continue
        name = canonical(name)
        if name in parameters:
            if identities[name] is not parameter:
                raise ValueError(f"canonical inference parameter name collision for {name!r}")
            continue
        parameters[name] = parameter
        identities[name] = parameter
    missing = set(parameters) - set(saved)
    unexpected = set(saved) - set(parameters)
    if missing or unexpected:
        raise ValueError("checkpoint compute_parameter_dtypes does not match the policy's floating parameters; "
                         f"missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}")

    if not restore:
        return  # test.py loads weights into the model's original mixed dtypes.
    casts = [(parameters[name], dtype_by_name[dtype]) for name, dtype in saved.items()]
    with torch.no_grad():
        for parameter, dtype in casts:
            if parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype=dtype)


def check_policy(model) -> None:
    missing = [name for name in REQUIRED if not hasattr(model, name)]
    if missing:
        raise TypeError(f"{type(model).__name__} is not a policy adapter, it lacks {missing} (see drivevla.adapters)")


def _unwrap_policy(module):
    """Unwrap only known parallel/compile wrappers; FSDP2 composes onto the original module."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
    except ImportError:
        FullyShardedDataParallel = ()
    while True:
        if not isinstance(module, nn.Module):
            owner = getattr(module, "owner", None)
            if isinstance(owner, nn.Module):
                module = owner
                continue
            break
        if isinstance(module, DistributedDataParallel) or (
                FullyShardedDataParallel and isinstance(module, FullyShardedDataParallel)):
            module = module.module
            continue
        original = getattr(module, "_orig_mod", None)
        if isinstance(original, nn.Module):
            module = original
            continue
        break
    return module


def _clone_runtime_state(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_runtime_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_runtime_state(item) for item in value]
    if isinstance(value, tuple):
        items = [_clone_runtime_state(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return copy.deepcopy(value)


def _runtime_state_hooks(module):
    save = getattr(module, "training_runtime_state_dict", None)
    load = getattr(module, "load_training_runtime_state_dict", None)
    return (save, load) if callable(save) and callable(load) else (None, None)


def _runtime_snapshots(policy):
    save, load = _runtime_state_hooks(policy)
    if save is not None:
        return [(load, _clone_runtime_state(save()))]
    candidates = list(policy.named_modules()) if isinstance(policy, nn.Module) else [("", policy)]
    snapshots = []
    covered = []
    for name, module in candidates:
        if any(name.startswith(parent + ".") for parent in covered):
            continue
        save, load = _runtime_state_hooks(module)
        if save is not None:
            snapshots.append((load, _clone_runtime_state(save())))
            if name:
                covered.append(name)
    return snapshots


def _evaluation_heads(policy):
    heads = getattr(policy, "heads", None)
    if isinstance(heads, (nn.ModuleDict, dict)):
        modules = [head for head in heads.values() if isinstance(head, nn.Module)]
        if modules:
            return modules
    head = getattr(policy, "head", None)
    if isinstance(head, nn.Module):
        return [head]
    return [policy]


def _reset_temporal_state(policy):
    seen = set()
    for head in _evaluation_heads(policy):
        reset_temporal = getattr(head, "reset_temporal", None)
        if callable(reset_temporal):
            reset_temporal()
        modules = head.modules() if isinstance(head, nn.Module) else (head,)
        for module in modules:
            if id(module) in seen:
                continue
            seen.add(id(module))
            reset = getattr(module, "reset", None)
            save, _ = _runtime_state_hooks(module)
            # A head-level reset owns cached-anchor modules; other runtime-backed modules
            # (for example a temporal target queue) expose their own reset hook.
            if callable(reset) and save is not None and not (
                    callable(reset_temporal) and module is not head and hasattr(module, "cached_anchor")):
                reset()


def _snapshot_rng_state():
    cuda_states = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda_states)


def _restore_rng_state(state):
    py_state, np_state, cpu_state, cuda_states = state
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu_state)
    if cuda_states is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cuda_states)


def _seed_eval_rng(seed: int):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def _sync_batchnorm_buffers(targets):
    """Align multi-rank BatchNorm running buffers to rank 0 (matching exported checkpoints) and return snapshots."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return []
    seen = set()
    snapshots = []
    for target in targets:
        if not isinstance(target, nn.Module):
            continue
        for module in target.modules():
            if id(module) in seen or not isinstance(module, nn.modules.batchnorm._BatchNorm):
                continue
            seen.add(id(module))
            for attr in ("running_mean", "running_var", "num_batches_tracked"):
                buf = getattr(module, attr, None)
                if torch.is_tensor(buf):
                    snapshots.append((buf, buf.detach().clone()))
                    dist.broadcast(buf, src=0)
    return snapshots


@contextlib.contextmanager
def isolated_evaluation_state(model, runtime_policy=None, *, eval_seed=None):
    """Run an extra eval pass from empty temporal caches, isolated RNG, and unified BN buffers, then restore all.

    Runtime tensor snapshots stay on their original device and temporarily duplicate cache memory.
    """
    policy = _unwrap_policy(runtime_policy if runtime_policy is not None else model)
    modes = []
    mode_modules = set()
    targets = [model, policy]
    for target in tuple(targets):
        for name in ("owner", "core"):
            wrapped = getattr(target, name, None)
            if isinstance(wrapped, nn.Module):
                targets.append(wrapped)
    for target in targets:
        if isinstance(target, nn.Module):
            for module in target.modules():
                if id(module) not in mode_modules:
                    mode_modules.add(id(module))
                    modes.append((module, module.training))
    snapshots = _runtime_snapshots(policy)
    rng_state = _snapshot_rng_state()
    bn_snapshots = _sync_batchnorm_buffers(targets)
    try:
        if snapshots:
            _reset_temporal_state(policy)
        if eval_seed is not None:
            _seed_eval_rng(eval_seed)
        model.eval()
        yield
    finally:
        try:
            with torch.no_grad():
                for buf, saved in bn_snapshots:
                    buf.copy_(saved)
        finally:
            try:
                for load, state in snapshots:
                    load(state)
            finally:
                try:
                    _restore_rng_state(rng_state)
                finally:
                    for module, training in modes:
                        module.training = training


def checked_trajectories(output, count, steps=None):
    poses = output["pred_traj"]
    if (not torch.is_tensor(poses) or not poses.is_floating_point() or poses.ndim != 3
            or poses.shape[0] != count or poses.shape[1] == 0 or poses.shape[2] != 3
            or (steps is not None and poses.shape[1] != steps)):
        raise ValueError(f"invalid pred_traj shape or dtype for {count} frames, expected {steps or 'T'} poses with x/y/yaw")
    values = poses.detach().float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("pred_traj contains non-finite poses")
    return values


def eval_inference_context(model):
    """Use torch.inference_mode() for standalone inference; keep torch.no_grad() on DDP/FSDP2 training wrappers."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    if isinstance(model, DDP):
        return torch.no_grad()
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return torch.inference_mode()
    if any(isinstance(module, FSDPModule) for module in model.modules()):
        return torch.no_grad()
    return torch.inference_mode()


def predict(model, loader, ctx, *, steps=None, extra_keys=(), eval_seed=None) -> Optional[Dict[str, object]]:
    """`pred_traj` (and optional `extra_keys`) of every sample of `loader`, gathered on rank 0; None on other ranks."""
    from drivevla.data import DevicePrefetcher
    from drivevla.distributed.parallelize import check_eval_loader

    check_eval_loader(model, loader, ctx)
    extra_keys = tuple(extra_keys)
    mine: Dict[str, object] = {}
    error = None
    with isolated_evaluation_state(model, eval_seed=eval_seed):
        with eval_inference_context(model):
            for features, _, tokens in DevicePrefetcher(loader, ctx.device):
                result = model(features)
                if error is None:  # all ranks must finish their scheduled forwards before exchanging failures
                    try:
                        predictions = checked_trajectories(result, len(tokens), steps)
                        extras = {}
                        for key in extra_keys:
                            value = result.get(key)
                            if value is None:
                                continue
                            array = value.detach().float().cpu().numpy() if torch.is_tensor(value) else np.asarray(value, dtype=np.float32)
                            if len(array) != len(tokens) or not np.isfinite(array).all():
                                raise ValueError(f"invalid or non-finite {key!r} prediction")
                            extras[key] = array
                        for index, (token, pose) in enumerate(zip(tokens, predictions)):
                            if token is None:
                                continue
                            if not isinstance(token, str) or not token or token in mine:
                                raise ValueError(f"empty or repeated evaluation token {token!r}")
                            if extra_keys:
                                item = {"pred_traj": pose}
                                for key, array in extras.items():
                                    item[key] = array[index]
                                mine[token] = item
                            else:
                                mine[token] = pose
                    except (ValueError, KeyError, TypeError) as exc:
                        error = str(exc)
    gathered = [(mine, error)]
    if ctx.world_size > 1:
        gathered = [None] * ctx.world_size if ctx.is_main else None
        dist.gather_object((mine, error), gathered, dst=0, group=ctx.gloo_group())
    merged = {}
    if ctx.is_main:
        for part, failure in gathered:
            duplicates = merged.keys() & part.keys()
            if failure or duplicates:
                error = failure or f"repeated prediction across ranks for {next(iter(duplicates))!r}"
                break
            merged.update(part)
        dataset = getattr(loader, "dataset", None)
        if not error and not merged:
            error = "evaluation produced no frames"
        if not error and dataset is not None and len(merged) != len(dataset):
            error = f"evaluation covered {len(merged)}/{len(dataset)} frames"
    if ctx.world_size > 1:
        status = [error]
        dist.broadcast_object_list(status, src=0, group=ctx.gloo_group())
        error = status[0]
    if error:
        raise ValueError(error)
    return merged if ctx.is_main else None
