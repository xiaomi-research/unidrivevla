"""Startup declarative contract checks for profiles, sampling intervals, and split isolation.

Runs in O(1) at startup before model/optimizer setup so coordinate-frame, horizon,
interval, camera, ego-status, or held-out split mismatches fail loudly at second 0.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_HELD_OUT_SPLITS: Set[str] = {
    "navtest",
    "navhard",
    "navhard_two_stage",
    "navsafe_two_stage",
    "test",
    "val",
    "b2d_val",
    "nuscenes_val",
    "lead_val",
    "lead_test",
}

# Built-in dataset expectations: (expected_horizon, expected_pose_interval, allowed_frames, expected_num_cameras)
BUILTIN_SOURCE_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "navsim": {"horizon": 8, "pose_interval": 0.5, "frames": ("ego",), "num_cameras": 8},
    "nuscenes": {"horizon": 6, "pose_interval": 0.5, "frames": ("ego", "lidar"), "num_cameras": 6},
    "b2d": {"horizon": 6, "pose_interval": 0.5, "frames": ("ego", "lidar"), "num_cameras": 6},
    "lead": {"horizon": 8, "pose_interval": 0.25, "frames": ("lidar", "ego")},
}


class ContractError(ValueError):
    """Raised when a profile, data source, or split violates the runtime contract."""


def _to_mapping(obj: Any) -> Optional[Dict[str, Any]]:
    if obj is None:
        return None
    try:
        from omegaconf import DictConfig, OmegaConf
        if isinstance(obj, DictConfig):
            try:
                resolved = OmegaConf.to_container(obj, resolve=True)
            except Exception:
                resolved = OmegaConf.to_container(obj, resolve=False)
            return dict(resolved) if isinstance(resolved, Mapping) else None
    except ImportError:
        pass
    if isinstance(obj, Mapping):
        return dict(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return None


def _select(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    try:
        from omegaconf import DictConfig, OmegaConf
        if isinstance(cfg, DictConfig):
            val = OmegaConf.select(cfg, key)
            return default if val is None else val
    except Exception:
        pass
    cur = cfg
    for part in key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return default
    return default if cur is None else cur


def _normalize_split_token(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        token = value.strip().lower()
        return token or None
    if isinstance(value, Mapping):
        for k in ("name", "split", "data_split"):
            v = value.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip().lower()
    return None


def validate_profile_contract(
    profile: Any,
    *,
    data_loader: Optional[str] = None,
    mode: str = "train",
    canbus_sft_prompt: Optional[bool] = None,
) -> None:
    """Static validation of a Profile dict/dataclass against framework and source contracts."""
    prof = _to_mapping(profile)
    if not prof:
        raise ContractError("profile configuration is missing or empty")

    name = str(prof.get("name") or "").strip().lower()
    frame = str(prof.get("frame") or "ego").strip().lower()
    if frame not in ("ego", "lidar"):
        raise ContractError(f"profile {name!r}: frame must be 'ego' or 'lidar', got {frame!r}")

    horizon = prof.get("horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ContractError(f"profile {name!r}: horizon must be a positive int, got {horizon!r}")

    pose_interval = prof.get("pose_interval", 0.5)
    if (isinstance(pose_interval, bool)
            or not isinstance(pose_interval, (int, float))
            or not math.isfinite(float(pose_interval))
            or float(pose_interval) <= 0.0):
        raise ContractError(f"profile {name!r}: pose_interval must be positive and finite, got {pose_interval!r}")
    pose_interval = float(pose_interval)

    cameras = prof.get("cameras")
    view_tokens = prof.get("view_tokens")
    if not isinstance(cameras, (list, tuple)) or not cameras:
        raise ContractError(f"profile {name!r}: cameras must be a non-empty list")
    if len(set(cameras)) != len(cameras):
        raise ContractError(f"profile {name!r}: cameras contains duplicate entries: {list(cameras)}")
    if not isinstance(view_tokens, (list, tuple)) or len(view_tokens) != len(cameras):
        raise ContractError(f"profile {name!r}: cameras ({len(cameras)}) and view_tokens length mismatch")

    commands = prof.get("commands")
    command_prompts = prof.get("command_prompts")
    if not isinstance(commands, (list, tuple)) or not commands:
        raise ContractError(f"profile {name!r}: commands must be a non-empty list")
    if not isinstance(command_prompts, (list, tuple)) or len(command_prompts) != len(commands):
        raise ContractError(f"profile {name!r}: commands and command_prompts length mismatch")

    status_layout = prof.get("status_layout")
    if not isinstance(status_layout, (list, tuple)) or not status_layout:
        raise ContractError(f"profile {name!r}: status_layout must be a non-empty list")

    prompt_style = str(prof.get("prompt_style") or "nuscenes")
    if prompt_style == "lead":
        if horizon != 8 or not math.isclose(pose_interval, 0.25, abs_tol=1e-6):
            raise ContractError(
                f"LEAD profile requires horizon=8 at pose_interval=0.25s, "
                f"got horizon={horizon}, pose_interval={pose_interval}"
            )
        if len(cameras) != 3:
            raise ContractError(f"LEAD profile requires 3 cameras, got {len(cameras)} ({list(cameras)})")
        if len(commands) != 6:
            raise ContractError(f"LEAD profile requires 6 commands, got {len(commands)}")

    source_key = (str(data_loader or name).strip().lower())
    if source_key in BUILTIN_SOURCE_CONTRACTS:
        spec = BUILTIN_SOURCE_CONTRACTS[source_key]
        if frame not in spec["frames"]:
            raise ContractError(
                f"source {source_key!r} requires frame in {spec['frames']}, got {frame!r}"
            )
        if "horizon" in spec and horizon != spec["horizon"]:
            raise ContractError(
                f"source {source_key!r} requires horizon={spec['horizon']}, got {horizon}"
            )
        if "pose_interval" in spec and not math.isclose(pose_interval, spec["pose_interval"], rel_tol=1e-4, abs_tol=1e-6):
            raise ContractError(
                f"source {source_key!r} requires pose_interval={spec['pose_interval']}s, got {pose_interval}s"
            )
        if "num_cameras" in spec and len(cameras) != spec["num_cameras"]:
            raise ContractError(
                f"source {source_key!r} requires {spec['num_cameras']} cameras, got {len(cameras)}"
            )

    if name == "nuscenes" and bool(prof.get("infer_use_gt_ego_status", False)) and canbus_sft_prompt is False:
        raise ContractError(
            "nuScenes w/o-ego profile (canbus_sft_prompt=False) must keep infer_use_gt_ego_status=False "
            "to prevent GT ego-status leakage at inference"
        )

    if mode == "train":
        if bool(prof.get("b2d_speed_only_status", False)) and prompt_style != "b2d":
            raise ContractError("b2d_speed_only_status=True requires prompt_style='b2d'")


def reject_held_out_splits(cfg: Any, *, held_out_splits: Optional[Iterable[str]] = None) -> None:
    """Hard-reject training configurations that accidentally reference held-out evaluation splits."""
    blocked = {str(s).strip().lower() for s in (held_out_splits if held_out_splits is not None else DEFAULT_HELD_OUT_SPLITS)}
    extra = _select(cfg, "contract.held_out_splits")
    if isinstance(extra, (list, tuple, set)):
        blocked |= {str(s).strip().lower() for s in extra if str(s).strip()}

    def _check_split(location: str, raw_val: Any) -> None:
        token = _normalize_split_token(raw_val)
        if token and token in blocked:
            raise ContractError(
                f"held-out split leakage blocked: {location}={raw_val!r} is in held_out_splits {sorted(blocked)}"
            )

    # Top-level training split settings (skip evaluator.* which legitimately holds test/val splits).
    loader = str(_select(cfg, "data_loader") or "").strip().lower()
    _check_split("train_test_split", _select(cfg, "train_test_split"))
    if loader and loader not in ("mixture", "multidomain"):
        _check_split(f"{loader}.train_split", _select(cfg, f"{loader}.train_split"))

    # Check train_logs vs val_logs overlap if both are explicit sequences.
    train_logs = _select(cfg, "train_logs")
    val_logs = _select(cfg, "val_logs")
    if isinstance(train_logs, (list, tuple)) and isinstance(val_logs, (list, tuple)) and train_logs and val_logs:
        overlap = sorted(set(map(str, train_logs)) & set(map(str, val_logs)))
        if overlap:
            raise ContractError(
                f"train_logs and val_logs overlap on {len(overlap)} log(s) (e.g. {overlap[:3]}); "
                "refusing to train with validation leakage"
            )

    # Check multi-source training configs (mixture and multidomain.sources).
    for container_key in ("mixture", "multidomain.sources"):
        sources = _select(cfg, container_key)
        if not isinstance(sources, (list, tuple)):
            continue
        for idx, src in enumerate(sources):
            src_map = _to_mapping(src) or {}
            src_name = str(src_map.get("name") or src_map.get("loader") or idx)
            _check_split(f"{container_key}[{src_name}].split", src_map.get("split"))
            _check_split(f"{container_key}[{src_name}].train_split", src_map.get("train_split"))
            overrides = _to_mapping(src_map.get("overrides")) or {}
            for key in ("split", "train_split", "train_test_split"):
                if key in overrides:
                    _check_split(f"{container_key}[{src_name}].overrides.{key}", overrides[key])
            src_loader = str(src_map.get("loader") or src_map.get("name") or "").strip().lower()
            if src_loader and isinstance(overrides.get(src_loader), Mapping):
                sub = overrides[src_loader]
                for key in ("split", "train_split"):
                    if key in sub:
                        _check_split(f"{container_key}[{src_name}].overrides.{src_loader}.{key}", sub[key])


def check_sample_timestamp_interval(
    timestamps_or_dt: Any,
    expected_interval_s: float,
    *,
    tolerance: float = 0.20,
    source_name: str = "dataset",
) -> Optional[float]:
    """Verify measured sample timestamp spacing against expected pose_interval; fail-fast on >tolerance deviation."""
    if expected_interval_s <= 0.0 or not math.isfinite(float(expected_interval_s)):
        raise ContractError(f"expected_interval_s must be positive and finite, got {expected_interval_s!r}")
    if tolerance < 0.0 or not math.isfinite(float(tolerance)):
        raise ContractError(f"tolerance must be non-negative and finite, got {tolerance!r}")

    measured_dt: Optional[float] = None
    if isinstance(timestamps_or_dt, (int, float)) and not isinstance(timestamps_or_dt, bool):
        measured_dt = float(timestamps_or_dt)
    elif isinstance(timestamps_or_dt, Mapping):
        if "sample_interval_us" in timestamps_or_dt and timestamps_or_dt["sample_interval_us"] is not None:
            measured_dt = float(timestamps_or_dt["sample_interval_us"]) / 1e6
        elif "future_timestamps" in timestamps_or_dt and timestamps_or_dt["future_timestamps"] is not None:
            return check_sample_timestamp_interval(
                timestamps_or_dt["future_timestamps"], expected_interval_s,
                tolerance=tolerance, source_name=source_name,
            )
        elif "timestamps" in timestamps_or_dt and timestamps_or_dt["timestamps"] is not None:
            return check_sample_timestamp_interval(
                timestamps_or_dt["timestamps"], expected_interval_s,
                tolerance=tolerance, source_name=source_name,
            )
    else:
        try:
            values = [float(v) for v in timestamps_or_dt]
        except TypeError:
            values = []
        if len(values) >= 2:
            if any(not math.isfinite(v) for v in values):
                raise ContractError(f"{source_name}: non-finite sample timestamps {values[:4]}")
            # Auto-detect microsecond timestamps if spacing is >> 1000.
            diffs = [values[i + 1] - values[i] for i in range(len(values) - 1)]
            if any(d <= 0.0 for d in diffs):
                raise ContractError(f"{source_name}: non-increasing sample timestamps (diffs={diffs[:4]})")
            median_dt = sorted(diffs)[len(diffs) // 2]
            if median_dt > 1e3:
                median_dt /= 1e6
            measured_dt = median_dt

    if measured_dt is None:
        return None
    if not math.isfinite(measured_dt) or measured_dt <= 0.0:
        raise ContractError(f"{source_name}: invalid measured timestamp interval {measured_dt!r}s")
    rel_err = abs(measured_dt - expected_interval_s) / expected_interval_s
    if rel_err > tolerance:
        raise ContractError(
            f"{source_name}: measured timestamp interval {measured_dt:.4f}s deviates by {rel_err * 100:.1f}% "
            f"from profile pose_interval={expected_interval_s:.4f}s (max allowed {tolerance * 100:.0f}%)"
        )
    return measured_dt


def validate_dataset_contract(
    dataset: Any,
    profile: Any,
    *,
    tolerance: float = 0.20,
    source_name: str = "dataset",
) -> Optional[float]:
    """Dynamic O(1) 1-sample / metadata timestamp-interval check on an instantiated dataset."""
    prof = _to_mapping(profile) or {}
    expected_dt = float(prof.get("pose_interval", 0.5))
    # Unwrap TransformedDataset / Subset wrappers if present.
    inner = dataset
    while hasattr(inner, "dataset") and inner.dataset is not None:
        inner = inner.dataset

    if hasattr(inner, "sample_interval_us") and inner.sample_interval_us is not None:
        return check_sample_timestamp_interval(
            float(inner.sample_interval_us) / 1e6, expected_dt, tolerance=tolerance, source_name=source_name
        )

    # Check consecutive frames in first sequence if dataset exposes sequences() and fast timestamp metadata.
    seq_fn = getattr(inner, "sequences", None)
    if callable(seq_fn):
        try:
            groups = seq_fn()
        except Exception:
            groups = None
        if groups:
            first_seq = next((g for g in groups if len(g) >= 2), None)
            if first_seq is not None and hasattr(inner, "infos") and isinstance(inner.infos, Sequence):
                try:
                    t0 = inner.infos[first_seq[0]].get("timestamp")
                    t1 = inner.infos[first_seq[1]].get("timestamp")
                    if t0 is not None and t1 is not None and float(t0) != 0.0 and float(t1) != 0.0:
                        return check_sample_timestamp_interval(
                            [float(t0), float(t1)], expected_dt, tolerance=tolerance, source_name=source_name
                        )
                except Exception:
                    pass
    return None


def validate_runtime_contract(
    cfg: Any,
    *,
    mode: str = "train",
    require_cache_manifest: bool = False,
) -> List[str]:
    """Single-call entry point for train.py / infer.py / serve.py at startup second 0; returns warnings."""
    if mode not in ("train", "infer", "serve"):
        raise ValueError(f"unsupported contract mode {mode!r}")
    if mode == "train":
        reject_held_out_splits(cfg)

    warnings_out: List[str] = []
    enforce_manifest = bool(require_cache_manifest or _select(cfg, "contract.require_cache_manifest", default=False))
    data_loader = str(_select(cfg, "data_loader") or "").strip().lower() or None
    agent_cfg = _select(cfg, "agent")
    profiles = _select(agent_cfg, "profiles") if agent_cfg is not None else None
    canbus = _select(agent_cfg, "canbus_sft_prompt") if agent_cfg is not None else None

    if profiles is not None:
        prof_map = _to_mapping(profiles) or {}
        if not prof_map:
            raise ContractError("multidomain agent.profiles is empty")
        head_overrides = _to_mapping(_select(agent_cfg, "head_overrides")) or {}
        for name, prof in prof_map.items():
            ov = _to_mapping(head_overrides.get(name)) or {}
            prof_canbus = ov.get("canbus_sft_prompt", canbus)
            validate_profile_contract(prof, data_loader=name, mode=mode, canbus_sft_prompt=prof_canbus)
    else:
        profile = (_select(agent_cfg, "profile") if agent_cfg is not None else None) or _select(cfg, "profile")
        if profile is not None:
            src = data_loader if data_loader not in ("mixture", "multidomain") else None
            validate_profile_contract(profile, data_loader=src, mode=mode, canbus_sft_prompt=canbus)

    if enforce_manifest and data_loader in ("physicalai", "lead", "navsim"):
        from drivevla.data.cache_manifest import read_cache_manifest
        from drivevla.data.lmdb_store import is_lmdb_split

        root_val = _select(cfg, f"{data_loader}.cache_root") or _select(cfg, "cache_path")
        if root_val:
            root_path = Path(str(root_val)).expanduser()
            split_key = "train_split" if mode == "train" else "val_split"
            default_split = "train" if mode == "train" else "val"
            split_name = str(_select(cfg, f"{data_loader}.{split_key}") or default_split)
            target_dir = (root_path / split_name) if is_lmdb_split(root_path / split_name) else root_path
            if target_dir.is_dir() and read_cache_manifest(target_dir) is None:
                raise ContractError(
                    f"require_cache_manifest=True but no cache_manifest.json found under {target_dir}"
                )
    return warnings_out
