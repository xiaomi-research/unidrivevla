"""Save resolved run configs beside checkpoints and replay them safely at eval/inference time."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

RUN_CONFIG_NAME = "config.yaml"
LEGACY_RUN_CONFIG_NAMES = ("resolved_config.yaml", "training_config.yaml")
META_KEY = "_drivevla_meta"
LEGACY_META_KEYS = ("_unidrivevla_meta", "_recogdrive_meta")

LOCKED_AGENT_FIELDS = (
    "_target_",
    "vlm_variant",
    "with_motion",
    "canbus_sft_prompt",
    "coc_language_prompt",
)

LOCKED_PROFILE_FIELDS = (
    "name",
    "frame",
    "horizon",
    "pose_interval",
    "cameras",
    "view_tokens",
    "commands",
    "status_layout",
    "prompt_style",
    "delta_mean",
    "delta_std",
    "lead_route_mode",
)

ALLOWED_EVAL_AGENT_OVERRIDES = frozenset({
    "vlm_path",
    "checkpoint_path",
    "checkpoint_frame",
    "profile.inference_attn_impl",
    "profile.flow_noise_temperature",
    "profile.infer_use_gt_ego_status",
})

EVAL_AGENT_DEFAULTS = {
    "train_vlm": False,
    "gradient_checkpointing": False,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _safe_to_container(cfg: Any) -> Dict[str, Any]:
    if isinstance(cfg, Mapping):
        try:
            from omegaconf import DictConfig, OmegaConf
            from omegaconf.errors import OmegaConfBaseException
            if isinstance(cfg, DictConfig):
                try:
                    data = OmegaConf.to_container(cfg, resolve=True)
                except OmegaConfBaseException:
                    data = OmegaConf.to_container(cfg, resolve=False)
            else:
                data = dict(cfg)
        except ImportError:
            data = dict(cfg)
    else:
        raise TypeError(f"Expected DictConfig or mapping, got {type(cfg).__name__}")
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping")
    return data


def config_digest(cfg: Any) -> str:
    data = _safe_to_container(cfg)
    payload = {
        "agent": data.get("agent"),
        "profile": data.get("profile"),
        "data_loader": data.get("data_loader"),
    }
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        commit = result.stdout.strip()
        return commit if result.returncode == 0 and commit else None
    except (OSError, subprocess.SubprocessError):
        return None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_run_config(cfg: Any, output_dir: Path, navsim_tree: Optional[str] = None) -> Path:
    """Atomically write a fully resolved flat ``config.yaml`` next to checkpoints in ``output_dir``."""
    import yaml

    output_dir = Path(output_dir)
    data = _safe_to_container(cfg)
    data.pop(META_KEY, None)
    for legacy_meta in LEGACY_META_KEYS:
        data.pop(legacy_meta, None)
    resolved_tree = navsim_tree if navsim_tree is not None else (os.environ.get("NAVSIM_TREE") or None)
    meta: Dict[str, Any] = {
        "schema_version": 1,
        "config_sha256": config_digest(data),
        "git_commit": _git_commit(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    if resolved_tree is not None and str(resolved_tree).strip():
        meta["navsim_tree"] = str(resolved_tree).strip()
    data[META_KEY] = meta
    path = output_dir / RUN_CONFIG_NAME
    _atomic_write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def discover_run_config(checkpoint: Path, explicit_config: Optional[Path] = None) -> Path:
    """Locate the saved run config beside ``checkpoint`` (supports flat and legacy Hydra layouts)."""
    if explicit_config is not None:
        explicit = Path(explicit_config).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit run config does not exist: {explicit}")
        return explicit

    ckpt = Path(checkpoint).expanduser().resolve()
    candidates: List[Path] = []
    for base in (ckpt.parent, ckpt.parent.parent):
        candidates.append(base / RUN_CONFIG_NAME)
        for legacy in LEGACY_RUN_CONFIG_NAMES:
            candidates.append(base / legacy)
        hydra_dir = base / "code" / "hydra"
        if hydra_dir.is_dir():
            for cfg_file in sorted(hydra_dir.rglob("config.yaml"), reverse=True):
                candidates.append(cfg_file)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find a saved training config next to checkpoint {ckpt}; pass --config explicitly."
    )


def _locked_snapshot(agent_dict: Mapping[str, Any]) -> Dict[str, Any]:
    snap: Dict[str, Any] = {k: agent_dict.get(k) for k in LOCKED_AGENT_FIELDS}
    if isinstance(agent_dict.get("profiles"), Mapping):
        snap["profiles"] = {
            str(name): {f: prof.get(f) for f in LOCKED_PROFILE_FIELDS if isinstance(prof, Mapping)}
            for name, prof in sorted(agent_dict["profiles"].items())
        }
    elif isinstance(agent_dict.get("profile"), Mapping):
        prof = agent_dict["profile"]
        snap["profile"] = {f: prof.get(f) for f in LOCKED_PROFILE_FIELDS}
    return snap


def _apply_flat_overrides(
    data: Dict[str, Any],
    overrides: Sequence[str],
    allow_agent_overrides: Iterable[str] = (),
) -> Dict[str, Any]:
    import yaml

    allowed_agent = set(ALLOWED_EVAL_AGENT_OVERRIDES) | set(allow_agent_overrides)
    for raw in overrides:
        item = str(raw).strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got {item!r}")
        key, raw_val = item.lstrip("+~").split("=", 1)
        if key == "agent" or key.startswith("agent."):
            subkey = key[len("agent."):] if key.startswith("agent.") else ""
            top_subkey = subkey.split(".", 1)[0]
            if not subkey or (subkey not in allowed_agent and top_subkey not in allowed_agent):
                raise ValueError(
                    f"Override {key!r} is locked by checkpoint saved config. "
                    f"Allowed eval agent overrides: {sorted(allowed_agent)}"
                )
        parsed = yaml.safe_load(raw_val)
        parts = key.split(".")
        cur = data
        for part in parts[:-1]:
            if part not in cur or not isinstance(cur[part], dict):
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = parsed
    return data


def _rewrite_legacy_targets(obj: Any) -> Any:
    """Recursively rewrite legacy ``unidrivevla.*`` / ``recogdrive.*`` Hydra ``_target_`` strings to ``drivevla.*``."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            obj = OmegaConf.to_container(obj, resolve=False)
    except ImportError:
        pass
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if k == "_target_" and isinstance(v, str):
                if v.startswith("unidrivevla."):
                    out[k] = "drivevla." + v[len("unidrivevla."):]
                elif v.startswith("recogdrive."):
                    out[k] = "drivevla." + v[len("recogdrive."):]
                else:
                    out[k] = v
            else:
                out[k] = _rewrite_legacy_targets(v)
        return out
    if isinstance(obj, tuple):
        return tuple(_rewrite_legacy_targets(v) for v in obj)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return [_rewrite_legacy_targets(v) for v in obj]
    return obj


def normalize_legacy_config(data: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip replay meta blocks and recursively rewrite legacy package targets."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(data):
            data = OmegaConf.to_container(data, resolve=False)
    except ImportError:
        pass
    if not isinstance(data, Mapping):
        raise TypeError(f"Expected DictConfig or mapping, got {type(data).__name__}")
    cleaned = dict(data)
    cleaned.pop(META_KEY, None)
    for legacy_meta in LEGACY_META_KEYS:
        cleaned.pop(legacy_meta, None)
    return _rewrite_legacy_targets(cleaned)


def load_replay_config(
    checkpoints: Union[Path, Sequence[Path]],
    *,
    explicit_config: Optional[Path] = None,
    overrides: Sequence[str] = (),
    allow_agent_overrides: Iterable[str] = (),
) -> Tuple[Dict[str, Any], List[Path]]:
    """Load, cross-verify multi-seed locked fields, and apply safe eval overrides."""
    import yaml

    ckpt_list = [Path(checkpoints)] if isinstance(checkpoints, (str, Path)) else [Path(p) for p in checkpoints]
    if not ckpt_list:
        raise ValueError("At least one checkpoint is required for replay")

    loaded_items: List[Tuple[Path, Path, Dict[str, Any]]] = []
    for ckpt in ckpt_list:
        resolved = ckpt.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")
        cfg_path = discover_run_config(resolved, explicit_config)
        raw_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict) or not isinstance(raw_data.get("agent"), dict):
            raise ValueError(f"Saved config {cfg_path} does not contain an 'agent' mapping")
        data = normalize_legacy_config(raw_data)
        loaded_items.append((resolved, cfg_path, data))

    ref_ckpt, _, ref_data = loaded_items[0]
    ref_locked = _locked_snapshot(ref_data["agent"])
    for other_ckpt, _, other_data in loaded_items[1:]:
        other_locked = _locked_snapshot(other_data["agent"])
        if other_locked != ref_locked:
            raise ValueError(
                f"Multi-checkpoint replay mismatch between {ref_ckpt.name} and {other_ckpt.name}:\n"
                f"  ref:   {ref_locked}\n  other: {other_locked}"
            )

    replayed = json.loads(json.dumps(ref_data, default=str))
    for key, value in EVAL_AGENT_DEFAULTS.items():
        if key in replayed["agent"]:
            replayed["agent"][key] = value
    replayed = _apply_flat_overrides(replayed, overrides, allow_agent_overrides=allow_agent_overrides)
    return replayed, [cfg_path for _, cfg_path, _ in loaded_items]
