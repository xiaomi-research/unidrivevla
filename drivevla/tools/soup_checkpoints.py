"""Model Soup utility: profile-verified uniform/weighted averaging of lightweight model checkpoints.

Usage:
    python -m drivevla.tools.soup_checkpoints \\
        --inputs exp/epoch_0008.safetensors exp/epoch_0009.safetensors exp/epoch_0010.safetensors \\
        --output exp/soup_last3.safetensors
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

COMPAT_PROFILE_KEYS = (
    "name",
    "frame",
    "horizon",
    "pose_interval",
    "cameras",
    "view_tokens",
    "commands",
    "status_layout",
    "prompt_style",
    "lead_route_mode",
)
COMPAT_AGENT_KEYS = ("_target_", "vlm_variant", "with_motion", "canbus_sft_prompt", "coc_language_prompt")


def _extract_compat_signature(agent_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    sig: Dict[str, Any] = {k: agent_cfg.get(k) for k in COMPAT_AGENT_KEYS if k in agent_cfg}
    if "profiles" in agent_cfg and isinstance(agent_cfg["profiles"], Mapping):
        sig["profiles"] = {
            str(name): {k: prof.get(k) for k in COMPAT_PROFILE_KEYS if isinstance(prof, Mapping) and k in prof}
            for name, prof in sorted(agent_cfg["profiles"].items())
        }
    elif isinstance(agent_cfg.get("profile"), Mapping):
        prof = agent_cfg["profile"]
        sig["profile"] = {k: prof.get(k) for k in COMPAT_PROFILE_KEYS if k in prof}
    return sig


def soup_checkpoints(
    checkpoint_paths: Sequence[Path],
    output_path: Path,
    *,
    weights: Optional[Sequence[float]] = None,
    check_profile: bool = True,
    overwrite: bool = False,
) -> Path:
    """Average `>= 2` model-only checkpoints after strict profile/arch/key verification, saved atomically."""
    paths = [Path(p) for p in checkpoint_paths]
    if len(paths) < 2:
        raise ValueError(f"model soup requires at least 2 checkpoints, got {len(paths)}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")

    out = Path(output_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output checkpoint {out} without overwrite=True")

    if weights is None:
        norm_weights = [1.0 / len(paths)] * len(paths)
    else:
        raw = [float(w) for w in weights]
        if len(raw) != len(paths):
            raise ValueError(f"weights length ({len(raw)}) must match checkpoints length ({len(paths)})")
        if any(not math.isfinite(w) or w <= 0.0 for w in raw):
            raise ValueError(f"soup weights must be finite and positive, got {raw}")
        total = sum(raw)
        norm_weights = [w / total for w in raw]

    from drivevla.distributed.checkpoint import load_model_checkpoint, save_model_checkpoint

    base_state, base_meta = load_model_checkpoint(paths[0], map_location="cpu")
    if not base_state:
        raise ValueError(f"checkpoint {paths[0]} has an empty or invalid state_dict")
    base_keys = set(base_state.keys())
    base_cfg = base_meta.get("agent_config") if isinstance(base_meta, dict) else None
    base_sig = _extract_compat_signature(base_cfg) if isinstance(base_cfg, Mapping) else None

    accum: Dict[str, Any] = {}
    orig_dtypes: Dict[str, torch.dtype] = {}
    for key, tensor in base_state.items():
        if not torch.is_tensor(tensor):
            raise TypeError(f"state_dict entry {key!r} in {paths[0]} is not a Tensor")
        orig_dtypes[key] = tensor.dtype
        if tensor.is_floating_point():
            accum[key] = tensor.detach().to(torch.float64) * norm_weights[0]
        else:
            accum[key] = tensor.detach().clone()

    for path, weight in zip(paths[1:], norm_weights[1:]):
        state, meta = load_model_checkpoint(path, map_location="cpu")
        if check_profile:
            other_cfg = meta.get("agent_config") if isinstance(meta, dict) else None
            other_sig = _extract_compat_signature(other_cfg) if isinstance(other_cfg, Mapping) else None
            if (base_sig is None) != (other_sig is None) or base_sig != other_sig:
                raise ValueError(
                    f"checkpoint architecture/profile mismatch between {paths[0]} and {path}:\n"
                    f"  base:  {base_sig}\n  other: {other_sig}"
                )
        if not state:
            raise ValueError(f"checkpoint {path} has an empty or invalid state_dict")
        keys = set(state.keys())
        if keys != base_keys:
            missing = sorted(base_keys - keys)
            extra = sorted(keys - base_keys)
            raise ValueError(
                f"state_dict key mismatch in {path}: missing={missing[:5]}, extra={extra[:5]}"
            )
        for key, tensor in state.items():
            if not torch.is_tensor(tensor):
                raise TypeError(f"state_dict entry {key!r} in {path} is not a Tensor")
            if tensor.shape != accum[key].shape or tensor.dtype != orig_dtypes[key]:
                raise ValueError(
                    f"tensor mismatch for {key!r} in {path}: "
                    f"expected shape={tuple(accum[key].shape)} dtype={orig_dtypes[key]}, "
                    f"got shape={tuple(tensor.shape)} dtype={tensor.dtype}"
                )
            if tensor.is_floating_point():
                accum[key].add_(tensor.detach().to(torch.float64), alpha=weight)
            else:
                if not torch.equal(accum[key], tensor):
                    # Keep the last checkpoint's integer counter (e.g. num_batches_tracked) cleanly.
                    accum[key] = tensor.detach().clone()

    souped_state = {
        key: (val.to(orig_dtypes[key]) if val.is_floating_point() else val)
        for key, val in accum.items()
    }
    out_meta: Dict[str, Any] = {}
    if isinstance(base_meta, Mapping):
        for meta_key in ("meta", "agent_config", "vlm_export", "compute_parameter_dtypes"):
            if meta_key in base_meta:
                out_meta[meta_key] = base_meta[meta_key]
    out_meta["soup_metadata"] = {
        "inputs": [str(p) for p in paths],
        "weights": norm_weights,
    }
    save_model_checkpoint(out, souped_state, metadata=out_meta)
    src_cfg = paths[0].parent / "config.yaml"
    dst_cfg = out.parent / "config.yaml"
    if src_cfg.is_file() and src_cfg.resolve() != dst_cfg.resolve() and not dst_cfg.exists():
        shutil.copy2(src_cfg, dst_cfg)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="two or more model checkpoint files to average")
    parser.add_argument("--output", required=True, help="output path for the averaged checkpoint")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="optional positive weights per input")
    parser.add_argument("--no-profile-check", action="store_true", help="skip agent_config profile verification")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing output file")
    args = parser.parse_args(argv)
    out = soup_checkpoints(
        [Path(p) for p in args.inputs],
        Path(args.output),
        weights=args.weights,
        check_profile=not args.no_profile_check,
        overwrite=args.overwrite,
    )
    print(f"wrote souped checkpoint from {len(args.inputs)} inputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
