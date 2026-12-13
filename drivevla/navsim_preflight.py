"""Lightweight zero-GPU NAVSIM data, sensor, sample-cache, and metric-cache preflight checks."""

from __future__ import annotations

import csv
import os
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_UNRESOLVED = object()


def _select(cfg: Any, key: str, default: Any = None) -> Tuple[Any, Optional[str]]:
    """Read a dotted key from DictConfig, Mapping, or object; return (value, resolution_error)."""
    if cfg is None:
        return default, None
    try:
        from omegaconf import DictConfig, OmegaConf

        if isinstance(cfg, DictConfig):
            try:
                val = OmegaConf.select(cfg, key, default=default, throw_on_resolution_failure=True)
                return (default if val is None else val), None
            except Exception as exc:
                return _UNRESOLVED, f"{type(exc).__name__}: {exc}"
    except ImportError:
        pass
    cur = cfg
    for part in key.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return default, None
    return (default if cur is None else cur), None


def is_navsim_active(cfg: Any) -> bool:
    """Return True when the composed config uses NAVSIM for training data or evaluation."""
    loader, _ = _select(cfg, "data_loader")
    if isinstance(loader, str) and loader.strip().lower() == "navsim":
        return True

    eval_names, _ = _select(cfg, "evaluator.name")
    if isinstance(eval_names, str) and eval_names.strip().lower() == "navsim":
        return True
    if isinstance(eval_names, (list, tuple)):
        if any(str(name).strip().lower() == "navsim" for name in eval_names):
            return True

    for container_key in ("multidomain.sources", "mixture"):
        sources, _ = _select(cfg, container_key)
        if isinstance(sources, (list, tuple)):
            for src in sources:
                name, _ = _select(src, "name")
                src_loader, _ = _select(src, "loader")
                if str(name or "").strip().lower() == "navsim" or str(src_loader or "").strip().lower() == "navsim":
                    return True
    return False


def _extract_sample_camera_paths(log_payload: Any, max_checks: int) -> List[Tuple[str, str]]:
    """Collect up to `max_checks` unique (camera_name, data_path) entries from a NAVSIM .pkl log."""
    if max_checks <= 0:
        return []
    frames: List[Any] = []
    if isinstance(log_payload, list):
        frames = log_payload
    elif isinstance(log_payload, Mapping) and isinstance(log_payload.get("frames"), list):
        frames = log_payload["frames"]

    out: List[Tuple[str, str]] = []
    seen = set()
    for frame in frames:
        if not isinstance(frame, Mapping):
            continue
        cams = frame.get("cams")
        if not isinstance(cams, Mapping):
            continue
        for cam_name in sorted(cams.keys(), key=str):
            cam_info = cams[cam_name]
            if not isinstance(cam_info, Mapping):
                continue
            rel = cam_info.get("data_path")
            if not rel:
                continue
            rel_str = str(rel)
            if rel_str in seen:
                continue
            seen.add(rel_str)
            out.append((str(cam_name), rel_str))
            if len(out) >= max_checks:
                return out
    return out


def _is_lmdb_dir(path: Path) -> bool:
    return (path / "index.json").is_file() and (path / "shards").is_dir()


def _check_metric_cache(
    mc_dir: Path,
    *,
    max_checks: int,
    errors: List[str],
    warnings: List[str],
) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(mc_dir), "exists": mc_dir.is_dir()}
    if not mc_dir.is_dir():
        errors.append(f"NAVSIM metric_cache_path not found: {mc_dir}")
        return info

    metadata_dir = mc_dir / "metadata"
    csv_files = sorted(p for p in metadata_dir.glob("*.csv") if p.is_file()) if metadata_dir.is_dir() else []
    if not csv_files:
        info["metadata_csv"] = None
        info["indexed_entries"] = 0
        errors.append(f"NAVSIM metric cache metadata CSV not found under {metadata_dir}")
        return info

    csv_path = csv_files[0]
    info["metadata_csv"] = str(csv_path)
    entries: List[str] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader, None)  # skip header
            for row in reader:
                if not row:
                    continue
                val = row[0].strip()
                if val:
                    entries.append(val)
    except OSError as exc:
        errors.append(f"Cannot read NAVSIM metric cache metadata CSV {csv_path}: {exc}")
        info["indexed_entries"] = 0
        return info

    info["indexed_entries"] = len(entries)
    if not entries:
        errors.append(f"NAVSIM metric cache metadata CSV is empty: {csv_path}")
        return info

    sample_count = min(len(entries), max(0, int(max_checks)))
    sampled = entries[:sample_count]
    missing: List[str] = []
    for raw_entry in sampled:
        entry_path = Path(raw_entry)
        if not entry_path.is_absolute():
            entry_path = mc_dir / entry_path
        if not entry_path.is_file() or entry_path.stat().st_size == 0:
            missing.append(raw_entry)

    info["sampled_checked"] = sample_count
    info["sampled_present"] = sample_count - len(missing)
    info["sampled_missing"] = missing
    if missing:
        errors.append(
            f"NAVSIM metric cache has {len(missing)}/{sample_count} missing or empty sampled entries "
            f"(examples: {missing[:3]})"
        )
    if len(csv_files) > 1:
        warnings.append(f"Multiple metadata CSV files found under {metadata_dir}; inspected {csv_path.name}")
    return info


def _check_sample_cache(
    cache_dir: Path,
    *,
    require_manifest: bool,
    errors: List[str],
    warnings: List[str],
) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(cache_dir), "exists": cache_dir.is_dir()}
    if not cache_dir.is_dir():
        errors.append(f"NAVSIM cache_path not found: {cache_dir}")
        return info

    lmdb_splits: List[str] = []
    if _is_lmdb_dir(cache_dir):
        lmdb_splits.append(".")
    else:
        for child in sorted(cache_dir.iterdir()):
            if child.is_dir() and _is_lmdb_dir(child):
                lmdb_splits.append(child.name)

    manifest_candidates: List[Path] = []
    if (cache_dir / "cache_manifest.json").is_file():
        manifest_candidates.append(cache_dir / "cache_manifest.json")
    for split_name in lmdb_splits:
        cand = (cache_dir if split_name == "." else cache_dir / split_name) / "cache_manifest.json"
        if cand.is_file() and cand not in manifest_candidates:
            manifest_candidates.append(cand)

    has_gz = (cache_dir / "metadata").is_dir() or any(cache_dir.glob("*/*/*.gz")) or any(cache_dir.glob("*/*.gz"))
    if lmdb_splits:
        layout = "lmdb"
    elif has_gz:
        layout = "navsim_gz"
    else:
        layout = "unknown"
        warnings.append(f"NAVSIM cache_path contains neither LMDB shards nor NAVSIM .gz cache metadata: {cache_dir}")

    info["layout"] = layout
    info["lmdb_splits"] = lmdb_splits
    info["has_manifest"] = bool(manifest_candidates)
    info["manifest_path"] = str(manifest_candidates[0]) if manifest_candidates else None

    if not manifest_candidates:
        msg = f"No cache_manifest.json found under {cache_dir}"
        if require_manifest:
            errors.append(msg)
        else:
            warnings.append(msg)
    return info


def check_navsim_preflight(
    cfg: Any,
    *,
    max_camera_checks: int = 8,
    max_metric_cache_checks: int = 16,
) -> Dict[str, Any]:
    """Run fast, read-only NAVSIM path, camera-sample, cache, and metric-cache checks without touching GPUs."""
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Validate NAVSIM devkit selection (without forcing heavy imports).
    try:
        from drivevla.navsim_devkit import ensure_navsim_on_path

        devkit = ensure_navsim_on_path()
        checks["devkit"] = {
            "navsim_tree": os.environ.get("NAVSIM_TREE"),
            "navsim_devkit_root": os.environ.get("NAVSIM_DEVKIT_ROOT"),
            "resolved": str(devkit) if devkit is not None else None,
        }
    except (ValueError, FileNotFoundError) as exc:
        errors.append(f"NAVSIM devkit configuration error: {exc}")
        checks["devkit"] = {"error": str(exc)}

    cache_only_val, _ = _select(cfg, "use_cache_without_dataset", False)
    cache_only = bool(cache_only_val) if cache_only_val is not _UNRESOLVED else False
    force_cache_val, _ = _select(cfg, "force_cache_computation", False)
    force_cache = bool(force_cache_val) if force_cache_val is not _UNRESOLVED else False
    if cache_only and force_cache:
        errors.append("force_cache_computation must be False when use_cache_without_dataset=True")

    # 2. Check navsim_log_path (exists and contains .pkl logs).
    raw_log_path, log_err = _select(cfg, "navsim_log_path")
    pkl_files: List[Path] = []
    if log_err is not None:
        (warnings if cache_only else errors).append(f"Could not resolve navsim_log_path: {log_err}")
        checks["navsim_log_path"] = {"exists": False, "error": log_err}
    elif raw_log_path:
        log_dir = Path(str(raw_log_path)).expanduser()
        if not log_dir.is_dir():
            (warnings if cache_only else errors).append(f"NAVSIM log directory not found: {log_dir}")
            checks["navsim_log_path"] = {"path": str(log_dir), "exists": False, "num_logs": 0}
        else:
            pkl_files = sorted(p for p in log_dir.glob("*.pkl") if p.is_file())
            checks["navsim_log_path"] = {
                "path": str(log_dir),
                "exists": True,
                "num_logs": len(pkl_files),
            }
            if not pkl_files:
                (warnings if cache_only else errors).append(f"No .pkl log files found in navsim_log_path: {log_dir}")
    else:
        loader, _ = _select(cfg, "data_loader")
        if str(loader or "").strip().lower() == "navsim" and not cache_only:
            errors.append("navsim_log_path is not configured for raw NAVSIM loading")

    # 3. Check optional sensor_blobs_path / original_sensor_path and sample camera files from first .pkl log.
    raw_sensor, sensor_err = _select(cfg, "sensor_blobs_path")
    sensor_key = "sensor_blobs_path"
    if raw_sensor is None and sensor_err is None:
        raw_sensor, sensor_err = _select(cfg, "original_sensor_path")
        sensor_key = "original_sensor_path"

    if sensor_err is not None:
        (warnings if cache_only else errors).append(f"Could not resolve {sensor_key}: {sensor_err}")
        checks[sensor_key] = {"exists": False, "error": sensor_err}
    elif raw_sensor:
        sensor_dir = Path(str(raw_sensor)).expanduser()
        sensor_info: Dict[str, Any] = {
            "path": str(sensor_dir),
            "exists": sensor_dir.is_dir(),
            "checked": 0,
            "present": 0,
            "missing": [],
        }
        if not sensor_dir.is_dir():
            (warnings if cache_only else errors).append(f"NAVSIM sensor directory not found: {sensor_dir}")
        elif pkl_files and max_camera_checks > 0:
            sample_log = pkl_files[0]
            sensor_info["sample_log"] = sample_log.name
            try:
                with sample_log.open("rb") as stream:
                    payload = pickle.load(stream)
            except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError) as exc:
                (warnings if cache_only else errors).append(f"Cannot read NAVSIM log {sample_log}: {exc}")
                sensor_info["log_error"] = str(exc)
            else:
                sampled_cams = _extract_sample_camera_paths(payload, int(max_camera_checks))
                missing_cams: List[str] = []
                for cam_name, rel_path in sampled_cams:
                    candidate = Path(rel_path)
                    if not candidate.is_absolute():
                        candidate = sensor_dir / candidate
                    if not candidate.is_file() or candidate.stat().st_size == 0:
                        missing_cams.append(f"{cam_name}:{rel_path}")
                sensor_info["checked"] = len(sampled_cams)
                sensor_info["present"] = len(sampled_cams) - len(missing_cams)
                sensor_info["missing"] = missing_cams
                if missing_cams:
                    (warnings if cache_only else errors).append(
                        f"Missing {len(missing_cams)}/{len(sampled_cams)} sampled camera files under {sensor_dir} "
                        f"(examples: {missing_cams[:3]})"
                    )
        checks[sensor_key] = sensor_info

    # 4. Check optional metric_cache_path.
    raw_mc, mc_err = _select(cfg, "metric_cache_path")
    if raw_mc is None and mc_err is None:
        raw_mc, mc_err = _select(cfg, "evaluator.navsim.metric_cache_path")
    if raw_mc is None and mc_err is None:
        raw_mc, mc_err = _select(cfg, "evaluator.metric_cache_path")

    if mc_err is not None:
        errors.append(f"Could not resolve metric_cache_path: {mc_err}")
        checks["metric_cache_path"] = {"exists": False, "error": mc_err}
    elif raw_mc:
        checks["metric_cache_path"] = _check_metric_cache(
            Path(str(raw_mc)).expanduser(),
            max_checks=max_metric_cache_checks,
            errors=errors,
            warnings=warnings,
        )

    # 5. Check optional cache_path when use_cache_without_dataset=True.
    if cache_only:
        raw_cache, cache_err = _select(cfg, "cache_path")
        req_manifest_val, _ = _select(cfg, "contract.require_cache_manifest", False)
        require_manifest = bool(req_manifest_val) if req_manifest_val is not _UNRESOLVED else False
        if cache_err is not None:
            errors.append(f"Could not resolve cache_path: {cache_err}")
            checks["cache_path"] = {"exists": False, "error": cache_err}
        elif not raw_cache:
            errors.append("use_cache_without_dataset=True requires cache_path to be set")
            checks["cache_path"] = {"exists": False}
        else:
            checks["cache_path"] = _check_sample_cache(
                Path(str(raw_cache)).expanduser(),
                require_manifest=require_manifest,
                errors=errors,
                warnings=warnings,
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


run_navsim_preflight = check_navsim_preflight

__all__ = [
    "check_navsim_preflight",
    "is_navsim_active",
    "run_navsim_preflight",
]
