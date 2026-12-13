"""Unified cache signature manifest for DriveVLA offline caches.

Writes an atomic ``cache_manifest.json`` (``schema: "drivevla.cache_manifest"``,
``schema_version: 1``) alongside converted or packed caches and verifies
signatures before reading with exact per-field diffs. Supports ``unseal`` before
rebuilding so interrupted builds are never mistaken for complete caches, and
retains read-only compatibility with legacy flat JSON manifests and legacy
``manifest.yaml`` files.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "cache_manifest.json"
LEGACY_YAML_MANIFEST_FILENAME = "manifest.yaml"
MANIFEST_SCHEMA = "drivevla.cache_manifest"
MANIFEST_SCHEMA_VERSION = 1

_ENVELOPE_ONLY_KEYS = frozenset({
    "schema_version",
    "manifest_schema_version",
    "created_at_utc",
    "sealed_at",
    "fingerprint",
    "signature",
    "metadata",
})
_ENVELOPE_KEYS = _ENVELOPE_ONLY_KEYS | frozenset({"schema"})
_SUBSET_KEYS = frozenset({"views", "cameras"})
_AT_LEAST_KEYS = frozenset({"horizon", "horizon_s"})
_KEY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "views": ("cameras",),
    "cameras": ("views",),
    "source": ("dataset",),
    "dataset": ("source",),
}


class CacheSignatureError(ValueError):
    """Raised when a cache's recorded signature disagrees with the requested config."""


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, float):
        return round(value, 8)
    return value


def _strip_envelope_keys(obj: Mapping[str, Any], *, from_envelope: bool = False) -> Dict[str, Any]:
    """Strip manifest envelope metadata while preserving a dataset payload's ``schema`` field."""
    strip_schema = from_envelope or ("signature" in obj) or (obj.get("schema") == MANIFEST_SCHEMA)
    out: Dict[str, Any] = {}
    for k, v in obj.items():
        ks = str(k)
        if ks in _ENVELOPE_ONLY_KEYS:
            continue
        if ks == "schema" and strip_schema:
            continue
        if v is not None:
            out[ks] = _canonicalize(v)
    return out


def _extract_signature(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract normalized signature fields from either nested or legacy flat manifest dicts."""
    if isinstance(payload.get("signature"), Mapping):
        return _strip_envelope_keys(payload["signature"], from_envelope=False)
    is_top_envelope = payload.get("schema") == MANIFEST_SCHEMA
    return _strip_envelope_keys(payload, from_envelope=is_top_envelope)


def compute_fingerprint(signature_fields: Mapping[str, Any]) -> str:
    clean = _extract_signature(signature_fields)
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_cache_signature(
    *,
    source: Optional[str] = None,
    dataset: Optional[str] = None,
    split: Optional[str] = None,
    frame: Optional[str] = None,
    horizon: Optional[int] = None,
    horizon_s: Optional[float] = None,
    pose_interval: Optional[float] = None,
    sample_interval_us: Optional[int] = None,
    cameras: Optional[Sequence[str]] = None,
    views: Optional[Sequence[str]] = None,
    image_hw: Optional[Sequence[int]] = None,
    schema: Optional[Any] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a deterministic cache signature dictionary with SHA-256 fingerprint."""
    sig: Dict[str, Any] = {}
    resolved_source = source if source is not None else dataset
    if resolved_source is not None:
        sig["source"] = str(resolved_source)
    if dataset is not None and source is None:
        sig["dataset"] = str(dataset)
    if split is not None:
        sig["split"] = str(split)
    if frame is not None:
        sig["frame"] = str(frame)
    if horizon is not None:
        sig["horizon"] = int(horizon)
    if horizon_s is not None:
        sig["horizon_s"] = round(float(horizon_s), 8)
    if pose_interval is not None:
        sig["pose_interval"] = round(float(pose_interval), 8)
    if sample_interval_us is not None:
        sig["sample_interval_us"] = int(sample_interval_us)
    if cameras is not None:
        sig["cameras"] = [str(c) for c in cameras]
    if views is not None:
        sig["views"] = [str(v) for v in views]
    if image_hw is not None:
        sig["image_hw"] = [int(x) for x in image_hw]
    if schema is not None:
        sig["schema"] = _canonicalize(schema)
    if extra:
        for k, v in extra.items():
            ks = str(k)
            if ks in _ENVELOPE_ONLY_KEYS:
                continue
            if ks == "schema" and v == MANIFEST_SCHEMA:
                continue
            if v is not None:
                sig[ks] = _canonicalize(v)
    sig["fingerprint"] = compute_fingerprint(sig)
    return sig


def unseal_cache_manifest(cache_dir: Path, *, manifest_name: str = MANIFEST_FILENAME) -> None:
    """Remove manifest seal files before building so interrupted builds are never treated as complete."""
    root = Path(cache_dir)
    (root / manifest_name).unlink(missing_ok=True)
    if manifest_name == MANIFEST_FILENAME:
        (root / LEGACY_YAML_MANIFEST_FILENAME).unlink(missing_ok=True)


def write_cache_manifest(
    cache_dir: Path,
    signature: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    overwrite: bool = False,
    manifest_name: str = MANIFEST_FILENAME,
) -> Path:
    """Atomically write ``cache_manifest.json`` inside ``cache_dir`` with ``fsync`` + ``os.replace``."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / manifest_name
    if target.exists() and not overwrite:
        raise FileExistsError(f"cache manifest already exists: {target}")
    clean_sig = _extract_signature(signature)
    payload: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "fingerprint": compute_fingerprint(clean_sig),
        "signature": clean_sig,
        "metadata": _canonicalize(dict(metadata)) if metadata else {},
    }
    tmp = root / f".{manifest_name}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(target))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def seal_cache_manifest(
    cache_dir: Path,
    signature: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    manifest_name: str = MANIFEST_FILENAME,
) -> Path:
    """Atomically seal ``cache_dir`` with ``cache_manifest.json`` after a cache build finishes cleanly."""
    return write_cache_manifest(
        cache_dir,
        signature,
        metadata=metadata,
        overwrite=True,
        manifest_name=manifest_name,
    )


def read_cache_manifest(
    cache_dir: Path,
    *,
    manifest_name: str = MANIFEST_FILENAME,
) -> Optional[Dict[str, Any]]:
    """Read ``cache_manifest.json`` (or legacy ``manifest.yaml`` fallback), normalizing to the v1 envelope."""
    root = Path(cache_dir)
    json_path = root / manifest_name
    loaded: Any = None
    source_path: Optional[Path] = None

    if json_path.is_file():
        source_path = json_path
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CacheSignatureError(f"failed to read cache manifest {json_path}: {exc}") from exc
    elif manifest_name == MANIFEST_FILENAME:
        yaml_path = root / LEGACY_YAML_MANIFEST_FILENAME
        if yaml_path.is_file():
            source_path = yaml_path
            try:
                import yaml

                loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise CacheSignatureError(f"failed to read legacy cache manifest {yaml_path}: {exc}") from exc

    if source_path is None:
        return None
    if not isinstance(loaded, dict):
        raise CacheSignatureError(f"invalid cache manifest in {source_path}: expected mapping")

    sig = _extract_signature(loaded)
    meta = loaded.get("metadata") if isinstance(loaded.get("metadata"), Mapping) else {}
    envelope_schema = (
        str(loaded.get("schema"))
        if isinstance(loaded.get("signature"), Mapping) and loaded.get("schema")
        else MANIFEST_SCHEMA
    )
    return {
        "schema": envelope_schema,
        "schema_version": int(loaded.get("schema_version") or loaded.get("manifest_schema_version") or 1),
        "created_at_utc": loaded.get("created_at_utc") or loaded.get("sealed_at"),
        "fingerprint": str(loaded.get("fingerprint") or compute_fingerprint(sig)),
        "signature": sig,
        "metadata": dict(meta),
        # Also expose flat signature keys on a separate lookup helper; callers reading
        # manifest["signature"] or passing manifest to diff_cache_signatures both work cleanly.
    }


def _lookup_signature_field(saved: Mapping[str, Any], key: str) -> Tuple[bool, Any]:
    if key in saved and saved[key] is not None:
        return True, saved[key]
    for alias in _KEY_ALIASES.get(key, ()):
        if alias in saved and saved[alias] is not None:
            return True, saved[alias]
    return False, None


def diff_cache_signatures(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> List[str]:
    """Compare non-null expected signature fields against actual manifest/signature; return exact per-field diffs."""
    exp_sig = _extract_signature(expected)
    act_sig = _extract_signature(actual)
    diffs: List[str] = []
    for key in sorted(exp_sig.keys()):
        exp_val = exp_sig[key]
        if exp_val is None:
            continue
        found, act_val = _lookup_signature_field(act_sig, key)
        if not found:
            diffs.append(f"field {key!r}: expected {exp_val!r}, missing in cache manifest")
            continue
        if key in _SUBSET_KEYS and isinstance(exp_val, list) and isinstance(act_val, list):
            req_set = {str(v) for v in exp_val}
            saved_set = {str(v) for v in act_val}
            missing = sorted(req_set - saved_set)
            if missing:
                diffs.append(
                    f"field {key!r}: cache views {sorted(saved_set)} do not cover requested {sorted(req_set)} "
                    f"(missing {missing})"
                )
        elif key in _AT_LEAST_KEYS and isinstance(exp_val, (int, float)) and isinstance(act_val, (int, float)):
            if float(act_val) < float(exp_val):
                diffs.append(f"field {key!r}: cache has {act_val!r} < requested {exp_val!r}")
        elif act_val != exp_val:
            diffs.append(f"field {key!r}: expected {exp_val!r}, cache has {act_val!r}")
    return diffs


def verify_cache_signature(
    cache_dir: Path,
    expected_signature: Mapping[str, Any],
    *,
    require_manifest: bool = False,
    manifest_name: str = MANIFEST_FILENAME,
) -> Tuple[List[str], List[str]]:
    """Verify ``cache_dir`` manifest against ``expected_signature``; returns ``(errors, warnings)``."""
    root = Path(cache_dir)
    errors: List[str] = []
    warnings: List[str] = []
    try:
        manifest = read_cache_manifest(root, manifest_name=manifest_name)
    except CacheSignatureError as exc:
        return [str(exc)], warnings

    if manifest is None:
        msg = (
            f"cache at {root} has no {manifest_name} "
            "(either a legacy pre-manifest cache or an interrupted cache build)"
        )
        if require_manifest:
            errors.append(msg)
        else:
            warnings.append(msg)
        return errors, warnings

    diffs = diff_cache_signatures(expected_signature, manifest)
    if diffs:
        detail = "; ".join(diffs)
        errors.append(f"cache signature mismatch for {root}: {detail}")
    return errors, warnings


def check_cache_manifest(
    cache_dir: Path,
    expected_signature: Mapping[str, Any],
    *,
    require_manifest: bool = False,
    log: Optional[logging.Logger] = None,
    manifest_name: str = MANIFEST_FILENAME,
) -> Optional[Dict[str, Any]]:
    """Verify ``cache_dir / manifest_name`` against ``expected_signature``.

    - Missing manifest: warning-only by default (legacy cache compatibility), or raises if ``require_manifest=True``.
    - Mismatched fields: raises ``CacheSignatureError`` with exact per-field diffs.
    """
    active_log = log or logger
    root = Path(cache_dir)
    manifest = read_cache_manifest(root, manifest_name=manifest_name)
    if manifest is None:
        if require_manifest:
            raise CacheSignatureError(
                f"required cache manifest missing at {root / manifest_name}; "
                "rebuild cache or pass require_manifest=False"
            )
        active_log.warning(
            "cache %s has no %s; skipping signature verification (legacy cache)", root, manifest_name
        )
        return None

    diffs = diff_cache_signatures(expected_signature, manifest)
    if diffs:
        detail = "\n  - ".join(diffs)
        raise CacheSignatureError(
            f"cache signature mismatch for {root} ({root / manifest_name}):\n  - {detail}\n"
            "Rebuild the cache or fix your profile/data config instead of silently reading stale labels."
        )
    return manifest
