"""Compute and validate trajectory bounds and step-delta normalization stats across caches."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import pickle
from typing import Dict, Iterable, Optional

import numpy as np


def _extract_trajectory_array(payload: object) -> Optional[np.ndarray]:
    if not isinstance(payload, dict) or "trajectory" not in payload:
        return None
    traj = payload["trajectory"]
    if hasattr(traj, "detach"):
        traj = traj.detach().cpu().numpy()
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return None
    return arr


def _iter_trajectories(cache: Path, split: Optional[str]) -> Iterable[Optional[np.ndarray]]:
    from drivevla.data.lmdb_store import LMDBShardReader, is_lmdb_split

    root = (cache / split) if split else cache
    if not root.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {root}")
    if is_lmdb_split(root):
        reader = LMDBShardReader(root)
        try:
            for token in reader.tokens:
                _, targets, _, _ = reader.read_sample(token, decode_images=False)
                yield _extract_trajectory_array(targets)
        finally:
            reader.close()
        return

    # ExternalCacheDataset layout: <cache>/splits/<split>/manifest.jsonl
    ext_manifest = root / "manifest.jsonl"
    if ext_manifest.is_file():
        from drivevla.data.external import ExternalCacheDataset

        source = json.loads((root / "metadata.json").read_text(encoding="utf-8"))["source"]
        ds = ExternalCacheDataset(str(root.parents[1]), source, root.name)
        for idx in range(len(ds)):
            _, targets, _ = ds[idx]
            yield _extract_trajectory_array(targets)
        return

    files = sorted(root.glob("*/targets.gz")) or sorted(root.rglob("trajectory_target.gz")) or sorted(root.rglob("targets.gz"))
    if not files:
        raise FileNotFoundError(f"No LMDB shards, manifest.jsonl, or targets.gz found under {root}")
    for path in files:
        with gzip.open(path, "rb") as stream:
            yield _extract_trajectory_array(pickle.load(stream))


def compute_action_norm_stats(
    cache: Path,
    split: Optional[str] = None,
    *,
    margin: float = 0.05,
    poses: Optional[int] = None,
) -> Dict[str, object]:
    """Scan cached target trajectories and return observed (x, y[, yaw]) bounds and step-delta mean/std."""
    if margin < 0.0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    req_poses: Optional[int] = None
    if poses is not None:
        req_poses = int(poses)
        if req_poses < 1:
            raise ValueError(f"poses must be positive, got {poses}")
    lo: Optional[np.ndarray] = None
    hi: Optional[np.ndarray] = None
    delta_sum = np.zeros(2, dtype=np.float64)
    delta_sq_sum = np.zeros(2, dtype=np.float64)
    delta_count = 0
    samples = 0
    observed_poses = None

    for arr in _iter_trajectories(Path(cache), split):
        if arr is None:
            continue
        if req_poses is not None:
            if arr.shape[0] < req_poses:
                continue
            arr = arr[:req_poses]
        if not np.isfinite(arr).all():
            continue
        dims = min(3, arr.shape[1])
        vec = arr[:, :dims]
        if lo is None:
            lo = np.min(vec, axis=0)
            hi = np.max(vec, axis=0)
            observed_poses = int(vec.shape[0])
        else:
            common_dims = min(lo.shape[0], vec.shape[1])
            lo = np.minimum(lo[:common_dims], np.min(vec[:, :common_dims], axis=0))
            hi = np.maximum(hi[:common_dims], np.max(vec[:, :common_dims], axis=0))
        deltas = np.vstack((vec[:1, :2], np.diff(vec[:, :2], axis=0)))
        delta_sum += deltas.sum(axis=0)
        delta_sq_sum += (deltas ** 2).sum(axis=0)
        delta_count += len(deltas)
        samples += 1

    if samples == 0 or lo is None or hi is None:
        raise ValueError(f"No valid finite trajectories found in {cache}")
    span = np.maximum(hi - lo, 1e-6)
    padded_lo = lo - margin * span
    padded_hi = hi + margin * span
    delta_mean = delta_sum / max(delta_count, 1)
    delta_var = np.maximum(delta_sq_sum / max(delta_count, 1) - delta_mean ** 2, 1e-12)
    return {
        "samples": samples,
        "poses": observed_poses,
        "observed_min": lo.tolist(),
        "observed_max": hi.tolist(),
        "action_norm_min": padded_lo.tolist(),
        "action_norm_max": padded_hi.tolist(),
        "delta_mean": delta_mean.tolist(),
        "delta_std": np.sqrt(delta_var).tolist(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--split", default=None)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--poses", type=int, default=None)
    args = parser.parse_args(argv)
    stats = compute_action_norm_stats(args.cache, args.split, margin=args.margin, poses=args.poses)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
