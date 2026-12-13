"""Unified cache management CLI (``python -m drivevla cache ...``).

Subcommands:
- ``pack``: pack legacy ExternalCache, per-token ``.gz`` (NAVSIM/Waymo), nuScenes ``.pkl``,
  or Bench2Drive ``.pkl`` caches into unified ``drivevla.lmdb`` shards.
- ``convert-physicalai``: forward to ``drivevla.tools.convert_physicalai``.
- ``convert-lead``: forward to ``drivevla.tools.convert_lead``.
- ``convert-infos``: forward to ``drivevla.tools.convert``.
- ``stats``: forward to ``drivevla.tools.data_stats``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pack_indexable_source(
    dataset,
    out_split_root: Path,
    *,
    source: str,
    split: str,
    frame: str = "ego",
    embed_images: bool = False,
    shard_size: int = 4096,
    overwrite: bool = False,
) -> Path:
    from drivevla.data.cache_manifest import build_cache_signature
    from drivevla.data.lmdb_store import (
        LMDB_SCHEMA,
        LMDBShardWriter,
        _image_to_encoded_bytes,
    )

    first_feat = dataset[0][0] if len(dataset) else {}
    views = [str(c["view"]) for c in first_feat.get("cameras", []) if isinstance(c, dict) and "view" in c]
    sig = build_cache_signature(
        source=source,
        split=split,
        frame=frame,
        cameras=views or None,
        schema=LMDB_SCHEMA,
    )
    eval_fn = getattr(dataset, "eval_info", None)
    with LMDBShardWriter(
        out_split_root,
        source=source,
        split=split,
        shard_size=shard_size,
        cache_signature=sig,
        overwrite=overwrite,
    ) as writer:
        for idx in range(len(dataset)):
            features, targets, token = dataset[idx]
            img_map = {}
            if embed_images and isinstance(features.get("cameras"), list):
                for cam in features["cameras"]:
                    path = cam.get("path")
                    if path and Path(path).is_file():
                        img_map[str(cam["view"])] = _image_to_encoded_bytes(Path(path))
                    elif "image" in cam:
                        img_map[str(cam["view"])] = _image_to_encoded_bytes(cam["image"])
            clip_id = str(features.get("stream_id") or "")
            ts_us = int(round(float(features.get("timestamp", 0.0)) * 1e6)) if features.get("timestamp") else 0
            eval_data = eval_fn(token) if callable(eval_fn) else None
            writer.write_sample(
                str(token),
                features,
                targets,
                eval_data=eval_data,
                image_bytes=img_map or None,
                clip_id=clip_id,
                frame_idx=idx,
                timestamp_us=ts_us,
            )
    return out_split_root / "index.json"


def _cmd_pack(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m drivevla cache pack",
        description="Pack an existing dataset cache into unified drivevla.lmdb shards.",
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=("external", "gz", "navsim", "nuscenes", "b2d", "physicalai", "lead"),
        help="Input cache/source family",
    )
    parser.add_argument("--input", required=True, type=Path, help="Source cache root or info_dir")
    parser.add_argument("--output", required=True, type=Path, help="Destination LMDB cache root (writes <output>/<split>/)")
    parser.add_argument("--split", default="train", help="Split name (e.g. train, val, test)")
    parser.add_argument("--data-root", type=Path, default=None, help="Raw dataset root (required for nuscenes/b2d)")
    parser.add_argument("--path-root", type=Path, default=None, help="Optional path_root for nuScenes")
    parser.add_argument("--occ-root", type=Path, default=None, help="Optional occupancy label root")
    parser.add_argument("--frame", choices=("ego", "lidar"), default="lidar", help="Coordinate frame for nuscenes/b2d")
    parser.add_argument("--version", default="v1.0-trainval", help="nuScenes version")
    parser.add_argument("--embed-images", action="store_true", help="Embed camera image bytes inside LMDB shards")
    parser.add_argument("--shard-size", type=int, default=4096, help="Samples per LMDB shard")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing LMDB split")
    args = parser.parse_args(list(argv))

    from drivevla.data.lmdb_store import pack_external_cache_to_lmdb, pack_gz_cache_to_lmdb

    out_split = args.output.expanduser().resolve() / args.split
    if args.source in ("external", "physicalai", "lead"):
        src_name = args.source if args.source != "external" else args.input.name
        idx_path = pack_external_cache_to_lmdb(
            args.input,
            src_name,
            args.split,
            out_split,
            embed_images=bool(args.embed_images or args.source in ("physicalai", "lead")),
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )
    elif args.source in ("gz", "navsim"):
        idx_path = pack_gz_cache_to_lmdb(
            args.input,
            out_split,
            source=args.source,
            split=args.split,
            embed_images=bool(args.embed_images),
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )
    elif args.source == "nuscenes":
        from drivevla.data.nuscenes import NuScenesSource

        pkl = args.input / f"nuscenes_infos_{args.split}.pkl"
        ds = NuScenesSource(
            str(pkl),
            path_root=str(args.path_root or ""),
            data_root=str(args.data_root or ""),
            version=args.version,
            occ_root=str(args.occ_root) if args.occ_root else None,
            frame=args.frame,
        )
        idx_path = _pack_indexable_source(
            ds,
            out_split,
            source="nuscenes",
            split=args.split,
            frame=args.frame,
            embed_images=bool(args.embed_images),
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )
    elif args.source == "b2d":
        if args.data_root is None:
            parser.error("--data-root is required when --source b2d")
        from drivevla.data.bench2drive import Bench2DriveSource

        pkl = args.input / f"b2d_infos_{args.split}.pkl"
        map_pkl = args.input / "b2d_map_infos.pkl"
        ds = Bench2DriveSource(
            str(pkl),
            str(map_pkl),
            str(args.data_root),
            ["Broken", "Solid", "SolidSolid", "Center"],
            bev_filter=args.split != "train",
            frame=args.frame,
        )
        idx_path = _pack_indexable_source(
            ds,
            out_split,
            source="b2d",
            split=args.split,
            frame=args.frame,
            embed_images=bool(args.embed_images),
            shard_size=args.shard_size,
            overwrite=args.overwrite,
        )
    else:
        parser.error(f"Unsupported pack source {args.source!r}")
    print(f"Packed {args.source}/{args.split} -> {idx_path}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m drivevla cache",
        description="Unified DriveVLA cache conversion, packing, and statistics CLI.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("pack", add_help=False, help="Pack existing caches into unified drivevla.lmdb shards")
    sub.add_parser("convert-physicalai", add_help=False, help="Convert PhysicalAI-AV SDK clips to drivevla.lmdb")
    sub.add_parser("convert-lead", add_help=False, help="Convert LEAD 123D Arrow logs to drivevla.lmdb")
    sub.add_parser("convert-infos", add_help=False, help="Run vendored nuScenes/VAD/Bench2Drive info converters")
    sub.add_parser("stats", add_help=False, help="Compute action/trajectory normalization statistics")

    if not args_list or args_list[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    action, rest = args_list[0], args_list[1:]
    if action == "pack":
        return _cmd_pack(rest)
    if action == "convert-physicalai":
        from drivevla.tools.convert_physicalai import main as fn
        sys.argv = ["convert_physicalai.py", *rest]
        fn()
        return 0
    if action == "convert-lead":
        from drivevla.tools.convert_lead import main as fn
        sys.argv = ["convert_lead.py", *rest]
        fn()
        return 0
    if action == "convert-infos":
        from drivevla.tools.convert import main as fn
        sys.argv = ["convert.py", *rest]
        fn()
        return 0
    if action == "stats":
        from drivevla.tools.data_stats import main as fn
        sys.argv = ["data_stats.py", *rest]
        return int(fn() or 0)
    parser.error(f"unknown cache action {action!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
