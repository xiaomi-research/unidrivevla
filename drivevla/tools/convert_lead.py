"""Offline converter for LEAD-main's official 123D Arrow logs.

Use LEAD main's Python 3.10 environment with its pinned py123d v0.7.0. The explicit log list is the split boundary;
provide disjoint lists for train/val/test. No CARLA process, simulator, download, or training dependency is used.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_log_names(path):
    with open(path, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
    if not names or len(set(names)) != len(names):
        raise ValueError("log list must be nonempty and contain no duplicate names")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="LEAD data root containing logs/ and maps/")
    parser.add_argument("--cache-root", required=True, help="canonical output root; existing split is an error")
    parser.add_argument("--log-list", required=True, help="explicit local text file of disjoint LEAD log names")
    parser.add_argument("--scene-split", action="append", default=None,
                        help="py123d split directory, repeat for multiple; default: normal_view")
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--max-samples", type=int, default=0, help="optional positive limit for a local smoke cache")
    parser.add_argument("--plausibility-filter", action="store_true",
                        help="drop frames failing physical plausibility checks (speed jumps / route kinks)")
    parser.add_argument("--plausibility-report", type=Path, default=None,
                        help="optional JSON path to write physical plausibility filter statistics")
    parser.add_argument("--format", choices=("lmdb", "legacy"), default="lmdb",
                        help="output storage format (default: unified drivevla.lmdb)")
    parser.add_argument("--no-embed-images", action="store_true",
                        help="store external image paths only instead of embedding JPEG bytes in LMDB")
    parser.add_argument("--shard-size", type=int, default=4096, help="samples per LMDB shard")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output split")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        parser.error("official LEAD main pins Python 3.10; run this converter in that separate environment")
    if args.max_samples < 0:
        parser.error("--max-samples must be >= 0")

    try:
        from lead.log_reader import SceneLoader
        from py123d.api.scene.scene_filter import SceneFilter
    except ImportError as exc:
        raise SystemExit("run with the official LEAD main and its pinned py123d v0.7.0 installed") from exc

    from drivevla.data.lead import (HISTORY_INTERVAL_TICKS, HORIZON, LEAD_CAMERA_VIEWS, TARGET_INTERVAL_TICKS,
                                       TARGET_INTERVAL_US, TICK_US, exact_label_origin, lead_sample)
    from drivevla.data.external import ExternalCacheWriter
    from drivevla.data.cache_manifest import build_cache_signature
    from drivevla.data.lmdb_store import LMDB_SCHEMA, LMDBShardWriter

    log_names = read_log_names(args.log_list)
    future_ticks = [i * TARGET_INTERVAL_TICKS for i in range(1, HORIZON + 1)]
    scene_filter = SceneFilter(split_names=args.scene_split or ["normal_view"], log_names=log_names,
                               history_num_iterations=3 * HISTORY_INTERVAL_TICKS,
                               future_num_iterations=HORIZON * TARGET_INTERVAL_TICKS)
    loader = SceneLoader(data_root=Path(args.data_root).expanduser(), scene_filter=scene_filter,
                         perturbation_probability=0.0,
                         past_tick_ages=tuple(range(3 * HISTORY_INTERVAL_TICKS + 1)),
                         tick_duration_us=TICK_US, read_lidar_sweeps=False, read_radar_sweeps=False,
                         read_semantic_cameras=False, read_depth_cameras=False, read_map_api=False)
    if not len(loader):
        raise SystemExit("LEAD SceneLoader returned no camera-anchored scenes for the requested log list")

    written = skipped = 0
    plausibility_stats = {
        "total": 0, "kept": 0, "dropped": 0,
        "reasons": {"non_finite": 0, "non_increasing_timestamp": 0, "speed_jump": 0, "route_kink": 0},
    }
    if args.plausibility_filter:
        from drivevla.tools.data_converter.plausibility import check_sample_plausibility, write_plausibility_report
    use_lmdb = args.format == "lmdb"
    if use_lmdb:
        sig = build_cache_signature(
            source="lead",
            split=args.split,
            frame="ego",
            horizon=HORIZON,
            pose_interval=TARGET_INTERVAL_US / 1e6,
            sample_interval_us=TARGET_INTERVAL_US,
            cameras=list(LEAD_CAMERA_VIEWS),
            schema=LMDB_SCHEMA,
        )
        writer_ctx = LMDBShardWriter(
            Path(args.cache_root).expanduser() / args.split,
            source="lead",
            split=args.split,
            shard_size=args.shard_size,
            cache_signature=sig,
            overwrite=args.overwrite,
        )
    else:
        writer_ctx = ExternalCacheWriter(args.cache_root, "lead", args.split,
                                         sample_interval_us=TARGET_INTERVAL_US, target_horizon=HORIZON)

    with writer_ctx as writer:
        for index in range(len(loader)):
            if args.max_samples and written >= args.max_samples:
                break
            try:
                scene_data = loader[index]  # normal view only; all camera inputs are 4Hz anchor frames
                log_name = str(scene_data.log_metadata.log_name)
                future = loader.read_future_ego_states(index, future_ticks)
                label_origin_pose = exact_label_origin(scene_data)
                features, targets, assets = lead_sample(scene_data, future, log_name,
                                                        label_origin_pose=label_origin_pose)
                if args.plausibility_filter:
                    plausibility_stats["total"] += 1
                    ok, reasons = check_sample_plausibility(
                        targets.get("trajectory"), TARGET_INTERVAL_US / 1e6,
                        history_xy=features.get("history_trajectory"),
                        route_xy=targets.get("route"),
                        trajectory_mask=targets.get("trajectory_mask"),
                    )
                    if not ok:
                        plausibility_stats["dropped"] += 1
                        for reason in reasons:
                            plausibility_stats["reasons"][reason] = plausibility_stats["reasons"].get(reason, 0) + 1
                        skipped += 1
                        continue
                    plausibility_stats["kept"] += 1
                ts_us = int(scene_data.cameras[0].timestamp.time_us)
                token = f"{log_name}:{ts_us}"
                if use_lmdb:
                    img_bytes = {}
                    if not args.no_embed_images:
                        for cam in features["cameras"]:
                            rel = cam.get("path", "")
                            key = rel[7:] if rel.startswith("assets/") else rel
                            if key in assets:
                                img_bytes[str(cam["view"])] = assets[key]
                    writer.write_sample(
                        token,
                        features,
                        targets,
                        image_bytes=img_bytes or None,
                        clip_id=log_name,
                        frame_idx=written,
                        timestamp_us=ts_us,
                    )
                else:
                    writer.write_sample(token, features, targets, assets)
                written += 1
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                skipped += 1
                print(f"skip LEAD sample {index}: {exc}")
    if args.plausibility_filter and args.plausibility_report is not None:
        write_plausibility_report(plausibility_stats, args.plausibility_report)
    if not written:
        raise SystemExit(f"no samples converted (skipped={skipped}); inspect the selected logs and SDK version")
    out_dir = (Path(args.cache_root).expanduser() / args.split if use_lmdb
               else Path(args.cache_root).expanduser() / "splits" / args.split)
    print(f"LEAD {args.split}: wrote {written}, skipped {skipped} into {out_dir}")


if __name__ == "__main__":
    main()
