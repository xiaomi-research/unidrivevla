"""Runs the vendored info converters (tools/data_converter/) unchanged apart from their origin header.
Needs mmcv (no CUDA ops), nuscenes-devkit, pyquaternion, shapely and opencv. The VAD temporal converter
also needs mmdet3d. Image paths in the infos are relative to the working directory (nuScenes) or to
--data-root (Bench2Drive).

  python tools/convert.py nuscenes -- \
      --root-path ./data/nuscenes --canbus ./data/nuscenes --version v1.0 \
      --out-dir ./data/infos --extra-tag nuscenes
  python tools/convert.py vad -- \
      --root-path ./data/nuscenes --canbus ./data/nuscenes --version v1.0 \
      --out-dir ./data/infos --extra-tag vad_nuscenes
  python tools/convert.py b2d --data-root DATA --map-root MAPS --out-dir INFOS \
      --train CLIP ... --val CLIP ...

--code DIR uses a checkout of the official tree instead of the vendored copies (the nuScenes root, or the
Bench2Drive root). Omit it to use tools/data_converter/.

nuscenes: nuscenes_converter.py imports projects.mmdet3d_plugin.datasets.map_utils, and the package __init__
files above it in the official tree import the model stack. Those packages are registered empty, and
map_utils is the vendored copy, so only map_utils loads. The trainer reads nuscenes_infos_{train,val}.pkl
from this converter (--version v1.0 appends -trainval and writes both splits). vad writes
{extra-tag}_infos_temporal_{train,val}.pkl; the current loader does not read those. b2d:
bench2drive_converter.py's __main__ only builds the map (its info calls are commented out) and reads a split
file of the base dataset; this calls generate_infos on the given clips (DATA/v1/CLIP), then generate_map.
"""

import argparse
import os
from pathlib import Path
import pickle
import runpy
import sys
from tempfile import TemporaryDirectory
import types

VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_converter")


def _stub_map_utils(datasets_path: str) -> None:
    """Empty stand-ins for projects.mmdet3d_plugin.datasets, whose real __init__ imports the model stack.
    map_utils is loaded from datasets_path (the vendored directory, which contains map_utils/)."""
    for name in ("projects", "projects.mmdet3d_plugin", "projects.mmdet3d_plugin.datasets"):
        package = types.ModuleType(name)
        package.__path__ = [datasets_path] if name.endswith("datasets") else []
        sys.modules[name] = package


def _install_mmcv_fallback_if_missing() -> None:
    """Install a minimal stdlib mmcv shim when mmcv is absent (e.g. Python 3.10+/PyTorch 2.6).

    The vendored `nuscenes_converter.py` only uses `dump`, `load`, `is_filepath`,
    `check_file_exist`, `mkdir_or_exist`, and `track_iter_progress`.
    """
    try:
        import mmcv  # noqa: F401
        return
    except ImportError:
        pass

    import json

    shim = types.ModuleType("mmcv")

    def _dump(obj, file, file_format=None, **kwargs):
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fmt = file_format or path.suffix.lstrip(".").lower()
        if fmt in ("pkl", "pickle"):
            with path.open("wb") as stream:
                pickle.dump(obj, stream, **kwargs)
        elif fmt == "json":
            with path.open("w", encoding="utf-8") as stream:
                json.dump(obj, stream, **kwargs)
        else:
            raise ValueError(f"Unsupported mmcv fallback dump format: {fmt!r}")

    def _load(file, file_format=None, **kwargs):
        path = Path(file)
        fmt = file_format or path.suffix.lstrip(".").lower()
        if fmt in ("pkl", "pickle"):
            with path.open("rb") as stream:
                return pickle.load(stream, **kwargs)
        if fmt == "json":
            with path.open("r", encoding="utf-8") as stream:
                return json.load(stream, **kwargs)
        raise ValueError(f"Unsupported mmcv fallback load format: {fmt!r}")

    def _check_file_exist(filename, msg_tmpl='file "{}" does not exist'):
        if not os.path.isfile(filename):
            raise FileNotFoundError(msg_tmpl.format(filename))

    def _track_iter_progress(tasks, *_, **__):
        try:
            from tqdm import tqdm
            return tqdm(tasks)
        except ImportError:
            return tasks

    shim.dump = _dump
    shim.load = _load
    shim.is_filepath = lambda x: isinstance(x, (str, os.PathLike))
    shim.check_file_exist = _check_file_exist
    shim.mkdir_or_exist = lambda d: os.makedirs(os.path.expanduser(d), exist_ok=True)
    shim.track_iter_progress = _track_iter_progress
    sys.modules["mmcv"] = shim


def _maybe_prepare_canbus_dir(rest: list) -> tuple:
    """When `--allow-missing-canbus` is set and `<canbus>/can_bus` is absent (e.g. official v1.0-mini.tgz),
    create an empty temporary `can_bus/` folder so `NuScenesCanBus` instantiates and `get_ego_status()`
    gracefully falls back to zero ego status."""
    allow_missing = "--allow-missing-canbus" in rest
    cleaned = [item for item in rest if item != "--allow-missing-canbus"]
    if not allow_missing:
        return cleaned, None
    canbus_idx = None
    for idx, tok in enumerate(cleaned):
        if tok == "--canbus" and idx + 1 < len(cleaned):
            canbus_idx = idx + 1
            break
    if canbus_idx is None:
        return cleaned, None
    canbus_root = Path(cleaned[canbus_idx])
    if (canbus_root / "can_bus").is_dir():
        return cleaned, None
    temp_dir = TemporaryDirectory(prefix="drivevla-empty-canbus-")
    (Path(temp_dir.name) / "can_bus").mkdir(parents=True, exist_ok=True)
    cleaned[canbus_idx] = temp_dir.name
    return cleaned, temp_dir


def _patch_matplotlib_legacy_styles() -> None:
    """Compatibility shim for nuscenes-devkit map_api.py on matplotlib >= 3.8 ('seaborn-whitegrid' renamed)."""
    try:
        import matplotlib.style as mpl_style
    except ImportError:
        return
    if "seaborn-whitegrid" in getattr(mpl_style, "available", ()):
        return
    orig_use = mpl_style.use

    def _compat_use(style):
        if style == "seaborn-whitegrid":
            fallback = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in mpl_style.available else "default"
            return orig_use(fallback)
        return orig_use(style)

    mpl_style.use = _compat_use


def _maybe_stub_missing_map_expansion(rest: list) -> list:
    """When `--allow-missing-map-expansion` is set and `<root-path>/maps/expansion` is absent
    (e.g. official v1.0-mini.tgz without the separate map expansion zip), stub `NuscMapExtractor`
    so `nuscenes_converter.py` emits empty `map_annos` instead of failing."""
    allow_missing = "--allow-missing-map-expansion" in rest
    cleaned = [item for item in rest if item != "--allow-missing-map-expansion"]
    if not allow_missing:
        return cleaned
    root_path = None
    for idx, tok in enumerate(cleaned):
        if tok == "--root-path" and idx + 1 < len(cleaned):
            root_path = Path(cleaned[idx + 1])
            break
    if root_path is not None and (root_path / "maps" / "expansion").is_dir():
        return cleaned

    map_mod = types.ModuleType("projects.mmdet3d_plugin.datasets.map_utils.nuscmap_extractor")

    class _EmptyNuscMapExtractor:
        def __init__(self, data_root, roi_size):
            self.roi_size = roi_size

        def get_map_geom(self, location, translation, rotation):
            return {"ped_crossing": [], "divider": [], "boundary": []}

    map_mod.NuscMapExtractor = _EmptyNuscMapExtractor
    pkg = types.ModuleType("projects.mmdet3d_plugin.datasets.map_utils")
    pkg.__path__ = []
    pkg.nuscmap_extractor = map_mod
    sys.modules["projects.mmdet3d_plugin.datasets.map_utils"] = pkg
    sys.modules["projects.mmdet3d_plugin.datasets.map_utils.nuscmap_extractor"] = map_mod
    return cleaned


def nuscenes(args, rest) -> None:
    _install_mmcv_fallback_if_missing()
    _patch_matplotlib_legacy_styles()
    cleaned_rest, temp_canbus = _maybe_prepare_canbus_dir(list(rest))
    try:
        if args.code:
            code = os.path.abspath(args.code)
            sys.path.insert(0, code)
            converter = os.path.join(code, "tools", "data_converter", "nuscenes_converter.py")
            datasets_path = os.path.join(code, "projects", "mmdet3d_plugin", "datasets")
            for name in ("projects", "projects.mmdet3d_plugin", "projects.mmdet3d_plugin.datasets"):
                package = types.ModuleType(name)
                package.__path__ = [os.path.join(code, *name.split("."))]
                sys.modules[name] = package
        else:
            converter = os.path.join(VENDOR, "nuscenes_converter.py")
            _stub_map_utils(VENDOR)
        cleaned_rest = _maybe_stub_missing_map_expansion(cleaned_rest)
        sys.argv = ["nuscenes_converter.py", "nuscenes", *cleaned_rest]
        runpy.run_path(converter, run_name="__main__")
    finally:
        if temp_canbus is not None:
            temp_canbus.cleanup()


def vad(args, rest) -> None:
    if args.code:
        code = os.path.abspath(args.code)
        sys.path.insert(0, code)
        converter = os.path.join(code, "tools", "data_converter", "vad_nuscenes_converter.py")
    else:
        converter = os.path.join(VENDOR, "vad_nuscenes_converter.py")
    sys.argv = ["vad_nuscenes_converter.py", "nuscenes", *rest]
    runpy.run_path(converter, run_name="__main__")


def b2d(args) -> None:
    if args.code:
        sys.path.insert(0, os.path.join(os.path.abspath(args.code), "tools", "data_converter"))
    else:
        sys.path.insert(0, VENDOR)
    import bench2drive_converter as converter

    converter.DATAROOT, converter.MAP_ROOT, converter.OUT_DIR = args.data_root, args.map_root, args.out_dir
    os.makedirs(args.out_dir, exist_ok=True)
    for split, clips in (("train", args.train), ("val", args.val)):
        converter.process_list = []  # generate_infos appends its workers to this module global
        converter.generate_infos([f"v1/{clip}" for clip in clips], max(1, min(args.workers, len(clips))), split, "tmp_data")
    converter.generate_map(args.map_root)


def navsim2_metadata(source: Path, output: Path) -> None:
    """Copy trusted synthetic scene pickles with the pinned v2.0 metadata spelling."""
    files = sorted(source.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no synthetic scene pickles in {source}")
    if output.exists():
        raise FileExistsError(f"refusing to reuse NAVSIM metadata output {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    old, new = "corresponding_orignal_scene", "corresponding_original_scene"
    with TemporaryDirectory(prefix="navsim2-metadata-", dir=output.parent) as temp:
        staged = Path(temp) / "scenes"
        staged.mkdir()
        for path in files:
            with path.open("rb") as stream:
                scene = pickle.load(stream)
            meta = scene["scene_metadata"]
            if new in meta:
                value = meta.pop(new)
                if old in meta and meta[old] != value:
                    raise ValueError(f"conflicting original-scene metadata in {path}")
                meta[old] = value
            with (staged / path.name).open("xb") as stream:
                pickle.dump(scene, stream, protocol=pickle.HIGHEST_PROTOCOL)
        staged.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="source", required=True)
    nus = sub.add_parser("nuscenes")
    nus.add_argument("--code", default="", help="official Code/nuScenes; default: tools/data_converter")
    temporal = sub.add_parser("vad")
    temporal.add_argument("--code", default="", help="official Code/nuScenes; default: tools/data_converter")
    bench = sub.add_parser("b2d")
    bench.add_argument("--code", default="", help="official Code/Bench2Drive; default: tools/data_converter")
    bench.add_argument("--data-root", required=True)
    bench.add_argument("--map-root", required=True)
    bench.add_argument("--out-dir", required=True)
    bench.add_argument("--train", nargs="+", required=True)
    bench.add_argument("--val", nargs="+", required=True)
    bench.add_argument("--workers", type=int, default=4)
    nav = sub.add_parser("navsim2-metadata", help="copy trusted synthetic scenes for the pinned NAVSIM v2.0 devkit")
    nav.add_argument("--data-root", type=Path, required=True)
    nav.add_argument("--out-dir", type=Path, required=True)
    args, rest = parser.parse_known_args()
    rest = [r for r in rest if r != "--"]
    if args.source == "nuscenes":
        nuscenes(args, rest)
    elif args.source == "vad":
        vad(args, rest)
    elif args.source == "navsim2-metadata":
        if rest:
            parser.error("unexpected navsim2-metadata arguments: " + " ".join(rest))
        navsim2_metadata(args.data_root, args.out_dir)
    else:
        b2d(args)


if __name__ == "__main__":
    main()
