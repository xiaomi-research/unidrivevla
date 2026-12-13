"""Ultra-thin unified CLI entrypoint (``python -m drivevla <subcommand> ...``).

Core subcommands (unified across DriveVLA repos):
- ``train``: Hydra trainer (forwards args to ``drivevla.train``)
- ``eval``: Standalone multi-benchmark / multi-seed / ensemble evaluator
- ``infer``: Hydra inference (forwards args to ``drivevla.infer``)
- ``serve``: Closed-loop policy server (``neuroncap``, ``alpasim``, or ``lead``)
- ``cache``: Unified ``drivevla.lmdb`` cache packing, conversion, and statistics

Standalone developer tools live directly as package modules:
``python -m drivevla.tools.verify``, ``python -m drivevla.tools.soup_checkpoints``,
``python -m drivevla.vis.report``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SUBCOMMANDS = ("train", "eval", "infer", "serve", "cache")
VALID_NAVSIM_TREES = ("1.1", "2.0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m drivevla",
        description="Unified DriveVLA CLI (YAML-first; no hardcoded Python recipes).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "train",
        add_help=False,
        help="Run Hydra trainer (supports --navsim-tree {1.1,2.0}, --print-config, --check-only + Hydra overrides)",
    )
    sub.add_parser(
        "infer",
        add_help=False,
        help="Run Hydra inference (supports --navsim-tree {1.1,2.0} + Hydra overrides)",
    )
    sub.add_parser("serve", add_help=False, help="Serve closed-loop policy (NeuroNCAP HTTP, AlpaSim gRPC, or LEAD HTTP)")
    sub.add_parser("cache", add_help=False, help="Pack, convert, or inspect unified drivevla.lmdb caches")

    p_eval = sub.add_parser("eval", help="Standalone multi-benchmark / multi-seed / ensemble evaluation runner")
    p_eval.add_argument("--checkpoint", "-c", nargs="+", required=True, help="One or more checkpoint paths")
    p_eval.add_argument("--benchmarks", "-b", nargs="+", required=True, help="Registered evaluator names")
    p_eval.add_argument("--output-dir", "-o", required=True, help="Directory for summary.json, summary.md, and eval outputs")
    p_eval.add_argument("--config", "--training-config", dest="config", default=None,
                        help="Explicit YAML config path (overrides checkpoint auto-discovery)")
    p_eval.add_argument("--vlm-path", default=None, help="Optional override for relocated Qwen-VL backbone directory")
    p_eval.add_argument("--navsim-tree", default=None, choices=VALID_NAVSIM_TREES,
                        help="Select vendored NAVSIM devkit tree (1.1 or 2.0)")
    p_eval.add_argument("--ensemble", action="store_true", help="Average predicted trajectories across checkpoints")
    p_eval.add_argument("--html-report", action="store_true", help="Also generate Worst-K report.html in output-dir")
    p_eval.add_argument("--no-strict-contract", action="store_true", help="Skip strict runtime contract validation")
    p_eval.add_argument("--require-cache-manifest", action="store_true",
                        help="Fail if a referenced cache directory lacks a valid cache_manifest.json")
    p_eval.add_argument("--allow-agent-override", action="append", default=[],
                        help="Allow additional locked agent.* override key(s) during checkpoint config replay")
    p_eval.add_argument("overrides", nargs="*", help="Safe dotlist overrides (e.g. evaluator.navsim.split=navtest)")
    return parser


def parse_hydra_cli_flags(
    rest: Sequence[str],
    *,
    allow_preflight: bool = False,
) -> Tuple[Optional[str], bool, bool, List[str]]:
    """Parse optional CLI flags (--navsim-tree, --print-config, --check-only) while preserving Hydra overrides."""
    navsim_tree: Optional[str] = None
    print_config = False
    check_only = False
    forwarded: List[str] = []
    items = list(rest)
    idx = 0
    while idx < len(items):
        tok = items[idx]
        if tok == "--":
            forwarded.extend(items[idx + 1:])
            break
        if tok == "--navsim-tree":
            if idx + 1 >= len(items):
                raise ValueError("--navsim-tree requires a value ('1.1' or '2.0')")
            navsim_tree = items[idx + 1]
            idx += 2
            continue
        if tok.startswith("--navsim-tree="):
            navsim_tree = tok.split("=", 1)[1]
            idx += 1
            continue
        if allow_preflight and tok == "--print-config":
            print_config = True
            idx += 1
            continue
        if allow_preflight and tok == "--check-only":
            check_only = True
            idx += 1
            continue
        forwarded.append(tok)
        idx += 1
    if navsim_tree is not None and navsim_tree not in VALID_NAVSIM_TREES:
        raise ValueError(f"--navsim-tree must be one of {VALID_NAVSIM_TREES}, got {navsim_tree!r}")
    return navsim_tree, print_config, check_only, forwarded


def _activate_navsim_tree(navsim_tree: Optional[str]) -> Optional[Path]:
    if navsim_tree is not None:
        os.environ["NAVSIM_TREE"] = navsim_tree
    from drivevla.navsim_devkit import ensure_navsim_on_path

    return ensure_navsim_on_path(navsim_tree)


def _compose_train_config(overrides: Sequence[str]) -> Any:
    """Compose drivevla/config/train.yaml + Hydra overrides without creating output dirs or touching GPUs."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = Path(__file__).resolve().parent / "config"
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="train", overrides=list(overrides))


def _format_config_yaml(cfg: Any) -> str:
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_yaml(cfg, resolve=False)
    except ImportError:
        pass
    try:
        import yaml

        return yaml.safe_dump(cfg, sort_keys=False)
    except ImportError:
        return json.dumps(cfg, indent=2, default=str)


def _run_train_print_config(overrides: Sequence[str], *, navsim_tree: Optional[str] = None) -> int:
    _activate_navsim_tree(navsim_tree)
    cfg = _compose_train_config(overrides)
    text = _format_config_yaml(cfg)
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _run_train_check_only(overrides: Sequence[str], *, navsim_tree: Optional[str] = None) -> int:
    from drivevla.contract import validate_runtime_contract
    from drivevla.navsim_preflight import is_navsim_active, run_navsim_preflight

    _activate_navsim_tree(navsim_tree)
    cfg = _compose_train_config(overrides)

    summary: Dict[str, Any] = {
        "ok": True,
        "mode": "train",
        "contract": {"ok": True, "warnings": []},
        "navsim_preflight": None,
    }
    try:
        warnings = validate_runtime_contract(cfg, mode="train")
        summary["contract"]["warnings"] = list(warnings or [])
    except Exception as exc:
        summary["ok"] = False
        summary["contract"]["ok"] = False
        summary["contract"]["error"] = f"{type(exc).__name__}: {exc}"

    if is_navsim_active(cfg):
        preflight = run_navsim_preflight(cfg)
        summary["navsim_preflight"] = preflight
        if not preflight.get("ok", False):
            summary["ok"] = False

    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["ok"] else 1


def _dispatch_hydra(
    module_name: str,
    run_kind: str,
    rest: List[str],
    *,
    navsim_tree: Optional[str] = None,
) -> int:
    from drivevla.run_paths import prepare_run_paths

    if navsim_tree is not None:
        os.environ["NAVSIM_TREE"] = navsim_tree
    prepare_run_paths(run_kind, rest)
    _activate_navsim_tree(navsim_tree)
    sys.argv = [f"drivevla/{run_kind}.py", *rest]
    mod = __import__(module_name, fromlist=["main"])
    mod.main()
    return 0


def _parse_serve_protocol(rest: Sequence[str]) -> Tuple[str, List[str]]:
    """Extract optional ``--protocol <name>`` / ``--protocol=<name>`` from any position in serve args."""
    protocol = "neuroncap"
    forwarded: List[str] = []
    items = list(rest)
    idx = 0
    while idx < len(items):
        tok = items[idx]
        if tok == "--":
            forwarded.extend(items[idx:])
            break
        if tok == "--protocol":
            if idx + 1 >= len(items):
                raise ValueError("--protocol requires a value ('neuroncap', 'alpasim', or 'lead')")
            protocol = items[idx + 1].strip().lower()
            idx += 2
            continue
        if tok.startswith("--protocol="):
            protocol = tok.split("=", 1)[1].strip().lower()
            idx += 1
            continue
        forwarded.append(tok)
        idx += 1
    return protocol, forwarded


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0

    cmd = args_list[0]
    rest = args_list[1:]
    if cmd not in SUBCOMMANDS:
        build_parser().error(f"unknown command {cmd!r}; expected one of {', '.join(SUBCOMMANDS)}")

    if cmd == "train":
        try:
            navsim_tree, print_config, check_only, forwarded = parse_hydra_cli_flags(rest, allow_preflight=True)
        except ValueError as exc:
            build_parser().error(str(exc))
        if print_config:
            return _run_train_print_config(forwarded, navsim_tree=navsim_tree)
        if check_only:
            return _run_train_check_only(forwarded, navsim_tree=navsim_tree)
        return _dispatch_hydra("drivevla.train", "train", forwarded, navsim_tree=navsim_tree)
    if cmd == "infer":
        try:
            navsim_tree, _, _, forwarded = parse_hydra_cli_flags(rest, allow_preflight=False)
        except ValueError as exc:
            build_parser().error(str(exc))
        return _dispatch_hydra("drivevla.infer", "infer", forwarded, navsim_tree=navsim_tree)
    if cmd == "serve":
        try:
            protocol, forwarded = _parse_serve_protocol(rest)
        except ValueError as exc:
            build_parser().error(str(exc))
        if protocol == "alpasim":
            from drivevla.closedloop.alpasim import main as alpasim_main
            return int(alpasim_main(forwarded) or 0)
        if protocol == "lead":
            from drivevla.closedloop.lead_server import main as lead_main
            return int(lead_main(forwarded) or 0)
        if protocol != "neuroncap":
            build_parser().error(f"unknown serve protocol {protocol!r}; choose 'neuroncap', 'alpasim', or 'lead'")
        from drivevla.serve import main as serve_main
        serve_main(forwarded)
        return 0
    if cmd == "cache":
        from drivevla.tools.cache_pack import main as cache_main
        return int(cache_main(rest) or 0)

    parsed = build_parser().parse_args(args_list)
    benchmarks: List[str] = []
    for raw_b in parsed.benchmarks:
        for piece in str(raw_b).split(","):
            cleaned = piece.strip()
            if cleaned:
                benchmarks.append(cleaned)
    _activate_navsim_tree(parsed.navsim_tree)
    from drivevla.eval.runner import run_evaluation

    summary = run_evaluation(
        checkpoints=[Path(p) for p in parsed.checkpoint],
        benchmarks=benchmarks,
        output_dir=Path(parsed.output_dir),
        explicit_config=Path(parsed.config) if parsed.config else None,
        navsim_tree=parsed.navsim_tree,
        overrides=parsed.overrides,
        ensemble=bool(parsed.ensemble),
        strict_contract=not bool(parsed.no_strict_contract),
        require_cache_manifest=bool(parsed.require_cache_manifest),
        vlm_path=parsed.vlm_path,
        allow_agent_overrides=parsed.allow_agent_override,
        html_report=bool(parsed.html_report),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 1 if summary.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
