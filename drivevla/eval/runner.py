"""Unified standalone evaluation runner sharing the exact evaluators used during training.

Features:
  - Automatic checkpoint-adjacent `config.yaml` replay via `drivevla.config.replay`
    (zero manual architecture/profile flags; locks model/profile/norm fields across seeds)
  - Runs one or many registered benchmarks in a single invocation (`nuscenes`, `b2d`, `navsim`,
    `physicalai`, `lead`, `nuscenes_official`, ...)
  - Shares one `DistributedContext` and one loaded GPU policy per seed across all in-process
    evaluators, then releases GPU memory cleanly before launching subprocess evaluators on rank 0
  - Multi-seed evaluation (`--checkpoint seed0.safetensors seed1.safetensors ...`) with automatic `mean ± std`
  - Trajectory ensembling (`--ensemble`) for open-loop / NAVSIM evaluators with exact circular mean
    on heading (`arctan2(mean(sin), mean(cos))`)
  - Optional standalone HTML failure-case report via `drivevla.vis.report`
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("drivevla.eval.runner")


@dataclass
class _EvalHarness:
    """Minimal trainer-shaped view passed to in-process evaluators (`during_training`, `eval_loader`)."""

    cfg: Any
    args: Any
    ctx: Any
    agent: Any
    model: Any


def average_trajectories(per_model: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Average predicted trajectories across checkpoints with exact circular mean on heading.

    Supports both `(num_poses, 2)` `(x, y)` arrays and `(num_poses, >=3)` `(x, y, heading, ...)` arrays,
    as well as dict predictions carrying `"pred_traj"` (plus optional `"pred_route"` / `"pred_target_speed_scalar"`).
    """
    if not per_model:
        raise ValueError("Cannot ensemble zero prediction dictionaries")
    common_tokens = sorted(set.intersection(*(set(m.keys()) for m in per_model)))
    if not common_tokens:
        raise ValueError("Ensemble checkpoints produced no common sample tokens")

    def _avg_pose_array(arrays: Sequence[np.ndarray]) -> np.ndarray:
        stacked = np.stack([np.asarray(a, dtype=np.float64) for a in arrays], axis=0)
        if stacked.ndim != 3 or stacked.shape[-1] < 2:
            raise ValueError(f"Expected (T, >=2) trajectory arrays for ensembling, got shape {stacked.shape[1:]}")
        mean_xy = stacked[..., :2].mean(axis=0)
        if stacked.shape[-1] == 2:
            return mean_xy.astype(np.float32)
        headings = stacked[..., 2]
        mean_heading = np.arctan2(np.sin(headings).mean(axis=0), np.cos(headings).mean(axis=0))
        parts = [mean_xy, mean_heading[..., None]]
        if stacked.shape[-1] > 3:
            parts.append(stacked[..., 3:].mean(axis=0))
        return np.concatenate(parts, axis=-1).astype(np.float32)

    averaged: Dict[str, Any] = {}
    for token in common_tokens:
        first = per_model[0][token]
        if isinstance(first, Mapping):
            entry: Dict[str, Any] = {}
            for key in first.keys():
                if not all(isinstance(m[token], Mapping) and key in m[token] for m in per_model):
                    continue
                vals = [m[token][key] for m in per_model]
                if key == "pred_traj":
                    entry[key] = _avg_pose_array(vals)
                else:
                    stacked = np.stack([np.asarray(v, dtype=np.float64) for v in vals], axis=0)
                    mean_val = stacked.mean(axis=0)
                    entry[key] = float(mean_val.item()) if mean_val.ndim == 0 else mean_val.astype(np.float32)
            averaged[token] = entry
        else:
            averaged[token] = _avg_pose_array([m[token] for m in per_model])
    return averaged


def aggregate_seed_metrics(
    per_seed: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Compute per-benchmark, per-metric `mean`, sample `std`, and count `n` across seeds."""
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for seed_results in per_seed.values():
        if not isinstance(seed_results, Mapping):
            continue
        for bench, metrics in seed_results.items():
            if not isinstance(metrics, Mapping) or "error" in metrics:
                continue
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
                    grouped.setdefault(str(bench), {}).setdefault(str(key), []).append(float(value))

    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for bench, metric_map in grouped.items():
        summary[bench] = {}
        for key, values in metric_map.items():
            arr = np.asarray(values, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            summary[bench][key] = {"mean": mean, "std": std, "n": int(len(arr))}
    return summary


def format_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Render a compact GitHub-flavored Markdown summary table for `summary.md`."""
    lines = [
        "# UniDriveVLA Evaluation Summary",
        "",
        f"- **Mode**: `{summary.get('mode', 'single')}`",
        f"- **Benchmarks**: `{', '.join(summary.get('benchmarks', []))}`",
        f"- **Checkpoints**: {len(summary.get('checkpoints', []))}",
        "",
    ]
    aggregate = summary.get("aggregate_mean_std") or {}
    if aggregate:
        lines += [
            "| Benchmark | Metric | Score |",
            "| :--- | :--- | ---: |",
        ]
        for bench, metric_map in aggregate.items():
            for key, stats in metric_map.items():
                if int(stats.get("n", 1)) > 1:
                    cell = f"{stats['mean']:.4f} ± {stats['std']:.4f} (n={stats['n']})"
                else:
                    cell = f"{stats['mean']:.4f}"
                lines.append(f"| `{bench}` | `{key}` | {cell} |")
        lines.append("")
    errors = summary.get("errors") or []
    if errors:
        lines += ["## Errors", ""]
        for err in errors:
            lines.append(f"- `{err.get('seed', '')}` / `{err.get('benchmark', '')}`: {err.get('error', '')}")
        lines.append("")
    return "\n".join(lines)


def _release_model(model: Any) -> None:
    import torch

    if model is not None:
        for tensor in [*model.parameters(), *model.buffers()]:
            if tensor.device.type == "cuda" and not hasattr(tensor, "to_local"):
                tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_runtime_cfg(base_cfg: Any, ckpt: Path, vlm_path: Optional[str] = None) -> Any:
    from omegaconf import OmegaConf
    from drivevla.adapters import relocate_missing_assets

    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    OmegaConf.set_struct(cfg, False)
    if "agent" not in cfg or cfg.agent is None:
        raise ValueError("Replayed config is missing 'agent' section")
    cfg.agent.checkpoint_path = str(ckpt.expanduser().resolve())
    if "train_vlm" in cfg.agent:
        cfg.agent.train_vlm = False
    if "gradient_checkpointing" in cfg.agent:
        cfg.agent.gradient_checkpointing = False
    if vlm_path:
        cfg.agent.vlm_path = str(vlm_path)
    relocate_missing_assets(cfg.agent, explicit_vlm_path=vlm_path)
    cfg.agent._recursive_ = False
    return cfg


def _load_policy(seed_cfg: Any, ctx: Any, *, model_init_dtypes: bool = False) -> Tuple[Any, Any, Any]:
    from hydra.utils import instantiate
    from drivevla.adapters import initialize_for_inference
    from drivevla.distributed import parallelize
    from drivevla.train.args import TrainArgs

    args = TrainArgs.from_cfg(seed_cfg)
    agent = instantiate(seed_cfg.agent, _recursive_=False)
    if model_init_dtypes:
        # Matches infer.py / trainer.evaluate_checkpoint_in_model_dtypes contract:
        # keep model init dtypes and skip parallelize().
        initialize_for_inference(agent, restore_compute_dtypes=False)
        model = agent.to(ctx.device)
        return agent, model, args
    initialize_for_inference(agent)
    model = parallelize(agent, args, ctx, inference=True)
    return agent, model, args


def _is_in_process_benchmark(name: str, *, ensemble: bool = False, cfg: Any = None) -> bool:
    from drivevla.eval import EVALUATORS
    from drivevla.eval.navsim import NavsimEvaluator

    cls = EVALUATORS.get(name)
    if cls is None:
        return False
    if bool(getattr(cls, "in_process", False)):
        return True
    if issubclass(cls, NavsimEvaluator):
        if ensemble:
            return True
        if cfg is not None:
            try:
                from omegaconf import OmegaConf

                if bool(OmegaConf.select(cfg, "evaluator.navsim.final_in_process", default=False)
                        or OmegaConf.select(cfg, "evaluator.final_in_process", default=False)):
                    return True
            except Exception:
                pass
    return False


def _run_seeds(
    cfg: Any,
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    out_root: Path,
    *,
    vlm_path: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, str]], bool]:
    from drivevla.distributed import DistributedContext
    from drivevla.eval import build_evaluators

    seed_specs = [
        (
            "standalone" if len(checkpoints) == 1 else f"seed_{idx:02d}",
            out_root if len(checkpoints) == 1 else (out_root / f"seed_{idx:02d}"),
            ckpt,
        )
        for idx, ckpt in enumerate(checkpoints)
    ]
    per_seed: Dict[str, Dict[str, Any]] = {tag: {} for tag, _, _ in seed_specs}
    errors: List[Dict[str, str]] = []

    in_proc_names = [b for b in benchmarks if _is_in_process_benchmark(b, ensemble=False, cfg=cfg)]
    subproc_names = [b for b in benchmarks if b not in in_proc_names]

    is_main = int(os.environ.get("RANK", "0")) == 0

    # Phase A: run all in-process evaluators across all seeds under ONE DistributedContext.
    if in_proc_names:
        ctx = DistributedContext()
        is_main = ctx.is_main
        try:
            for tag, seed_dir, ckpt in seed_specs:
                seed_cfg = _make_runtime_cfg(cfg, ckpt, vlm_path=vlm_path)
                seed_cfg.evaluator.name = in_proc_names
                if is_main:
                    seed_dir.mkdir(parents=True, exist_ok=True)
                evaluators = build_evaluators(seed_cfg, seed_dir)
                reference = [e for e in evaluators if getattr(e, "use_model_init_dtypes", False)]
                ordinary = [e for e in evaluators if e not in reference]

                def _run_group(group: Sequence[Any], *, model_init_dtypes: bool) -> None:
                    import torch

                    if not group:
                        return
                    agent = model = None
                    prev_precision = torch.get_float32_matmul_precision() if model_init_dtypes else None
                    try:
                        agent, model, args = _load_policy(seed_cfg, ctx, model_init_dtypes=model_init_dtypes)
                        if model_init_dtypes:
                            torch.set_float32_matmul_precision("highest")
                        harness = _EvalHarness(cfg=seed_cfg, args=args, ctx=ctx, agent=agent, model=model)
                        for evaluator in group:
                            try:
                                evaluator.during_training(harness, ckpt, tag)
                                collected = evaluator.finish(ckpt) if is_main else []
                                if is_main and collected:
                                    _, metrics = collected[-1]
                                    per_seed[tag][evaluator.benchmark] = metrics
                                    if isinstance(metrics, Mapping) and "error" in metrics:
                                        errors.append({
                                            "seed": tag,
                                            "benchmark": evaluator.benchmark,
                                            "error": str(metrics["error"]),
                                        })
                            except Exception as exc:
                                logger.exception("in-process evaluator %s failed on %s", evaluator.benchmark, ckpt)
                                err = f"{type(exc).__name__}: {exc}"
                                if is_main:
                                    per_seed[tag][evaluator.benchmark] = {"error": err}
                                    errors.append({"seed": tag, "benchmark": evaluator.benchmark, "error": err})
                    finally:
                        if prev_precision is not None:
                            torch.set_float32_matmul_precision(prev_precision)
                        for evaluator in group:
                            evaluator.release()
                        _release_model(model)
                        _release_model(agent)
                        ctx.barrier()

                _run_group(ordinary, model_init_dtypes=False)
                _run_group(reference, model_init_dtypes=True)
        finally:
            ctx.close()

    # Phase B: after GPU memory and distributed context are released, run subprocess evaluators on rank 0.
    if subproc_names and is_main:
        for tag, seed_dir, ckpt in seed_specs:
            seed_cfg = _make_runtime_cfg(cfg, ckpt, vlm_path=vlm_path)
            seed_cfg.evaluator.name = subproc_names
            seed_dir.mkdir(parents=True, exist_ok=True)
            evaluators = build_evaluators(seed_cfg, seed_dir)
            for evaluator in evaluators:
                try:
                    evaluator.submit(ckpt, tag)
                    collected = evaluator.collect(block=True)
                    if not collected:
                        raise RuntimeError(f"evaluator {evaluator.benchmark} finished without results")
                    _, metrics = collected[-1]
                    per_seed[tag][evaluator.benchmark] = metrics
                    if isinstance(metrics, Mapping) and "error" in metrics:
                        errors.append({
                            "seed": tag,
                            "benchmark": evaluator.benchmark,
                            "error": str(metrics["error"]),
                        })
                except Exception as exc:
                    evaluator.cancel()
                    logger.exception("subprocess evaluator %s failed on %s", evaluator.benchmark, ckpt)
                    err = f"{type(exc).__name__}: {exc}"
                    per_seed[tag][evaluator.benchmark] = {"error": err}
                    errors.append({"seed": tag, "benchmark": evaluator.benchmark, "error": err})

    return per_seed, errors, is_main


def _run_ensemble(
    cfg: Any,
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    out_dir: Path,
    *,
    vlm_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, str]], bool]:
    import pickle
    from omegaconf import OmegaConf
    from drivevla.adapters import predict
    from drivevla.distributed import DistributedContext
    from drivevla.eval import build_evaluators
    from drivevla.eval.external import LEADEvaluator
    from drivevla.eval.navsim import POSE_INTERVAL_S, NavsimEvaluator
    from drivevla.eval.openloop import OpenLoopEvaluator
    from drivevla.eval.registry import fresh_eval_dir

    ens_cfg = _make_runtime_cfg(cfg, checkpoints[0], vlm_path=vlm_path)
    ens_cfg.evaluator.name = list(benchmarks)
    evaluators = build_evaluators(ens_cfg, out_dir)

    unsupported = [
        e.benchmark for e in evaluators
        if not isinstance(e, (OpenLoopEvaluator, NavsimEvaluator)) or getattr(e, "use_model_init_dtypes", False)
    ]
    if unsupported:
        raise ValueError(
            f"--ensemble averages planned trajectories and supports open-loop / navsim evaluators only; "
            f"unsupported benchmarks: {unsupported}"
        )

    per_bench_preds: Dict[str, List[Dict[str, Any]]] = {e.benchmark: [] for e in evaluators}
    results: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []
    ctx = DistributedContext()
    is_main = ctx.is_main
    last_agent = None
    try:
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        for idx, ckpt in enumerate(checkpoints):
            ckpt_cfg = _make_runtime_cfg(cfg, ckpt, vlm_path=vlm_path)
            agent = model = None
            try:
                agent, model, args = _load_policy(ckpt_cfg, ctx)
                last_agent = agent
                harness = _EvalHarness(cfg=ckpt_cfg, args=args, ctx=ctx, agent=agent, model=model)
                for evaluator in evaluators:
                    select_policy = getattr(agent, "policy_for_source", None)
                    source_name = getattr(evaluator, "source", "") or "navsim"
                    policy = select_policy(source_name) if callable(select_policy) else agent
                    steps = int(policy.trajectory_sampling.num_poses)
                    extra = ("pred_route", "pred_target_speed_scalar") if isinstance(evaluator, LEADEvaluator) else ()
                    preds = predict(harness.model, evaluator.eval_loader(harness), ctx, steps=steps, extra_keys=extra)
                    if is_main and preds is not None:
                        per_bench_preds[evaluator.benchmark].append(preds)
            finally:
                for evaluator in evaluators:
                    if not isinstance(evaluator, OpenLoopEvaluator) or idx + 1 < len(checkpoints):
                        evaluator.release()
                _release_model(model)
                if idx + 1 < len(checkpoints):
                    _release_model(agent)
                ctx.barrier()
                logger.info("ensemble member %d/%d finished (%s)", idx + 1, len(checkpoints), ckpt.name)

        if is_main:
            for evaluator in evaluators:
                if isinstance(evaluator, OpenLoopEvaluator):
                    try:
                        if evaluator.dataset is None:
                            from drivevla.data import LOADERS
                            source_cfg = OmegaConf.merge(
                                OmegaConf.create(),
                                evaluator.cfg,
                                OmegaConf.select(evaluator.section, "data_overrides") or {},
                            )
                            select_policy = getattr(last_agent, "policy_for_source", None)
                            policy = select_policy(evaluator.source) if callable(select_policy) else last_agent
                            evaluator.dataset = LOADERS[evaluator.source](source_cfg, policy, "val")
                        averaged = average_trajectories(per_bench_preds[evaluator.benchmark])
                        if evaluator.segmentation_path is not None and evaluator.segmentation is None:
                            from drivevla.eval.planning_metrics import load_nuscenes_segmentation
                            evaluator.segmentation = load_nuscenes_segmentation(str(evaluator.segmentation_path))
                        if isinstance(evaluator, LEADEvaluator):
                            from drivevla.eval.external import lead_extra_metrics
                            traj_samples = [
                                (tok, p["pred_traj"] if isinstance(p, Mapping) else p, evaluator.dataset.eval_info(tok))
                                for tok, p in averaged.items()
                            ]
                            raw_samples = [(tok, p, evaluator.dataset.eval_info(tok)) for tok, p in averaged.items()]
                            metrics = evaluator.score(traj_samples)
                            for key, val in lead_extra_metrics(raw_samples).items():
                                metrics[f"{evaluator.source}/{key}"] = val
                        else:
                            samples = [(tok, poses, evaluator.dataset.eval_info(tok)) for tok, poses in averaged.items()]
                            metrics = evaluator.score(samples)
                        bench_dir = fresh_eval_dir(evaluator.root, "ensemble")
                        (bench_dir / f"{evaluator.source}_metrics.json").write_text(
                            json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8",
                        )
                        results[evaluator.benchmark] = metrics
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                        results[evaluator.benchmark] = {"error": err}
                        errors.append({"seed": "ensemble", "benchmark": evaluator.benchmark, "error": err})
                    finally:
                        evaluator.release()
    finally:
        _release_model(last_agent)
        ctx.close()

    if is_main:
        for evaluator in evaluators:
            if isinstance(evaluator, NavsimEvaluator):
                try:
                    from navsim.common.dataclasses import Trajectory
                    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

                    averaged = average_trajectories(per_bench_preds[evaluator.benchmark])
                    bench_dir = fresh_eval_dir(evaluator.root, "ensemble")
                    trajectories = {
                        tok: Trajectory(
                            np.asarray(poses, dtype=np.float32),
                            TrajectorySampling(num_poses=len(poses), interval_length=POSE_INTERVAL_S),
                        )
                        for tok, poses in averaged.items()
                    }
                    traj_path = bench_dir / "trajectories.pkl"
                    with open(traj_path, "wb") as stream:
                        pickle.dump(trajectories, stream)
                    env = {**evaluator.child_env(), "CUDA_VISIBLE_DEVICES": ""}
                    evaluator.launch(evaluator.replay_command(traj_path, bench_dir, "ensemble"), bench_dir, "ensemble", env)
                    collected = evaluator.collect(block=True)
                    _, metrics = collected[-1]
                    results[evaluator.benchmark] = metrics
                    if isinstance(metrics, Mapping) and "error" in metrics:
                        errors.append({
                            "seed": "ensemble",
                            "benchmark": evaluator.benchmark,
                            "error": str(metrics["error"]),
                        })
                except Exception as exc:
                    evaluator.cancel()
                    err = f"{type(exc).__name__}: {exc}"
                    results[evaluator.benchmark] = {"error": err}
                    errors.append({"seed": "ensemble", "benchmark": evaluator.benchmark, "error": err})

    return results, errors, is_main


def run_evaluation(
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    output_dir: Path,
    *,
    explicit_config: Optional[Path] = None,
    training_config: Optional[Path] = None,
    navsim_tree: Optional[str] = None,
    overrides: Sequence[str] = (),
    ensemble: bool = False,
    strict_contract: bool = True,
    require_cache_manifest: bool = False,
    vlm_path: Optional[str] = None,
    allow_agent_overrides: Iterable[str] = (),
    html_report: bool = False,
) -> Dict[str, Any]:
    """Run one or more registered benchmarks on one or more checkpoints with automatic config replay."""
    from omegaconf import OmegaConf
    from drivevla.config.replay import load_replay_config
    from drivevla.contract import validate_runtime_contract
    from drivevla.train.runtime_ops import enable_fault_diagnostics

    enable_fault_diagnostics()
    if explicit_config is not None and training_config is not None and Path(explicit_config) != Path(training_config):
        raise ValueError("Pass only one of explicit_config or training_config")
    resolved_config = explicit_config if explicit_config is not None else training_config
    if navsim_tree is not None:
        cleaned_tree = str(navsim_tree).strip()
        os.environ["NAVSIM_TREE"] = cleaned_tree
        from drivevla.navsim_devkit import ensure_navsim_on_path
        ensure_navsim_on_path(cleaned_tree)

    ckpt_paths = [Path(p).expanduser().resolve() for p in checkpoints]
    bench_list = [
        piece.strip()
        for b in benchmarks
        for piece in str(b).split(",")
        if piece.strip()
    ]
    if not ckpt_paths:
        raise ValueError("At least one checkpoint is required")
    if not bench_list:
        raise ValueError("At least one benchmark is required")

    replayed_dict, discovered_configs = load_replay_config(
        ckpt_paths,
        explicit_config=resolved_config,
        overrides=overrides,
        allow_agent_overrides=allow_agent_overrides,
    )
    cfg = OmegaConf.create(replayed_dict)
    OmegaConf.set_struct(cfg, False)
    if "evaluator" not in cfg or cfg.evaluator is None:
        cfg.evaluator = OmegaConf.create({})
    cfg.evaluator.name = bench_list
    if require_cache_manifest:
        if "contract" not in cfg or cfg.contract is None:
            cfg.contract = OmegaConf.create({})
        cfg.contract.require_cache_manifest = True

    resolved_vlm = vlm_path or os.environ.get("VLM_PRETRAINED_PATH") or None
    if resolved_vlm and "agent" in cfg and cfg.agent is not None and (vlm_path is not None or "vlm_path" in cfg.agent):
        cfg.agent.vlm_path = str(resolved_vlm)
    contract_warnings: List[str] = []
    if strict_contract:
        contract_warnings = validate_runtime_contract(
            cfg,
            mode="infer",
            require_cache_manifest=require_cache_manifest,
        ) or []

    out_root = Path(output_dir).expanduser().resolve()
    mode = "ensemble" if (ensemble and len(ckpt_paths) > 1) else ("multi_seed" if len(ckpt_paths) > 1 else "single")

    if ensemble and len(ckpt_paths) > 1:
        ens_results, all_errors, is_main = _run_ensemble(cfg, ckpt_paths, bench_list, out_root / "ensemble", vlm_path=resolved_vlm)
        per_seed: Dict[str, Dict[str, Any]] = {"ensemble": ens_results}
    else:
        per_seed, all_errors, is_main = _run_seeds(cfg, ckpt_paths, bench_list, out_root, vlm_path=resolved_vlm)

    summary = {
        "mode": mode,
        "checkpoints": [str(p) for p in ckpt_paths],
        "discovered_configs": [str(p) for p in discovered_configs],
        "benchmarks": bench_list,
        "contract_warnings": contract_warnings,
        "per_seed": per_seed,
        "aggregate_mean_std": aggregate_seed_metrics(per_seed),
        "errors": all_errors,
    }
    if is_main:
        out_root.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out_root / "replayed_config.yaml")
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (out_root / "summary.md").write_text(format_summary_markdown(summary), encoding="utf-8")
        if html_report:
            try:
                from drivevla.vis.report import generate_eval_report
                generate_eval_report(out_root, out_root / "report.html")
            except Exception:
                logger.exception("Failed to render optional HTML evaluation report")
    return summary
