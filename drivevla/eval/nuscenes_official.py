"""Export native predictions and score them with the pinned nuScenes evaluator.

Use ``evaluator.name=nuscenes_official`` for the Stage2 full score or
``evaluator.name=nuscenes_official_motion`` for the Stage3 motion-only score. The
same evaluator is available from both train.py's final evaluation and infer.py.
"""

import json
import math
import os
from pathlib import Path
import subprocess

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from drivevla.eval.openloop import OpenLoopEvaluator
from drivevla.eval.registry import fresh_eval_dir, register


class _PredictionOnlyNuScenesSource:
    """Reuse source features for inference without constructing unused training targets."""

    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def sequences(self):
        return self.source.sequences()

    def __getitem__(self, index):
        return self.source.features(index), {}, self.source.tokens[index]


def _append_prediction_rows(rows, tokens, batch):
    if len(tokens) != len(batch):
        raise ValueError("prediction count does not match batch tokens")
    for token, row in zip(tokens, batch):
        if token is None:  # FSDP equal-forward padding only; never score its repeated frame.
            continue
        if token in rows:
            raise ValueError(f"duplicate prediction for token {token}")
        rows[token] = {"img_bbox": {key: value.detach().cpu() for key, value in row.items()}}


def required_path(var, *, directory=False):
    value = os.environ.get(var)
    # Keep a venv's Python symlink under its own bin/ so it can find pyvenv.cfg.
    path = Path(value).expanduser().absolute() if value else None
    if path is None or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"nuscenes_official requires {var} to point to an existing {'directory' if directory else 'file'}")
    return path


def optional_scorer_root():
    """Return an external checkout when supplied; ZIP/wheel users can use the pinned bundled scorer."""
    value = os.environ.get("NUSCENES_SCORER_ROOT")
    if not value:
        return None
    path = Path(value).expanduser().absolute()
    if not path.is_dir():
        raise ValueError(f"NUSCENES_SCORER_ROOT must be an existing directory: {path}")
    return path


def default_scorer_bundle():
    value = os.environ.get("NUSCENES_SCORER_BUNDLE")
    path = (Path(value).expanduser().absolute() if value else
            Path(__file__).resolve().parents[1] / "references" / "nuscenes_official_scorer.tar.gz")
    if not path.is_file():
        raise ValueError(f"pinned scorer bundle is missing: {path}")
    return path


@register("nuscenes_official")
class NuScenesOfficialEvaluator(OpenLoopEvaluator):
    source = "nuscenes"
    motion_only = False
    use_model_init_dtypes = True

    def __init__(self, cfg, section, output_dir: Path):
        loader = OmegaConf.select(cfg, "data_loader")
        if loader == "multidomain":
            sources = OmegaConf.select(cfg, "multidomain.sources") or []
            matching = [s for s in sources if s.get("name") == "nuscenes" and s.get("loader", "nuscenes") == "nuscenes"]
            if len(matching) != 1 or OmegaConf.select(cfg, "agent.profiles.nuscenes") is None:
                raise ValueError("mixed scoring requires the configured nuScenes source and policy profile")
            # The scorer and its prediction loader must read the same nuScenes paths as that source.
            cfg = OmegaConf.merge(OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)),
                                  matching[0].get("overrides") or {})
        elif loader != "nuscenes":
            raise ValueError("nuscenes_official requires a nuScenes data source")
        self.version = str(OmegaConf.select(cfg, "nuscenes.version", default="v1.0-trainval"))
        if self.version not in ("v1.0-trainval", "v1.0-mini"):
            raise ValueError("nuScenes evaluators support v1.0-trainval or v1.0-mini")
        if not self.motion_only and self.version != "v1.0-trainval":
            raise ValueError("nuscenes_official Stage2 full scoring requires v1.0-trainval")
        if OmegaConf.select(section, "data_overrides"):
            raise ValueError("configure nuscenes paths directly so inference and scoring use the same val data")
        if self.motion_only:
            # Stage3 scores motion only and must not require a planning segmentation PKL.
            source = self.source
            self.source = ""
            try:
                super().__init__(cfg, section, output_dir)
            finally:
                self.source = source
        else:
            super().__init__(cfg, section, output_dir)
        self.every_n_epochs = 0  # scores the last model, outside the training loop.
        configured_motion = bool(OmegaConf.select(cfg, "agent.with_motion", default=False))
        if configured_motion != self.motion_only:
            requested = "Stage3 motion" if self.motion_only else "Stage2 no-motion"
            raise ValueError(f"{self.benchmark if hasattr(self, 'benchmark') else self.source} evaluator requires {requested} policy")
        self.scorer_root = optional_scorer_root()
        self.scorer_bundle = None if self.scorer_root else default_scorer_bundle()
        self.scorer_python = required_path("NUSCENES_SCORER_PYTHON")
        if not self.motion_only and self.segmentation_path is None:
            raise ValueError("nuscenes_official requires the official NUSCENES_PLANNING_SEG_PKL for the loose score")
        self.pending = []

    def eval_loader(self, trainer):
        """Build the same model inputs as normal inference while skipping unused target conversion."""
        if self.loader is None:
            from drivevla.data import LOADERS
            from drivevla.data.registry import evaluation_params, with_worker_transform

            select_policy = getattr(trainer.agent, "policy_for_source", None)
            policy = select_policy(self.source) if callable(select_policy) else trainer.agent
            self.dataset = LOADERS[self.source](self.cfg, policy, "val")
            prediction_source = _PredictionOnlyNuScenesSource(self.dataset)
            self.loader = self.make_eval_loader(
                with_worker_transform(prediction_source, policy),
                evaluation_params(trainer.cfg), trainer.ctx,
                pad_eval=getattr(getattr(trainer, "args", None), "strategy", None) == "fsdp",
            )
        return self.loader

    def make_eval_loader(self, dataset, params, ctx, pad_eval=False):
        from drivevla.data.registry import make_loader

        if int(params["batch_size"]) != 1:
            raise ValueError("nuscenes_official requires dataloader.eval_batch_size=1 for tracking")
        return make_loader(dataset, params, False, ctx.rank, ctx.world_size,
                           sequence_eval=True, pad_eval=pad_eval)

    @torch.no_grad()
    def during_training(self, trainer, ckpt, tag):
        from drivevla.adapters import isolated_evaluation_state
        from drivevla.data import DevicePrefetcher
        from drivevla.distributed.parallelize import check_eval_loader

        ctx = trainer.ctx
        group = ctx.gloo_group() if ctx.world_size > 1 else None
        prepared = [None, None]
        if ctx.is_main:
            try:
                output = fresh_eval_dir(self.root, tag).resolve()
                (output / "predictions").mkdir()
                prepared[0] = str(output)
            except OSError as exc:
                prepared[1] = f"{type(exc).__name__}: {exc}"
        if ctx.world_size > 1:
            dist.broadcast_object_list(prepared, src=0, group=group)
        if prepared[1]:
            if ctx.is_main:
                self.results.append((tag, {"error": prepared[1]}))
            return

        output = Path(prepared[0])
        error = None
        try:
            loader = self.eval_loader(trainer)
            check_eval_loader(trainer.model, loader, ctx)
            rows = {}
            with isolated_evaluation_state(trainer.model, trainer.agent):
                for features, _, tokens in DevicePrefetcher(loader, ctx.device):
                    metas = features["img_metas"]
                    if len(metas) != len(tokens):
                        raise ValueError("image metadata does not match batch tokens")
                    if any(not isinstance(meta, dict) or not meta.get("stream_id") for meta in metas):
                        raise ValueError("sequence loader did not attach a temporal stream ID")
                    export_key = "nuscenes_official_motion" if self.motion_only else "nuscenes_official"
                    export_flag = "return_nuscenes_official_motion" if self.motion_only else "return_nuscenes_official"
                    batch = trainer.model({**features, "img_metas": metas, export_flag: True})[export_key]
                    _append_prediction_rows(rows, tokens, batch)
            with (output / "predictions" / f"rank-{ctx.rank:04d}.pt").open("xb") as file:
                torch.save(rows, file)
        except Exception as exc:
            error = f"rank {ctx.rank}: {type(exc).__name__}: {exc}"

        errors = [error]
        if ctx.world_size > 1:
            errors = [None] * ctx.world_size
            dist.all_gather_object(errors, error, group=group)
        if ctx.is_main:
            failures = [item for item in errors if item]
            if failures:
                self.results.append((tag, {"error": "; ".join(failures)}))
            else:
                self.pending.append((tag, output))

    def finish(self, final_ckpt):
        # Run the CPU scorer after infer.py/Trainer releases the model on every rank.
        scorer = Path(__file__).resolve().parents[1] / "tools" / "score_nuscenes_official.py"
        for tag, output in self.pending:
            log = output / "eval.log"
            command = [str(self.scorer_python), str(scorer)]
            if self.scorer_root is not None:
                command.extend(("--scorer-root", str(self.scorer_root)))
            else:
                command.extend(("--reference-bundle", str(self.scorer_bundle)))
            command.extend(("--infos", str(Path(self.cfg.nuscenes.info_dir).expanduser().resolve()),
                       "--data-root", str(Path(self.cfg.nuscenes.data_root).expanduser().resolve()),
                       "--predictions", str(output / "predictions"), "--output-dir", str(output),
                       "--version", self.version))
            if self.motion_only:
                command.append("--motion-only")
            else:
                command.extend(("--segmentation", str(self.segmentation_path.resolve())))
            try:
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1"}
                # Do not inherit the model environment's Python modules or distributed rank settings.
                for name in ("PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
                    env.pop(name, None)
                with log.open("xb") as file:
                    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=file, stderr=subprocess.STDOUT,
                                   env=env)
                result_name = "nuscenes_official_motion_metrics.json" if self.motion_only else "nuscenes_official_metrics.json"
                metrics = json.loads((output / result_name).read_text(encoding="utf-8"))
                if self.motion_only:
                    from drivevla.tools.score_nuscenes_official import validate_motion_metric_coverage

                    coverage = json.loads((output / "nuscenes_official_motion_coverage.json").read_text(encoding="utf-8"))
                    if not isinstance(coverage.get("classes"), dict):
                        raise ValueError("Stage3 scorer did not return per-class coverage")
                    validate_motion_metric_coverage(metrics, coverage["classes"])
                else:
                    for key in ("img_bbox_NuScenes/NDS", "img_bbox_NuScenes/amota", "mAP_normal", "L2", "ego_status/mae"):
                        value = metrics.get(key)
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise ValueError(f"scorer did not return a finite {key}")
                self.results.append((tag, metrics))
            except Exception as exc:
                self.results.append((tag, {"error": f"{type(exc).__name__}: {exc}; see {log}"}))
        self.pending.clear()
        return self.poll()


@register("nuscenes_official_motion")
class NuScenesOfficialMotionEvaluator(NuScenesOfficialEvaluator):
    """Stage3's optional official 6 s / 12-step car and pedestrian motion scorer."""

    motion_only = True
