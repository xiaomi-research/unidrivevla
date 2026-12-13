"""Masked waypoint errors for converted datasets; these are not closed-loop benchmark scores."""

import numpy as np

from drivevla.eval.openloop import OpenLoopEvaluator
from drivevla.eval.registry import register


def waypoint_metrics(samples):
    errors, final, at_second = [], [], {s: [] for s in (1, 2, 3)}
    valid_samples = 0
    for token, prediction, info in samples:
        pred, gt = np.asarray(prediction), np.asarray(info["trajectory"])
        mask = np.asarray(info["mask"], dtype=bool)
        interval_us = info.get("sample_interval_us")
        if type(interval_us) is not int or interval_us <= 0:
            raise ValueError(f"missing or invalid sample_interval_us for {token}")
        if (pred.ndim != 2 or gt.ndim != 2 or pred.shape[1] < 2 or gt.shape[1] < 2
                or len(pred) != len(gt) or mask.shape != (len(gt),)):
            raise ValueError(f"invalid trajectory/mask shape for {token}")
        length = min(len(pred), len(gt))
        valid = mask[:length]
        if not valid.any():
            continue
        if not np.isfinite(pred[:length, :2][valid]).all() or not np.isfinite(gt[:length, :2][valid]).all():
            raise ValueError(f"non-finite supervised waypoint in {token}")
        distances = np.linalg.norm(pred[:length, :2] - gt[:length, :2], axis=1)
        errors.extend(distances[valid].tolist())
        final.append(float(distances[np.flatnonzero(valid)[-1]]))
        valid_samples += 1
        for second, values in at_second.items():
            time_us = second * 1_000_000
            if time_us % interval_us:
                continue
            index = time_us // interval_us - 1
            if 0 <= index < length and valid[index]:
                values.append(float(distances[index]))
    result = {"samples": len(samples), "valid_samples": valid_samples, "valid_waypoints": len(errors)}
    if errors:
        result.update(ADE=float(np.mean(errors)), FDE=float(np.mean(final)))
    result.update({f"L2_{second}s": float(np.mean(values)) for second, values in at_second.items() if values})
    return result


def lead_extra_metrics(samples):
    """Score LEAD spatial route checkpoints (10x2) and target-speed scalar when present."""
    route_errors, route_final, speed_errors = [], [], []
    route_samples = 0
    for token, prediction, info in samples:
        if not isinstance(prediction, dict):
            continue
        pred_route = prediction.get("pred_route")
        gt_route = info.get("route")
        if pred_route is not None and gt_route is not None:
            pr = np.asarray(pred_route, dtype=np.float64)
            gr = np.asarray(gt_route, dtype=np.float64)
            if pr.ndim != 2 or pr.shape != gr.shape or pr.shape[1] != 2:
                raise ValueError(f"invalid LEAD route shape for {token}: pred={pr.shape}, gt={gr.shape}")
            if not np.isfinite(pr).all() or not np.isfinite(gr).all():
                raise ValueError(f"non-finite LEAD route for {token}")
            dists = np.linalg.norm(pr - gr, axis=1)
            route_errors.extend(dists.tolist())
            route_final.append(float(dists[-1]))
            route_samples += 1
        pred_speed = prediction.get("pred_target_speed_scalar")
        gt_speed = info.get("target_speed")
        if pred_speed is not None and gt_speed is not None:
            ps = float(np.asarray(pred_speed).item())
            gs = float(np.asarray(gt_speed).item())
            if not (np.isfinite(ps) and np.isfinite(gs)):
                raise ValueError(f"non-finite LEAD target speed for {token}")
            speed_errors.append(abs(ps - gs))
    metrics = {}
    if route_errors:
        metrics["route_samples"] = route_samples
        metrics["route_ADE"] = float(np.mean(route_errors))
        metrics["route_FDE"] = float(np.mean(route_final))
    if speed_errors:
        metrics["target_speed_MAE"] = float(np.mean(speed_errors))
    return metrics


class ExternalPlanningEvaluator(OpenLoopEvaluator):
    def score(self, samples):
        return {f"{self.source}/{key}": value for key, value in waypoint_metrics(samples).items()}


@register("physicalai")
class PhysicalAIEvaluator(ExternalPlanningEvaluator):
    source = "physicalai"


@register("lead")
class LEADEvaluator(ExternalPlanningEvaluator):
    source = "lead"

    def during_training(self, trainer, ckpt, tag: str) -> None:
        import json
        import logging
        from drivevla.adapters import predict
        from drivevla.eval.registry import fresh_eval_dir

        select_policy = getattr(trainer.agent, "policy_for_source", None)
        policy = select_policy(self.source) if callable(select_policy) else trainer.agent
        sampling = policy.trajectory_sampling
        predictions = predict(
            trainer.model, self.eval_loader(trainer), trainer.ctx,
            steps=sampling.num_poses, extra_keys=("pred_route", "pred_target_speed_scalar"),
        )
        if not trainer.ctx.is_main:
            return
        out_dir = None
        try:
            out_dir = fresh_eval_dir(self.root, tag)
            if self.dataset is not None and len(predictions) != len(self.dataset):
                raise RuntimeError(
                    f"{self.source} evaluation coverage mismatch: scored {len(predictions)}/{len(self.dataset)} scenes"
                )
            num_shards = getattr(self, "num_shards", 1)
            shard_index = getattr(self, "shard_index", 0)
            if getattr(self, "export_trajectories", False) or num_shards > 1:
                from drivevla.eval.sharding import write_trajectories_table

                shard_name = (
                    f"trajectories_shard_{shard_index:03d}_of_{num_shards:03d}.parquet"
                    if num_shards > 1 else "trajectories.parquet"
                )
                write_trajectories_table(
                    predictions, out_dir / shard_name,
                    shard_index=shard_index, num_shards=num_shards,
                    metadata={"source": self.source, "tag": tag},
                )
            samples = [(token, pred, self.dataset.eval_info(token)) for token, pred in predictions.items()]
            metrics = self.score(samples)
            if isinstance(metrics, dict) and metrics.get("scoring_error"):
                raise RuntimeError(f"{self.source} evaluation reported scoring_error: {metrics['scoring_error']}")
            with open(out_dir / f"{self.source}_metrics.json", "x", encoding="utf-8") as stream:
                json.dump(metrics, stream, indent=2, allow_nan=False)
            self.results.append((tag, metrics))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if out_dir is not None:
                try:
                    with open(out_dir / "eval_error.txt", "x", encoding="utf-8") as stream:
                        stream.write(message + "\n")
                except OSError:
                    pass
            logging.getLogger(__name__).exception("%s evaluation %s failed", self.source, tag)
            location = f", see {out_dir}" if out_dir is not None else ""
            self.results.append((tag, {"error": message + location}))

    def score(self, samples):
        traj_samples = [(tok, pred["pred_traj"] if isinstance(pred, dict) else pred, info)
                        for tok, pred, info in samples]
        metrics = waypoint_metrics(traj_samples)
        metrics.update(lead_extra_metrics(samples))
        return {f"{self.source}/{key}": value for key, value in metrics.items()}
