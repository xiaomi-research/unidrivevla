"""Evaluator registry. `evaluator.name` is one registered benchmark or a list of them; `evaluator.<name>` holds
settings of one benchmark over the shared ones. Subprocess evaluators score a saved checkpoint in child processes,
so the training loop never blocks on them and every benchmark keeps its own official scoring code; in-process ones
(`in_process = True`) score the live model, also at the end of training before it is released.

An evaluator provides every_n_epochs, on_end, during_training(trainer, ckpt, tag) (every rank), poll() and
finish(final_ckpt) (main rank, (tag, metrics) pairs), and release()."""

import csv
import logging
import math
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:  # pragma: no cover - allow pure-Python helper tests without Hydra/OmegaConf
    DictConfig = Any  # type: ignore[misc,assignment]
    OmegaConf = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

EVALUATORS: Dict[str, type] = {}

# Launcher variables of the training job; a child that inherits them would join the training rendezvous.
LAUNCH_ENV = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE",
    "ROLE_RANK", "ROLE_NAME", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
)


def register(name: str):
    def deco(cls):
        EVALUATORS[name] = cls
        return cls
    return deco


def build_evaluators(cfg: DictConfig, output_dir: Path) -> list:
    section = OmegaConf.select(cfg, "evaluator")
    names = OmegaConf.select(cfg, "evaluator.name") if section is not None else None
    if not names:
        return []
    evaluators = []
    for name in [names] if isinstance(names, str) else list(names):
        cls = EVALUATORS.get(str(name))
        if cls is None:
            raise KeyError(f"Unknown evaluator {name!r}. Registered: {sorted(EVALUATORS)}")
        own = OmegaConf.select(section, str(name))
        # a fresh root: Hydra's struct flag on `section` would reject the benchmark's own keys
        merged = OmegaConf.merge(OmegaConf.create(), section, own) if isinstance(own, DictConfig) else section
        evaluator = cls(cfg, merged, Path(output_dir))
        evaluator.benchmark = str(name)
        evaluator.root = Path(output_dir) / "eval" / str(name)
        evaluators.append(evaluator)
    return evaluators


def _select(cfg: Any, key: str, default: Any = None) -> Any:
    if OmegaConf is not None and OmegaConf.is_config(cfg):
        return OmegaConf.select(cfg, key, default=default)
    cur = cfg
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return default if cur is None else cur


class SubprocessEvaluator:
    """Built on every rank; only the main rank launches jobs.

    During training, a job that needs GPUs runs at once only on GPUs training does not use
    (`evaluator.gpus`); otherwise it waits until training has released its GPUs.
    """

    def __init__(self, cfg: DictConfig, section: DictConfig, output_dir: Path):
        self.cfg = cfg
        self.section = section
        self.root = output_dir / "eval"
        self.every_n_epochs = int(_select(section, "every_n_epochs") or 0)
        self.on_end = bool(_select(section, "on_end", default=True))
        self.jobs: List[Tuple[str, subprocess.Popen, Path]] = []
        self.deferred: List[Tuple[Path, str]] = []
        self.errors: List[Tuple[str, str, Optional[Path]]] = []

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        raise NotImplementedError

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        raise NotImplementedError

    def failure_result(self, out_dir: Path, returncode: int) -> Dict:
        return {"error": f"exit {returncode}, see {out_dir / 'eval.log'}"}

    def child_env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in LAUNCH_ENV and not k.startswith("TORCHELASTIC")}
        gpus = _select(self.section, "gpus")
        if gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpus)
        return env

    def launch(self, cmd: List[str], out_dir: Path, tag: str, env: Dict[str, str]) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "eval.log", "x") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=(os.name == "posix"))
        self.jobs.append((tag, proc, out_dir))
        logger.info("eval %s started in %s: %s", tag, out_dir, " ".join(cmd))

    def fail(self, tag: str, message: str, out_dir: Optional[Path] = None) -> None:
        """Queue an error for Trainer.report, which turns it into a nonzero run result."""
        if out_dir is not None:
            try:
                with open(out_dir / "eval_error.txt", "x") as marker:
                    marker.write(message + "\n")
            except OSError:
                pass
        self.errors.append((tag, message, out_dir))

    def submit(self, ckpt: Path, tag: str) -> None:
        out_dir = None
        try:
            out_dir = fresh_eval_dir(self.root, tag)
            self.launch(self.command(Path(ckpt), out_dir, tag), out_dir, tag, self.child_env())
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            self.fail(tag, message, out_dir)
            logger.exception("eval %s could not start", tag)

    def release(self) -> None:
        """Drops references into the training process (model, data) before training frees its GPUs."""

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        """Called on every rank at an evaluation epoch, with the model holding the weights `ckpt` holds."""
        if not trainer.ctx.is_main:
            return
        if _select(self.section, "gpus") is not None:
            self.submit(ckpt, tag)
            return
        logger.info("eval %s waits for the end of training; set evaluator.gpus to GPUs training does not use "
                    "to run it now", tag)
        try:
            self.deferred.append((snapshot(Path(ckpt), fresh_eval_dir(self.root, tag)), tag))
        except Exception as exc:
            self.fail(tag, f"{type(exc).__name__}: {exc}")
            logger.exception("eval %s could not snapshot checkpoint", tag)

    def collect(self, block: bool) -> List[Tuple[str, Dict]]:
        done = [(tag, {"error": message}) for tag, message, _ in self.errors]
        self.errors.clear()
        running = []
        for tag, proc, out_dir in self.jobs:
            if block:
                proc.wait()
            if proc.poll() is None:
                running.append((tag, proc, out_dir))
                continue
            self._stop_owned_group(proc)
            if proc.returncode != 0:
                failure = self.failure_result(out_dir, proc.returncode)
                message = str(failure.get("error") or f"exit {proc.returncode}, see {out_dir / 'eval.log'}")
                self.fail(tag, message, out_dir)
                done.append((tag, failure))
                continue
            try:
                done.append((tag, self.read_result(out_dir)))
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}, see {out_dir}"
                self.fail(tag, message, out_dir)
                done.append((tag, {"error": message}))
        self.jobs = running
        self.errors.clear()
        return done

    def poll(self) -> List[Tuple[str, Dict]]:
        return self.collect(block=False)

    def finish(self, final_ckpt: Optional[Path]) -> List[Tuple[str, Dict]]:
        """Runs the deferred and the final evaluation one at a time, once training has freed its GPUs."""
        results = self.collect(block=True)
        if any(isinstance(result, dict) and result.get("error") for _, result in results):
            self.cancel()
            self.deferred = []
            return results
        queue = list(self.deferred)
        if self.on_end:
            if final_ckpt is None or not Path(final_ckpt).is_file():
                results.append(("final", {"error": f"missing final evaluation checkpoint: {final_ckpt}"}))
            else:
                queue.append((Path(final_ckpt), "final"))
        for ckpt, tag in queue:
            self.submit(ckpt, tag)
            current = self.collect(block=True)
            results += current
            if any(isinstance(result, dict) and result.get("error") for _, result in current):
                self.cancel()
                break
        self.deferred = []
        return results

    def cancel(self) -> None:
        """Stop only evaluator subprocesses owned by this training process."""
        jobs, self.jobs = self.jobs, []
        if os.name == "posix":
            for _, proc, _ in jobs:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and any(proc.poll() is None for _, proc, _ in jobs):
                time.sleep(0.05)
            for _, proc, _ in jobs:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if proc.poll() is None:
                    proc.wait()
            return

        # Windows has no killpg; taskkill's /T is the native process-tree equivalent.
        for _, proc, _ in jobs:
            if proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                proc.wait()

    @staticmethod
    def _stop_owned_group(proc: subprocess.Popen) -> None:
        """Reap scorer children that remained in this evaluator's process group."""
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            time.sleep(0.05)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def snapshot(ckpt: Path, out_dir: Path) -> Path:
    """Copy of a checkpoint that later epochs cannot overwrite."""
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / ckpt.name
    with open(ckpt, "rb") as source, open(copy, "xb") as destination:
        shutil.copyfileobj(source, destination)
    return copy


def fresh_eval_dir(root: Path, tag: str) -> Path:
    """Allocate an immutable output directory, retaining earlier runs with the same tag."""
    if not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError(f"invalid evaluation tag {tag!r}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        name = tag if index == 0 else f"{tag}_run_{index:03d}"
        out_dir = root / name
        try:
            out_dir.mkdir()
            return out_dir
        except FileExistsError:
            index += 1


def average_row(csv_path: Path, expected_tokens: Sequence[str], expected_scenes: Sequence[str]) -> Dict[str, float]:
    """Read the selected NAVSIM aggregate after checking all requested scene results."""
    expected = tuple(str(token) for token in expected_tokens)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("NAVSIM aggregate row tokens must be a nonempty, unique sequence")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    aggregates = {"average", "average_all_frames", "average_expert_frames", "pseudo_closed_loop",
                  "extended_pdm_score_stage_one", "extended_pdm_score_stage_two", "extended_pdm_score_combined"}
    if (not isinstance(expected_scenes, (list, tuple)) or not expected_scenes
            or any(not isinstance(token, str) or not token or token in aggregates for token in expected_scenes)
            or len(set(expected_scenes)) != len(expected_scenes)):
        raise ValueError("NAVSIM coverage requires a nonempty, unique scene token list")
    scenes = [(str(row.get("token", "")).strip(), row) for row in rows
              if str(row.get("token", "")).strip() not in aggregates]
    actual = {token for token, _ in scenes}
    wanted = set(expected_scenes)
    invalid = [token for token, row in scenes if str(row.get("valid", "")).strip().lower() not in ("true", "1")]
    if actual != wanted or len(scenes) != len(actual) or invalid:
        raise ValueError(f"NAVSIM scene coverage mismatch in {csv_path}: {len(wanted - actual)} missing, "
                         f"{len(actual - wanted)} extra, {len(scenes) - len(actual)} duplicate, "
                         f"{len(invalid)} invalid")
    selected = [row for row in rows if str(row.get("token", "")).strip() in expected]
    if len(selected) != 1:
        found = [str(row.get("token", "")).strip() for row in selected]
        raise ValueError(f"expected exactly one NAVSIM aggregate row from {expected}, found {found} in {csv_path}")
    if str(selected[0].get("valid", "")).strip().lower() in ("false", "0"):
        raise ValueError(f"NAVSIM scorer marked aggregate row {selected[0]['token']!r} invalid in {csv_path}")
    out = {}
    for key, value in selected[0].items():
        if not key or key == "token":  # the CSV's unnamed index column is not a score
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    score = next((out[key] for key in ("score", "pdm_score", "extended_pdm_score_combined") if key in out), None)
    if score is None or not math.isfinite(score):
        raise ValueError(f"NAVSIM aggregate row has no finite overall score in {csv_path}")
    return out
