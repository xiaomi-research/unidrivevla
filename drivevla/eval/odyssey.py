"""Odyssey 3DGS closed-loop evaluator (reuses DriveVLA's NAVSIM AbstractAgent wrapper)."""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Tuple

try:
    from omegaconf import OmegaConf
except ImportError:  # pragma: no cover - allow pure-Python helper tests without OmegaConf
    OmegaConf = None  # type: ignore[assignment]

from drivevla.eval.registry import SubprocessEvaluator, register

DEFAULT_ODYSSEY_METRICS = {
    "route_ds": "RouteDS",
    "sdc": "SDC",
    "plca": "PLCA",
    "plcs": "PLCS",
    "efficiency": "Eff",
    "comfort": "Comf",
}

_PLACEHOLDER = re.compile(r"\{(output_dir|checkpoint|agent_config_dir|agent_yaml)\}")


def _select(cfg: Any, key: str, default: Any = None) -> Any:
    if OmegaConf is not None and OmegaConf.is_config(cfg):
        return OmegaConf.select(cfg, key, default=default)
    if isinstance(cfg, Mapping):
        cur: Any = cfg
        for part in key.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur
    return default


def _expand(value: str, mapping: Mapping[str, str]) -> str:
    def _sub(match):
        key = match.group(1)
        if key not in mapping:
            raise ValueError(f"Unknown Odyssey placeholder {{{key}}}")
        return mapping[key]

    return _PLACEHOLDER.sub(_sub, value)


def _lookup_field(payload: Mapping, dotted: str):
    if dotted in payload:
        return payload[dotted]
    cur: Any = payload
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


@register("odyssey")
class OdysseyEvaluator(SubprocessEvaluator):
    """Run the official Odyssey closed-loop evaluator using a replayed NAVSIM agent YAML."""

    def _write_agent_yaml(self, ckpt: Path, out_dir: Path) -> Tuple[Path, Path]:
        if OmegaConf is None:
            raise ImportError("OmegaConf is required to materialize Odyssey trained_agent.yaml")
        policy = OmegaConf.to_container(self.cfg.agent, resolve=True)
        if not isinstance(policy, dict):
            raise ValueError("cfg.agent must be a mapping for Odyssey evaluation")
        policy["checkpoint_path"] = str(ckpt.resolve())
        policy["_recursive_"] = False
        policy["train_vlm"] = False
        policy["gradient_checkpointing"] = False
        if "profiles" in policy:
            policy["exact_resume"] = False
            policy["checkpoint_frame"] = None
        seed = int(_select(self.cfg, "seed", 0) or 0)
        agent = {
            "_target_": "drivevla.adapters.navsim_agent.UniDriveVLANavsimAgent",
            "_convert_": "all",
            "policy": policy,
            "seed": seed,
        }
        config_dir = out_dir / "config"
        agent_yaml = config_dir / "agent" / "trained_agent.yaml"
        agent_yaml.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(agent), agent_yaml)
        return config_dir, agent_yaml

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        raw_cmd = _select(self.section, "simulator_command")
        cmd = (
            OmegaConf.to_container(raw_cmd, resolve=True)
            if OmegaConf is not None and OmegaConf.is_config(raw_cmd)
            else raw_cmd
        )
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise ValueError(
                "evaluator.odyssey.simulator_command must be a non-empty argv list invoking the official Odyssey runner "
                "(placeholders: {output_dir}, {checkpoint}, {agent_config_dir}, {agent_yaml})"
            )
        config_dir, agent_yaml = self._write_agent_yaml(ckpt, out_dir)
        mapping = {
            "output_dir": str(out_dir.resolve()),
            "checkpoint": str(ckpt.resolve()),
            "agent_config_dir": str(config_dir.resolve()),
            "agent_yaml": str(agent_yaml.resolve()),
        }
        return [_expand(arg, mapping) for arg in cmd]

    def child_env(self) -> Dict[str, str]:
        env = super().child_env()
        extra = _select(self.section, "simulator_env")
        extra_dict = (
            OmegaConf.to_container(extra, resolve=True)
            if OmegaConf is not None and OmegaConf.is_config(extra)
            else (extra or {})
        )
        if isinstance(extra_dict, Mapping):
            for k, v in extra_dict.items():
                if v is not None:
                    env[str(k)] = str(v)
        return env

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        pattern = str(_select(self.section, "result_file") or "metrics.json")
        target = Path(pattern) if Path(pattern).is_absolute() else out_dir / pattern
        matches = sorted(Path(p) for p in glob.glob(str(target), recursive=True) if Path(p).is_file())
        if not matches:
            raise ValueError(f"Odyssey result artifact not found: {target}")
        artifact = matches[-1]

        configured = _select(self.section, "metrics")
        metrics_map = (
            OmegaConf.to_container(configured, resolve=True)
            if OmegaConf is not None and OmegaConf.is_config(configured)
            else configured
        )
        if not metrics_map:
            metrics_map = DEFAULT_ODYSSEY_METRICS

        if artifact.suffix.lower() == ".csv":
            with open(artifact, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ValueError(f"Empty Odyssey CSV artifact: {artifact}")
            payload: Mapping[str, Any] = rows[-1]
        else:
            loaded = json.loads(artifact.read_text(encoding="utf-8"))
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected JSON object in Odyssey artifact: {artifact}")
            payload = loaded

        out: Dict[str, float] = {}
        for out_key, field in metrics_map.items():
            raw = _lookup_field(payload, str(field))
            if raw is None:
                continue
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite Odyssey metric {out_key}={val}")
            out[str(out_key)] = val
        if not out:
            raise ValueError(f"No configured Odyssey metrics {list(metrics_map.values())} found in {artifact}")
        return out
