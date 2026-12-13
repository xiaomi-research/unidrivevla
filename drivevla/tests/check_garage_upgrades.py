"""CPU regression checks for Track A (A0-A6 framework hardening) and Track B (B1-B4 optional switches).

Default invocation runs all checks (suitable for `tests/run_checks.py` in the full training environment).
Use `--suite core` for pure-PyTorch/NumPy verification or `--suite pyarrow` for Parquet shard tests.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGE = ROOT / "drivevla"


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_leaf(dotted: str, rel_path: str):
    """Use normal package import when omegaconf is installed; fall back to direct leaf load in partial core suites."""
    if importlib.util.find_spec("omegaconf") is not None:
        return importlib.import_module(dotted)
    return _load_module_direct(f"_leaf_{dotted.replace('.', '_')}", PACKAGE / rel_path)


# --------------------------------------------------------------------------- A1: contract.py

def check_a1_contract():
    from drivevla.contract import (
        ContractError,
        check_sample_timestamp_interval,
        reject_held_out_splits,
        validate_dataset_contract,
        validate_profile_contract,
        validate_runtime_contract,
    )

    good_navsim = {
        "name": "navsim", "frame": "ego", "horizon": 8, "pose_interval": 0.5,
        "cameras": [f"c{i}" for i in range(8)], "view_tokens": [f"<V{i}>" for i in range(8)],
        "commands": ["r", "l", "s", "u"], "command_prompts": ["R", "L", "S", "U"],
        "status_layout": ["vel_x", "vel_y", "acc_x", "acc_y"], "prompt_style": "ego",
        "infer_use_gt_ego_status": True,
    }
    validate_profile_contract(good_navsim, data_loader="navsim", mode="train")

    # Wrong frame for NAVSIM fails at second 0.
    bad_frame = {**good_navsim, "frame": "lidar"}
    try:
        validate_profile_contract(bad_frame, data_loader="navsim")
        raise AssertionError("expected ContractError on navsim lidar frame")
    except ContractError as exc:
        assert "frame" in str(exc)

    # Wrong pose_interval for LEAD fails at second 0.
    bad_lead = {
        "name": "lead", "frame": "lidar", "horizon": 8, "pose_interval": 0.5,
        "cameras": ["front_left", "front", "front_right"], "view_tokens": ["<FL>", "<F>", "<FR>"],
        "commands": ["0", "1", "2", "3", "4", "5"], "command_prompts": ["0", "1", "2", "3", "4", "5"],
        "status_layout": ["speed"], "prompt_style": "lead",
    }
    try:
        validate_profile_contract(bad_lead, data_loader="lead")
        raise AssertionError("expected ContractError on LEAD 0.5s interval")
    except ContractError as exc:
        assert "0.25" in str(exc)

    # nuScenes w/o ego rejects infer_use_gt_ego_status=True.
    bad_nusc = {
        "name": "nuscenes", "frame": "lidar", "horizon": 6, "pose_interval": 0.5,
        "cameras": [f"c{i}" for i in range(6)], "view_tokens": [f"<V{i}>" for i in range(6)],
        "commands": ["r", "l", "s"], "command_prompts": ["R", "L", "S"],
        "status_layout": [f"s{i}" for i in range(10)], "prompt_style": "nuscenes",
        "infer_use_gt_ego_status": True,
    }
    try:
        validate_profile_contract(bad_nusc, data_loader="nuscenes", canbus_sft_prompt=False)
        raise AssertionError("expected ContractError on nuScenes w/o ego infer_use_gt_ego_status=True")
    except ContractError as exc:
        assert "infer_use_gt_ego_status" in str(exc)

    # Dynamic 1-sample timestamp interval check: <=20% ok, >20% fail-fast, non-increasing fail-fast.
    assert abs(check_sample_timestamp_interval([10.0, 10.55, 11.05], 0.5, tolerance=0.20) - 0.5) < 0.06
    for bad_ts in ([10.0, 10.75, 11.50], [10.0, 10.2, 10.4], [10.0, 10.0, 10.5]):
        try:
            check_sample_timestamp_interval(bad_ts, 0.5, tolerance=0.20)
            raise AssertionError(f"expected ContractError for timestamps {bad_ts}")
        except ContractError:
            pass

    # Dataset metadata check via sample_interval_us.
    fake_ds = SimpleNamespace(sample_interval_us=500_000)
    validate_dataset_contract(fake_ds, good_navsim)
    try:
        validate_dataset_contract(SimpleNamespace(sample_interval_us=250_000), good_navsim)
        raise AssertionError("expected ContractError on 250ms cache vs 500ms profile")
    except ContractError:
        pass

    # Held-out split leakage hard rejection.
    reject_held_out_splits({"data_loader": "navsim", "split": "trainval", "train_test_split": "navtrain"})
    for leaky_cfg in (
        {"data_loader": "navsim", "train_test_split": "navtest"},
        {"data_loader": "navsim", "train_test_split": "navhard_two_stage"},
        {"data_loader": "lead", "lead": {"train_split": "test"}},
        {"data_loader": "mixture", "mixture": [{"loader": "lead", "overrides": {"split": "val"}}]},
        {"data_loader": "multidomain", "multidomain": {"sources": [
            {"name": "navsim", "overrides": {"train_test_split": "navtest"}}
        ]}},
        {"train_logs": ["log_a", "log_b"], "val_logs": ["log_b", "log_c"]},
    ):
        try:
            reject_held_out_splits(leaky_cfg)
            raise AssertionError(f"expected held-out split rejection for {leaky_cfg}")
        except ContractError:
            pass

    validate_runtime_contract({"data_loader": "navsim", "split": "trainval", "agent": {"profile": good_navsim}}, mode="train")


# --------------------------------------------------------------------------- A2: cache_manifest.py

def check_a2_cache_manifest():
    mod = _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    CacheSignatureError = mod.CacheSignatureError
    MANIFEST_FILENAME = mod.MANIFEST_FILENAME
    build_cache_signature = mod.build_cache_signature
    check_cache_manifest = mod.check_cache_manifest
    write_cache_manifest = mod.write_cache_manifest

    with tempfile.TemporaryDirectory(prefix="unidrive-manifest-") as tmp:
        root = Path(tmp)
        # Legacy cache without manifest warns only and returns None.
        records = []
        test_log = logging.getLogger("test.cache_manifest")
        handler = logging.Handler()
        handler.emit = lambda r: records.append(r.getMessage())
        test_log.addHandler(handler)
        try:
            res = check_cache_manifest(root, build_cache_signature(source="lead", horizon=8), log=test_log)
            assert res is None and len(records) == 1 and MANIFEST_FILENAME in records[0]
        finally:
            test_log.removeHandler(handler)

        # require_manifest=True raises when missing.
        try:
            check_cache_manifest(root, build_cache_signature(source="lead", horizon=8), require_manifest=True)
            raise AssertionError("expected CacheSignatureError when manifest required")
        except CacheSignatureError:
            pass

        # Write manifest and verify exact match & exact per-field diff on mismatch (including dataset schema).
        sig = build_cache_signature(
            source="lead", split="train", frame="lidar", horizon=8, pose_interval=0.25,
            cameras=["front_left", "front", "front_right"], schema="lead.v1",
        )
        write_cache_manifest(root, sig)
        loaded = check_cache_manifest(root, sig)
        assert loaded is not None and loaded["fingerprint"] == sig["fingerprint"]
        assert loaded["schema"] == mod.MANIFEST_SCHEMA and loaded["signature"]["schema"] == "lead.v1"

        # Mismatched dataset schema must be detected!
        bad_schema = build_cache_signature(source="lead", split="train", schema="lead.v2")
        assert bad_schema["fingerprint"] != build_cache_signature(source="lead", split="train", schema="lead.v1")["fingerprint"]
        try:
            check_cache_manifest(root, bad_schema)
            raise AssertionError("expected CacheSignatureError on dataset schema mismatch")
        except CacheSignatureError as exc:
            assert "'schema'" in str(exc)

        # Per-split manifest_name allows train/val (e.g. LEAD v14 vs v15) to coexist in a shared info_dir.
        sig_train = build_cache_signature(source="lead", split="train", extra={"infos_version": 14})
        sig_val = build_cache_signature(source="lead", split="val", extra={"infos_version": 15})
        write_cache_manifest(root, sig_train, manifest_name="cache_manifest_train.json")
        write_cache_manifest(root, sig_val, manifest_name="cache_manifest_val.json")
        assert check_cache_manifest(root, sig_train, manifest_name="cache_manifest_train.json")["signature"]["infos_version"] == 14
        assert check_cache_manifest(root, sig_val, manifest_name="cache_manifest_val.json")["signature"]["infos_version"] == 15

        # Subset cameras & shorter requested horizon are compatible under unified manifest rules.
        compat = build_cache_signature(
            source="lead", split="train", frame="lidar", horizon=6, pose_interval=0.25,
            cameras=["front"],
        )
        assert check_cache_manifest(root, compat) is not None

        wrong = build_cache_signature(
            source="lead", split="train", frame="ego", horizon=12, pose_interval=0.5,
            cameras=["front", "back"],
        )
        try:
            check_cache_manifest(root, wrong)
            raise AssertionError("expected CacheSignatureError on field mismatch")
        except CacheSignatureError as exc:
            msg = str(exc)
            for field_name in ("'frame'", "'horizon'", "'pose_interval'", "'cameras'"):
                assert field_name in msg, f"missing field diff {field_name} in: {msg}"


# --------------------------------------------------------------------------- A3: sharding & runtime_ops

def check_a3_sharding_and_runtime_ops():
    sharding = _import_leaf("drivevla.eval.sharding", "eval/sharding.py")
    ShardedDataset = sharding.ShardedDataset
    merge_and_verify_shards = sharding.merge_and_verify_shards
    shard_indices = sharding.shard_indices
    write_trajectories_table = sharding.write_trajectories_table
    runtime_ops = _import_leaf("drivevla.train.runtime_ops", "train/runtime_ops.py")
    StepWatchdog = runtime_ops.StepWatchdog
    available_cpu_count = runtime_ops.available_cpu_count
    enable_fault_diagnostics = runtime_ops.enable_fault_diagnostics

    # Exact disjoint cover across shards.
    for total in (0, 1, 5, 17):
        for n_shards in (1, 3, 4):
            parts = [shard_indices(total, i, n_shards) for i in range(n_shards)]
            flat = [x for p in parts for x in p]
            assert flat == list(range(total)), (total, n_shards, parts)

    class ToyDataset:
        def __init__(self):
            self.items = [(f"tok_{i}", np.full((6, 3), float(i), dtype=np.float32)) for i in range(10)]
        def __len__(self):
            return len(self.items)
        def __getitem__(self, idx):
            return self.items[idx]
        def eval_info(self, tok):
            return {"token": tok}
        def sequences(self):
            return [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]

    ds = ToyDataset()
    sharded = [ShardedDataset(ds, i, 3) for i in range(3)]
    assert sum(len(s) for s in sharded) == 10
    assert sharded[0].eval_info("tok_0") == {"token": "tok_0"}
    assert sum(len(g) for g in sharded[1].sequences()) == len(sharded[1])

    with tempfile.TemporaryDirectory(prefix="unidrive-shards-") as tmp:
        root = Path(tmp)
        paths = []
        for idx, sub in enumerate(sharded):
            preds = {
                tok: {
                    "pred_traj": arr,
                    "pred_target_speed_scalar": np.array(5.0 + idx, dtype=np.float32),
                    "violation_flags": ["minor_drift"] if idx == 0 else [],
                    "reasoning_text": f"shard_{idx}",
                    "metrics": {"ADE": 0.5 + idx},
                    "is_emergency": idx == 0,
                }
                for tok, arr in (sub[j] for j in range(len(sub)))
            }
            p = write_trajectories_table(preds, root / f"shard_{idx}.jsonl", shard_index=idx, num_shards=3)
            paths.append(p)
        merged = merge_and_verify_shards(paths, expected_num_scenes=10, expected_tokens=[f"tok_{i}" for i in range(10)])
        assert len(merged) == 10
        np.testing.assert_allclose(merged["tok_7"]["pred_traj"], np.full((6, 3), 7.0, dtype=np.float32))
        assert merged["tok_0"]["violation_flags"] == ["minor_drift"]
        assert merged["tok_0"]["reasoning_text"] == "shard_0"
        assert merged["tok_0"]["metrics"] == {"ADE": 0.5}
        assert merged["tok_0"]["is_emergency"] is True
        assert merged["tok_7"]["violation_flags"] == [] and merged["tok_7"]["is_emergency"] is False

        # Missing scene fails coverage gate.
        try:
            merge_and_verify_shards(paths[:2], expected_num_scenes=10)
            raise AssertionError("expected coverage mismatch")
        except RuntimeError as exc:
            assert "coverage" in str(exc)

        # Single scoring_error fails zero-tolerance gate.
        bad_path = write_trajectories_table(
            {"tok_bad": {"pred_traj": np.zeros((6, 3), dtype=np.float32), "scoring_error": "simulator crash"}},
            root / "bad.jsonl",
        )
        try:
            merge_and_verify_shards([bad_path], expected_num_scenes=1)
            raise AssertionError("expected zero-tolerance scoring_error rejection")
        except RuntimeError as exc:
            assert "scoring_error" in str(exc)

    # Operational stability helpers.
    enable_fault_diagnostics()
    assert available_cpu_count() >= 1

    # Disabled watchdog spawns no thread.
    with StepWatchdog(0.0) as wd_off:
        assert wd_off._thread is None

    # Active watchdog does not trigger during heartbeats, triggers when stalled.
    events = []
    with StepWatchdog(0.12, rank=0, poll_interval_s=0.02, on_timeout=lambda s, p, e: events.append((s, p, e))) as wd:
        wd.heartbeat(step=3, phase="train")
        time.sleep(0.05)
        wd.heartbeat(step=4, phase="train")
        assert len(events) == 0
        time.sleep(0.22)
    assert len(events) >= 1 and events[0][0] == 4 and events[0][1] == "train"


def check_a3_parquet():
    sharding = _import_leaf("drivevla.eval.sharding", "eval/sharding.py")
    merge_and_verify_shards = sharding.merge_and_verify_shards
    write_trajectories_table = sharding.write_trajectories_table

    with tempfile.TemporaryDirectory(prefix="unidrive-pq-") as tmp:
        root = Path(tmp)
        p0 = write_trajectories_table({"s0": np.ones((8, 3), dtype=np.float32)}, root / "s0.parquet", shard_index=0, num_shards=2)
        p1 = write_trajectories_table({"s1": np.full((8, 3), 2.0, dtype=np.float32)}, root / "s1.parquet", shard_index=1, num_shards=2)
        assert p0.suffix == ".parquet" and p1.suffix == ".parquet"
        merged = merge_and_verify_shards([p0, p1], expected_num_scenes=2, expected_tokens=["s0", "s1"])
        np.testing.assert_allclose(merged["s0"], np.ones((8, 3), dtype=np.float32))
        np.testing.assert_allclose(merged["s1"], np.full((8, 3), 2.0, dtype=np.float32))


# --------------------------------------------------------------------------- A4: soup_checkpoints & DCP pruning

def check_a4_soup_and_dcp_pruning():
    import torch
    ckpt_mod = _import_leaf("drivevla.distributed.checkpoint", "distributed/checkpoint.py")
    DONE_FILE = ckpt_mod.DONE_FILE
    ResumeCheckpointer = ckpt_mod.ResumeCheckpointer
    soup_mod = _import_leaf("drivevla.tools.soup_checkpoints", "tools/soup_checkpoints.py")
    soup_checkpoints = soup_mod.soup_checkpoints

    with tempfile.TemporaryDirectory(prefix="unidrive-soup-") as tmp:
        root = Path(tmp)
        cfg_a = {
            "_target_": "drivevla.adapters.unidrivevla.UniDriveVLAPolicy",
            "vlm_variant": "2b", "with_motion": False,
            "profile": {"name": "navsim", "frame": "ego", "horizon": 8, "pose_interval": 0.5,
                        "cameras": ["front"], "view_tokens": ["<F>"], "commands": ["s"],
                        "status_layout": ["vel_x"], "prompt_style": "ego"},
        }
        assert not hasattr(soup_mod, "_extract_state_dict")
        (root / "config.yaml").write_text("data_loader: navsim\n", encoding="utf-8")
        p1, p2, p3 = root / "e1.ckpt", root / "e2.ckpt", root / "mismatch.ckpt"
        torch.save({
            "state_dict": {"w": torch.tensor([1.0, 3.0], dtype=torch.float32),
                           "b": torch.tensor([2.0], dtype=torch.bfloat16),
                           "step": torch.tensor(10, dtype=torch.int64)},
            "meta": {"stage": "sft", "epoch": 1},
            "agent_config": cfg_a,
            "compute_parameter_dtypes": {"w": "float32", "b": "bfloat16"},
        }, p1)
        torch.save({
            "state_dict": {"w": torch.tensor([5.0, 7.0], dtype=torch.float32),
                           "b": torch.tensor([6.0], dtype=torch.bfloat16),
                           "step": torch.tensor(20, dtype=torch.int64)},
            "meta": {"stage": "sft", "epoch": 2},
            "agent_config": cfg_a,
            "compute_parameter_dtypes": {"w": "float32", "b": "bfloat16"},
        }, p2)
        cfg_bad = {**cfg_a, "profile": {**cfg_a["profile"], "frame": "lidar"}}
        torch.save({"state_dict": {"w": torch.zeros(2), "b": torch.zeros(1, dtype=torch.bfloat16),
                                   "step": torch.tensor(20)}, "agent_config": cfg_bad}, p3)

        out = root / "souped_dir" / "soup.ckpt"
        soup_checkpoints([p1, p2], out, weights=[1.0, 3.0])
        loaded = torch.load(out, map_location="cpu", weights_only=True)
        torch.testing.assert_close(loaded["state_dict"]["w"], torch.tensor([4.0, 6.0], dtype=torch.float32))
        assert loaded["state_dict"]["b"].dtype == torch.bfloat16
        torch.testing.assert_close(loaded["state_dict"]["b"].float(), torch.tensor([5.0]))
        assert loaded["meta"] == {"stage": "sft", "epoch": 1}
        assert loaded["agent_config"] == cfg_a
        assert loaded["soup_metadata"]["weights"] == [0.25, 0.75]
        assert (root / "souped_dir" / "config.yaml").read_text(encoding="utf-8") == "data_loader: navsim\n"

        # Mismatched profile is rejected.
        try:
            soup_checkpoints([p1, p3], root / "bad_soup.ckpt")
            raise AssertionError("expected ValueError on profile mismatch")
        except ValueError as exc:
            assert "mismatch" in str(exc)

        # ResumeCheckpointer keep_last pruning.
        dcp_root = root / "dcp"
        for step in (10, 20, 30, 40):
            d = dcp_root / f"step_{step:08d}"
            d.mkdir(parents=True)
            (d / DONE_FILE).write_bytes(b"done")
        ctx = SimpleNamespace(is_main=True, rank=0, world_size=1)
        cp = ResumeCheckpointer(dcp_root, ctx, async_save=False, keep_last=2)
        removed = cp.prune_old()
        assert removed == 2
        remaining = [p.name for _, p in cp.complete()]
        assert remaining == ["step_00000030", "step_00000040"], remaining


# --------------------------------------------------------------------------- A5: plausibility.py

def check_a5_plausibility():
    plaus = _import_leaf("drivevla.tools.data_converter.plausibility", "tools/data_converter/plausibility.py")
    PlausibilityConfig = plaus.PlausibilityConfig
    check_sample_plausibility = plaus.check_sample_plausibility
    check_sequence_plausibility = plaus.check_sequence_plausibility
    write_plausibility_report = plaus.write_plausibility_report

    # Normal smooth driving at 10 m/s (0.5s spacing -> 5m per frame).
    ts = np.arange(6, dtype=np.float64) * 0.5
    xy = np.column_stack([ts * 10.0, np.zeros_like(ts)])
    clean_route = np.column_stack([np.linspace(0.0, 70.0, 15), np.zeros(15)])
    # Kink at 75m (BEYOND 60m lookahead -> must be KEPT!).
    far_kink_route = np.vstack([clean_route, [[70.0, 10.0]]])
    res = check_sequence_plausibility(ts, xy, routes_xy=[far_kink_route] * len(ts))
    assert res["valid_mask"].all() and res["stats"]["dropped"] == 0

    # Inject: frame 1 non-increasing timestamp, frame 3 speed jump (60 m/s), frame 4 route kink at 20m, frame 5 NaN.
    bad_ts = np.array([0.0, 0.0, 0.5, 1.0, 1.5, 2.0])
    bad_xy = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [40.0, 0.0], [45.0, 0.0], [np.nan, 0.0]])
    near_kink_route = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [20.0, 20.0]])
    routes = [clean_route, clean_route, clean_route, clean_route, near_kink_route, clean_route]
    bad_res = check_sequence_plausibility(bad_ts, bad_xy, routes_xy=routes, config=PlausibilityConfig())
    assert bad_res["valid_mask"].tolist() == [True, False, True, False, False, False], bad_res
    assert bad_res["stats"]["reasons"] == {
        "non_finite": 1, "non_increasing_timestamp": 1, "speed_jump": 1, "route_kink": 1,
    }, bad_res["stats"]

    ok, reasons = check_sample_plausibility(np.array([[2.5, 0.0], [5.0, 0.0]]), 0.25, route_xy=near_kink_route[1:])
    assert not ok and "route_kink" in reasons

    with tempfile.TemporaryDirectory(prefix="unidrive-plaus-") as tmp:
        report_path = write_plausibility_report(bad_res["stats"], Path(tmp) / "report.json")
        assert json.loads(report_path.read_text(encoding="utf-8")) == bad_res["stats"]


# --------------------------------------------------------------------------- A6: verify_fast_paths, local_mirror, research_logs

def check_a6_infra():
    import torch
    mirror_mod = _import_leaf("drivevla.data.local_mirror", "data/local_mirror.py")
    mirror_to_local = mirror_mod.mirror_to_local
    vfp_mod = _import_leaf("drivevla.tools.verify_fast_paths", "tools/verify_fast_paths.py")
    compare_fast_path = vfp_mod.compare_fast_path
    run_self_test = vfp_mod.run_self_test

    report = run_self_test(use_compile=False)
    assert report["passed"] and len(report["batches"]) == 2

    # Perturbed fast model must fail parity gate loudly.
    m1 = torch.nn.Linear(4, 2)
    m2 = torch.nn.Linear(4, 2)
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        m2.weight.add_(0.5)
    try:
        compare_fast_path(m1, m2, [torch.ones(2, 4)], lambda m, x: m(x).pow(2).mean(), loss_atol=1e-4, grad_atol=1e-4)
        raise AssertionError("expected parity gate failure")
    except AssertionError as exc:
        assert "FAILED" in str(exc)

    with tempfile.TemporaryDirectory(prefix="unidrive-mirror-") as tmp:
        root = Path(tmp)
        src_file = root / "remote" / "sample.bin"
        src_file.parent.mkdir(parents=True)
        src_file.write_bytes(b"hello-unidrivevla")
        mirror_root = root / "nvme"
        assert mirror_to_local(src_file, None) == src_file.resolve()
        m_file = mirror_to_local(src_file, mirror_root)
        assert m_file.is_file() and m_file.read_bytes() == b"hello-unidrivevla"
        assert mirror_to_local(src_file, mirror_root) == m_file  # cache hit

        src_dir = root / "remote" / "split_dir"
        src_dir.mkdir()
        (src_dir / "a.txt").write_text("abc", encoding="utf-8")
        m_dir = mirror_to_local(src_dir, mirror_root)
        assert (m_dir / "a.txt").read_text(encoding="utf-8") == "abc"

    logs_doc = PACKAGE / "docs" / "research_logs.md"
    assert logs_doc.is_file(), f"missing {logs_doc}"
    text = logs_doc.read_text(encoding="utf-8")
    for tag in ("Adopted", "Dropped", "Neutral", "Open"):
        assert tag in text


# --------------------------------------------------------------------------- B1-B4: Core PyTorch mechanics

def _run_two_layer_rope_attention(x, pos_1d, mask_2d, layers):
    """Real 2-layer multi-head self-attention + RoPE + residual MLP for exact leakage/gradient tests."""
    import torch

    def apply_rope(t, pos):
        # t: [B, H, L, D], pos: [B, L]
        d = t.shape[-1]
        half = d // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=t.device, dtype=torch.float32) / half))
        ang = pos.float().unsqueeze(-1) * inv_freq[None, None, :]
        cos = ang.cos().unsqueeze(1).to(t.dtype)
        sin = ang.sin().unsqueeze(1).to(t.dtype)
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    h = x
    attn_weights_per_layer = []
    mask_4d = torch.where(mask_2d[:, None, :, :], 0.0, -1e9).to(h.dtype)
    for qkv, proj, mlp in layers:
        bsz, seq, dim = h.shape
        n_heads, head_dim = 4, dim // 4
        q, k, v = qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(bsz, seq, n_heads, head_dim).transpose(1, 2), pos_1d)
        k = apply_rope(k.view(bsz, seq, n_heads, head_dim).transpose(1, 2), pos_1d)
        v = v.view(bsz, seq, n_heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim) + mask_4d
        weights = torch.softmax(scores.float(), dim=-1).to(h.dtype)
        attn_weights_per_layer.append(weights)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
        h = h + proj(out)
        h = h + mlp(h)
    return h, attn_weights_per_layer


def check_b1_b2_b3_b4_core_torch():
    import torch
    from torch import nn

    constants = _load_module_direct("test_constants", PACKAGE / "models" / "unidrivevla" / "dense_heads" / "constants.py")
    assert "{speed:.2f}" in constants.B2D_SPEED_ONLY_USER_PROMPT_TEMPLATE
    assert "acceleration" not in constants.B2D_SPEED_ONLY_USER_PROMPT_TEMPLATE
    assert "acceleration" in constants.B2D_USER_PROMPT_TEMPLATE

    if importlib.util.find_spec("omegaconf") is not None:
        from drivevla.models.unidrivevla.dense_heads.lead_planning import (
            LeadPlanningMixin,
            N_FLOW_JOINT,
            N_FLOW_STABLE,
            N_ROUTE,
            N_WAYPOINT,
        )
        from drivevla.models.unidrivevla.dense_heads.utils import make_att_2d_masks
    else:
        _load_module_direct("drivevla.models.losses.flow_planning_loss",
                            PACKAGE / "models" / "losses" / "flow_planning_loss.py")
        utils_mod = _load_module_direct("drivevla.models.unidrivevla.dense_heads.utils",
                                        PACKAGE / "models" / "unidrivevla" / "dense_heads" / "utils.py")
        lead_mod = _load_module_direct("drivevla.models.unidrivevla.dense_heads.lead_planning",
                                       PACKAGE / "models" / "unidrivevla" / "dense_heads" / "lead_planning.py")
        LeadPlanningMixin = lead_mod.LeadPlanningMixin
        N_FLOW_JOINT = lead_mod.N_FLOW_JOINT
        N_FLOW_STABLE = lead_mod.N_FLOW_STABLE
        N_ROUTE = lead_mod.N_ROUTE
        N_WAYPOINT = lead_mod.N_WAYPOINT
        make_att_2d_masks = utils_mod.make_att_2d_masks

    class LeadFixture(LeadPlanningMixin, nn.Module):
        def __init__(self, *, lead_route_mode="flow_matching", lead_tp_empty_prob=0.0,
                     flow_noise_temperature=1.0, lead_fp32_speed_proj=False, dtype=torch.float32):
            super().__init__()
            self.action_dim = 2
            self.action_horizon = N_WAYPOINT
            self.num_commands = 6
            self.lead_route_mode = lead_route_mode
            self.lead_tp_empty_prob = lead_tp_empty_prob
            self.flow_noise_temperature = flow_noise_temperature
            self.lead_fp32_speed_proj = lead_fp32_speed_proj
            self.lead_inference_seed = 0
            self.min_period = 4e-3
            self.max_period = 4.0
            self._init_lead_planning(16, dtype)

        def sample_noise(self, shape, device):
            return torch.randn(shape, dtype=torch.float32, device=device)

    # --- B1: flow_noise_temperature=0.0 returns exact zeros without touching global RNG ---
    zero_fixture = LeadFixture(flow_noise_temperature=0.0)
    torch.manual_seed(1234)
    expected_next = float(torch.rand(()).item())
    torch.manual_seed(1234)
    z = zero_fixture._lead_flow_sample_noise((2, 8, 2), torch.device("cpu"), seed_offset=1)
    assert torch.equal(z, torch.zeros(2, 8, 2, dtype=torch.float32))
    assert float(torch.rand(()).item()) == expected_next, "temperature=0.0 must not consume global RNG"

    one_fixture = LeadFixture(flow_noise_temperature=1.0)
    half_fixture = LeadFixture(flow_noise_temperature=0.5)
    n1 = one_fixture._lead_flow_sample_noise((2, 8, 2), torch.device("cpu"), seed_offset=1)
    n_half = half_fixture._lead_flow_sample_noise((2, 8, 2), torch.device("cpu"), seed_offset=1)
    torch.testing.assert_close(n_half, n1 * 0.5)

    # --- B2: default lead_fp32_speed_proj=False keeps bit-exact bf16 parity; opt-in True removes bf16 quantization ---
    torch.manual_seed(7)
    bf16_default = LeadFixture(lead_fp32_speed_proj=False, dtype=torch.bfloat16).eval()
    bf16_fp32_speed = LeadFixture(lead_fp32_speed_proj=True, dtype=torch.bfloat16).eval()
    # 20.00 vs 20.06 m/s collapse to the SAME bfloat16 scalar (20.0)!
    assert torch.tensor(20.00, dtype=torch.bfloat16).item() == torch.tensor(20.06, dtype=torch.bfloat16).item()
    with torch.no_grad():
        for fx in (bf16_default, bf16_fp32_speed):
            fx.velocity_encoder.weight.fill_(10.0)
            fx.velocity_encoder.bias.zero_()
            fx.status_position_embedding.zero_()
    b1 = SimpleNamespace(command=torch.tensor([0]), ego_status=torch.tensor([[20.00]], dtype=torch.float32),
                         target_points=torch.zeros(1, 3, 2))
    b2 = SimpleNamespace(command=torch.tensor([0]), ego_status=torch.tensor([[20.06]], dtype=torch.float32),
                         target_points=torch.zeros(1, 3, 2))
    # Default False matches bf16 bit-for-bit (atol=0)
    lead_ref = bf16_default.velocity_encoder(b2.ego_status[:, :1].to(torch.bfloat16) / 25.0)
    got_default = bf16_default._lead_status_tokens(b2, torch.bfloat16)[:, 0]
    assert torch.equal(got_default, lead_ref), "default lead_fp32_speed_proj=False must match bf16 bit-exactly"
    # Opt-in True preserves sub-0.1 m/s highway speed resolution
    t1 = bf16_fp32_speed._lead_status_tokens(b1, torch.float32)[:, 0]
    t2 = bf16_fp32_speed._lead_status_tokens(b2, torch.float32)[:, 0]
    expected_delta = 10.0 * (0.06 / 25.0)
    torch.testing.assert_close(t2 - t1, torch.full_like(t1, expected_delta), atol=1e-4, rtol=1e-3)

    # --- B4: LEAD tp_null_token strict=True backward compatibility + p^(1/3) dropout rate ---
    legacy_lead = LeadFixture(lead_tp_empty_prob=0.0)
    assert "tp_null_token" not in legacy_lead.state_dict(), "default lead_tp_empty_prob=0 must not add tp_null_token"

    drop_lead = LeadFixture(lead_tp_empty_prob=0.5).train()
    assert "tp_null_token" in drop_lead.state_dict()
    with torch.no_grad():
        drop_lead.tp_encoder.weight.zero_()
        drop_lead.tp_encoder.bias.zero_()
        drop_lead.status_position_embedding.zero_()
        drop_lead.tp_null_token.fill_(7.0)
    torch.manual_seed(99)
    big_batch = SimpleNamespace(
        command=torch.zeros(4096, dtype=torch.long),
        ego_status=torch.zeros(4096, 1),
        target_points=torch.ones(4096, 3, 2),
    )
    toks = drop_lead._lead_status_tokens(big_batch, torch.float32)
    tp_is_null = (toks[:, 2:5, 0] == 7.0)
    all_three_dropped = tp_is_null.all(dim=1).float().mean().item()
    assert abs(all_three_dropped - 0.5) < 0.03, f"expected ~0.5 all-TP drop rate, got {all_three_dropped:.4f}"
    # Gradient flows into tp_null_token.
    toks.sum().backward()
    assert drop_lead.tp_null_token.grad is not None and drop_lead.tp_null_token.grad.abs().sum().item() > 0.0
    # Eval mode applies zero dropout.
    drop_lead.eval()
    eval_toks = drop_lead._lead_status_tokens(big_batch, torch.float32)
    assert not bool((eval_toks[:, 2:5, 0] == 7.0).any())

    # --- B3 + B4: Build custom suffix 2D mask and verify ZERO cross-draw leakage & decoupled TP->Traj isolation ---
    # Import helper logic cleanly without requiring timm/transformers in core mode by loading only static method check,
    # or building the exact same helper when full head is importable.
    def _build_mask(suffix_pad, suffix_marks, *, stable_len, draw_len, num_draws, lead_decoupled=False):
        try:
            from drivevla.models.unidrivevla.dense_heads.qwenvl3_vla_planning_head import QwenVL3APlanningHead
            return QwenVL3APlanningHead._build_custom_suffix_2d_mask(
                suffix_pad, suffix_marks, stable_len=stable_len, draw_len=draw_len,
                num_draws=num_draws, lead_decoupled=lead_decoupled,
            )
        except ImportError:
            # Verify directly against the source function AST/exec only if optional VLM deps absent in core mode.
            src = (PACKAGE / "models" / "unidrivevla" / "dense_heads" / "qwenvl3_vla_planning_head.py").read_text(encoding="utf-8")
            start = src.index("    def _build_custom_suffix_2d_mask(")
            end = src.index("    def _training_attention_masks(", start)
            block = "\n".join(line[4:] if line.startswith("    ") else line for line in src[start:end].splitlines())
            ns = {
                "torch": torch, "make_att_2d_masks": make_att_2d_masks,
                "N_FLOW_STABLE": N_FLOW_STABLE, "N_FLOW_JOINT": N_FLOW_JOINT, "N_ROUTE": N_ROUTE,
            }
            exec(block, ns)
            return ns["_build_custom_suffix_2d_mask"](
                suffix_pad, suffix_marks, stable_len=stable_len, draw_len=draw_len,
                num_draws=num_draws, lead_decoupled=lead_decoupled,
            )

    torch.manual_seed(42)
    dim = 16
    layers = [
        (nn.Linear(dim, 3 * dim), nn.Linear(dim, dim), nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)))
        for _ in range(2)
    ]

    # B3 test: K=4 packed draws with repeated suffix RoPE positions -> exact zero cross-draw leakage & K=1 equivalence!
    bsz, prefix_len, stable_len, draw_len, k_draws = 2, 4, N_FLOW_STABLE, N_FLOW_JOINT, 4
    suffix_len_4 = stable_len + k_draws * draw_len
    pad_4 = torch.ones((bsz, suffix_len_4), dtype=torch.bool)
    marks_4 = torch.zeros_like(pad_4)
    marks_4[:, 0] = marks_4[:, 5] = marks_4[:, stable_len] = True
    suf_mask_4 = _build_mask(pad_4, marks_4, stable_len=stable_len, draw_len=draw_len, num_draws=k_draws, lead_decoupled=False)

    full_mask_4 = torch.zeros((bsz, prefix_len + suffix_len_4, prefix_len + suffix_len_4), dtype=torch.bool)
    full_mask_4[:, :prefix_len, :prefix_len] = torch.tril(torch.ones((prefix_len, prefix_len), dtype=torch.bool))
    full_mask_4[:, prefix_len:, :prefix_len] = True
    full_mask_4[:, prefix_len:, prefix_len:] = suf_mask_4

    prefix_x = torch.randn(bsz, prefix_len, dim)
    stable_x = torch.randn(bsz, stable_len, dim)
    draw_xs = [torch.randn(bsz, draw_len, dim, requires_grad=True) for _ in range(k_draws)]
    pos_prefix = torch.arange(prefix_len).view(1, -1).expand(bsz, -1)
    pos_stable = prefix_len + torch.arange(1, stable_len + 1)
    pos_draw = prefix_len + torch.arange(stable_len + 1, stable_len + draw_len + 1)
    pos_4 = torch.cat([pos_prefix, torch.cat([pos_stable, *[pos_draw] * k_draws]).view(1, -1).expand(bsz, -1)], dim=1)

    seq_4 = torch.cat([prefix_x, stable_x, *draw_xs], dim=1)
    out_4, _ = _run_two_layer_rope_attention(seq_4, pos_4, full_mask_4, layers)
    d0_start = prefix_len + stable_len
    d0_end = d0_start + draw_len
    draw0_out_a = out_4[:, d0_start:d0_end]

    # Gradient of draw 0 loss w.r.t. draws 1, 2, 3 must be EXACT 0.0!
    draw0_out_a.pow(2).sum().backward()
    assert draw_xs[0].grad is not None and draw_xs[0].grad.abs().sum().item() > 0.0
    for k in range(1, k_draws):
        assert draw_xs[k].grad is not None and draw_xs[k].grad.abs().max().item() == 0.0, f"leakage into draw {k}"

    # Perturbing draws 1..3 changes draw 0 output by exact 0.0, and matches single-draw K=1!
    with torch.no_grad():
        seq_4_pert = torch.cat([prefix_x, stable_x, draw_xs[0].detach(), *(torch.randn_like(d) * 50.0 for d in draw_xs[1:])], dim=1)
        out_4_pert, _ = _run_two_layer_rope_attention(seq_4_pert, pos_4, full_mask_4, layers)
        torch.testing.assert_close(out_4_pert[:, d0_start:d0_end], draw0_out_a.detach(), atol=1e-6, rtol=1e-6)

        suffix_len_1 = stable_len + draw_len
        pad_1 = torch.ones((bsz, suffix_len_1), dtype=torch.bool)
        marks_1 = torch.zeros_like(pad_1)
        marks_1[:, 0] = marks_1[:, 5] = marks_1[:, stable_len] = True
        full_mask_1 = torch.zeros((bsz, prefix_len + suffix_len_1, prefix_len + suffix_len_1), dtype=torch.bool)
        full_mask_1[:, :prefix_len, :prefix_len] = torch.tril(torch.ones((prefix_len, prefix_len), dtype=torch.bool))
        full_mask_1[:, prefix_len:, :prefix_len] = True
        full_mask_1[:, prefix_len:, prefix_len:] = make_att_2d_masks(pad_1, marks_1)
        pos_1 = torch.cat([pos_prefix, torch.cat([pos_stable, pos_draw]).view(1, -1).expand(bsz, -1)], dim=1)
        out_1, _ = _run_two_layer_rope_attention(torch.cat([prefix_x, stable_x, draw_xs[0].detach()], dim=1), pos_1, full_mask_1, layers)
        torch.testing.assert_close(out_1[:, d0_start:d0_end], draw0_out_a.detach(), atol=1e-6, rtol=1e-6)

    # B4 decoupled mask test (training K=4 & inference):
    dec_mask_1 = _build_mask(pad_1, marks_1, stable_len=stable_len, draw_len=draw_len, num_draws=1, lead_decoupled=True)
    # Route [6:16] sees TP [2:5], does NOT see Traj [16:24]; Traj [16:24] sees Route [6:16], does NOT see TP [2:5].
    assert bool(dec_mask_1[:, 6:16, 2:5].all())
    assert not bool(dec_mask_1[:, 6:16, 16:24].any())
    assert bool(dec_mask_1[:, 16:24, 6:16].all())
    assert not bool(dec_mask_1[:, 16:24, 2:5].any())

    # Inference mask agrees identically.
    cached_pad = torch.ones((bsz, prefix_len + stable_len), dtype=torch.bool)
    inf_dec = LeadPlanningMixin._lead_flow_decoupled_joint_mask(bsz, cached_pad, torch.device("cpu"))
    tp_start = prefix_len + 2
    assert bool(inf_dec[:, :N_ROUTE, tp_start:tp_start + 3].all())
    assert not bool(inf_dec[:, :N_ROUTE, prefix_len + stable_len + N_ROUTE:].any())
    assert not bool(inf_dec[:, N_ROUTE:, tp_start:tp_start + 3].any())
    assert bool(inf_dec[:, N_ROUTE:, prefix_len + stable_len: prefix_len + stable_len + N_ROUTE].all())

    # Multi-layer gradient check: RouteFlow loss has EXACT 0.0 gradient w.r.t. TrajFlow across ALL layers!
    full_dec = torch.zeros((bsz, prefix_len + suffix_len_1, prefix_len + suffix_len_1), dtype=torch.bool)
    full_dec[:, :prefix_len, :prefix_len] = torch.tril(torch.ones((prefix_len, prefix_len), dtype=torch.bool))
    full_dec[:, prefix_len:, :prefix_len] = True
    full_dec[:, prefix_len:, prefix_len:] = dec_mask_1

    tp_x = torch.randn(bsz, 3, dim, requires_grad=True)
    stable_dec = torch.cat([stable_x[:, :2], tp_x, stable_x[:, 5:6]], dim=1)
    route_x = torch.randn(bsz, N_ROUTE, dim, requires_grad=True)
    traj_x = torch.randn(bsz, N_WAYPOINT, dim, requires_grad=True)
    out_dec, weights_dec = _run_two_layer_rope_attention(
        torch.cat([prefix_x, stable_dec, route_x, traj_x], dim=1), pos_1, full_dec, layers
    )
    r0, r1 = prefix_len + stable_len, prefix_len + stable_len + N_ROUTE
    t1 = r1 + N_WAYPOINT
    # Direct attention weight from TrajFlow to TP[2:5] is exact 0.0 in EVERY layer.
    for layer_idx, w in enumerate(weights_dec):
        assert w[:, :, r1:t1, tp_start:tp_start + 3].abs().max().item() == 0.0, f"layer {layer_idx} Traj->TP nonzero"
        assert w[:, :, r0:r1, r1:t1].abs().max().item() == 0.0, f"layer {layer_idx} Route->Traj nonzero"
    # RouteFlow loss -> zero grad on TrajFlow, non-zero grad on TP.
    out_dec[:, r0:r1].pow(2).sum().backward()
    assert traj_x.grad is not None and traj_x.grad.abs().max().item() == 0.0
    assert tp_x.grad is not None and tp_x.grad.abs().sum().item() > 0.0

    # Single-layer direct TrajFlow loss -> exact 0.0 direct gradient on TP[2:5] while non-zero on RouteFlow.
    tp_x2 = torch.randn(bsz, 3, dim, requires_grad=True)
    route_x2 = torch.randn(bsz, N_ROUTE, dim, requires_grad=True)
    traj_x2 = torch.randn(bsz, N_WAYPOINT, dim, requires_grad=True)
    stable_dec2 = torch.cat([stable_x[:, :2], tp_x2, stable_x[:, 5:6]], dim=1)
    out_1l, _ = _run_two_layer_rope_attention(
        torch.cat([prefix_x, stable_dec2, route_x2, traj_x2], dim=1), pos_1, full_dec, layers[:1]
    )
    out_1l[:, r1:t1].pow(2).sum().backward()
    assert tp_x2.grad is not None and tp_x2.grad.abs().max().item() == 0.0, "direct TP->Traj gradient must be 0"
    assert route_x2.grad is not None and route_x2.grad.abs().sum().item() > 0.0


# --------------------------------------------------------------------------- Full integration suite (OmegaConf/Hydra/Policy)

def check_full_integration():
    import torch
    from torch import nn
    from omegaconf import OmegaConf

    from drivevla.adapters import relocate_missing_assets
    from drivevla.adapters.unidrivevla import Profile, UniDriveVLAPolicy, head_kwargs
    from drivevla.infer import restore_checkpoint_agent_config
    from drivevla.serve import _relocate_missing_assets
    from drivevla.train.args import TrainArgs

    # 1. NAVSIM config has infer_use_gt_ego_status=True and passes it into forward_test, while locks False.
    nav_profile = Profile.from_config(OmegaConf.load(PACKAGE / "config" / "profile" / "navsim.yaml"))
    assert nav_profile.infer_use_gt_ego_status is True

    class CaptureHead(nn.Module):
        def __init__(self, horizon):
            super().__init__()
            self.horizon = horizon
            self.last = None
        def forward_test(self, **kwargs):
            self.last = kwargs
            bsz = kwargs["img"].shape[0]
            return {"traj": torch.zeros(bsz, self.horizon, 2)}

    nav_policy = UniDriveVLAPolicy.__new__(UniDriveVLAPolicy)
    nn.Module.__init__(nav_policy)
    nav_policy.profile = nav_profile
    nav_policy.head = CaptureHead(8)
    nav_policy.with_motion = False
    nav_policy.eval()
    nav_policy({"img": torch.zeros(1, 8, 3, 4, 4)})
    assert nav_policy.head.last.get("use_gt_ego_status") is True

    # 2. Validation of new Profile fields & head_kwargs forwarding.
    nusc_cfg = OmegaConf.load(PACKAGE / "config" / "profile" / "nuscenes.yaml")
    nusc_prof = Profile.from_config(nusc_cfg)
    assert nusc_prof.flow_noise_temperature == 1.0
    assert nusc_prof.infer_use_gt_ego_status is False
    assert nusc_prof.flow_num_noise_draws == 1
    assert nusc_prof.lead_tp_empty_prob == 0.0
    assert nusc_prof.lead_flow_decoupled_mask is False

    for bad_override in (
        {"flow_noise_temperature": -0.1},
        {"flow_num_noise_draws": 0},
        {"b2d_speed_only_status": True},
        {"train_pred_ego_status_prob": 1.5},
        {"lead_tp_empty_prob": 0.5},
        {"lead_flow_decoupled_mask": True},
    ):
        try:
            Profile.from_config(OmegaConf.merge(nusc_cfg, bad_override))
            raise AssertionError(f"expected Profile.from_config failure for {bad_override}")
        except ValueError:
            pass

    lead_cfg = OmegaConf.load(PACKAGE / "config" / "profile" / "lead.yaml")
    lead_prof = Profile.from_config(OmegaConf.merge(lead_cfg, {
        "delta_mean": [0.0, 0.0, 0.0], "delta_std": [1.0, 1.0, 1.0],
        "flow_noise_temperature": 0.0, "flow_num_noise_draws": 4,
        "lead_tp_empty_prob": 0.5, "lead_flow_decoupled_mask": True,
    }))
    kw = head_kwargs(lead_prof, "vlm", None, False, False, attn_implementation="sdpa")
    assert kw["flow_noise_temperature"] == 0.0 and kw["flow_num_noise_draws"] == 4
    assert kw["lead_tp_empty_prob"] == 0.5 and kw["lead_flow_decoupled_mask"] is True

    # 3. A0: infer.restore_checkpoint_agent_config relocates missing assets & honors B1/B2 runtime overrides.
    with tempfile.TemporaryDirectory(prefix="unidrive-a0-") as tmp:
        root = Path(tmp)
        vlm_dir = root / "qwen"
        vlm_dir.mkdir()
        anc_dir = root / "anchors" / "navsim"
        anc_dir.mkdir(parents=True)
        motion_file = anc_dir / "motion_6.npy"
        motion_file.write_bytes(b"stub")

        ckpt = root / "navsim.ckpt"
        nav_dict = OmegaConf.to_container(OmegaConf.load(PACKAGE / "config" / "profile" / "navsim.yaml"), resolve=True)
        nav_dict["anchors_dir"] = "/missing/machine-a/navsim"
        nav_dict["motion_anchor_path"] = "/missing/machine-a/motion_6.npy"
        nav_dict["infer_use_gt_ego_status"] = False
        torch.save({
            "state_dict": {"w": torch.tensor(1.0)},
            "agent_config": {
                "_target_": "drivevla.adapters.unidrivevla.UniDriveVLAPolicy",
                "vlm_path": "/missing/machine-a/qwen",
                "with_motion": False,
                "profile": nav_dict,
            },
        }, ckpt)

        infer_cfg = OmegaConf.create({
            "data_loader": "navsim",
            "profile": {"name": "navsim"},
            "agent": {"checkpoint_path": str(ckpt)},
        })
        with patch.dict(os.environ, {
            "UNIDRIVE_VLM_PATH": str(vlm_dir),
            "UNIDRIVE_ANCHORS_ROOT": str(root / "anchors"),
        }):
            ok = restore_checkpoint_agent_config(
                infer_cfg, ckpt,
                task_overrides=["profile.flow_noise_temperature=0.0", "profile.infer_use_gt_ego_status=true"],
            )
        assert ok is True
        assert infer_cfg.agent.vlm_path == str(vlm_dir)
        assert infer_cfg.agent.profile.anchors_dir == str(anc_dir)
        assert infer_cfg.agent.profile.motion_anchor_path == str(motion_file)
        assert infer_cfg.agent.profile.flow_noise_temperature == 0.0
        assert infer_cfg.agent.profile.infer_use_gt_ego_status is True
        assert _relocate_missing_assets is not None and relocate_missing_assets is not None

    # 4. TrainArgs new fields validate cleanly.
    train_yaml = OmegaConf.load(PACKAGE / "config" / "train.yaml")
    ta = TrainArgs.from_cfg(train_yaml)
    ta.validate(1)
    assert ta.keep_last_n_resume == 1 and ta.keep_last_n_epoch_ckpts == 0 and ta.step_watchdog_timeout_s == 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "core", "pyarrow", "full"), default="all")
    args = parser.parse_args(argv)

    if args.suite in ("all", "core"):
        check_a1_contract()
        check_a2_cache_manifest()
        check_a3_sharding_and_runtime_ops()
        check_a4_soup_and_dcp_pruning()
        check_a5_plausibility()
        check_a6_infra()
        check_b1_b2_b3_b4_core_torch()
        print("PASS core suite (A1-A6 + B1-B4 PyTorch/NumPy mechanics)")

    if args.suite == "pyarrow" or (args.suite == "all" and importlib.util.find_spec("pyarrow") is not None):
        check_a3_parquet()
        print("PASS pyarrow suite (Parquet trajectory export & strict coverage merge)")

    if args.suite in ("all", "full"):
        check_full_integration()
        print("PASS full integration suite (A0 + Profile + Policy + TrainArgs)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
