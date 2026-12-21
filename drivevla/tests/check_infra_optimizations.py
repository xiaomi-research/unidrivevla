"""CPU/GPU check for UniDriveVLA infra optimizations (zero numerical drift + fast I/O contracts)."""

import os
import socket
import sys
import tempfile
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivevla.adapters.unidrivevla import Profile, camera_inputs, load_bgr  # noqa: E402
from drivevla.distributed.checkpoint import (  # noqa: E402
    ResumeCheckpointer,
    _dcp_writer_threads,
    _is_sharded_model,
    _make_dcp_writer,
    export_model_state,
    load_model_checkpoint,
    save_model_checkpoint,
)
from drivevla.train.optim import CHUNK_NUMEL, MasterAdamW  # noqa: E402
from drivevla.train.trainer import Trainer  # noqa: E402


def _start_gloo():
    if dist.is_initialized():
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)


class _TinyCtx:
    rank = 0
    world_size = 1
    is_main = True
    device = torch.device("cpu")

    def barrier(self):
        pass

    def gloo_group(self):
        if not hasattr(self, "_g"):
            self._g = dist.new_group(backend="gloo")
        return self._g

    def all_reduce_mean(self, t):
        return t.detach().clone()


def check_master_adamw_chunking():
    assert CHUNK_NUMEL == (1 << 24), f"expected 64 MiB chunking (1<<24), got {CHUNK_NUMEL}"
    torch.manual_seed(7)
    m_ref = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64))
    m_opt = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64))
    with torch.no_grad():
        for p_r, p_o in zip(m_ref.parameters(), m_opt.parameters()):
            p_r.copy_(p_r.bfloat16())
            p_o.copy_(p_r)
    m_opt[0].bfloat16()  # mixed bf16 linear + fp32 layernorm
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3, weight_decay=1e-2, foreach=True)
    opt_new = MasterAdamW(m_opt.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(10):
        grads = [torch.randn_like(p).bfloat16() for p in m_ref.parameters()]
        for m, opt in ((m_ref, opt_ref), (m_opt, opt_new)):
            for p, g in zip(m.parameters(), grads):
                p.grad = g.to(p.dtype)
            opt.step()
            opt.zero_grad(set_to_none=True)
    for p_r, p_o in zip(m_ref.parameters(), m_opt.parameters()):
        master = opt_new.state[p_o].get("master", p_o)
        assert (master - p_r).abs().max().item() < 1e-6


def check_fast_export_and_hardlink_copy():
    class _TiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.trainable = nn.Linear(8, 8)
            self.frozen = nn.Linear(8, 8)
            self.frozen.requires_grad_(False)
            self.tied_frozen = self.frozen.weight
            self.register_buffer("buf", torch.arange(4, dtype=torch.float32))

    model = _TiedModel()
    assert not _is_sharded_model(model)

    full = export_model_state(model, save_frozen_params=True)
    assert set(full.keys()) == {"trainable.weight", "trainable.bias", "frozen.weight", "frozen.bias", "tied_frozen", "buf"}

    unfrozen = export_model_state(model, save_frozen_params=False)
    assert set(unfrozen.keys()) == {"trainable.weight", "trainable.bias", "buf"}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        last = root / "last.safetensors"
        best = root / "best.safetensors"
        save_model_checkpoint(last, full, metadata={"step": 1})
        trainer = Trainer.__new__(Trainer)
        trainer.copy_ckpt(last, best)
        # Hardlink shares inode on same filesystem, and atomic replace on `last` MUST NOT mutate `best`.
        assert best.is_file()
        with torch.no_grad():
            model.trainable.weight.add_(5.0)
        save_model_checkpoint(last, export_model_state(model, save_frozen_params=True), metadata={"step": 2})
        s_best, m_best = load_model_checkpoint(best)
        s_last, m_last = load_model_checkpoint(last)
        assert m_best["step"] == 1 and m_last["step"] == 2
        assert not torch.equal(s_best["trainable.weight"], s_last["trainable.weight"])


def check_dcp_multithreaded_roundtrip():
    _start_gloo()
    assert _dcp_writer_threads() >= 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "resume"
        writer = _make_dcp_writer(root / "probe")
        assert getattr(writer, "thread_count", 1) >= 1
        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4))
        opt = MasterAdamW(model.parameters(), lr=1e-3)
        x = torch.randn(2, 16)
        model(x).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        cp = ResumeCheckpointer(root, _TinyCtx(), async_save=False)
        cp.save(1, model, opt, {"epoch": 0, "global_step": 1, "best_val": 1.0})
        latest = cp.latest()
        assert latest is not None

        restored = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 4))
        restored_opt = MasterAdamW(restored.parameters(), lr=1e-3)
        cp.load(latest, restored, restored_opt)
        for p1, p2 in zip(model.parameters(), restored.parameters()):
            assert torch.equal(p1, p2)


def check_no_duplicate_save_resume_on_max_steps():
    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, features, targets, tokens):
            loss = (self.w * features["x"]).sum()
            return SimpleNamespace(loss=loss)

    model = _Toy()
    trainer = Trainer.__new__(Trainer)
    trainer.agent = model
    trainer.model = model
    trainer.ctx = _TinyCtx()
    trainer.args = SimpleNamespace(
        max_epochs=2,
        max_steps=2,
        grad_accum=1,
        grad_clip=0.0,
        log_every=100,
        save_every_n_steps=2,
        exact_resume=False,
        offload_saved_tensors=False,
        step_watchdog_timeout_s=0.0,
    )
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer.lr_scheduler = None
    trainer.lr_interval = "epoch"
    trainer.ema = None
    trainer.clip_params = list(model.parameters())
    trainer.train_loader = [({"x": torch.tensor([1.0])}, {}, ["t0"]), ({"x": torch.tensor([2.0])}, {}, ["t1"]),
                            ({"x": torch.tensor([3.0])}, {}, ["t2"])]
    trainer.start_epoch = trainer.resume_batch = trainer.epoch = trainer.global_step = trainer.micro = 0
    trainer.batch_in_epoch = 0
    trainer._resume_rank_state = None
    trainer._resume_epoch_complete = False
    calls = []
    trainer.save_resume = MethodType(lambda self, epoch, batch_in_epoch=None, epoch_complete=False: calls.append((self.global_step, epoch_complete)), trainer)
    trainer.end_epoch = MethodType(lambda self, epoch, _loss: self.save_resume(epoch, epoch_complete=True), trainer)
    trainer.train_loop()
    assert calls == [(2, True)], f"expected single end-of-epoch save_resume at step 2, got {calls}"


def check_camera_inputs_parity_and_delta_cache():
    rng = np.random.default_rng(42)
    img0 = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    img1 = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    profile = SimpleNamespace(name="test", cameras=("front", "back"), image_hw=(32, 48), train_resize=None)
    eye3 = np.eye(3, dtype=np.float64)
    eye4 = np.eye(4, dtype=np.float64)
    features = {
        "cameras": [
            {"view": "front", "image": img0, "intrinsic": eye3, "sensor2ego": eye4, "size": (96, 64)},
            {"view": "back", "image": img1, "intrinsic": eye3, "sensor2ego": eye4, "size": (96, 64)},
        ]
    }
    out = camera_inputs(features, profile, train=False)
    ref0 = load_bgr(img0, 32, 48).transpose(2, 0, 1)
    ref1 = load_bgr(img1, 32, 48).transpose(2, 0, 1)
    assert out["img"].shape == (2, 3, 32, 48) and out["img"].dtype == torch.uint8
    assert np.array_equal(out["img"][0].numpy(), ref0)
    assert np.array_equal(out["img"][1].numpy(), ref1)

    from drivevla.models.unidrivevla.dense_heads.qwenvl3_vla_planning_head import QwenVL3APlanningHead

    head = QwenVL3APlanningHead.__new__(QwenVL3APlanningHead)
    head.delta_mean = (2.0, -1.0)
    head.delta_std = (1.5, 0.5)
    x = torch.tensor([[[4.0, 0.5]]], dtype=torch.float32)
    normed = head.norm_delta(x)
    recovered = head.denorm_delta(normed)
    assert torch.allclose(recovered, x, atol=1e-5)
    head.delta_mean = (0.0, 0.0)
    assert torch.allclose(head.norm_delta(x), x / (torch.tensor([1.5, 0.5]) + 1e-6), atol=1e-6)


def check_device_prefetcher_overlap_and_exact_safety():
    from unittest.mock import patch
    from drivevla.data.prefetch import DevicePrefetcher

    class _RecordingLoader:
        def __init__(self, items, num_workers):
            self.items = list(items)
            self.num_workers = num_workers
            self.fetched = []

        def __len__(self):
            return len(self.items)

        def __iter__(self):
            for idx, item in enumerate(self.items):
                self.fetched.append(idx)
                yield item

    class _FakeStream:
        def __init__(self, _device=None):
            pass

        def wait_stream(self, _other):
            pass

    class _FakeStreamCtx:
        def __init__(self, _stream):
            pass

        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    # num_workers == 0: must NOT advance iterator before caller finishes yielded batch.
    loader_zero = _RecordingLoader([{"x": torch.tensor([i])} for i in range(4)], num_workers=0)
    with patch("torch.cuda.Stream", _FakeStream), \
         patch("torch.cuda.stream", _FakeStreamCtx), \
         patch("torch.cuda.current_stream", lambda _dev: _FakeStream()), \
         patch("drivevla.data.prefetch.to_device", side_effect=lambda obj, _dev: obj):
        prefetcher = DevicePrefetcher(loader_zero, torch.device("cuda"))
        seen_fetched_at_yield = []
        for batch in prefetcher:
            seen_fetched_at_yield.append((int(batch["x"].item()), list(loader_zero.fetched)))
        assert seen_fetched_at_yield == [(0, [0]), (1, [0, 1]), (2, [0, 1, 2]), (3, [0, 1, 2, 3])], seen_fetched_at_yield

    # num_workers > 0 on CUDA: MUST prefetch batch k+1 BEFORE yielding batch k for true H2D overlap.
    loader_workers = _RecordingLoader([{"x": torch.tensor([i])} for i in range(4)], num_workers=2)
    with patch("torch.cuda.Stream", _FakeStream), \
         patch("torch.cuda.stream", _FakeStreamCtx), \
         patch("torch.cuda.current_stream", lambda _dev: _FakeStream()), \
         patch("drivevla.data.prefetch.to_device", side_effect=lambda obj, _dev: obj):
        prefetcher = DevicePrefetcher(loader_workers, torch.device("cuda"))
        seen_fetched_at_yield = []
        for batch in prefetcher:
            seen_fetched_at_yield.append((int(batch["x"].item()), list(loader_workers.fetched)))
        assert seen_fetched_at_yield == [
            (0, [0, 1]), (1, [0, 1, 2]), (2, [0, 1, 2, 3]), (3, [0, 1, 2, 3])
        ], seen_fetched_at_yield


def check_photometric_apply_bgr_and_turbojpeg_singleton():
    from unittest.mock import patch
    from PIL import Image
    from drivevla.adapters.unidrivevla import _load_bgr_view
    from drivevla.data import lmdb_store
    from drivevla.data.augment import PhotoMetricDistortion

    rng = np.random.default_rng(123)
    aug = PhotoMetricDistortion()
    for seed in range(25):
        rgb = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
        np.random.seed(seed)
        ref = np.asarray(aug(Image.fromarray(rgb)))[:, :, ::-1]
        np.random.seed(seed)
        fast = aug.apply_bgr(rgb[:, :, ::-1])
        assert np.array_equal(fast, ref), f"seed {seed} mismatch between apply_bgr and __call__"
        np.random.seed(seed)
        via_view = _load_bgr_view(rgb, 32, 48, image_augment=SimpleNamespace(transforms=[aug]))
        assert np.array_equal(via_view, ref), f"seed {seed} mismatch via _load_bgr_view fast path"

    created = []

    class _FakeTurbo:
        def __init__(self):
            created.append(os.getpid())

        def decode(self, raw, pixel_format=None):
            return np.zeros((4, 4, 3), dtype=np.uint8)

    fake_mod = SimpleNamespace(TJPF_RGB=0, TurboJPEG=_FakeTurbo)
    lmdb_store._TURBOJPEG_SINGLETON = None
    lmdb_store._TURBOJPEG_PID = None
    with patch.dict(sys.modules, {"turbojpeg": fake_mod}):
        lmdb_store.decode_image_bytes(b"fake", decoder="turbojpeg", output="numpy")
        lmdb_store.decode_image_bytes(b"fake", decoder="turbojpeg", output="numpy")
        assert len(created) == 1, f"expected 1 TurboJPEG singleton per process, got {len(created)}"
        lmdb_store._TURBOJPEG_PID = -1  # simulate fork PID change
        lmdb_store.decode_image_bytes(b"fake", decoder="turbojpeg", output="numpy")
        assert len(created) == 2, f"expected fresh TurboJPEG after PID change, got {len(created)}"
    lmdb_store._TURBOJPEG_SINGLETON = None
    lmdb_store._TURBOJPEG_PID = None


def check_ema_chunked_update_parity():
    from drivevla.train import ema as ema_mod

    torch.manual_seed(11)
    m_ref = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 16), nn.LayerNorm(16))
    m_chk = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 16), nn.LayerNorm(16))
    with torch.no_grad():
        for p1, p2 in zip(m_ref.parameters(), m_chk.parameters()):
            p2.copy_(p1)
    m_ref[0].bfloat16()
    m_chk[0].bfloat16()

    old_chunk = ema_mod.EMA_CHUNK_NUMEL
    try:
        ema_mod.EMA_CHUNK_NUMEL = 1 << 24
        ref = ema_mod.EMA(m_ref, decay=0.99)
        ema_mod.EMA_CHUNK_NUMEL = 64  # force multi-chunk updates
        chk = ema_mod.EMA(m_chk, decay=0.99)
        assert len(chk._chunks) > 1
        for _ in range(5):
            with torch.no_grad():
                for p1, p2 in zip(m_ref.parameters(), m_chk.parameters()):
                    delta = torch.randn_like(p1) * 0.05
                    p1.add_(delta)
                    p2.add_(delta)
            ref.update()
            chk.update()
        for s1, s2 in zip(ref.shadow, chk.shadow):
            assert torch.equal(s1, s2), "chunked EMA update diverged from unchunked"
    finally:
        ema_mod.EMA_CHUNK_NUMEL = old_chunk


def check_static_suffix_cache_and_eval_context():
    from drivevla.adapters import eval_inference_context
    from drivevla.models.unidrivevla.dense_heads.qwenvl3_vla_planning_head import (
        QwenVL3APlanningHead,
        _StaticSuffixCache,
        _wrap_static_suffix_cache,
    )

    torch.manual_seed(5)
    bsz, n_kv, prefix_len, head_dim = 2, 4, 12, 8
    orig_ks = [torch.randn(bsz, n_kv, prefix_len, head_dim) for _ in range(3)]
    orig_vs = [torch.randn(bsz, n_kv, prefix_len, head_dim) for _ in range(3)]
    fake_dynamic = SimpleNamespace(
        key_cache=[k.clone() for k in orig_ks],
        value_cache=[v.clone() for v in orig_vs],
        get_seq_length=lambda: prefix_len,
    )
    wrapped = _wrap_static_suffix_cache(fake_dynamic, prefix_len, max_suffix_len=6)
    assert isinstance(wrapped, _StaticSuffixCache) and len(wrapped) == 3

    for step in range(4):
        QwenVL3APlanningHead._trim_kv_cache(wrapped, prefix_len)
        assert wrapped.get_seq_length() == prefix_len
        new_len = 5 if step < 3 else 9  # step 3 tests defensive buffer growth > max_suffix_len
        for layer_idx in range(3):
            nk = torch.randn(bsz, n_kv, new_len, head_dim)
            nv = torch.randn(bsz, n_kv, new_len, head_dim)
            out_k, out_v = wrapped.update(nk, nv, layer_idx)
            ref_k = torch.cat([orig_ks[layer_idx], nk], dim=-2)
            ref_v = torch.cat([orig_vs[layer_idx], nv], dim=-2)
            assert torch.equal(out_k, ref_k) and torch.equal(out_v, ref_v)
        assert wrapped.get_seq_length() == prefix_len + new_len

    # Mock non-tensor cache must pass through untouched.
    mock_cache = SimpleNamespace(seq_len=prefix_len)
    assert _wrap_static_suffix_cache(mock_cache, prefix_len, 6) is mock_cache

    # Standalone plain module enters inference_mode; DDP/FSDP would stay in no_grad.
    plain = nn.Linear(4, 4)
    with eval_inference_context(plain):
        assert torch.is_inference_mode_enabled()


def check_lead_and_b2d_fast_paths():
    from drivevla.adapters.unidrivevla import _load_bgr_view
    from drivevla.data.bench2drive import connect_lanes, near_town_lanes, nearby_trigger_indices, to_lidar
    from drivevla.data.lead_infos import _map_lines
    from drivevla.models.unidrivevla.dense_heads.lead_planning import LeadPlanningMixin

    # 1. _load_bgr_view identity fast path (LEAD 384x384 & closed-loop) matches PIL round-trip bit-identically.
    rng = np.random.default_rng(99)
    strip_bgr = rng.integers(0, 256, (384, 1152, 3), dtype=np.uint8)
    rgb_view = strip_bgr[:, 384:768, ::-1]  # non-contiguous RGB slice (zero-copy from LEAD strip)
    fast_bgr = _load_bgr_view(rgb_view, 384, 384, geometry={"flip": False, "rotate": 0.0})
    assert np.array_equal(fast_bgr, strip_bgr[:, 384:768])

    # 2. Spatial town-map index + connect_lanes matches brute-force scan bit-identically.
    n_lanes = 200
    lane_pts, lane_sample_pts, lane_types, lane_ids, lane_topos = [], [], [], [], []
    kinds = ("Broken", "Solid", "SolidSolid", "Center")
    for i in range(n_lanes):
        base_x = float((i % 20 - 10) * 20.0)
        base_y = float((i // 20 - 5) * 20.0)
        pts = np.stack([
            np.linspace(base_x, base_x + 10.0, 5),
            np.linspace(base_y, base_y + 5.0, 5),
            np.zeros(5),
        ], axis=-1)
        lane_pts.append(pts)
        lane_sample_pts.append(pts[::2])
        lane_types.append(kinds[i % len(kinds)])
        lane_ids.append([i, 0])
        lane_topos.append([[i + 1, 0]] if i + 1 < n_lanes and i % 4 != 3 else [])
    trig_pts = [
        np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [5.0, 2.0, 0.0]]),
        np.array([[150.0, 150.0, 0.0], [155.0, 155.0, 0.0]]),
    ]
    town = {
        "lane_points": lane_pts,
        "lane_sample_points": lane_sample_pts,
        "lane_types": lane_types,
        "lane_ids": lane_ids,
        "lane_topos": lane_topos,
        "trigger_volumes_points": trig_pts,
        "trigger_volumes_types": ["Solid", "Broken"],
    }
    w2l = np.eye(4, dtype=np.float64)
    w2l[:2, 3] = [-5.0, -3.0]
    origin = np.linalg.inv(w2l)[:2, 3]
    ref_near = [i for i, pts in enumerate(town["lane_sample_points"])
                if np.min(np.linalg.norm(np.asarray(pts)[:, :2] - origin, axis=-1)) < 50.0]
    assert near_town_lanes(town, origin, 50.0) == ref_near
    assert list(nearby_trigger_indices(town, origin, w2l)) == [0]
    lines = _map_lines(town, w2l)
    assert len(lines) > 0 and all(len(xy) > 1 for _, xy in lines)

    # 3. Branchless NaN-safe _lead_route_traj_consistency_loss: exact zero loss & zero finite grad when no overlap.
    mixin = LeadPlanningMixin()
    pred_traj = torch.randn(2, 8, 2, requires_grad=True)
    pred_route = torch.randn(2, 10, 2, requires_grad=True)
    gt_route = torch.stack([torch.arange(1.0, 11.0), torch.zeros(10)], dim=-1).unsqueeze(0).expand(2, -1, -1).clone()
    gt_traj = torch.full((2, 8, 2), float("nan"))
    gt_mask = torch.zeros(2, 8)
    loss = mixin._lead_route_traj_consistency_loss(pred_traj, pred_route, gt_traj, gt_mask, gt_route, torch.tensor([0.2, 0.5]))
    assert loss.item() == 0.0 and torch.isfinite(loss)
    g_t, g_r = torch.autograd.grad(loss, (pred_traj, pred_route))
    assert torch.isfinite(g_t).all() and g_t.eq(0).all()
    assert torch.isfinite(g_r).all() and g_r.eq(0).all()


def main():
    check_master_adamw_chunking()
    check_fast_export_and_hardlink_copy()
    check_dcp_multithreaded_roundtrip()
    check_no_duplicate_save_resume_on_max_steps()
    check_camera_inputs_parity_and_delta_cache()
    check_device_prefetcher_overlap_and_exact_safety()
    check_photometric_apply_bgr_and_turbojpeg_singleton()
    check_ema_chunked_update_parity()
    check_static_suffix_cache_and_eval_context()
    check_lead_and_b2d_fast_paths()
    print("OK: all infra optimization checks passed")


if __name__ == "__main__":
    main()
