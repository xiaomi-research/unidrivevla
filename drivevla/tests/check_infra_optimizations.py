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


def main():
    check_master_adamw_chunking()
    check_fast_export_and_hardlink_copy()
    check_dcp_multithreaded_roundtrip()
    check_no_duplicate_save_resume_on_max_steps()
    check_camera_inputs_parity_and_delta_cache()
    print("OK: all infra optimization checks passed")


if __name__ == "__main__":
    main()
