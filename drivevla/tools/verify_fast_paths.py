"""2-batch numerical parity gate comparing reference vs accelerated paths (sdpa/flex/compile/FSDP2).

Runs two deterministic no-dropout forward+backward batches on a reference execution path and a
candidate fast path, asserting forward loss parity and per-module gradient parity so silent
kernel/mask/compile regressions are caught before launching multi-GPU training.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _set_no_dropout(module: nn.Module) -> None:
    """Disable dropout layers while keeping train-mode autograd active."""
    for sub in module.modules():
        if isinstance(sub, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            sub.eval()


def _collect_grads(model: nn.Module) -> Dict[str, torch.Tensor]:
    grads: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            grads[name] = torch.zeros_like(param, dtype=torch.float32, device="cpu")
        else:
            grad = param.grad.full_tensor() if hasattr(param.grad, "full_tensor") else param.grad
            grads[name] = grad.detach().to(device="cpu", dtype=torch.float32)
    return grads


def _module_prefix(param_name: str) -> str:
    return param_name.rsplit(".", 1)[0] if "." in param_name else param_name


def compare_fast_path(
    ref_model: nn.Module,
    fast_model: nn.Module,
    batches: Sequence[Any],
    step_fn: Callable[[nn.Module, Any], torch.Tensor],
    *,
    loss_atol: float = 1e-3,
    grad_atol: float = 1e-2,
    grad_cos_min: float = 0.999,
    max_batches: int = 2,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compare forward loss and per-module gradients between reference and fast model over `max_batches`."""
    if max_batches < 1:
        raise ValueError("max_batches must be >= 1")
    selected = list(batches)[:max_batches]
    if not selected:
        raise ValueError("compare_fast_path requires at least 1 batch")

    ref_model.train()
    fast_model.train()
    _set_no_dropout(ref_model)
    _set_no_dropout(fast_model)

    batch_reports: List[Dict[str, Any]] = []
    failures: List[str] = []

    for idx, batch in enumerate(selected):
        ref_model.zero_grad(set_to_none=True)
        fast_model.zero_grad(set_to_none=True)

        torch.manual_seed(seed + idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + idx)
        ref_loss = step_fn(ref_model, batch)
        ref_loss.backward()
        ref_val = float(ref_loss.detach().float().item())
        ref_grads = _collect_grads(ref_model)

        torch.manual_seed(seed + idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + idx)
        fast_loss = step_fn(fast_model, batch)
        fast_loss.backward()
        fast_val = float(fast_loss.detach().float().item())
        fast_grads = _collect_grads(fast_model)

        if not (math.isfinite(ref_val) and math.isfinite(fast_val)):
            raise AssertionError(f"batch {idx}: non-finite loss (ref={ref_val}, fast={fast_val})")
        loss_diff = abs(ref_val - fast_val)
        if loss_diff > loss_atol:
            failures.append(f"batch {idx} loss diff {loss_diff:.6g} > {loss_atol:.6g} (ref={ref_val:.6f}, fast={fast_val:.6f})")

        if set(ref_grads.keys()) != set(fast_grads.keys()):
            missing = sorted(set(ref_grads) - set(fast_grads))
            extra = sorted(set(fast_grads) - set(ref_grads))
            raise AssertionError(f"parameter mismatch between ref and fast models: missing={missing[:5]}, extra={extra[:5]}")

        per_module: Dict[str, Dict[str, float]] = {}
        max_grad_diff = 0.0
        min_cos = 1.0
        for name, r_g in ref_grads.items():
            f_g = fast_grads[name]
            if not (torch.isfinite(r_g).all() and torch.isfinite(f_g).all()):
                failures.append(f"batch {idx} non-finite gradient in {name}")
                continue
            diff = float((r_g - f_g).abs().max().item()) if r_g.numel() else 0.0
            max_grad_diff = max(max_grad_diff, diff)
            r_norm = float(r_g.norm().item())
            f_norm = float(f_g.norm().item())
            if r_norm > 1e-8 or f_norm > 1e-8:
                cos = float(torch.dot(r_g.flatten(), f_g.flatten()).item() / max(r_norm * f_norm, 1e-12))
            else:
                cos = 1.0
            min_cos = min(min_cos, cos)

            mod = _module_prefix(name)
            entry = per_module.setdefault(mod, {"max_abs_diff": 0.0, "min_cos": 1.0})
            entry["max_abs_diff"] = max(entry["max_abs_diff"], diff)
            entry["min_cos"] = min(entry["min_cos"], cos)

            if diff > grad_atol:
                failures.append(f"batch {idx} grad {name}: max_abs_diff={diff:.6g} > {grad_atol:.6g}")
            if cos < grad_cos_min and max(r_norm, f_norm) > grad_atol:
                failures.append(f"batch {idx} grad {name}: cos={cos:.6f} < {grad_cos_min:.6f}")

        batch_reports.append({
            "batch": idx,
            "ref_loss": ref_val,
            "fast_loss": fast_val,
            "loss_abs_diff": loss_diff,
            "max_grad_abs_diff": max_grad_diff,
            "min_grad_cos": min_cos,
            "per_module": per_module,
        })

    report = {
        "passed": len(failures) == 0,
        "batches": batch_reports,
        "failures": failures,
    }
    if failures:
        raise AssertionError("fast-path numerical parity gate FAILED:\n  - " + "\n  - ".join(failures))
    return report


class _TinyAttentionBlock(nn.Module):
    def __init__(self, hidden: int = 32, heads: int = 4, use_sdpa: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.use_sdpa = use_sdpa
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, mask_4d: torch.Tensor) -> torch.Tensor:
        bsz, seq, hidden = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)
        if self.use_sdpa:
            y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + mask_4d
            weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            y = torch.matmul(weights, v)
        y = y.transpose(1, 2).contiguous().view(bsz, seq, hidden)
        return self.out(self.drop(y))


def run_self_test(*, use_compile: bool = False) -> Dict[str, Any]:
    torch.manual_seed(0)
    ref = _TinyAttentionBlock(hidden=32, heads=4, use_sdpa=False)
    fast = copy.deepcopy(ref)
    fast.use_sdpa = True
    if use_compile and hasattr(torch, "compile"):
        fast = torch.compile(fast)
    mask_2d = torch.tril(torch.ones((12, 12), dtype=torch.bool))
    mask_4d = torch.where(mask_2d[None, None], 0.0, -1e9)
    batches = [
        (torch.randn(2, 12, 32), mask_4d, torch.randn(2, 12, 32)),
        (torch.randn(2, 12, 32), mask_4d, torch.randn(2, 12, 32)),
    ]

    def step(model: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, m, target = batch
        return nn.functional.mse_loss(model(x, m), target)

    return compare_fast_path(ref, fast, batches, step, loss_atol=1e-5, grad_atol=1e-5, max_batches=2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run built-in 2-batch eager vs SDPA parity check")
    parser.add_argument("--compile", action="store_true", help="also wrap fast path with torch.compile in --self-test")
    args = parser.parse_args(argv)
    if args.self_test:
        report = run_self_test(use_compile=args.compile)
        for row in report["batches"]:
            print(
                f"PASS batch={row['batch']} loss_diff={row['loss_abs_diff']:.2e} "
                f"max_grad_diff={row['max_grad_abs_diff']:.2e} min_cos={row['min_grad_cos']:.6f}"
            )
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
