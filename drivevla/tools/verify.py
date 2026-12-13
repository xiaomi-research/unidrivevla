"""Unified 4-stage zero-drift numerical parity gate for UniDriveVLA.

Stages:
  1. `check_batch_parity`: exact/bounded equality of nested dataloader batches (pixels, K, ego_status, targets)
  2. `check_fwd_bwd_parity`: 2-batch deterministic forward loss & per-module gradient parity
     (reuses `drivevla.tools.verify_fast_paths.compare_fast_path`)
  3. `check_n_step_parity`: N-step real training parity (forward + backward + grad clip + optimizer step)
  4. `check_export_reload_parity`: checkpoint save -> `strict=True` reload -> deterministic eval parity
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - allow check_lmdb_parity/check_batch_parity without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if torch is not None:
    from drivevla.tools.verify_fast_paths import compare_fast_path, run_self_test as _run_fast_path_self_test
else:
    compare_fast_path = None  # type: ignore[assignment]
    _run_fast_path_self_test = None  # type: ignore[assignment]


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    if torch is not None and torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    try:
        from PIL import Image
        if isinstance(value, Image.Image):
            return np.asarray(value.convert("RGB"))
    except ImportError:
        pass
    return None


def _compare_values(
    path: str,
    a: Any,
    b: Any,
    *,
    float_atol: float,
    int_exact: bool,
    per_field: Dict[str, float],
    failures: List[str],
) -> None:
    arr_a = _to_numpy(a)
    arr_b = _to_numpy(b)
    if arr_a is not None or arr_b is not None:
        if arr_a is None or arr_b is None:
            failures.append(f"{path}: array/tensor type mismatch ({type(a).__name__} vs {type(b).__name__})")
            return
        if arr_a.shape != arr_b.shape:
            failures.append(f"{path}: shape mismatch {arr_a.shape} vs {arr_b.shape}")
            return
        if arr_a.dtype.kind in ("f", "c") or arr_b.dtype.kind in ("f", "c"):
            fa = arr_a.astype(np.float64, copy=False)
            fb = arr_b.astype(np.float64, copy=False)
            nan_a = np.isnan(fa)
            nan_b = np.isnan(fb)
            if not np.array_equal(nan_a, nan_b):
                failures.append(f"{path}: NaN mask mismatch")
                return
            valid = ~nan_a
            diff = float(np.max(np.abs(fa[valid] - fb[valid]))) if valid.any() else 0.0
            per_field[path] = diff
            if not math.isfinite(diff) or diff > float_atol:
                failures.append(f"{path}: max_abs_diff={diff:.6g} > {float_atol:.6g}")
        else:
            if int_exact:
                if not np.array_equal(arr_a, arr_b):
                    diff = float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64)))) if arr_a.size else 0.0
                    per_field[path] = diff
                    failures.append(f"{path}: exact non-float mismatch (max_diff={diff:.6g})")
                else:
                    per_field[path] = 0.0
            else:
                diff = float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64)))) if arr_a.size else 0.0
                per_field[path] = diff
                if diff > float_atol:
                    failures.append(f"{path}: max_abs_diff={diff:.6g} > {float_atol:.6g}")
        return

    if isinstance(a, Mapping) and isinstance(b, Mapping):
        keys_a, keys_b = set(a.keys()), set(b.keys())
        if keys_a != keys_b:
            failures.append(f"{path}: key mismatch missing={sorted(keys_a - keys_b)} extra={sorted(keys_b - keys_a)}")
            return
        for key in sorted(keys_a, key=str):
            sub = f"{path}.{key}" if path else str(key)
            _compare_values(sub, a[key], b[key], float_atol=float_atol, int_exact=int_exact, per_field=per_field, failures=failures)
        return

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            failures.append(f"{path}: length mismatch {len(a)} vs {len(b)}")
            return
        for idx, (va, vb) in enumerate(zip(a, b)):
            _compare_values(f"{path}[{idx}]", va, vb, float_atol=float_atol, int_exact=int_exact, per_field=per_field, failures=failures)
        return

    if isinstance(a, float) or isinstance(b, float):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            per_field[path] = 0.0
            return
        diff = abs(fa - fb)
        per_field[path] = diff
        if not math.isfinite(diff) or diff > float_atol:
            failures.append(f"{path}: scalar diff={diff:.6g} > {float_atol:.6g} ({fa} vs {fb})")
        return

    if a != b:
        failures.append(f"{path}: value mismatch ({a!r} vs {b!r})")
    else:
        per_field[path] = 0.0


def check_batch_parity(
    batch_a: Any,
    batch_b: Any,
    *,
    float_atol: float = 0.0,
    int_exact: bool = True,
    keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Stage 1: Verify exact or bounded numerical parity between two batches/samples."""
    per_field: Dict[str, float] = {}
    failures: List[str] = []
    if keys is not None and isinstance(batch_a, Mapping) and isinstance(batch_b, Mapping):
        sub_a = {k: batch_a[k] for k in keys if k in batch_a}
        sub_b = {k: batch_b[k] for k in keys if k in batch_b}
        _compare_values("batch", sub_a, sub_b, float_atol=float_atol, int_exact=int_exact, per_field=per_field, failures=failures)
    else:
        _compare_values("batch", batch_a, batch_b, float_atol=float_atol, int_exact=int_exact, per_field=per_field, failures=failures)
    max_diff = max(per_field.values()) if per_field else 0.0
    report = {
        "stage": "batch_parity",
        "passed": len(failures) == 0,
        "checked_fields": len(per_field),
        "max_abs_diff": float(max_diff),
        "per_field": per_field,
        "failures": failures,
    }
    if failures:
        raise AssertionError("Stage 1 batch parity FAILED:\n  - " + "\n  - ".join(failures))
    return report


def check_fwd_bwd_parity(
    ref_model: nn.Module,
    cand_model: nn.Module,
    batches: Sequence[Any],
    step_fn: Callable[[nn.Module, Any], torch.Tensor],
    *,
    loss_atol: float = 1e-3,
    grad_atol: float = 1e-2,
    grad_cos_min: float = 0.999,
    max_batches: int = 2,
    seed: int = 0,
) -> Dict[str, Any]:
    """Stage 2: Verify 2-batch deterministic forward loss and per-module gradient parity."""
    res = compare_fast_path(
        ref_model,
        cand_model,
        batches,
        step_fn,
        loss_atol=loss_atol,
        grad_atol=grad_atol,
        grad_cos_min=grad_cos_min,
        max_batches=max_batches,
        seed=seed,
    )
    res["stage"] = "fwd_bwd_parity"
    return res


def check_n_step_parity(
    ref_model: nn.Module,
    cand_model: nn.Module,
    batches: Sequence[Any],
    step_fn: Callable[[nn.Module, Any], torch.Tensor],
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer],
    *,
    num_steps: int = 3,
    max_grad_norm: Optional[float] = 1.0,
    loss_atol: float = 1e-4,
    param_atol: float = 1e-4,
    seed: int = 0,
) -> Dict[str, Any]:
    """Stage 3: Verify N-step training parity across forward, backward, grad clipping, and optimizer updates."""
    selected = list(batches)[: int(num_steps)]
    if len(selected) < 1:
        raise ValueError("check_n_step_parity requires at least 1 batch")

    opt_ref = optimizer_factory(ref_model)
    opt_cand = optimizer_factory(cand_model)
    ref_model.train()
    cand_model.train()

    step_reports: List[Dict[str, float]] = []
    failures: List[str] = []

    for step_idx, batch in enumerate(selected):
        opt_ref.zero_grad(set_to_none=True)
        torch.manual_seed(seed + step_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + step_idx)
        loss_ref = step_fn(ref_model, batch)
        loss_ref.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), max_grad_norm)
        opt_ref.step()

        opt_cand.zero_grad(set_to_none=True)
        torch.manual_seed(seed + step_idx)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + step_idx)
        loss_cand = step_fn(cand_model, batch)
        loss_cand.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(cand_model.parameters(), max_grad_norm)
        opt_cand.step()

        lr_val = float(loss_ref.detach().float().item())
        lc_val = float(loss_cand.detach().float().item())
        ldiff = abs(lr_val - lc_val)
        step_reports.append({"step": float(step_idx), "ref_loss": lr_val, "cand_loss": lc_val, "loss_abs_diff": ldiff})
        if not (math.isfinite(lr_val) and math.isfinite(lc_val)) or ldiff > loss_atol:
            failures.append(f"step {step_idx}: loss_diff={ldiff:.6g} > {loss_atol:.6g} (ref={lr_val:.6f}, cand={lc_val:.6f})")

    ref_params = dict(ref_model.named_parameters())
    cand_params = dict(cand_model.named_parameters())
    if set(ref_params) != set(cand_params):
        raise AssertionError("Parameter name mismatch between ref_model and cand_model")
    max_param_diff = 0.0
    for name, rp in ref_params.items():
        cp = cand_params[name]
        diff = float((rp.detach().float().cpu() - cp.detach().float().cpu()).abs().max().item()) if rp.numel() else 0.0
        max_param_diff = max(max_param_diff, diff)
        if not math.isfinite(diff) or diff > param_atol:
            failures.append(f"param {name}: max_abs_diff={diff:.6g} > {param_atol:.6g}")

    report = {
        "stage": "n_step_parity",
        "passed": len(failures) == 0,
        "steps": step_reports,
        "max_param_abs_diff": float(max_param_diff),
        "failures": failures,
    }
    if failures:
        raise AssertionError("Stage 3 N-step parity FAILED:\n  - " + "\n  - ".join(failures))
    return report


def check_export_reload_parity(
    model: nn.Module,
    eval_batch: Any,
    eval_fn: Callable[[nn.Module, Any], Any],
    *,
    atol: float = 0.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Stage 4: Verify checkpoint export -> strict reload -> deterministic evaluation parity."""
    model.eval()
    with torch.inference_mode():
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ref_out = eval_fn(model, eval_batch)

    reloaded = copy.deepcopy(model)
    with torch.no_grad():
        for p in reloaded.parameters():
            p.zero_()
    with TemporaryDirectory() as tmp:
        try:
            import safetensors  # noqa: F401
            ckpt = Path(tmp) / "export_check.safetensors"
        except ImportError:
            ckpt = Path(tmp) / "export_check.ckpt"
        from drivevla.distributed.checkpoint import load_model_checkpoint, save_model_checkpoint

        save_model_checkpoint(ckpt, model.state_dict(), metadata={"stage": "verify_stage4"})
        loaded_state, _ = load_model_checkpoint(ckpt, map_location="cpu")
        missing, unexpected = reloaded.load_state_dict(loaded_state, strict=True)
        if missing or unexpected:
            raise AssertionError(f"strict reload reported missing={missing}, unexpected={unexpected}")

    reloaded.eval()
    with torch.inference_mode():
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        reloaded_out = eval_fn(reloaded, eval_batch)

    batch_rep = check_batch_parity(ref_out, reloaded_out, float_atol=atol)
    return {
        "stage": "export_reload_parity",
        "passed": True,
        "max_abs_diff": batch_rep["max_abs_diff"],
        "checked_fields": batch_rep["checked_fields"],
    }


def _to_expected_rgb_array(val: Any) -> np.ndarray:
    if isinstance(val, (str, Path)):
        from PIL import Image

        with Image.open(val) as im:
            return np.asarray(im.convert("RGB"))
    return np.asarray(val)


def check_lmdb_parity(
    lmdb_dir: Path,
    expected_samples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], str]],
    *,
    image_decoder: str = "pil",
    float_atol: float = 0.0,
) -> Dict[str, Any]:
    """Verify an ``LMDBShardReader`` split reproduces reference sample tokens, shapes, arrays, and embedded views."""
    from drivevla.data.lmdb_store import LMDBShardReader

    reader = LMDBShardReader(Path(lmdb_dir), image_decoder=image_decoder, image_output="numpy")
    try:
        if len(reader) != len(expected_samples):
            raise AssertionError(f"LMDB length mismatch: reader={len(reader)} vs expected={len(expected_samples)}")
        max_diff = 0.0
        for idx, (exp_feat, exp_tgt, exp_tok) in enumerate(expected_samples):
            got_tok = reader.tokens[idx]
            if got_tok != exp_tok:
                raise AssertionError(f"LMDB token mismatch at idx {idx}: {got_tok!r} vs {exp_tok!r}")
            got_feat, got_tgt, _, got_imgs = reader.read_sample(got_tok, decode_images=True, image_output="numpy")
            exp_feat_cmp = dict(exp_feat)
            if got_imgs:
                exp_imgs: Optional[Dict[str, np.ndarray]] = None
                if "camera_paths" in exp_feat_cmp:
                    raw_cam_paths = (
                        exp_feat_cmp.pop("camera_paths")
                        if "camera_paths" not in got_feat
                        else exp_feat_cmp["camera_paths"]
                    )
                    exp_imgs = {str(v): _to_expected_rgb_array(im) for v, im in raw_cam_paths}
                elif isinstance(exp_feat_cmp.get("images"), Mapping):
                    raw_images = (
                        exp_feat_cmp.pop("images")
                        if "images" not in got_feat
                        else exp_feat_cmp["images"]
                    )
                    exp_imgs = {str(v): _to_expected_rgb_array(im) for v, im in raw_images.items()}
                elif isinstance(exp_feat_cmp.get("cameras"), list) and any(
                    isinstance(c, Mapping) and "image" in c for c in exp_feat_cmp["cameras"]
                ):
                    exp_imgs = {
                        str(c["view"]): _to_expected_rgb_array(c["image"])
                        for c in exp_feat_cmp["cameras"]
                        if isinstance(c, Mapping) and "image" in c
                    }
                    got_cams = got_feat.get("cameras")
                    if isinstance(got_cams, list):
                        exp_feat_cmp["cameras"] = [
                            (
                                {k: v for k, v in cam.items() if k != "image"}
                                if isinstance(cam, Mapping)
                                and (ci >= len(got_cams) or not (isinstance(got_cams[ci], Mapping) and "image" in got_cams[ci]))
                                else cam
                            )
                            for ci, cam in enumerate(exp_feat_cmp["cameras"])
                        ]
                if exp_imgs is None:
                    raise AssertionError(
                        f"LMDB sample {got_tok!r} contains embedded images {sorted(got_imgs)} "
                        "but expected_samples provided no reference images"
                    )
                ri = check_batch_parity(exp_imgs, got_imgs, float_atol=float_atol)
                max_diff = max(max_diff, ri["max_abs_diff"])
            r1 = check_batch_parity(exp_feat_cmp, got_feat, float_atol=float_atol)
            r2 = check_batch_parity(exp_tgt, got_tgt, float_atol=float_atol)
            max_diff = max(max_diff, r1["max_abs_diff"], r2["max_abs_diff"])
        return {"stage": "lmdb_parity", "passed": True, "samples": len(expected_samples), "max_abs_diff": max_diff}
    finally:
        reader.close()


def run_all_self_tests() -> Dict[str, Any]:
    """Execute CPU self-tests for all 4 zero-drift parity stages."""
    # Stage 1: nested batch parity
    b1 = {
        "image": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        "ego_status": torch.tensor([1.5, -0.25, float("nan")], dtype=torch.float32),
        "meta": {"command": "straight", "step": 3},
    }
    b2 = copy.deepcopy(b1)
    s1 = check_batch_parity(b1, b2, float_atol=0.0)

    # Stage 2: 2-batch eager vs SDPA forward+backward parity
    s2 = _run_fast_path_self_test(use_compile=False)
    s2["stage"] = "fwd_bwd_parity"

    # Stage 3: 3-step optimizer + grad-clip parity
    torch.manual_seed(7)
    ref_mlp = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 6))
    cand_mlp = copy.deepcopy(ref_mlp)
    batches = [(torch.randn(4, 16), torch.randn(4, 6)) for _ in range(3)]
    s3 = check_n_step_parity(
        ref_mlp,
        cand_mlp,
        batches,
        lambda m, b: nn.functional.l1_loss(m(b[0]), b[1]),
        lambda m: torch.optim.AdamW(m.parameters(), lr=1e-2),
        num_steps=3,
        max_grad_norm=1.0,
        loss_atol=1e-6,
        param_atol=1e-6,
        seed=11,
    )

    # Stage 4: export -> strict reload -> deterministic eval parity
    s4 = check_export_reload_parity(
        ref_mlp,
        batches[0][0],
        lambda m, x: {"pred_traj": m(x)},
        atol=0.0,
        seed=19,
    )
    return {"stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run CPU self-tests across all 4 parity stages")
    args = parser.parse_args(argv)
    if args.self_test:
        reports = run_all_self_tests()
        print(f"PASS Stage 1 (batch_parity): checked={reports['stage1']['checked_fields']} max_diff={reports['stage1']['max_abs_diff']:.2e}")
        print(f"PASS Stage 2 (fwd_bwd_parity): batches={len(reports['stage2']['batches'])}")
        print(f"PASS Stage 3 (n_step_parity): steps={len(reports['stage3']['steps'])} max_param_diff={reports['stage3']['max_param_abs_diff']:.2e}")
        print(f"PASS Stage 4 (export_reload_parity): max_diff={reports['stage4']['max_abs_diff']:.2e}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
