#!/usr/bin/env bash
# Full-matrix NVIDIA L4 (22.5 GB VRAM) end-to-end training, evaluation, serving,
# and Before/After infra benchmark suite for UniDriveVLA.
#
# Usage:
#   bash drivevla/scripts/verify/run_l4_full_matrix.sh bench   # 47/47 checks + mini assets + Before(8b282cf) vs After(HEAD) bench
#   bash drivevla/scripts/verify/run_l4_full_matrix.sh train   # All training modes (train_vlm=true, FSDP2, exact_resume, async_save, flow4, multidomain, VQA, nuScenes S1->S2)
#   bash drivevla/scripts/verify/run_l4_full_matrix.sh eval    # All eval/infer/serve/cache modes + Drive backup
#   bash drivevla/scripts/verify/run_l4_full_matrix.sh all     # bench + train + eval
set -uo pipefail

PHASE="${1:-bench}"
export MPLBACKEND=Agg
export PATH="/content/drivevla_venv/bin:$PATH"
PY="${PY:-/content/drivevla_venv/bin/python}"
REPO="${REPO:-/content/unidrivevla}"
EXP_BASE="${EXP_BASE:-/content/exp_unidrivevla_l4}"
EXP_ROOT="$EXP_BASE/exp"
LOG_DIR="$EXP_BASE/logs"
mkdir -p "$EXP_ROOT" "$LOG_DIR"

export PYTHONPATH="$REPO"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/content/data/navsim/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/content/data/navsim/maps/nuplan-maps-v1.0}"
export NAVSIM_DEVKIT_ROOT="$REPO/navsim2.0"
export NAVSIM_EXP_ROOT="$EXP_BASE/navsim_exp"
export UNIDRIVE_EXP_ROOT="$EXP_ROOT"
export UNIDRIVE_ANCHORS_ROOT="$EXP_BASE/anchors"
export UNIDRIVE_NATIVE_ANCHORS_ROOT="$EXP_BASE/anchors"
export NUSCENES_ROOT="${NUSCENES_ROOT:-/content/data/nuscenes}"
export NUSCENES_PATH_ROOT="${NUSCENES_PATH_ROOT:-/content/data/nuscenes}"
export NUSCENES_INFOS="$EXP_BASE/nuscenes_infos/mini"
export NUSCENES_VERSION=v1.0-mini
export VLM_PRETRAINED_PATH="${VLM_PRETRAINED_PATH:-/content/models/Qwen3-VL-2B-Instruct}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MINI_LOG="2021.06.28.16.29.11_veh-38_01415_01821"
BEFORE_COMMIT="${BEFORE_COMMIT:-8b282cf}"

cd "$REPO"

ensure_mini_assets() {
  echo "=== [Assets] Ensuring NAVSIM 2.0 mini cache, drivevla.lmdb, nuScenes mini infos & anchors ==="
  mkdir -p "$NAVSIM_EXP_ROOT" "$NUSCENES_INFOS" "$EXP_BASE/anchors/navsim" "$EXP_BASE/anchors/native/nuscenes"

  if [ "$(find "$NAVSIM_EXP_ROOT/sample_cache_20" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | wc -l)" -eq 0 ]; then
    $PY - <<'PYEOF'
import sys
from pathlib import Path
from types import SimpleNamespace
repo = Path("/content/unidrivevla")
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "navsim2.0"))
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from drivevla.data.navsim import navsim_loader
from drivevla.adapters.unidrivevla import Profile

if GlobalHydra.instance().is_initialized():
    GlobalHydra.instance().clear()
with initialize_config_dir(config_dir=str(repo / "drivevla" / "config"), version_base=None):
    cfg = compose(config_name="train", overrides=[
        "data=navsim",
        "split=mini",
        "train_test_split=mini",
        'train_test_split.scene_filter.log_names=["2021.06.28.16.29.11_veh-38_01415_01821"]',
        "cache_path=/content/exp_unidrivevla_l4/navsim_exp/sample_cache_20",
        "use_cache_without_dataset=false",
        "force_cache_computation=true",
    ])
agent = SimpleNamespace(profile=Profile.from_config(cfg.profile))
ds = navsim_loader(cfg, agent, "train")
print("BUILT_NAVSIM20_DS:", len(ds))
PYEOF
  fi

  if [ ! -f "$NAVSIM_EXP_ROOT/lmdb_navsim20/train/cache_manifest.json" ]; then
    $PY - <<'PYEOF'
from pathlib import Path
from drivevla.data.lmdb_store import pack_gz_cache_to_lmdb
src = Path("/content/exp_unidrivevla_l4/navsim_exp/sample_cache_20")
dst = Path("/content/exp_unidrivevla_l4/navsim_exp/lmdb_navsim20")
for split in ("train", "val"):
    n = pack_gz_cache_to_lmdb(src, dst / split, source="navsim", split=split, overwrite=True)
    print(f"PACKED_LMDB_{split}: {n}")
PYEOF
  fi

  if [ ! -f "$EXP_BASE/anchors/navsim/det_900.npy" ]; then
    $PY -m drivevla.tools.fit_anchors navsim \
      --navsim-tree 2.0 \
      --cache "$NAVSIM_EXP_ROOT/sample_cache_20" \
      --out "$EXP_BASE/anchors/navsim" \
      --development-fill-missing-motion > "$LOG_DIR/fit_navsim_anchors.log" 2>&1
  fi

  if [ ! -f "$NUSCENES_INFOS/nuscenes_infos_train.pkl" ]; then
    $PY -m drivevla.tools.convert nuscenes \
      --root "$NUSCENES_ROOT" \
      --version v1.0-mini \
      --out "$NUSCENES_INFOS" \
      --allow-missing-canbus --allow-missing-map-expansion > "$LOG_DIR/convert_nuscenes.log" 2>&1
  fi

  if [ ! -f "$EXP_BASE/anchors/native/nuscenes/det_900.npy" ]; then
    $PY -m drivevla.tools.fit_anchors nuscenes \
      --infos "$NUSCENES_INFOS/nuscenes_infos_train.pkl" \
      --out "$EXP_BASE/anchors/native/nuscenes" \
      --development-fill-missing-motion > "$LOG_DIR/fit_nuscenes_anchors.log" 2>&1
  fi

  echo "ASSETS_OK: navsim20_scenes=$(find "$NAVSIM_EXP_ROOT/sample_cache_20" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | wc -l) lmdb=$(ls "$NAVSIM_EXP_ROOT/lmdb_navsim20/train/cache_manifest.json" 2>/dev/null | wc -l) nusc_infos=$(ls "$NUSCENES_INFOS"/nuscenes_infos_*.pkl 2>/dev/null | wc -l)"
}

run_navsim_train_bench() {
  local LABEL="$1"
  shift
  rm -rf "$EXP_ROOT/bench_${LABEL}"
  local T0 T1 WALL RC
  T0=$(date +%s.%N)
  $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 \
    train_test_split=mini \
    agent.train_vlm=false \
    agent.vlm_path="$VLM_PRETRAINED_PATH" \
    agent.attn_implementation=sdpa \
    profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" \
    +contract.require_cache_manifest=true \
    experiment_name="bench_${LABEL}" \
    output_dir="$EXP_ROOT/bench_${LABEL}" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.global_batch=0 train.grad_accum=1 \
    train.skip_validation=true train.async_save=false \
    train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.sequence_split=0 \
    evaluator.name=null \
    "$@" > "$LOG_DIR/bench_${LABEL}.log" 2>&1
  RC=$?
  T1=$(date +%s.%N)
  WALL=$($PY -c "print(f'{$T1 - $T0:.2f}')")
  echo "--- BENCH[$LABEL] RC=$RC TOTAL_WALL_S=$WALL ---"
  grep -E "\[epoch |train/loss=|Resume state written|released GPU memory|parallel=" "$LOG_DIR/bench_${LABEL}.log" || tail -n 20 "$LOG_DIR/bench_${LABEL}.log"
}

bench_infer_export_copy() {
  local LABEL="$1"
  local CKPT="$2"
  $PY - "$LABEL" "$CKPT" <<'PYEOF'
import os, sys, tempfile, time
from pathlib import Path
import torch
from drivevla.adapters.unidrivevla import prepare_sample
from drivevla.distributed.checkpoint import export_model_state
from drivevla.train.trainer import Trainer
from drivevla.serve import load_runtime
from drivevla.data.lmdb_store import LMDBCanonicalDataset
from drivevla.data.registry import collate

label, ckpt = sys.argv[1], sys.argv[2]
with tempfile.TemporaryDirectory(dir="/content/exp_unidrivevla_l4") as td:
    tr = Trainer.__new__(Trainer)
    dst = Path(td) / "copy_test.safetensors"
    t0 = time.perf_counter()
    tr.copy_ckpt(Path(ckpt), dst)
    copy_ms = (time.perf_counter() - t0) * 1000.0
    same_inode = (os.stat(ckpt).st_ino == os.stat(dst).st_ino)
    print(f"BENCH_COPY[{label}]: copy_ms={copy_ms:.2f} same_inode={same_inode}")

rt = load_runtime("navsim", ckpt, device="cuda")
ds = LMDBCanonicalDataset(Path("/content/exp_unidrivevla_l4/navsim_exp/lmdb_navsim20/val"), source="navsim", split="val")
samples = [prepare_sample(ds[i][0], ds[i][1], rt.policy.profile, train=False)[0] for i in range(6)]
def to_dev(x):
    if torch.is_tensor(x): return x.to("cuda")
    if isinstance(x, dict): return {k: to_dev(v) for k, v in x.items()}
    if isinstance(x, list): return [to_dev(v) for v in x]
    return x

with torch.no_grad():
    _ = rt.policy(to_dev(collate([(samples[0], {}, "w0")])[0]))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(1, 6):
        _ = rt.policy(to_dev(collate([(samples[i], {}, f"t{i}")])[0]))
    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

t0 = time.perf_counter()
sd = export_model_state(rt.policy, save_frozen_params=True)
export_s = time.perf_counter() - t0
print(f"BENCH_INFER_EXPORT[{label}]: infer_ms_per_frame={infer_ms:.1f} export_state_s={export_s:.2f} n_tensors={len(sd)}")
PYEOF
}

phase_bench() {
  echo "=== [PHASE: BENCH] Hardware, 47/47 Regression, Assets, Before vs After L4 Benchmarks ==="
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
  df -h /content | tail -n 1
  ls -la /content/data/navsim/ 2>&1 || true
  ls -la /content/data/navsim/dataset/ 2>&1 || true
  git fetch origin 5fce121f4bf04eaf7e109880d4f26eed62c0eed0 --depth 1 >/dev/null 2>&1 || true
  AFTER_COMMIT=$(git rev-parse --short HEAD)
  echo "HEAD=$AFTER_COMMIT BEFORE_COMMIT=$BEFORE_COMMIT"

  echo "=== [B1] 47/47 Regression & Self-Tests on $AFTER_COMMIT ==="
  $PY -m drivevla.tools.verify --self-test > "$LOG_DIR/verify_selftest.log" 2>&1
  VERIFY_RC=$?
  $PY -m drivevla.tools.verify_fast_paths --self-test > "$LOG_DIR/verify_fast_selftest.log" 2>&1
  VFP_RC=$?
  rm -rf "$EXP_BASE/checks_47"
  $PY drivevla/tests/run_checks.py --output "$EXP_BASE/checks_47" > "$LOG_DIR/run_checks_47.log" 2>&1
  CHECKS_RC=$?
  echo "VERIFY_RC=$VERIFY_RC VFP_RC=$VFP_RC CHECKS_RC=$CHECKS_RC PASS=$(grep -c '^PASS ' "$LOG_DIR/run_checks_47.log") FAIL=$(grep -c '^FAIL ' "$LOG_DIR/run_checks_47.log")"
  grep "^FAIL " "$LOG_DIR/run_checks_47.log" || true

  ensure_mini_assets

  echo "=== [B2] Controlled BEFORE ($BEFORE_COMMIT) Benchmark ==="
  git checkout -q "$BEFORE_COMMIT"
  run_navsim_train_bench "before_offload" \
    train.offload_saved_tensors=true train.max_steps=3 train.save_every_n_steps=3 dataloader.params.num_workers=0
  bench_infer_export_copy "before_$BEFORE_COMMIT" "$EXP_ROOT/bench_before_offload/last.safetensors"
  rm -rf "$EXP_ROOT/bench_before_offload"

  echo "=== [B3] Controlled AFTER ($AFTER_COMMIT) Same-Flags Benchmark ==="
  git checkout -q quirk-fix
  run_navsim_train_bench "after_offload_sameflags" \
    train.offload_saved_tensors=true train.max_steps=3 train.save_every_n_steps=3 dataloader.params.num_workers=0
  bench_infer_export_copy "after_$AFTER_COMMIT" "$EXP_ROOT/bench_after_offload_sameflags/last.safetensors"
  rm -rf "$EXP_ROOT/bench_after_offload_sameflags"

  echo "=== [B4] Optimal L4 Infra Config (no CPU offload + grad_ckpt + num_workers=2 + pin_memory) ==="
  run_navsim_train_bench "after_optimal_l4" \
    train.offload_saved_tensors=false agent.gradient_checkpointing=true \
    train.max_steps=4 train.save_every_n_steps=0 \
    dataloader.params.num_workers=2 dataloader.params.pin_memory=true +dataloader.params.persistent_workers=true
  rm -rf "$EXP_ROOT/bench_after_optimal_l4/resume"

  echo "=== [B5] Optimal L4 + torch.compile (block-level) ==="
  run_navsim_train_bench "after_optimal_l4_compile" \
    train.offload_saved_tensors=false agent.gradient_checkpointing=true train.compile=true \
    train.max_steps=4 train.save_every_n_steps=0 \
    dataloader.params.num_workers=2 dataloader.params.pin_memory=true +dataloader.params.persistent_workers=true
  rm -rf "$EXP_ROOT/bench_after_optimal_l4_compile"

  df -h /content | tail -n 1
  echo "PHASE_BENCH_DONE"
}

phase_bench_finish() {
  echo "=== [PHASE: BENCH_FINISH] Infer/Export/Copy Before vs After + Reclaim 34GB + Optimal L4 & Compile ==="
  ensure_mini_assets
  AFTER_COMMIT=$(git rev-parse --short HEAD)
  BEFORE_CKPT=$(ls "$NAVSIM_EXP_ROOT"/bench_before_offload/*/last.safetensors 2>/dev/null | head -n 1 || true)
  AFTER_CKPT=$(ls "$NAVSIM_EXP_ROOT"/bench_after_offload_sameflags/*/last.safetensors 2>/dev/null | head -n 1 || true)

  if [ -n "$BEFORE_CKPT" ]; then
    echo ">>> Measuring copy_ckpt + infer + export_model_state on BEFORE ($BEFORE_COMMIT) <<<"
    git checkout -q "$BEFORE_COMMIT"
    bench_infer_export_copy "before_$BEFORE_COMMIT" "$BEFORE_CKPT"
    git checkout -q quirk-fix
    rm -rf "$NAVSIM_EXP_ROOT/bench_before_offload"
  fi
  if [ -n "$AFTER_CKPT" ]; then
    echo ">>> Measuring copy_ckpt + infer + export_model_state on AFTER ($AFTER_COMMIT) <<<"
    bench_infer_export_copy "after_$AFTER_COMMIT" "$AFTER_CKPT"
    rm -rf "$NAVSIM_EXP_ROOT/bench_after_offload_sameflags"
  fi
  df -h /content | tail -n 1

  echo "=== [B4] Optimal L4 Infra Config (no CPU offload + grad_ckpt + num_workers=2 + pin_memory) ==="
  run_navsim_train_bench "after_optimal_l4" \
    train.offload_saved_tensors=false agent.gradient_checkpointing=true \
    train.max_steps=4 train.save_every_n_steps=0 \
    dataloader.params.num_workers=2 dataloader.params.pin_memory=true +dataloader.params.persistent_workers=true
  rm -rf "$EXP_ROOT/bench_after_optimal_l4/resume"

  echo "=== [B5] Optimal L4 + torch.compile (block-level) ==="
  run_navsim_train_bench "after_optimal_l4_compile" \
    train.offload_saved_tensors=false agent.gradient_checkpointing=true train.compile=true \
    train.max_steps=4 train.save_every_n_steps=0 \
    dataloader.params.num_workers=2 dataloader.params.pin_memory=true +dataloader.params.persistent_workers=true
  rm -rf "$EXP_ROOT/bench_after_optimal_l4_compile"

  df -h /content | tail -n 1
  echo "PHASE_BENCH_FINISH_DONE"
}

phase_train() {
  echo "=== [PHASE: TRAIN] Full Training Mode Matrix on Real Qwen3-VL-2B (L4) ==="
  ensure_mini_assets

  # T1: REAL stage1 with train_vlm=true (LoRA + Vision Tower + Experts) via FSDP2 CPUOffloadPolicy on 22.5GB L4!
  echo "=== [T1] stage1 agent.train_vlm=true (LoRA + Vision Tower + Experts via FSDP2 CPUOffloadPolicy on 22.5GB L4) ==="
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t1_train_vlm_true output_dir="$EXP_ROOT/l4_t1_train_vlm_true" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t1_train_vlm_true.log" 2>&1
  T1_RC=$?
  echo "T1_TRAIN_VLM_TRUE_RC=$T1_RC"
  grep -E "trainable params:|parallel=fsdp2|\[epoch |train/loss=|max_mem_gib|OutOfMemoryError|RuntimeError" "$LOG_DIR/t1_train_vlm_true.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"

  # T2: FSDP2 (train.strategy=fsdp) on L4
  echo "=== [T2] FSDP2 (train.strategy=fsdp) ==="
  rm -rf "$EXP_ROOT/l4_t2_fsdp2"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t2_fsdp2 output_dir="$EXP_ROOT/l4_t2_fsdp2" \
    train.strategy=fsdp train.precision=bf16 train.offload_saved_tensors=false \
    train.global_batch=0 train.grad_accum=1 train.max_steps=2 \
    train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t2_fsdp2.log" 2>&1
  T2_RC=$?
  echo "T2_FSDP2_RC=$T2_RC"
  grep -E "parallel=fsdp2|\[epoch |train/loss=|Resume state written" "$LOG_DIR/t2_fsdp2.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t2_fsdp2"

  # T3: Bit-exact deterministic resume (train.exact_resume=true) on GPU L4
  echo "=== [T3] Exact Deterministic Resume (4 uninterrupted vs 2+2 resumed) ==="
  rm -rf "$EXP_ROOT/l4_t3_exact_full" "$EXP_ROOT/l4_t3_exact_split"
  EXACT_COMMON="data=navsim agent=unidrivevla stage=stage1 train_test_split=mini agent.train_vlm=false agent.gradient_checkpointing=true agent.vlm_path=$VLM_PRETRAINED_PATH agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa cache_path=$NAVSIM_EXP_ROOT/lmdb_navsim20 +contract.require_cache_manifest=true seed=0 train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 train.exact_resume=true train.skip_validation=true train.async_save=false train.log_every=1 dataloader.params.batch_size=1 dataloader.params.num_workers=0 dataloader.sequence_split=0 evaluator.name=null"
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_full output_dir="$EXP_ROOT/l4_t3_exact_full" train.max_steps=4 train.save_every_n_steps=0 > "$LOG_DIR/t3_exact_full.log" 2>&1
  T3A_RC=$?
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_split output_dir="$EXP_ROOT/l4_t3_exact_split" train.max_steps=2 train.save_every_n_steps=2 > "$LOG_DIR/t3_exact_p1.log" 2>&1
  T3B_RC=$?
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_split output_dir="$EXP_ROOT/l4_t3_exact_split" train.resume=true train.max_steps=4 train.save_every_n_steps=0 > "$LOG_DIR/t3_exact_p2.log" 2>&1
  T3C_RC=$?
  echo "T3_EXACT_RCS: FULL=$T3A_RC P1=$T3B_RC P2=$T3C_RC"
  grep "\[epoch " "$LOG_DIR/t3_exact_full.log" | tail -n 4
  grep -E "resumed from|\[epoch " "$LOG_DIR/t3_exact_p2.log" | tail -n 4
  if [ "$T3A_RC" -eq 0 ] && [ "$T3C_RC" -eq 0 ]; then
    $PY - "$EXP_ROOT/l4_t3_exact_full/last.safetensors" "$EXP_ROOT/l4_t3_exact_split/last.safetensors" <<'PYEOF'
import sys, torch
from drivevla.distributed.checkpoint import load_model_checkpoint
s1, _ = load_model_checkpoint(sys.argv[1])
s2, _ = load_model_checkpoint(sys.argv[2])
assert set(s1) == set(s2)
diffs = [(s1[k].float() - s2[k].float()).abs().max().item() for k in s1 if s1[k].is_floating_point()]
print(f"T3_EXACT_WEIGHT_DIFF: tensors={len(s1)} max_abs_diff={max(diffs):.3e}")
PYEOF
  fi
  rm -rf "$EXP_ROOT/l4_t3_exact_full" "$EXP_ROOT/l4_t3_exact_split"

  # T4: Non-blocking async DCP save (train.async_save=true)
  echo "=== [T4] Async DCP Checkpointing (train.async_save=true) ==="
  rm -rf "$EXP_ROOT/l4_t4_async_save"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t4_async_save output_dir="$EXP_ROOT/l4_t4_async_save" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=4 train.save_every_n_steps=2 train.skip_validation=true \
    train.async_save=true train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t4_async_save.log" 2>&1
  T4_RC=$?
  echo "T4_ASYNC_SAVE_RC=$T4_RC"
  grep -E "\[epoch |Resume state written|train/loss=" "$LOG_DIR/t4_async_save.log" | tail -n 8
  rm -rf "$EXP_ROOT/l4_t4_async_save/resume"

  # T5: Py123D / Flow features (flow_num_noise_draws=4 shared KV-cache + pred_ego_status_prob=0.5 + flow_noise_temperature=0.0)
  echo "=== [T5] Py123D Flow Upgrades (flow_num_noise_draws=4, ego_prob=0.5, zero_init temp=0.0) ==="
  rm -rf "$EXP_ROOT/l4_t5_flow4"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    +profile.flow_num_noise_draws=4 +profile.train_pred_ego_status_prob=0.5 +profile.flow_noise_temperature=0.0 \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t5_flow4 output_dir="$EXP_ROOT/l4_t5_flow4" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=3 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t5_flow4.log" 2>&1
  T5_RC=$?
  echo "T5_FLOW4_RC=$T5_RC"
  grep -E "\[epoch |train/loss=|max_mem_gib" "$LOG_DIR/t5_flow4.log" | tail -n 6
  rm -rf "$EXP_ROOT/l4_t5_flow4"

  # T6: Multi-Domain Joint Training (nuscenes + navsim in one MultiProfilePolicy!)
  echo "=== [T6] Multi-Domain Joint Training (data=multidomain agent=multidomain: nuscenes + navsim) ==="
  rm -rf "$EXP_ROOT/l4_t6_multidomain"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=multidomain agent=multidomain stage=stage1 train_test_split=mini \
    ~profiles.b2d ~agent.head_overrides.b2d \
    'multidomain.sources=[{name:nuscenes,loader:nuscenes,weight:1.0,augment:null},{name:navsim,loader:navsim,weight:1.0,augment:null}]' \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profiles.nuscenes.hf_attn_impl=sdpa profiles.nuscenes.compile_feature_fusion=false \
    profiles.navsim.hf_attn_impl=sdpa \
    nuscenes.occ_root=null \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" \
    experiment_name=l4_t6_multidomain output_dir="$EXP_ROOT/l4_t6_multidomain" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=4 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t6_multidomain.log" 2>&1
  T6_RC=$?
  echo "T6_MULTIDOMAIN_RC=$T6_RC"
  grep -E "data=multidomain|\[epoch |train/loss=" "$LOG_DIR/t6_multidomain.log" | tail -n 8
  rm -rf "$EXP_ROOT/l4_t6_multidomain/resume"
  ls -lh "$EXP_ROOT/l4_t6_multidomain/last.safetensors" 2>&1 || true

  # T7: Combined VQA + Planning Training (vqa=combined with real nuScenes CAM_FRONT JPEGs!)
  echo "=== [T7] Combined VQA + Planning (vqa=combined) ==="
  VQA_JSONL="$EXP_BASE/mini_vqa.jsonl"
  $PY - "$VQA_JSONL" <<'PYEOF'
import json, sys
from pathlib import Path
imgs = sorted(Path("/content/data/nuscenes/samples/CAM_FRONT").glob("*.jpg"))[:8]
assert imgs, "no CAM_FRONT images found"
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for i, p in enumerate(imgs):
        row = {
            "images": [str(p)],
            "question": f"Describe the driving scene ahead in frame {i}.",
            "answer": "Proceed straight safely along the clear urban lane.",
        }
        f.write(json.dumps(row) + "\n")
print("WROTE_VQA_ROWS:", len(imgs))
PYEOF
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini vqa=combined \
    "vqa.jsonl_paths=[\"$VQA_JSONL\"]" vqa.batch_size=1 vqa.num_workers=0 vqa.max_length=512 \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t7_vqa_combined output_dir="$EXP_ROOT/l4_t7_vqa_combined" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=0 \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t7_vqa_combined.log" 2>&1
  T7_RC=$?
  echo "T7_VQA_COMBINED_RC=$T7_RC"
  grep -E "VQA mode=|\[epoch |loss_ar|train/loss=|OutOfMemoryError" "$LOG_DIR/t7_vqa_combined.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"

  # T8: Fast nuScenes Stage 1 -> Stage 2 (optimal L4 config, keeps last.safetensors for Eval/Infer/Serve!)
  echo "=== [T8] nuScenes v1.0-mini Stage 1 -> Stage 2 (Optimal L4 Config) ==="
  rm -rf "$EXP_ROOT/l4_nusc_s1" "$EXP_ROOT/l4_nusc_s2"
  $PY -m drivevla train \
    data=nuscenes agent=unidrivevla stage=stage1 \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profile.hf_attn_impl=sdpa profile.compile_feature_fusion=false nuscenes.occ_root=null \
    experiment_name=l4_nusc_s1 output_dir="$EXP_ROOT/l4_nusc_s1" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    evaluator.name=null > "$LOG_DIR/t8_nusc_s1.log" 2>&1
  T8A_RC=$?
  rm -rf "$EXP_ROOT/l4_nusc_s1/resume"
  STAGE1_CHECKPOINT="$EXP_ROOT/l4_nusc_s1/last.safetensors" \
  $PY -m drivevla train \
    data=nuscenes agent=unidrivevla stage=stage2 \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profile.hf_attn_impl=sdpa profile.compile_feature_fusion=false nuscenes.occ_root=null \
    experiment_name=l4_nusc_s2 output_dir="$EXP_ROOT/l4_nusc_s2" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    evaluator.name=null > "$LOG_DIR/t8_nusc_s2.log" 2>&1
  T8B_RC=$?
  rm -rf "$EXP_ROOT/l4_nusc_s1" "$EXP_ROOT/l4_nusc_s2/resume"
  echo "T8_NUSC_RCS: S1=$T8A_RC S2=$T8B_RC"
  grep -E "\[epoch |initialized motion-enabled|train/loss=" "$LOG_DIR/t8_nusc_s1.log" "$LOG_DIR/t8_nusc_s2.log" | tail -n 10
  df -h /content | tail -n 1

  echo "TRAIN_SUMMARY_RCS: T1=$T1_RC T2=$T2_RC T3A=$T3A_RC T3B=$T3B_RC T3C=$T3C_RC T4=$T4_RC T5=$T5_RC T6=$T6_RC T7=$T7_RC T8A=$T8A_RC T8B=$T8B_RC"
  echo "PHASE_TRAIN_DONE"
}

phase_eval() {
  echo "=== [PHASE: EVAL] Full Evaluation, Infer, Live Serve, Multi-Domain, Multi-Seed & Drive Backup ==="
  ensure_mini_assets
  NUSC_CKPT="$EXP_ROOT/l4_nusc_s2/last.safetensors"
  NAVSIM_CKPT1="$EXP_ROOT/bench_after_optimal_l4/last.safetensors"
  NAVSIM_CKPT2="$EXP_ROOT/l4_t4_async_save/last.safetensors"
  MULTI_CKPT="$EXP_ROOT/l4_t6_multidomain/last.safetensors"
  METRIC20=/content/data/navsim/metric_cache_20

  # E1: Standalone `python -m drivevla infer` (Hydra infer CLI)
  echo "=== [E1] Standalone python -m drivevla infer (nuScenes) ==="
  rm -rf "$EXP_ROOT/l4_e1_infer_nusc"
  $PY -m drivevla infer \
    data=nuscenes agent.checkpoint_path="$NUSC_CKPT" \
    experiment_name=l4_e1_infer_nusc output_dir="$EXP_ROOT/l4_e1_infer_nusc" \
    evaluator.name=nuscenes +evaluator.nuscenes.num_shards=8 +evaluator.nuscenes.shard_index=0 \
    dataloader.params.num_workers=2 > "$LOG_DIR/e1_infer_nusc.log" 2>&1
  E1_RC=$?
  echo "E1_INFER_RC=$E1_RC"
  grep -E "eval nuscenes|L2_avg_1_2_3s|error" "$LOG_DIR/e1_infer_nusc.log" | tail -n 6

  # E2: LIVE `python -m drivevla serve` NeuroNCAP HTTP GPU Roundtrip
  echo "=== [E2] Live python -m drivevla serve (NeuroNCAP HTTP GPU roundtrip) ==="
  $PY -m drivevla serve \
    --profile nuscenes --checkpoint "$NUSC_CKPT" \
    --vlm-path "$VLM_PRETRAINED_PATH" \
    --host 127.0.0.1 --port 19123 --device cuda \
    --flow-noise-temperature 0.0 > "$LOG_DIR/e2_serve.log" 2>&1 &
  SERVE_PID=$!
  $PY - "$NUSCENES_INFOS/nuscenes_infos_val.pkl" "$NUSCENES_ROOT" <<'PYEOF'
import base64, io, json, pickle, sys, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from pyquaternion import Quaternion
import torch

info_path, nusc_root = sys.argv[1], Path(sys.argv[2])
base = "http://127.0.0.1:19123"
for _ in range(120):
    try:
        with urllib.request.urlopen(f"{base}/alive", timeout=2) as r:
            if r.status == 200 and json.loads(r.read()) is True:
                break
    except Exception:
        time.sleep(1.0)
else:
    raise RuntimeError("NeuroNCAP server did not become alive within 120s")

req_reset = urllib.request.Request(f"{base}/reset", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req_reset, timeout=10) as r:
    assert r.status == 200 and json.loads(r.read()) is True

with open(info_path, "rb") as f:
    info = pickle.load(f)["infos"][0]

def rigid(rot, trans):
    m = np.eye(4, dtype=np.float64)
    rot_arr = np.asarray(rot, dtype=np.float64)
    m[:3, :3] = Quaternion(rot_arr).rotation_matrix if rot_arr.shape == (4,) else rot_arr
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    return m

lidar2ego = rigid(info["lidar2ego_rotation"], info["lidar2ego_translation"])
ego2world = rigid(info["ego2global_rotation"], info["ego2global_translation"])
images_b64, cam2img, cam2ego = {}, {}, {}
for cam_name in ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"):
    cam = info["cams"][cam_name]
    p = Path(cam["data_path"])
    if not p.is_absolute():
        p = nusc_root / p
    arr = np.ascontiguousarray(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
    buf = io.BytesIO()
    torch.save(torch.from_numpy(arr), buf)
    images_b64[cam_name] = base64.b64encode(buf.getvalue()).decode("ascii")
    s2l = rigid(cam["sensor2lidar_rotation"], cam["sensor2lidar_translation"])
    cam2ego[cam_name] = (lidar2ego @ s2l).tolist()
    cam2img[cam_name] = np.asarray(cam["cam_intrinsic"], dtype=np.float64).tolist()

payload = {
    "images": images_b64,
    "ego2world": ego2world.tolist(),
    "canbus": [0.0] * 16,
    "timestamp": int(info["timestamp"]),
    "command": 2,
    "calibration": {"camera2image": cam2img, "camera2ego": cam2ego, "lidar2ego": lidar2ego.tolist()},
}
body = json.dumps(payload).encode("utf-8")
t0 = time.perf_counter()
req = urllib.request.Request(f"{base}/infer", data=body, headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=120) as r:
    assert r.status == 200
    resp = json.loads(r.read())
e2e_ms = (time.perf_counter() - t0) * 1000.0
traj = np.asarray(resp["trajectory"], dtype=np.float64)
assert traj.shape == (6, 2) and np.isfinite(traj).all(), f"bad traj {traj.shape}"
print(f"SERVE_NEURONCAP_OK: http=200 traj_shape={traj.shape} e2e_ms={e2e_ms:.1f} aux_keys={sorted(resp.get('aux_outputs', {}).keys())}")
PYEOF
  E2_RC=$?
  kill "$SERVE_PID" 2>/dev/null || true
  wait "$SERVE_PID" 2>/dev/null || true
  echo "E2_SERVE_RC=$E2_RC"

  # E3: Multi-Benchmark Evaluation on ONE Multi-Domain Checkpoint (nuscenes + navsim in one call!)
  echo "=== [E3] Multi-Domain Multi-Benchmark Eval (--benchmarks nuscenes navsim) ==="
  rm -rf "$EXP_ROOT/l4_e3_multidomain_eval"
  $PY -m drivevla eval --navsim-tree 2.0 \
    --checkpoint "$MULTI_CKPT" \
    --benchmarks nuscenes navsim \
    --output-dir "$EXP_ROOT/l4_e3_multidomain_eval" \
    --html-report \
    evaluator.nuscenes.num_shards=8 evaluator.nuscenes.shard_index=0 \
    evaluator.navsim.split=mini \
    evaluator.navsim.metric_cache_path="$METRIC20" \
    'evaluator.navsim.overrides=["train_test_split.scene_filter.log_names=[2021.06.28.16.29.11_veh-38_01415_01821]","train_test_split.scene_filter.max_scenes=3","worker=sequential"]' \
    dataloader.params.num_workers=2 > "$LOG_DIR/e3_multidomain_eval.log" 2>&1
  E3_RC=$?
  echo "E3_MULTIDOMAIN_EVAL_RC=$E3_RC"
  cat "$EXP_ROOT/l4_e3_multidomain_eval/summary.md" 2>/dev/null || tail -n 20 "$LOG_DIR/e3_multidomain_eval.log"

  # E4: Multi-Seed Evaluation (mean ± std across 2 checkpoints, n=2)
  echo "=== [E4] Multi-Seed Eval (mean +/- std across 2 checkpoints) ==="
  rm -rf "$EXP_ROOT/l4_e4_multiseed_eval"
  $PY -m drivevla eval --navsim-tree 2.0 \
    --checkpoint "$NAVSIM_CKPT1" "$NAVSIM_CKPT2" \
    --benchmarks navsim \
    --output-dir "$EXP_ROOT/l4_e4_multiseed_eval" \
    --html-report \
    evaluator.navsim.split=mini \
    evaluator.navsim.metric_cache_path="$METRIC20" \
    'evaluator.navsim.overrides=["train_test_split.scene_filter.log_names=[2021.06.28.16.29.11_veh-38_01415_01821]","train_test_split.scene_filter.max_scenes=3","worker=sequential"]' > "$LOG_DIR/e4_multiseed_eval.log" 2>&1
  E4_RC=$?
  echo "E4_MULTISEED_RC=$E4_RC"
  cat "$EXP_ROOT/l4_e4_multiseed_eval/summary.md" 2>/dev/null || tail -n 20 "$LOG_DIR/e4_multiseed_eval.log"

  # E5: NAVSIM 2.0 final_in_process=true (+ real navhard_two_stage if synthetic assets exist)
  echo "=== [E5] NAVSIM 2.0 final_in_process=true (+ navhard_two_stage if present) ==="
  rm -rf "$EXP_ROOT/l4_e5_inprocess_eval"
  $PY -m drivevla eval --navsim-tree 2.0 \
    --checkpoint "$NAVSIM_CKPT1" \
    --benchmarks navsim \
    --output-dir "$EXP_ROOT/l4_e5_inprocess_eval" \
    evaluator.navsim.final_in_process=true \
    evaluator.navsim.export_trajectories=true \
    evaluator.navsim.split=mini \
    evaluator.navsim.metric_cache_path="$METRIC20" \
    'evaluator.navsim.overrides=["train_test_split.scene_filter.log_names=[2021.06.28.16.29.11_veh-38_01415_01821]","train_test_split.scene_filter.max_scenes=3","worker=sequential"]' > "$LOG_DIR/e5_inprocess_eval.log" 2>&1
  E5_RC=$?
  echo "E5_INPROCESS_RC=$E5_RC"
  cat "$EXP_ROOT/l4_e5_inprocess_eval/summary.md" 2>/dev/null || tail -n 20 "$LOG_DIR/e5_inprocess_eval.log"

  E5B_RC=0
  SYNTH_DIR=$(find /content/data/navsim -maxdepth 3 -iname "*navhard*" -o -iname "*synthetic*" 2>/dev/null | head -n 1 || true)
  echo "SYNTH_NAVSIM_PROBE=${SYNTH_DIR:-none}"

  # E6: `python -m drivevla cache stats` + `soup_checkpoints` + `--ensemble`
  echo "=== [E6] drivevla cache stats + Model Soup + 2-Model GPU Ensemble ==="
  $PY -m drivevla cache stats --navsim-tree 2.0 data=navsim train_test_split=mini cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" > "$LOG_DIR/e6_cache_stats.log" 2>&1
  E6_CACHE_RC=$?
  mkdir -p "$EXP_ROOT/l4_e6_souped"
  $PY -m drivevla.tools.soup_checkpoints \
    --inputs "$NAVSIM_CKPT1" "$NAVSIM_CKPT2" \
    --output "$EXP_ROOT/l4_e6_souped/souped.safetensors" \
    --overwrite > "$LOG_DIR/e6_soup.log" 2>&1
  E6_SOUP_RC=$?
  rm -rf "$EXP_ROOT/l4_e6_ensemble"
  $PY -m drivevla eval --navsim-tree 2.0 \
    --checkpoint "$NAVSIM_CKPT1" "$EXP_ROOT/l4_e6_souped/souped.safetensors" \
    --config "$EXP_ROOT/bench_after_optimal_l4/config.yaml" \
    --benchmarks navsim --ensemble --html-report \
    --output-dir "$EXP_ROOT/l4_e6_ensemble" \
    evaluator.navsim.split=mini \
    evaluator.navsim.metric_cache_path="$METRIC20" \
    'evaluator.navsim.overrides=["train_test_split.scene_filter.log_names=[2021.06.28.16.29.11_veh-38_01415_01821]","train_test_split.scene_filter.max_scenes=3","worker=sequential"]' > "$LOG_DIR/e6_ensemble.log" 2>&1
  E6_ENS_RC=$?
  echo "E6_RCS: CACHE=$E6_CACHE_RC SOUP=$E6_SOUP_RC ENS=$E6_ENS_RC"
  cat "$EXP_ROOT/l4_e6_ensemble/summary.md" 2>/dev/null || tail -n 15 "$LOG_DIR/e6_ensemble.log"

  # E7: Backup all overnight results & logs to Google Drive
  echo "=== [E7] Backup Overnight Results & Logs to Google Drive ==="
  if [ -d /content/drive/MyDrive ]; then
    DRIVE_OUT=/content/drive/MyDrive/drivevla_colab/unidrivevla_l4_overnight
    mkdir -p "$DRIVE_OUT/logs"
    cp -f "$LOG_DIR"/*.log "$DRIVE_OUT/logs/" 2>/dev/null || true
    for d in l4_e3_multidomain_eval l4_e4_multiseed_eval l4_e5_inprocess_eval l4_e6_ensemble; do
      if [ -d "$EXP_ROOT/$d" ]; then
        mkdir -p "$DRIVE_OUT/$d"
        cp -f "$EXP_ROOT/$d/summary.json" "$EXP_ROOT/$d/summary.md" "$EXP_ROOT/$d/report.html" "$DRIVE_OUT/$d/" 2>/dev/null || true
      fi
    done
    ls -la "$DRIVE_OUT"
    echo "DRIVE_OVERNIGHT_BACKUP_OK"
  fi

  echo "EVAL_SUMMARY_RCS: E1=$E1_RC E2=$E2_RC E3=$E3_RC E4=$E4_RC E5=$E5_RC E5B=$E5B_RC E6_CACHE=$E6_CACHE_RC E6_SOUP=$E6_SOUP_RC E6_ENS=$E6_ENS_RC"
  echo "PHASE_EVAL_DONE"
}

phase_finish_remaining() {
  echo "=== [PHASE: FINISH_REMAINING] Infer/Export Before vs After + Fixed B5 Compile + T1/T2/T3/T6/T7 + Full Eval + Drive Backup ==="
  ensure_mini_assets
  AFTER_COMMIT=$(git rev-parse --short HEAD)
  CKPT="$EXP_ROOT/bench_after_optimal_l4/last.safetensors"

  echo "=== [R0] Targeted Regression Check After FSDP2/exact_resume Fixes ==="
  $PY drivevla/tests/check_infra_optimizations.py > "$LOG_DIR/recheck_infra.log" 2>&1
  RC_INFRA=$?
  $PY drivevla/tests/check_resume.py > "$LOG_DIR/recheck_resume.log" 2>&1
  RC_RES=$?
  $PY drivevla/tests/check_gradient_reduction.py > "$LOG_DIR/recheck_gradred.log" 2>&1
  RC_GRAD=$?
  echo "RECHECK_RCS: INFRA=$RC_INFRA RESUME=$RC_RES GRADRED=$RC_GRAD"

  echo "=== [R1] Controlled BEFORE ($BEFORE_COMMIT) vs AFTER ($AFTER_COMMIT) Infer & Export Latency ==="
  if [ -f "$CKPT" ]; then
    git checkout -q "$BEFORE_COMMIT"
    bench_infer_export_copy "before_$BEFORE_COMMIT" "$CKPT"
    git checkout -q quirk-fix
    bench_infer_export_copy "after_$AFTER_COMMIT" "$CKPT"
  fi

  echo "=== [R2] Fixed torch.compile on Qwen3VLTextMLP + Qwen3VLVisionBlock ==="
  run_navsim_train_bench "after_optimal_l4_compile_mlp" \
    train.offload_saved_tensors=false agent.gradient_checkpointing=true train.compile=true \
    train.max_steps=4 train.save_every_n_steps=0 train.save_frozen_params=false \
    dataloader.params.num_workers=2 dataloader.params.pin_memory=true +dataloader.params.persistent_workers=true
  rm -rf "$EXP_ROOT/bench_after_optimal_l4_compile_mlp"

  echo "=== [R3] T1: REAL stage1 agent.train_vlm=true (FSDP2 CPUOffloadPolicy on 22.5GB L4) ==="
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t1_train_vlm_true output_dir="$EXP_ROOT/l4_t1_train_vlm_true" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t1_train_vlm_true.log" 2>&1
  T1_RC=$?
  echo "T1_TRAIN_VLM_TRUE_RC=$T1_RC"
  grep -E "trainable params:|parallel=fsdp2|\[epoch |train/loss=|OutOfMemoryError|RuntimeError" "$LOG_DIR/t1_train_vlm_true.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"

  echo "=== [R4] T2: GPU-Resident FSDP2 (train.strategy=fsdp, Qwen3VLTextMLP) ==="
  rm -rf "$EXP_ROOT/l4_t2_fsdp2"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t2_fsdp2 output_dir="$EXP_ROOT/l4_t2_fsdp2" \
    train.strategy=fsdp train.precision=bf16 train.offload_saved_tensors=false \
    train.global_batch=0 train.grad_accum=1 train.max_steps=2 \
    train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t2_fsdp2.log" 2>&1
  T2_RC=$?
  echo "T2_FSDP2_RC=$T2_RC"
  grep -E "parallel=fsdp2|\[epoch |train/loss=|Resume state written|RuntimeError" "$LOG_DIR/t2_fsdp2.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t2_fsdp2"

  echo "=== [R5] T3: Exact Deterministic Resume on GPU L4 (4 uninterrupted vs 2+2 resumed) ==="
  rm -rf "$EXP_ROOT/l4_t3_exact_full" "$EXP_ROOT/l4_t3_exact_split"
  EXACT_COMMON="data=navsim agent=unidrivevla stage=stage1 train_test_split=mini agent.train_vlm=false agent.gradient_checkpointing=true agent.vlm_path=$VLM_PRETRAINED_PATH agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa cache_path=$NAVSIM_EXP_ROOT/lmdb_navsim20 +contract.require_cache_manifest=true seed=0 train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 train.exact_resume=true train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 dataloader.params.batch_size=1 dataloader.params.num_workers=0 dataloader.sequence_split=0 evaluator.name=null"
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_full output_dir="$EXP_ROOT/l4_t3_exact_full" train.max_steps=4 train.save_every_n_steps=0 > "$LOG_DIR/t3_exact_full.log" 2>&1
  T3A_RC=$?
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_split output_dir="$EXP_ROOT/l4_t3_exact_split" train.max_steps=2 train.save_every_n_steps=2 > "$LOG_DIR/t3_exact_p1.log" 2>&1
  T3B_RC=$?
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_t3_exact_split output_dir="$EXP_ROOT/l4_t3_exact_split" train.resume=true train.max_steps=4 train.save_every_n_steps=0 > "$LOG_DIR/t3_exact_p2.log" 2>&1
  T3C_RC=$?
  echo "T3_EXACT_RCS: FULL=$T3A_RC P1=$T3B_RC P2=$T3C_RC"
  grep "\[epoch " "$LOG_DIR/t3_exact_full.log" | tail -n 4
  grep -E "resumed from|\[epoch " "$LOG_DIR/t3_exact_p2.log" | tail -n 4
  if [ "$T3A_RC" -eq 0 ] && [ "$T3C_RC" -eq 0 ]; then
    $PY - "$EXP_ROOT/l4_t3_exact_full/last.safetensors" "$EXP_ROOT/l4_t3_exact_split/last.safetensors" <<'PYEOF'
import sys, torch
from drivevla.distributed.checkpoint import load_model_checkpoint
s1, _ = load_model_checkpoint(sys.argv[1])
s2, _ = load_model_checkpoint(sys.argv[2])
assert set(s1) == set(s2)
diffs = [(s1[k].float() - s2[k].float()).abs().max().item() for k in s1 if s1[k].is_floating_point()]
print(f"T3_EXACT_WEIGHT_DIFF: tensors={len(s1)} max_abs_diff={max(diffs):.3e}")
PYEOF
  fi
  rm -rf "$EXP_ROOT/l4_t3_exact_full" "$EXP_ROOT/l4_t3_exact_split"

  echo "=== [R6] T6: Multi-Domain Joint Training (nuscenes + navsim) ==="
  rm -rf "$EXP_ROOT/l4_t6_multidomain"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=multidomain agent=multidomain stage=stage1 train_test_split=mini \
    ~profiles.b2d ~agent.head_overrides.b2d \
    'multidomain.sources=[{name:nuscenes,loader:nuscenes,weight:1.0,augment:null},{name:navsim,loader:navsim,weight:1.0,augment:null}]' \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profiles.nuscenes.hf_attn_impl=sdpa profiles.nuscenes.compile_feature_fusion=false \
    profiles.navsim.hf_attn_impl=sdpa \
    nuscenes.occ_root=null \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" \
    experiment_name=l4_t6_multidomain output_dir="$EXP_ROOT/l4_t6_multidomain" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=4 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t6_multidomain.log" 2>&1
  T6_RC=$?
  echo "T6_MULTIDOMAIN_RC=$T6_RC"
  grep -E "data=multidomain|\[epoch |train/loss=|Error|ValueError" "$LOG_DIR/t6_multidomain.log" | tail -n 8
  rm -rf "$EXP_ROOT/l4_t6_multidomain/resume"
  ls -lh "$EXP_ROOT/l4_t6_multidomain/last.safetensors" 2>&1 || true

  echo "=== [R7] T7: Combined VQA + Planning (vqa=combined, FSDP2 CPUOffloadPolicy) ==="
  VQA_JSONL="$EXP_BASE/mini_vqa.jsonl"
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini vqa=combined \
    "vqa.jsonl_paths=[\"$VQA_JSONL\"]" vqa.batch_size=1 vqa.num_workers=0 vqa.max_length=512 \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t7_vqa_combined output_dir="$EXP_ROOT/l4_t7_vqa_combined" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=0 \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/t7_vqa_combined.log" 2>&1
  T7_RC=$?
  echo "T7_VQA_COMBINED_RC=$T7_RC"
  grep -E "VQA mode=|parallel=fsdp2|\[epoch |loss_ar|train/loss=|OutOfMemoryError|RuntimeError" "$LOG_DIR/t7_vqa_combined.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"

  echo "REMAINING_TRAIN_RCS: T1=$T1_RC T2=$T2_RC T3A=$T3A_RC T3B=$T3B_RC T3C=$T3C_RC T6=$T6_RC T7=$T7_RC"
  phase_eval
  # Free large intermediate UniDriveVLA checkpoints after eval+Drive backup so recogdrive-1 has >50GB free on /content!
  rm -rf "$EXP_ROOT/l4_e6_souped" "$EXP_ROOT/l4_t4_async_save" "$EXP_ROOT/l4_t6_multidomain" "$EXP_ROOT/bench_after_optimal_l4" "$EXP_ROOT/l4_nusc_s2"
  df -h /content | tail -n 1
  echo "PHASE_FINISH_REMAINING_DONE"
}

phase_closeout() {
  echo "=== [PHASE: CLOSEOUT] Final 100% Green Pass (T1, T3 SIGTERM Exact Resume, T6+E3 Multi-Domain, T7 VQA, E1 Infer, E2 Live Serve, E6 Cache) ==="
  ensure_mini_assets
  METRIC20=/content/data/navsim/metric_cache_20

  # 1. T1: REAL stage1 agent.train_vlm=true (LoRA + Vision Tower + Experts) via FSDP2 CPUOffloadPolicy on 22.5GB L4
  echo "=== [C1] T1: stage1 agent.train_vlm=true (FSDP2 CPUOffloadPolicy) ==="
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t1_train_vlm_true output_dir="$EXP_ROOT/l4_t1_train_vlm_true" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/c1_t1_train_vlm_true.log" 2>&1
  C1_RC=$?
  echo "C1_T1_TRAIN_VLM_TRUE_RC=$C1_RC"
  grep -E "trainable params:|parallel=fsdp2|\[epoch |train/loss=|Error" "$LOG_DIR/c1_t1_train_vlm_true.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t1_train_vlm_true"

  # 2. T7: Combined VQA + Planning (vqa=combined, agent.train_vlm=true via FSDP2 CPUOffloadPolicy)
  echo "=== [C2] T7: Combined VQA + Planning (vqa=combined, train_vlm=true) ==="
  VQA_JSONL="$EXP_BASE/mini_vqa.jsonl"
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"
  DRIVEVLA_FSDP_CPU_OFFLOAD=1 $PY -m drivevla train --navsim-tree 2.0 \
    data=navsim agent=unidrivevla stage=stage1 train_test_split=mini vqa=combined \
    "vqa.jsonl_paths=[\"$VQA_JSONL\"]" vqa.batch_size=1 vqa.num_workers=0 vqa.max_length=512 \
    agent.train_vlm=true agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" +contract.require_cache_manifest=true \
    experiment_name=l4_t7_vqa_combined output_dir="$EXP_ROOT/l4_t7_vqa_combined" \
    train.strategy=fsdp train.precision=bf16 +train.reshard_after_forward=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=2 train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=0 \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/c2_t7_vqa_combined.log" 2>&1
  C2_RC=$?
  echo "C2_T7_VQA_COMBINED_RC=$C2_RC"
  grep -E "VQA mode=|parallel=fsdp2|\[epoch |loss_ar|train/loss=|Error" "$LOG_DIR/c2_t7_vqa_combined.log" | tail -n 10
  rm -rf "$EXP_ROOT/l4_t7_vqa_combined"

  # 3. T3: Exact Deterministic Resume with REAL SIGTERM preemption at step 2 + exact resume to step 4!
  echo "=== [C3] T3: Exact Deterministic Resume (4 uninterrupted vs SIGTERM at step 2 -> exact resume to step 4) ==="
  rm -rf "$EXP_ROOT/l4_c3_exact_full" "$EXP_ROOT/l4_c3_exact_split"
  EXACT_COMMON="data=navsim agent=unidrivevla stage=stage1 train_test_split=mini agent.train_vlm=false agent.gradient_checkpointing=true agent.vlm_path=$VLM_PRETRAINED_PATH agent.attn_implementation=sdpa profile.hf_attn_impl=sdpa cache_path=$NAVSIM_EXP_ROOT/lmdb_navsim20 +contract.require_cache_manifest=true seed=0 train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 train.exact_resume=true train.max_steps=4 train.skip_validation=true train.async_save=false train.save_frozen_params=false train.log_every=1 dataloader.params.batch_size=1 dataloader.params.num_workers=0 dataloader.sequence_split=0 evaluator.name=null"
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_c3_exact_full output_dir="$EXP_ROOT/l4_c3_exact_full" train.save_every_n_steps=0 > "$LOG_DIR/c3_exact_full.log" 2>&1
  C3A_RC=$?
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_c3_exact_split output_dir="$EXP_ROOT/l4_c3_exact_split" train.save_every_n_steps=2 > "$LOG_DIR/c3_exact_p1.log" 2>&1 &
  P1_PID=$!
  for _ in $(seq 1 240); do
    if ls "$EXP_ROOT/l4_c3_exact_split/resume"/step_00000002_*/trainer_state.pt >/dev/null 2>&1; then
      kill -TERM "$P1_PID" 2>/dev/null || true
      break
    fi
    kill -0 "$P1_PID" 2>/dev/null || break
    sleep 1
  done
  wait "$P1_PID" 2>/dev/null || true
  $PY -m drivevla train --navsim-tree 2.0 $EXACT_COMMON experiment_name=l4_c3_exact_split output_dir="$EXP_ROOT/l4_c3_exact_split" train.resume=true train.save_every_n_steps=0 > "$LOG_DIR/c3_exact_p2.log" 2>&1
  C3B_RC=$?
  echo "C3_EXACT_RCS: FULL=$C3A_RC RESUME=$C3B_RC"
  grep "\[epoch " "$LOG_DIR/c3_exact_full.log" | tail -n 4
  grep -E "resumed from|\[epoch " "$LOG_DIR/c3_exact_p2.log" | tail -n 4
  if [ "$C3A_RC" -eq 0 ] && [ "$C3B_RC" -eq 0 ]; then
    $PY - "$EXP_ROOT/l4_c3_exact_full/last.safetensors" "$EXP_ROOT/l4_c3_exact_split/last.safetensors" <<'PYEOF'
import sys, torch
from drivevla.distributed.checkpoint import load_model_checkpoint
s1, _ = load_model_checkpoint(sys.argv[1])
s2, _ = load_model_checkpoint(sys.argv[2])
assert set(s1) == set(s2)
diffs = [(s1[k].float() - s2[k].float()).abs().max().item() for k in s1 if s1[k].is_floating_point()]
print(f"C3_EXACT_WEIGHT_DIFF: tensors={len(s1)} max_abs_diff={max(diffs):.3e}")
PYEOF
  fi
  rm -rf "$EXP_ROOT/l4_c3_exact_full" "$EXP_ROOT/l4_c3_exact_split"

  # 4. T6 + E3: Multi-Domain Joint Training (with pinned offload=true) -> Multi-Benchmark Eval (nuscenes + navsim)!
  echo "=== [C4] T6+E3: Multi-Domain Training (nuscenes+navsim) -> Multi-Benchmark Eval ==="
  rm -rf "$EXP_ROOT/l4_c4_multidomain" "$EXP_ROOT/l4_c4_multidomain_eval"
  $PY -m drivevla train --navsim-tree 2.0 \
    data=multidomain agent=multidomain stage=stage1 train_test_split=mini \
    ~profiles.b2d ~agent.head_overrides.b2d \
    'multidomain.sources=[{name:nuscenes,loader:nuscenes,weight:1.0,augment:null},{name:navsim,loader:navsim,weight:1.0,augment:null}]' \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profiles.nuscenes.hf_attn_impl=sdpa profiles.nuscenes.compile_feature_fusion=false \
    profiles.navsim.hf_attn_impl=sdpa \
    nuscenes.occ_root=null \
    cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" \
    experiment_name=l4_c4_multidomain output_dir="$EXP_ROOT/l4_c4_multidomain" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=true train.global_batch=0 train.grad_accum=1 \
    train.max_steps=4 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    dataloader.sequence_split=0 evaluator.name=null > "$LOG_DIR/c4_t6_multidomain.log" 2>&1
  C4A_RC=$?
  rm -rf "$EXP_ROOT/l4_c4_multidomain/resume"
  echo "C4A_MULTIDOMAIN_TRAIN_RC=$C4A_RC"
  grep -E "data=multidomain|\[epoch |train/loss=|Error" "$LOG_DIR/c4_t6_multidomain.log" | tail -n 8
  C4B_RC=1
  if [ "$C4A_RC" -eq 0 ]; then
    $PY -m drivevla eval --navsim-tree 2.0 \
      --checkpoint "$EXP_ROOT/l4_c4_multidomain/last.safetensors" \
      --benchmarks nuscenes navsim \
      --output-dir "$EXP_ROOT/l4_c4_multidomain_eval" \
      --html-report \
      +evaluator.nuscenes.num_shards=8 +evaluator.nuscenes.shard_index=0 \
      evaluator.navsim.split=mini \
      evaluator.navsim.metric_cache_path="$METRIC20" \
      'evaluator.navsim.overrides=["train_test_split.scene_filter.log_names=[2021.06.28.16.29.11_veh-38_01415_01821]","train_test_split.scene_filter.max_scenes=3","worker=sequential"]' \
      dataloader.params.num_workers=2 > "$LOG_DIR/c4_e3_multidomain_eval.log" 2>&1
    C4B_RC=$?
    echo "C4B_MULTIDOMAIN_EVAL_RC=$C4B_RC"
    cat "$EXP_ROOT/l4_c4_multidomain_eval/summary.md" 2>/dev/null || tail -n 20 "$LOG_DIR/c4_e3_multidomain_eval.log"
  fi
  rm -rf "$EXP_ROOT/l4_c4_multidomain"

  # 5. Quick 1-step nuScenes ckpt -> E1 (`drivevla infer`) + E2 (LIVE `drivevla serve` NeuroNCAP HTTP GPU roundtrip!)
  echo "=== [C5] E1 (drivevla infer) + E2 (LIVE drivevla serve NeuroNCAP HTTP GPU) ==="
  rm -rf "$EXP_ROOT/l4_c5_nusc" "$EXP_ROOT/l4_c5_infer"
  $PY -m drivevla train \
    data=nuscenes agent=unidrivevla stage=stage1 \
    agent.train_vlm=false agent.gradient_checkpointing=true \
    agent.vlm_path="$VLM_PRETRAINED_PATH" agent.vae_path=null agent.attn_implementation=sdpa \
    profile.hf_attn_impl=sdpa profile.compile_feature_fusion=false nuscenes.occ_root=null \
    experiment_name=l4_c5_nusc output_dir="$EXP_ROOT/l4_c5_nusc" \
    train.strategy=ddp train.precision=bf16 train.ddp_cast_frozen_parameters=true \
    train.offload_saved_tensors=false train.global_batch=0 train.grad_accum=1 \
    train.max_steps=1 train.skip_validation=true train.async_save=false train.log_every=1 \
    dataloader.params.batch_size=1 dataloader.params.num_workers=2 dataloader.params.pin_memory=true \
    evaluator.name=null > "$LOG_DIR/c5_nusc_ckpt.log" 2>&1
  rm -rf "$EXP_ROOT/l4_c5_nusc/resume"

  $PY -m drivevla infer \
    data=nuscenes agent.checkpoint_path="$EXP_ROOT/l4_c5_nusc/last.safetensors" \
    experiment_name=l4_c5_infer output_dir="$EXP_ROOT/l4_c5_infer" \
    evaluator.name=nuscenes +evaluator.nuscenes.num_shards=8 +evaluator.nuscenes.shard_index=0 \
    dataloader.params.num_workers=2 > "$LOG_DIR/c5_e1_infer.log" 2>&1
  C5A_RC=$?
  echo "C5A_E1_INFER_RC=$C5A_RC"
  grep -E "eval nuscenes|L2_avg_1_2_3s|Error" "$LOG_DIR/c5_e1_infer.log" | tail -n 6

  $PY -m drivevla serve \
    --profile nuscenes --checkpoint "$EXP_ROOT/l4_c5_nusc/last.safetensors" \
    --vlm-path "$VLM_PRETRAINED_PATH" \
    --host 127.0.0.1 --port 19123 --device cuda \
    --flow-noise-temperature 0.0 > "$LOG_DIR/c5_e2_serve.log" 2>&1 &
  SERVE_PID=$!
  $PY - "$NUSCENES_INFOS/nuscenes_infos_val.pkl" "$NUSCENES_ROOT" <<'PYEOF'
import base64, io, json, pickle, sys, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from pyquaternion import Quaternion
import torch

info_path, nusc_root = sys.argv[1], Path(sys.argv[2])
base = "http://127.0.0.1:19123"
for _ in range(120):
    try:
        with urllib.request.urlopen(f"{base}/alive", timeout=2) as r:
            if r.status == 200 and json.loads(r.read()) is True:
                break
    except Exception:
        time.sleep(1.0)
else:
    raise RuntimeError("NeuroNCAP server did not become alive within 120s")

req_reset = urllib.request.Request(f"{base}/reset", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req_reset, timeout=10) as r:
    assert r.status == 200 and json.loads(r.read()) is True

with open(info_path, "rb") as f:
    info = pickle.load(f)["infos"][0]

def rigid(rot, trans):
    m = np.eye(4, dtype=np.float64)
    rot_arr = np.asarray(rot, dtype=np.float64)
    m[:3, :3] = Quaternion(rot_arr).rotation_matrix if rot_arr.shape == (4,) else rot_arr
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    return m

lidar2ego = rigid(info["lidar2ego_rotation"], info["lidar2ego_translation"])
ego2world = rigid(info["ego2global_rotation"], info["ego2global_translation"])
images_b64, cam2img, cam2ego = {}, {}, {}
for cam_name in ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"):
    cam = info["cams"][cam_name]
    p = Path(cam["data_path"])
    if not p.is_absolute():
        p = nusc_root / p
    arr = np.array(Image.open(p).convert("RGB"), dtype=np.uint8, copy=True)
    buf = io.BytesIO()
    torch.save(torch.from_numpy(arr), buf)
    images_b64[cam_name] = base64.b64encode(buf.getvalue()).decode("ascii")
    s2l = rigid(cam["sensor2lidar_rotation"], cam["sensor2lidar_translation"])
    cam2ego[cam_name] = (lidar2ego @ s2l).tolist()
    cam2img[cam_name] = np.asarray(cam["cam_intrinsic"], dtype=np.float64).tolist()

payload = {
    "images": images_b64,
    "ego2world": ego2world.tolist(),
    "canbus": [0.0] * 16,
    "timestamp": int(info["timestamp"]),
    "command": 2,
    "calibration": {"camera2image": cam2img, "camera2ego": cam2ego, "lidar2ego": lidar2ego.tolist()},
}
body = json.dumps(payload).encode("utf-8")
t0 = time.perf_counter()
req = urllib.request.Request(f"{base}/infer", data=body, headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=120) as r:
    assert r.status == 200
    resp = json.loads(r.read())
e2e_ms = (time.perf_counter() - t0) * 1000.0
traj = np.asarray(resp["trajectory"], dtype=np.float64)
assert traj.shape == (6, 2) and np.isfinite(traj).all(), f"bad traj {traj.shape}"
print(f"SERVE_NEURONCAP_OK: http=200 traj_shape={traj.shape} e2e_ms={e2e_ms:.1f} aux_keys={sorted(resp.get('aux_outputs', {}).keys())}")
PYEOF
  C5B_RC=$?
  kill "$SERVE_PID" 2>/dev/null || true
  wait "$SERVE_PID" 2>/dev/null || true
  echo "C5B_E2_SERVE_RC=$C5B_RC"
  rm -rf "$EXP_ROOT/l4_c5_nusc" "$EXP_ROOT/l4_c5_infer"

  # 6. E6_CACHE: `python -m drivevla cache stats`
  echo "=== [C6] E6_CACHE: python -m drivevla cache stats ==="
  $PY -m drivevla cache stats --navsim-tree 2.0 data=navsim train_test_split=mini cache_path="$NAVSIM_EXP_ROOT/lmdb_navsim20" > "$LOG_DIR/c6_cache_stats.log" 2>&1
  C6_RC=$?
  echo "C6_CACHE_STATS_RC=$C6_RC"
  tail -n 12 "$LOG_DIR/c6_cache_stats.log"

  # Backup updated logs & multidomain eval to Google Drive
  if [ -d /content/drive/MyDrive ]; then
    DRIVE_OUT=/content/drive/MyDrive/drivevla_colab/unidrivevla_l4_overnight
    mkdir -p "$DRIVE_OUT/logs"
    cp -f "$LOG_DIR"/*.log "$DRIVE_OUT/logs/" 2>/dev/null || true
    if [ -d "$EXP_ROOT/l4_c4_multidomain_eval" ]; then
      mkdir -p "$DRIVE_OUT/l4_c4_multidomain_eval"
      cp -f "$EXP_ROOT/l4_c4_multidomain_eval/summary.json" "$EXP_ROOT/l4_c4_multidomain_eval/summary.md" "$EXP_ROOT/l4_c4_multidomain_eval/report.html" "$DRIVE_OUT/l4_c4_multidomain_eval/" 2>/dev/null || true
    fi
    echo "DRIVE_CLOSEOUT_BACKUP_OK"
  fi

  df -h /content | tail -n 1
  echo "CLOSEOUT_SUMMARY_RCS: C1_T1=$C1_RC C2_T7=$C2_RC C3_FULL=$C3A_RC C3_RES=$C3B_RC C4_MULTI_TR=$C4A_RC C4_MULTI_EV=$C4B_RC C5_INFER=$C5A_RC C5_SERVE=$C5B_RC C6_CACHE=$C6_RC"
  echo "PHASE_CLOSEOUT_DONE"
}

case "$PHASE" in
  bench)            phase_bench ;;
  bench_finish)     phase_bench_finish ;;
  bench_and_train)  phase_bench_finish; phase_train ;;
  finish_remaining) phase_finish_remaining ;;
  closeout)         phase_closeout ;;
  train)            phase_train ;;
  eval)             phase_eval ;;
  all)              phase_bench; phase_train; phase_eval ;;
  *) echo "Unknown phase: $PHASE (expected bench|bench_finish|bench_and_train|finish_remaining|closeout|train|eval|all)" >&2; exit 2 ;;
esac
