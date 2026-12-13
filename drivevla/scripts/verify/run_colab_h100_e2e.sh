#!/usr/bin/env bash
# End-to-end UniDriveVLA (Qwen3-VL-2B + perception/planning/motion experts) verification on Colab H100 80GB.
# Reuses shared Colab DriveVLA environment, mini datasets, and Qwen3-VL-2B-Instruct weights.
#
# Usage:
#   bash drivevla/scripts/verify/run_colab_h100_e2e.sh [all|env|unit|assets|navsim11|navsim20|nuscenes|multieval]
set -euo pipefail

PHASE="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(dirname "${PKG_ROOT}")"

VENV="${DRIVEVLA_VENV:-/content/drivevla_venv}"
PYTHON="${DRIVEVLA_PYTHON_BIN:-${VENV}/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3 || command -v python)"
fi
export PATH="$(dirname "${PYTHON}"):${PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export VLM_PRETRAINED_PATH="${VLM_PRETRAINED_PATH:-/content/models/Qwen3-VL-2B-Instruct}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/content/data/navsim/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/content/data/navsim/maps/nuplan-maps-v1.0}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUSCENES_ROOT="${NUSCENES_ROOT:-/content/data/nuscenes}"
export NUSCENES_PATH_ROOT="${NUSCENES_PATH_ROOT:-${NUSCENES_ROOT}}"
export NUSCENES_VERSION="${NUSCENES_VERSION:-v1.0-mini}"

WORK_ROOT="${UNIDRIVE_COLAB_WORK:-/content/unidrivevla_h100_verify}"
export UNIDRIVE_EXP_ROOT="${WORK_ROOT}/exp"
export NAVSIM_EXP_ROOT="${WORK_ROOT}/navsim_exp"
export NUSCENES_INFOS="${WORK_ROOT}/nuscenes_infos/mini"
export UNIDRIVE_ANCHORS_ROOT="${WORK_ROOT}/anchors"
export UNIDRIVE_NATIVE_ANCHORS_ROOT="${WORK_ROOT}/anchors"

NAVSIM_MINI_LOG="${NAVSIM_MINI_LOG:-2021.06.28.16.29.11_veh-38_01415_01821}"
METRIC_CACHE_11="${METRIC_CACHE_11:-/content/data/navsim/metric_cache_11}"
METRIC_CACHE_20="${METRIC_CACHE_20:-/content/data/navsim/metric_cache_20}"
SAMPLE_CACHE_11="${NAVSIM_EXP_ROOT}/sample_cache_navsim1.1_mini"
SAMPLE_CACHE_20="${NAVSIM_EXP_ROOT}/sample_cache_navsim2.0_mini"
LMDB_CACHE_20="${NAVSIM_EXP_ROOT}/lmdb_navsim2.0_mini"

mkdir -p "${WORK_ROOT}" "${UNIDRIVE_EXP_ROOT}" "${NAVSIM_EXP_ROOT}" "${UNIDRIVE_ANCHORS_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

should_run() {
  [[ "${PHASE}" == "all" || "${PHASE}" == "$1" ]]
}

if should_run env; then
  echo "================ [Phase 0] H100 Env & Deformable CUDA Op ================"
  nvidia-smi
  "${PYTHON}" -B - <<'EOF'
import importlib.util, torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
req = [
    "transformers", "peft", "accelerate", "hydra", "omegaconf", "safetensors",
    "lmdb", "pyarrow", "scipy", "sklearn", "skimage", "shapely", "pyquaternion",
    "nuplan", "nuscenes", "cv2", "PIL", "einops", "timm", "qwen_vl_utils",
]
missing = [m for m in req if importlib.util.find_spec(m) is None]
print("missing_packages:", missing)
assert not missing, f"Missing required packages: {missing}"
EOF
  if [[ -d "${PKG_ROOT}/models/ops" ]] && command -v nvcc >/dev/null 2>&1; then
    echo "--- Building deformable_aggregation_ext for current GPU arch ---"
    ARCH="$("${PYTHON}" -B -c 'import torch; mj, mn = torch.cuda.get_device_capability(0); print(f"{mj}.{mn}")')"
    (cd "${PKG_ROOT}/models/ops" && TORCH_CUDA_ARCH_LIST="${ARCH}" "${PYTHON}" setup.py build_ext --inplace)
    "${PYTHON}" -B "${PKG_ROOT}/tests/check_deformable.py"
  else
    echo "note: nvcc not found; UniDriveVLA will use pure-PyTorch grid_sample fallback"
  fi
  "${PYTHON}" -B "${PKG_ROOT}/tools/verify.py" --self-test
  "${PYTHON}" -B "${PKG_ROOT}/tools/verify_fast_paths.py" --self-test
fi

if should_run unit; then
  echo "================ [Phase 1] Full Regression Suite (46 checks) ================"
  "${PYTHON}" -B "${PKG_ROOT}/tests/run_checks.py" --output "${WORK_ROOT}/unit_checks_$(date +%Y%m%d_%H%M%S)" --timeout 300
fi

if should_run assets; then
  echo "================ [Phase 2] Self-Bootstrap Mini Assets (Infos, Caches, LMDB, Anchors) ================"
  if [[ ! -f "${NUSCENES_INFOS}/nuscenes_infos_train.pkl" ]]; then
    echo "--- Generating nuScenes v1.0-mini infos (zero-mmcv fallback, allow missing can_bus) ---"
    (cd "${NUSCENES_ROOT}" && "${PYTHON}" -B -m drivevla.tools.convert nuscenes -- \
      --root-path "${NUSCENES_ROOT}" \
      --canbus "${NUSCENES_ROOT}" \
      --allow-missing-canbus \
      --allow-missing-map-expansion \
      --version "${NUSCENES_VERSION}" \
      --out-dir "${WORK_ROOT}/nuscenes_infos" \
      --extra-tag nuscenes)
  fi
  test -f "${NUSCENES_INFOS}/nuscenes_infos_train.pkl"
  test -f "${NUSCENES_INFOS}/nuscenes_infos_val.pkl"

  if [[ ! -d "${SAMPLE_CACHE_11}" ]]; then
    echo "--- Building NAVSIM 1.1 mini sample cache (log=${NAVSIM_MINI_LOG}) ---"
    PYTHONPATH="${REPO_ROOT}/navsim1.1:${REPO_ROOT}" "${PYTHON}" -B \
      "${REPO_ROOT}/navsim1.1/navsim/planning/script/run_dataset_caching.py" \
      "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://${PKG_ROOT}/config]" \
      agent=unidrivevla_navsim \
      experiment_name=unidrivevla_cache_11 \
      train_test_split=mini \
      "train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]" \
      "cache_path=${SAMPLE_CACHE_11}" \
      force_cache_computation=true \
      worker=sequential
  fi

  if [[ ! -d "${SAMPLE_CACHE_20}" ]]; then
    echo "--- Building NAVSIM 2.0 (v2.2) mini sample cache (log=${NAVSIM_MINI_LOG}) ---"
    PYTHONPATH="${REPO_ROOT}/navsim2.0:${REPO_ROOT}" "${PYTHON}" -B \
      "${REPO_ROOT}/navsim2.0/navsim/planning/script/run_dataset_caching.py" \
      "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://${PKG_ROOT}/config]" \
      agent=unidrivevla_navsim \
      experiment_name=unidrivevla_cache_20 \
      train_test_split=mini \
      "train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]" \
      "cache_path=${SAMPLE_CACHE_20}" \
      force_cache_computation=true \
      worker=sequential
  fi

  if [[ ! -f "${LMDB_CACHE_20}/train/index.json" ]]; then
    echo "--- Packing NAVSIM 2.0 sample cache -> unified drivevla.lmdb (+ cache_manifest.json) ---"
    "${PYTHON}" -B -m drivevla cache pack \
      --source navsim \
      --input "${SAMPLE_CACHE_20}" \
      --output "${LMDB_CACHE_20}" \
      --split train \
      --overwrite
    "${PYTHON}" -B -m drivevla cache pack \
      --source navsim \
      --input "${SAMPLE_CACHE_20}" \
      --output "${LMDB_CACHE_20}" \
      --split val \
      --overwrite
    "${PYTHON}" -B - "${LMDB_CACHE_20}/train" <<'EOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
idx = json.loads((root / "index.json").read_text(encoding="utf-8"))
man = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8"))
print("LMDB packed:", idx["schema"], "samples=", idx["num_samples"], "manifest=", man["schema"], "fp=", man["fingerprint"][:12])
assert idx["schema"] == "drivevla.lmdb" and idx["num_samples"] > 0
assert man["schema"] == "drivevla.cache_manifest"
EOF
  fi

  if [[ ! -f "${UNIDRIVE_NATIVE_ANCHORS_ROOT}/native/nuscenes/det_900.npy" ]]; then
    echo "--- Fitting nuScenes v1.0-mini smoke anchors ---"
    "${PYTHON}" -B "${PKG_ROOT}/tools/fit_anchors.py" \
      --out "${UNIDRIVE_NATIVE_ANCHORS_ROOT}/native/nuscenes" \
      --seed 0 --development-fill-missing-motion \
      data=nuscenes nuscenes.occ_root=null agent.vae_path=null
  fi

  if [[ ! -f "${UNIDRIVE_ANCHORS_ROOT}/navsim/det_900.npy" ]]; then
    echo "--- Fitting NAVSIM mini smoke anchors ---"
    "${PYTHON}" -B "${PKG_ROOT}/tools/fit_anchors.py" \
      --navsim-tree 1.1 \
      --out "${UNIDRIVE_ANCHORS_ROOT}/navsim" \
      --seed 0 --development-fill-missing-motion \
      data=navsim train_test_split=mini \
      "train_logs=[${NAVSIM_MINI_LOG}]" "val_logs=[${NAVSIM_MINI_LOG}]" \
      "cache_path=${SAMPLE_CACHE_11}" use_cache_without_dataset=true
  fi
fi

if should_run navsim11; then
  echo "================ [Phase 3A] Real UniDriveVLAPolicy (Qwen3-VL-2B) on H100: NAVSIM 1.1 ================"
  RUN_11="${UNIDRIVE_EXP_ROOT}/h100_navsim11_qwen3vl2b"
  EVAL_11="${UNIDRIVE_EXP_ROOT}/h100_navsim11_eval"
  rm -rf "${RUN_11}" "${EVAL_11}"
  export NAVSIM_TREE=1.1
  export NAVSIM_DEVKIT_ROOT="${REPO_ROOT}/navsim1.1"

  if [[ ! -d "${METRIC_CACHE_11}/metadata" ]]; then
    METRIC_CACHE_11="${NAVSIM_EXP_ROOT}/metric_cache_11"
    PYTHONPATH="${REPO_ROOT}/navsim1.1:${REPO_ROOT}" "${PYTHON}" -B \
      "${REPO_ROOT}/navsim1.1/navsim/planning/script/run_metric_caching.py" \
      train_test_split=mini \
      "train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]" \
      "cache.cache_path=${METRIC_CACHE_11}" \
      cache.force_feature_computation=true \
      worker=sequential
  fi

  COMMON_11=(
    data=navsim
    agent=unidrivevla
    stage=stage1
    "agent.vlm_path=${VLM_PRETRAINED_PATH}"
    agent.vae_path=null
    agent.attn_implementation=flex
    profile.hf_attn_impl=sdpa
    train_test_split=mini
    "train_logs=[${NAVSIM_MINI_LOG}]"
    "val_logs=[${NAVSIM_MINI_LOG}]"
    "cache_path=${SAMPLE_CACHE_11}"
    use_cache_without_dataset=true
    train.strategy=ddp
    train.precision=bf16
    train.global_batch=0
    train.grad_accum=1
    train.log_every=1
    train.save_every_n_steps=2
    train.async_save=false
    dataloader.params.batch_size=2
    dataloader.params.num_workers=2
    dataloader.sequence_split=0
    evaluator.name=null
    "output_dir=${RUN_11}"
  )
  "${PYTHON}" -B -m drivevla train --navsim-tree 1.1 --check-only "${COMMON_11[@]}" train.max_steps=4
  "${PYTHON}" -B -m drivevla train --navsim-tree 1.1 "${COMMON_11[@]}" train.max_steps=4
  test -f "${RUN_11}/last.safetensors"
  test -f "${RUN_11}/config.yaml"
  "${PYTHON}" -B -m drivevla train --navsim-tree 1.1 "${COMMON_11[@]}" train.resume=true train.max_steps=6

  "${PYTHON}" -B -m drivevla eval \
    --navsim-tree 1.1 \
    --checkpoint "${RUN_11}/last.safetensors" \
    --benchmarks navsim \
    --output-dir "${EVAL_11}" \
    evaluator.navsim.split=mini \
    "evaluator.navsim.metric_cache_path=${METRIC_CACHE_11}" \
    "evaluator.navsim.overrides=[\"train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]\", \"worker=sequential\"]"
  cat "${EVAL_11}/summary.json"
fi

if should_run navsim20; then
  echo "================ [Phase 3B] Real UniDriveVLAPolicy (Qwen3-VL-2B) on H100: NAVSIM 2.0 (v2.2) ================"
  RUN_20="${UNIDRIVE_EXP_ROOT}/h100_navsim20_qwen3vl2b"
  EVAL_20="${UNIDRIVE_EXP_ROOT}/h100_navsim20_eval"
  rm -rf "${RUN_20}" "${EVAL_20}"
  export NAVSIM_TREE=2.0
  export NAVSIM_DEVKIT_ROOT="${REPO_ROOT}/navsim2.0"

  if [[ ! -d "${METRIC_CACHE_20}/metadata" ]]; then
    METRIC_CACHE_20="${NAVSIM_EXP_ROOT}/metric_cache_20"
    PYTHONPATH="${REPO_ROOT}/navsim2.0:${REPO_ROOT}" "${PYTHON}" -B \
      "${REPO_ROOT}/navsim2.0/navsim/planning/script/run_metric_caching.py" \
      train_test_split=mini \
      "train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]" \
      "metric_cache_path=${METRIC_CACHE_20}" \
      force_feature_computation=true \
      worker=sequential
  fi

  COMMON_20=(
    data=navsim
    agent=unidrivevla
    stage=stage1
    "agent.vlm_path=${VLM_PRETRAINED_PATH}"
    agent.vae_path=null
    agent.attn_implementation=flex
    profile.hf_attn_impl=sdpa
    train_test_split=mini
    "train_logs=[${NAVSIM_MINI_LOG}]"
    "val_logs=[${NAVSIM_MINI_LOG}]"
    "cache_path=${LMDB_CACHE_20}"
    "metric_cache_path=${METRIC_CACHE_20}"
    +contract.require_cache_manifest=true
    use_cache_without_dataset=true
    train.strategy=ddp
    train.precision=bf16
    train.global_batch=0
    train.grad_accum=1
    train.max_steps=4
    train.log_every=1
    train.async_save=false
    dataloader.params.batch_size=2
    dataloader.params.num_workers=2
    dataloader.sequence_split=0
    evaluator.name=null
    "output_dir=${RUN_20}"
  )
  "${PYTHON}" -B -m drivevla train --navsim-tree 2.0 --check-only "${COMMON_20[@]}"
  "${PYTHON}" -B -m drivevla train --navsim-tree 2.0 "${COMMON_20[@]}"
  test -f "${RUN_20}/last.safetensors"

  "${PYTHON}" -B -m drivevla eval \
    --navsim-tree 2.0 \
    --checkpoint "${RUN_20}/last.safetensors" \
    --benchmarks navsim \
    --output-dir "${EVAL_20}" \
    evaluator.navsim.split=mini \
    "evaluator.navsim.metric_cache_path=${METRIC_CACHE_20}" \
    "evaluator.navsim.overrides=[\"train_test_split.scene_filter.log_names=[${NAVSIM_MINI_LOG}]\", \"worker=sequential\"]"
  cat "${EVAL_20}/summary.json"
fi

if should_run nuscenes; then
  echo "================ [Phase 3C] Real UniDriveVLAPolicy (Qwen3-VL-2B) on H100: nuScenes v1.0-mini Stage 1 + Stage 2 ================"
  RUN_NS1="${UNIDRIVE_EXP_ROOT}/h100_nuscenes_s1"
  RUN_NS2="${UNIDRIVE_EXP_ROOT}/h100_nuscenes_s2"
  EVAL_NS="${UNIDRIVE_EXP_ROOT}/h100_nuscenes_eval"
  rm -rf "${RUN_NS1}" "${RUN_NS2}" "${EVAL_NS}"

  COMMON_NS=(
    data=nuscenes
    agent=unidrivevla
    "agent.vlm_path=${VLM_PRETRAINED_PATH}"
    nuscenes.occ_root=null
    agent.vae_path=null
    agent.attn_implementation=flex
    profile.hf_attn_impl=sdpa
    train.strategy=ddp
    train.precision=bf16
    train.global_batch=0
    train.grad_accum=1
    train.max_steps=4
    train.log_every=1
    train.async_save=false
    dataloader.params.batch_size=2
    dataloader.params.num_workers=2
    dataloader.sequence_split=0
    evaluator.name=null
  )
  "${PYTHON}" -B -m drivevla train --check-only "${COMMON_NS[@]}" stage=stage1 "output_dir=${RUN_NS1}"
  "${PYTHON}" -B -m drivevla train "${COMMON_NS[@]}" stage=stage1 "output_dir=${RUN_NS1}"
  test -f "${RUN_NS1}/last.safetensors"

  "${PYTHON}" -B -m drivevla train "${COMMON_NS[@]}" stage=stage2 \
    "agent.checkpoint_path=${RUN_NS1}/last.safetensors" \
    "output_dir=${RUN_NS2}"
  test -f "${RUN_NS2}/last.safetensors"

  "${PYTHON}" -B -m drivevla eval \
    --checkpoint "${RUN_NS2}/last.safetensors" \
    --benchmarks nuscenes \
    --output-dir "${EVAL_NS}" \
    --html-report
  test -f "${EVAL_NS}/report.html"
  cat "${EVAL_NS}/summary.json"
fi

if should_run multieval; then
  echo "================ [Phase 3D] Multi-Evaluator Registry, Model Soup, and Closed-Loop Checks ================"
  "${PYTHON}" -B - <<'EOF'
import drivevla.eval as ev
names = sorted(ev.EVALUATORS)
print("registered_evaluators:", names)
for req in ("navsim", "nuscenes", "b2d", "physicalai", "lead", "neuroncap", "alpasim", "hugsim", "navsafe", "odyssey", "lead_closedloop", "b2d_closedloop"):
    assert req in ev.EVALUATORS, f"missing evaluator: {req}"
EOF
  if [[ -f "${UNIDRIVE_EXP_ROOT}/h100_navsim11_qwen3vl2b/last.safetensors" ]]; then
    "${PYTHON}" -B -m drivevla.tools.soup_checkpoints \
      --inputs "${UNIDRIVE_EXP_ROOT}/h100_navsim11_qwen3vl2b/last.safetensors" \
               "${UNIDRIVE_EXP_ROOT}/h100_navsim11_qwen3vl2b/last.safetensors" \
      --output "${WORK_ROOT}/souped.safetensors"
  fi
  "${PYTHON}" -B "${PKG_ROOT}/tests/check_closedloop.py"
  "${PYTHON}" -B "${PKG_ROOT}/tests/check_lead_closedloop.py"
  "${PYTHON}" -B "${PKG_ROOT}/tests/check_b2d_closedloop.py"
fi

echo "ALL REQUESTED H100 PHASES COMPLETED (phase=${PHASE})"
