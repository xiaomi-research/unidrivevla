#!/usr/bin/env bash
# UniDriveVLA training on one data source, inside the training env (its python and torchrun on PATH).
#   DATA=navsim|nuscenes|b2d|multidomain|physicalai|lead  NAVSIM_TREE=1.1|2.0  GPUS=1  NNODES=1  NODE_RANK=0  MAX_STEPS=0  MASTER_ADDR=127.0.0.1  MASTER_PORT=29517
#   CACHE=1 (navsim) builds the sample cache first with NAVSIM's run_dataset_caching.py; CACHE_OVERRIDES adds to it
#   TRAIN_TEST_SPLIT (navtrain)  CACHE_PATH  METRIC_CACHE_PATH (navsim PDMS)
#   NAVSIM_DEVKIT_ROOT  OPENSCENE_DATA_ROOT  NUPLAN_MAPS_ROOT  NUPLAN_MAP_VERSION  NAVSIM_EXP_ROOT
#     author defaults: OPENSCENE_DATA_ROOT=/data/yongkangli/NAVSIM/dataset
#                      NAVSIM_EXP_ROOT=/data/yongkangli/NAVSIM/exp
#                      NAVSIM_DEVKIT_ROOT=<repo>/navsim${NAVSIM_TREE} (vendored in-repo; fallback <repo>/NavSim/navsim${NAVSIM_TREE})
#   bash scripts/train/run_unidrivevla_train.sh [hydra overrides]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"  # the drivevla package
PKG_PARENT="$(dirname "${ROOT}")"
DATA="${DATA:-navsim}"
export NAVSIM_TREE="${NAVSIM_TREE:-1.1}"
case "${DATA}" in navsim|nuscenes|b2d|multidomain|physicalai|lead) ;; *) echo "unsupported DATA=${DATA}" >&2; exit 1 ;; esac
case "${NAVSIM_TREE}" in 1.1|2.0) ;; *) echo "NAVSIM_TREE must be 1.1 or 2.0, got ${NAVSIM_TREE}" >&2; exit 1 ;; esac

# Explicit NAVSIM_DEVKIT_ROOT, else vendored in-repo <repo>/navsim${NAVSIM_TREE} (fallback ../NavSim/navsim${NAVSIM_TREE}).
if [[ -z "${NAVSIM_DEVKIT_ROOT:-}" ]]; then
  if [[ -d "${PKG_PARENT}/navsim${NAVSIM_TREE}" ]]; then
    NAVSIM_DEVKIT_ROOT="$(cd "${PKG_PARENT}/navsim${NAVSIM_TREE}" && pwd)"
  elif [[ -d "${PKG_PARENT}/NavSim/navsim${NAVSIM_TREE}" ]]; then
    NAVSIM_DEVKIT_ROOT="$(cd "${PKG_PARENT}/NavSim/navsim${NAVSIM_TREE}" && pwd)"
  fi
fi
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-}"
if [[ "${DATA}" == "navsim" || "${DATA}" == "multidomain" ]]; then
  if [[ -z "${NAVSIM_DEVKIT_ROOT}" ]]; then
    echo "DATA=${DATA} needs NAVSIM_DEVKIT_ROOT pointing at a navsim${NAVSIM_TREE} devkit" >&2
    exit 1
  fi
  if [[ ! -d "${NAVSIM_DEVKIT_ROOT}/navsim" ]]; then
    echo "NAVSIM_DEVKIT_ROOT=${NAVSIM_DEVKIT_ROOT} does not contain a navsim package" >&2
    exit 1
  fi
  NAVSIM_DEVKIT_ROOT="$(cd "${NAVSIM_DEVKIT_ROOT}" && pwd)"
  export NAVSIM_DEVKIT_ROOT
  if [[ "$(basename "${NAVSIM_DEVKIT_ROOT}")" != "navsim${NAVSIM_TREE}" ]]; then
    echo "NAVSIM_TREE=${NAVSIM_TREE} disagrees with NAVSIM_DEVKIT_ROOT=${NAVSIM_DEVKIT_ROOT}" >&2
    exit 1
  fi
fi
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT:+${NAVSIM_DEVKIT_ROOT}:}${PKG_PARENT}${PYTHONPATH:+:${PYTHONPATH}}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data/yongkangli/NAVSIM/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/data/yongkangli/NAVSIM/exp}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# One ID is inherited by every torchrun rank and gives every invocation its own Hydra provenance directory.
UNIDRIVE_RUN_ID="${UNIDRIVE_RUN_ID:-$(python -c 'import uuid; print(uuid.uuid4().hex[:16])')}"
export UNIDRIVE_RUN_ID
UNIDRIVE_INVOCATION_ID="${UNIDRIVE_INVOCATION_ID:-$(python -c 'import uuid; print(uuid.uuid4().hex[:16])')}"
export UNIDRIVE_INVOCATION_ID
export UNIDRIVE_RUN_MODE=train

GPUS="${GPUS:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29517}"
ARGS=("data=${DATA}")
if [[ "${DATA}" == "multidomain" ]]; then
  ARGS+=("agent=multidomain")
fi
if [[ "${MAX_STEPS:-0}" != "0" ]]; then
  ARGS+=("train.max_steps=${MAX_STEPS}")
fi

if [[ "${DATA}" == "lead" ]]; then
  stats=$(python -m drivevla.data.lead_infos "${LEAD_TRAJECTORY_STATS_PATH:?set LEAD_TRAJECTORY_STATS_PATH to lead_trajectory_stats.json}")
  mapfile -t lead_stats <<< "${stats}"
  export LEAD_DELTA_MEAN="${lead_stats[0]}"
  export LEAD_DELTA_STD="${lead_stats[1]}"
  export LEAD_INFOS_VERSION="${lead_stats[2]}"
fi

if [[ "${DATA}" == "navsim" || "${DATA}" == "multidomain" ]]; then
  TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
  CACHE_PATH="${CACHE_PATH:-${NAVSIM_EXP_ROOT}/unidrivevla_sample_cache_navsim${NAVSIM_TREE}}"
  ARGS+=("train_test_split=${TRAIN_TEST_SPLIT}" "cache_path=${CACHE_PATH}")
  if [[ -n "${METRIC_CACHE_PATH:-}" ]]; then
    ARGS+=("+evaluator.metric_cache_path=${METRIC_CACHE_PATH}")
  fi
  if [[ "${CACHE:-0}" == "1" ]]; then
    # shellcheck disable=SC2086
    python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_dataset_caching.py" \
      "hydra.searchpath=[pkg://navsim.planning.script.config.common,file://${ROOT}/config]" \
      agent=unidrivevla_navsim experiment_name=unidrivevla_caching \
      train_test_split="${TRAIN_TEST_SPLIT}" cache_path="${CACHE_PATH}" force_cache_computation=false \
      ${CACHE_OVERRIDES:-}
  fi
fi

TORCHRUN_ARGS=(--nnodes="${NNODES}" --nproc_per_node="${GPUS}" --master_port="${MASTER_PORT}")
if [[ "${NNODES}" != "1" ]]; then
  TORCHRUN_ARGS+=(--node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}")
fi
torchrun "${TORCHRUN_ARGS[@]}" "${ROOT}/train.py" "${ARGS[@]}" "$@"
