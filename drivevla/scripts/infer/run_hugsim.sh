#!/usr/bin/env bash
set -eu

# HUGSIM invokes its AD shell as: <shell> <cuda_id> <output_dir>.
cuda_id="${1:?HUGSIM CUDA id required}"
output_dir="${2:?HUGSIM scenario output directory required}"
code_root="$(cd "$(dirname "$0")/../../.." && pwd)"
export CUDA_VISIBLE_DEVICES="$cuda_id"
export PYTHONPATH="${code_root}${PYTHONPATH:+:${PYTHONPATH}}"
DRIVEVLA_CHECKPOINT="${DRIVEVLA_CHECKPOINT:-${UNIDRIVE_CHECKPOINT:-}}"
: "${DRIVEVLA_CHECKPOINT:?set DRIVEVLA_CHECKPOINT (or UNIDRIVE_CHECKPOINT) to the checkpoint path}"
export DRIVEVLA_CHECKPOINT
export UNIDRIVE_CHECKPOINT="$DRIVEVLA_CHECKPOINT"
: "${HUGSIM_CAMERA_CONFIG:?set the same camera YAML used by HUGSIM}"
: "${HUGSIM_KINEMATIC_CONFIG:?set the same kinematic YAML used by HUGSIM}"
python_bin="${DRIVEVLA_PYTHON:-${UNIDRIVE_PYTHON:-python}}"
exec "$python_bin" -m drivevla.closedloop.hugsim_client --output "$output_dir"
