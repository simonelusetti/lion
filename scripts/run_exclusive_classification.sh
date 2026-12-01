#!/usr/bin/env bash
set -o pipefail
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p results/exclusive_classification
.venv/bin/python -B -m lion.matched_regime.exclusive_classification "$@" 2>&1 | tee results/exclusive_classification/run.log
printf '%s\n' "${PIPESTATUS[0]}" > results/exclusive_classification/exit_status.txt
exec bash
