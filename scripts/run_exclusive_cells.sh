#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
mkdir -p results/exclusive_cells
trap ':' INT TERM
printf 'CPU exclusive-cell search. Progress log: results/exclusive_cells/run.log\n'
.venv/bin/python -B -m lion.matched_regime.exclusive_cells runtime.device=cpu runtime.devices=null runtime.parallel=false runtime.threads=16 runtime.workers=0 runtime.batch_pause_seconds=0 crossfit.batch_pause_seconds=0 "$@" >> results/exclusive_cells/run.log 2>&1
status=$?
printf '%s\n' "$status" > results/exclusive_cells/exit_status.txt
printf 'Finished with exit status %s.\n' "$status"
exec bash
