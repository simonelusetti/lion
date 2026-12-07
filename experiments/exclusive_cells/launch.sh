#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
lion_cells_results="${LION_CELLS_RESULTS:-results/exclusive_unused_words}"
mkdir -p "$lion_cells_results"
trap ':' INT TERM
printf 'CPU exclusive-cell search. Progress log: %s/run.log\n' "$lion_cells_results"
.venv/bin/python -u -B -m experiments.exclusive_cells.run "exclusive.results=$lion_cells_results" "$@" >> "$lion_cells_results/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$lion_cells_results/exit_status.txt"
printf 'Finished with exit status %s.\n' "$status"
exec bash
