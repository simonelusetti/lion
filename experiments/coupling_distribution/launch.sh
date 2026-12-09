#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=true CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
out_dir="${LION_COUP_RESULTS:-results/coupling_distribution}"
mkdir -p "$out_dir"
trap ':' INT TERM
printf 'CPU coupling-distribution experiment. Log: %s/run.log\n' "$out_dir"
.venv/bin/python -u -B -m experiments.coupling_distribution.run "paths.results_dir=$out_dir" "$@" > "$out_dir/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$out_dir/exit_status.txt"
printf 'Finished with exit status %s.\n' "$status"
exec bash
