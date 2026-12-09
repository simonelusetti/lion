#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
out_dir="${LION_SEMCOR_FACT_RESULTS:-results/semcor_factorial}"
mkdir -p "$out_dir"
trap ':' INT TERM
printf 'GPU semcor_factorial run (Part A SemCor 2x2 + Part B hidden-space NER filter). Log: %s/run.log\n' "$out_dir"
.venv/bin/python -u -B -m experiments.semcor_factorial.run "paths.results_dir=$out_dir" "$@" >> "$out_dir/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$out_dir/exit_status.txt"
printf 'Finished with exit status %s.\n' "$status"
exec bash
