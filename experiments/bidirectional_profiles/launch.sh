#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
out_dir="${LION_BIDIR_RESULTS:-results/bidirectional_profiles}"
mkdir -p "$out_dir"
trap ':' INT TERM
printf 'Overnight GPU bidirectional_profiles run (Modules 0-5). Log: %s/run.log\n' "$out_dir"
.venv/bin/python -u -B -m experiments.bidirectional_profiles.run "paths.results_dir=$out_dir" "$@" >> "$out_dir/run.log" 2>&1
status=$?
printf '%s\n' "$status" > "$out_dir/exit_status.txt"
printf 'Finished with exit status %s.\n' "$status"
exec bash
