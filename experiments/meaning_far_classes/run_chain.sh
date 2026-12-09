#!/usr/bin/env bash
cd /home/simonelusetti/lion
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
trap ':' INT TERM

run_one() {
    local name="$1"
    local out_dir="results/$name"
    mkdir -p "$out_dir"
    printf '=== Starting %s (%s) ===\n' "$name" "$(date '+%Y-%m-%d %H:%M:%S')"
    .venv/bin/python -u -B -m "experiments.${name}.run" "paths.results_dir=$out_dir" > "$out_dir/run.log" 2>&1
    local status=$?
    printf '%s\n' "$status" > "$out_dir/exit_status.txt"
    printf '=== Finished %s with exit status %s (%s) ===\n' "$name" "$status" "$(date '+%Y-%m-%d %H:%M:%S')"
    return "$status"
}

run_one meaning_far_classes || printf 'WARNING: meaning_far_classes returned non-zero; checking STOP before continuing.\n'

for exp in meaning_swords meaning_coupling meaning_ner_form; do
    if [ -f experiments/STOP ]; then
        printf 'STOP sentinel experiments/STOP found before %s. Halting chain.\n' "$exp"
        break
    fi
    run_one "$exp" || printf 'WARNING: %s returned non-zero; checking STOP before continuing.\n' "$exp"
done

printf 'Chain finished at %s.\n' "$(date '+%Y-%m-%d %H:%M:%S')"
exec bash
