"""Forge + Hydra entry point for the BERT distance spectrum experiment (G0-G5 + controls)."""
from collections import defaultdict
from pathlib import Path
import shutil
import time

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer

from library.encoder import FrozenMaskedBERT
from library.io import absolute, save_json
from library.runtime import configure

from experiments.distance_spectrum.corpus import load_swords_items, prepare_corpus_and_types
from experiments.distance_spectrum.gates import (
    build_whole_word_mask,
    collect_originals_and_supports,
    collect_responses_and_g2,
    run_g0,
    run_g1,
    run_g3,
    run_g4,
    run_g5,
    run_off_manifold_control,
    sample_proposals,
)
from experiments.distance_spectrum.report import make_figures, write_report


def _shrink_corpus_occurrences(corpus, new_max_occ):
    """Deterministically cap occurrences per type to fit the GPU time budget."""
    by_type = defaultdict(list)
    for o in corpus["occurrences"]:
        by_type[o["type_id"]].append(o)
    kept = []
    sent_focals = defaultdict(list)
    for t_info in corpus["types"]:
        t_id = t_info["type_id"]
        sub = by_type[t_id][:new_max_occ]
        t_info["used_count"] = len(sub)
        for o in sub:
            rec = dict(o)
            rec["occ_id"] = len(kept)
            kept.append(rec)
            sent_focals[rec["sent_idx"]].append(rec["occ_id"])
    corpus["occurrences"] = kept
    corpus["sent_focals"] = dict(sent_focals)
    corpus["meta"]["total_occurrences"] = len(kept)
    corpus["meta"]["selected_sentences"] = len(sent_focals)
    corpus["meta"]["min_used_occ"] = min(t["used_count"] for t in corpus["types"])
    corpus["meta"]["max_used_occ"] = max(t["used_count"] for t in corpus["types"])


def main(cfg):
    t_total = time.monotonic()
    configure(cfg, strict_fp32=True)
    OmegaConf.resolve(cfg)

    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    delta_dir = results_dir / "deltas"

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")
    OmegaConf.save(cfg, results_dir / "resolved_config.yaml")

    timings = {}
    deviations = []
    budget_sec = float(cfg.distance_spectrum.time_budget_hours) * 3600.0

    def log_stage(name, t0):
        dt = time.monotonic() - t0
        timings[name] = float(dt)
        elapsed = time.monotonic() - t_total
        print(f"[STAGE DONE] {name}: {dt:.1f}s (total elapsed: {elapsed / 60:.2f} min / {budget_sec / 60:.0f} min budget)", flush=True)

    # Load tokenizer & frozen bert-base-cased MLM encoder
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=cfg.runtime.device, dtype=torch.float32).eval()
    allowed, vocab = build_whole_word_mask(tokenizer, cfg.runtime.device)
    log_stage("load_model", t0)

    # Corpus & stratified focal types
    t0 = time.monotonic()
    corpus = prepare_corpus_and_types(tokenizer, cfg)
    print(f"[CORPUS] {corpus['meta']}", flush=True)
    log_stage("prepare_corpus", t0)

    # G0: Plumbing verification
    t0 = time.monotonic()
    g0 = run_g0(encoder, tokenizer, corpus, cfg)
    precision_mode = g0["selected_precision"]
    print(f"[G0] status={g0['status']} | precision={precision_mode} (tf32={g0['selected_tf32']}) | seq/s={g0['benchmark_seq_per_sec']:.0f} | off_focal_fp64_diff={g0['max_abs_diff_off_focal_fp64']:.2e}", flush=True)
    log_stage("G0_plumbing", t0)
    if g0["status"] != "PASS":
        raise RuntimeError(f"G0 plumbing failed: {g0}")

    # G1: SWORDS validity & off-focal vs masked decision
    t0 = time.monotonic()
    swords_items, swords_stats = load_swords_items(tokenizer, absolute(cfg.paths.assets))
    g1 = run_g1(encoder, tokenizer, swords_items, swords_stats, corpus["unigram_counts"], allowed, precision_mode, cfg)
    z_mode = g1["z_mode"]
    print(
        f"[G1] {g1['decision']} | off_focal P@10={g1['summary']['off_focal']['p10_strict']:.4f} "
        f"| masked P@10={g1['summary']['masked']['p10_strict']:.4f} "
        f"| unigram P@10={g1['summary']['unigram']['p10_strict']:.4f}",
        flush=True,
    )
    log_stage("G1_swords", t0)

    # Time-budget projection before main sweep (shrink occurrences per type if projected > 85% budget)
    elapsed_now = time.monotonic() - t_total
    rate = max(100.0, float(g0["benchmark_seq_per_sec"]))
    K = int(cfg.distance_spectrum.samples_per_edit)
    n_lags = len(cfg.distance_spectrum.lags)
    if z_mode == "off_focal":
        est_passes = corpus["meta"]["selected_sentences"] * 18 * (1 + K)
    else:
        est_passes = corpus["meta"]["total_occurrences"] * n_lags * K + corpus["meta"]["selected_sentences"] * 18
    est_sec = est_passes / rate + 300.0
    if elapsed_now + est_sec > 0.85 * budget_sec:
        scale = max(0.25, (0.75 * budget_sec - elapsed_now - 300.0) / max(1.0, est_passes / rate))
        new_max = max(int(cfg.distance_spectrum.fallback_min_occ), int(cfg.distance_spectrum.max_occ_per_type * scale))
        if new_max < corpus["meta"]["max_used_occ"]:
            old_occ = corpus["meta"]["total_occurrences"]
            _shrink_corpus_occurrences(corpus, new_max)
            msg = (
                f"Time-budget shrinkage: projected {est_sec / 60:.1f} min at {rate:.0f} seq/s ({z_mode}); "
                f"capped occurrences/type to {new_max} ({old_occ:,} -> {corpus['meta']['total_occurrences']:,})."
            )
            deviations.append(msg)
            print(f"[BUDGET] {msg}", flush=True)

    # Originals + support sets S_a (512 + rest)
    t0 = time.monotonic()
    orig_pack = collect_originals_and_supports(encoder, tokenizer, corpus, z_mode, precision_mode, cfg)
    print(f"[SUPPORTS] mean top-512 mass = {orig_pack['mean_support_mass']:.4f}", flush=True)
    log_stage("originals_and_supports", t0)

    # Sample BERT top-50 proposals for every unique neighbor edit position
    t0 = time.monotonic()
    prop_pack = sample_proposals(encoder, tokenizer, corpus, allowed, precision_mode, cfg)
    print(f"[PROPOSALS] {prop_pack['stats']}", flush=True)
    log_stage("proposals", t0)

    # G2: Main response collection + echo + off-manifold control
    t0 = time.monotonic()
    g2_full = collect_responses_and_g2(encoder, tokenizer, corpus, orig_pack, prop_pack, z_mode, precision_mode, delta_dir, cfg)
    print(
        f"[G2] status={g2_full['status']} | left 1/6={g2_full['left_ratio_1_over_6']:.2f}x | "
        f"right 1/6={g2_full['right_ratio_1_over_6']:.2f}x | echo_flags={g2_full['echo_flagged_lags_gt_5pct']}",
        flush=True,
    )
    log_stage("G2_main_sweep", t0)

    t0 = time.monotonic()
    off_manifold = run_off_manifold_control(encoder, tokenizer, corpus, orig_pack, allowed, corpus["unigram_counts"], z_mode, precision_mode, cfg)
    g2_full["off_manifold_control"] = off_manifold
    print(f"[G2-OFF-MANIFOLD] n_occ={off_manifold['num_occurrences']}, passes={off_manifold['num_forward_passes']:,}", flush=True)
    log_stage("G2_off_manifold_control", t0)

    # G3: Information vs responsibility (unbiased ANOVA)
    t0 = time.monotonic()
    g3 = run_g3(corpus, orig_pack, g2_full, cfg)
    print(
        f"[G3] status={g3['status']} | obs_far={g3['by_stratum']['all']['obs_far_lag_mean_norm']:.3f} "
        f"vs interv_far={g3['by_stratum']['all']['interv_far_lag_mean_norm']:.3f}",
        flush=True,
    )
    log_stage("G3_anova", t0)

    # G4: Superposition & time invariance
    t0 = time.monotonic()
    g4 = run_g4(encoder, tokenizer, corpus, orig_pack, prop_pack, g2_full, z_mode, precision_mode, cfg)
    print(
        f"[G4] {g4['decision']} | sqrt_int={g4['superposition_overall']['sqrt_mean']:.3f} "
        f"| logit_int={g4['superposition_overall']['logit_mean']:.3f} "
        f"| pos_spread={g4['time_invariance']['abs_position']['mean_rel_spread']:.1%} "
        f"| len_spread={g4['time_invariance']['sentence_length']['mean_rel_spread']:.1%}",
        flush=True,
    )
    log_stage("G4_superposition_invariance", t0)

    # Free encoder from GPU before G5 float64 eigendecompositions
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # G5: Spectral structure, Markov null, champions, interpretability, fold stability, shuffled-lag null
    t0 = time.monotonic()
    g5 = run_g5(corpus, orig_pack, g2_full, vocab, delta_dir, cfg)
    print(
        f"[G5] comm={g5['commutators']['all']['mean_off_diag']:.3f} (null={g5['shuffled_lag_null']['commutator_mean']:.3f}) | "
        f"offdiag={g5['shared_basis_offdiag']['all']['mean']:.3f} | "
        f"peaked_T={g5['basis_total_energy']['n_peaked']} (null={g5['shuffled_lag_null']['peaked_T_mean']:.1f}) | "
        f"stab_T={g5['fold_stability']['basis_total_energy']['mean_direct_cos_top5']:.3f}",
        flush=True,
    )
    log_stage("G5_spectrum_and_controls", t0)

    # Clean up heavy temporary delta buffers if requested
    if cfg.distance_spectrum.cleanup_deltas and delta_dir.exists():
        shutil.rmtree(delta_dir)

    timings["total"] = float(time.monotonic() - t_total)

    # Strip internal numpy arrays before saving results.json
    g2_json = {k: v for k, v in g2_full.items() if k not in ("per_type_fold_trace", "per_type_fold_cnt", "type_written")}

    results = {
        "settings": {
            "model": cfg.encoder.name,
            "seed": int(cfg.seed),
            "lags": list(cfg.distance_spectrum.lags),
            "samples_per_edit": int(cfg.distance_spectrum.samples_per_edit),
            "support_size": int(cfg.distance_spectrum.support_size),
            "num_folds": int(cfg.distance_spectrum.num_folds),
            "precision": precision_mode,
            "z_mode": z_mode,
        },
        "corpus_meta": corpus["meta"],
        "support_meta": {"mean_support_mass": orig_pack["mean_support_mass"]},
        "proposal_stats": prop_pack["stats"],
        "g0": g0,
        "g1": g1,
        "g2": g2_json,
        "g3": g3,
        "g4": g4,
        "g5": g5,
        "timings_seconds": timings,
        "deviations": deviations,
    }

    t0 = time.monotonic()
    make_figures(results, report_dir / "figures")
    save_json(report_dir / "results.json", results)
    save_json(report_dir / "focal_types.json", corpus["types"])
    write_report(results, corpus["types"], report_dir / "report.md")
    log_stage("figures_and_report", t0)
    results["timings_seconds"] = timings
    save_json(report_dir / "results.json", results)

    summary_for_forge = {
        "g0_status": g0["status"],
        "g1_decision": g1["decision"],
        "g2_status": g2_json["status"],
        "g3_obs_flatter": g3["prediction_confirmed_obs_flatter"],
        "g4_decision": g4["decision"],
        "g5_commutator": g5["commutators"]["all"]["mean_off_diag"],
        "g5_peaked_T": g5["basis_total_energy"]["n_peaked"],
        "total_seconds": timings["total"],
    }
    tracking.finish(summary_for_forge)
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {timings['total'] / 60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.distance_spectrum",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
