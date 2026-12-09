"""Forge + Hydra entry point for the distance_selectivity experiment."""
from pathlib import Path
import time

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer

from library.encoder import FrozenMaskedBERT
from library.io import absolute, save_json
from library.runtime import configure

from experiments.distance_selectivity.analysis import (
    analyze_v2_and_v3,
    make_figures,
    run_spectral_analyses,
    run_validation_coarsewsd,
    run_validation_swords,
    write_report,
)
from experiments.distance_selectivity.pipeline import (
    _build_v1_tasks,
    build_shared_support_and_originals,
    build_whole_word_mask,
    fit_pca_basis,
    load_coarsewsd_items,
    load_swords_items,
    prepare_corpus_and_types,
    run_v1_sweep,
    run_v2_direct_only,
    run_v3_unconstrained_far,
    sample_proposals,
)


def main(cfg):
    t_total = time.monotonic()
    configure(cfg, strict_fp32=True)
    OmegaConf.resolve(cfg)

    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")
    OmegaConf.save(cfg, results_dir / "resolved_config.yaml")

    timings, deviations = {}, []
    budget_sec = float(cfg.selectivity.time_budget_hours) * 3600.0

    def log_stage(name, t0):
        dt = time.monotonic() - t0
        timings[name] = float(dt)
        el = time.monotonic() - t_total
        print(f"[STAGE DONE] {name}: {dt:.1f}s (elapsed {el / 60:.2f} / {budget_sec / 60:.0f} min)", flush=True)

    # 1. Model & corpus
    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=cfg.runtime.device, dtype=torch.float32).eval()
    allowed, vocab = build_whole_word_mask(tokenizer, cfg.runtime.device)
    log_stage("load_model", t0)

    t0 = time.monotonic()
    corpus = prepare_corpus_and_types(tokenizer, cfg)
    print(f"[CORPUS] {corpus['meta']}", flush=True)
    log_stage("prepare_corpus", t0)

    # 2. Shared support S & original logits on S
    t0 = time.monotonic()
    support_pack = build_shared_support_and_originals(encoder, tokenizer, corpus, cfg)
    print(f"[SUPPORT] |S|={support_pack['support_size']:,}, mean off-focal mass={support_pack['mean_off_focal_mass']:.4f}", flush=True)
    log_stage("shared_support", t0)

    # 3. Proposals + V1 task list + Pilot PCA basis B
    t0 = time.monotonic()
    prop_pack = sample_proposals(encoder, tokenizer, corpus, allowed, cfg)
    v1_tasks = _build_v1_tasks(corpus, prop_pack, cfg)
    print(f"[PROPOSALS] {prop_pack['stats']} | V1 tasks={len(v1_tasks):,}", flush=True)
    log_stage("proposals", t0)

    t0 = time.monotonic()
    pca_pack = fit_pca_basis(encoder, v1_tasks, support_pack, cfg)
    print(f"[PCA] dim={pca_pack['dim']}, val_capture={pca_pack['val_energy_capture']:.4f} (n_tr={pca_pack['train_samples']:,}, n_val={pca_pack['val_samples']:,})", flush=True)
    log_stage("pca_basis", t0)

    # 4. V1 main sweep (with online 10-fold accumulation + 3 online shuffled-lag null replicates)
    t0 = time.monotonic()
    v1_pack = run_v1_sweep(encoder, v1_tasks, corpus, support_pack, pca_pack, cfg)
    log_stage("V1_main_sweep", t0)

    # 5. Spectral Analyses A, B, C + Nulls + Fold Stability
    t0 = time.monotonic()
    spec_res = run_spectral_analyses(v1_pack, support_pack, pca_pack, vocab, cfg)
    spec_tensors = spec_res.pop("_tensors")
    print(
        f"[SPEC] A PropP(CI)={spec_res['A']['lags_with_property_p_ci']} | "
        f"B top1_long={spec_res['B']['top20_long_lambda'][0]:.2f} (null_max={spec_res['B']['null_top1_max']:.2f}), "
        f"n_sig_gt1={spec_res['B']['n_sig_gt_1_ci']}, n_sig_lt1={spec_res['B']['n_sig_lt_1_ci']}",
        flush=True,
    )
    log_stage("spectral_A_B_C", t0)

    # Time-budget check before V2 & V3
    if (time.monotonic() - t_total) > 0.70 * budget_sec:
        cfg.selectivity.v2_occurrences = min(int(cfg.selectivity.v2_occurrences), 2500)
        cfg.selectivity.v3_occurrences = min(int(cfg.selectivity.v3_occurrences), 2500)
        msg = f"Shrank V2/V3 subsamples to 2500 occurrences due to elapsed time budget."
        deviations.append(msg)
        print(f"[BUDGET] {msg}", flush=True)

    # 6. Variant V2 (direct-only hooks) & Variant V3 (near-side masked far proposals)
    t0 = time.monotonic()
    v2_pack = run_v2_direct_only(encoder, corpus, support_pack, prop_pack, pca_pack, cfg)
    print(f"[V2] hook checks: noedit={v2_pack['hook_check_noedit_max_diff']:.2e}, nofreeze={v2_pack['hook_check_nofreeze_max_diff']:.2e}", flush=True)
    log_stage("V2_direct_only", t0)

    t0 = time.monotonic()
    v3_pack = run_v3_unconstrained_far(encoder, tokenizer, corpus, support_pack, prop_pack, pca_pack, allowed, cfg)
    log_stage("V3_unconstrained_far", t0)

    t0 = time.monotonic()
    v2_res, v3_res = analyze_v2_and_v3(v2_pack, v3_pack, spec_tensors, cfg)
    print(f"[V2/V3] V2 ratios={[round(x, 3) for x in v2_res['direct_over_total_ratio']]} | V2 long pat overlap={v2_res['overlap_v1_top20_long_pattern']:.3f}", flush=True)
    log_stage("analyze_V2_V3", t0)

    # 7. Validation 1 (CoarseWSD-20) & Validation 2 (SWORDS)
    t0 = time.monotonic()
    coarse_by_word = load_coarsewsd_items(tokenizer, absolute(cfg.paths.assets))
    val1_res = run_validation_coarsewsd(encoder, coarse_by_word, support_pack, pca_pack, spec_tensors, cfg)
    print(f"[VAL1 CoarseWSD] full={val1_res['full_B_mean_acc']:.4f} | k=20 long={val1_res['by_k']['20']['long']:.4f} short={val1_res['by_k']['20']['short']:.4f} rand={val1_res['by_k']['20']['random']:.4f}", flush=True)
    log_stage("validation1_coarsewsd", t0)

    t0 = time.monotonic()
    swords_items = load_swords_items(tokenizer, absolute(cfg.paths.assets))
    val2_res = run_validation_swords(encoder, swords_items, allowed, support_pack, pca_pack, spec_tensors, cfg)
    print(f"[VAL2 SWORDS] unfilt P@10={val2_res['unfiltered']['p10']:.4f} | short*0.5 P@10={val2_res['short_reach_shrunk_0.5']['p10']:.4f} | rand*0.5 P@10={val2_res['random_20_shrunk_0.5']['p10_mean']:.4f}", flush=True)
    log_stage("validation2_swords", t0)

    timings["total"] = float(time.monotonic() - t_total)
    results = {
        "corpus_meta": corpus["meta"],
        "support_meta": {"support_size": support_pack["support_size"], "mean_off_focal_mass": support_pack["mean_off_focal_mass"]},
        "proposal_stats": prop_pack["stats"],
        "pca_meta": {k: v for k, v in pca_pack.items() if k != "B"},
        "v1_meta": {"passes": v1_pack["passes"], "elapsed_seconds": v1_pack["elapsed_seconds"]},
        "trace_sanity": spec_res["trace_sanity"],
        "A": spec_res["A"],
        "B": spec_res["B"],
        "C": spec_res["C"],
        "v2": v2_res,
        "v3": v3_res,
        "validation1_coarsewsd": val1_res,
        "validation2_swords": val2_res,
        "timings_seconds": timings,
        "deviations": deviations,
    }

    t0 = time.monotonic()
    make_figures(results, report_dir / "figures")
    save_json(report_dir / "results.json", results)
    write_report(results, report_dir / "report.md")
    log_stage("figures_and_report", t0)
    results["timings_seconds"] = timings
    save_json(report_dir / "results.json", results)

    tracking.finish({
        "support_size": support_pack["support_size"],
        "pca_dim": pca_pack["dim"],
        "pca_val_capture": pca_pack["val_energy_capture"],
        "top1_long_lambda": spec_res["B"]["top20_long_lambda"][0],
        "coarsewsd_k20_long": val1_res["by_k"]["20"]["long"],
        "swords_delta_p10": val2_res["delta_p10_vs_unfiltered"],
        "total_seconds": timings["total"],
    })
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {timings['total'] / 60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.distance_selectivity",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
