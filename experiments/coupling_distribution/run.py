"""Forge + Hydra CPU runner for coupling_distribution (Modules 0-4 on saved selectivity_diagnostics cache)."""
from pathlib import Path
import time

from forge import run, start_run
import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer

from library.io import absolute, save_json

from experiments.coupling_distribution.analysis import (
    compute_corpus_pair_pmi,
    make_figures,
    make_sentence_bootstrap_weights,
    prepare_analysis_view,
    run_module1,
    run_module2,
    run_module3,
    run_module4,
    write_report,
)


def main(cfg):
    t_total = time.monotonic()
    OmegaConf.resolve(cfg)

    input_run = absolute(cfg.paths.input_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    # Load saved Forge artifacts (CPU only, zero BERT forwards)
    t0 = time.monotonic()
    meta = torch.load(input_run / "sample_meta.pt", map_location="cpu", weights_only=False)
    sup = torch.load(input_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    lags = list(sup["lags"])
    types = sup["types"]

    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    specials = set(tokenizer.all_special_ids)
    alt_is_punct_vocab = np.asarray(
        [(i not in specials) and (not any(ch.isalnum() for ch in tok)) for i, tok in enumerate(vocab)],
        dtype=np.uint8,
    )

    view_main = prepare_analysis_view(meta, lags, vocab, alt_is_punct_vocab, main_only=True)
    view_sec = prepare_analysis_view(meta, lags, vocab, alt_is_punct_vocab, main_only=False)
    print(f"[LOAD] main={view_main['n_samples']:,}, sec={view_sec['n_samples']:,} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Module 0 JSON
    mod0 = {
        "input_run": str(input_run),
        "fields": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in meta.items()},
        "delta_sq_space": "1024-dim PCA basis B (capturing 99.97% of full |S|=6000 centered-logit energy)",
        "edit_grouping_available": True,
        "edit_grouping_keys": ["sent_idx", "edit_word", "alt_tok"],
        "focal_identity_available": True,
        "disabled_modules": [],
        "total_samples": int(len(meta["sent_idx"])),
        "main_samples": view_main["n_samples"],
        "main_median_dq": view_main["median_delta_sq"],
        "main_eps": view_main["eps"],
        "main_within_10x_eps": view_main["within_10x_eps"],
        "sec_median_dq": view_sec["median_delta_sq"],
        "sec_eps": view_sec["eps"],
        "sec_within_10x_eps": view_sec["within_10x_eps"],
    }
    save_json(report_dir / "module0_audit.json", mod0)

    # Shared 1000-resample sentence-cluster bootstrap weights
    n_sents = int(meta["sent_idx"].max().item()) + 1
    n_boot = int(cfg.coupling.bootstrap_resamples)
    n_workers = int(cfg.runtime.workers)
    W_boot = make_sentence_bootstrap_weights(n_sents, n_boot, int(cfg.seed) + 1)

    # Module 1: Quantile-offset curves
    t0 = time.monotonic()
    mod1 = {
        "main": run_module1(view_main, W_boot, cfg.coupling.quantiles, n_workers=n_workers),
        "secondary": run_module1(view_sec, W_boot, cfg.coupling.quantiles, n_workers=n_workers),
    }
    save_json(report_dir / "module1_quantiles.json", mod1)
    print(f"[MOD-1] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module 2: Nested lognormal mixtures (K=2, K=3; FREQ-ONLY, WEAK-ONLY, BOTH)
    t0 = time.monotonic()
    mod2 = {
        "main": run_module2(view_main, W_boot, cfg, n_workers=n_workers),
        "secondary": run_module2(view_sec, W_boot, cfg, n_workers=n_workers),
    }
    save_json(report_dir / "module2_mixture.json", mod2)
    print(f"[MOD-2] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module 3: Within-edit far profiles
    t0 = time.monotonic()
    mod3 = {
        "main": run_module3(view_main, W_boot, cfg),
        "secondary": run_module3(view_sec, W_boot, cfg),
    }
    save_json(report_dir / "module3_within_edit.json", mod3)
    print(f"[MOD-3] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module 4: Corpus PMI (persisted in Forge tracking.path!) + far response regression
    t0 = time.monotonic()
    pmi_pack = compute_corpus_pair_pmi(tokenizer, types, cfg)
    torch.save(pmi_pack, tracking.path / "corpus_pair_pmi.pt")
    mod4 = {
        "corpus_sentences": pmi_pack["n_corpus_sentences"],
        "pmi_artifact": str(tracking.path / "corpus_pair_pmi.pt"),
        "main": run_module4(view_main, types, pmi_pack, W_boot, cfg),
        "secondary": run_module4(view_sec, types, pmi_pack, W_boot, cfg),
    }
    save_json(report_dir / "module4_predictors.json", mod4)
    print(f"[MOD-4] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Figures & report
    t0 = time.monotonic()
    make_figures(mod1["main"], mod1["secondary"], mod2["main"], mod3["main"], mod4["main"], report_dir / "figures")
    write_report(mod0, mod1, mod2, mod3, mod4, report_dir / "report.md")
    total_sec = float(time.monotonic() - t_total)
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec:.1f}s", flush=True)

    tracking.finish({
        "k2_freq_cv_ll": mod2["main"]["models"]["K2"]["freq_only"]["cv5_heldout_ll"],
        "k2_weak_cv_ll": mod2["main"]["models"]["K2"]["weak_only"]["cv5_heldout_ll"],
        "k2_both_cv_ll": mod2["main"]["models"]["K2"]["both"]["cv5_heldout_ll"],
        "m3_peak_share_excess": mod3["main"]["peak_share"]["excess_vs_shuffle"],
        "m4_delta_r2_pmi": mod4["main"]["delta_r2_pmi_over_b_tok"],
        "total_seconds": total_sec,
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.coupling_distribution",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
