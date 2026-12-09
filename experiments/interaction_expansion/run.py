"""Forge + Hydra GPU runner for interaction_expansion (Modules T1-T5 + persisted |S|<=2 artefacts)."""
from collections import Counter
from pathlib import Path
import time

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer

from library.encoder import FrozenMaskedBERT
from library.io import absolute, save_json
from library.runtime import configure

from experiments.interaction_expansion.engine import (
    run_module_t1,
    run_module_t4,
    run_module_t5,
    run_pm4_expansion_and_t2_t3,
    sample_focal_positions,
)
from experiments.interaction_expansion.report import make_figures, write_report


def main(cfg):
    t_total = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    nltk_dir = absolute(cfg.paths.nltk_data)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    support_tokens = list(sup["support_tokens"])
    types = sup["types"]

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    V = len(tokenizer)
    vocab_to_s = torch.full((V,), -1, dtype=torch.long, device=device)
    vocab_to_s[support_ids] = torch.arange(len(support_ids), dtype=torch.long, device=device)

    encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=device, dtype=torch.float16).eval()

    t0 = time.monotonic()
    focals = sample_focal_positions(tokenizer, types, cfg)
    strata_counts = dict(Counter(r["stratum"] for r in focals))
    print(f"[SAMPLE] {len(focals)} focals ({strata_counts}), pm6_eligible={sum(r['has_pm6'] for r in focals)} ({time.monotonic() - t0:.1f}s)", flush=True)

    # T1: Masking vs Marginalising
    t0 = time.monotonic()
    mod_t1 = run_module_t1(encoder, tokenizer, focals, support_ids, vocab_to_s, cfg)
    save_json(report_dir / "moduleT1_mask_vs_marg.json", mod_t1)
    print(f"[T1] singles cos={mod_t1['singles']['fisher_cos']['mean']:.3f} rel={mod_t1['singles']['fisher_rel_err']['mean']:.3f} | pairs cos={mod_t1['pairs']['fisher_cos']['mean']:.3f} ({time.monotonic() - t0:.1f}s)", flush=True)

    # T2 + T3: ±4 Exact Möbius Expansion on all 1,000 focals
    t0 = time.monotonic()
    mod_t2, mod_t3, artefacts_pm4, per_focal = run_pm4_expansion_and_t2_t3(
        encoder, focals, support_ids, vocab_to_s, tokenizer.mask_token_id, cfg,
    )
    save_json(report_dir / "moduleT2_sufficiency.json", mod_t2)
    save_json(report_dir / "moduleT3_loo_interactions.json", mod_t3)
    print(f"[T2/T3] R1_F={mod_t2['overall']['R_k_fisher_mean'][0]:.4f}, R2_F={mod_t2['overall']['R_k_fisher_mean'][1]:.4f} | alpha_slope={mod_t3['alpha_fisher_slope_vs_absd']['slope']:+.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Persist reusable |S|<=2 terms & per-focal summaries in Forge tracking.path
    torch.save(artefacts_pm4, tracking.path / "phi_order1_and_2.pt")
    torch.save(per_focal, tracking.path / "per_focal_summaries.pt")

    # T4: Stability of phi_d between ±4 and ±6 windows (100 focals)
    t0 = time.monotonic()
    mod_t4 = run_module_t4(encoder, focals, artefacts_pm4, support_ids, vocab_to_s, tokenizer.mask_token_id, cfg)
    save_json(report_dir / "moduleT4_window_stability.json", mod_t4)
    print(f"[T4] ±4 vs ±6 cos={mod_t4['overall_fisher_cos_mean']:.3f}, norm_med={mod_t4['overall_norm_ratio_median']:.3f}, pm6 R2_F={mod_t4['pm6_R2_fisher_mean']:.4f} ({time.monotonic() - t0:.1f}s)", flush=True)

    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # T5: Category shifts (WordNet + UK/US + subwords)
    t0 = time.monotonic()
    mod_t5 = run_module_t5(focals, artefacts_pm4, support_tokens, nltk_dir, cfg)
    save_json(report_dir / "moduleT5_category_shifts.json", mod_t5)
    print(f"[T5] done in {time.monotonic() - t0:.1f}s", flush=True)

    total_sec = float(time.monotonic() - t_total)
    meta_info = {
        "source_run": str(source_run),
        "support_size": len(support_tokens),
        "strata_counts": strata_counts,
        "forge_dir": str(tracking.path),
        "total_seconds": total_sec,
    }
    make_figures(mod_t1, mod_t2, mod_t3, mod_t4, mod_t5, report_dir / "figures")
    write_report(mod_t1, mod_t2, mod_t3, mod_t4, mod_t5, meta_info, report_dir / "report.md")
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec / 60:.2f} min.", flush=True)

    tracking.finish({
        "t1_single_fcos": mod_t1["singles"]["fisher_cos"]["mean"],
        "t1_single_frel": mod_t1["singles"]["fisher_rel_err"]["mean"],
        "t2_R1_fisher": mod_t2["overall"]["R_k_fisher_mean"][0],
        "t2_R2_fisher": mod_t2["overall"]["R_k_fisher_mean"][1],
        "t3_alpha_slope": mod_t3["alpha_fisher_slope_vs_absd"]["slope"],
        "t4_fcos": mod_t4["overall_fisher_cos_mean"],
        "total_seconds": total_sec,
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.interaction_expansion",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
