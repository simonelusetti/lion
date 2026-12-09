"""Forge + Hydra GPU runner for marginal_expansion (Modules M1-M5, both readouts)."""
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

from experiments.marginal_expansion.engine import (
    run_m3_and_m2,
    run_m4_stability,
    run_m5_categories,
    run_singles_and_m1,
    sample_focals,
)
from experiments.marginal_expansion.report import make_figures, write_report


def build_single_wp_candidate_mask(tokenizer, device):
    """Boolean mask [V] keeping only standalone single-WordPiece non-special, non-unused tokens."""
    special = set(tokenizer.all_special_ids)
    V = len(tokenizer)
    toks = tokenizer.convert_ids_to_tokens(list(range(V)))
    mask = [
        (i not in special) and (not t.startswith("##")) and (not t.startswith("[unused"))
        for i, t in enumerate(toks)
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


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
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    print(f"[INIT] Vocab={V}, single-WP candidates={int(cand_mask.sum().item())}, support={len(support_ids)}", flush=True)

    encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=device, dtype=torch.float16).eval()

    # Sample exact same 1,000 focals as interaction_expansion
    t0 = time.monotonic()
    focals = sample_focals(tokenizer, types, cfg)
    strata_counts = dict(Counter(r["stratum"] for r in focals))
    print(f"[SAMPLE] {len(focals)} focals ({strata_counts}), pm6={sum(r['has_pm6'] for r in focals)} ({time.monotonic() - t0:.1f}s)", flush=True)

    # Singles (1,000 focals) + M1 (200 focals K-convergence & split-half)
    mod_m1, singles_pack = run_singles_and_m1(
        encoder, tokenizer, focals, support_ids, vocab_to_s, cand_mask, cfg,
    )
    save_json(report_dir / "moduleM1_convergence.json", mod_m1)
    torch.save(singles_pack, tracking.path / "U_singles.pt")
    print(
        f"[M1 DONE] off cos64={mod_m1['convergence_vs_k128']['off_focal']['64']['overall_fcos']:.4f} "
        f"(split={mod_m1['split_half_noise_floor']['off_focal']['overall_fcos']:.4f}) | "
        f"msk cos64={mod_m1['convergence_vs_k128']['masked_focal']['64']['overall_fcos']:.4f} "
        f"(split={mod_m1['split_half_noise_floor']['masked_focal']['overall_fcos']:.4f}) "
        f"({mod_m1['elapsed_seconds']:.1f}s)",
        flush=True,
    )

    # M3 (300 focals x 66 pairs) + M2 (200 triples reusing M3 pairs)
    mod_m3, mod_m2, pairs_art, triples_art = run_m3_and_m2(
        encoder, tokenizer, focals, singles_pack, support_ids, vocab_to_s, cand_mask, cfg,
    )
    save_json(report_dir / "moduleM3_interactions.json", mod_m3)
    save_json(report_dir / "moduleM2_sufficiency.json", mod_m2)
    torch.save(pairs_art, tracking.path / "I_pairs_300.pt")
    torch.save(triples_art, tracking.path / "triples_200.pt")
    print(
        f"[M3+M2 DONE] off R1={mod_m2['off_focal']['overall']['R1_F']['mean']:.4f} R2={mod_m2['off_focal']['overall']['R2_F']['mean']:.4f} | "
        f"msk R1={mod_m2['masked_focal']['overall']['R1_F']['mean']:.4f} R2={mod_m2['masked_focal']['overall']['R2_F']['mean']:.4f} "
        f"(M3 {mod_m3['elapsed_seconds']:.1f}s, M2 {mod_m2['elapsed_seconds']:.1f}s)",
        flush=True,
    )

    # M4 (200 focals stability under 1 far-word swap)
    mod_m4 = run_m4_stability(
        encoder, tokenizer, focals, singles_pack, support_ids, vocab_to_s, cand_mask, cfg,
    )
    save_json(report_dir / "moduleM4_stability.json", mod_m4)
    print(
        f"[M4 DONE] off cos={mod_m4['off_focal']['overall_fcos_mean']:.4f} | "
        f"msk cos={mod_m4['masked_focal']['overall_fcos_mean']:.4f} ({mod_m4['elapsed_seconds']:.1f}s)",
        flush=True,
    )

    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # M5 (category shifts on all 1,000 focals, CPU)
    t0 = time.monotonic()
    mod_m5 = run_m5_categories(focals, singles_pack, support_tokens, nltk_dir, cfg)
    save_json(report_dir / "moduleM5_categories.json", mod_m5)
    print(f"[M5 DONE] ({time.monotonic() - t0:.1f}s)", flush=True)

    total_sec = float(time.monotonic() - t_total)
    meta_info = {
        "source_run": str(source_run),
        "support_size": len(support_tokens),
        "strata_counts": strata_counts,
        "forge_dir": str(tracking.path),
        "total_seconds": total_sec,
    }
    make_figures(mod_m1, mod_m2, mod_m3, mod_m4, mod_m5, report_dir / "figures")
    write_report(mod_m1, mod_m2, mod_m3, mod_m4, mod_m5, meta_info, report_dir / "report.md")
    print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec / 60:.2f} min.", flush=True)

    tracking.finish({
        "off_m1_cos64": mod_m1["convergence_vs_k128"]["off_focal"]["64"]["overall_fcos"],
        "msk_m1_cos64": mod_m1["convergence_vs_k128"]["masked_focal"]["64"]["overall_fcos"],
        "off_m2_R2": mod_m2["off_focal"]["overall"]["R2_F"]["mean"],
        "msk_m2_R2": mod_m2["masked_focal"]["overall"]["R2_F"]["mean"],
        "off_m4_cos": mod_m4["off_focal"]["overall_fcos_mean"],
        "msk_m4_cos": mod_m4["masked_focal"]["overall_fcos_mean"],
        "total_seconds": total_sec,
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.marginal_expansion",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
