"""Forge + Hydra resumable, fault-isolated runner for semcor_factorial (Part A + Part B)."""
import json
from pathlib import Path
import time
import traceback

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.io import absolute
from library.marginal import (
    BudgetTracker,
    atomic_json_save,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
)
from library.runtime import configure

from experiments.semcor_factorial.partA_analysis import run_partA_analysis
from experiments.semcor_factorial.partA_semcor import run_partA_extract
from experiments.semcor_factorial.partB_ner import run_partB_extract, run_partB_train_eval
from experiments.semcor_factorial.report import make_figures, write_report


def main(cfg):
    t_total = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    nltk_dir = absolute(cfg.paths.nltk_data)
    cfg.paths.assets_dir = str(absolute(cfg.paths.assets_dir))
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    state_path = results_dir / "state.json"
    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    if state_path.exists():
        forge_dir = Path(json.loads(state_path.read_text())["forge_dir"])
        forge_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RESUME] Reusing Forge artefact dir: {forge_dir}", flush=True)
    else:
        forge_dir = Path(tracking.path)
        atomic_json_save({"forge_dir": str(forge_dir), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}, state_path)

    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")
    budget = BudgetTracker(cfg.budget.total_hours, cfg.budget.checkpoint_minutes)
    device = cfg.runtime.device

    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    B_dev = sup["B"].to(device=device, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    V = len(tokenizer)
    vocab_to_s = torch.full((V,), -1, dtype=torch.long, device=device)
    vocab_to_s[support_ids] = torch.arange(len(support_ids), dtype=torch.long, device=device)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)

    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)
    print(f"[INIT] |S|={len(support_ids)}, B={tuple(B_dev.shape)}, single-WP cands={int(cand_mask.sum().item())}, forge={forge_dir}", flush=True)

    errors = {}
    partA_res = partB_res = loss_hists = None
    sims_path = forge_dir / "partA_pair_sims.pt"
    partB_dir = forge_dir / "partB_ner"

    def _err(stage, exc):
        tb = traceback.format_exc()
        errors[stage] = {"error": str(exc), "traceback": tb}
        atomic_json_save(errors, results_dir / "errors.json")
        print(f"[ERROR:{stage}] {exc}\n{tb}", flush=True)

    # ---- Part A Extract ----
    try:
        _, sims_path, _ = run_partA_extract(
            bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, nltk_dir, budget, forge_dir, cfg,
        )
    except Exception as exc:
        _err("partA_extract", exc)

    # ---- Part B Extract (hidden-space H_{i<-j} + MLM-head diagnostic) ----
    try:
        _, partB_dir = run_partB_extract(
            bert_mlm, tokenizer, head_s, vocab_to_s, cand_mask, budget, forge_dir, cfg,
        )
    except Exception as exc:
        _err("partB_extract", exc)

    # Free BERT VRAM before Part B training & Part A analysis
    del bert_mlm, head_s, B_dev
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Part A Analysis ----
    try:
        if sims_path.exists():
            partA_res = run_partA_analysis(sims_path, cfg)
            atomic_json_save(partA_res, report_dir / "partA_semcor.json")
            pf = partA_res["primary_pbar_fisher"]
            print(
                f"[PART-A ANALYSIS DONE] H(recv)={pf['modes']['recv_vis']['band_test_H']['H_reml_estimate']:+.4f} "
                f"(p={pf['modes']['recv_vis']['band_test_H']['perm_p_one_sided']:.4g}) | "
                f"H(emit_vis)={pf['modes']['emit_vis']['band_test_H']['H_reml_estimate']:+.4f} | "
                f"H(emit_msk)={pf['modes']['emit_msk']['band_test_H']['H_reml_estimate']:+.4f}",
                flush=True,
            )
    except Exception as exc:
        _err("partA_analysis", exc)

    # ---- Part B Sanity Checks, Training & Evaluation ----
    try:
        if (partB_dir / "partB_index.pt").exists():
            partB_res, loss_hists = run_partB_train_eval(partB_dir, report_dir, cfg)
            atomic_json_save(partB_res, report_dir / "partB_ner.json")
            print(f"[PART-B EVAL DONE] ({partB_res['elapsed_seconds']/60:.1f}m)", flush=True)
    except Exception as exc:
        _err("partB_eval", exc)

    # ---- Figures & Report ----
    total_sec = float(time.monotonic() - t_total)
    meta_info = {
        "source_run": str(source_run),
        "support_size": int(len(support_ids)),
        "forge_dir": str(forge_dir),
        "total_seconds": total_sec,
    }
    try:
        make_figures(partA_res, partB_res, loss_hists, report_dir / "figures")
        write_report(partA_res, partB_res, errors, meta_info, report_dir / "report.md")
        print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec/3600:.2f}h ({len(errors)} errors).", flush=True)
    except Exception as exc:
        _err("report", exc)

    tracking.finish({
        "total_seconds": total_sec,
        "n_errors": len(errors),
        "partA_H_recv": partA_res["primary_pbar_fisher"]["modes"]["recv_vis"]["band_test_H"]["H_reml_estimate"] if partA_res else float("nan"),
        "partA_H_emit_msk": partA_res["primary_pbar_fisher"]["modes"]["emit_msk"]["band_test_H"]["H_reml_estimate"] if partA_res else float("nan"),
        "partB_conll_base": partB_res["conditions"]["baseline"]["conll_test_f1_mean"] if partB_res else float("nan"),
        "partB_nrb_base": partB_res["conditions"]["baseline"]["nrb_macro_f1_mean"] if partB_res else float("nan"),
        "partB_nrb_near1": partB_res["conditions"]["near_1.0"]["nrb_macro_f1_mean"] if partB_res else float("nan"),
    })
    return 0 if not errors else 1


if __name__ == "__main__":
    import sys
    run(
        "experiments.semcor_factorial",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
