"""Forge + Hydra resumable, fault-isolated overnight runner for bidirectional_profiles (Modules 0-5)."""
import json
from pathlib import Path
import time
import traceback

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer, BertForMaskedLM

from library.io import absolute
from library.runtime import configure

from experiments.bidirectional_profiles.common import (
    BudgetTracker,
    CategoryClassifier,
    atomic_json_save,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
)
from experiments.bidirectional_profiles.mod0_audit import run_module0_audit
from experiments.bidirectional_profiles.mod1_swords import run_module1_swords
from experiments.bidirectional_profiles.mod2_coarsewsd import run_module2_coarsewsd
from experiments.bidirectional_profiles.mod3_analyses import (
    run_module3a_swords,
    run_module3b_coarsewsd,
    run_module3c_powerlaw,
)
from experiments.bidirectional_profiles.mod4_ner_compute import run_module4_ner_compute
from experiments.bidirectional_profiles.mod5_ner_eval import run_module5_ner_eval
from experiments.bidirectional_profiles.report import make_all_figures, write_report


def _load_json_if(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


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
    cfg.paths.assets_dir = str(absolute(cfg.paths.assets_dir))
    cfg.paths.pmi_run = str(absolute(cfg.paths.pmi_run))

    # Resumable Forge directory: reuse prior forge_dir if state.json exists, else start fresh Forge run
    state_path = results_dir / "state.json"
    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    if state_path.exists():
        prev_state = json.loads(state_path.read_text())
        forge_dir = Path(prev_state["forge_dir"])
        forge_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RESUME] Reusing existing Forge artefact directory: {forge_dir}", flush=True)
    else:
        forge_dir = Path(tracking.path)
        atomic_json_save({"forge_dir": str(forge_dir), "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}, state_path)

    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    budget = BudgetTracker(cfg.budget.total_hours, cfg.budget.checkpoint_minutes)
    device = cfg.runtime.device

    # Shared support S, basis B, tokenizer, and BertForMaskedLM (fp16)
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)
    support_tokens = list(sup["support_tokens"])
    B_dev = sup["B"].to(device=device, dtype=torch.float32)  # [6000, 1024]

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    V = len(tokenizer)
    vocab_to_s = torch.full((V,), -1, dtype=torch.long, device=device)
    vocab_to_s[support_ids] = torch.arange(len(support_ids), dtype=torch.long, device=device)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)

    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)
    cat_clf = CategoryClassifier(support_tokens, nltk_dir)
    print(f"[INIT] Ready: |S|={len(support_ids)}, B={tuple(B_dev.shape)}, single-WP cands={int(cand_mask.sum().item())}, forge={forge_dir}", flush=True)

    errors = {}
    m0 = m1 = m2 = m3a = m3b = m3c = m4 = m5 = None
    loss_hists = None
    mod1_path = forge_dir / "module1_swords.pt"
    mod2_path = forge_dir / "module2_coarsewsd.pt"
    mod4_dir = forge_dir / "module4_ner"

    def _record_error(mod_name, exc):
        tb = traceback.format_exc()
        errors[mod_name] = {"error": str(exc), "traceback": tb}
        atomic_json_save(errors, results_dir / "errors.json")
        print(f"[ERROR:{mod_name}] {exc}\n{tb}", flush=True)

    # ---- Module 0: Audit ----
    try:
        m0_path = report_dir / "module0_audit.json"
        if m0_path.exists():
            m0 = _load_json_if(m0_path)
            print("[MOD0] Reused existing module0_audit.json", flush=True)
        else:
            m0 = run_module0_audit(bert_mlm, tokenizer, head_s, cfg)
            atomic_json_save(m0, m0_path)
            print(f"[MOD0 DONE] throughput={m0['gpu_throughput']['seq_per_sec']:.0f} seq/s ({m0['elapsed_seconds']:.1f}s)", flush=True)
    except Exception as exc:
        _record_error("module0", exc)

    # ---- Module 1: SWORDS ----
    try:
        m1, mod1_path = run_module1_swords(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, cat_clf, budget, forge_dir, cfg)
        atomic_json_save(m1, report_dir / "module1_swords.json")
        print(f"[MOD1 DONE] {m1['n_instances_completed']} inst in {m1['elapsed_seconds']/60:.1f}m", flush=True)
    except Exception as exc:
        _record_error("module1", exc)

    # ---- Module 2: CoarseWSD-20 ----
    try:
        m2, mod2_path = run_module2_coarsewsd(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, cat_clf, budget, forge_dir, cfg)
        atomic_json_save(m2, report_dir / "module2_coarsewsd.json")
        print(f"[MOD2 DONE] {m2['n_instances_completed']} inst in {m2['elapsed_seconds']/60:.1f}m", flush=True)
    except Exception as exc:
        _record_error("module2", exc)

    # ---- Module 4: NER Receiver Terms + Fisher Ridge Solves ----
    try:
        m4, mod4_dir = run_module4_ner_compute(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, budget, forge_dir, cfg)
        atomic_json_save(m4, report_dir / "module4_ner_compute.json")
        print(f"[MOD4 DONE] splits={list(m4['splits'].keys())} in {m4['elapsed_seconds']/60:.1f}m", flush=True)
    except Exception as exc:
        _record_error("module4", exc)

    # Free BERT model from VRAM before Module 5 training & Module 3b GPU logistic probes
    del bert_mlm, head_s, B_dev
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- Module 5: Downstream NER Training & Evaluation ----
    try:
        if (mod4_dir / "module4_index.pt").exists():
            m5, loss_hists = run_module5_ner_eval(mod4_dir, report_dir, cfg)
            atomic_json_save(m5, report_dir / "module5_ner_eval.json")
            print(f"[MOD5 DONE] chosen_lam={m5['chosen_ridge_lambda']} in {m5['elapsed_seconds']/60:.1f}m", flush=True)
        else:
            print("[MOD5 SKIP] Module 4 index missing.", flush=True)
    except Exception as exc:
        _record_error("module5", exc)

    # ---- Module 3: Analyses of Modules 1 & 2 (3a, 3b, 3c) ----
    m3_bundle = {}
    try:
        if mod1_path.exists():
            m3a = run_module3a_swords(mod1_path, cfg)
            m3_bundle["module3a_swords"] = m3a
            print(f"[MOD3a DONE] ({m3a['elapsed_seconds']:.1f}s)", flush=True)
    except Exception as exc:
        _record_error("module3a", exc)

    try:
        if mod2_path.exists():
            m3b = run_module3b_coarsewsd(mod2_path, cfg)
            m3_bundle["module3b_coarsewsd"] = m3b
            print(f"[MOD3b DONE] ({m3b['elapsed_seconds']:.1f}s)", flush=True)
    except Exception as exc:
        _record_error("module3b", exc)

    try:
        if mod1_path.exists() or mod2_path.exists():
            m3c = run_module3c_powerlaw(mod1_path if mod1_path.exists() else None, mod2_path if mod2_path.exists() else None, forge_dir)
            m3_bundle["module3c_powerlaw"] = m3c
            print(f"[MOD3c DONE] ({m3c['elapsed_seconds']:.1f}s)", flush=True)
    except Exception as exc:
        _record_error("module3c", exc)

    if m3_bundle:
        atomic_json_save(m3_bundle, report_dir / "module3_analyses.json")

    # ---- Figures & Final Report ----
    total_sec = float(time.monotonic() - t_total)
    meta_info = {
        "source_run": str(source_run),
        "support_size": len(support_tokens),
        "forge_dir": str(forge_dir),
        "total_seconds": total_sec,
    }
    try:
        make_all_figures(m3a, m3b, m5, loss_hists, report_dir / "figures")
        write_report(m0, m1, m2, m3a, m3b, m3c, m4, m5, errors, meta_info, report_dir / "report.md")
        print(f"[ALL DONE] Report written to {report_dir / 'report.md'} in {total_sec/3600:.2f}h ({len(errors)} errors).", flush=True)
    except Exception as exc:
        _record_error("report", exc)

    tracking.finish({
        "total_seconds": total_sec,
        "n_errors": len(errors),
        "m1_n": m1["n_instances_completed"] if m1 else 0,
        "m2_n": m2["n_instances_completed"] if m2 else 0,
        "m5_conll_base": m5["conditions"]["baseline_t"]["conll_test_f1_mean"] if m5 else float("nan"),
        "m5_nrb_base": m5["conditions"]["baseline_t"]["nrb_macro_f1_mean"] if m5 else float("nan"),
        "m5_nrb_near1": m5["conditions"]["near_1.0"]["nrb_macro_f1_mean"] if m5 else float("nan"),
    })
    return 0 if not errors else 1


if __name__ == "__main__":
    import sys
    run(
        "experiments.bidirectional_profiles",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
