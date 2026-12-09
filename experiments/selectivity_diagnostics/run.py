"""Forge + Hydra runner for selectivity_diagnostics (cache in tracking.path, JSONs/plots/report in experiments/)."""
from pathlib import Path
import time

from forge import run, start_run
from omegaconf import OmegaConf
import torch
from transformers import AutoTokenizer

from library.encoder import FrozenMaskedBERT
from library.io import absolute, save_json
from library.runtime import configure

from experiments.selectivity_diagnostics.data_cache import build_and_save_cache, cache_complete, load_cache
from experiments.selectivity_diagnostics.modules import (
    aggregate_folds,
    make_figures,
    run_module_a,
    run_module_b,
    run_module_c,
    run_module_d,
    run_module_e,
    solve_mean_all,
    write_report,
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

    # Reusable cache lives inside Forge's tracking.path (unless paths.cache_dir override is supplied)
    explicit_cache = absolute(cfg.paths.cache_dir) if cfg.paths.cache_dir else None
    cache_dir = explicit_cache if cache_complete(explicit_cache) else tracking.path

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    vocab = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))

    regen_timings = {}
    t_regen = time.monotonic()
    if not cache_complete(cache_dir):
        encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=cfg.runtime.device, dtype=torch.float32).eval()
        regen_timings = build_and_save_cache(encoder, tokenizer, cache_dir, cfg)
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    regen_seconds = float(time.monotonic() - t_regen)

    cache = load_cache(cache_dir)
    sup = cache["support_and_basis"]
    ef = cache["E_fold"]
    ec = cache["E_chunks"]
    ep = cache["E_punct_split"]
    es = cache["E_shuf"]
    ev3 = cache["E_v3"]
    smeta = cache["sample_meta"]

    lags = list(sup["lags"])
    D = int(sup["dim"])
    alpha = float(cfg.diagnostics.ridge_c) / D  # exact: mean_eig(Ehat) = tr(Ehat)/D = 1/D
    device = cfg.runtime.device

    E_fold = ef["E_fold"].double()
    w_fold = ef["fold_weight"].double()
    E_chunk = ec["E_chunk"].double()
    w_chunk = ec["chunk_weight"].double()
    E_shuf = es["E_shuf"].double().to(device)
    E_v3 = ev3["E_v3"].double()
    v3_lags = list(ev3["lags"])

    _, Ehat, tr_full = aggregate_folds(E_fold.to(device), w_fold.to(device))
    print(f"[REPRO] tr(-1)={tr_full[5]:.2f}, tr(+1)={tr_full[6]:.2f}, tr(+6)={tr_full[11]:.2f}", flush=True)

    # Module 0: audit & cache record
    mod0 = {
        "run2_saved_matrices": False,
        "cache_dir": str(cache_dir),
        "forge_signature": tracking.signature,
        "support_size": int(sup["support_size"]),
        "mean_off_focal_mass": float(sup["mean_off_focal_mass"]),
        "pca_dim": D,
        "pca_val_capture": float(sup["val_energy_capture"]),
        "regen_seconds": regen_seconds,
        "regen_timings": regen_timings,
        "repro_trace_by_lag": tr_full.cpu().numpy().tolist(),
    }
    save_json(report_dir / "module0_audit.json", mod0)

    # Module A: tuning curves
    t0 = time.monotonic()
    _, U_mean, _ = solve_mean_all(Ehat, alpha, top_k=5)
    modA = run_module_a(Ehat, E_shuf, U_mean, lags, alpha, cfg, label="mean")
    save_json(report_dir / "moduleA_tuning_curves.json", modA)
    print(f"[MOD-A] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module B: eigenvalue gaps & fold subspace stability
    t0 = time.monotonic()
    modB = run_module_b(E_fold, w_fold, E_chunk, w_chunk, lags, alpha, cfg)
    save_json(report_dir / "moduleB_gaps_stability.json", modB)
    print(f"[MOD-B] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module D: sharpened constructions (D1 minimax, D2 inner rivals) + V3 overlap
    t0 = time.monotonic()
    modD = run_module_d(E_fold, w_fold, E_shuf, E_v3, v3_lags, lags, alpha, cfg)
    save_json(report_dir / "moduleD_sharpened.json", modD)
    print(f"[MOD-D] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module C: nested sentence-chunk sample-size curves (mean, D1, D2)
    t0 = time.monotonic()
    modC_all = {
        "mean": run_module_c(E_chunk, w_chunk, lags, alpha, cfg, method="mean"),
        "d1": run_module_c(E_chunk, w_chunk, lags, alpha, cfg, method="d1"),
        "d2": run_module_c(E_chunk, w_chunk, lags, alpha, cfg, method="d2"),
    }
    save_json(report_dir / "moduleC_sample_size.json", modC_all)
    print(f"[MOD-C] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Module E: punctuation split & +6 window-edge anomaly
    t0 = time.monotonic()
    modE = run_module_e(ep, smeta, vocab, lags, alpha, cfg)
    save_json(report_dir / "moduleE_punctuation_and_p6.json", modE)
    print(f"[MOD-E] done in {time.monotonic() - t0:.1f}s", flush=True)

    # Figures & report
    t0 = time.monotonic()
    make_figures(modA, modB, modC_all, modD, modE, report_dir / "figures")
    write_report(mod0, modA, modB, modC_all, modD, modE, report_dir / "report.md")
    print(f"[REPORT] written in {time.monotonic() - t0:.1f}s | total {(time.monotonic() - t_total) / 60:.2f} min", flush=True)

    far_lags = [-6, -5, -4, 4, 5, 6]
    tracking.finish({
        "far_io_mean5": sum(modA["by_lag"][str(d)]["inner_outer_ratio_mean5"] for d in far_lags) / len(far_lags),
        "far_fold_f5_mean": sum(modD["comparison"]["mean"][str(d)]["fold_cos2_f5"] for d in far_lags) / len(far_lags),
        "far_fold_f5_d1": sum(modD["comparison"]["d1"][str(d)]["fold_cos2_f5"] for d in far_lags) / len(far_lags),
        "far_fold_f5_d2": sum(modD["comparison"]["d2"][str(d)]["fold_cos2_f5"] for d in far_lags) / len(far_lags),
        "p6_nonpunct_lam1": modE["nonpunct"]["6"]["mean_top1_lambda"],
        "total_seconds": float(time.monotonic() - t_total),
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.selectivity_diagnostics",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
