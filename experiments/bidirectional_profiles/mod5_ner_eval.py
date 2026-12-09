"""Module 5 — Downstream NER linear BIO tagger on filtered representations + full loss curves."""
from pathlib import Path
import time

import numpy as np
from seqeval.metrics import f1_score as seqeval_f1
import torch
from torch import nn

from experiments.bidirectional_profiles.common import atomic_json_save

CONDITIONS = [
    ("baseline_t", "baseline (0, 0)"),
    ("ref_hidden_h", "ref last hidden h"),
    ("near_0.5", "(0.5, 0)"),
    ("near_1.0", "(1, 0)"),
    ("far_0.5", "(0, 0.5)"),
    ("far_1.0", "(0, 1)"),
    ("both_0.5", "(0.5, 0.5)"),
    ("both_1.0", "(1, 1)"),
    ("ctrl_reverse", "ctrl reverse (-F)"),
    ("ctrl_random_offsets", "ctrl random-4"),
    ("ctrl_uniform_shrink", "ctrl uniform shrink"),
]
FULL_EPOCH_CONDITIONS = {"baseline_t", "near_1.0"}


def build_condition_features(split_data, cond_name, lam_idx):
    """Assemble [N_tok, 768] float32 features for one condition from Module 4's split artefact."""
    if cond_name == "ref_hidden_h":
        return split_data["h"].float()
    t = split_data["t"].float()
    if cond_name == "baseline_t":
        return t
    dt_N = split_data["dt"][:, lam_idx, 0].float()
    dt_F = split_data["dt"][:, lam_idx, 1].float()
    dt_R = split_data["dt"][:, lam_idx, 2].float()
    if cond_name == "near_0.5":
        return t - 0.5 * dt_N
    if cond_name == "near_1.0":
        return t - 1.0 * dt_N
    if cond_name == "far_0.5":
        return t + 0.5 * dt_F
    if cond_name == "far_1.0":
        return t + 1.0 * dt_F
    if cond_name == "both_0.5":
        return t - 0.5 * dt_N + 0.5 * dt_F
    if cond_name == "both_1.0":
        return t - 1.0 * dt_N + 1.0 * dt_F
    if cond_name == "ctrl_reverse":
        return t - 1.0 * dt_F
    if cond_name == "ctrl_random_offsets":
        nN = split_data["norm_N"].float()
        nR = split_data["norm_R"].float()
        scale = torch.where(nR > 1e-8, nN / nR.clamp_min(1e-8), torch.zeros_like(nN))
        return t - scale[:, None] * dt_R
    if cond_name == "ctrl_uniform_shrink":
        nN = split_data["norm_N"].float()
        nNF = split_data["norm_NF"].float()
        kappa = torch.where(nNF > 1e-8, nN / nNF.clamp_min(1e-8), torch.zeros_like(nN))
        return t - kappa[:, None] * (dt_N + dt_F)
    raise ValueError(f"Unknown condition: {cond_name}")


def _decode_conll_seqs(pred_ids, gold_ids, sent_offsets, label_names):
    y_true, y_pred = [], []
    p_np = pred_ids.numpy()
    g_np = gold_ids.numpy()
    for si in range(len(sent_offsets) - 1):
        a, b = int(sent_offsets[si]), int(sent_offsets[si + 1])
        y_true.append([label_names[int(x)] for x in g_np[a:b]])
        y_pred.append([label_names[int(x)] for x in p_np[a:b]])
    return y_true, y_pred


def _eval_nrb_wts(logits, gold_ids, label_names):
    """Score NRB/WTS on their single annotated target entity token per sentence.
    Reports BOTH unconstrained BIO->type Macro-F1/Acc (over PER/ORG/LOC) and 3-way constrained Macro-F1/Acc."""
    # Map BIO label IDs -> coarse type: 0=O, 1=PER, 2=ORG, 3=LOC, 4=MISC
    bio_to_type = []
    for name in label_names:
        if name.endswith("PER"):
            bio_to_type.append(1)
        elif name.endswith("ORG"):
            bio_to_type.append(2)
        elif name.endswith("LOC"):
            bio_to_type.append(3)
        elif name.endswith("MISC"):
            bio_to_type.append(4)
        else:
            bio_to_type.append(0)
    b2t = torch.tensor(bio_to_type, dtype=torch.long)

    g_type = b2t[gold_ids.long()]
    # Only annotated entity tokens (1, 2, 3) are evaluated (other tokens in NRB/WTS are unannotated O)
    mask = (g_type >= 1) & (g_type <= 3)
    g_t = g_type[mask].numpy()

    # Unconstrained prediction: argmax over all 9 BIO tags -> mapped to {0,1,2,3,4}
    pred_bio = logits[mask].argmax(-1)
    p_uncon = b2t[pred_bio].numpy()

    # 3-way constrained prediction: sum probabilities into {PER, ORG, LOC}, argmax
    probs = logits[mask].softmax(-1)
    p3 = torch.zeros(len(g_t), 3, dtype=torch.float32)
    for bio_i, t_id in enumerate(bio_to_type):
        if 1 <= t_id <= 3:
            p3[:, t_id - 1] += probs[:, bio_i]
    p_con3 = (p3.argmax(-1) + 1).numpy()

    def _scores(g, p):
        acc = float((g == p).mean())
        f1s = []
        for c in (1, 2, 3):
            tp = int(((g == c) & (p == c)).sum())
            fp = int(((g != c) & (p == c)).sum())
            fn = int(((g == c) & (p != c)).sum())
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
        return {"macro_f1": float(np.mean(f1s)), "accuracy": acc, "per_type_f1": {"PER": f1s[0], "ORG": f1s[1], "LOC": f1s[2]}}

    return {
        "n_annotated": int(mask.sum().item()),
        "unconstrained": _scores(g_t, p_uncon),
        "constrained_3way": _scores(g_t, p_con3),
        "gold_types": g_t,
        "pred_uncon": p_uncon,
        "pred_con3": p_con3,
    }


def _train_one_tagger(x_tr, y_tr, x_dv, y_dv, dv_offsets, label_names, cfg, seed, full_epochs=False):
    """Train linear softmax BIO tagger (Adam lr=1e-3, batch=512, max 30 epochs, patience 5)."""
    device = cfg.runtime.device
    ncfg = cfg.ner
    n_classes = len(label_names)
    bsz = int(ncfg.batch_tokens)
    ebsz = int(ncfg.eval_batch_tokens)
    max_ep = int(ncfg.max_epochs)
    patience = int(ncfg.patience)
    log_every = int(ncfg.log_every_steps)

    torch.manual_seed(int(cfg.seed) + seed * 97)
    model = nn.Linear(x_tr.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(ncfg.lr))
    crit = nn.CrossEntropyLoss()

    x_tr_d = x_tr.to(device)
    y_tr_d = y_tr.long().to(device)
    x_dv_d = x_dv.to(device)
    y_dv_d = y_dv.long().to(device)
    N = len(x_tr_d)

    step_losses = []
    ep_train_losses = []
    ep_val_losses = []
    ep_val_f1s = []
    best_f1 = -1.0
    best_ep = 0
    best_state = None
    no_imp = 0
    global_step = 0
    win_sum, win_cnt = 0.0, 0
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + seed * 1009)

    for ep in range(1, max_ep + 1):
        model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        ep_loss_sum, ep_batches = 0.0, 0
        for st in range(0, N, bsz):
            idx = perm[st:st + bsz]
            opt.zero_grad()
            logits = model(x_tr_d[idx])
            loss = crit(logits, y_tr_d[idx])
            loss.backward()
            opt.step()
            lv = float(loss.item())
            ep_loss_sum += lv
            ep_batches += 1
            win_sum += lv
            win_cnt += 1
            global_step += 1
            if global_step % log_every == 0:
                step_losses.append({"step": global_step, "epoch": ep, "loss": float(win_sum / win_cnt)})
                win_sum, win_cnt = 0.0, 0
        ep_train_losses.append(float(ep_loss_sum / max(1, ep_batches)))

        # Validation loss & seqeval F1
        model.eval()
        with torch.no_grad():
            vl_sum, vl_n = 0.0, 0
            preds = []
            for st in range(0, len(x_dv_d), ebsz):
                lg = model(x_dv_d[st:st + ebsz])
                vl = crit(lg, y_dv_d[st:st + ebsz])
                vl_sum += float(vl.item()) * len(lg)
                vl_n += len(lg)
                preds.append(lg.argmax(-1).cpu())
            val_loss = float(vl_sum / max(1, vl_n))
            pred_all = torch.cat(preds)
            yt, yp = _decode_conll_seqs(pred_all, y_dv, dv_offsets, label_names)
            val_f1 = float(seqeval_f1(yt, yp))

        ep_val_losses.append(val_loss)
        ep_val_f1s.append(val_f1)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if (not full_epochs) and no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    history = {
        "seed": seed, "best_epoch": best_ep, "best_dev_f1": best_f1,
        "epochs_run": len(ep_train_losses), "full_epochs_forced": bool(full_epochs),
        "train_loss_every_50_steps": step_losses,
        "train_loss_per_epoch": ep_train_losses,
        "val_loss_per_epoch": ep_val_losses,
        "val_f1_per_epoch": ep_val_f1s,
    }
    return model, history


@torch.no_grad()
def _predict_logits(model, x_cpu, device, ebsz=4096):
    out = []
    for st in range(0, len(x_cpu), ebsz):
        out.append(model(x_cpu[st:st + ebsz].to(device)).cpu())
    return torch.cat(out, dim=0)


def _paired_bootstrap_conll(pred_c_list, pred_b_list, gold_ids, sent_offsets, label_names, n_boot, seed):
    """Paired sentence bootstrap 95% CI on mean-over-seeds CoNLL seqeval F1 difference (cond - base)."""
    n_sents = len(sent_offsets) - 1
    # Pre-decode per-sentence gold/pred tag lists for each seed
    g_seqs = [[label_names[int(x)] for x in gold_ids[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_sents)]
    c_seqs = [[[label_names[int(x)] for x in p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_sents)] for p in pred_c_list]
    b_seqs = [[[label_names[int(x)] for x in p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_sents)] for p in pred_b_list]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    n_seeds = len(pred_c_list)
    for b in range(n_boot):
        idx = rng.integers(0, n_sents, size=n_sents)
        gt = [g_seqs[i] for i in idx]
        fc = np.mean([seqeval_f1(gt, [c_seqs[s][i] for i in idx]) for s in range(n_seeds)])
        fb = np.mean([seqeval_f1(gt, [b_seqs[s][i] for i in idx]) for s in range(n_seeds)])
        diffs[b] = fc - fb
    return {
        "diff_mean": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def _paired_bootstrap_nrb(g_t, pc_list, pb_list, n_boot, seed):
    """Paired sentence (each sentence = 1 annotated entity) bootstrap 95% CI on Macro-F1 & Acc diff."""
    n = len(g_t)
    rng = np.random.default_rng(seed)
    f1_diffs = np.empty(n_boot, dtype=np.float64)
    acc_diffs = np.empty(n_boot, dtype=np.float64)
    n_seeds = len(pc_list)

    def _mf1(g, p):
        s = 0.0
        for c in (1, 2, 3):
            tp = ((g == c) & (p == c)).sum()
            fp = ((g != c) & (p == c)).sum()
            fn = ((g == c) & (p != c)).sum()
            s += 2.0 * tp / max(1, 2 * tp + fp + fn)
        return s / 3.0

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        gb = g_t[idx]
        f1_c = np.mean([_mf1(gb, pc[idx]) for pc in pc_list])
        f1_b = np.mean([_mf1(gb, pb[idx]) for pb in pb_list])
        ac_c = np.mean([(gb == pc[idx]).mean() for pc in pc_list])
        ac_b = np.mean([(gb == pb[idx]).mean() for pb in pb_list])
        f1_diffs[b] = f1_c - f1_b
        acc_diffs[b] = ac_c - ac_b
    return {
        "macro_f1_diff": float(f1_diffs.mean()),
        "macro_f1_ci": [float(np.percentile(f1_diffs, 2.5)), float(np.percentile(f1_diffs, 97.5))],
        "acc_diff": float(acc_diffs.mean()),
        "acc_ci": [float(np.percentile(acc_diffs, 2.5)), float(np.percentile(acc_diffs, 97.5))],
    }


def run_module5_ner_eval(split_dir, report_dir, cfg):
    """Select ridge lambda on dev, train 11 conditions x 3 seeds, evaluate CoNLL/NRB/WTS + bootstrap CIs."""
    t0 = time.monotonic()
    split_dir = Path(split_dir)
    report_dir = Path(report_dir)
    device = cfg.runtime.device
    ebsz = int(cfg.ner.eval_batch_tokens)
    seeds = [int(s) for s in cfg.ner.seeds]
    n_boot = int(cfg.profiles.bootstrap_resamples)

    idx_obj = torch.load(split_dir / "module4_index.pt", map_location="cpu", weights_only=False)
    label_names = list(idx_obj["label_names"])
    ridge_grid = [float(x) for x in idx_obj["ridge_grid"]]

    # Load all splits into CPU RAM (~8 GB total, 87 GB available!)
    splits = {}
    for sp in ("conll_train", "conll_dev", "conll_test", "nrb", "wts"):
        fp = split_dir / f"{sp}.pt"
        if fp.exists():
            splits[sp] = torch.load(fp, map_location="cpu", weights_only=False)

    # 1. Select best ridge lambda on conll_dev using (1.0, 0.0) seed 0
    ridge_selection = {}
    best_lam_idx, best_lam_f1 = 0, -1.0
    for li, lam in enumerate(ridge_grid):
        x_tr = build_condition_features(splits["conll_train"], "near_1.0", li)
        x_dv = build_condition_features(splits["conll_dev"], "near_1.0", li)
        _, hist = _train_one_tagger(
            x_tr, splits["conll_train"]["labels"], x_dv, splits["conll_dev"]["labels"],
            splits["conll_dev"]["sent_offsets"], label_names, cfg, seed=seeds[0], full_epochs=False,
        )
        r2_dv = splits["conll_dev"]["meta"]["fisher_r2"][str(lam)]
        ridge_selection[str(lam)] = {
            "dev_f1_near1": hist["best_dev_f1"],
            "dev_fisher_r2_change_N_median": r2_dv["change_N_median"],
            "dev_fisher_r2_total_N_median": r2_dv["total_N_median"],
        }
        if hist["best_dev_f1"] > best_lam_f1:
            best_lam_f1 = hist["best_dev_f1"]
            best_lam_idx = li
    chosen_lam = ridge_grid[best_lam_idx]
    print(f"[MOD5] Selected ridge lambda={chosen_lam} (dev F1={best_lam_f1:.4f}) from {ridge_grid}", flush=True)

    # 2. Train & evaluate all 11 conditions x 3 seeds
    cond_results = {}
    loss_histories = {}
    preds_cache = {}  # cond -> dict(conll_test=[pred_s0..], nrb_uncon=[...], nrb_con3=[...], wts_uncon=[...], wts_con3=[...])
    gold_nrb_t, gold_wts_t = None, None

    for cname, clabel in CONDITIONS:
        tc = time.monotonic()
        x_tr = build_condition_features(splits["conll_train"], cname, best_lam_idx)
        x_dv = build_condition_features(splits["conll_dev"], cname, best_lam_idx)
        x_te = build_condition_features(splits["conll_test"], cname, best_lam_idx)
        x_nrb = build_condition_features(splits["nrb"], cname, best_lam_idx) if "nrb" in splits else None
        x_wts = build_condition_features(splits["wts"], cname, best_lam_idx) if "wts" in splits else None

        seed_hists = []
        dev_f1s, test_f1s = [], []
        nrb_u_f1, nrb_u_acc, nrb_c_f1, nrb_c_acc = [], [], [], []
        wts_u_f1, wts_u_acc, wts_c_f1, wts_c_acc = [], [], [], []
        pc = {"conll_test": [], "nrb_uncon": [], "nrb_con3": [], "wts_uncon": [], "wts_con3": []}

        for s in seeds:
            model, hist = _train_one_tagger(
                x_tr, splits["conll_train"]["labels"], x_dv, splits["conll_dev"]["labels"],
                splits["conll_dev"]["sent_offsets"], label_names, cfg, seed=s,
                full_epochs=(cname in FULL_EPOCH_CONDITIONS),
            )
            seed_hists.append(hist)
            dev_f1s.append(hist["best_dev_f1"])

            # CoNLL test
            lg_te = _predict_logits(model, x_te, device, ebsz)
            pr_te = lg_te.argmax(-1)
            pc["conll_test"].append(pr_te)
            yt, yp = _decode_conll_seqs(pr_te, splits["conll_test"]["labels"], splits["conll_test"]["sent_offsets"], label_names)
            test_f1s.append(float(seqeval_f1(yt, yp)))

            # NRB
            if x_nrb is not None:
                lg_n = _predict_logits(model, x_nrb, device, ebsz)
                ev_n = _eval_nrb_wts(lg_n, splits["nrb"]["labels"], label_names)
                gold_nrb_t = ev_n["gold_types"]
                pc["nrb_uncon"].append(ev_n["pred_uncon"])
                pc["nrb_con3"].append(ev_n["pred_con3"])
                nrb_u_f1.append(ev_n["unconstrained"]["macro_f1"])
                nrb_u_acc.append(ev_n["unconstrained"]["accuracy"])
                nrb_c_f1.append(ev_n["constrained_3way"]["macro_f1"])
                nrb_c_acc.append(ev_n["constrained_3way"]["accuracy"])

            # WTS
            if x_wts is not None:
                lg_w = _predict_logits(model, x_wts, device, ebsz)
                ev_w = _eval_nrb_wts(lg_w, splits["wts"]["labels"], label_names)
                gold_wts_t = ev_w["gold_types"]
                pc["wts_uncon"].append(ev_w["pred_uncon"])
                pc["wts_con3"].append(ev_w["pred_con3"])
                wts_u_f1.append(ev_w["unconstrained"]["macro_f1"])
                wts_u_acc.append(ev_w["unconstrained"]["accuracy"])
                wts_c_f1.append(ev_w["constrained_3way"]["macro_f1"])
                wts_c_acc.append(ev_w["constrained_3way"]["accuracy"])

        loss_histories[cname] = seed_hists
        preds_cache[cname] = pc
        cond_results[cname] = {
            "label": clabel,
            "conll_dev_f1_mean": float(np.mean(dev_f1s)), "conll_dev_f1_std": float(np.std(dev_f1s)),
            "conll_test_f1_mean": float(np.mean(test_f1s)), "conll_test_f1_std": float(np.std(test_f1s)),
            "conll_test_f1_seeds": test_f1s,
            "nrb_macro_f1_mean": float(np.mean(nrb_u_f1)) if nrb_u_f1 else float("nan"),
            "nrb_macro_f1_std": float(np.std(nrb_u_f1)) if nrb_u_f1 else float("nan"),
            "nrb_acc_mean": float(np.mean(nrb_u_acc)) if nrb_u_acc else float("nan"),
            "nrb_con3_f1_mean": float(np.mean(nrb_c_f1)) if nrb_c_f1 else float("nan"),
            "wts_macro_f1_mean": float(np.mean(wts_u_f1)) if wts_u_f1 else float("nan"),
            "wts_macro_f1_std": float(np.std(wts_u_f1)) if wts_u_f1 else float("nan"),
            "wts_acc_mean": float(np.mean(wts_u_acc)) if wts_u_acc else float("nan"),
            "wts_con3_f1_mean": float(np.mean(wts_c_f1)) if wts_c_f1 else float("nan"),
            "best_epochs": [h["best_epoch"] for h in seed_hists],
            "final_train_loss_mean": float(np.mean([h["train_loss_per_epoch"][-1] for h in seed_hists])),
            "best_val_loss_mean": float(np.mean([min(h["val_loss_per_epoch"]) for h in seed_hists])),
        }
        print(
            f"[MOD5:{cname}] CoNLL={cond_results[cname]['conll_test_f1_mean']:.4f} "
            f"NRB={cond_results[cname]['nrb_macro_f1_mean']:.4f} "
            f"WTS={cond_results[cname]['wts_macro_f1_mean']:.4f} ({time.monotonic() - tc:.1f}s)",
            flush=True,
        )

    # 3. Paired sentence bootstrap 95% CIs vs baseline_t
    paired_vs_base = {}
    base_p = preds_cache["baseline_t"]
    for cname, _ in CONDITIONS:
        if cname == "baseline_t":
            continue
        pc = preds_cache[cname]
        entry = {
            "conll_test": _paired_bootstrap_conll(
                pc["conll_test"], base_p["conll_test"],
                splits["conll_test"]["labels"], splits["conll_test"]["sent_offsets"],
                label_names, n_boot=min(n_boot, 400), seed=int(cfg.seed) + 501,
            ),
        }
        if gold_nrb_t is not None:
            entry["nrb"] = _paired_bootstrap_nrb(gold_nrb_t, pc["nrb_uncon"], base_p["nrb_uncon"], n_boot=n_boot, seed=int(cfg.seed) + 502)
            entry["nrb_con3"] = _paired_bootstrap_nrb(gold_nrb_t, pc["nrb_con3"], base_p["nrb_con3"], n_boot=n_boot, seed=int(cfg.seed) + 503)
        if gold_wts_t is not None:
            entry["wts"] = _paired_bootstrap_nrb(gold_wts_t, pc["wts_uncon"], base_p["wts_uncon"], n_boot=n_boot, seed=int(cfg.seed) + 504)
            entry["wts_con3"] = _paired_bootstrap_nrb(gold_wts_t, pc["wts_con3"], base_p["wts_con3"], n_boot=n_boot, seed=int(cfg.seed) + 505)
        paired_vs_base[cname] = entry

    # Save full loss histories separately so module5_ner.json stays compact & readable
    hist_path = report_dir / "module5_loss_histories.json"
    atomic_json_save(loss_histories, hist_path)

    # Collect Fisher R^2 summary across all splits for chosen lambda
    r2_chosen = {sp: splits[sp]["meta"]["fisher_r2"][str(chosen_lam)] for sp in splits}

    summary = {
        "chosen_ridge_lambda": chosen_lam,
        "ridge_selection_dev": ridge_selection,
        "fisher_r2_chosen_lambda": r2_chosen,
        "solver": idx_obj["summary"]["solver"],
        "seeds": seeds,
        "conditions": cond_results,
        "paired_bootstrap_vs_baseline": paired_vs_base,
        "loss_histories_path": str(hist_path),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    return summary, loss_histories
