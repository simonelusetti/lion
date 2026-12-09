"""Module 2 — CoarseWSD-20 bidirectional profiles across senses (balanced sampling + checkpointing)."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.bidirectional_profiles.common import (
    atomic_torch_save,
    bert_full_vocab_logits,
    fisher_norm,
    kl_div_vec,
    linearized_cat_shares,
    probs_to_centered_logp_vec,
    support_probs_and_logp_vec,
    tokenize_words_windowed,
)
from experiments.bidirectional_profiles.mod1_swords import _run_batched_support


def sample_coarsewsd_instances(tokenizer, cand_mask, cfg, per_sense_cap=None):
    """Load all 20 CoarseWSD-20 words, keep single-WP targets (L<=128), balanced over senses."""
    assets = Path(cfg.paths.assets_dir) / "data/CoarseWSD-20"
    max_len = int(cfg.encoder.max_length)
    cap = int(per_sense_cap or cfg.profiles.wsd_per_sense_target)
    cand_mask_cpu = cand_mask.detach().cpu().numpy()
    rng = random.Random(int(cfg.seed) + 202)

    all_items = []
    word_meta = {}
    skip_stats = Counter()

    for folder in sorted(assets.iterdir()):
        if not folder.is_dir():
            continue
        word = folder.name
        cmap = json.loads((folder / "classes_map.txt").read_text())
        by_sense = defaultdict(list)
        seen_text = set()

        for split in ("train", "test"):
            lines = (folder / f"{split}.data.txt").read_text().splitlines()
            golds = (folder / f"{split}.gold.txt").read_text().splitlines()
            for row_i, (line, g) in enumerate(zip(lines, golds)):
                pos_s, text = line.split("\t", 1)
                twi = int(pos_s)
                if text in seen_text:
                    skip_stats["dup_text"] += 1
                    continue
                seen_text.add(text)
                words = text.split()
                if twi < 0 or twi >= len(words):
                    skip_stats["bad_pos"] += 1
                    continue
                tok_pack = tokenize_words_windowed(tokenizer, words, twi, max_length=max_len)
                if tok_pack is None:
                    skip_stats["window_fail"] += 1
                    continue
                new_twi = tok_pack["target_wi"]
                if len(tok_pack["word_pieces"][new_twi]) != 1:
                    skip_stats["target_multi_wp"] += 1
                    continue
                fwp = tok_pack["word_pieces"][new_twi][0]
                tid = int(tok_pack["ids"][fwp])
                if not bool(cand_mask_cpu[tid]):
                    skip_stats["target_special"] += 1
                    continue
                sense = int(g)
                by_sense[sense].append({
                    "inst_id": f"{word}/{split}/{row_i}",
                    "word": word,
                    "surface": tok_pack["words"][new_twi],
                    "sense": sense,
                    "split": split,
                    "words": tok_pack["words"],
                    "ids": tok_pack["ids"],
                    "word_pieces": tok_pack["word_pieces"],
                    "target_wi": new_twi,
                    "target_wp": fwp,
                    "tok_id": tid,
                })

        # Balanced sampling across senses up to cap (take all if a sense has < cap)
        picked_counts = {}
        for s_id, pool in sorted(by_sense.items()):
            rng.shuffle(pool)
            chosen = pool[:cap]
            picked_counts[str(s_id)] = len(chosen)
            all_items.extend(chosen)
        word_meta[word] = {
            "n_senses": len(cmap),
            "classes": cmap,
            "available_per_sense": {str(k): len(v) for k, v in sorted(by_sense.items())},
            "sampled_per_sense": picked_counts,
        }

    rng.shuffle(all_items)
    return all_items, {"per_sense_cap": cap, "total_sampled": len(all_items), "skip_stats": dict(skip_stats), "words": word_meta}


@torch.no_grad()
def compute_one_wsd_instance(inst, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, batch_size, device):
    """Compute R_w(vis), E_w(vis), E_w(msk) for one CoarseWSD-20 instance."""
    base = torch.tensor(inst["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = inst["target_wi"]
    fwp = inst["target_wp"]
    W = len(inst["words"])
    wps = inst["word_pieces"]
    M = head_s["E_S_f16"].shape[0]
    D_B = B_dev.shape[1]
    L_lags = len(lags)
    w_tid = int(inst["tok_id"])
    w_slot = int(vocab_to_s[w_tid].item())

    emit_slots, recv_slots = [], []
    in_bounds, skip_multi = 0, 0
    for l_i, d in enumerate(lags):
        pos = twi + d
        if pos < 0 or pos >= W:
            continue
        in_bounds += 1
        r_wps = wps[pos]
        if not r_wps:
            continue
        r_wp0 = r_wps[0]
        r_slot = int(vocab_to_s[base[r_wp0]].item())
        emit_slots.append((l_i, d, pos, r_wp0, r_wps, r_slot))
        if len(r_wps) == 1:
            recv_slots.append((l_i, d, pos, r_wp0))
        else:
            skip_multi += 1

    U_B = np.zeros((3, L_lags, D_B), dtype=np.float16)
    f_norm = np.full((3, L_lags), np.nan, dtype=np.float32)
    kl_arr = np.full((3, L_lags), np.nan, dtype=np.float32)
    cat_pos = np.full((3, L_lags, 4), np.nan, dtype=np.float32)
    cat_neg = np.full((3, L_lags, 4), np.nan, dtype=np.float32)
    valid = np.zeros((3, L_lags), dtype=bool)
    for l_i, *_ in recv_slots:
        valid[0, l_i] = True
    for l_i, *_ in emit_slots:
        valid[1, l_i] = True
        valid[2, l_i] = True

    # 1. Original visible pass: w + all emitter receivers
    vis_pts = [fwp] + [x[3] for x in emit_slots]
    vis_slots = [w_slot] + [x[5] for x in emit_slots]
    ls_0 = _run_batched_support(bert_mlm, base[None], [0] * len(vis_pts), vis_pts, head_s, batch_size)
    p_0, e_0 = support_probs_and_logp_vec(ls_0, torch.tensor(vis_slots, dtype=torch.long, device=device))
    p_w, e_w = p_0[0], e_0[0]
    ell_all_w_B = (e_w.float() @ B_dev).half().cpu().numpy()

    # 2. Receiver VISIBLE (R_w)
    qmass_recv = []
    if recv_slots:
        n_rc = len(recv_slots)
        prop_r = base[None].expand(n_rc, L).clone()
        jwps = torch.tensor([x[3] for x in recv_slots], dtype=torch.long, device=device)
        prop_r[torch.arange(n_rc, device=device), jwps] = mask_id
        lj = bert_full_vocab_logits(bert_mlm, prop_r, torch.ones(n_rc, L, dtype=torch.bool, device=device),
                                    torch.arange(n_rc, device=device), jwps)
        qj = lj.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)
        rc_rows, rc_slices, rc_weights = [], [], []
        cur = 0
        for ri, (l_i, _, _, j_wp) in enumerate(recv_slots):
            orig_j = int(base[j_wp].item())
            cj = qj[ri].topk(K).indices.tolist()
            if orig_j not in cj:
                cj.append(orig_j)
            ct = torch.tensor(cj, dtype=torch.long, device=device)
            wt = qj[ri, ct] / qj[ri, ct].sum().clamp_min(1e-30)
            qmass_recv.append(float(qj[ri, ct].sum().item()))
            rr = base[None].expand(len(cj), L).clone()
            rr[:, j_wp] = ct
            rc_rows.append(rr)
            rc_slices.append((l_i, cur, cur + len(cj)))
            rc_weights.append(wt)
            cur += len(cj)
        all_rc = torch.cat(rc_rows, dim=0)
        ls_rc = _run_batched_support(bert_mlm, all_rc, list(range(cur)), [fwp] * cur, head_s, batch_size)
        p_rc, _ = support_probs_and_logp_vec(ls_rc, torch.full((cur,), w_slot, dtype=torch.long, device=device))
        cats_w = cat_clf.categories_for_word(inst["surface"])
        for (l_i, a, b), wt in zip(rc_slices, rc_weights):
            pm = (wt[:, None] * p_rc[a:b]).sum(dim=0)
            em = probs_to_centered_logp_vec(pm[None], torch.tensor([w_slot], device=device))[0]
            U_rc = e_w - em
            U_B[0, l_i] = (U_rc.float() @ B_dev).half().cpu().numpy()
            f_norm[0, l_i] = float(fisher_norm(U_rc, p_w).item())
            kl_arr[0, l_i] = float(kl_div_vec(p_w[None], pm[None], torch.tensor([w_slot], device=device))[0].item())
            cp, cn = linearized_cat_shares(U_rc, p_w, cats_w)
            cat_pos[0, l_i] = cp; cat_neg[0, l_i] = cn

    # 3. Emitter VISIBLE (E_w vis)
    qmass_ev = float("nan")
    if emit_slots:
        m_w = base.clone(); m_w[fwp] = mask_id
        lw = bert_full_vocab_logits(bert_mlm, m_w[None], torch.ones(1, L, dtype=torch.bool, device=device),
                                    torch.tensor([0], device=device), torch.tensor([fwp], device=device))[0]
        qw = lw.masked_fill(~cand_mask, -torch.inf).double().softmax(-1)
        cw = qw.topk(K).indices.tolist()
        if w_tid not in cw:
            cw.append(w_tid)
        cw_t = torch.tensor(cw, dtype=torch.long, device=device)
        wt_w = qw[cw_t] / qw[cw_t].sum().clamp_min(1e-30)
        qmass_ev = float(qw[cw_t].sum().item())

        rows_ev = base[None].expand(len(cw), L).clone()
        rows_ev[:, fwp] = cw_t
        pb, pt = [], []
        n_em = len(emit_slots)
        for ri in range(len(cw)):
            for _, _, _, r_wp0, _, _ in emit_slots:
                pb.append(ri); pt.append(r_wp0)
        ls_ev = _run_batched_support(bert_mlm, rows_ev, pb, pt, head_s, batch_size)
        fslots_ev = torch.tensor([x[5] for x in emit_slots] * len(cw), dtype=torch.long, device=device)
        p_ev, _ = support_probs_and_logp_vec(ls_ev, fslots_ev)
        p_ev = p_ev.view(len(cw), n_em, M)
        p_marg = (wt_w[:, None, None] * p_ev).sum(dim=0)
        e_marg = probs_to_centered_logp_vec(p_marg, torch.tensor([x[5] for x in emit_slots], dtype=torch.long, device=device))
        for ei, (l_i, _, r_wi, _, _, r_slot) in enumerate(emit_slots):
            pr, er = p_0[1 + ei], e_0[1 + ei]
            U_ev = er - e_marg[ei]
            U_B[1, l_i] = (U_ev.float() @ B_dev).half().cpu().numpy()
            f_norm[1, l_i] = float(fisher_norm(U_ev, pr).item())
            kl_arr[1, l_i] = float(kl_div_vec(pr[None], p_marg[ei][None], torch.tensor([r_slot], device=device))[0].item())
            cats_r = cat_clf.categories_for_word(inst["words"][r_wi])
            cp, cn = linearized_cat_shares(U_ev, pr, cats_r)
            cat_pos[1, l_i] = cp; cat_neg[1, l_i] = cn

    # 4. Emitter MASKED (E_w msk; dual-masked q(x_w | w masked, r masked))
    qmass_em = []
    if emit_slots:
        n_em = len(emit_slots)
        # First: original masked-receiver rows (r masked, w present) + dual-masked proposal rows (both w & r masked)
        orig_rm = base[None].expand(n_em, L).clone()
        prop_m = base[None].expand(n_em, L).clone()
        pt_rm = []
        for ei, (_, _, _, r_wp0, r_wps, _) in enumerate(emit_slots):
            for rp in r_wps:
                orig_rm[ei, rp] = mask_id
                prop_m[ei, rp] = mask_id
            prop_m[ei, fwp] = mask_id
            pt_rm.append(r_wp0)

        ls_rm = _run_batched_support(bert_mlm, orig_rm, list(range(n_em)), pt_rm, head_s, batch_size)
        p_rm, e_rm = support_probs_and_logp_vec(ls_rm, torch.full((n_em,), -1, dtype=torch.long, device=device))

        lw_m = bert_full_vocab_logits(
            bert_mlm, prop_m, torch.ones(n_em, L, dtype=torch.bool, device=device),
            torch.arange(n_em, device=device), torch.full((n_em,), fwp, dtype=torch.long, device=device),
        )
        qw_m = lw_m.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

        filled_rows, pb_m, pt_m, em_slices, em_weights = [], [], [], [], []
        cur = 0
        for ei, (l_i, _, r_wi, r_wp0, _, _) in enumerate(emit_slots):
            c_m = qw_m[ei].topk(K).indices.tolist()
            if w_tid not in c_m:
                c_m.append(w_tid)
            ct = torch.tensor(c_m, dtype=torch.long, device=device)
            wt = qw_m[ei, ct] / qw_m[ei, ct].sum().clamp_min(1e-30)
            qmass_em.append(float(qw_m[ei, ct].sum().item()))
            rm = prop_m[ei][None].expand(len(c_m), L).clone()
            rm[:, fwp] = ct
            filled_rows.append(rm)
            for k_i in range(len(c_m)):
                pb_m.append(cur + k_i); pt_m.append(r_wp0)
            em_slices.append((ei, l_i, r_wi, cur, cur + len(c_m)))
            em_weights.append(wt)
            cur += len(c_m)

        all_em = torch.cat(filled_rows, dim=0)
        ls_em = _run_batched_support(bert_mlm, all_em, pb_m, pt_m, head_s, batch_size)
        p_em, _ = support_probs_and_logp_vec(ls_em, torch.full((cur,), -1, dtype=torch.long, device=device))
        for (ei, l_i, r_wi, a, b), wt in zip(em_slices, em_weights):
            pm = (wt[:, None] * p_em[a:b]).sum(dim=0)
            em = probs_to_centered_logp_vec(pm[None], torch.tensor([-1], device=device))[0]
            pr, er = p_rm[ei], e_rm[ei]
            U_em = er - em
            U_B[2, l_i] = (U_em.float() @ B_dev).half().cpu().numpy()
            f_norm[2, l_i] = float(fisher_norm(U_em, pr).item())
            kl_arr[2, l_i] = float(kl_div_vec(pr[None], pm[None], torch.tensor([-1], device=device))[0].item())
            cats_r = cat_clf.categories_for_word(inst["words"][r_wi])
            cp, cn = linearized_cat_shares(U_em, pr, cats_r)
            cat_pos[2, l_i] = cp; cat_neg[2, l_i] = cn

    return {
        "U_B": U_B, "ell_all_w_B": ell_all_w_B, "valid": valid,
        "fisher_norm": f_norm, "kl": kl_arr, "cat_pos": cat_pos, "cat_neg": cat_neg,
        "in_bounds": in_bounds, "skip_multi_recv": skip_multi,
        "qmass_recv": float(np.mean(qmass_recv)) if qmass_recv else float("nan"),
        "qmass_ev": qmass_ev,
        "qmass_em": float(np.mean(qmass_em)) if qmass_em else float("nan"),
    }


def run_module2_coarsewsd(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, cat_clf, budget, forge_dir, cfg):
    """Run Module 2 with 1% pilot budget adjustment and periodic resumable checkpoints."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    lags = list(cfg.profiles.lags)
    L_lags = len(lags)
    D_B = B_dev.shape[1]
    K = int(cfg.profiles.k_wsd)
    min_k = int(cfg.profiles.min_k)
    bsz = int(cfg.runtime.batch_size)
    mask_id = tokenizer.mask_token_id
    ckpt_path = Path(forge_dir) / "checkpoints" / "mod2_wsd_ckpt.pt"
    out_path = Path(forge_dir) / "module2_coarsewsd.pt"

    if out_path.exists():
        print(f"[MOD2] Found completed artefact at {out_path}; reusing.", flush=True)
        art = torch.load(out_path, map_location="cpu", weights_only=False)
        return art["summary"], out_path

    # Build initial pool at target per-sense cap
    items, sample_info = sample_coarsewsd_instances(tokenizer, cand_mask, cfg, per_sense_cap=int(cfg.profiles.wsd_per_sense_target))

    # Resume or run 1% pilot
    done_n = 0
    pilot_info = None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        K = int(ck["K_used"])
        pilot_info = ck["pilot_info"]
        cap_used = int(ck["per_sense_cap"])
        items, sample_info = sample_coarsewsd_instances(tokenizer, cand_mask, cfg, per_sense_cap=cap_used)
        N = len(items)
        U_B_all = ck["U_B"]
        ell_B_all = ck["ell_all_w_B"]
        valid_all = ck["valid"]
        fnorm_all = ck["fisher_norm"]
        kl_all = ck["kl"]
        cpos_all = ck["cat_pos"]
        cneg_all = ck["cat_neg"]
        done_n = int(ck["done_n"])
        tot_in, tot_sk = int(ck["tot_in"]), int(ck["tot_sk"])
        qm_r, qm_ev, qm_em = list(ck["qm_r"]), list(ck["qm_ev"]), list(ck["qm_em"])
        print(f"[MOD2] Resumed checkpoint: {done_n}/{N} instances (cap={cap_used}, K={K}).", flush=True)
    else:
        n_pilot = max(25, min(60, len(items) // 100))
        tp = time.monotonic()
        pilot_res = []
        for inst in items[:n_pilot]:
            pilot_res.append(compute_one_wsd_instance(
                inst, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, bsz, device,
            ))
        dt_p = time.monotonic() - tp
        sec_per = dt_p / max(1, n_pilot)
        allow = budget.module_allowance(cfg.budget.mod2_hours, reserve_hours=1.5)
        proj = sec_per * len(items)
        cap_used = int(cfg.profiles.wsd_per_sense_target)
        reduction_note = "none"

        if proj > allow:
            scale = allow / proj
            new_cap = max(80, int(cap_used * scale))
            if new_cap < cap_used:
                cap_used = new_cap
                items_new, sample_info_new = sample_coarsewsd_instances(tokenizer, cand_mask, cfg, per_sense_cap=cap_used)
                if sec_per * len(items_new) > allow and K > min_k:
                    K = min_k
                    reduction_note = f"per_sense_cap {cfg.profiles.wsd_per_sense_target}->{cap_used} (N={len(items_new)}), K 64->{K}"
                else:
                    reduction_note = f"per_sense_cap {cfg.profiles.wsd_per_sense_target}->{cap_used} (N={len(items_new)})"
                items, sample_info = items_new, sample_info_new
                pilot_res = []  # item order changed after resampling
        pilot_info = {
            "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_instance": float(sec_per),
            "projected_full_min": float(proj / 60.0), "allowance_min": float(allow / 60.0),
            "per_sense_cap_used": cap_used, "N_target": len(items), "K_used": K, "reduction": reduction_note,
        }
        print(
            f"[MOD2 PILOT] {n_pilot} inst in {dt_p:.1f}s ({sec_per:.2f}s/inst) | proj={proj/60:.1f}m vs allow={allow/60:.1f}m | {reduction_note}",
            flush=True,
        )
        N = len(items)
        U_B_all = torch.zeros(N, 3, L_lags, D_B, dtype=torch.float16)
        ell_B_all = torch.zeros(N, D_B, dtype=torch.float16)
        valid_all = np.zeros((N, 3, L_lags), dtype=bool)
        fnorm_all = np.full((N, 3, L_lags), np.nan, dtype=np.float32)
        kl_all = np.full((N, 3, L_lags), np.nan, dtype=np.float32)
        cpos_all = np.full((N, 3, L_lags, 4), np.nan, dtype=np.float32)
        cneg_all = np.full((N, 3, L_lags, 4), np.nan, dtype=np.float32)
        tot_in, tot_sk = 0, 0
        qm_r, qm_ev, qm_em = [], [], []
        for i_p, r in enumerate(pilot_res):
            U_B_all[i_p] = torch.from_numpy(r["U_B"])
            ell_B_all[i_p] = torch.from_numpy(r["ell_all_w_B"])
            valid_all[i_p] = r["valid"]
            fnorm_all[i_p] = r["fisher_norm"]
            kl_all[i_p] = r["kl"]
            cpos_all[i_p] = r["cat_pos"]
            cneg_all[i_p] = r["cat_neg"]
            tot_in += r["in_bounds"]; tot_sk += r["skip_multi_recv"]
            qm_r.append(r["qmass_recv"]); qm_ev.append(r["qmass_ev"]); qm_em.append(r["qmass_em"])
        done_n = len(pilot_res)

    N = len(items)
    last_ckpt = time.monotonic()
    t_loop = time.monotonic()
    start_done = done_n
    for i in range(done_n, N):
        r = compute_one_wsd_instance(
            items[i], bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, bsz, device,
        )
        U_B_all[i] = torch.from_numpy(r["U_B"])
        ell_B_all[i] = torch.from_numpy(r["ell_all_w_B"])
        valid_all[i] = r["valid"]
        fnorm_all[i] = r["fisher_norm"]
        kl_all[i] = r["kl"]
        cpos_all[i] = r["cat_pos"]
        cneg_all[i] = r["cat_neg"]
        tot_in += r["in_bounds"]; tot_sk += r["skip_multi_recv"]
        qm_r.append(r["qmass_recv"]); qm_ev.append(r["qmass_ev"]); qm_em.append(r["qmass_em"])
        done_n = i + 1

        now = time.monotonic()
        if done_n % 250 == 0 or (now - last_ckpt) >= budget.ckpt_sec:
            el = now - t_loop
            done_this = done_n - start_done
            eta_m = (N - done_n) / max(1e-6, done_this / max(1e-6, el)) / 60.0
            print(f"[MOD2] {done_n}/{N} ({el/60:.1f}m elapsed, ETA {eta_m:.1f}m)", flush=True)
            if (now - last_ckpt) >= budget.ckpt_sec:
                atomic_torch_save({
                    "done_n": done_n, "K_used": K, "per_sense_cap": sample_info["per_sense_cap"],
                    "pilot_info": pilot_info, "U_B": U_B_all, "ell_all_w_B": ell_B_all,
                    "valid": valid_all, "fisher_norm": fnorm_all, "kl": kl_all,
                    "cat_pos": cpos_all, "cat_neg": cneg_all, "tot_in": tot_in, "tot_sk": tot_sk,
                    "qm_r": qm_r, "qm_ev": qm_ev, "qm_em": qm_em,
                }, ckpt_path)
                last_ckpt = now

    meta_rows = [{"inst_id": x["inst_id"], "word": x["word"], "sense": x["sense"], "split": x["split"]} for x in items]
    summary = {
        "n_instances_completed": N,
        "K_used": K,
        "lags": lags,
        "sample_info": sample_info,
        "pilot_info": pilot_info,
        "recv_multi_wp_skip_frac": float(tot_sk / max(1, tot_in)),
        "qmass_recv_mean": float(np.nanmean(qm_r)),
        "qmass_emit_vis_mean": float(np.nanmean(qm_ev)),
        "qmass_emit_msk_mean": float(np.nanmean(qm_em)),
        "elapsed_seconds": float(time.monotonic() - t0),
        "artefact_path": str(out_path),
    }
    atomic_torch_save({
        "summary": summary, "lags": lags, "meta": meta_rows,
        "U_B": U_B_all, "ell_all_w_B": ell_B_all, "valid": valid_all,
        "fisher_norm": fnorm_all, "kl": kl_all, "cat_pos": cpos_all, "cat_neg": cneg_all,
    }, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return summary, out_path
