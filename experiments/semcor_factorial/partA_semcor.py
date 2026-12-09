"""Part A — SemCor 2x2 factorial quadruplet builder, bidirectional profile extractor, and exact p-bar similarities."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import time

import numpy as np
import torch

from library.marginal import (
    atomic_torch_save,
    bert_full_vocab_logits,
    euclid_cos,
    fisher_cos,
    probs_to_centered_logp_vec,
    run_batched_support,
    support_probs_and_logp_vec,
)

MODE_NAMES = ("recv_vis", "emit_vis", "emit_msk")
CELL_NAMES = ("SL", "PS", "SYN", "CL")  # (F=1,S=1), (F=1,S=0), (F=0,S=1), (F=0,S=0)


def build_semcor_quadruplets(tokenizer, cand_mask, nltk_dir, cfg):
    """Build ~3,000 SemCor 4-cell quadruplets (anchor + SL/PS/SYN/CL) spread across lemmas."""
    import nltk
    from nltk.corpus import semcor, wordnet as wn

    npath = str(nltk_dir)
    if npath not in nltk.data.path:
        nltk.data.path.insert(0, npath)
    wn.ensure_loaded()
    semcor.ensure_loaded()

    pcfg = cfg.partA
    min_w, max_w = int(pcfg.min_words), int(pcfg.max_words)
    max_len = int(cfg.encoder.max_length)
    target_quads = int(pcfg.target_quadruplets)
    cand_mask_cpu = cand_mask.detach().cpu().numpy()
    rng = random.Random(int(cfg.seed) + 101)

    sentences = []  # list of dicts
    occurrences = []  # list of dicts
    skip = Counter()

    for fid in semcor.fileids():
        # fid e.g. 'brown1/tagfiles/br-a01.xml' -> stem 'br-a01', genre 'a'
        stem = Path(fid).stem
        genre = stem.split("-")[1][0] if "-" in stem and len(stem.split("-")[1]) > 0 else "unk"
        for sent in semcor.tagged_sents(fid, tag="sem"):
            words, ann, lem_by_wi = [], [], {}
            for part in sent:
                leaves = part.leaves() if isinstance(part, nltk.Tree) else list(part)
                st = len(words)
                words.extend(leaves)
                if isinstance(part, nltk.Tree) and hasattr(part.label(), "synset"):
                    lbl = part.label()
                    syn = lbl.synset()
                    pos = "a" if syn.pos() == "s" else syn.pos()
                    lem = lbl.name().lower()
                    for k_off in range(len(leaves)):
                        lem_by_wi[st + k_off] = lem
                    if len(leaves) == 1 and pos in ("n", "v", "a", "r") and leaves[0].isalpha():
                        ann.append((st, lem, syn.name(), pos, leaves[0]))
            W = len(words)
            if W < min_w or W > max_w:
                skip["sent_len"] += 1
                continue
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
            if len(ids) > max_len:
                skip["max_wp"] += 1
                continue
            wids = enc.word_ids()
            wps = [[] for _ in range(W)]
            for p, wi in enumerate(wids):
                if wi is not None:
                    wps[wi].append(p)

            sid = len(sentences)
            sentences.append({
                "sent_id": sid, "file_id": stem, "genre": genre,
                "words": words, "ids": ids, "word_pieces": wps, "lem_by_wi": lem_by_wi,
            })
            for wi, lem, syn, pos, surf in ann:
                if len(wps[wi]) != 1:
                    skip["target_multi_wp"] += 1
                    continue
                wp = wps[wi][0]
                tid = int(ids[wp])
                if not bool(cand_mask_cpu[tid]):
                    skip["target_special"] += 1
                    continue
                n_left = sum(1 for d in range(1, 7) if wi - d >= 0 and len(wps[wi - d]) == 1)
                n_right = sum(1 for d in range(1, 7) if wi + d < W and len(wps[wi + d]) == 1)
                occurrences.append({
                    "raw_occ_id": len(occurrences), "sent_id": sid, "sent_len": W,
                    "target_wi": wi, "target_wp": wp, "tok_id": tid,
                    "lemma": lem, "synset": syn, "pos": pos, "surface": surf,
                    "file_id": stem, "genre": genre,
                    "n_avail_left": n_left, "n_avail_right": n_right,
                })

    # Index occurrences by (lemma, synset), lemma, synset, pos
    by_lem_syn = defaultdict(list)
    by_lem = defaultdict(list)
    by_syn = defaultdict(list)
    by_pos = defaultdict(list)
    for i, o in enumerate(occurrences):
        by_lem_syn[(o["lemma"], o["synset"])].append(i)
        by_lem[o["lemma"]].append(i)
        by_syn[o["synset"]].append(i)
        by_pos[o["pos"]].append(i)

    # Identify eligible anchors (have at least 1 valid partner in each of SL, PS, SYN, CL)
    anchors_by_lemma = defaultdict(list)
    for i, o in enumerate(occurrences):
        lem, syn, pos, sid = o["lemma"], o["synset"], o["pos"], o["sent_id"]
        has_sl = any(occurrences[j]["sent_id"] != sid for j in by_lem_syn[(lem, syn)])
        if not has_sl:
            continue
        has_ps = any(occurrences[j]["synset"] != syn and occurrences[j]["sent_id"] != sid for j in by_lem[lem])
        if not has_ps:
            continue
        has_syn = any(occurrences[j]["lemma"] != lem and occurrences[j]["sent_id"] != sid for j in by_syn[syn])
        if not has_syn:
            continue
        anchors_by_lemma[lem].append(i)

    # Round-robin across as many lemmas as possible up to target_quads
    lemmas = sorted(anchors_by_lemma.keys())
    rng.shuffle(lemmas)
    for lem in lemmas:
        rng.shuffle(anchors_by_lemma[lem])
    cursors = Counter()

    def _pick_partner(pool, forbidden_sents, prefer_surface=None):
        cands = [j for j in pool if occurrences[j]["sent_id"] not in forbidden_sents]
        if not cands:
            return None
        if prefer_surface is not None:
            same_s = [j for j in cands if occurrences[j]["surface"] == prefer_surface]
            if same_s:
                return rng.choice(same_s)
        return rng.choice(cands)

    quadruplets = []
    same_surf_counts = Counter()
    while len(quadruplets) < target_quads:
        progressed = False
        for lem in lemmas:
            pool_a = anchors_by_lemma[lem]
            while cursors[lem] < len(pool_a):
                a_idx = pool_a[cursors[lem]]
                cursors[lem] += 1
                ao = occurrences[a_idx]
                syn, pos, surf, s_a = ao["synset"], ao["pos"], ao["surface"], ao["sent_id"]
                used_s = {s_a}

                sl_idx = _pick_partner(by_lem_syn[(lem, syn)], used_s, prefer_surface=surf)
                if sl_idx is None:
                    continue
                used_s.add(occurrences[sl_idx]["sent_id"])

                ps_pool = [j for j in by_lem[lem] if occurrences[j]["synset"] != syn]
                ps_idx = _pick_partner(ps_pool, used_s, prefer_surface=surf)
                if ps_idx is None:
                    continue
                used_s.add(occurrences[ps_idx]["sent_id"])

                syn_pool = [j for j in by_syn[syn] if occurrences[j]["lemma"] != lem]
                syn_idx = _pick_partner(syn_pool, used_s, prefer_surface=None)
                if syn_idx is None:
                    continue
                used_s.add(occurrences[syn_idx]["sent_id"])

                # CL: sample fast from by_pos[pos]
                cl_idx = None
                p_pool = by_pos[pos]
                for _ in range(40):
                    cand = rng.choice(p_pool)
                    co = occurrences[cand]
                    if co["sent_id"] not in used_s and co["lemma"] != lem and co["synset"] != syn:
                        cl_idx = cand
                        break
                if cl_idx is None:
                    continue

                quadruplets.append({
                    "quad_id": len(quadruplets),
                    "anchor": a_idx, "SL": sl_idx, "PS": ps_idx, "SYN": syn_idx, "CL": cl_idx,
                    "lemma": lem, "synset": syn, "pos": pos,
                })
                same_surf_counts["SL_same_surf"] += int(occurrences[sl_idx]["surface"] == surf)
                same_surf_counts["PS_same_surf"] += int(occurrences[ps_idx]["surface"] == surf)
                progressed = True
                break
            if len(quadruplets) >= target_quads:
                break
        if not progressed:
            break

    # Deduplicate unique occurrences referenced by quadruplets
    def _pack_for_quads(q_list):
        used_raw = sorted({q[k] for q in q_list for k in ("anchor", "SL", "PS", "SYN", "CL")})
        raw_to_u = {r: i for i, r in enumerate(used_raw)}
        uniq_occs = []
        for u_i, r_i in enumerate(used_raw):
            o = dict(occurrences[r_i])
            s = sentences[o["sent_id"]]
            o["u_idx"] = u_i
            o["words"] = s["words"]
            o["ids"] = s["ids"]
            o["word_pieces"] = s["word_pieces"]
            o["lemmas_excl_target"] = {v for wi, v in s["lem_by_wi"].items() if wi != o["target_wi"]}
            uniq_occs.append(o)
        remapped_q = [
            {
                "quad_id": qi, "lemma": q["lemma"], "synset": q["synset"], "pos": q["pos"],
                "anchor": raw_to_u[q["anchor"]],
                "SL": raw_to_u[q["SL"]], "PS": raw_to_u[q["PS"]],
                "SYN": raw_to_u[q["SYN"]], "CL": raw_to_u[q["CL"]],
            }
            for qi, q in enumerate(q_list)
        ]
        return remapped_q, uniq_occs

    remapped_q, uniq_occs = _pack_for_quads(quadruplets)
    meta = {
        "n_sentences_scanned": len(sentences),
        "n_eligible_occurrences": len(occurrences),
        "n_eligible_lemmas": len(lemmas),
        "n_quadruplets": len(remapped_q),
        "n_unique_lemmas_in_quads": len({q["lemma"] for q in remapped_q}),
        "n_unique_occurrences": len(uniq_occs),
        "pos_counts": dict(Counter(q["pos"] for q in remapped_q)),
        "SL_same_surface_frac": float(same_surf_counts["SL_same_surf"] / max(1, len(remapped_q))),
        "PS_same_surface_frac": float(same_surf_counts["PS_same_surf"] / max(1, len(remapped_q))),
        "skip_counts": dict(skip),
    }
    return remapped_q, uniq_occs, meta, _pack_for_quads, quadruplets


@torch.no_grad()
def compute_one_semcor_occ(occ, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, lags, K, batch_size, device):
    """Compute R_w(vis), E_w(vis), E_w(msk) + p_all + non-target mean ell for one SemCor occurrence."""
    base = torch.tensor(occ["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = occ["target_wi"]
    fwp = occ["target_wp"]
    W = len(occ["words"])
    wps = occ["word_pieces"]
    M = head_s["E_S_f16"].shape[0]
    L_lags = len(lags)
    w_tid = int(occ["tok_id"])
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

    U_full = np.zeros((3, L_lags, M), dtype=np.float16)
    p_emit_vis = np.zeros((L_lags, M), dtype=np.float16)
    p_emit_msk = np.zeros((L_lags, M), dtype=np.float16)
    valid = np.zeros((3, L_lags), dtype=bool)
    for l_i, *_ in recv_slots:
        valid[0, l_i] = True
    for l_i, *_ in emit_slots:
        valid[1, l_i] = True
        valid[2, l_i] = True

    # 1. Original visible pass at ALL words' first WPs (gives target ell_all, all emitter receivers, AND non-target mean ell!)
    all_wp0 = [wps[wi][0] for wi in range(W) if wps[wi]]
    all_wi = [wi for wi in range(W) if wps[wi]]
    all_slots = [int(vocab_to_s[base[wp]].item()) for wp in all_wp0]
    ls_all = run_batched_support(bert_mlm, base[None], [0] * len(all_wp0), all_wp0, head_s, batch_size)
    p_all_s, e_all_s = support_probs_and_logp_vec(ls_all, torch.tensor(all_slots, dtype=torch.long, device=device))
    wi_to_row = {wi: ri for ri, wi in enumerate(all_wi)}
    t_row = wi_to_row[twi]
    p_w, e_w = p_all_s[t_row], e_all_s[t_row]

    # Target-free non-target visible mean output (projected to B for compact exact balance check)
    other_rows = [ri for ri, wi in enumerate(all_wi) if wi != twi]
    mean_other_e = e_all_s[other_rows].mean(dim=0) if other_rows else torch.zeros(M, dtype=torch.float64, device=device)
    mean_other_B = (mean_other_e.float() @ B_dev).cpu().numpy().astype(np.float32)

    # 2. Receiver VISIBLE (R_w)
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
            rr = base[None].expand(len(cj), L).clone()
            rr[:, j_wp] = ct
            rc_rows.append(rr)
            rc_slices.append((l_i, cur, cur + len(cj)))
            rc_weights.append(wt)
            cur += len(cj)
        all_rc = torch.cat(rc_rows, dim=0)
        ls_rc = run_batched_support(bert_mlm, all_rc, list(range(cur)), [fwp] * cur, head_s, batch_size)
        p_rc, _ = support_probs_and_logp_vec(ls_rc, torch.full((cur,), w_slot, dtype=torch.long, device=device))
        for (l_i, a, b), wt in zip(rc_slices, rc_weights):
            pm = (wt[:, None] * p_rc[a:b]).sum(dim=0)
            em = probs_to_centered_logp_vec(pm[None], torch.tensor([w_slot], device=device))[0]
            U_full[0, l_i] = (e_w - em).half().cpu().numpy()

    # 3. Emitter VISIBLE (E_w vis)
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

        rows_ev = base[None].expand(len(cw), L).clone()
        rows_ev[:, fwp] = cw_t
        pb, pt = [], []
        n_em = len(emit_slots)
        for ri in range(len(cw)):
            for _, _, _, r_wp0, _, _ in emit_slots:
                pb.append(ri); pt.append(r_wp0)
        ls_ev = run_batched_support(bert_mlm, rows_ev, pb, pt, head_s, batch_size)
        fslots_ev = torch.tensor([x[5] for x in emit_slots] * len(cw), dtype=torch.long, device=device)
        p_ev, _ = support_probs_and_logp_vec(ls_ev, fslots_ev)
        p_ev = p_ev.view(len(cw), n_em, M)
        p_marg = (wt_w[:, None, None] * p_ev).sum(dim=0)
        e_marg = probs_to_centered_logp_vec(p_marg, torch.tensor([x[5] for x in emit_slots], dtype=torch.long, device=device))
        for ei, (l_i, _, r_wi, _, _, _) in enumerate(emit_slots):
            r_row = wi_to_row[r_wi]
            p_emit_vis[l_i] = p_all_s[r_row].half().cpu().numpy()
            U_full[1, l_i] = (e_all_s[r_row] - e_marg[ei]).half().cpu().numpy()

    # 4. Emitter MASKED (E_w msk; dual-masked q(x_w | w masked, r masked))
    if emit_slots:
        n_em = len(emit_slots)
        orig_rm = base[None].expand(n_em, L).clone()
        prop_m = base[None].expand(n_em, L).clone()
        pt_rm = []
        for ei, (_, _, _, r_wp0, r_wps, _) in enumerate(emit_slots):
            for rp in r_wps:
                orig_rm[ei, rp] = mask_id
                prop_m[ei, rp] = mask_id
            prop_m[ei, fwp] = mask_id
            pt_rm.append(r_wp0)

        ls_rm = run_batched_support(bert_mlm, orig_rm, list(range(n_em)), pt_rm, head_s, batch_size)
        p_rm, e_rm = support_probs_and_logp_vec(ls_rm, torch.full((n_em,), -1, dtype=torch.long, device=device))

        lw_m = bert_full_vocab_logits(
            bert_mlm, prop_m, torch.ones(n_em, L, dtype=torch.bool, device=device),
            torch.arange(n_em, device=device), torch.full((n_em,), fwp, dtype=torch.long, device=device),
        )
        qw_m = lw_m.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

        filled_rows, pb_m, pt_m, em_slices, em_weights = [], [], [], [], []
        cur = 0
        for ei, (l_i, _, _, r_wp0, _, _) in enumerate(emit_slots):
            c_m = qw_m[ei].topk(K).indices.tolist()
            if w_tid not in c_m:
                c_m.append(w_tid)
            ct = torch.tensor(c_m, dtype=torch.long, device=device)
            wt = qw_m[ei, ct] / qw_m[ei, ct].sum().clamp_min(1e-30)
            rm = prop_m[ei][None].expand(len(c_m), L).clone()
            rm[:, fwp] = ct
            filled_rows.append(rm)
            for k_i in range(len(c_m)):
                pb_m.append(cur + k_i); pt_m.append(r_wp0)
            em_slices.append((ei, l_i, cur, cur + len(c_m)))
            em_weights.append(wt)
            cur += len(c_m)

        all_em = torch.cat(filled_rows, dim=0)
        ls_em = run_batched_support(bert_mlm, all_em, pb_m, pt_m, head_s, batch_size)
        p_em, _ = support_probs_and_logp_vec(ls_em, torch.full((cur,), -1, dtype=torch.long, device=device))
        for (ei, l_i, a, b), wt in zip(em_slices, em_weights):
            pm = (wt[:, None] * p_em[a:b]).sum(dim=0)
            em = probs_to_centered_logp_vec(pm[None], torch.tensor([-1], device=device))[0]
            p_emit_msk[l_i] = p_rm[ei].half().cpu().numpy()
            U_full[2, l_i] = (e_rm[ei] - em).half().cpu().numpy()

    return {
        "U_full": U_full,
        "p_w": p_w.half().cpu().numpy(),
        "e_w": e_w.half().cpu().numpy(),
        "p_emit_vis": p_emit_vis,
        "p_emit_msk": p_emit_msk,
        "valid": valid,
        "mean_other_B": mean_other_B,
        "in_bounds": in_bounds,
        "skip_multi": skip_multi,
    }


@torch.no_grad()
def _compute_all_pair_similarities(quads, uniq_occs, U_mm, ew_mm, pw_mm, pev_mm, pem_mm, valid_arr, mean_other_B, lags, device):
    """Compute exact 6000-dim p-bar weighted cosine (primary) & Euclidean cosine (secondary) for all quadruplets."""
    N_q = len(quads)
    L_lags = len(lags)
    near_i = [i for i, d in enumerate(lags) if abs(d) <= 2]
    far_i = [i for i, d in enumerate(lags) if abs(d) >= 3]

    # Output arrays: [N_q, 4_cells, 3_modes, ...]
    sim_F_lag = np.full((N_q, 4, 3, L_lags), np.nan, dtype=np.float32)
    sim_E_lag = np.full((N_q, 4, 3, L_lags), np.nan, dtype=np.float32)
    sim_F_band = np.full((N_q, 4, 3, 2), np.nan, dtype=np.float32)  # 0=near, 1=far
    sim_E_band = np.full((N_q, 4, 3, 2), np.nan, dtype=np.float32)
    # 3 references at target slot (visible): 0=ell_all, 1=near_removed, 2=far_removed
    sim_F_ref = np.full((N_q, 4, 3), np.nan, dtype=np.float32)
    sim_E_ref = np.full((N_q, 4, 3), np.nan, dtype=np.float32)

    # Pair-level covariates & balance checks: [N_q, 4]
    cov_dlen = np.zeros((N_q, 4), dtype=np.float32)
    cov_dpos = np.zeros((N_q, 4), dtype=np.float32)
    cov_same_genre = np.zeros((N_q, 4), dtype=np.float32)
    cov_same_surf = np.zeros((N_q, 4), dtype=np.float32)
    bal_jaccard = np.zeros((N_q, 4), dtype=np.float32)
    bal_other_cos = np.zeros((N_q, 4), dtype=np.float32)

    # Unit-normalize mean_other_B for cosine
    mo_norm = mean_other_B / np.maximum(1e-12, np.linalg.norm(mean_other_B, axis=1, keepdims=True))

    # Process in batches of 64 quadruplets on GPU (fast & low memory!)
    for q0 in range(0, N_q, 64):
        q1 = min(N_q, q0 + 64)
        for qi in range(q0, q1):
            q = quads[qi]
            ia = q["anchor"]
            oa = uniq_occs[ia]
            va = valid_arr[ia]  # [3, 12]
            ua = torch.from_numpy(np.array(U_mm[ia])).to(device=device, dtype=torch.float64)   # [3, 12, M]
            ewa = torch.from_numpy(np.array(ew_mm[ia])).to(device=device, dtype=torch.float64) # [M]
            pwa = torch.from_numpy(np.array(pw_mm[ia])).to(device=device, dtype=torch.float64) # [M]
            peva = torch.from_numpy(np.array(pev_mm[ia])).to(device=device, dtype=torch.float64)
            pema = torch.from_numpy(np.array(pem_mm[ia])).to(device=device, dtype=torch.float64)
            la_set = oa["lemmas_excl_target"]

            # Precompute anchor near/far band sums & reference reps
            a_near_r = ua[0, near_i].sum(dim=0)
            a_far_r = ua[0, far_i].sum(dim=0)
            a_refs = torch.stack((ewa, ewa - a_near_r, ewa - a_far_r), dim=0)  # [3, M]

            for ci, cname in enumerate(CELL_NAMES):
                ib = q[cname]
                ob = uniq_occs[ib]
                vb = valid_arr[ib]

                cov_dlen[qi, ci] = abs(oa["sent_len"] - ob["sent_len"])
                cov_dpos[qi, ci] = abs(oa["target_wi"] - ob["target_wi"])
                cov_same_genre[qi, ci] = 1.0 if oa["genre"] == ob["genre"] else 0.0
                cov_same_surf[qi, ci] = 1.0 if oa["surface"] == ob["surface"] else 0.0
                lb_set = ob["lemmas_excl_target"]
                uni = len(la_set | lb_set)
                bal_jaccard[qi, ci] = float(len(la_set & lb_set) / uni) if uni > 0 else 0.0
                bal_other_cos[qi, ci] = float(np.dot(mo_norm[ia], mo_norm[ib]))

                ub = torch.from_numpy(np.array(U_mm[ib])).to(device=device, dtype=torch.float64)
                ewb = torch.from_numpy(np.array(ew_mm[ib])).to(device=device, dtype=torch.float64)
                pwb = torch.from_numpy(np.array(pw_mm[ib])).to(device=device, dtype=torch.float64)
                pevb = torch.from_numpy(np.array(pev_mm[ib])).to(device=device, dtype=torch.float64)
                pemb = torch.from_numpy(np.array(pem_mm[ib])).to(device=device, dtype=torch.float64)

                pbar_w = 0.5 * (pwa + pwb)
                pbar_w = pbar_w / pbar_w.sum().clamp_min(1e-30)

                # Reference representations (target slot visible)
                b_near_r = ub[0, near_i].sum(dim=0)
                b_far_r = ub[0, far_i].sum(dim=0)
                b_refs = torch.stack((ewb, ewb - b_near_r, ewb - b_far_r), dim=0)  # [3, M]
                sim_F_ref[qi, ci] = fisher_cos(a_refs, b_refs, pbar_w[None]).cpu().numpy()
                sim_E_ref[qi, ci] = euclid_cos(a_refs, b_refs).cpu().numpy()

                # Per-offset & band similarities for all 3 modes
                for m_i in range(3):
                    both_v = va[m_i] & vb[m_i]
                    if m_i == 0:
                        pbar_lags = pbar_w[None].expand(L_lags, -1)
                    elif m_i == 1:
                        pbar_lags = 0.5 * (peva + pevb)
                        pbar_lags = pbar_lags / pbar_lags.sum(-1, keepdim=True).clamp_min(1e-30)
                    else:
                        pbar_lags = 0.5 * (pema + pemb)
                        pbar_lags = pbar_lags / pbar_lags.sum(-1, keepdim=True).clamp_min(1e-30)

                    fc_l = fisher_cos(ua[m_i], ub[m_i], pbar_lags).cpu().numpy()
                    ec_l = euclid_cos(ua[m_i], ub[m_i]).cpu().numpy()
                    for l_i in range(L_lags):
                        if both_v[l_i]:
                            sim_F_lag[qi, ci, m_i, l_i] = fc_l[l_i]
                            sim_E_lag[qi, ci, m_i, l_i] = ec_l[l_i]

                    # Bands: sum over available offsets in each sentence (require >=1 valid in both!)
                    for b_i, b_idxs in ((0, near_i), (1, far_i)):
                        av_a = [l for l in b_idxs if va[m_i, l]]
                        av_b = [l for l in b_idxs if vb[m_i, l]]
                        if not av_a or not av_b:
                            continue
                        sa_v = ua[m_i, av_a].sum(dim=0)
                        sb_v = ub[m_i, av_b].sum(dim=0)
                        if m_i == 0:
                            pb_b = pbar_w
                        elif m_i == 1:
                            pb_b = 0.5 * (peva[av_a].mean(dim=0) + pevb[av_b].mean(dim=0))
                            pb_b = pb_b / pb_b.sum().clamp_min(1e-30)
                        else:
                            pb_b = 0.5 * (pema[av_a].mean(dim=0) + pemb[av_b].mean(dim=0))
                            pb_b = pb_b / pb_b.sum().clamp_min(1e-30)
                        sim_F_band[qi, ci, m_i, b_i] = float(fisher_cos(sa_v, sb_v, pb_b).item())
                        sim_E_band[qi, ci, m_i, b_i] = float(euclid_cos(sa_v, sb_v).item())

    return {
        "sim_F_lag": sim_F_lag, "sim_E_lag": sim_E_lag,
        "sim_F_band": sim_F_band, "sim_E_band": sim_E_band,
        "sim_F_ref": sim_F_ref, "sim_E_ref": sim_E_ref,
        "cov_dlen": cov_dlen, "cov_dpos": cov_dpos,
        "cov_same_genre": cov_same_genre, "cov_same_surf": cov_same_surf,
        "bal_jaccard": bal_jaccard, "bal_other_cos": bal_other_cos,
    }


def run_partA_extract(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, nltk_dir, budget, forge_dir, cfg):
    """Build SemCor quadruplets, pilot 1%, extract profiles with checkpoints, compute exact p-bar similarities."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    lags = list(cfg.partA.lags)
    L_lags = len(lags)
    K = int(cfg.partA.k_proposals)
    bsz = int(cfg.runtime.batch_size)
    mask_id = tokenizer.mask_token_id
    M = head_s["E_S_f16"].shape[0]
    D_B = B_dev.shape[1]

    forge_dir = Path(forge_dir)
    sims_path = forge_dir / "partA_pair_sims.pt"
    prof_B_path = forge_dir / "partA_profiles_B.pt"
    ckpt_dir = forge_dir / "checkpoints" / "partA"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_meta = ckpt_dir / "ckpt_meta.pt"

    if sims_path.exists() and prof_B_path.exists():
        print(f"[PART-A] Reusing completed artefacts at {sims_path}", flush=True)
        d = torch.load(sims_path, map_location="cpu", weights_only=False)
        return d["extract_summary"], sims_path, prof_B_path

    quads, uniq_occs, build_meta, pack_fn, raw_quads = build_semcor_quadruplets(tokenizer, cand_mask, nltk_dir, cfg)
    print(
        f"[PART-A BUILD] {build_meta['n_quadruplets']} quads across {build_meta['n_unique_lemmas_in_quads']} lemmas "
        f"({build_meta['n_unique_occurrences']} unique occs; SL same-surf={build_meta['SL_same_surface_frac']:.2f}, PS={build_meta['PS_same_surface_frac']:.2f})",
        flush=True,
    )

    # Check resume or 1% pilot
    done_n = 0
    pilot_info = None
    if ckpt_meta.exists():
        ck = torch.load(ckpt_meta, map_location="cpu", weights_only=False)
        n_q_used = int(ck["n_quads_used"])
        quads, uniq_occs = pack_fn(raw_quads[:n_q_used])
        N_u = len(uniq_occs)
        done_n = int(ck["done_n"])
        pilot_info = ck["pilot_info"]
        tot_in, tot_sk = int(ck["tot_in"]), int(ck["tot_sk"])
        valid_arr = ck["valid_arr"]
        mean_other_B = ck["mean_other_B"]
        U_B_arr = ck["U_B_arr"]
        ell_B_arr = ck["ell_B_arr"]
        U_mm = np.memmap(ckpt_dir / "tmp_U.bin", dtype=np.float16, mode="r+", shape=(N_u, 3, L_lags, M))
        ew_mm = np.memmap(ckpt_dir / "tmp_ew.bin", dtype=np.float16, mode="r+", shape=(N_u, M))
        pw_mm = np.memmap(ckpt_dir / "tmp_pw.bin", dtype=np.float16, mode="r+", shape=(N_u, M))
        pev_mm = np.memmap(ckpt_dir / "tmp_pev.bin", dtype=np.float16, mode="r+", shape=(N_u, L_lags, M))
        pem_mm = np.memmap(ckpt_dir / "tmp_pem.bin", dtype=np.float16, mode="r+", shape=(N_u, L_lags, M))
        print(f"[PART-A] Resumed checkpoint: {done_n}/{N_u} unique occs (quads={n_q_used}).", flush=True)
    else:
        n_pilot = max(30, min(80, len(uniq_occs) // 100))
        tp = time.monotonic()
        for occ in uniq_occs[:n_pilot]:
            compute_one_semcor_occ(occ, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, lags, K, bsz, device)
        dt_p = time.monotonic() - tp
        sec_per = dt_p / max(1, n_pilot)
        allow = budget.module_allowance(cfg.budget.partA_hours, reserve_hours=2.0)
        proj = sec_per * len(uniq_occs)
        n_q_used = len(raw_quads)
        reduction = "none"
        if proj > allow:
            scale = allow / proj
            n_q_used = max(600, int(len(raw_quads) * scale))
            quads, uniq_occs = pack_fn(raw_quads[:n_q_used])
            reduction = f"quadruplets {len(raw_quads)}->{n_q_used} (unique_occs={len(uniq_occs)})"
        pilot_info = {
            "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_occ": float(sec_per),
            "projected_full_min": float(proj / 60.0), "allowance_min": float(allow / 60.0),
            "n_quads_used": n_q_used, "n_unique_occs": len(uniq_occs), "reduction": reduction,
        }
        print(
            f"[PART-A PILOT] {n_pilot} occs in {dt_p:.1f}s ({sec_per:.2f}s/occ) | proj={proj/60:.1f}m vs allow={allow/60:.1f}m | {reduction}",
            flush=True,
        )
        N_u = len(uniq_occs)
        U_mm = np.memmap(ckpt_dir / "tmp_U.bin", dtype=np.float16, mode="w+", shape=(N_u, 3, L_lags, M))
        ew_mm = np.memmap(ckpt_dir / "tmp_ew.bin", dtype=np.float16, mode="w+", shape=(N_u, M))
        pw_mm = np.memmap(ckpt_dir / "tmp_pw.bin", dtype=np.float16, mode="w+", shape=(N_u, M))
        pev_mm = np.memmap(ckpt_dir / "tmp_pev.bin", dtype=np.float16, mode="w+", shape=(N_u, L_lags, M))
        pem_mm = np.memmap(ckpt_dir / "tmp_pem.bin", dtype=np.float16, mode="w+", shape=(N_u, L_lags, M))
        valid_arr = np.zeros((N_u, 3, L_lags), dtype=bool)
        mean_other_B = np.zeros((N_u, D_B), dtype=np.float32)
        U_B_arr = torch.zeros(N_u, 3, L_lags, D_B, dtype=torch.float16)
        ell_B_arr = torch.zeros(N_u, D_B, dtype=torch.float16)
        tot_in, tot_sk = 0, 0
        done_n = 0

    N_u = len(uniq_occs)
    t_loop = time.monotonic()
    last_ckpt = t_loop
    start_done = done_n
    for i in range(done_n, N_u):
        r = compute_one_semcor_occ(uniq_occs[i], bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, lags, K, bsz, device)
        U_mm[i] = r["U_full"]
        ew_mm[i] = r["e_w"]
        pw_mm[i] = r["p_w"]
        pev_mm[i] = r["p_emit_vis"]
        pem_mm[i] = r["p_emit_msk"]
        valid_arr[i] = r["valid"]
        mean_other_B[i] = r["mean_other_B"]
        # Project to basis B on GPU for compact permanent storage
        u_t = torch.from_numpy(r["U_full"]).to(device=device, dtype=torch.float32)
        U_B_arr[i] = (u_t @ B_dev).half().cpu()
        e_t = torch.from_numpy(r["e_w"]).to(device=device, dtype=torch.float32)
        ell_B_arr[i] = (e_t @ B_dev).half().cpu()
        tot_in += r["in_bounds"]; tot_sk += r["skip_multi"]
        done_n = i + 1

        now = time.monotonic()
        if done_n % 300 == 0 or (now - last_ckpt) >= budget.ckpt_sec:
            el = now - t_loop
            eta_m = (N_u - done_n) / max(1e-6, (done_n - start_done) / max(1e-6, el)) / 60.0
            print(f"[PART-A] {done_n}/{N_u} unique occs ({el/60:.1f}m, ETA {eta_m:.1f}m)", flush=True)
            if (now - last_ckpt) >= budget.ckpt_sec:
                U_mm.flush(); ew_mm.flush(); pw_mm.flush(); pev_mm.flush(); pem_mm.flush()
                atomic_torch_save({
                    "done_n": done_n, "n_quads_used": len(quads), "pilot_info": pilot_info,
                    "tot_in": tot_in, "tot_sk": tot_sk, "valid_arr": valid_arr,
                    "mean_other_B": mean_other_B, "U_B_arr": U_B_arr, "ell_B_arr": ell_B_arr,
                }, ckpt_meta)
                last_ckpt = now

    U_mm.flush(); ew_mm.flush(); pw_mm.flush(); pev_mm.flush(); pem_mm.flush()
    print(f"[PART-A] Computing exact 6000-dim p-bar similarities for {len(quads)} quadruplets...", flush=True)
    t_sim = time.monotonic()
    sims = _compute_all_pair_similarities(quads, uniq_occs, U_mm, ew_mm, pw_mm, pev_mm, pem_mm, valid_arr, mean_other_B, lags, device)
    print(f"[PART-A] Similarities computed in {time.monotonic() - t_sim:.1f}s.", flush=True)

    occ_meta = [
        {k: o[k] for k in ("u_idx", "sent_id", "sent_len", "target_wi", "lemma", "synset", "pos", "surface", "file_id", "genre", "n_avail_left", "n_avail_right")}
        for o in uniq_occs
    ]
    extract_summary = {
        "K_used": K, "lags": lags,
        "build_meta": build_meta, "pilot_info": pilot_info,
        "n_quadruplets_used": len(quads),
        "n_unique_lemmas_used": len({q["lemma"] for q in quads}),
        "n_unique_occs_used": N_u,
        "recv_multi_wp_skip_frac": float(tot_sk / max(1, tot_in)),
        "elapsed_seconds": float(time.monotonic() - t0),
        "profiles_B_path": str(prof_B_path),
        "pair_sims_path": str(sims_path),
    }

    atomic_torch_save({
        "lags": lags, "occ_meta": occ_meta, "quads": quads,
        "U_B": U_B_arr, "ell_all_B": ell_B_arr, "valid": valid_arr, "mean_other_B": mean_other_B,
    }, prof_B_path)
    atomic_torch_save({
        "extract_summary": extract_summary, "lags": lags, "quads": quads, "occ_meta": occ_meta, **sims,
    }, sims_path)

    # Clean up disposable full-6000 memmap scratch files
    del U_mm, ew_mm, pw_mm, pev_mm, pem_mm
    for fname in ("tmp_U.bin", "tmp_ew.bin", "tmp_pw.bin", "tmp_pev.bin", "tmp_pem.bin", "ckpt_meta.pt"):
        fp = ckpt_dir / fname
        if fp.exists():
            fp.unlink()

    return extract_summary, sims_path, prof_B_path
