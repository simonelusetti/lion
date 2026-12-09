"""Module 4 — NER receiver terms (N, F, Rand4) + exact batched GPU Fisher ridge solves."""
from collections import Counter
from pathlib import Path
import random
import time

import numpy as np
import torch

from library.datasets import build_conll2003
from experiments.bidirectional_profiles.common import (
    atomic_torch_save,
    bert_full_vocab_logits,
    bert_hidden_and_support_logits,
    fisher_center,
    fisher_norm,
    fisher_norm2,
    probs_to_centered_logp_vec,
    support_probs_and_logp_vec,
)
from experiments.bidirectional_profiles.mod0_audit import read_conll_file


def load_all_ner_splits(tokenizer, cfg):
    """Load CoNLL-2003 (train/dev/test), NRB, and WTS into unified tokenized sentence dicts."""
    assets = Path(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.ner_max_length)
    conll = build_conll2003()
    label_names = list(conll["train"].features["labels"].feature.names)
    tag_to_id = {name: i for i, name in enumerate(label_names)}

    raw_splits = {}
    for sp_src, sp_dst in (("train", "conll_train"), ("validation", "conll_dev"), ("test", "conll_test")):
        raw_splits[sp_dst] = [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll[sp_src]]

    for nm, fname in (("nrb", "nrb.conll"), ("wts", "wts.conll")):
        fp = assets / fname
        if fp.exists():
            sents = read_conll_file(fp)
            raw_splits[nm] = [(w, [tag_to_id.get(t, 0) for t in ts]) for w, ts in sents]

    tokenized = {}
    trunc_counts = {}
    for sp_name, pairs in raw_splits.items():
        rows = []
        n_trunc = 0
        for sid, (words, labels) in enumerate(pairs):
            if not words:
                continue
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
            wids = enc.word_ids()
            if len(ids) > max_len:
                n_trunc += 1
                ids = ids[:max_len - 1] + [tokenizer.sep_token_id]
                wids = wids[:max_len - 1] + [None]
            W = len(words)
            wps = [[] for _ in range(W)]
            for p, wi in enumerate(wids):
                if wi is not None and wi < W:
                    wps[wi].append(p)
            # Keep only words that received at least 1 WordPiece (all words unless truncated)
            kept_w = [wi for wi in range(W) if wps[wi]]
            if not kept_w:
                continue
            rows.append({
                "sent_id": sid,
                "words": [words[wi] for wi in kept_w],
                "labels": [labels[wi] for wi in kept_w],
                "ids": ids,
                "word_pieces": [wps[wi] for wi in kept_w],
            })
        tokenized[sp_name] = rows
        trunc_counts[sp_name] = n_trunc
    return tokenized, label_names, trunc_counts


@torch.no_grad()
def _fisher_ridge_solve_batch(p_batch, ell_batch, N_batch, F_batch, R_batch, E_S_f32, ridge_grid):
    """Exact fp32 Fisher-weighted ridge solve on GPU for micro-batch [B, M].
    Returns:
      dt: [B, n_lam, 3, 768] float16  (columns: N, F, Rand4)
      r2_chg_N, r2_tot_N, r2_chg_F: [B, n_lam] float32
    """
    device = p_batch.device
    B_n, M = p_batch.shape
    D = E_S_f32.shape[1]
    n_lam = len(ridge_grid)
    eye = torch.eye(D, device=device, dtype=torch.float32)[None]

    p = p_batch.float()  # [B, M]
    e_bar = p @ E_S_f32  # [B, D]
    Ec = E_S_f32[None, :, :] - e_bar[:, None, :]  # [B, M, D]
    sqrt_p = p.clamp_min(0.0).sqrt()
    A = sqrt_p[:, :, None] * Ec  # [B, M, D]
    G = torch.bmm(A.transpose(1, 2), A)  # [B, D, D], exact symmetric PSD
    G = 0.5 * (G + G.transpose(1, 2))

    rhs = torch.stack((N_batch.float(), F_batch.float(), R_batch.float()), dim=-1)  # [B, M, 3]
    rhs_c = rhs - (p[:, :, None] * rhs).sum(dim=1, keepdim=True)
    b = torch.bmm((p[:, :, None] * Ec).transpose(1, 2), rhs_c)  # [B, D, 3]

    n_N2 = (p * rhs_c[:, :, 0].square()).sum(-1)  # [B]
    n_F2 = (p * rhs_c[:, :, 1].square()).sum(-1)  # [B]
    ell_m_N = ell_batch.float() - N_batch.float()
    ell_m_N_c = ell_m_N - (p * ell_m_N).sum(-1, keepdim=True)
    n_tot2 = (p * ell_m_N_c.square()).sum(-1)  # [B]

    dt_out = torch.empty(B_n, n_lam, 3, D, dtype=torch.float16, device=device)
    r2_chg_N = torch.full((B_n, n_lam), float("nan"), dtype=torch.float32, device=device)
    r2_tot_N = torch.full((B_n, n_lam), float("nan"), dtype=torch.float32, device=device)
    r2_chg_F = torch.full((B_n, n_lam), float("nan"), dtype=torch.float32, device=device)

    for li, lam in enumerate(ridge_grid):
        L_chol, info = torch.linalg.cholesky_ex(G + float(lam) * eye)
        if (info != 0).any():
            # Safeguard jitter only on any degenerate row
            bad = info != 0
            L_fix = torch.linalg.cholesky(G[bad] + max(float(lam), 1e-3) * 10.0 * eye)
            L_chol[bad] = L_fix
        sol = torch.cholesky_solve(b, L_chol)  # [B, D, 3]
        dt_out[:, li] = sol.transpose(1, 2).half()

        # Exact Fisher R^2 of E_S @ dt vs rhs (since E_S t + b_S = ell up to constant on p>0)
        pred = torch.bmm(Ec, sol)  # [B, M, 3] (already p-centered since Ec is p-centered!)
        err_N2 = (p * (rhs_c[:, :, 0] - pred[:, :, 0]).square()).sum(-1)
        err_F2 = (p * (rhs_c[:, :, 1] - pred[:, :, 1]).square()).sum(-1)
        ok_N = n_N2 > 1e-12
        ok_F = n_F2 > 1e-12
        ok_T = n_tot2 > 1e-12
        r2_chg_N[ok_N, li] = 1.0 - err_N2[ok_N] / n_N2[ok_N]
        r2_tot_N[ok_T, li] = 1.0 - err_N2[ok_T] / n_tot2[ok_T]
        r2_chg_F[ok_F, li] = 1.0 - err_F2[ok_F] / n_F2[ok_F]

    return dt_out.cpu(), r2_chg_N.cpu(), r2_tot_N.cpu(), r2_chg_F.cpu()


@torch.no_grad()
def _process_sentence_chunk(chunk_sents, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, pad_id, K, ridge_grid, bsz, device, seed_base):
    """Process a length-similar chunk of sentences -> token-level features, B-projections, and Fisher solves."""
    M = head_s["E_S_f16"].shape[0]
    D_B = B_dev.shape[1]
    E_S_f32 = head_s["E_S_f32"]

    n_s = len(chunk_sents)
    max_L = max(len(s["ids"]) for s in chunk_sents)
    orig_ids = torch.full((n_s, max_L), pad_id, dtype=torch.long, device=device)
    orig_attn = torch.zeros((n_s, max_L), dtype=torch.bool, device=device)

    pos_b, pos_t, fslots_all = [], [], []
    sent_tok_ranges = []
    tot_toks = 0
    for si, s in enumerate(chunk_sents):
        L = len(s["ids"])
        orig_ids[si, :L] = torch.tensor(s["ids"], dtype=torch.long, device=device)
        orig_attn[si, :L] = True
        W = len(s["words"])
        sent_tok_ranges.append((tot_toks, tot_toks + W))
        for wi in range(W):
            wp0 = s["word_pieces"][wi][0]
            pos_b.append(si); pos_t.append(wp0)
            fslots_all.append(int(vocab_to_s[s["ids"][wp0]].item()))
        tot_toks += W

    # 1. Original forward pass for all sentences in chunk -> h, t, p_all, ell_all
    pb_t = torch.tensor(pos_b, dtype=torch.long, device=device)
    pt_t = torch.tensor(pos_t, dtype=torch.long, device=device)
    fslots_t = torch.tensor(fslots_all, dtype=torch.long, device=device)
    h_all, t_all, ls_orig = bert_hidden_and_support_logits(bert_mlm, orig_ids, orig_attn, pb_t, pt_t, head_s)
    p_all, ell_all = support_probs_and_logp_vec(ls_orig, fslots_t)  # [tot_toks, M] float64

    # 2. Identify all removable single-WP words across the chunk & batch proposal passes
    rem_list = []  # (si, j_wi, j_wp, orig_j, tok_base)
    skip_multi = 0
    for si, s in enumerate(chunk_sents):
        t_base = sent_tok_ranges[si][0]
        W = len(s["words"])
        for wi in range(W):
            wps = s["word_pieces"][wi]
            if len(wps) == 1:
                rem_list.append((si, wi, wps[0], int(s["ids"][wps[0]]), t_base, W))
            else:
                skip_multi += 1

    # Accumulators on GPU (float64) for N_i, F_i, Rand4_i per token in this chunk
    N_acc = torch.zeros(tot_toks, M, dtype=torch.float64, device=device)
    F_acc = torch.zeros(tot_toks, M, dtype=torch.float64, device=device)
    R_acc = torch.zeros(tot_toks, M, dtype=torch.float64, device=device)

    # Pre-select seeded random 4-offset subset per token (from its removable neighbors within ±6)
    rand4_sets = {}  # tok_idx -> set of removable neighbor word indices j
    for si, s in enumerate(chunk_sents):
        t_base = sent_tok_ranges[si][0]
        W = len(s["words"])
        is_rem = [len(s["word_pieces"][w]) == 1 for w in range(W)]
        for wi in range(W):
            avail_j = [wi + d for d in range(-6, 7) if d != 0 and 0 <= wi + d < W and is_rem[wi + d]]
            if len(avail_j) <= 4:
                rand4_sets[t_base + wi] = set(avail_j)
            else:
                rng = random.Random(seed_base + s["sent_id"] * 1009 + wi)
                rand4_sets[t_base + wi] = set(rng.sample(avail_j, 4))

    qmass_vals = []
    if rem_list:
        n_rem = len(rem_list)
        prop_ids = torch.empty(n_rem, max_L, dtype=torch.long, device=device)
        prop_attn = torch.empty(n_rem, max_L, dtype=torch.bool, device=device)
        prop_pos = torch.empty(n_rem, dtype=torch.long, device=device)
        for ri, (si, j_wi, j_wp, _, _, _) in enumerate(rem_list):
            prop_ids[ri] = orig_ids[si]
            prop_ids[ri, j_wp] = mask_id
            prop_attn[ri] = orig_attn[si]
            prop_pos[ri] = j_wp

        # Batch proposals in chunks of bsz
        q_cands, q_weights = [], []
        for st in range(0, n_rem, bsz):
            en = min(n_rem, st + bsz)
            lg = bert_full_vocab_logits(
                bert_mlm, prop_ids[st:en], prop_attn[st:en],
                torch.arange(en - st, device=device), prop_pos[st:en],
            )
            qp = lg.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)
            top_v, top_i = qp.topk(K, dim=-1)
            for loc in range(en - st):
                ri = st + loc
                orig_j = rem_list[ri][3]
                c_list = top_i[loc].tolist()
                if orig_j not in c_list:
                    c_list.append(orig_j)
                ct = torch.tensor(c_list, dtype=torch.long, device=device)
                qv = qp[loc, ct]
                qmass_vals.append(float(qv.sum().item()))
                q_cands.append(ct)
                q_weights.append(qv / qv.sum().clamp_min(1e-30))

        # Build filled sentences in sub-batches (~bsz rows at a time) so peak GPU RAM stays tiny!
        ri_cur = 0
        while ri_cur < n_rem:
            sub_rows, sub_attn, sub_meta = [], [], []
            row_count = 0
            while ri_cur < n_rem and (row_count == 0 or row_count + len(q_cands[ri_cur]) <= bsz):
                si, j_wi, j_wp, _, t_base, W = rem_list[ri_cur]
                ct = q_cands[ri_cur]
                nc = len(ct)
                # Receivers within ±6 of j_wi
                recvs = []
                for i_wi in range(max(0, j_wi - 6), min(W, j_wi + 7)):
                    if i_wi == j_wi:
                        continue
                    i_wp0 = chunk_sents[si]["word_pieces"][i_wi][0]
                    recvs.append((i_wi, i_wp0, t_base + i_wi, fslots_all[t_base + i_wi]))
                if recvs:
                    r_ids = orig_ids[si][None].expand(nc, max_L).clone()
                    r_ids[:, j_wp] = ct
                    r_at = orig_attn[si][None].expand(nc, max_L)
                    sub_rows.append(r_ids)
                    sub_attn.append(r_at)
                    sub_meta.append((row_count, nc, q_weights[ri_cur], j_wi, recvs))
                    row_count += nc
                ri_cur += 1

            if not sub_rows:
                continue
            b_ids = torch.cat(sub_rows, dim=0)
            b_at = torch.cat(sub_attn, dim=0)
            # Gather all (row, receiver_wp0) points
            f_pb, f_pt, f_sl = [], [], []
            pt_slices = []
            p_cur = 0
            for r0, nc, wt, j_wi, recvs in sub_meta:
                nr = len(recvs)
                for k_i in range(nc):
                    for _, i_wp0, _, r_sl in recvs:
                        f_pb.append(r0 + k_i); f_pt.append(i_wp0); f_sl.append(r_sl)
                pt_slices.append((p_cur, nc, nr, wt, j_wi, recvs))
                p_cur += nc * nr

            _, _, ls_f = bert_hidden_and_support_logits(
                bert_mlm, b_ids, b_at,
                torch.tensor(f_pb, dtype=torch.long, device=device),
                torch.tensor(f_pt, dtype=torch.long, device=device),
                head_s,
            )
            p_f, _ = support_probs_and_logp_vec(ls_f, torch.tensor(f_sl, dtype=torch.long, device=device))

            for p0, nc, nr, wt, j_wi, recvs in pt_slices:
                p_blk = p_f[p0:p0 + nc * nr].view(nc, nr, M)
                p_marg = (wt[:, None, None] * p_blk).sum(dim=0)  # [nr, M]
                r_slots = torch.tensor([x[3] for x in recvs], dtype=torch.long, device=device)
                e_marg = probs_to_centered_logp_vec(p_marg, r_slots)  # [nr, M]
                for loc_r, (i_wi, _, tok_i, _) in enumerate(recvs):
                    u_ij = ell_all[tok_i] - e_marg[loc_r]
                    ad = abs(j_wi - i_wi)
                    if ad <= 2:
                        N_acc[tok_i] += u_ij
                    else:
                        F_acc[tok_i] += u_ij
                    if j_wi in rand4_sets[tok_i]:
                        R_acc[tok_i] += u_ij

    # 3. Exact Fisher norms (for controls & diagnostics)
    norm_N = fisher_norm(N_acc, p_all).float().cpu()
    norm_F = fisher_norm(F_acc, p_all).float().cpu()
    norm_R = fisher_norm(R_acc, p_all).float().cpu()
    norm_NF = fisher_norm(N_acc + F_acc, p_all).float().cpu()

    # 4. Project ell_all, N, F, Rand4 onto basis B (fp16)
    ell_B = (ell_all.float() @ B_dev).half().cpu()
    N_B = (N_acc.float() @ B_dev).half().cpu()
    F_B = (F_acc.float() @ B_dev).half().cpu()
    R_B = (R_acc.float() @ B_dev).half().cpu()

    # 5. Exact fp32 GPU batched Fisher-weighted ridge solve (in micro-batches of 64 tokens)
    dt_chunks, r2cN_ch, r2tN_ch, r2cF_ch = [], [], [], []
    for st in range(0, tot_toks, 64):
        en = min(tot_toks, st + 64)
        dt_b, cN, tN, cF = _fisher_ridge_solve_batch(
            p_all[st:en], ell_all[st:en], N_acc[st:en], F_acc[st:en], R_acc[st:en], E_S_f32, ridge_grid,
        )
        dt_chunks.append(dt_b); r2cN_ch.append(cN); r2tN_ch.append(tN); r2cF_ch.append(cF)

    return {
        "h": h_all.half().cpu(),
        "t": t_all.half().cpu(),
        "dt": torch.cat(dt_chunks, dim=0),        # [tot_toks, n_lam, 3, 768] fp16
        "ell_B": ell_B, "N_B": N_B, "F_B": F_B, "R_B": R_B,
        "norm_N": norm_N, "norm_F": norm_F, "norm_R": norm_R, "norm_NF": norm_NF,
        "r2_chg_N": torch.cat(r2cN_ch, dim=0),
        "r2_tot_N": torch.cat(r2tN_ch, dim=0),
        "r2_chg_F": torch.cat(r2cF_ch, dim=0),
        "n_rem": len(rem_list), "skip_multi": skip_multi,
        "qmass_sum": float(sum(qmass_vals)), "qmass_cnt": len(qmass_vals),
    }


def _compute_split(sp_name, sents, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, pad_id, K, ridge_grid, bsz, device, budget, split_dir, seed_base):
    out_path = split_dir / f"{sp_name}.pt"
    ckpt_path = split_dir / f"{sp_name}_ckpt.pt"
    if out_path.exists():
        print(f"[MOD4:{sp_name}] Completed artefact found; reusing {out_path}.", flush=True)
        d = torch.load(out_path, map_location="cpu", weights_only=False)
        return d["meta"], out_path

    # Sort by length for tight batch padding, then restore original sentence/token order on save!
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]["ids"]))
    # Group into chunks of ~12 sentences (or max ~160 tokens per chunk to cap GPU memory)
    chunks = []
    cur, cur_t = [], 0
    for idx in order:
        W = len(sents[idx]["words"])
        if cur and (len(cur) >= 16 or cur_t + W > 220):
            chunks.append(cur)
            cur, cur_t = [], 0
        cur.append(idx)
        cur_t += W
    if cur:
        chunks.append(cur)

    # Pre-allocate buffers in ORIGINAL sentence order (flat token arrays)
    n_sents = len(sents)
    sent_offsets = np.zeros(n_sents + 1, dtype=np.int64)
    for si, s in enumerate(sents):
        sent_offsets[si + 1] = sent_offsets[si] + len(s["words"])
    total_toks = int(sent_offsets[-1])
    n_lam = len(ridge_grid)
    D_B = B_dev.shape[1]

    labels_all = torch.tensor([y for s in sents for y in s["labels"]], dtype=torch.int16)
    sent_id_of_tok = torch.tensor([si for si, s in enumerate(sents) for _ in s["words"]], dtype=torch.int32)

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        done_ch = int(ck["done_chunks"])
        h_buf, t_buf, dt_buf = ck["h"], ck["t"], ck["dt"]
        ell_B, N_B, F_B, R_B = ck["ell_B"], ck["N_B"], ck["F_B"], ck["R_B"]
        norm_N, norm_F, norm_R, norm_NF = ck["norm_N"], ck["norm_F"], ck["norm_R"], ck["norm_NF"]
        r2cN, r2tN, r2cF = ck["r2_chg_N"], ck["r2_tot_N"], ck["r2_chg_F"]
        tot_rem, tot_sk, qm_s, qm_c = ck["tot_rem"], ck["tot_sk"], ck["qm_s"], ck["qm_c"]
        print(f"[MOD4:{sp_name}] Resumed checkpoint: {done_ch}/{len(chunks)} chunks.", flush=True)
    else:
        done_ch = 0
        h_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        t_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        dt_buf = torch.empty(total_toks, n_lam, 3, 768, dtype=torch.float16)
        ell_B = torch.empty(total_toks, D_B, dtype=torch.float16)
        N_B = torch.empty(total_toks, D_B, dtype=torch.float16)
        F_B = torch.empty(total_toks, D_B, dtype=torch.float16)
        R_B = torch.empty(total_toks, D_B, dtype=torch.float16)
        norm_N = torch.empty(total_toks, dtype=torch.float32)
        norm_F = torch.empty(total_toks, dtype=torch.float32)
        norm_R = torch.empty(total_toks, dtype=torch.float32)
        norm_NF = torch.empty(total_toks, dtype=torch.float32)
        r2cN = torch.empty(total_toks, n_lam, dtype=torch.float32)
        r2tN = torch.empty(total_toks, n_lam, dtype=torch.float32)
        r2cF = torch.empty(total_toks, n_lam, dtype=torch.float32)
        tot_rem, tot_sk, qm_s, qm_c = 0, 0, 0.0, 0

    t0 = time.monotonic()
    last_ckpt = t0
    start_ch = done_ch
    for ci in range(done_ch, len(chunks)):
        ch_idxs = chunks[ci]
        ch_sents = [sents[i] for i in ch_idxs]
        res = _process_sentence_chunk(
            ch_sents, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, pad_id, K, ridge_grid, bsz, device, seed_base,
        )
        loc = 0
        for si in ch_idxs:
            W = len(sents[si]["words"])
            dst0, dst1 = int(sent_offsets[si]), int(sent_offsets[si + 1])
            src = slice(loc, loc + W)
            h_buf[dst0:dst1] = res["h"][src]
            t_buf[dst0:dst1] = res["t"][src]
            dt_buf[dst0:dst1] = res["dt"][src]
            ell_B[dst0:dst1] = res["ell_B"][src]
            N_B[dst0:dst1] = res["N_B"][src]
            F_B[dst0:dst1] = res["F_B"][src]
            R_B[dst0:dst1] = res["R_B"][src]
            norm_N[dst0:dst1] = res["norm_N"][src]
            norm_F[dst0:dst1] = res["norm_F"][src]
            norm_R[dst0:dst1] = res["norm_R"][src]
            norm_NF[dst0:dst1] = res["norm_NF"][src]
            r2cN[dst0:dst1] = res["r2_chg_N"][src]
            r2tN[dst0:dst1] = res["r2_tot_N"][src]
            r2cF[dst0:dst1] = res["r2_chg_F"][src]
            loc += W
        tot_rem += res["n_rem"]; tot_sk += res["skip_multi"]
        qm_s += res["qmass_sum"]; qm_c += res["qmass_cnt"]
        done_ch = ci + 1

        now = time.monotonic()
        if done_ch % 80 == 0 or (now - last_ckpt) >= budget.ckpt_sec:
            el = now - t0
            rate = (done_ch - start_ch) / max(1e-6, el)
            eta_m = (len(chunks) - done_ch) / max(1e-6, rate) / 60.0
            print(f"[MOD4:{sp_name}] {done_ch}/{len(chunks)} chunks ({el/60:.1f}m, ETA {eta_m:.1f}m)", flush=True)
            if (now - last_ckpt) >= budget.ckpt_sec:
                atomic_torch_save({
                    "done_chunks": done_ch, "h": h_buf, "t": t_buf, "dt": dt_buf,
                    "ell_B": ell_B, "N_B": N_B, "F_B": F_B, "R_B": R_B,
                    "norm_N": norm_N, "norm_F": norm_F, "norm_R": norm_R, "norm_NF": norm_NF,
                    "r2_chg_N": r2cN, "r2_tot_N": r2tN, "r2_chg_F": r2cF,
                    "tot_rem": tot_rem, "tot_sk": tot_sk, "qm_s": qm_s, "qm_c": qm_c,
                }, ckpt_path)
                last_ckpt = now

    r2_summary = {}
    for li, lam in enumerate(ridge_grid):
        r2_summary[str(lam)] = {
            "change_N_median": float(np.nanmedian(r2cN[:, li].numpy())),
            "change_N_mean": float(np.nanmean(r2cN[:, li].numpy())),
            "total_N_median": float(np.nanmedian(r2tN[:, li].numpy())),
            "total_N_mean": float(np.nanmean(r2tN[:, li].numpy())),
            "change_F_median": float(np.nanmedian(r2cF[:, li].numpy())),
        }

    meta = {
        "split": sp_name, "sentences": n_sents, "tokens": total_toks,
        "K_used": K, "solver": "exact_fp32_batched_gpu_fisher_ridge",
        "multi_wp_skip_frac": float(tot_sk / max(1, tot_rem + tot_sk)),
        "qmass_mean": float(qm_s / max(1, qm_c)),
        "fisher_r2": r2_summary,
        "elapsed_seconds": float(time.monotonic() - t0),
        "artefact_path": str(out_path),
    }
    atomic_torch_save({
        "meta": meta, "ridge_grid": list(ridge_grid),
        "sent_offsets": sent_offsets, "labels": labels_all, "sent_id_of_tok": sent_id_of_tok,
        "h": h_buf, "t": t_buf, "dt": dt_buf,
        "ell_B": ell_B, "N_B": N_B, "F_B": F_B, "R_B": R_B,
        "norm_N": norm_N, "norm_F": norm_F, "norm_R": norm_R, "norm_NF": norm_NF,
    }, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return meta, out_path


def run_module4_ner_compute(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, budget, forge_dir, cfg):
    """Run Module 4 across CoNLL-2003 (train/dev/test), NRB, and WTS with 1% pilot guard."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    K = int(cfg.profiles.k_ner)
    bsz = int(cfg.runtime.batch_size)
    ridge_grid = [float(x) for x in cfg.ner.ridge_grid]
    mask_id, pad_id = tokenizer.mask_token_id, tokenizer.pad_token_id
    split_dir = Path(forge_dir) / "module4_ner"
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_out = split_dir / "module4_index.pt"

    if meta_out.exists():
        print(f"[MOD4] Found completed index at {meta_out}; reusing.", flush=True)
        idx_obj = torch.load(meta_out, map_location="cpu", weights_only=False)
        return idx_obj["summary"], split_dir

    tokenized, label_names, trunc_counts = load_all_ner_splits(tokenizer, cfg)

    # 1% Pilot on conll_train (140 sentences) to estimate total time across all splits
    pilot_sents = tokenized["conll_train"][:140]
    tp = time.monotonic()
    p_toks = 0
    for st in range(0, len(pilot_sents), 12):
        sub = pilot_sents[st:st + 12]
        _process_sentence_chunk(
            sub, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, pad_id, K, ridge_grid, bsz, device, int(cfg.seed),
        )
        p_toks += sum(len(s["words"]) for s in sub)
    dt_p = time.monotonic() - tp
    sec_per_tok = dt_p / max(1, p_toks)

    total_toks_all = sum(sum(len(s["words"]) for s in rows) for rows in tokenized.values())
    allow = budget.module_allowance(cfg.budget.mod4_hours, reserve_hours=1.5)
    proj = sec_per_tok * total_toks_all
    reduction_note = "none"

    if proj > allow:
        # Preserve dev/test/nrb/wts intact; subsample conll_train first if over budget
        eval_toks = sum(sum(len(s["words"]) for s in rows) for k, rows in tokenized.items() if k != "conll_train")
        rem_sec = max(300.0, allow - sec_per_tok * eval_toks)
        max_train_toks = int(rem_sec / max(1e-9, sec_per_tok))
        cur_train = tokenized["conll_train"]
        if max_train_toks < sum(len(s["words"]) for s in cur_train):
            rng = random.Random(int(cfg.seed) + 404)
            idxs = list(range(len(cur_train)))
            rng.shuffle(idxs)
            kept, acc = [], 0
            for ii in idxs:
                kept.append(cur_train[ii])
                acc += len(cur_train[ii]["words"])
                if acc >= max(50000, max_train_toks):
                    break
            kept.sort(key=lambda x: x["sent_id"])
            reduction_note = f"conll_train {len(cur_train)}->{len(kept)} sents ({acc} toks)"
            tokenized["conll_train"] = kept

    pilot_info = {
        "pilot_sents": len(pilot_sents), "pilot_toks": p_toks, "pilot_sec": float(dt_p),
        "tok_per_sec": float(p_toks / max(1e-6, dt_p)),
        "projected_all_min": float(proj / 60.0), "allowance_min": float(allow / 60.0),
        "reduction": reduction_note,
    }
    print(
        f"[MOD4 PILOT] {p_toks} toks in {dt_p:.1f}s ({pilot_info['tok_per_sec']:.1f} tok/s) | proj={proj/60:.1f}m vs allow={allow/60:.1f}m | {reduction_note}",
        flush=True,
    )

    split_summaries = {}
    for sp_i, sp_name in enumerate(["conll_dev", "conll_test", "nrb", "wts", "conll_train"]):
        if sp_name not in tokenized:
            continue
        sp_meta, _ = _compute_split(
            sp_name, tokenized[sp_name], bert_mlm, head_s, B_dev, vocab_to_s, cand_mask,
            mask_id, pad_id, K, ridge_grid, bsz, device, budget, split_dir, int(cfg.seed) + 4000 * (sp_i + 1),
        )
        split_summaries[sp_name] = sp_meta

    summary = {
        "K_used": K, "ridge_grid": ridge_grid, "label_names": label_names,
        "truncation_counts": trunc_counts, "pilot_info": pilot_info,
        "solver": "exact_fp32_batched_gpu_fisher_ridge",
        "splits": split_summaries,
        "split_dir": str(split_dir),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    atomic_torch_save({"summary": summary, "label_names": label_names, "ridge_grid": ridge_grid}, meta_out)
    return summary, split_dir
