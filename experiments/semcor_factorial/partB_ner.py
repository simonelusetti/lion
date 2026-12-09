"""Part B — Hidden-space marginalised NER filtering (CoNLL/NRB/WTS/WNUT-17), sanity checks, and MLP tagger eval."""
from pathlib import Path
import random
import time

import numpy as np
from seqeval.metrics import f1_score as seqeval_f1
import torch
from torch import nn

from library.datasets import build_conll2003, build_wnut
from library.labels import LABELS, SHARED, shared_label
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    bert_full_vocab_logits,
    bert_hidden_and_support_logits,
    bert_hidden_only,
    fisher_center,
    probs_to_centered_logp_vec,
    support_probs_and_logp_vec,
)
from library.metrics import span_scores
from library.taggers.model import MLPTagger

CONDITIONS = [
    ("baseline", "(0, 0) baseline"),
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


def _read_external_conll(path):
    sents, words, tags = [], [], []
    for line in Path(path).read_text().splitlines() + [""]:
        if not line.strip():
            if words:
                sents.append((words, tags))
                words, tags = [], []
            continue
        parts = line.split()
        tag = parts[-1]
        for src, dst in (("PERSON", "PER"), ("LOCATION", "LOC"), ("ORGANIZATION", "ORG")):
            tag = tag.replace(src, dst)
        words.append(parts[0])
        tags.append(tag)
    return sents


def load_ner_splits(tokenizer, cfg):
    assets = Path(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.ner_max_length)
    conll = build_conll2003()
    conll_labels = list(conll["train"].features["labels"].feature.names)
    tag_to_id = {name: i for i, name in enumerate(conll_labels)}

    raw = {
        "conll_train": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["train"]],
        "conll_dev": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["validation"]],
        "conll_test": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["test"]],
    }
    for nm, fname in (("nrb", "nrb.conll"), ("wts", "wts.conll")):
        fp = assets / fname
        if fp.exists():
            sents = _read_external_conll(fp)
            raw[nm] = [(w, [tag_to_id.get(t, 0) for t in ts]) for w, ts in sents]

    wnut_labels = None
    try:
        wnut = build_wnut()
        wnut_labels = list(wnut["test"].features["labels"].feature.names)
        raw["wnut_test"] = [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in wnut["test"]]
    except Exception as exc:
        print(f"[PART-B] WNUT-17 unavailable ({exc}); skipping WNUT.", flush=True)

    tokenized, trunc = {}, {}
    for sp, pairs in raw.items():
        rows, n_tr = [], 0
        for sid, (words, labels) in enumerate(pairs):
            if not words:
                continue
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
            wids = enc.word_ids()
            if len(ids) > max_len:
                n_tr += 1
                ids = ids[:max_len - 1] + [tokenizer.sep_token_id]
                wids = wids[:max_len - 1] + [None]
            W = len(words)
            wps = [[] for _ in range(W)]
            for p, wi in enumerate(wids):
                if wi is not None and wi < W:
                    wps[wi].append(p)
            kept = [wi for wi in range(W) if wps[wi]]
            if not kept:
                continue
            rows.append({
                "sent_id": sid, "words": [words[wi] for wi in kept],
                "labels": [labels[wi] for wi in kept],
                "ids": ids, "word_pieces": [wps[wi] for wi in kept],
            })
        tokenized[sp] = rows
        trunc[sp] = n_tr
    return tokenized, conll_labels, wnut_labels, trunc


@torch.no_grad()
def _extract_hidden_chunk(chunk_sents, bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, seed_base, *, diag_pack=None):
    """Extract hidden-space (h, N, F, Rand4) for a length-similar chunk of sentences.
    If diag_pack=(head_s, vocab_to_s) is provided, ALSO computes logit-space R_near, R_far, p_all, ell_all for MLM diagnostic."""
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
            if diag_pack is not None:
                fslots_all.append(int(diag_pack[1][s["ids"][wp0]].item()))
        tot_toks += W

    pb_t = torch.tensor(pos_b, dtype=torch.long, device=device)
    pt_t = torch.tensor(pos_t, dtype=torch.long, device=device)

    if diag_pack is not None:
        head_s, _ = diag_pack
        h_all_16, _, ls_orig = bert_hidden_and_support_logits(bert_mlm, orig_ids, orig_attn, pb_t, pt_t, head_s)
        fslots_t = torch.tensor(fslots_all, dtype=torch.long, device=device)
        p_all, ell_all = support_probs_and_logp_vec(ls_orig, fslots_t)
        M = head_s["E_S_f16"].shape[0]
        R_near_d = torch.zeros(tot_toks, M, dtype=torch.float64, device=device)
        R_far_d = torch.zeros(tot_toks, M, dtype=torch.float64, device=device)
    else:
        h_all_16 = bert_hidden_only(bert_mlm, orig_ids, orig_attn, pb_t, pt_t)
    h_all = h_all_16.double()  # [tot_toks, 768] float64

    rem_list, skip_multi = [], 0
    for si, s in enumerate(chunk_sents):
        t_base = sent_tok_ranges[si][0]
        W = len(s["words"])
        for wi in range(W):
            wps = s["word_pieces"][wi]
            if len(wps) == 1:
                rem_list.append((si, wi, wps[0], int(s["ids"][wps[0]]), t_base, W))
            else:
                skip_multi += 1

    N_acc = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)
    F_acc = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)
    R_acc = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)

    rand4_sets = {}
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

    qmass_sum, qmass_cnt = 0.0, 0
    if rem_list:
        n_rem = len(rem_list)
        prop_ids = torch.empty(n_rem, max_L, dtype=torch.long, device=device)
        prop_attn = torch.empty(n_rem, max_L, dtype=torch.bool, device=device)
        prop_pos = torch.empty(n_rem, dtype=torch.long, device=device)
        for ri, (si, _, j_wp, _, _, _) in enumerate(rem_list):
            prop_ids[ri] = orig_ids[si]
            prop_ids[ri, j_wp] = mask_id
            prop_attn[ri] = orig_attn[si]
            prop_pos[ri] = j_wp

        q_cands, q_weights = [], []
        for st in range(0, n_rem, bsz):
            en = min(n_rem, st + bsz)
            lg = bert_full_vocab_logits(
                bert_mlm, prop_ids[st:en], prop_attn[st:en],
                torch.arange(en - st, device=device), prop_pos[st:en],
            )
            qp = lg.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)
            _, top_i = qp.topk(K, dim=-1)
            for loc in range(en - st):
                orig_j = rem_list[st + loc][3]
                c_list = top_i[loc].tolist()
                if orig_j not in c_list:
                    c_list.append(orig_j)
                ct = torch.tensor(c_list, dtype=torch.long, device=device)
                qv = qp[loc, ct]
                qmass_sum += float(qv.sum().item()); qmass_cnt += 1
                q_cands.append(ct)
                q_weights.append(qv / qv.sum().clamp_min(1e-30))

        ri_cur = 0
        while ri_cur < n_rem:
            sub_rows, sub_attn, sub_meta = [], [], []
            row_count = 0
            while ri_cur < n_rem and (row_count == 0 or row_count + len(q_cands[ri_cur]) <= bsz):
                si, j_wi, j_wp, _, t_base, W = rem_list[ri_cur]
                ct = q_cands[ri_cur]
                nc = len(ct)
                recvs = []
                for i_wi in range(max(0, j_wi - 6), min(W, j_wi + 7)):
                    if i_wi == j_wi:
                        continue
                    i_wp0 = chunk_sents[si]["word_pieces"][i_wi][0]
                    r_sl = fslots_all[t_base + i_wi] if diag_pack is not None else -1
                    recvs.append((i_wi, i_wp0, t_base + i_wi, r_sl))
                if recvs:
                    r_ids = orig_ids[si][None].expand(nc, max_L).clone()
                    r_ids[:, j_wp] = ct
                    sub_rows.append(r_ids)
                    sub_attn.append(orig_attn[si][None].expand(nc, max_L))
                    sub_meta.append((row_count, nc, q_weights[ri_cur], j_wi, recvs))
                    row_count += nc
                ri_cur += 1

            if not sub_rows:
                continue
            b_ids = torch.cat(sub_rows, dim=0)
            b_at = torch.cat(sub_attn, dim=0)
            f_pb, f_pt, f_sl, pt_slices = [], [], [], []
            p_cur = 0
            for r0, nc, wt, j_wi, recvs in sub_meta:
                nr = len(recvs)
                for k_i in range(nc):
                    for _, i_wp0, _, r_sl in recvs:
                        f_pb.append(r0 + k_i); f_pt.append(i_wp0); f_sl.append(r_sl)
                pt_slices.append((p_cur, nc, nr, wt, j_wi, recvs))
                p_cur += nc * nr

            fpb_t = torch.tensor(f_pb, dtype=torch.long, device=device)
            fpt_t = torch.tensor(f_pt, dtype=torch.long, device=device)
            if diag_pack is not None:
                h_f16, _, ls_f = bert_hidden_and_support_logits(bert_mlm, b_ids, b_at, fpb_t, fpt_t, diag_pack[0])
                p_f, _ = support_probs_and_logp_vec(ls_f, torch.tensor(f_sl, dtype=torch.long, device=device))
            else:
                h_f16 = bert_hidden_only(bert_mlm, b_ids, b_at, fpb_t, fpt_t)
            h_f = h_f16.double()

            for p0, nc, nr, wt, j_wi, recvs in pt_slices:
                h_blk = h_f[p0:p0 + nc * nr].view(nc, nr, 768)
                h_marg = (wt[:, None, None] * h_blk).sum(dim=0)  # [nr, 768]
                if diag_pack is not None:
                    p_blk = p_f[p0:p0 + nc * nr].view(nc, nr, M)
                    p_marg = (wt[:, None, None] * p_blk).sum(dim=0)
                    r_slots = torch.tensor([x[3] for x in recvs], dtype=torch.long, device=device)
                    e_marg = probs_to_centered_logp_vec(p_marg, r_slots)

                for loc_r, (i_wi, _, tok_i, _) in enumerate(recvs):
                    H_ij = h_all[tok_i] - h_marg[loc_r]
                    ad = abs(j_wi - i_wi)
                    if ad <= 2:
                        N_acc[tok_i] += H_ij
                    else:
                        F_acc[tok_i] += H_ij
                    if j_wi in rand4_sets[tok_i]:
                        R_acc[tok_i] += H_ij
                    if diag_pack is not None:
                        u_ij = ell_all[tok_i] - e_marg[loc_r]
                        if ad <= 2:
                            R_near_d[tok_i] += u_ij
                        else:
                            R_far_d[tok_i] += u_ij

    out = {
        "h": h_all.half().cpu(), "N": N_acc.half().cpu(),
        "F": F_acc.half().cpu(), "Rand4": R_acc.half().cpu(),
        "n_rem": len(rem_list), "skip_multi": skip_multi,
        "qmass_sum": qmass_sum, "qmass_cnt": qmass_cnt,
    }
    if diag_pack is not None:
        out["diag"] = {"p_all": p_all, "ell_all": ell_all, "R_near": R_near_d, "R_far": R_far_d, "h": h_all, "N": N_acc, "F": F_acc}
    return out


@torch.no_grad()
def _run_mlm_head_diagnostic(dev_sents, bert_mlm, head_s, vocab_to_s, cand_mask, mask_id, pad_id, K, bsz, device, diag_tokens, seed):
    """Push hidden-space filtered h_tilde through MLM head; compute Fisher R^2 vs logit-space ell_tilde."""
    # Take first sentences totaling ~diag_tokens
    picked, n_t = [], 0
    for s in dev_sents:
        picked.append(s); n_t += len(s["words"])
        if n_t >= diag_tokens:
            break
    grid = [
        ("near_0.5", 0.5, 0.0), ("near_1.0", 1.0, 0.0),
        ("far_0.5", 0.0, 0.5), ("far_1.0", 0.0, 1.0),
        ("both_0.5", 0.5, 0.5), ("both_1.0", 1.0, 1.0),
        ("ctrl_reverse", 0.0, -1.0),
    ]
    r2_chg = {k: [] for k, _, _ in grid}
    r2_tot = {k: [] for k, _, _ in grid}
    E_S = head_s["E_S_f32"].double()
    b_S = head_s["b_S_f32"].double()

    for st in range(0, len(picked), 12):
        sub = picked[st:st + 12]
        res = _extract_hidden_chunk(sub, bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, seed, diag_pack=(head_s, vocab_to_s))
        d = res["diag"]
        p_all, ell_all, R_n, R_f = d["p_all"], d["ell_all"], d["R_near"], d["R_far"]
        h0, N0, F0 = d["h"], d["N"], d["F"]

        # Push original h0 through MLM head transform -> logits_S
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=False):
            t0_f = bert_mlm.cls.predictions.transform(h0.half()).double()
            l0_s = t0_f @ E_S.T + b_S

        for cname, a, g in grid:
            h_til = h0 - a * N0 + g * F0
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=False):
                t_til = bert_mlm.cls.predictions.transform(h_til.half()).double()
                l_til_pred = t_til @ E_S.T + b_S
            dl_pred = l_til_pred - l0_s
            dl_true = -a * R_n + g * R_f
            ell_til_true = ell_all + dl_true

            err_c = fisher_center(dl_true - dl_pred, p_all)
            err2 = (p_all * err_c.square()).sum(-1)
            dn2 = (p_all * fisher_center(dl_true, p_all).square()).sum(-1)
            tn2 = (p_all * fisher_center(ell_til_true, p_all).square()).sum(-1)
            ok_c = dn2 > 1e-12
            ok_t = tn2 > 1e-12
            if ok_c.any():
                r2_chg[cname].extend((1.0 - err2[ok_c] / dn2[ok_c]).cpu().tolist())
            if ok_t.any():
                r2_tot[cname].extend((1.0 - err2[ok_t] / tn2[ok_t]).cpu().tolist())

    return {
        "n_tokens": n_t,
        "layer": 12,
        "by_condition": {
            cname: {
                "fisher_r2_change_median": float(np.median(r2_chg[cname])),
                "fisher_r2_change_mean": float(np.mean(r2_chg[cname])),
                "fisher_r2_total_median": float(np.median(r2_tot[cname])),
                "fisher_r2_total_mean": float(np.mean(r2_tot[cname])),
            }
            for cname, _, _ in grid
        },
    }


def _compute_hidden_split(sp_name, sents, bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, budget, split_dir, seed_base):
    out_path = split_dir / f"{sp_name}.pt"
    ckpt_path = split_dir / f"{sp_name}_ckpt.pt"
    if out_path.exists():
        print(f"[PART-B:{sp_name}] Reusing completed artefact {out_path}", flush=True)
        d = torch.load(out_path, map_location="cpu", weights_only=False)
        return d["meta"], out_path

    order = sorted(range(len(sents)), key=lambda i: len(sents[i]["ids"]))
    chunks, cur, cur_t = [], [], 0
    for idx in order:
        W = len(sents[idx]["words"])
        if cur and (len(cur) >= 16 or cur_t + W > 260):
            chunks.append(cur); cur, cur_t = [], 0
        cur.append(idx); cur_t += W
    if cur:
        chunks.append(cur)

    n_sents = len(sents)
    sent_offsets = np.zeros(n_sents + 1, dtype=np.int64)
    for si, s in enumerate(sents):
        sent_offsets[si + 1] = sent_offsets[si] + len(s["words"])
    total_toks = int(sent_offsets[-1])
    labels_all = torch.tensor([y for s in sents for y in s["labels"]], dtype=torch.int16)

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        done_ch = int(ck["done_chunks"])
        h_buf, N_buf, F_buf, R_buf = ck["h"], ck["N"], ck["F"], ck["Rand4"]
        tot_rem, tot_sk, qm_s, qm_c = ck["tot_rem"], ck["tot_sk"], ck["qm_s"], ck["qm_c"]
        print(f"[PART-B:{sp_name}] Resumed checkpoint: {done_ch}/{len(chunks)} chunks.", flush=True)
    else:
        done_ch = 0
        h_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        N_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        F_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        R_buf = torch.empty(total_toks, 768, dtype=torch.float16)
        tot_rem, tot_sk, qm_s, qm_c = 0, 0, 0.0, 0

    t0 = time.monotonic()
    last_ckpt = t0
    start_ch = done_ch
    for ci in range(done_ch, len(chunks)):
        ch_idxs = chunks[ci]
        res = _extract_hidden_chunk(
            [sents[i] for i in ch_idxs], bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, seed_base,
        )
        loc = 0
        for si in ch_idxs:
            W = len(sents[si]["words"])
            dst0, dst1 = int(sent_offsets[si]), int(sent_offsets[si + 1])
            src = slice(loc, loc + W)
            h_buf[dst0:dst1] = res["h"][src]
            N_buf[dst0:dst1] = res["N"][src]
            F_buf[dst0:dst1] = res["F"][src]
            R_buf[dst0:dst1] = res["Rand4"][src]
            loc += W
        tot_rem += res["n_rem"]; tot_sk += res["skip_multi"]
        qm_s += res["qmass_sum"]; qm_c += res["qmass_cnt"]
        done_ch = ci + 1

        now = time.monotonic()
        if done_ch % 100 == 0 or (now - last_ckpt) >= budget.ckpt_sec:
            el = now - t0
            rate = (done_ch - start_ch) / max(1e-6, el)
            eta_m = (len(chunks) - done_ch) / max(1e-6, rate) / 60.0
            print(f"[PART-B:{sp_name}] {done_ch}/{len(chunks)} chunks ({el/60:.1f}m, ETA {eta_m:.1f}m)", flush=True)
            if (now - last_ckpt) >= budget.ckpt_sec:
                atomic_torch_save({
                    "done_chunks": done_ch, "h": h_buf, "N": N_buf, "F": F_buf, "Rand4": R_buf,
                    "tot_rem": tot_rem, "tot_sk": tot_sk, "qm_s": qm_s, "qm_c": qm_c,
                }, ckpt_path)
                last_ckpt = now

    meta = {
        "split": sp_name, "sentences": n_sents, "tokens": total_toks, "K_used": K,
        "multi_wp_skip_frac": float(tot_sk / max(1, tot_rem + tot_sk)),
        "qmass_mean": float(qm_s / max(1, qm_c)),
        "elapsed_seconds": float(time.monotonic() - t0),
        "artefact_path": str(out_path),
    }
    atomic_torch_save({
        "meta": meta, "sent_offsets": sent_offsets, "labels": labels_all,
        "h": h_buf, "N": N_buf, "F": F_buf, "Rand4": R_buf,
    }, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return meta, out_path


def run_partB_extract(bert_mlm, tokenizer, head_s, vocab_to_s, cand_mask, budget, forge_dir, cfg):
    """Extract hidden-space (h, N, F, Rand4) across CoNLL/NRB/WTS/WNUT-17 + MLM-head Fisher R^2 diagnostic."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    K = int(cfg.partB.k_proposals)
    bsz = int(cfg.runtime.batch_size)
    mask_id, pad_id = tokenizer.mask_token_id, tokenizer.pad_token_id
    split_dir = Path(forge_dir) / "partB_ner"
    split_dir.mkdir(parents=True, exist_ok=True)
    idx_path = split_dir / "partB_index.pt"

    if idx_path.exists():
        print(f"[PART-B] Reusing completed extract index at {idx_path}", flush=True)
        idx = torch.load(idx_path, map_location="cpu", weights_only=False)
        return idx["summary"], split_dir

    tokenized, conll_labels, wnut_labels, trunc = load_ner_splits(tokenizer, cfg)

    # 1% Pilot on conll_train (140 sents)
    pilot_s = tokenized["conll_train"][:140]
    tp = time.monotonic()
    p_toks = 0
    for st in range(0, len(pilot_s), 14):
        sub = pilot_s[st:st + 14]
        _extract_hidden_chunk(sub, bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, int(cfg.seed))
        p_toks += sum(len(s["words"]) for s in sub)
    dt_p = time.monotonic() - tp
    tok_s = p_toks / max(1e-6, dt_p)
    tot_toks = sum(sum(len(s["words"]) for s in rows) for rows in tokenized.values())
    allow = budget.module_allowance(cfg.budget.partB_hours, reserve_hours=0.5)
    proj = tot_toks / max(1e-6, tok_s)
    pilot_info = {
        "pilot_toks": p_toks, "pilot_sec": float(dt_p), "tok_per_sec": float(tok_s),
        "projected_all_min": float(proj / 60.0), "allowance_min": float(allow / 60.0),
    }
    print(f"[PART-B PILOT] {p_toks} toks in {dt_p:.1f}s ({tok_s:.1f} tok/s) | proj={proj/60:.1f}m vs allow={allow/60:.1f}m", flush=True)

    # MLM-head diagnostic on conll_dev (5,000 tokens)
    t_d = time.monotonic()
    mlm_diag = _run_mlm_head_diagnostic(
        tokenized["conll_dev"], bert_mlm, head_s, vocab_to_s, cand_mask, mask_id, pad_id, K, bsz, device,
        int(cfg.partB.diag_tokens), int(cfg.seed) + 77,
    )
    print(f"[PART-B DIAG] MLM-head R^2(near_1.0) chg={mlm_diag['by_condition']['near_1.0']['fisher_r2_change_median']:.3f}, tot={mlm_diag['by_condition']['near_1.0']['fisher_r2_total_median']:.3f} ({time.monotonic() - t_d:.1f}s)", flush=True)

    split_order = [k for k in ("conll_dev", "conll_test", "nrb", "wts", "wnut_test", "conll_train") if k in tokenized]
    split_metas = {}
    for si, sp in enumerate(split_order):
        sm, _ = _compute_hidden_split(
            sp, tokenized[sp], bert_mlm, cand_mask, mask_id, pad_id, K, bsz, device, budget, split_dir, int(cfg.seed) + 5000 * (si + 1),
        )
        split_metas[sp] = sm

    summary = {
        "K_used": K, "layer": 12, "conll_labels": conll_labels, "wnut_labels": wnut_labels,
        "truncation_counts": trunc, "pilot_info": pilot_info, "mlm_head_diagnostic": mlm_diag,
        "splits": split_metas, "split_dir": str(split_dir), "elapsed_seconds": float(time.monotonic() - t0),
    }
    atomic_torch_save({"summary": summary, "conll_labels": conll_labels, "wnut_labels": wnut_labels}, idx_path)
    return summary, split_dir


# ---------------------------------------------------------------------------
# Feature construction, MANDATORY pre-training sanity checks, training & eval
# ---------------------------------------------------------------------------

def build_hidden_condition(sp_data, cname):
    h = sp_data["h"].float()
    if cname == "baseline":
        return h
    N = sp_data["N"].float()
    F = sp_data["F"].float()
    if cname == "near_0.5":
        return h - 0.5 * N
    if cname == "near_1.0":
        return h - 1.0 * N
    if cname == "far_0.5":
        return h + 0.5 * F
    if cname == "far_1.0":
        return h + 1.0 * F
    if cname == "both_0.5":
        return h - 0.5 * N + 0.5 * F
    if cname == "both_1.0":
        return h - 1.0 * N + 1.0 * F
    if cname == "ctrl_reverse":
        return h - 1.0 * F
    if cname == "ctrl_random_offsets":
        R = sp_data["Rand4"].float()
        nN = N.norm(dim=-1)
        nR = R.norm(dim=-1)
        sc = torch.where(nR > 1e-8, nN / nR.clamp_min(1e-8), torch.zeros_like(nN))
        return h - sc[:, None] * R
    if cname == "ctrl_uniform_shrink":
        NF = N + F
        nN = N.norm(dim=-1)
        nNF = NF.norm(dim=-1)
        kp = torch.where(nNF > 1e-8, nN / nNF.clamp_min(1e-8), torch.zeros_like(nN))
        return h - kp[:, None] * NF
    raise ValueError(cname)


def run_feature_sanity_checks(dev_data, report_dir):
    """Verify every condition differs substantially from baseline and from every other condition BEFORE training."""
    h0 = dev_data["h"].float()
    h0_norm = h0.norm(dim=-1).clamp_min(1e-8)
    feats = {c: build_hidden_condition(dev_data, c) for c, _ in CONDITIONS}
    cnames = [c for c, _ in CONDITIONS]

    rel_shift = {}
    for c in cnames:
        r = ((feats[c] - h0).norm(dim=-1) / h0_norm).numpy()
        rel_shift[c] = {
            "mean": float(r.mean()), "p25": float(np.percentile(r, 25)),
            "median": float(np.median(r)), "p75": float(np.percentile(r, 75)), "p95": float(np.percentile(r, 95)),
        }

    n_c = len(cnames)
    pw_l2 = np.zeros((n_c, n_c), dtype=np.float64)
    pw_rel = np.zeros((n_c, n_c), dtype=np.float64)
    min_pair = (float("inf"), "", "")
    for i in range(n_c):
        for j in range(i + 1, n_c):
            d = (feats[cnames[i]] - feats[cnames[j]]).norm(dim=-1)
            dl2 = float(d.mean().item())
            drel = float((d / h0_norm).mean().item())
            pw_l2[i, j] = pw_l2[j, i] = dl2
            pw_rel[i, j] = pw_rel[j, i] = drel
            if drel < min_pair[0]:
                min_pair = (drel, cnames[i], cnames[j])

    sanity = {
        "n_dev_tokens": int(len(h0)),
        "conditions": cnames,
        "rel_shift_from_baseline": rel_shift,
        "pairwise_mean_l2": pw_l2.tolist(),
        "pairwise_mean_rel": pw_rel.tolist(),
        "min_pairwise_rel_dist": {"value": min_pair[0], "pair": [min_pair[1], min_pair[2]]},
        "passed": True,
    }
    atomic_json_save(sanity, Path(report_dir) / "partB_feature_sanity.json")

    for c in cnames:
        if c != "baseline" and rel_shift[c]["mean"] <= 1e-3:
            sanity["passed"] = False
            atomic_json_save(sanity, Path(report_dir) / "partB_feature_sanity.json")
            raise RuntimeError(f"SANITY CHECK FAILED: condition {c} indistinguishable from baseline ({rel_shift[c]})")
    if min_pair[0] <= 1e-3:
        sanity["passed"] = False
        atomic_json_save(sanity, Path(report_dir) / "partB_feature_sanity.json")
        raise RuntimeError(f"SANITY CHECK FAILED: conditions {min_pair[1]} and {min_pair[2]} too close (rel={min_pair[0]:.6f})")

    print(
        f"[PART-B SANITY OK] near_1.0 rel_shift={rel_shift['near_1.0']['mean']:.4f}, far_1.0={rel_shift['far_1.0']['mean']:.4f}, "
        f"min pairwise rel dist={min_pair[0]:.4f} ({min_pair[1]} vs {min_pair[2]})",
        flush=True,
    )
    return sanity


def _decode_conll(pred_ids, gold_ids, sent_offsets, label_names):
    p_np, g_np = pred_ids.numpy(), gold_ids.numpy()
    yt, yp = [], []
    for si in range(len(sent_offsets) - 1):
        a, b = int(sent_offsets[si]), int(sent_offsets[si + 1])
        yt.append([label_names[int(x)] for x in g_np[a:b]])
        yp.append([label_names[int(x)] for x in p_np[a:b]])
    return yt, yp


def _eval_nrb_wts(logits, gold_ids, label_names):
    b2t = []
    for nm in label_names:
        if nm.endswith("PER"): b2t.append(1)
        elif nm.endswith("ORG"): b2t.append(2)
        elif nm.endswith("LOC"): b2t.append(3)
        elif nm.endswith("MISC"): b2t.append(4)
        else: b2t.append(0)
    b2t_t = torch.tensor(b2t, dtype=torch.long)
    g_type = b2t_t[gold_ids.long()]
    mask = (g_type >= 1) & (g_type <= 3)
    g_t = g_type[mask].numpy()
    p_u = b2t_t[logits[mask].argmax(-1)].numpy()
    probs = logits[mask].softmax(-1)
    p3 = torch.zeros(len(g_t), 3)
    for bi, ti in enumerate(b2t):
        if 1 <= ti <= 3:
            p3[:, ti - 1] += probs[:, bi]
    p_c = (p3.argmax(-1) + 1).numpy()

    def _sc(g, p):
        f1s = []
        for c in (1, 2, 3):
            tp = int(((g == c) & (p == c)).sum())
            fp = int(((g != c) & (p == c)).sum())
            fn = int(((g == c) & (p != c)).sum())
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
        return {"macro_f1": float(np.mean(f1s)), "accuracy": float((g == p).mean())}

    return {"unconstrained": _sc(g_t, p_u), "constrained_3way": _sc(g_t, p_c), "gold": g_t, "pred_u": p_u, "pred_c": p_c}


def _eval_wnut_shared(logits, gold_ids, sent_offsets, conll_labels, wnut_labels):
    """Evaluate CoNLL-trained tagger on WNUT-17 using shared NER space {O, PER, ORG, LOC} (span F1 & entity macro-F1)."""
    pred_ids = logits.argmax(-1)
    n_sents = len(sent_offsets) - 1
    sent_id_tok = torch.repeat_interleave(
        torch.arange(n_sents, dtype=torch.long),
        torch.tensor(np.diff(sent_offsets), dtype=torch.long),
    )
    sf1 = float(span_scores(pred_ids[:, None], gold_ids.long(), sent_id_tok, conll_labels, wnut_labels, shared=True)[0].item())
    # Token-level shared entity macro-F1 over {PER, ORG, LOC}
    s_src = torch.tensor([SHARED.index(shared_label(l)) for l in conll_labels], dtype=torch.long)
    s_tgt = torch.tensor([SHARED.index(shared_label(l)) for l in wnut_labels], dtype=torch.long)
    p_sh = s_src[pred_ids]
    g_sh = s_tgt[gold_ids.long()]
    f1s = []
    for c in (1, 2, 3):
        tp = int(((g_sh == c) & (p_sh == c)).sum().item())
        fp = int(((g_sh != c) & (p_sh == c)).sum().item())
        fn = int(((g_sh == c) & (p_sh != c)).sum().item())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return {"shared_span_f1": sf1, "shared_entity_macro_f1": float(np.mean(f1s)), "pred_ids": pred_ids}


def _train_mlp_30ep(x_tr, y_tr, x_dv, y_dv, dv_offsets, label_names, cfg, seed):
    """Train repo's default MLPTagger (hidden=256, dropout=0.1, AdamW lr=1e-3, wd=0.01) for ALL 30 epochs."""
    device = cfg.runtime.device
    pc = cfg.partB
    bsz, ebsz = int(pc.batch_tokens), int(pc.eval_batch_tokens)
    epochs = int(pc.epochs)
    log_every = int(pc.log_every_steps)

    torch.manual_seed(int(cfg.seed) + seed * 97)
    model = MLPTagger(x_tr.shape[1], len(label_names), hidden=int(pc.hidden), dropout=float(pc.dropout)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(pc.lr), weight_decay=float(pc.weight_decay))
    crit = nn.CrossEntropyLoss()

    x_tr_d, y_tr_d = x_tr.to(device), y_tr.long().to(device)
    x_dv_d, y_dv_d = x_dv.to(device), y_dv.long().to(device)
    N = len(x_tr_d)

    step_losses, ep_tr, ep_vl, ep_f1 = [], [], [], []
    best_f1, best_ep, best_state = -1.0, 0, None
    gstep, w_sum, w_cnt = 0, 0.0, 0
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + seed * 1009)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        esum, eb = 0.0, 0
        for st in range(0, N, bsz):
            idx = perm[st:st + bsz]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x_tr_d[idx]), y_tr_d[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(pc.clip))
            opt.step()
            lv = float(loss.item())
            esum += lv; eb += 1; w_sum += lv; w_cnt += 1; gstep += 1
            if gstep % log_every == 0:
                step_losses.append({"step": gstep, "epoch": ep, "loss": float(w_sum / w_cnt)})
                w_sum, w_cnt = 0.0, 0
        ep_tr.append(float(esum / max(1, eb)))

        model.eval()
        with torch.no_grad():
            vsum, vn, preds = 0.0, 0, []
            for st in range(0, len(x_dv_d), ebsz):
                lg = model(x_dv_d[st:st + ebsz])
                vsum += float(crit(lg, y_dv_d[st:st + ebsz]).item()) * len(lg)
                vn += len(lg)
                preds.append(lg.argmax(-1).cpu())
            vloss = float(vsum / max(1, vn))
            yt, yp = _decode_conll(torch.cat(preds), y_dv, dv_offsets, label_names)
            vf1 = float(seqeval_f1(yt, yp))
        ep_vl.append(vloss); ep_f1.append(vf1)
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "seed": seed, "best_epoch": best_ep, "best_dev_f1": best_f1, "epochs_run": epochs,
        "train_loss_every_50_steps": step_losses, "train_loss_per_epoch": ep_tr,
        "val_loss_per_epoch": ep_vl, "val_f1_per_epoch": ep_f1,
    }


@torch.no_grad()
def _predict_logits(model, x_cpu, device, ebsz=4096):
    return torch.cat([model(x_cpu[st:st + ebsz].to(device)).cpu() for st in range(0, len(x_cpu), ebsz)], dim=0)


def _boot_conll(pc_list, pb_list, gold_ids, sent_offsets, label_names, n_boot, seed):
    n_s = len(sent_offsets) - 1
    g_seq = [[label_names[int(x)] for x in gold_ids[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_s)]
    c_seq = [[[label_names[int(x)] for x in p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_s)] for p in pc_list]
    b_seq = [[[label_names[int(x)] for x in p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy()] for i in range(n_s)] for p in pb_list]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        gt = [g_seq[i] for i in idx]
        fc = np.mean([seqeval_f1(gt, [c_seq[s][i] for i in idx]) for s in range(len(pc_list))])
        fb = np.mean([seqeval_f1(gt, [b_seq[s][i] for i in idx]) for s in range(len(pb_list))])
        diffs[b] = fc - fb
    return {"diff_mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def _boot_nrb(g, pc_list, pb_list, n_boot, seed):
    n = len(g)
    rng = np.random.default_rng(seed)
    f1d, acd = np.empty(n_boot), np.empty(n_boot)
    def _mf1(gt, pt):
        s = 0.0
        for c in (1, 2, 3):
            tp = ((gt == c) & (pt == c)).sum()
            fp = ((gt != c) & (pt == c)).sum()
            fn = ((gt == c) & (pt != c)).sum()
            s += 2.0 * tp / max(1, 2 * tp + fp + fn)
        return s / 3.0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        gb = g[idx]
        f1d[b] = np.mean([_mf1(gb, p[idx]) for p in pc_list]) - np.mean([_mf1(gb, p[idx]) for p in pb_list])
        acd[b] = np.mean([(gb == p[idx]).mean() for p in pc_list]) - np.mean([(gb == p[idx]).mean() for p in pb_list])
    return {
        "macro_f1_diff": float(f1d.mean()), "macro_f1_ci": [float(np.percentile(f1d, 2.5)), float(np.percentile(f1d, 97.5))],
        "acc_diff": float(acd.mean()), "acc_ci": [float(np.percentile(acd, 2.5)), float(np.percentile(acd, 97.5))],
    }


def _boot_wnut(pc_list, pb_list, gold_ids, sent_offsets, conll_labels, wnut_labels, n_boot, seed):
    n_s = len(sent_offsets) - 1
    # Map every sentence to shared BIO strings ("O", "B-PER", "I-PER", ...) for fast seqeval bootstrap!
    def _to_sh_bio(ids, names):
        out = []
        for x in ids:
            nm = names[int(x)]
            sh = shared_label(nm)
            if sh == "O":
                out.append("O")
            else:
                pref = nm[:2] if nm.startswith(("B-", "I-")) else "B-"
                out.append(pref + sh)
        return out
    g_seq = [_to_sh_bio(gold_ids[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy(), wnut_labels) for i in range(n_s)]
    c_seq = [[_to_sh_bio(p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy(), conll_labels) for i in range(n_s)] for p in pc_list]
    b_seq = [[_to_sh_bio(p[int(sent_offsets[i]):int(sent_offsets[i + 1])].numpy(), conll_labels) for i in range(n_s)] for p in pb_list]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_s, size=n_s)
        gt = [g_seq[i] for i in idx]
        fc = np.mean([seqeval_f1(gt, [c_seq[s][i] for i in idx]) for s in range(len(pc_list))])
        fb = np.mean([seqeval_f1(gt, [b_seq[s][i] for i in idx]) for s in range(len(pb_list))])
        diffs[b] = fc - fb
    return {"diff_mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def run_partB_train_eval(split_dir, report_dir, cfg):
    """Run mandatory feature sanity checks, then train 10 conditions x 3 seeds x 30 epochs and evaluate."""
    t0 = time.monotonic()
    split_dir, report_dir = Path(split_dir), Path(report_dir)
    device = cfg.runtime.device
    ebsz = int(cfg.partB.eval_batch_tokens)
    seeds = [int(s) for s in cfg.partB.seeds]
    n_boot = int(cfg.partB.bootstrap_resamples)

    idx_obj = torch.load(split_dir / "partB_index.pt", map_location="cpu", weights_only=False)
    conll_labels = list(idx_obj["conll_labels"])
    wnut_labels = idx_obj["wnut_labels"]

    splits = {}
    for sp in ("conll_train", "conll_dev", "conll_test", "nrb", "wts", "wnut_test"):
        fp = split_dir / f"{sp}.pt"
        if fp.exists():
            splits[sp] = torch.load(fp, map_location="cpu", weights_only=False)

    # MANDATORY pre-training sanity checks (halts with RuntimeError if violated!)
    sanity = run_feature_sanity_checks(splits["conll_dev"], report_dir)

    cond_results, loss_histories, preds_cache = {}, {}, {}
    gold_nrb, gold_wts = None, None

    for cname, clabel in CONDITIONS:
        tc = time.monotonic()
        x_tr = build_hidden_condition(splits["conll_train"], cname)
        x_dv = build_hidden_condition(splits["conll_dev"], cname)
        x_te = build_hidden_condition(splits["conll_test"], cname)
        x_nrb = build_hidden_condition(splits["nrb"], cname) if "nrb" in splits else None
        x_wts = build_hidden_condition(splits["wts"], cname) if "wts" in splits else None
        x_wnut = build_hidden_condition(splits["wnut_test"], cname) if "wnut_test" in splits else None

        hists, dev_f1s, test_f1s = [], [], []
        nrb_u, nrb_a, nrb_c = [], [], []
        wts_u, wts_a, wts_c = [], [], []
        wnut_sf, wnut_mf = [], []
        pc = {"conll_test": [], "nrb_u": [], "nrb_c": [], "wts_u": [], "wts_c": [], "wnut": []}

        for s in seeds:
            model, hist = _train_mlp_30ep(
                x_tr, splits["conll_train"]["labels"], x_dv, splits["conll_dev"]["labels"],
                splits["conll_dev"]["sent_offsets"], conll_labels, cfg, seed=s,
            )
            hists.append(hist); dev_f1s.append(hist["best_dev_f1"])

            pr_te = _predict_logits(model, x_te, device, ebsz).argmax(-1)
            pc["conll_test"].append(pr_te)
            yt, yp = _decode_conll(pr_te, splits["conll_test"]["labels"], splits["conll_test"]["sent_offsets"], conll_labels)
            test_f1s.append(float(seqeval_f1(yt, yp)))

            if x_nrb is not None:
                ev = _eval_nrb_wts(_predict_logits(model, x_nrb, device, ebsz), splits["nrb"]["labels"], conll_labels)
                gold_nrb = ev["gold"]
                pc["nrb_u"].append(ev["pred_u"]); pc["nrb_c"].append(ev["pred_c"])
                nrb_u.append(ev["unconstrained"]["macro_f1"]); nrb_a.append(ev["unconstrained"]["accuracy"])
                nrb_c.append(ev["constrained_3way"]["macro_f1"])

            if x_wts is not None:
                ev = _eval_nrb_wts(_predict_logits(model, x_wts, device, ebsz), splits["wts"]["labels"], conll_labels)
                gold_wts = ev["gold"]
                pc["wts_u"].append(ev["pred_u"]); pc["wts_c"].append(ev["pred_c"])
                wts_u.append(ev["unconstrained"]["macro_f1"]); wts_a.append(ev["unconstrained"]["accuracy"])
                wts_c.append(ev["constrained_3way"]["macro_f1"])

            if x_wnut is not None and wnut_labels is not None:
                ev = _eval_wnut_shared(
                    _predict_logits(model, x_wnut, device, ebsz), splits["wnut_test"]["labels"],
                    splits["wnut_test"]["sent_offsets"], conll_labels, wnut_labels,
                )
                pc["wnut"].append(ev["pred_ids"])
                wnut_sf.append(ev["shared_span_f1"]); wnut_mf.append(ev["shared_entity_macro_f1"])

        loss_histories[cname] = hists
        preds_cache[cname] = pc
        cond_results[cname] = {
            "label": clabel,
            "conll_dev_f1_mean": float(np.mean(dev_f1s)), "conll_dev_f1_std": float(np.std(dev_f1s)),
            "conll_test_f1_mean": float(np.mean(test_f1s)), "conll_test_f1_std": float(np.std(test_f1s)),
            "nrb_macro_f1_mean": float(np.mean(nrb_u)) if nrb_u else float("nan"),
            "nrb_macro_f1_std": float(np.std(nrb_u)) if nrb_u else float("nan"),
            "nrb_acc_mean": float(np.mean(nrb_a)) if nrb_a else float("nan"),
            "nrb_con3_f1_mean": float(np.mean(nrb_c)) if nrb_c else float("nan"),
            "wts_macro_f1_mean": float(np.mean(wts_u)) if wts_u else float("nan"),
            "wts_macro_f1_std": float(np.std(wts_u)) if wts_u else float("nan"),
            "wts_acc_mean": float(np.mean(wts_a)) if wts_a else float("nan"),
            "wts_con3_f1_mean": float(np.mean(wts_c)) if wts_c else float("nan"),
            "wnut_span_f1_mean": float(np.mean(wnut_sf)) if wnut_sf else float("nan"),
            "wnut_span_f1_std": float(np.std(wnut_sf)) if wnut_sf else float("nan"),
            "wnut_entity_f1_mean": float(np.mean(wnut_mf)) if wnut_mf else float("nan"),
            "best_epochs": [h["best_epoch"] for h in hists],
            "final_train_loss_mean": float(np.mean([h["train_loss_per_epoch"][-1] for h in hists])),
            "best_val_loss_mean": float(np.mean([min(h["val_loss_per_epoch"]) for h in hists])),
        }
        print(
            f"[PART-B:{cname}] CoNLL={cond_results[cname]['conll_test_f1_mean']:.4f} "
            f"NRB={cond_results[cname]['nrb_macro_f1_mean']:.4f} "
            f"WTS={cond_results[cname]['wts_macro_f1_mean']:.4f} "
            f"WNUT={cond_results[cname]['wnut_span_f1_mean']:.4f} ({time.monotonic() - tc:.1f}s)",
            flush=True,
        )

    # Paired sentence bootstrap 95% CIs vs baseline
    paired = {}
    bp = preds_cache["baseline"]
    for cname, _ in CONDITIONS:
        if cname == "baseline":
            continue
        pc = preds_cache[cname]
        entry = {
            "conll_test": _boot_conll(
                pc["conll_test"], bp["conll_test"],
                splits["conll_test"]["labels"], splits["conll_test"]["sent_offsets"],
                conll_labels, n_boot=min(n_boot, 500), seed=int(cfg.seed) + 601,
            ),
        }
        if gold_nrb is not None:
            entry["nrb"] = _boot_nrb(gold_nrb, pc["nrb_u"], bp["nrb_u"], n_boot=n_boot, seed=int(cfg.seed) + 602)
            entry["nrb_con3"] = _boot_nrb(gold_nrb, pc["nrb_c"], bp["nrb_c"], n_boot=n_boot, seed=int(cfg.seed) + 603)
        if gold_wts is not None:
            entry["wts"] = _boot_nrb(gold_wts, pc["wts_u"], bp["wts_u"], n_boot=n_boot, seed=int(cfg.seed) + 604)
            entry["wts_con3"] = _boot_nrb(gold_wts, pc["wts_c"], bp["wts_c"], n_boot=n_boot, seed=int(cfg.seed) + 605)
        if pc["wnut"] and wnut_labels is not None:
            entry["wnut_test"] = _boot_wnut(
                pc["wnut"], bp["wnut"],
                splits["wnut_test"]["labels"], splits["wnut_test"]["sent_offsets"],
                conll_labels, wnut_labels, n_boot=min(n_boot, 500), seed=int(cfg.seed) + 606,
            )
        paired[cname] = entry

    hist_path = report_dir / "partB_loss_histories.json"
    atomic_json_save(loss_histories, hist_path)

    return {
        "extract_summary": idx_obj["summary"],
        "tagger_spec": {"name": "MLPTagger", "layer": 12, "hidden": int(cfg.partB.hidden), "dropout": float(cfg.partB.dropout), "epochs": int(cfg.partB.epochs), "lr": float(cfg.partB.lr), "weight_decay": float(cfg.partB.weight_decay)},
        "feature_sanity": sanity,
        "seeds": seeds,
        "conditions": cond_results,
        "paired_bootstrap_vs_baseline": paired,
        "loss_histories_path": str(hist_path),
        "elapsed_seconds": float(time.monotonic() - t0),
    }, loss_histories
