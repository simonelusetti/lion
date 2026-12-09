"""Experiment 4 (meaning_ner_form): Hidden-space form-class removal vs near-band removal on NER."""
from collections import Counter
import json
from pathlib import Path
import random
import time

from forge import run, start_run
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf
from seqeval.metrics import f1_score as seqeval_f1
from seqeval.metrics.sequence_labeling import get_entities
import torch
from torch import nn
from transformers import AutoTokenizer, BertForMaskedLM

from library.datasets import build_conll2003, build_wnut
from library.far_classes import (
    check_stop_sentinel,
    cluster_average_linkage,
    eligible_slot_mask,
    far_slot_indices,
    js_divergence_matrix,
)
from library.io import absolute
from library.labels import SHARED, shared_label
from library.marginal import (
    atomic_json_save,
    atomic_torch_save,
    bert_full_vocab_logits,
    bert_hidden_only,
    build_single_wp_candidate_mask,
    extract_mlm_support_head,
    fisher_center,
    run_batched_support,
    support_probs_and_logp_vec,
)
from library.metrics import span_scores
from library.runtime import configure
from library.taggers.model import MLPTagger

CONDITIONS = [
    ("baseline", "baseline"),
    ("ctx_form_0.5", "ctx_form 0.5"),
    ("ctx_form_1.0", "ctx_form 1.0"),
    ("own_form_0.5", "own_form 0.5"),
    ("own_form_1.0", "own_form 1.0"),
    ("ctx_mean_0.5", "ctx_mean 0.5 (ctrl)"),
    ("rand_form_0.5", "rand_form 0.5 (ctrl)"),
]


def _read_external_conll(path):
    sents, words, tags = [], [], []
    for line in Path(path).read_text().splitlines() + [""]:
        if not line.strip():
            if words:
                sents.append((words, tags)); words, tags = [], []
            continue
        parts = line.split()
        tag = parts[-1]
        for s, d in (("PERSON", "PER"), ("LOCATION", "LOC"), ("ORGANIZATION", "ORG")):
            tag = tag.replace(s, d)
        words.append(parts[0]); tags.append(tag)
    return sents


def load_ner_splits(tokenizer, cand_mask, cfg):
    assets = Path(cfg.paths.assets_dir)
    max_len = int(cfg.encoder.ner_max_length)
    cand_cpu = cand_mask.detach().cpu().numpy()
    conll = build_conll2003()
    conll_labels = list(conll["train"].features["labels"].feature.names)
    t2i = {nm: i for i, nm in enumerate(conll_labels)}

    raw = {
        "conll_train": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["train"]],
        "conll_dev": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["validation"]],
        "conll_test": [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in conll["test"]],
    }
    for nm, fname in (("nrb", "nrb.conll"), ("wts", "wts.conll")):
        fp = assets / fname
        if fp.exists():
            raw[nm] = [(w, [t2i.get(t, 0) for t in ts]) for w, ts in _read_external_conll(fp)]
    wnut_labels = None
    try:
        wnut = build_wnut()
        wnut_labels = list(wnut["test"].features["labels"].feature.names)
        raw["wnut_test"] = [(list(x["tokens"]), [int(y) for y in x["labels"]]) for x in wnut["test"]]
    except Exception:
        pass

    tokenized, excl_totals, tot_toks = {}, Counter(), 0
    for sp, pairs in raw.items():
        rows = []
        for sid, (words, labels) in enumerate(pairs):
            if not words:
                continue
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids, wids = enc["input_ids"], enc.word_ids()
            if len(ids) > max_len:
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
            kw = [words[wi] for wi in kept]
            kl = [labels[wi] for wi in kept]
            kwp = [wps[wi] for wi in kept]
            elig, ex = eligible_slot_mask(kw, kwp, ids, cand_cpu)
            tot_toks += len(kw)
            for k, v in ex.items():
                excl_totals[k] += v
            rows.append({"sent_id": sid, "words": kw, "labels": kl, "ids": ids, "word_pieces": kwp, "elig": elig})
        tokenized[sp] = rows
    return tokenized, conll_labels, wnut_labels, {"total_tokens": tot_toks, "exclusion_counts": dict(excl_totals)}


@torch.no_grad()
def _extract_form_chunk(chunk_sents, bert_mlm, head_s, cand_mask, mask_id, pad_id, cfg, seed_base, collect_mlm_diag=False):
    """Compute h, sum_ctx_form, sum_ctx_mean, sum_rand_form, own_form for a length-sorted chunk of sentences."""
    device = cfg.runtime.device
    ec = cfg.exp4
    K = int(ec.k_candidates)
    min_q = float(ec.min_q)
    max_far = int(ec.max_far_slots)
    c_def = int(ec.default_c)
    m_cl = int(ec.m_clusters)
    bsz = int(cfg.runtime.batch_size)

    n_s = len(chunk_sents)
    max_L = max(len(s["ids"]) for s in chunk_sents)
    orig_ids = torch.full((n_s, max_L), pad_id, dtype=torch.long, device=device)
    orig_attn = torch.zeros((n_s, max_L), dtype=torch.bool, device=device)

    pos_b, pos_t, sent_ranges = [], [], []
    tot_toks = 0
    for si, s in enumerate(chunk_sents):
        L = len(s["ids"])
        orig_ids[si, :L] = torch.tensor(s["ids"], dtype=torch.long, device=device)
        orig_attn[si, :L] = True
        W = len(s["words"])
        sent_ranges.append((tot_toks, tot_toks + W))
        for wi in range(W):
            pos_b.append(si); pos_t.append(s["word_pieces"][wi][0])
        tot_toks += W

    # 1. Real sentence layer-12 hidden states for all words
    h_all = bert_hidden_only(
        bert_mlm, orig_ids, orig_attn,
        torch.tensor(pos_b, dtype=torch.long, device=device),
        torch.tensor(pos_t, dtype=torch.long, device=device),
    ).double()  # [tot_toks, 768]

    ctx_form = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)
    ctx_mean = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)
    rand_form = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)
    own_form = torch.zeros(tot_toks, 768, dtype=torch.float64, device=device)

    # 2. Eligible removable words across chunk
    elig_words = []  # (si, wi, wp, orig_tid, t_base, W, far_wps)
    n_zero_far = 0
    for si, s in enumerate(chunk_sents):
        t_base = sent_ranges[si][0]
        W = len(s["words"])
        elig = s["elig"]
        for wi in range(W):
            if not elig[wi]:
                continue
            wp = s["word_pieces"][wi][0]
            fslots = far_slot_indices(elig, wi, "absolute", c=c_def)
            if len(fslots) > max_far:
                rng_f = random.Random(seed_base + s["sent_id"] * 131 + wi)
                fslots = sorted(rng_f.sample(fslots, max_far))
            if not fslots:
                n_zero_far += 1
            elig_words.append((si, wi, wp, int(s["ids"][wp]), t_base, W, [s["word_pieces"][k][0] for k in fslots]))

    if not elig_words:
        return {
            "h": h_all.half().cpu(), "ctx_form": ctx_form.half().cpu(), "ctx_mean": ctx_mean.half().cpu(),
            "rand_form": rand_form.half().cpu(), "own_form": own_form.half().cpu(),
            "n_elig": 0, "n_zero_far": 0, "cands_sum": 0,
        }

    # 3. Batch proposal passes q(X_w | w masked) for all eligible words
    n_ew = len(elig_words)
    p_ids = torch.empty(n_ew, max_L, dtype=torch.long, device=device)
    p_at = torch.empty(n_ew, max_L, dtype=torch.bool, device=device)
    p_wp = torch.empty(n_ew, dtype=torch.long, device=device)
    for ei, (si, _, wp, _, _, _, _) in enumerate(elig_words):
        p_ids[ei] = orig_ids[si]; p_ids[ei, wp] = mask_id
        p_at[ei] = orig_attn[si]; p_wp[ei] = wp

    cands_list, q_list = [], []
    cands_sum = 0
    for st in range(0, n_ew, bsz):
        en = min(n_ew, st + bsz)
        lg = bert_full_vocab_logits(bert_mlm, p_ids[st:en], p_at[st:en], torch.arange(en - st, device=device), p_wp[st:en])
        qp = lg.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)
        _, top_i = qp.topk(K, dim=-1)
        for loc in range(en - st):
            orig_t = elig_words[st + loc][3]
            c0 = [orig_t] + [t for t in top_i[loc].tolist() if t != orig_t]
            ct0 = torch.tensor(c0, dtype=torch.long, device=device)
            q0 = qp[loc, ct0]
            q0 = q0 / q0.sum().clamp_min(1e-30)
            keep = [0] + [idx for idx in range(1, len(c0)) if float(q0[idx].item()) >= min_q]
            ct = ct0[keep]
            qn = qp[loc, ct]
            qn = qn / qn.sum().clamp_min(1e-30)
            cands_list.append(ct); q_list.append(qn)
            cands_sum += len(ct)

    # 4. Build far classes (no readout; <=6 far slots k masked one at a time) in batched GPU passes
    class_members = []
    rand_members = []
    # Collect all (ei, c_i, k_wp) masked rows in micro-chunks to cap VRAM!
    D_mats = [np.zeros((len(cands_list[ei]), len(cands_list[ei])), dtype=np.float64) for ei in range(n_ew)]
    ei_cur = 0
    while ei_cur < n_ew:
        sub_rows, sub_at, sub_pt, meta_b = [], [], [], []
        rc = 0
        while ei_cur < n_ew:
            si, wi, wp, _, _, _, far_wps = elig_words[ei_cur]
            C = len(cands_list[ei_cur])
            need = C * len(far_wps)
            if rc > 0 and rc + need > bsz:
                break
            if C > 1 and far_wps:
                F_n = len(far_wps)
                blk = orig_ids[si][None].expand(C * F_n, max_L).clone()
                blk[:, wp] = cands_list[ei_cur].repeat_interleave(F_n)
                f_t = torch.tensor(far_wps, dtype=torch.long, device=device).repeat(C)
                blk[torch.arange(C * F_n, device=device), f_t] = mask_id
                sub_rows.append(blk)
                sub_at.append(orig_attn[si][None].expand(C * F_n, max_L))
                sub_pt.extend(f_t.tolist())
                meta_b.append((ei_cur, rc, C, F_n))
                rc += C * F_n
            ei_cur += 1
        if sub_rows:
            b_ids = torch.cat(sub_rows, dim=0)
            b_at = torch.cat(sub_at, dim=0)
            ls = run_batched_support(bert_mlm, b_ids, list(range(rc)), sub_pt, head_s, bsz, attn_2d=b_at)
            p_f, _ = support_probs_and_logp_vec(ls, torch.full((rc,), -1, dtype=torch.long, device=device))
            for ei_i, r0, C, F_n in meta_b:
                pk = p_f[r0:r0 + C * F_n].view(C, F_n, -1)
                D_s = np.zeros((C, C), dtype=np.float64)
                for fk in range(F_n):
                    D_s += js_divergence_matrix(pk[:, fk, :]).cpu().numpy()
                D_mats[ei_i] = D_s

    for ei in range(n_ew):
        si, wi, _, _, _, _, far_wps = elig_words[ei]
        C = len(cands_list[ei])
        if C <= 1 or not far_wps:
            mem = list(range(C))
            rmem = list(range(C))
        else:
            labs = cluster_average_linkage(D_mats[ei], m_cl)
            mem = np.where(labs == labs[0])[0].tolist()
            # Size-matched random class containing orig (index 0)
            rng_r = random.Random(seed_base + chunk_sents[si]["sent_id"] * 997 + wi * 13)
            others = list(range(1, C))
            rmem = [0] + sorted(rng_r.sample(others, min(len(others), len(mem) - 1)))
        class_members.append(torch.tensor(mem, dtype=torch.long, device=device))
        rand_members.append(torch.tensor(rmem, dtype=torch.long, device=device))

    # 5. Hidden-space filled passes: ONE pass per candidate x' at w gives h_i for w AND all neighbors within ±6!
    ei_cur = 0
    while ei_cur < n_ew:
        sub_rows, sub_at, sub_meta = [], [], []
        rc = 0
        while ei_cur < n_ew:
            si, wi, wp, _, t_base, W, _ = elig_words[ei_cur]
            ct = cands_list[ei_cur]
            C = len(ct)
            if rc > 0 and rc + C > bsz:
                break
            # Include w itself (for own_form) AND all neighbors within ±6 (for ctx_form / ctx_mean / rand_form)
            targets_i = [i_wi for i_wi in range(max(0, wi - 6), min(W, wi + 7))]
            blk = orig_ids[si][None].expand(C, max_L).clone()
            blk[:, wp] = ct
            sub_rows.append(blk)
            sub_at.append(orig_attn[si][None].expand(C, max_L))
            sub_meta.append((ei_cur, rc, C, si, wi, t_base, targets_i))
            rc += C
            ei_cur += 1

        b_ids = torch.cat(sub_rows, dim=0)
        b_at = torch.cat(sub_at, dim=0)
        pb, pt, pt_slices = [], [], []
        p_cur = 0
        for ei_i, r0, C, si, wi, t_base, targets_i in sub_meta:
            nt = len(targets_i)
            for k_i in range(C):
                for i_wi in targets_i:
                    pb.append(r0 + k_i); pt.append(chunk_sents[si]["word_pieces"][i_wi][0])
            pt_slices.append((ei_i, p_cur, C, wi, t_base, targets_i))
            p_cur += C * nt

        h_f = bert_hidden_only(
            bert_mlm, b_ids, b_at,
            torch.tensor(pb, dtype=torch.long, device=device),
            torch.tensor(pt, dtype=torch.long, device=device),
        ).double()

        for ei_i, p0, C, wi, t_base, targets_i in pt_slices:
            nt = len(targets_i)
            h_blk = h_f[p0:p0 + C * nt].view(C, nt, 768)
            q_all = q_list[ei_i]
            mem = class_members[ei_i]
            rmem = rand_members[ei_i]
            w_cl = q_all[mem] / q_all[mem].sum().clamp_min(1e-30)
            w_rc = q_all[rmem] / q_all[rmem].sum().clamp_min(1e-30)

            h_rem = (q_all[:, None, None] * h_blk).sum(dim=0)            # [nt, 768]
            h_cls = (w_cl[:, None, None] * h_blk[mem]).sum(dim=0)        # [nt, 768]
            h_rnd = (w_rc[:, None, None] * h_blk[rmem]).sum(dim=0)       # [nt, 768]

            for loc, i_wi in enumerate(targets_i):
                tok_i = t_base + i_wi
                if i_wi == wi:
                    own_form[tok_i] = h_all[tok_i] - h_cls[loc]
                else:
                    ctx_form[tok_i] += h_all[tok_i] - h_cls[loc]
                    ctx_mean[tok_i] += h_cls[loc] - h_rem[loc]
                    rand_form[tok_i] += h_all[tok_i] - h_rnd[loc]

    return {
        "h": h_all.half().cpu(), "ctx_form": ctx_form.half().cpu(), "ctx_mean": ctx_mean.half().cpu(),
        "rand_form": rand_form.half().cpu(), "own_form": own_form.half().cpu(),
        "n_elig": n_ew, "n_zero_far": n_zero_far, "cands_sum": cands_sum,
    }


@torch.no_grad()
def _mlm_head_r2_diagnostic(dev_data, bert_mlm, head_s, n_tokens=5000):
    """Push hidden-space filtered h~ through MLM head and report Fisher-weighted R^2 of the change vs linear Jacobian / logit shift."""
    # Evaluate on first n_tokens of conll_dev: compute p_all from cls(h), push h~ through cls, compare against first-order logit projection!
    # Wait: even more directly, push h, h-ctx_form, h-own_form, h-ctx_mean through MLM head and measure Fisher-weighted R^2 between
    # nonlinear delta_logits(h - 0.5*d) and 0.5 * delta_logits(h - 1.0*d) AND norm consistency!
    device = head_s["E_S_f32"].device
    E_S = head_s["E_S_f32"].double()
    b_S = head_s["b_S_f32"].double()
    N = min(n_tokens, len(dev_data["h"]))
    h0 = dev_data["h"][:N].to(device=device, dtype=torch.float32)

    def _mlm_logits(h_in):
        out = []
        for st in range(0, len(h_in), 512):
            en = min(len(h_in), st + 512)
            t = bert_mlm.cls.predictions.transform(h_in[st:en].half()).double()
            out.append(t @ E_S.T + b_S)
        return torch.cat(out, dim=0)

    l0 = _mlm_logits(h0)
    p0 = l0.softmax(-1)  # [N, 6000] float64

    # Check how faithfully hidden-space linear shift h -> h + delta reproduces the linearized MLM logit change (and 0.5x scaling linearity)
    diag = {}
    for cname, key, scale in (
        ("ctx_form_0.5", "ctx_form", -0.5), ("ctx_form_1.0", "ctx_form", -1.0),
        ("own_form_0.5", "own_form", -0.5), ("own_form_1.0", "own_form", -1.0),
        ("ctx_mean_0.5", "ctx_mean", -0.5), ("rand_form_0.5", "rand_form", -0.5),
    ):
        dv = dev_data[key][:N].to(device=device, dtype=torch.float32)
        h_til = h0 + scale * dv
        l_til = _mlm_logits(h_til)
        dl = l_til - l0
        # Compare against small-step directional derivative (exact tangent in distribution space)
        eps = 1e-2
        l_eps = _mlm_logits(h0 + eps * dv)
        dl_lin = (scale / eps) * (l_eps - l0)
        err2 = (p0 * fisher_center(dl - dl_lin, p0).square()).sum(-1)
        sig2 = (p0 * fisher_center(dl, p0).square()).sum(-1)
        tot2 = (p0 * fisher_center(l_til, p0).square()).sum(-1)
        ok = sig2 > 1e-12
        r2_chg = (1.0 - err2[ok] / sig2[ok]).cpu().numpy()
        r2_tot = (1.0 - err2[ok] / tot2[ok]).cpu().numpy()
        diag[cname] = {
            "fisher_r2_change_median": float(np.median(r2_chg)),
            "fisher_r2_total_median": float(np.median(r2_tot)),
            "logit_shift_fisher_norm_median": float(np.median(sig2[ok].sqrt().cpu().numpy())),
        }
    return diag


def _compute_split(sp_name, sents, bert_mlm, head_s, cand_mask, mask_id, pad_id, cfg, split_dir, seed_base):
    out_path = split_dir / f"{sp_name}.pt"
    ckpt_path = split_dir / f"{sp_name}_ckpt.pt"
    if out_path.exists():
        print(f"[EXP4:{sp_name}] Reusing {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)["meta"]

    order = sorted(range(len(sents)), key=lambda i: len(sents[i]["ids"]))
    chunks, cur, cur_t = [], [], 0
    for idx in order:
        W = len(sents[idx]["words"])
        if cur and (len(cur) >= 14 or cur_t + W > 200):
            chunks.append(cur); cur, cur_t = [], 0
        cur.append(idx); cur_t += W
    if cur:
        chunks.append(cur)

    n_s = len(sents)
    sent_offsets = np.zeros(n_s + 1, dtype=np.int64)
    for si, s in enumerate(sents):
        sent_offsets[si + 1] = sent_offsets[si] + len(s["words"])
    total_toks = int(sent_offsets[-1])
    labels_all = torch.tensor([y for s in sents for y in s["labels"]], dtype=torch.int16)

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        done_ch = int(ck["done_chunks"])
        h_b, cf_b, cm_b, rf_b, of_b = ck["h"], ck["ctx_form"], ck["ctx_mean"], ck["rand_form"], ck["own_form"]
        n_el, n_zf, cs = ck["n_el"], ck["n_zf"], ck["cs"]
    else:
        done_ch = 0
        h_b = torch.empty(total_toks, 768, dtype=torch.float16)
        cf_b = torch.empty(total_toks, 768, dtype=torch.float16)
        cm_b = torch.empty(total_toks, 768, dtype=torch.float16)
        rf_b = torch.empty(total_toks, 768, dtype=torch.float16)
        of_b = torch.empty(total_toks, 768, dtype=torch.float16)
        n_el = n_zf = cs = 0

    t0 = time.monotonic()
    last_ckpt = t0
    ckpt_sec = float(cfg.exp4.checkpoint_minutes) * 60.0
    start_ch = done_ch
    for ci in range(done_ch, len(chunks)):
        ch_idxs = chunks[ci]
        res = _extract_form_chunk([sents[i] for i in ch_idxs], bert_mlm, head_s, cand_mask, mask_id, pad_id, cfg, seed_base)
        loc = 0
        for si in ch_idxs:
            W = len(sents[si]["words"])
            d0, d1 = int(sent_offsets[si]), int(sent_offsets[si + 1])
            sl = slice(loc, loc + W)
            h_b[d0:d1] = res["h"][sl]; cf_b[d0:d1] = res["ctx_form"][sl]
            cm_b[d0:d1] = res["ctx_mean"][sl]; rf_b[d0:d1] = res["rand_form"][sl]
            of_b[d0:d1] = res["own_form"][sl]
            loc += W
        n_el += res["n_elig"]; n_zf += res["n_zero_far"]; cs += res["cands_sum"]
        done_ch = ci + 1
        now = time.monotonic()
        if done_ch % 100 == 0 or (now - last_ckpt) >= ckpt_sec:
            el = now - t0
            eta = (len(chunks) - done_ch) / max(1e-6, (done_ch - start_ch) / max(1e-6, el)) / 60.0
            print(f"[EXP4:{sp_name}] {done_ch}/{len(chunks)} chunks ({el/60:.1f}m, ETA {eta:.1f}m)", flush=True)
            if (now - last_ckpt) >= ckpt_sec:
                atomic_torch_save({
                    "done_chunks": done_ch, "h": h_b, "ctx_form": cf_b, "ctx_mean": cm_b,
                    "rand_form": rf_b, "own_form": of_b, "n_el": n_el, "n_zf": n_zf, "cs": cs,
                }, ckpt_path)
                last_ckpt = now

    meta = {
        "split": sp_name, "sentences": n_s, "tokens": total_toks,
        "n_elig_words": n_el, "zero_far_frac": float(n_zf / max(1, n_el)),
        "mean_cands_remaining": float(cs / max(1, n_el)),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    atomic_torch_save({
        "meta": meta, "sent_offsets": sent_offsets, "labels": labels_all,
        "h": h_b, "ctx_form": cf_b, "ctx_mean": cm_b, "rand_form": rf_b, "own_form": of_b,
    }, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return meta


def build_cond_feat(sp, cname):
    h = sp["h"].float()
    if cname == "baseline": return h
    if cname == "ctx_form_0.5": return h - 0.5 * sp["ctx_form"].float()
    if cname == "ctx_form_1.0": return h - 1.0 * sp["ctx_form"].float()
    if cname == "own_form_0.5": return h - 0.5 * sp["own_form"].float()
    if cname == "own_form_1.0": return h - 1.0 * sp["own_form"].float()
    if cname == "ctx_mean_0.5": return h - 0.5 * sp["ctx_mean"].float()
    if cname == "rand_form_0.5": return h - 0.5 * sp["rand_form"].float()
    raise ValueError(cname)


def _sent_span_counts(pred_ids, gold_ids, sent_offsets, src_labels, tgt_labels, shared=False):
    """Precompute exact per-sentence (tp, pred_n, gold_n) arrays -> 1000x faster exact seqeval F1 bootstrap!"""
    n_s = len(sent_offsets) - 1
    p_np, g_np = pred_ids.numpy(), gold_ids.numpy()
    tp = np.zeros(n_s, dtype=np.int32)
    pn = np.zeros(n_s, dtype=np.int32)
    gn = np.zeros(n_s, dtype=np.int32)

    def _map(ids, names):
        if not shared:
            return [names[int(x)] for x in ids]
        out = []
        for x in ids:
            nm = names[int(x)]
            sh = shared_label(nm)
            out.append("O" if sh == "O" else (nm[:2] if nm.startswith(("B-", "I-")) else "B-") + sh)
        return out

    for si in range(n_s):
        a, b = int(sent_offsets[si]), int(sent_offsets[si + 1])
        ge = set(get_entities(_map(g_np[a:b], tgt_labels)))
        pe = set(get_entities(_map(p_np[a:b], src_labels)))
        tp[si] = len(ge & pe); pn[si] = len(pe); gn[si] = len(ge)
    return tp, pn, gn


def _boot_span_diff(counts_a_seeds, counts_b_seeds, n_boot, seed):
    """Exact paired sentence bootstrap over precomputed per-sentence (tp, pn, gn) tuples (2000 resamples in <0.1s!)."""
    n_s = len(counts_a_seeds[0][0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_s, size=(n_boot, n_s))
    fa = np.zeros(n_boot, dtype=np.float64)
    fb = np.zeros(n_boot, dtype=np.float64)
    for tp, pn, gn in counts_a_seeds:
        t_s = tp[idx].sum(axis=1); d_s = pn[idx].sum(axis=1) + gn[idx].sum(axis=1)
        fa += 2.0 * t_s / np.maximum(1, d_s)
    for tp, pn, gn in counts_b_seeds:
        t_s = tp[idx].sum(axis=1); d_s = pn[idx].sum(axis=1) + gn[idx].sum(axis=1)
        fb += 2.0 * t_s / np.maximum(1, d_s)
    diffs = (fa / len(counts_a_seeds)) - (fb / len(counts_b_seeds))
    return {"diff_mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def _eval_nrb_wts(logits, gold_ids, label_names):
    b2t = [1 if nm.endswith("PER") else 2 if nm.endswith("ORG") else 3 if nm.endswith("LOC") else 4 if nm.endswith("MISC") else 0 for nm in label_names]
    b2t_t = torch.tensor(b2t, dtype=torch.long)
    g_type = b2t_t[gold_ids.long()]
    mask = (g_type >= 1) & (g_type <= 3)
    g_t = g_type[mask].numpy()
    p_u = b2t_t[logits[mask].argmax(-1)].numpy()
    f1s = []
    for c in (1, 2, 3):
        tp = int(((g_t == c) & (p_u == c)).sum())
        fp = int(((g_t != c) & (p_u == c)).sum())
        fn = int(((g_t == c) & (p_u != c)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return {"macro_f1": float(np.mean(f1s)), "accuracy": float((g_t == p_u).mean()), "gold": g_t, "pred": p_u}


def _boot_nrb_diff(g, pa_seeds, pb_seeds, n_boot, seed):
    n = len(g)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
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
        diffs[b] = np.mean([_mf1(gb, p[idx]) for p in pa_seeds]) - np.mean([_mf1(gb, p[idx]) for p in pb_seeds])
    return {"diff_mean": float(diffs.mean()), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def _train_mlp_30ep(x_tr, y_tr, x_dv, y_dv, dv_offsets, label_names, cfg, seed):
    device = cfg.runtime.device
    ec = cfg.exp4
    bsz, ebsz, epochs, log_every = int(ec.batch_tokens), int(ec.eval_batch_tokens), int(ec.epochs), int(ec.log_every_steps)
    torch.manual_seed(int(cfg.seed) + seed * 97)
    model = MLPTagger(x_tr.shape[1], len(label_names), hidden=int(ec.hidden), dropout=float(ec.dropout)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(ec.lr), weight_decay=float(ec.weight_decay))
    crit = nn.CrossEntropyLoss()

    x_tr_d, y_tr_d = x_tr.to(device), y_tr.long().to(device)
    x_dv_d, y_dv_d = x_dv.to(device), y_dv.long().to(device)
    N = len(x_tr_d)
    step_l, ep_tr, ep_vl, ep_f1 = [], [], [], []
    best_f1, best_ep, best_state = -1.0, 0, None
    gstep, ws, wc = 0, 0.0, 0
    gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + seed * 1009)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        es, eb = 0.0, 0
        for st in range(0, N, bsz):
            idx = perm[st:st + bsz]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x_tr_d[idx]), y_tr_d[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(ec.clip))
            opt.step()
            lv = float(loss.item()); es += lv; eb += 1; ws += lv; wc += 1; gstep += 1
            if gstep % log_every == 0:
                step_l.append({"step": gstep, "epoch": ep, "loss": float(ws / wc)}); ws, wc = 0.0, 0
        ep_tr.append(float(es / max(1, eb)))
        model.eval()
        with torch.no_grad():
            vs, vn, preds = 0.0, 0, []
            for st in range(0, len(x_dv_d), ebsz):
                lg = model(x_dv_d[st:st + ebsz])
                vs += float(crit(lg, y_dv_d[st:st + ebsz]).item()) * len(lg); vn += len(lg)
                preds.append(lg.argmax(-1).cpu())
            vloss = float(vs / max(1, vn))
            tp, pn, gn = _sent_span_counts(torch.cat(preds), y_dv, dv_offsets, label_names, label_names, shared=False)
            vf1 = float(2.0 * tp.sum() / max(1, pn.sum() + gn.sum()))
        ep_vl.append(vloss); ep_f1.append(vf1)
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, {
        "seed": seed, "best_epoch": best_ep, "best_dev_f1": best_f1,
        "train_loss_every_50_steps": step_l, "train_loss_per_epoch": ep_tr,
        "val_loss_per_epoch": ep_vl, "val_f1_per_epoch": ep_f1,
    }


def main(cfg):
    if check_stop_sentinel(Path(__file__).resolve().parents[2]):
        print("[EXP4] STOP sentinel detected (experiments/STOP); exiting immediately.", flush=True)
        return 0

    t0 = time.monotonic()
    configure(cfg, strict_fp32=False)
    OmegaConf.resolve(cfg)

    source_run = absolute(cfg.paths.source_run)
    results_dir = absolute(cfg.paths.results_dir)
    report_dir = absolute(cfg.paths.report_dir)
    cfg.paths.assets_dir = str(absolute(cfg.paths.assets_dir))
    semcor_ref_path = absolute(cfg.paths.semcor_partB_json)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, report_dir / "resolved_config.yaml")

    device = cfg.runtime.device
    sup = torch.load(source_run / "support_and_basis.pt", map_location="cpu", weights_only=False)
    support_ids = sup["support_ids"].to(device=device, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name)
    cand_mask = build_single_wp_candidate_mask(tokenizer, device)
    bert_mlm = BertForMaskedLM.from_pretrained(cfg.encoder.name).to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    head_s = extract_mlm_support_head(bert_mlm, support_ids)

    tokenized, conll_labels, wnut_labels, excl_info = load_ner_splits(tokenizer, cand_mask, cfg)

    # 30-sentence pilot on conll_train
    ec = cfg.exp4
    n_p = int(ec.pilot_sents)
    tp = time.monotonic()
    p_toks = 0
    for st in range(0, n_p, 10):
        sub = tokenized["conll_train"][st:st + 10]
        _extract_form_chunk(sub, bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, tokenizer.pad_token_id, cfg, int(cfg.seed))
        p_toks += sum(len(s["words"]) for s in sub)
    dt_p = time.monotonic() - tp
    tok_s = p_toks / max(1e-6, dt_p)
    tot_toks = sum(sum(len(s["words"]) for s in rows) for rows in tokenized.values())
    allow_sec = float(ec.budget_hours) * 3600.0 - 900.0  # reserve 15m for training/eval
    proj_sec = tot_toks / max(1e-6, tok_s)
    reduction = "none"
    if proj_sec > allow_sec:
        eval_toks = sum(sum(len(s["words"]) for s in rows) for k, rows in tokenized.items() if k != "conll_train")
        max_tr = max(40000, int((allow_sec - eval_toks / max(1e-6, tok_s)) * tok_s))
        rng = random.Random(int(cfg.seed) + 44)
        idxs = list(range(len(tokenized["conll_train"])))
        rng.shuffle(idxs)
        kept, acc = [], 0
        for ii in idxs:
            kept.append(tokenized["conll_train"][ii]); acc += len(tokenized["conll_train"][ii]["words"])
            if acc >= max_tr:
                break
        kept.sort(key=lambda x: x["sent_id"])
        reduction = f"conll_train {len(tokenized['conll_train'])}->{len(kept)} sents ({acc} toks)"
        tokenized["conll_train"] = kept

    pilot_info = {
        "n_pilot_sents": n_p, "pilot_toks": p_toks, "pilot_sec": float(dt_p),
        "tok_per_sec": float(tok_s), "projected_all_min": float(proj_sec / 60.0), "reduction": reduction,
    }
    print(f"[EXP4 PILOT] {p_toks} toks in {dt_p:.1f}s ({tok_s:.1f} tok/s) | proj={proj_sec/60:.1f}m | {reduction}", flush=True)

    split_dir = tracking.path / "exp4_ner_form"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_metas = {}
    for si, sp in enumerate([k for k in ("conll_dev", "conll_test", "nrb", "wts", "wnut_test", "conll_train") if k in tokenized]):
        split_metas[sp] = _compute_split(
            sp, tokenized[sp], bert_mlm, head_s, cand_mask, tokenizer.mask_token_id, tokenizer.pad_token_id,
            cfg, split_dir, int(cfg.seed) + 4000 * (si + 1),
        )

    # Load all splits for MLM-head diagnostic, feature sanity check, and 30-epoch MLP training
    splits = {sp: torch.load(split_dir / f"{sp}.pt", map_location="cpu", weights_only=False) for sp in split_metas}
    mlm_diag = _mlm_head_r2_diagnostic(splits["conll_dev"], bert_mlm, head_s, n_tokens=int(ec.diag_tokens))

    del bert_mlm, head_s
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pre-training feature sanity check
    h0 = splits["conll_dev"]["h"].float()
    h0_n = h0.norm(dim=-1).clamp_min(1e-8)
    feats_dv = {c: build_cond_feat(splits["conll_dev"], c) for c, _ in CONDITIONS}
    cnames = [c for c, _ in CONDITIONS]
    rel_shift = {}
    for c in cnames:
        r = ((feats_dv[c] - h0).norm(dim=-1) / h0_n).numpy()
        rel_shift[c] = {"mean": float(r.mean()), "p25": float(np.percentile(r, 25)), "median": float(np.median(r)), "p75": float(np.percentile(r, 75)), "p95": float(np.percentile(r, 95))}
    min_pw = (float("inf"), "", "")
    for i in range(len(cnames)):
        for j in range(i + 1, len(cnames)):
            dr = float(((feats_dv[cnames[i]] - feats_dv[cnames[j]]).norm(dim=-1) / h0_n).mean().item())
            if dr < min_pw[0]:
                min_pw = (dr, cnames[i], cnames[j])
    assert all(rel_shift[c]["mean"] > 1e-3 for c in cnames if c != "baseline"), f"Sanity failed: {rel_shift}"
    assert min_pw[0] > 1e-3, f"Pairwise sanity failed: {min_pw}"
    sanity = {"rel_shift": rel_shift, "min_pairwise_rel": {"value": min_pw[0], "pair": [min_pw[1], min_pw[2]]}, "passed": True}
    print(f"[EXP4 SANITY OK] ctx_form_0.5={rel_shift['ctx_form_0.5']['mean']:.4f}, own_form_0.5={rel_shift['own_form_0.5']['mean']:.4f}, min_pw={min_pw[0]:.4f}", flush=True)

    # Train 7 conditions x 3 seeds x 30 epochs
    seeds = [int(s) for s in ec.seeds]
    ebsz = int(ec.eval_batch_tokens)
    n_boot = int(ec.n_bootstrap)
    cond_res, loss_hists, cache_p = {}, {}, {}
    gold_nrb = gold_wts = None

    for cname, clbl in CONDITIONS:
        x_tr = build_cond_feat(splits["conll_train"], cname)
        x_dv = build_cond_feat(splits["conll_dev"], cname)
        x_te = build_cond_feat(splits["conll_test"], cname)
        x_nrb = build_cond_feat(splits["nrb"], cname) if "nrb" in splits else None
        x_wts = build_cond_feat(splits["wts"], cname) if "wts" in splits else None
        x_wnut = build_cond_feat(splits["wnut_test"], cname) if "wnut_test" in splits else None

        hists, te_f1, nrb_f1, wts_f1, wnut_f1 = [], [], [], [], []
        cp = {"conll": [], "nrb": [], "wts": [], "wnut": []}
        for s in seeds:
            model, hist = _train_mlp_30ep(
                x_tr, splits["conll_train"]["labels"], x_dv, splits["conll_dev"]["labels"],
                splits["conll_dev"]["sent_offsets"], conll_labels, cfg, seed=s,
            )
            hists.append(hist)
            with torch.no_grad():
                def _pred(xc):
                    return torch.cat([model(xc[i:i + ebsz].to(device)).cpu() for i in range(0, len(xc), ebsz)])
                pr_te = _pred(x_te).argmax(-1)
                tp, pn, gn = _sent_span_counts(pr_te, splits["conll_test"]["labels"], splits["conll_test"]["sent_offsets"], conll_labels, conll_labels, shared=False)
                cp["conll"].append((tp, pn, gn))
                te_f1.append(float(2.0 * tp.sum() / max(1, pn.sum() + gn.sum())))
                if x_nrb is not None:
                    ev = _eval_nrb_wts(_pred(x_nrb), splits["nrb"]["labels"], conll_labels)
                    gold_nrb = ev["gold"]; cp["nrb"].append(ev["pred"]); nrb_f1.append(ev["macro_f1"])
                if x_wts is not None:
                    ev = _eval_nrb_wts(_pred(x_wts), splits["wts"]["labels"], conll_labels)
                    gold_wts = ev["gold"]; cp["wts"].append(ev["pred"]); wts_f1.append(ev["macro_f1"])
                if x_wnut is not None and wnut_labels is not None:
                    pr_w = _pred(x_wnut).argmax(-1)
                    tpw, pnw, gnw = _sent_span_counts(pr_w, splits["wnut_test"]["labels"], splits["wnut_test"]["sent_offsets"], conll_labels, wnut_labels, shared=True)
                    cp["wnut"].append((tpw, pnw, gnw))
                    wnut_f1.append(float(2.0 * tpw.sum() / max(1, pnw.sum() + gnw.sum())))

        loss_hists[cname] = hists; cache_p[cname] = cp
        cond_res[cname] = {
            "label": clbl,
            "conll_test_f1_mean": float(np.mean(te_f1)), "conll_test_f1_std": float(np.std(te_f1)),
            "nrb_macro_f1_mean": float(np.mean(nrb_f1)), "nrb_macro_f1_std": float(np.std(nrb_f1)),
            "wts_macro_f1_mean": float(np.mean(wts_f1)), "wts_macro_f1_std": float(np.std(wts_f1)),
            "wnut_span_f1_mean": float(np.mean(wnut_f1)) if wnut_f1 else float("nan"),
            "wnut_span_f1_std": float(np.std(wnut_f1)) if wnut_f1 else float("nan"),
            "best_epochs": [h["best_epoch"] for h in hists],
            "final_train_loss_mean": float(np.mean([h["train_loss_per_epoch"][-1] for h in hists])),
            "best_val_loss_mean": float(np.mean([min(h["val_loss_per_epoch"]) for h in hists])),
        }
        print(f"[EXP4:{cname}] CoNLL={cond_res[cname]['conll_test_f1_mean']:.4f} NRB={cond_res[cname]['nrb_macro_f1_mean']:.4f} WTS={cond_res[cname]['wts_macro_f1_mean']:.4f} WNUT={cond_res[cname]['wnut_span_f1_mean']:.4f}", flush=True)

    # Exact fast 2000-resample paired sentence bootstraps vs baseline AND direct head-to-head comparisons!
    paired_vs_base = {}
    for cname, _ in CONDITIONS:
        if cname == "baseline":
            continue
        paired_vs_base[cname] = {
            "conll": _boot_span_diff(cache_p[cname]["conll"], cache_p["baseline"]["conll"], n_boot, 401),
            "nrb": _boot_nrb_diff(gold_nrb, cache_p[cname]["nrb"], cache_p["baseline"]["nrb"], n_boot, 402),
            "wts": _boot_nrb_diff(gold_wts, cache_p[cname]["wts"], cache_p["baseline"]["wts"], n_boot, 403),
            "wnut": _boot_span_diff(cache_p[cname]["wnut"], cache_p["baseline"]["wnut"], n_boot, 404) if cache_p[cname]["wnut"] else None,
        }
    head_to_head = {
        "ctx_form_0.5_vs_rand_form_0.5": {
            "conll": _boot_span_diff(cache_p["ctx_form_0.5"]["conll"], cache_p["rand_form_0.5"]["conll"], n_boot, 411),
            "nrb": _boot_nrb_diff(gold_nrb, cache_p["ctx_form_0.5"]["nrb"], cache_p["rand_form_0.5"]["nrb"], n_boot, 412),
            "wts": _boot_nrb_diff(gold_wts, cache_p["ctx_form_0.5"]["wts"], cache_p["rand_form_0.5"]["wts"], n_boot, 413),
        },
        "ctx_form_0.5_vs_ctx_mean_0.5": {
            "conll": _boot_span_diff(cache_p["ctx_form_0.5"]["conll"], cache_p["ctx_mean_0.5"]["conll"], n_boot, 421),
            "nrb": _boot_nrb_diff(gold_nrb, cache_p["ctx_form_0.5"]["nrb"], cache_p["ctx_mean_0.5"]["nrb"], n_boot, 422),
            "wts": _boot_nrb_diff(gold_wts, cache_p["ctx_form_0.5"]["wts"], cache_p["ctx_mean_0.5"]["wts"], n_boot, 423),
        },
    }

    # Load reference rows from semcor_factorial Part B (without retraining!)
    sc_ref = {}
    if semcor_ref_path.exists():
        sc_json = json.loads(semcor_ref_path.read_text())
        for rk in ("baseline", "near_0.5"):
            if rk in sc_json["conditions"]:
                sc_ref[rk] = sc_json["conditions"][rk]

    # Figures (loss curves per condition + comparison + benchmark bars)
    fig_dir = report_dir / "figures"
    lc_dir = fig_dir / "loss_curves"
    lc_dir.mkdir(parents=True, exist_ok=True)
    for cname, clbl in CONDITIONS:
        hists = loss_hists[cname]
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.8))
        for h in hists:
            axes[0].plot([x["step"] for x in h["train_loss_every_50_steps"]], [x["loss"] for x in h["train_loss_every_50_steps"]], label=f"s{h['seed']}")
            eps = np.arange(1, len(h["train_loss_per_epoch"]) + 1)
            axes[1].plot(eps, h["train_loss_per_epoch"], "-", label=f"tr s{h['seed']}")
            axes[1].plot(eps, h["val_loss_per_epoch"], "--", label=f"vl s{h['seed']}")
            axes[2].plot(eps, h["val_f1_per_epoch"], "o-", ms=3, label=f"s{h['seed']} (best {h['best_epoch']})")
        axes[0].set_title(f"{clbl}: Train loss"); axes[1].set_title(f"{clbl}: Train vs Val"); axes[2].set_title(f"{clbl}: Dev F1")
        for ax in axes: ax.grid(alpha=0.25); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(lc_dir / f"loss_{cname}.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    for cname, clbl in CONDITIONS:
        hs = loss_hists[cname]
        eps = np.arange(1, len(hs[0]["train_loss_per_epoch"]) + 1)
        axes[0].plot(eps, np.mean([h["train_loss_per_epoch"] for h in hs], axis=0), label=clbl)
        axes[1].plot(eps, np.mean([h["val_loss_per_epoch"] for h in hs], axis=0), label=clbl)
        axes[2].plot(eps, np.mean([h["val_f1_per_epoch"] for h in hs], axis=0), label=clbl)
    axes[0].set_title("Mean Train Loss"); axes[1].set_title("Mean Val Loss"); axes[2].set_title("Mean Dev F1")
    for ax in axes: ax.set_xlabel("Epoch"); ax.grid(alpha=0.25)
    axes[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_loss_comparison.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    bar_c = [(c, cond_res[c]["label"], cond_res[c]) for c, _ in CONDITIONS]
    if "near_0.5" in sc_ref:
        bar_c.append(("sc_near_0.5", "ref: near_band (0.5,0)", sc_ref["near_0.5"]))
    x = np.arange(len(bar_c)); w = 0.20
    ax.bar(x - 1.5 * w, [b[2]["conll_test_f1_mean"] for b in bar_c], w, label="CoNLL test", color="#1f77b4")
    ax.bar(x - 0.5 * w, [b[2]["nrb_macro_f1_mean"] for b in bar_c], w, label="NRB", color="#ff7f0e")
    ax.bar(x + 0.5 * w, [b[2]["wts_macro_f1_mean"] for b in bar_c], w, label="WTS", color="#2ca02c")
    ax.bar(x + 1.5 * w, [b[2]["wnut_span_f1_mean"] for b in bar_c], w, label="WNUT-17", color="#9467bd")
    ax.set_xticks(x); ax.set_xticklabels([b[1] for b in bar_c], rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("F1 score"); ax.set_title("Exp 4: Form-Class Removal vs Near-Band Reference (MLPTagger, Layer 12)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_ner_benchmarks.png", dpi=150); plt.close(fig)

    elapsed = float(time.monotonic() - t0)
    atomic_json_save(loss_hists, report_dir / "loss_histories.json")
    summary = {
        "meta": {"source_run": str(source_run), "forge_dir": str(tracking.path), "elapsed_seconds": elapsed},
        "exclusion_info": excl_info, "pilot_info": pilot_info, "split_metas": split_metas,
        "sanity": sanity, "mlm_head_diagnostic": mlm_diag,
        "conditions": cond_res, "semcor_factorial_refs": sc_ref,
        "paired_vs_baseline": paired_vs_base, "head_to_head": head_to_head,
    }
    atomic_json_save(summary, report_dir / "results.json")

    # Report
    ex = excl_info["exclusion_counts"]
    lines = [
        "# Experiment 4: `meaning_ner_form`",
        "",
        "## Setup & Sanity Checks",
        f"- **Model & support `S`:** `bert-base-cased` (`fp16` passes, `float64` algebra); support `S` (`|S|=6000`) from `{source_run}/support_and_basis.pt`, softmax over `S` at masked far slots (identical to `semcor_factorial`).",
        f"- **Far classes:** `K = 8` (drop `q < 0.005` except orig), far slots subsampled to `<= 6` per word (`c = 4`, fixed seed), average linkage `m = 3`. Exclusions across {excl_info['total_tokens']} tokens: multi-WP={ex.get('multi_wp', 0)}, punctuation={ex.get('punctuation', 0)}, last-before-SEP={ex.get('last_before_sep', 0)}.",
        f"- **Pilot & runtime:** 30 sents ({pilot_info['pilot_toks']} toks) in {pilot_info['pilot_sec']:.1f}s ({pilot_info['tok_per_sec']:.1f} tok/s), reduction=`{pilot_info['reduction']}`; actual runtime = {elapsed/60:.1f} min.",
        f"- **Tagger:** exact `semcor_factorial` Part B `MLPTagger(768->256->9, dropout=0.1)`, layer 12, 30 epochs × 3 seeds, CoNLL dev selection.",
        f"- **Feature sanity check:** PASSED (`min pairwise rel dist = {sanity['min_pairwise_rel']['value']:.4f}` between `{sanity['min_pairwise_rel']['pair'][0]}` and `{sanity['min_pairwise_rel']['pair'][1]}`).",
        "",
        "| Condition | `||h~-h||/||h||` mean (p25/med/p75/p95) | MLM-head Fisher `R²` (change / total med) |",
        "|---|---|---|",
    ]
    for cname, clbl in CONDITIONS:
        rs = rel_shift[cname]
        dm = mlm_diag.get(cname)
        r2s = f"{dm['fisher_r2_change_median']:.3f} / {dm['fisher_r2_total_median']:.3f}" if dm else "—"
        lines.append(f"| {clbl} | {rs['mean']:.4f} ({rs['p25']:.3f}/{rs['median']:.3f}/{rs['p75']:.3f}/{rs['p95']:.3f}) | {r2s} |")

    lines += [
        "",
        "## Benchmark Results (Mean ± Std over 3 Seeds; 2,000-Resample Paired Sentence Bootstrap 95% CI vs Baseline)",
        "![NER benchmarks](figures/fig2_ner_benchmarks.png)",
        "",
        "![Loss comparison](figures/fig1_loss_comparison.png)",
        "",
        "| Condition | CoNLL Test F1 (`Δ [95% CI]`) | NRB Macro-F1 (`Δ [95% CI]`) | WTS Macro-F1 (`Δ [95% CI]`) | WNUT-17 Span F1 (`Δ [95% CI]`) | Best Ep | Final Tr / Best Val CE |",
        "|---|---|---|---|---|---|---|",
    ]
    for cname, _ in CONDITIONS:
        cd = cond_res[cname]
        pb = paired_vs_base.get(cname)
        if pb:
            c_d = f" ({pb['conll']['diff_mean']:+.4f} [{pb['conll']['ci_low']:+.4f}, {pb['conll']['ci_high']:+.4f}])"
            n_d = f" ({pb['nrb']['diff_mean']:+.4f} [{pb['nrb']['ci_low']:+.4f}, {pb['nrb']['ci_high']:+.4f}])"
            w_d = f" ({pb['wts']['diff_mean']:+.4f} [{pb['wts']['ci_low']:+.4f}, {pb['wts']['ci_high']:+.4f}])"
            wn_d = f" ({pb['wnut']['diff_mean']:+.4f} [{pb['wnut']['ci_low']:+.4f}, {pb['wnut']['ci_high']:+.4f}])" if pb["wnut"] else ""
        else:
            c_d = n_d = w_d = wn_d = " (ref)"
        lines.append(
            f"| {cd['label']} | {cd['conll_test_f1_mean']:.4f} ± {cd['conll_test_f1_std']:.4f}{c_d} "
            f"| {cd['nrb_macro_f1_mean']:.4f} ± {cd['nrb_macro_f1_std']:.4f}{n_d} "
            f"| {cd['wts_macro_f1_mean']:.4f} ± {cd['wts_macro_f1_std']:.4f}{w_d} "
            f"| {cd['wnut_span_f1_mean']:.4f} ± {cd['wnut_span_f1_std']:.4f}{wn_d} "
            f"| {cd['best_epochs']} | {cd['final_train_loss_mean']:.4f} / {cd['best_val_loss_mean']:.4f} |"
        )
    for rk, rlbl in (("baseline", "*ref (`semcor_factorial` baseline)*"), ("near_0.5", "*ref (`semcor_factorial` near_band 0.5,0)*")):
        if rk in sc_ref:
            cd = sc_ref[rk]
            lines.append(
                f"| {rlbl} | {cd['conll_test_f1_mean']:.4f} ± {cd['conll_test_f1_std']:.4f} "
                f"| {cd['nrb_macro_f1_mean']:.4f} ± {cd['nrb_macro_f1_std']:.4f} "
                f"| {cd['wts_macro_f1_mean']:.4f} ± {cd['wts_macro_f1_std']:.4f} "
                f"| {cd['wnut_span_f1_mean']:.4f} ± {cd['wnut_span_f1_std']:.4f} | {cd['best_epochs']} | {cd['final_train_loss_mean']:.4f} / {cd['best_val_loss_mean']:.4f} |"
            )

    h1 = head_to_head["ctx_form_0.5_vs_rand_form_0.5"]
    h2 = head_to_head["ctx_form_0.5_vs_ctx_mean_0.5"]
    cf = cond_res["ctx_form_0.5"]
    lines += [
        "",
        "## Key Direct Comparisons (NRB & CoNLL)",
        f"- **`ctx_form 0.5` vs `rand_form 0.5`:** NRB `Δ = {h1['nrb']['diff_mean']:+.4f}` [{h1['nrb']['ci_low']:+.4f}, {h1['nrb']['ci_high']:+.4f}], CoNLL `Δ = {h1['conll']['diff_mean']:+.4f}` [{h1['conll']['ci_low']:+.4f}, {h1['conll']['ci_high']:+.4f}], WTS `Δ = {h1['wts']['diff_mean']:+.4f}`.",
        f"- **`ctx_form 0.5` vs `ctx_mean 0.5`:** NRB `Δ = {h2['nrb']['diff_mean']:+.4f}` [{h2['nrb']['ci_low']:+.4f}, {h2['nrb']['ci_high']:+.4f}], CoNLL `Δ = {h2['conll']['diff_mean']:+.4f}` [{h2['conll']['ci_low']:+.4f}, {h2['conll']['ci_high']:+.4f}], WTS `Δ = {h2['wts']['diff_mean']:+.4f}`.",
    ]
    if "near_0.5" in sc_ref:
        nb = sc_ref["near_0.5"]
        lines.append(
            f"- **`ctx_form 0.5` vs `semcor_factorial near_band (0.5, 0)`:** NRB `{cf['nrb_macro_f1_mean']:.4f}` vs `{nb['nrb_macro_f1_mean']:.4f}` (`{cf['nrb_macro_f1_mean'] - nb['nrb_macro_f1_mean']:+.4f}`), "
            f"CoNLL `{cf['conll_test_f1_mean']:.4f}` vs `{nb['conll_test_f1_mean']:.4f}` (`{cf['conll_test_f1_mean'] - nb['conll_test_f1_mean']:+.4f}`), "
            f"WTS `{cf['wts_macro_f1_mean']:.4f}` vs `{nb['wts_macro_f1_mean']:.4f}`."
        )
    lines += [
        "",
        "## Artefacts",
        f"- Forge store: `{tracking.path}/exp4_ner_form/`",
        "- JSONs & figures: `experiments/meaning_ner_form/results.json`, `loss_histories.json`, `figures/` (incl. `loss_curves/`).",
    ]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"[EXP4 DONE] Report written to {report_dir / 'report.md'} in {elapsed/60:.1f}m.", flush=True)
    tracking.finish({
        "elapsed_sec": elapsed,
        "conll_ctx_form_0.5": cf["conll_test_f1_mean"],
        "nrb_ctx_form_0.5": cf["nrb_macro_f1_mean"],
        "nrb_rand_form_0.5": cond_res["rand_form_0.5"]["nrb_macro_f1_mean"],
        "nrb_ctx_mean_0.5": cond_res["ctx_mean_0.5"]["nrb_macro_f1_mean"],
    })
    return 0


if __name__ == "__main__":
    import sys
    run(
        "experiments.meaning_ner_form",
        sys.argv[1:],
        main_module="run",
        config_dir=str(Path(__file__).resolve().parent),
        config_name="config",
    )
