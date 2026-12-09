"""Core Möbius/Harsanyi expansion engine and Modules T1-T5 (fp16 BERT + float64 Fisher geometry)."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from library.data import pad_rows

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")
PRE_SENT_PUNCT = {".", "!", "?", ";", ":", '"', "'", "``", "''", "(", "["}

# Standard UK <-> US spelling pairs (bidirectional map)
_UK_US_PAIRS = [
    ("colour", "color"), ("favour", "favor"), ("honour", "honor"), ("labour", "labor"),
    ("behaviour", "behavior"), ("neighbour", "neighbor"), ("humour", "humor"), ("rumour", "rumor"),
    ("flavour", "flavor"), ("harbour", "harbor"), ("vapour", "vapor"), ("odour", "odor"),
    ("parlour", "parlor"), ("saviour", "savior"), ("valour", "valor"), ("vigour", "vigor"),
    ("armour", "armor"), ("clamour", "clamor"), ("endeavour", "endeavor"), ("splendour", "splendor"),
    ("centre", "center"), ("theatre", "theater"), ("metre", "meter"), ("litre", "liter"),
    ("fibre", "fiber"), ("lustre", "luster"), ("meagre", "meager"), ("sombre", "somber"),
    ("spectre", "specter"), ("calibre", "caliber"), ("sabre", "saber"), ("manoeuvre", "maneuver"),
    ("defence", "defense"), ("offence", "offense"), ("licence", "license"), ("pretence", "pretense"),
    ("practise", "practice"), ("programme", "program"), ("catalogue", "catalog"), ("dialogue", "dialog"),
    ("monologue", "monolog"), ("prolog", "prologue"), ("analogue", "analog"), ("grey", "gray"),
    ("organise", "organize"), ("realise", "realize"), ("recognise", "recognize"), ("criticise", "criticize"),
    ("emphasise", "emphasize"), ("characterise", "characterize"), ("summarise", "summarize"),
    ("specialise", "specialize"), ("finalise", "finalize"), ("visualise", "visualize"),
    ("analyse", "analyze"), ("paralyse", "paralyze"), ("catalyse", "catalyze"),
    ("travelling", "traveling"), ("travelled", "traveled"), ("traveller", "traveler"),
    ("cancelling", "canceling"), ("cancelled", "canceled"), ("modelling", "modeling"),
    ("modelled", "modeled"), ("labelling", "labeling"), ("labelled", "labeled"),
    ("counselling", "counseling"), ("counselled", "counseled"), ("counsellor", "counselor"),
    ("fulfil", "fulfill"), ("skilful", "skillful"), ("enrol", "enroll"), ("instalment", "installment"),
    ("judgement", "judgment"), ("acknowledgement", "acknowledgment"), ("ageing", "aging"),
    ("artefact", "artifact"), ("aluminium", "aluminum"), ("aeroplane", "airplane"),
    ("jewellery", "jewelry"), ("mould", "mold"), ("smoulder", "smolder"), ("sceptic", "skeptic"),
    ("sceptical", "skeptical"), ("plough", "plow"), ("tyre", "tire"), ("cheque", "check"),
    ("gaol", "jail"), ("pyjamas", "pajamas"), ("storey", "story"), ("kerb", "curb"),
    ("encyclopaedia", "encyclopedia"), ("paediatric", "pediatric"), ("mediaeval", "medieval"),
    ("aesthetic", "esthetic"), ("anaemia", "anemia"), ("diarrhoea", "diarrhea"),
    ("whilst", "while"), ("amongst", "among"), ("towards", "toward"), ("forwards", "forward"),
    ("backwards", "backward"), ("afterwards", "afterward"), ("upwards", "upward"), ("downwards", "downward"),
]
UK_US_MAP = {}
for _a, _b in _UK_US_PAIRS:
    UK_US_MAP.setdefault(_a, set()).add(_b)
    UK_US_MAP.setdefault(_b, set()).add(_a)


# ---------------------------------------------------------------------------
# Off-focal support log-probabilities, Fisher geometry, and Fast Möbius Transform
# ---------------------------------------------------------------------------

def off_focal_support_logp(logits, support_ids, focal_slot):
    """Restrict off-focal logits to S, renormalize, return (p_S [B, M], ell_S [B, M] centered, 0 at focal_slot)."""
    l_s = logits[:, support_ids].double()
    if focal_slot >= 0:
        l_s[:, focal_slot] = -torch.inf
        log_p = l_s.log_softmax(-1)
        p = log_p.exp()
        p[:, focal_slot] = 0.0
        log_p[:, focal_slot] = 0.0
        mean_l = log_p.sum(-1, keepdim=True) / (l_s.shape[1] - 1)
        ell = log_p - mean_l
        ell[:, focal_slot] = 0.0
    else:
        log_p = l_s.log_softmax(-1)
        p = log_p.exp()
        ell = log_p - log_p.mean(-1, keepdim=True)
    return p, ell


def probs_to_centered_logp(p_s, focal_slot):
    """Convert support probability distribution p_s [M] (0 at focal_slot) to centered log-prob vector."""
    if focal_slot >= 0:
        valid = torch.ones(p_s.shape[-1], dtype=torch.bool, device=p_s.device)
        valid[focal_slot] = False
        lp = torch.zeros_like(p_s)
        lp[..., valid] = p_s[..., valid].clamp_min(1e-30).log()
        mean_l = lp[..., valid].mean(-1, keepdim=True)
        ell = lp - mean_l
        ell[..., focal_slot] = 0.0
        return ell
    lp = p_s.clamp_min(1e-30).log()
    return lp - lp.mean(-1, keepdim=True)


def fisher_center(x, p_all):
    return x - (x * p_all).sum(-1, keepdim=True)


def fisher_dot(x, y, p_all):
    return (p_all * fisher_center(x, p_all) * fisher_center(y, p_all)).sum(-1)


def fisher_norm2(x, p_all):
    xc = fisher_center(x, p_all)
    return (p_all * xc * xc).sum(-1)


def fisher_cos(x, y, p_all):
    n1 = fisher_norm2(x, p_all).clamp_min(1e-30).sqrt()
    n2 = fisher_norm2(y, p_all).clamp_min(1e-30).sqrt()
    return fisher_dot(x, y, p_all) / (n1 * n2)


def euclid_cos(x, y):
    n1 = x.square().sum(-1).clamp_min(1e-30).sqrt()
    n2 = y.square().sum(-1).clamp_min(1e-30).sqrt()
    return (x * y).sum(-1) / (n1 * n2)


def kl_div(p, q, focal_slot):
    """KL(p || q) over support S (skipping focal_slot where p = 0)."""
    if focal_slot >= 0:
        valid = torch.ones(p.shape[-1], dtype=torch.bool, device=p.device)
        valid[focal_slot] = False
        pv, qv = p[..., valid], q[..., valid]
    else:
        pv, qv = p, q
    return (pv * (pv.clamp_min(1e-30).log() - qv.clamp_min(1e-30).log())).sum(-1)


def fast_mobius_transform(F_mat, m):
    """Exact fast Möbius inversion on F_mat [2^m, M] -> phi [2^m, M] in O(m * 2^m)."""
    M = F_mat.shape[1]
    phi = F_mat.clone()
    for bit in range(m):
        phi = phi.view(1 << (m - 1 - bit), 2, 1 << bit, M)
        phi[:, 1] -= phi[:, 0]
        phi = phi.view(1 << m, M)
    return phi


# ---------------------------------------------------------------------------
# Sample stratified 1,000 focal positions from Run 2's WikiText-103 pool & types
# ---------------------------------------------------------------------------

def sample_focal_positions(tokenizer, types, cfg):
    """Sample 1,000 focal positions (15-40 words, stratified by Run 2 strata), with >=100 having ±6 margin."""
    from datasets import load_dataset
    ecfg = cfg.expansion
    min_w, max_w, max_wp = int(ecfg.min_words), int(ecfg.max_words), int(ecfg.max_wordpieces)
    w_half = int(ecfg.window_half)
    t4_half = int(ecfg.t4_window_half)
    rng = random.Random(int(cfg.seed))

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    raw = []
    for r in ds:
        text = r["text"].strip()
        if not text or (text.startswith("=") and text.endswith("=")):
            continue
        text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        for chunk in SENT_SPLIT_RE.split(text):
            chunk = chunk.strip()
            if len(chunk) >= 40:
                raw.append(chunk)
                if len(raw) >= int(ecfg.max_corpus_sentences):
                    break
        if len(raw) >= int(ecfg.max_corpus_sentences):
            break

    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    seen, filtered = set(), []
    for s in raw:
        words = [w for w, _ in pretok(s)]
        if min_w <= len(words) <= max_w:
            k = tuple(words)
            if k not in seen:
                seen.add(k)
                filtered.append(words)

    word_to_type = {t["word"]: t for t in types}
    unk_id = tokenizer.unk_token_id
    by_stratum = defaultdict(list)

    for start in range(0, len(filtered), 4096):
        batch = filtered[start:start + 4096]
        enc = tokenizer(batch, is_split_into_words=True, add_special_tokens=True, truncation=False)
        for i, words in enumerate(batch):
            ids = enc["input_ids"][i]
            if len(ids) > max_wp:
                continue
            wids_raw = enc.word_ids(batch_index=i)
            W = len(words)
            word_pieces = [[] for _ in range(W)]
            for p, wid in enumerate(wids_raw):
                if wid is not None:
                    word_pieces[wid].append(p)
            s_id = start + i
            for wi in range(w_half, W - w_half):
                if len(word_pieces[wi]) != 1:
                    continue
                wp = word_pieces[wi][0]
                if ids[wp] == unk_id:
                    continue
                w = words[wi]
                tinfo = word_to_type.get(w)
                if tinfo is None or ids[wp] != tinfo["token_id"]:
                    continue
                if w[0].isupper() and words[wi - 1] in PRE_SENT_PUNCT:
                    continue
                by_stratum[tinfo["stratum"]].append({
                    "sent_id": s_id,
                    "words": words,
                    "ids": ids,
                    "word_pieces": word_pieces,
                    "sent_len": W,
                    "focal_word": wi,
                    "focal_wp": wp,
                    "focal_tok": int(tinfo["token_id"]),
                    "word": w,
                    "type_id": int(tinfo["type_id"]),
                    "stratum": tinfo["stratum"],
                    "has_pm6": bool(wi >= t4_half and wi <= W - 1 - t4_half),
                })

    # Stratify evenly across function / content / proper (distinct sentences for clean bootstrap independence!)
    n_tot = int(ecfg.n_focals)
    quotas = {"function": n_tot // 3 + (n_tot % 3 > 0), "content": n_tot // 3 + (n_tot % 3 > 1), "proper": n_tot // 3}
    chosen = []
    used_sents = set()
    for st in ("function", "content", "proper"):
        pool = by_stratum[st]
        rng.shuffle(pool)
        # Prefer diverse types within stratum
        by_t = defaultdict(list)
        for rec in pool:
            by_t[rec["type_id"]].append(rec)
        t_keys = list(by_t.keys())
        rng.shuffle(t_keys)
        got = 0
        cursor = Counter()
        while got < quotas[st]:
            progressed = False
            for tk in t_keys:
                lst = by_t[tk]
                while cursor[tk] < len(lst) and lst[cursor[tk]]["sent_id"] in used_sents:
                    cursor[tk] += 1
                if cursor[tk] < len(lst):
                    rec = lst[cursor[tk]]
                    cursor[tk] += 1
                    used_sents.add(rec["sent_id"])
                    chosen.append(rec)
                    got += 1
                    progressed = True
                    if got >= quotas[st]:
                        break
            if not progressed:
                break

    rng.shuffle(chosen)
    for idx, rec in enumerate(chosen):
        rec["focal_idx"] = idx
        rec["mask_rate_pm4"] = 8.0 / rec["sent_len"]
    return chosen


# ---------------------------------------------------------------------------
# Batched subset evaluation + Möbius expansion for one focal
# ---------------------------------------------------------------------------

@torch.no_grad()
def expand_focal_window(encoder, rec, support_ids, vocab_to_s, mask_id, half_w, batch_size, device):
    """Run all 2^(2*half_w) masked subsets of window W in fp16 and return (p_all, ell_all, ell_empty, phi)."""
    m = 2 * half_w
    n_sub = 1 << m
    lags = [d for d in range(-half_w, half_w + 1) if d != 0]
    base_ids = torch.tensor(rec["ids"], dtype=torch.long, device=device)
    L = len(base_ids)
    wp_lists = [rec["word_pieces"][rec["focal_word"] + d] for d in lags]
    focal_wp = rec["focal_wp"]
    focal_slot = int(vocab_to_s[rec["focal_tok"]].item())
    M = len(support_ids)

    # Prebuild bitmask table [n_sub, m] (True = KEEP, False = MASK)
    masks_int = torch.arange(n_sub, dtype=torch.long, device=device)
    keep_bits = ((masks_int[:, None] >> torch.arange(m, device=device)[None, :]) & 1).bool()  # [n_sub, m]

    F_ell = torch.empty(n_sub, M, dtype=torch.float64, device=device)
    p_all = None

    for start in range(0, n_sub, batch_size):
        end = min(n_sub, start + batch_size)
        bsz = end - start
        ids_b = base_ids[None].expand(bsz, L).clone()
        kb = keep_bits[start:end]  # [bsz, m]
        for bit, wps in enumerate(wp_lists):
            drop = ~kb[:, bit]
            if drop.any():
                for p in wps:
                    ids_b[drop, p] = mask_id
        attn_b = torch.ones(bsz, L, dtype=torch.bool, device=device)
        fpos = torch.full((bsz,), focal_wp, dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits = encoder(ids_b, attn_b, fpos, mlm=True)["logits"]
        p_b, ell_b = off_focal_support_logp(logits, support_ids, focal_slot)
        F_ell[start:end] = ell_b
        if end == n_sub:
            p_all = p_b[-1].clone()

    phi = fast_mobius_transform(F_ell, m)
    return p_all, F_ell[-1], F_ell[0], phi, F_ell, lags, focal_slot


# ---------------------------------------------------------------------------
# Module T1: Masking vs Marginalising (300 singles + 150 pairs)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_module_t1(encoder, tokenizer, focals, support_ids, vocab_to_s, cfg):
    device = cfg.runtime.device
    ecfg = cfg.expansion
    mask_id = tokenizer.mask_token_id
    specials = set(tokenizer.all_special_ids)
    V = len(tokenizer)
    non_special = torch.tensor([i not in specials for i in range(V)], dtype=torch.bool, device=device)

    rng = random.Random(int(cfg.seed) + 101)
    g_torch = torch.Generator(device=device).manual_seed(int(cfg.seed) + 102)
    lags_pm4 = [-4, -3, -2, -1, 1, 2, 3, 4]
    top_k = int(ecfg.t1_top_k)
    n_pair_samp = int(ecfg.t1_pair_samples)

    # Collect eligible single-wordpiece (focal, lag) candidates
    single_cands = []
    pair_cands = []
    for rec in focals:
        fw = rec["focal_word"]
        sw_lags = [d for d in lags_pm4 if len(rec["word_pieces"][fw + d]) == 1]
        for d in sw_lags:
            single_cands.append((rec, d))
        if len(sw_lags) >= 2:
            d1, d2 = rng.sample(sw_lags, 2)
            pair_cands.append((rec, min(d1, d2), max(d1, d2)))

    rng.shuffle(single_cands)
    rng.shuffle(pair_cands)
    singles = single_cands[:int(ecfg.t1_singles)]
    pairs = pair_cands[:int(ecfg.t1_pairs)]

    def eval_single_marginal(rec, d):
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        attn1 = torch.ones(1, L, dtype=torch.bool, device=device)
        fpos1 = torch.tensor([rec["focal_wp"]], dtype=torch.long, device=device)
        j_wp = rec["word_pieces"][rec["focal_word"] + d][0]
        orig_j = int(base[j_wp].item())
        focal_slot = int(vocab_to_s[rec["focal_tok"]].item())

        # Unmasked & masked j
        masked_j = base.clone(); masked_j[j_wp] = mask_id
        pair_ids = torch.stack((base, masked_j), dim=0)
        pair_attn = torch.ones(2, L, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_both = encoder(pair_ids, pair_attn, torch.tensor([rec["focal_wp"], rec["focal_wp"]], device=device), mlm=True)["logits"]
            l_slot_j = encoder(masked_j[None], attn1, torch.tensor([j_wp], device=device), mlm=True)["logits"][0].float()

        p_all, ell_all = off_focal_support_logp(l_both[0:1], support_ids, focal_slot)
        p_msk, ell_msk = off_focal_support_logp(l_both[1:2], support_ids, focal_slot)
        p_all, ell_all, p_msk, ell_msk = p_all[0], ell_all[0], p_msk[0], ell_msk[0]

        q_full = l_slot_j.double().softmax(-1)
        top_ids = q_full.topk(top_k).indices.tolist()
        if orig_j not in top_ids:
            top_ids.append(orig_j)
        cand_t = torch.tensor(top_ids, dtype=torch.long, device=device)
        q_mass = float(q_full[cand_t].sum().item())
        q_tilde = q_full[cand_t] / q_full[cand_t].sum().clamp_min(1e-30)

        # Evaluate all candidates in 1 batch
        ids_c = base[None].expand(len(top_ids), L).clone()
        ids_c[:, j_wp] = cand_t
        attn_c = torch.ones(len(top_ids), L, dtype=torch.bool, device=device)
        fpos_c = torch.full((len(top_ids),), rec["focal_wp"], dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_c = encoder(ids_c, attn_c, fpos_c, mlm=True)["logits"]
        p_c, _ = off_focal_support_logp(l_c, support_ids, focal_slot)
        p_marg = (q_tilde[:, None] * p_c).sum(dim=0)
        ell_marg = probs_to_centered_logp(p_marg, focal_slot)
        return p_all, ell_all, p_msk, ell_msk, p_marg, ell_marg, q_mass, focal_slot

    # 1. Singles (300)
    s_fcos, s_frel, s_ecos, s_erel, s_qmass, s_kl_m, s_kl_g = [], [], [], [], [], [], []
    s_by_absd = defaultdict(lambda: {"fcos": [], "frel": []})
    for rec, d in singles:
        p_all, ell_all, p_msk, ell_msk, p_marg, ell_marg, q_mass, fslot = eval_single_marginal(rec, d)
        loo_m = ell_all - ell_msk
        loo_g = ell_all - ell_marg
        fc = float(fisher_cos(loo_m, loo_g, p_all).item())
        fr = float((fisher_norm2(loo_m - loo_g, p_all) / fisher_norm2(loo_g, p_all).clamp_min(1e-30)).sqrt().item())
        ec = float(euclid_cos(loo_m, loo_g).item())
        er = float(((loo_m - loo_g).square().sum() / loo_g.square().sum().clamp_min(1e-30)).sqrt().item())
        s_fcos.append(fc); s_frel.append(fr); s_ecos.append(ec); s_erel.append(er)
        s_qmass.append(q_mass)
        s_kl_m.append(float(kl_div(p_all, p_msk, fslot).item()))
        s_kl_g.append(float(kl_div(p_all, p_marg, fslot).item()))
        s_by_absd[str(abs(d))]["fcos"].append(fc)
        s_by_absd[str(abs(d))]["frel"].append(fr)

    # 2. Pairs (150)
    p_fcos, p_frel, p_ecos, p_erel = [], [], [], []
    for rec, d1, d2 in pairs:
        p_all, ell_all, _, ell_mj, _, ell_gj, _, fslot = eval_single_marginal(rec, d1)
        _, _, _, ell_mk, _, ell_gk, _, _ = eval_single_marginal(rec, d2)

        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        j_wp = rec["word_pieces"][rec["focal_word"] + d1][0]
        k_wp = rec["word_pieces"][rec["focal_word"] + d2][0]

        # Masked -jk
        masked_jk = base.clone(); masked_jk[j_wp] = mask_id; masked_jk[k_wp] = mask_id
        attn1 = torch.ones(1, L, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_f_jk = encoder(masked_jk[None], attn1, torch.tensor([rec["focal_wp"]], device=device), mlm=True)["logits"]
            l_j_given_k = encoder(masked_jk[None], attn1, torch.tensor([j_wp], device=device), mlm=True)["logits"][0].float()
        _, ell_mjk = off_focal_support_logp(l_f_jk, support_ids, fslot)
        ell_mjk = ell_mjk[0]

        # Sequential sampling of 64 (x'_j, x'_k) pairs
        l_j_given_k = l_j_given_k.masked_fill(~non_special, -torch.inf)
        xj = torch.multinomial(l_j_given_k.softmax(-1), n_pair_samp, replacement=True, generator=g_torch)
        ids_step2 = masked_jk[None].expand(n_pair_samp, L).clone()
        ids_step2[:, j_wp] = xj
        attn_s = torch.ones(n_pair_samp, L, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_k_given_j = encoder(ids_step2, attn_s, torch.full((n_pair_samp,), k_wp, device=device), mlm=True)["logits"].float()
        l_k_given_j = l_k_given_j.masked_fill(~non_special[None, :], -torch.inf)
        xk = torch.multinomial(l_k_given_j.softmax(-1), 1, generator=g_torch)[:, 0]

        ids_step3 = ids_step2.clone()
        ids_step3[:, k_wp] = xk
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_f_samp = encoder(ids_step3, attn_s, torch.full((n_pair_samp,), rec["focal_wp"], device=device), mlm=True)["logits"]
        p_samp, _ = off_focal_support_logp(l_f_samp, support_ids, fslot)
        ell_gjk = probs_to_centered_logp(p_samp.mean(dim=0), fslot)

        I_mask = ell_all - ell_mj - ell_mk + ell_mjk
        I_marg = ell_all - ell_gj - ell_gk + ell_gjk
        p_fcos.append(float(fisher_cos(I_mask, I_marg, p_all).item()))
        p_frel.append(float((fisher_norm2(I_mask - I_marg, p_all) / fisher_norm2(I_marg, p_all).clamp_min(1e-30)).sqrt().item()))
        p_ecos.append(float(euclid_cos(I_mask, I_marg).item()))
        p_erel.append(float(((I_mask - I_marg).square().sum() / I_marg.square().sum().clamp_min(1e-30)).sqrt().item()))

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"mean": float(a.mean()), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}

    kl_corr = float(np.corrcoef(s_kl_m, s_kl_g)[0, 1])
    return {
        "n_singles": len(singles),
        "n_pairs": len(pairs),
        "single_q_mass_top64": _stats(s_qmass),
        "singles": {
            "fisher_cos": _stats(s_fcos), "fisher_rel_err": _stats(s_frel),
            "euclid_cos": _stats(s_ecos), "euclid_rel_err": _stats(s_erel),
            "kl_mask": _stats(s_kl_m), "kl_marg": _stats(s_kl_g),
            "kl_ratio_mask_over_marg": float(np.mean(s_kl_m) / max(1e-30, np.mean(s_kl_g))),
            "kl_pearson_r": kl_corr,
            "by_abs_d": {k: {"fisher_cos_mean": float(np.mean(v["fcos"])), "fisher_rel_err_mean": float(np.mean(v["frel"]))} for k, v in sorted(s_by_absd.items())},
        },
        "pairs": {
            "fisher_cos": _stats(p_fcos), "fisher_rel_err": _stats(p_frel),
            "euclid_cos": _stats(p_ecos), "euclid_rel_err": _stats(p_erel),
        },
    }


# ---------------------------------------------------------------------------
# Main ±4 Expansion Pass -> T2, T3, T5 + reusable artefacts
# ---------------------------------------------------------------------------

def _bootstrap_ci_mean(arr, seed, n_boot=500):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def run_pm4_expansion_and_t2_t3(encoder, focals, support_ids, vocab_to_s, mask_id, cfg):
    """Run exact 256-subset Möbius expansion on all 1,000 focals; compute T2, T3, and store |S|<=2 terms."""
    device = cfg.runtime.device
    half_w = int(cfg.expansion.window_half)
    m = 2 * half_w  # 8
    n_sub = 1 << m
    N = len(focals)
    M = len(support_ids)
    lags = [d for d in range(-half_w, half_w + 1) if d != 0]
    bsz = int(cfg.runtime.batch_size)

    # Precompute popcount & index sets for orders 1..8 and pairs
    popcnt = torch.tensor([bin(x).count("1") for x in range(n_sub)], dtype=torch.long, device=device)
    order_masks = [popcnt == k for k in range(1, m + 1)]
    single_bits = [1 << b for b in range(m)]
    pair_list = [(a, b) for a in range(m) for b in range(a + 1, m)]
    pair_bits = [(1 << a) | (1 << b) for a, b in pair_list]
    loo_masks = [((1 << m) - 1) ^ (1 << b) for b in range(m)]

    # Stored reusable |S|<=2 terms on CPU (fp16 ~550 MB total)
    p_all_buf = torch.empty(N, M, dtype=torch.float16)
    delta_W_buf = torch.empty(N, M, dtype=torch.float16)
    phi1_buf = torch.empty(N, m, M, dtype=torch.float16)
    phi2_buf = torch.empty(N, len(pair_list), M, dtype=torch.float16)
    loo_buf = torch.empty(N, m, M, dtype=torch.float16)

    # Per-focal exact float64 T2 & T3 arrays
    R_k_F = np.zeros((N, m), dtype=np.float64)
    R_k_E = np.zeros((N, m), dtype=np.float64)
    ord_E_F = np.zeros((N, m), dtype=np.float64)
    ord_E_E = np.zeros((N, m), dtype=np.float64)
    dw_norm2_F = np.zeros(N, dtype=np.float64)
    dw_norm2_E = np.zeros(N, dtype=np.float64)

    alpha_F = np.zeros((N, m), dtype=np.float64)
    resid_F = np.zeros((N, m), dtype=np.float64)
    alpha_E = np.zeros((N, m), dtype=np.float64)
    resid_E = np.zeros((N, m), dtype=np.float64)
    phi1_norm_F = np.zeros((N, m), dtype=np.float64)
    phi2_norm_F = np.zeros((N, len(pair_list)), dtype=np.float64)
    pair_syn_F = np.zeros((N, len(pair_list)), dtype=np.float64)
    pair_syn_E = np.zeros((N, len(pair_list)), dtype=np.float64)
    mobius_err = 0.0

    t0 = time.monotonic()
    for idx, rec in enumerate(focals):
        p_all, ell_all, ell_empty, phi, F_ell, _, _ = expand_focal_window(
            encoder, rec, support_ids, vocab_to_s, mask_id, half_w, bsz, device,
        )
        if idx == 0:
            mobius_err = float((phi.sum(dim=0) - ell_all).abs().max().item())

        delta_W = ell_all - ell_empty
        dw_f2 = float(fisher_norm2(delta_W, p_all).clamp_min(1e-30).item())
        dw_e2 = float(delta_W.square().sum().clamp_min(1e-30).item())
        dw_norm2_F[idx] = dw_f2
        dw_norm2_E[idx] = dw_e2

        # T2: cumulative truncation error R_k & per-order energy
        cum = torch.zeros_like(delta_W)
        for k_i in range(m):
            phi_k = phi[order_masks[k_i]]  # [C(m,k), M]
            cum = cum + phi_k.sum(dim=0)
            rem = delta_W - cum
            R_k_F[idx, k_i] = float(fisher_norm2(rem, p_all).item() / dw_f2)
            R_k_E[idx, k_i] = float(rem.square().sum().item() / dw_e2)
            ord_E_F[idx, k_i] = float(fisher_norm2(phi_k, p_all).sum().item())
            ord_E_E[idx, k_i] = float(phi_k.square().sum().item())

        # T3: single terms, LOO_d, pairwise interactions
        phi1 = phi[single_bits]                     # [8, M]
        phi2 = phi[pair_bits]                       # [28, M]
        loo = ell_all[None, :] - F_ell[loo_masks]   # [8, M]

        l_f2 = fisher_norm2(loo, p_all).clamp_min(1e-30)
        l_e2 = loo.square().sum(-1).clamp_min(1e-30)
        alpha_F[idx] = (fisher_dot(phi1, loo, p_all) / l_f2).cpu().numpy()
        resid_F[idx] = (fisher_norm2(loo - phi1, p_all) / l_f2).sqrt().cpu().numpy()
        alpha_E[idx] = ((phi1 * loo).sum(-1) / l_e2).cpu().numpy()
        resid_E[idx] = ((loo - phi1).square().sum(-1) / l_e2).sqrt().cpu().numpy()

        p1n = fisher_norm2(phi1, p_all).clamp_min(0.0).sqrt()
        p2n = fisher_norm2(phi2, p_all).clamp_min(0.0).sqrt()
        phi1_norm_F[idx] = p1n.cpu().numpy()
        phi2_norm_F[idx] = p2n.cpu().numpy()

        # Redundancy vs synergy: <phi_{a,b}, phi_a + phi_b>
        a_idx = [a for a, _ in pair_list]
        b_idx = [b for _, b in pair_list]
        sum_ab = phi1[a_idx] + phi1[b_idx]
        pair_syn_F[idx] = fisher_dot(phi2, sum_ab, p_all).cpu().numpy()
        pair_syn_E[idx] = (phi2 * sum_ab).sum(-1).cpu().numpy()

        p_all_buf[idx] = p_all.half().cpu()
        delta_W_buf[idx] = delta_W.half().cpu()
        phi1_buf[idx] = phi1.half().cpu()
        phi2_buf[idx] = phi2.half().cpu()
        loo_buf[idx] = loo.half().cpu()

        if (idx + 1) % 200 == 0:
            print(f"[PM4] expanded {idx + 1}/{N} focals ({time.monotonic() - t0:.1f}s)", flush=True)

    # Summarize T2 overall, by stratum, and by mask-rate tercile
    strata = np.asarray([r["stratum"] for r in focals])
    mrates = np.asarray([r["mask_rate_pm4"] for r in focals], dtype=np.float64)
    mq1, mq2 = np.quantile(mrates, [1.0 / 3.0, 2.0 / 3.0])

    def _t2_block(mask):
        return {
            "n": int(mask.sum()),
            "R_k_fisher_mean": R_k_F[mask].mean(axis=0).tolist(),
            "R_k_fisher_median": np.median(R_k_F[mask], axis=0).tolist(),
            "R_k_euclid_mean": R_k_E[mask].mean(axis=0).tolist(),
            "order_energy_fisher_mean": ord_E_F[mask].mean(axis=0).tolist(),
            "order_energy_fisher_norm_by_dW": (ord_E_F[mask] / dw_norm2_F[mask, None]).mean(axis=0).tolist(),
            "order_energy_euclid_mean": ord_E_E[mask].mean(axis=0).tolist(),
            "delta_W_fisher_norm2_mean": float(dw_norm2_F[mask].mean()),
        }

    mod_t2 = {
        "n_focals": N,
        "mobius_identity_max_abs_err": mobius_err,
        "mask_rate_stats": {"mean": float(mrates.mean()), "min": float(mrates.min()), "max": float(mrates.max()), "tercile_edges": [float(mq1), float(mq2)]},
        "overall": _t2_block(np.ones(N, dtype=bool)),
        "by_stratum": {st: _t2_block(strata == st) for st in ("function", "content", "proper")},
        "by_mask_rate_tercile": {
            "low_mask_rate": _t2_block(mrates <= mq1),
            "mid_mask_rate": _t2_block((mrates > mq1) & (mrates <= mq2)),
            "high_mask_rate": _t2_block(mrates > mq2),
        },
    }

    # Summarize T3 with sentence bootstrap CIs + slope vs |d| + pairwise table
    n_boot = int(cfg.expansion.bootstrap_reps)
    t3_by_lag = {}
    abs_ds = np.asarray([abs(d) for d in lags], dtype=np.float64)
    for b_i, d in enumerate(lags):
        af_m, af_lo, af_hi = _bootstrap_ci_mean(alpha_F[:, b_i], int(cfg.seed) + 300 + b_i, n_boot)
        rf_m, rf_lo, rf_hi = _bootstrap_ci_mean(resid_F[:, b_i], int(cfg.seed) + 320 + b_i, n_boot)
        ae_m, ae_lo, ae_hi = _bootstrap_ci_mean(alpha_E[:, b_i], int(cfg.seed) + 340 + b_i, n_boot)
        re_m, re_lo, re_hi = _bootstrap_ci_mean(resid_E[:, b_i], int(cfg.seed) + 360 + b_i, n_boot)
        t3_by_lag[str(d)] = {
            "alpha_fisher": {"mean": af_m, "ci95": [af_lo, af_hi]},
            "resid_fisher": {"mean": rf_m, "ci95": [rf_lo, rf_hi]},
            "alpha_euclid": {"mean": ae_m, "ci95": [ae_lo, ae_hi]},
            "resid_euclid": {"mean": re_m, "ci95": [re_lo, re_hi]},
        }

    # Slopes vs |d| across focals (bootstrap CI)
    rng_b = np.random.default_rng(int(cfg.seed) + 399)
    def _slope_ci(mat):
        y_m = mat.mean(axis=0)
        sl_full = float(np.polyfit(abs_ds, y_m, 1)[0])
        sls = []
        for _ in range(n_boot):
            idx = rng_b.integers(0, N, size=N)
            sls.append(float(np.polyfit(abs_ds, mat[idx].mean(axis=0), 1)[0]))
        return {"slope": sl_full, "ci95": [float(np.percentile(sls, 2.5)), float(np.percentile(sls, 97.5))]}

    # Pairwise table
    pair_table = {}
    for p_i, (a, b) in enumerate(pair_list):
        da, db = lags[a], lags[b]
        denom = 0.5 * (phi1_norm_F[:, a].mean() + phi1_norm_F[:, b].mean())
        pair_table[f"({da:+d},{db:+d})"] = {
            "mean_norm_fisher": float(phi2_norm_F[:, p_i].mean()),
            "norm_ratio_to_singles": float(phi2_norm_F[:, p_i].mean() / max(1e-30, denom)),
            "mean_synergy_dot_fisher": float(pair_syn_F[:, p_i].mean()),
            "frac_redundant_neg_fisher": float((pair_syn_F[:, p_i] < 0).mean()),
            "frac_redundant_neg_euclid": float((pair_syn_E[:, p_i] < 0).mean()),
        }

    mod_t3 = {
        "lags": lags,
        "by_lag": t3_by_lag,
        "alpha_fisher_slope_vs_absd": _slope_ci(alpha_F),
        "resid_fisher_slope_vs_absd": _slope_ci(resid_F),
        "alpha_euclid_slope_vs_absd": _slope_ci(alpha_E),
        "resid_euclid_slope_vs_absd": _slope_ci(resid_E),
        "pairwise": pair_table,
    }

    artefacts = {
        "p_all": p_all_buf, "delta_W": delta_W_buf, "phi_1": phi1_buf, "phi_2": phi2_buf, "loo": loo_buf,
        "lags": lags, "pair_lags": [(lags[a], lags[b]) for a, b in pair_list],
        "focal_meta": [{k: rec[k] for k in ("focal_idx", "sent_id", "sent_len", "focal_word", "focal_wp", "focal_tok", "word", "type_id", "stratum", "mask_rate_pm4", "has_pm6")} for rec in focals],
    }
    per_focal = {
        "R_k_F": R_k_F, "R_k_E": R_k_E, "ord_E_F": ord_E_F, "ord_E_E": ord_E_E,
        "alpha_F": alpha_F, "resid_F": resid_F, "alpha_E": alpha_E, "resid_E": resid_E,
    }
    return mod_t2, mod_t3, artefacts, per_focal


# ---------------------------------------------------------------------------
# Module T4: Stability of phi_{d} between ±4 and ±6 windows (100 focals)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_module_t4(encoder, focals, artefacts_pm4, support_ids, vocab_to_s, mask_id, cfg):
    device = cfg.runtime.device
    half6 = int(cfg.expansion.t4_window_half)  # 6
    m6 = 2 * half6  # 12
    n_sub = 1 << m6  # 4096
    bsz = int(cfg.runtime.batch_size)
    lags6 = [d for d in range(-half6, half6 + 1) if d != 0]
    lags4 = artefacts_pm4["lags"]

    eligible = [rec for rec in focals if rec["has_pm6"]]
    rng = random.Random(int(cfg.seed) + 404)
    rng.shuffle(eligible)
    sub = eligible[:int(cfg.expansion.t4_focals)]

    popcnt = torch.tensor([bin(x).count("1") for x in range(n_sub)], dtype=torch.long, device=device)
    ord1_m = popcnt == 1
    ord2_m = popcnt == 2
    single6_bits = [1 << b for b in range(m6)]
    map4_to_6 = [lags6.index(d) for d in lags4]

    fcos_mat = np.zeros((len(sub), len(lags4)), dtype=np.float64)
    fnorm_rat = np.zeros((len(sub), len(lags4)), dtype=np.float64)
    ecos_mat = np.zeros((len(sub), len(lags4)), dtype=np.float64)
    R1_F, R2_F, R1_E, R2_E = [], [], [], []

    t0 = time.monotonic()
    for i, rec in enumerate(sub):
        p_all, ell_all, ell_empty, phi6, _, _, _ = expand_focal_window(
            encoder, rec, support_ids, vocab_to_s, mask_id, half6, bsz, device,
        )
        dw = ell_all - ell_empty
        dw_f2 = float(fisher_norm2(dw, p_all).clamp_min(1e-30).item())
        dw_e2 = float(dw.square().sum().clamp_min(1e-30).item())
        s1 = phi6[ord1_m].sum(dim=0)
        s2 = s1 + phi6[ord2_m].sum(dim=0)
        R1_F.append(float(fisher_norm2(dw - s1, p_all).item() / dw_f2))
        R2_F.append(float(fisher_norm2(dw - s2, p_all).item() / dw_f2))
        R1_E.append(float((dw - s1).square().sum().item() / dw_e2))
        R2_E.append(float((dw - s2).square().sum().item() / dw_e2))

        phi1_6 = phi6[single6_bits][map4_to_6]  # [8, M]
        phi1_4 = artefacts_pm4["phi_1"][rec["focal_idx"]].to(device=device, dtype=torch.float64)
        fcos_mat[i] = fisher_cos(phi1_4, phi1_6, p_all).cpu().numpy()
        n4 = fisher_norm2(phi1_4, p_all).clamp_min(1e-30).sqrt()
        n6 = fisher_norm2(phi1_6, p_all).clamp_min(1e-30).sqrt()
        fnorm_rat[i] = (n6 / n4).cpu().numpy()
        ecos_mat[i] = euclid_cos(phi1_4, phi1_6).cpu().numpy()

        if (i + 1) % 25 == 0:
            print(f"[T4] ±6 expanded {i + 1}/{len(sub)} focals ({time.monotonic() - t0:.1f}s)", flush=True)

    by_lag = {}
    for j, d in enumerate(lags4):
        by_lag[str(d)] = {
            "fisher_cos_mean": float(fcos_mat[:, j].mean()),
            "fisher_cos_median": float(np.median(fcos_mat[:, j])),
            "norm_ratio_6_over_4_mean": float(fnorm_rat[:, j].mean()),
            "norm_ratio_6_over_4_median": float(np.median(fnorm_rat[:, j])),
            "euclid_cos_mean": float(ecos_mat[:, j].mean()),
        }
    return {
        "n_focals": len(sub),
        "lags_compared": lags4,
        "overall_fisher_cos_mean": float(fcos_mat.mean()),
        "overall_norm_ratio_mean": float(fnorm_rat.mean()),
        "overall_norm_ratio_median": float(np.median(fnorm_rat)),
        "overall_euclid_cos_mean": float(ecos_mat.mean()),
        "pm6_R1_fisher_mean": float(np.mean(R1_F)),
        "pm6_R2_fisher_mean": float(np.mean(R2_F)),
        "pm6_R1_euclid_mean": float(np.mean(R1_E)),
        "pm6_R2_euclid_mean": float(np.mean(R2_E)),
        "by_lag": by_lag,
    }


# ---------------------------------------------------------------------------
# Module T5: What near and far terms move (form / same-POS / diff-POS / unknown)
# ---------------------------------------------------------------------------

def run_module_t5(focals, artefacts_pm4, support_tokens, nltk_dir, cfg):
    import nltk
    from nltk.corpus import wordnet as wn
    npath = str(nltk_dir)
    if npath not in nltk.data.path:
        nltk.data.path.insert(0, npath)
    wn.ensure_loaded()

    M = len(support_tokens)
    lags = artefacts_pm4["lags"]
    N = len(focals)

    # Precompute WordNet POS & lemma sets for every unique lowercase token in S and focals
    def _wn_info(tok_l):
        syns = wn.synsets(tok_l)
        pos = {("a" if s.pos() == "s" else s.pos()) for s in syns}
        lems = {tok_l}
        for p in ("n", "v", "a", "r"):
            m = wn.morphy(tok_l, p)
            if m:
                lems.add(m)
        return pos, lems

    cache = {}
    def get_info(tok_l):
        if tok_l not in cache:
            cache[tok_l] = _wn_info(tok_l)
        return cache[tok_l]

    sup_is_sub = [t.startswith("##") for t in support_tokens]
    sup_lower = [t.lower() for t in support_tokens]
    sup_info = [get_info(tl) for tl in sup_lower]

    # Build category matrix [N_types, M] with codes: 0=form, 1=diff_lemma_same_pos, 2=diff_lemma_diff_pos, 3=unknown
    cat_names = ("form_variant", "diff_lemma_same_pos", "diff_lemma_diff_pos", "unknown")
    type_cat = {}
    for rec in focals:
        w = rec["word"]
        if w in type_cat:
            continue
        wl = w.lower()
        w_pos, w_lems = get_info(wl)
        uk_us = UK_US_MAP.get(wl, set())
        arr = np.full(M, 3, dtype=np.uint8)
        for v_i in range(M):
            if sup_is_sub[v_i]:
                arr[v_i] = 0
                continue
            vl = sup_lower[v_i]
            v_pos, v_lems = sup_info[v_i]
            if vl == wl or (vl in uk_us) or bool(w_lems & v_lems):
                arr[v_i] = 0
            elif w_pos and v_pos:
                arr[v_i] = 1 if bool(w_pos & v_pos) else 2
            else:
                arr[v_i] = 3
        type_cat[w] = arr

    # Random derangement of focal indices for random-other-focal category baseline
    rng = np.random.default_rng(int(cfg.seed) + 505)
    perm_other = rng.permutation(N)
    same = perm_other == np.arange(N)
    if same.any():
        perm_other = np.roll(perm_other, 1)

    p_all_np = artefacts_pm4["p_all"].float().numpy()  # [N, M]
    phi1_np = artefacts_pm4["phi_1"].float().numpy()   # [N, 8, M]
    strata = np.asarray([r["stratum"] for r in focals])

    # Accumulate shares [N, 8, 4] for pos, neg, and random-paired; plus p_all baseline [N, 4]
    pos_sh = np.zeros((N, len(lags), 4), dtype=np.float64)
    neg_sh = np.zeros((N, len(lags), 4), dtype=np.float64)
    rand_pos_sh = np.zeros((N, len(lags), 4), dtype=np.float64)
    pall_sh = np.zeros((N, 4), dtype=np.float64)

    for i, rec in enumerate(focals):
        p = p_all_np[i]
        cats = type_cat[rec["word"]]
        cats_rand = type_cat[focals[int(perm_other[i])]["word"]]
        for c in range(4):
            pall_sh[i, c] = float(p[cats == c].sum())
        for l_i in range(len(lags)):
            ph = phi1_np[i, l_i]
            dp = p * (ph - float((p * ph).sum()))
            pos_m = dp > 0
            neg_m = dp < 0
            pos_tot = float(dp[pos_m].sum())
            neg_tot = float((-dp[neg_m]).sum())
            for c in range(4):
                mc = cats == c
                mr = cats_rand == c
                pos_sh[i, l_i, c] = float(dp[pos_m & mc].sum() / max(1e-30, pos_tot))
                neg_sh[i, l_i, c] = float((-dp[neg_m & mc]).sum() / max(1e-30, neg_tot))
                rand_pos_sh[i, l_i, c] = float(dp[pos_m & mr].sum() / max(1e-30, pos_tot))

    def _summarize(mask):
        return {
            "n": int(mask.sum()),
            "p_all_baseline": {cat_names[c]: float(pall_sh[mask, c].mean()) for c in range(4)},
            "by_lag": {
                str(lags[l_i]): {
                    "pos": {cat_names[c]: float(pos_sh[mask, l_i, c].mean()) for c in range(4)},
                    "neg": {cat_names[c]: float(neg_sh[mask, l_i, c].mean()) for c in range(4)},
                    "rand_other_pos": {cat_names[c]: float(rand_pos_sh[mask, l_i, c].mean()) for c in range(4)},
                }
                for l_i in range(len(lags))
            },
        }

    return {
        "lags": lags,
        "categories": list(cat_names),
        "overall": _summarize(np.ones(N, dtype=bool)),
        "by_stratum": {st: _summarize(strata == st) for st in ("function", "content", "proper")},
    }
