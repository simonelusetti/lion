"""Marginalised context-removal engine (M1-M5) for both off-focal and masked-focal readouts."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])")
PRE_SENT_PUNCT = {".", "!", "?", ";", ":", '"', "'", "``", "''", "(", "["}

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
# Readout probabilities, centered log-probs, and Fisher/Euclidean geometry
# ---------------------------------------------------------------------------

def support_probs_and_logp(logits, support_ids, focal_slot, *, drop_focal=True):
    """Map LM logits [B, V] -> (p_S [B, M], ell_S [B, M]) in float64."""
    l_s = logits[:, support_ids].double()
    if drop_focal and focal_slot >= 0:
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


def probs_to_centered_logp(p_s, focal_slot, *, drop_focal=True):
    """Convert support probabilities p_s [..., M] -> centered log-prob vector."""
    if drop_focal and focal_slot >= 0:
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


def fisher_center(x, p):
    return x - (x * p).sum(-1, keepdim=True)


def fisher_dot(x, y, p):
    return (p * fisher_center(x, p) * fisher_center(y, p)).sum(-1)


def fisher_norm2(x, p):
    xc = fisher_center(x, p)
    return (p * xc * xc).sum(-1)


def fisher_cos(x, y, p):
    return fisher_dot(x, y, p) / (fisher_norm2(x, p).clamp_min(1e-30).sqrt() * fisher_norm2(y, p).clamp_min(1e-30).sqrt())


def euclid_cos(x, y):
    return (x * y).sum(-1) / (x.square().sum(-1).clamp_min(1e-30).sqrt() * y.square().sum(-1).clamp_min(1e-30).sqrt())


def kl_div(p, q, focal_slot, *, drop_focal=True):
    if drop_focal and focal_slot >= 0:
        valid = torch.ones(p.shape[-1], dtype=torch.bool, device=p.device)
        valid[focal_slot] = False
        pv, qv = p[..., valid], q[..., valid]
    else:
        pv, qv = p, q
    return (pv * (pv.clamp_min(1e-30).log() - qv.clamp_min(1e-30).log())).sum(-1)


@torch.no_grad()
def eval_filled_both_readouts(encoder, ids_filled, focal_wp, mask_id, support_ids, focal_slot, batch_size):
    """Run filled sentences [N, L] under BOTH readouts (off_focal & masked_focal) in fp16 -> (p_off, p_msk)."""
    N, L = ids_filled.shape
    device = ids_filled.device
    M = len(support_ids)
    # Concatenate unmasked-focal and masked-focal copies to maximize GPU batch occupancy
    ids_msk = ids_filled.clone()
    ids_msk[:, focal_wp] = mask_id
    both_ids = torch.cat((ids_filled, ids_msk), dim=0)  # [2N, L]
    p_all = torch.empty(2 * N, M, dtype=torch.float64, device=device)

    for start in range(0, 2 * N, batch_size):
        end = min(2 * N, start + batch_size)
        bsz = end - start
        attn = torch.ones(bsz, L, dtype=torch.bool, device=device)
        fpos = torch.full((bsz,), focal_wp, dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            logits = encoder(both_ids[start:end], attn, fpos, mlm=True)["logits"]
        # Split off_focal vs masked_focal slice boundaries cleanly
        if end <= N:
            p_b, _ = support_probs_and_logp(logits, support_ids, focal_slot, drop_focal=True)
            p_all[start:end] = p_b
        elif start >= N:
            p_b, _ = support_probs_and_logp(logits, support_ids, focal_slot, drop_focal=False)
            p_all[start:end] = p_b
        else:
            split = N - start
            p_all[start:N] = support_probs_and_logp(logits[:split], support_ids, focal_slot, drop_focal=True)[0]
            p_all[N:end] = support_probs_and_logp(logits[split:], support_ids, focal_slot, drop_focal=False)[0]

    return p_all[:N], p_all[N:]


# ---------------------------------------------------------------------------
# Sample exact same 1,000 focals as interaction_expansion (same seed & filter)
# ---------------------------------------------------------------------------

def sample_focals(tokenizer, types, cfg):
    from datasets import load_dataset
    mcfg = cfg.marginal
    min_w, max_w, max_wp = int(mcfg.min_words), int(mcfg.max_words), int(mcfg.max_wordpieces)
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
                if len(raw) >= int(mcfg.max_corpus_sentences):
                    break
        if len(raw) >= int(mcfg.max_corpus_sentences):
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
            for wi in range(4, W - 4):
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
                    "sent_id": s_id, "words": words, "ids": ids, "word_pieces": word_pieces,
                    "sent_len": W, "focal_word": wi, "focal_wp": wp,
                    "focal_tok": int(tinfo["token_id"]), "word": w,
                    "type_id": int(tinfo["type_id"]), "stratum": tinfo["stratum"],
                    "has_pm6": bool(wi >= 6 and wi <= W - 7),
                })

    n_tot = int(mcfg.n_focals)
    quotas = {"function": n_tot // 3 + (n_tot % 3 > 0), "content": n_tot // 3 + (n_tot % 3 > 1), "proper": n_tot // 3}
    chosen, used_sents = [], set()
    for st in ("function", "content", "proper"):
        pool = by_stratum[st]
        rng.shuffle(pool)
        by_t = defaultdict(list)
        for rec in pool:
            by_t[rec["type_id"]].append(rec)
        t_keys = list(by_t.keys())
        rng.shuffle(t_keys)
        got, cursor = 0, Counter()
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
    return chosen


# ---------------------------------------------------------------------------
# Cached single proposals + Singles pass (all 1,000 focals) + M1 (200 focals K=16..128)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_singles_and_m1(encoder, tokenizer, focals, support_ids, vocab_to_s, non_special, cfg):
    """Compute U_d (K=64 + orig) for all 1,000 focals x 12 lags x 2 readouts, plus M1 K-convergence & split-half."""
    device = cfg.runtime.device
    mcfg = cfg.marginal
    lags = list(mcfg.lags)
    L_lags = len(lags)
    N = len(focals)
    M = len(support_ids)
    mask_id = tokenizer.mask_token_id
    bsz = int(cfg.runtime.batch_size)
    k_def = int(mcfg.single_k)
    k_grid = list(mcfg.m1_k_grid)
    k_max = max(k_grid)

    # Pick 200 M1 focals (stratified from has_pm6 focals)
    pm6_indices = [r["focal_idx"] for r in focals if r["has_pm6"]]
    m1_set = set(pm6_indices[:int(mcfg.m1_focals)])

    # Persisted tensors (fp16 on CPU)
    p_all_off = torch.empty(N, M, dtype=torch.float16)
    p_all_msk = torch.empty(N, M, dtype=torch.float16)
    ell_all_off = torch.empty(N, M, dtype=torch.float16)
    ell_all_msk = torch.empty(N, M, dtype=torch.float16)
    U_off = torch.zeros(N, L_lags, M, dtype=torch.float16)
    U_msk = torch.zeros(N, L_lags, M, dtype=torch.float16)
    valid_slot = np.zeros((N, L_lags), dtype=bool)
    kl_off = np.full((N, L_lags), np.nan, dtype=np.float64)
    kl_msk = np.full((N, L_lags), np.nan, dtype=np.float64)
    q_mass_64 = np.full((N, L_lags), np.nan, dtype=np.float64)

    # Cached top-1 non-original replacement per (focal, lag) for M4
    top1_nonorig = np.full((N, L_lags), -1, dtype=np.int32)

    # M1 convergence accumulators per readout & |d|
    m1_conv = {
        ro: {
            str(k): {str(ad): {"fcos": [], "fnrat": [], "ecos": []} for ad in range(1, 7)}
            for k in k_grid if k != k_max
        }
        for ro in ("off_focal", "masked_focal")
    }
    m1_split = {
        ro: {str(ad): {"fcos": [], "fnrat": [], "ecos": []} for ad in range(1, 7)}
        for ro in ("off_focal", "masked_focal")
    }

    skipped_oob, skipped_multi, total_slots = 0, 0, 0
    t0 = time.monotonic()

    for idx, rec in enumerate(focals):
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        fw = rec["focal_word"]
        fwp = rec["focal_wp"]
        fslot = int(vocab_to_s[rec["focal_tok"]].item())
        W = rec["sent_len"]

        # 1. Original sentence both readouts
        po0, pm0 = eval_filled_both_readouts(encoder, base[None], fwp, mask_id, support_ids, fslot, bsz)
        po0, pm0 = po0[0], pm0[0]
        eo0 = probs_to_centered_logp(po0, fslot, drop_focal=True)
        em0 = probs_to_centered_logp(pm0, fslot, drop_focal=False)
        p_all_off[idx] = po0.half().cpu()
        p_all_msk[idx] = pm0.half().cpu()
        ell_all_off[idx] = eo0.half().cpu()
        ell_all_msk[idx] = em0.half().cpu()

        # 2. Identify valid single-WP window slots & batch all masked proposal passes for this sentence
        active_slots = []  # (l_i, d, j_wp, orig_j)
        for l_i, d in enumerate(lags):
            total_slots += 1
            j = fw + d
            if j < 0 or j >= W:
                skipped_oob += 1
                continue
            wps = rec["word_pieces"][j]
            if len(wps) != 1:
                skipped_multi += 1
                continue
            active_slots.append((l_i, d, wps[0], int(base[wps[0]].item())))

        if not active_slots:
            continue

        n_act = len(active_slots)
        prop_ids = base[None].expand(n_act, L).clone()
        slot_wps = torch.tensor([x[2] for x in active_slots], dtype=torch.long, device=device)
        prop_ids[torch.arange(n_act, device=device), slot_wps] = mask_id
        attn_p = torch.ones(n_act, L, dtype=torch.bool, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            prop_logits = encoder(prop_ids, attn_p, slot_wps, mlm=True)["logits"].float()
        prop_logits = prop_logits.masked_fill(~non_special[None, :], -torch.inf)
        prop_probs = prop_logits.double().softmax(-1)  # [n_act, V]

        is_m1 = idx in m1_set
        need_k = k_max if is_m1 else k_def

        # Build ONE combined filled batch for all active slots of this focal sentence!
        cand_lists = []
        slot_slices = []
        filled_rows = []
        cur = 0
        for s_i, (l_i, d, j_wp, orig_j) in enumerate(active_slots):
            q_vec = prop_probs[s_i]
            top_ids = q_vec.topk(need_k).indices.tolist()
            # Top-1 non-original candidate for M4
            t1_no = next((t for t in top_ids if t != orig_j), top_ids[0])
            top1_nonorig[idx, l_i] = t1_no
            # Ensure orig_j included for exact marginalization
            cands = list(top_ids)
            if orig_j not in cands:
                cands.append(orig_j)
            cand_t = torch.tensor(cands, dtype=torch.long, device=device)
            q_c = q_vec[cand_t]  # unnormalized probs
            cand_lists.append((l_i, d, orig_j, top_ids, cands, q_c))
            # Build filled rows
            rows_s = base[None].expand(len(cands), L).clone()
            rows_s[:, j_wp] = cand_t
            filled_rows.append(rows_s)
            slot_slices.append((cur, cur + len(cands)))
            cur += len(cands)

        all_filled = torch.cat(filled_rows, dim=0)
        p_off_all, p_msk_all = eval_filled_both_readouts(encoder, all_filled, fwp, mask_id, support_ids, fslot, bsz)

        # Compute U_d for K=64 (+ M1 K-grid & split-half for M1 focals)
        for (l_i, d, orig_j, top_ids, cands, q_c), (a, b) in zip(cand_lists, slot_slices):
            po_s = p_off_all[a:b]  # [n_c, M]
            pm_s = p_msk_all[a:b]
            valid_slot[idx, l_i] = True

            def _u_for_subset(sub_indices):
                sub_t = torch.tensor(sub_indices, dtype=torch.long, device=device)
                w = q_c[sub_t]
                mass = float(w.sum().item())
                wt = w / w.sum().clamp_min(1e-30)
                pm_o = (wt[:, None] * po_s[sub_t]).sum(dim=0)
                pm_m = (wt[:, None] * pm_s[sub_t]).sum(dim=0)
                uo = eo0 - probs_to_centered_logp(pm_o, fslot, drop_focal=True)
                um = em0 - probs_to_centered_logp(pm_m, fslot, drop_focal=False)
                return uo, um, pm_o, pm_m, mass

            def _k_indices(k_val):
                # First k_val top_ids plus orig_j if not in first k_val
                idxs = list(range(min(k_val, len(top_ids))))
                if orig_j not in top_ids[:k_val]:
                    idxs.append(cands.index(orig_j))
                return idxs

            uo64, um64, pmo64, pmm64, mass64 = _u_for_subset(_k_indices(k_def))
            U_off[idx, l_i] = uo64.half().cpu()
            U_msk[idx, l_i] = um64.half().cpu()
            q_mass_64[idx, l_i] = mass64
            kl_off[idx, l_i] = float(kl_div(po0, pmo64, fslot, drop_focal=True).item())
            kl_msk[idx, l_i] = float(kl_div(pm0, pmm64, fslot, drop_focal=False).item())

            if is_m1:
                uo128, um128, _, _, _ = _u_for_subset(_k_indices(k_max))
                ad = str(abs(d))
                for kv in k_grid:
                    if kv == k_max:
                        continue
                    uok, umk, _, _, _ = _u_for_subset(_k_indices(kv))
                    for ro, uk, uref, p0 in (("off_focal", uok, uo128, po0), ("masked_focal", umk, um128, pm0)):
                        m1_conv[ro][str(kv)][ad]["fcos"].append(float(fisher_cos(uk, uref, p0).item()))
                        nr = float((fisher_norm2(uk, p0) / fisher_norm2(uref, p0).clamp_min(1e-30)).sqrt().item())
                        m1_conv[ro][str(kv)][ad]["fnrat"].append(nr)
                        m1_conv[ro][str(kv)][ad]["ecos"].append(float(euclid_cos(uk, uref).item()))
                # Noise floor: disjoint halves of the K=64 candidate set (even vs odd ranked indices)
                idx64 = _k_indices(k_def)
                h0, h1 = idx64[0::2], idx64[1::2]
                uo_a, um_a, _, _, _ = _u_for_subset(h0)
                uo_b, um_b, _, _, _ = _u_for_subset(h1)
                for ro, ua, ub, p0 in (("off_focal", uo_a, uo_b, po0), ("masked_focal", um_a, um_b, pm0)):
                    m1_split[ro][ad]["fcos"].append(float(fisher_cos(ua, ub, p0).item()))
                    nr = float((fisher_norm2(ua, p0) / fisher_norm2(ub, p0).clamp_min(1e-30)).sqrt().item())
                    m1_split[ro][ad]["fnrat"].append(nr)
                    m1_split[ro][ad]["ecos"].append(float(euclid_cos(ua, ub).item()))

        if (idx + 1) % 200 == 0:
            print(f"[SINGLES+M1] {idx + 1}/{N} focals ({time.monotonic() - t0:.1f}s)", flush=True)

    # Summarize M1
    strata = np.asarray([r["stratum"] for r in focals])
    def _kl_summary(kl_mat):
        out = {"by_lag": {}, "by_stratum": {}}
        for l_i, d in enumerate(lags):
            v = kl_mat[:, l_i]
            v = v[~np.isnan(v)]
            out["by_lag"][str(d)] = {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
        for st in ("function", "content", "proper"):
            v = kl_mat[strata == st]
            v = v[~np.isnan(v)]
            out["by_stratum"][st] = {"mean": float(v.mean()), "median": float(np.median(v))}
        return out

    def _agg_m1(d_in):
        return {k: {m: float(np.mean(v)) for m, v in sub.items()} for k, sub in d_in.items()}

    mod_m1 = {
        "n_focals_all": N,
        "n_focals_m1": len(m1_set),
        "window_skip_stats": {
            "total_slots": total_slots,
            "skipped_oob": skipped_oob,
            "skipped_multi_wp": skipped_multi,
            "multi_wp_skip_frac_in_bounds": float(skipped_multi / max(1, total_slots - skipped_oob)),
        },
        "q_mass_top64_mean": float(np.nanmean(q_mass_64)),
        "q_mass_top64_median": float(np.nanmedian(q_mass_64)),
        "convergence_vs_k128": {
            ro: {
                sk: {
                    "overall_fcos": float(np.mean([x for ad in sub.values() for x in ad["fcos"]])),
                    "overall_fnrat": float(np.mean([x for ad in sub.values() for x in ad["fnrat"]])),
                    "overall_ecos": float(np.mean([x for ad in sub.values() for x in ad["ecos"]])),
                    "by_abs_d": _agg_m1(sub),
                }
                for sk, sub in d_k.items()
            }
            for ro, d_k in m1_conv.items()
        },
        "split_half_noise_floor": {
            ro: {
                "overall_fcos": float(np.mean([x for ad in sub.values() for x in ad["fcos"]])),
                "overall_fnrat": float(np.mean([x for ad in sub.values() for x in ad["fnrat"]])),
                "by_abs_d": _agg_m1(sub),
            }
            for ro, sub in m1_split.items()
        },
        "kl_unique_info": {"off_focal": _kl_summary(kl_off), "masked_focal": _kl_summary(kl_msk)},
        "elapsed_seconds": float(time.monotonic() - t0),
    }

    singles_pack = {
        "p_all_off": p_all_off, "p_all_msk": p_all_msk,
        "ell_all_off": ell_all_off, "ell_all_msk": ell_all_msk,
        "U_off": U_off, "U_msk": U_msk,
        "valid_slot": valid_slot, "top1_nonorig": top1_nonorig,
        "lags": lags, "focal_meta": [{k: r[k] for k in ("focal_idx", "sent_id", "sent_len", "focal_word", "focal_wp", "focal_tok", "word", "type_id", "stratum", "has_pm6")} for r in focals],
    }
    return mod_m1, singles_pack


# ---------------------------------------------------------------------------
# M3 (300 focals x 66 pairs) + M2 (200 subset focals x 1 triple, reusing M3 pairs!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_m3_and_m2(encoder, tokenizer, focals, singles_pack, support_ids, vocab_to_s, non_special, cfg):
    """Run M3 (300 focals x 66 pairs, 16x16=256) and M2 (200 of those focals x 1 triple, 8x8x8=512)."""
    device = cfg.runtime.device
    mcfg = cfg.marginal
    lags = list(mcfg.lags)
    L_lags = len(lags)
    M = len(support_ids)
    mask_id = tokenizer.mask_token_id
    bsz = int(cfg.runtime.batch_size)
    kp = int(mcfg.m3_pair_k)  # 16
    kt = int(mcfg.m2_triple_k)  # 8

    pair_list = [(a, b) for a in range(L_lags) for b in range(a + 1, L_lags)]
    pair_to_idx = {p: i for i, p in enumerate(pair_list)}
    n_pairs = len(pair_list)

    # Pick 300 stratified focals from has_pm6 == True (preferring all/most 12 slots single-WP)
    valid_slot = singles_pack["valid_slot"]
    by_st = defaultdict(list)
    for r in focals:
        if r["has_pm6"] and valid_slot[r["focal_idx"]].sum() >= 9:
            by_st[r["stratum"]].append(r["focal_idx"])
    rng = random.Random(int(cfg.seed) + 303)
    m3_idxs = []
    n_m3 = int(mcfg.m3_focals)
    for st in ("function", "content", "proper"):
        pool = by_st[st]
        rng.shuffle(pool)
        m3_idxs.extend(pool[:n_m3 // 3])
    rng.shuffle(m3_idxs)
    n_m3 = len(m3_idxs)

    # Persisted pair tensors [n_m3, 66, M] (fp16 ~475 MB total for both readouts)
    I_off_buf = torch.zeros(n_m3, n_pairs, M, dtype=torch.float16)
    I_msk_buf = torch.zeros(n_m3, n_pairs, M, dtype=torch.float16)
    pair_valid = np.zeros((n_m3, n_pairs), dtype=bool)
    pair_mass_buf = []

    # Accumulators for M3 12x12 tables per readout
    rel_size = {ro: [[] for _ in range(n_pairs)] for ro in ("off_focal", "masked_focal")}
    red_sign = {ro: [[] for _ in range(n_pairs)] for ro in ("off_focal", "masked_focal")}
    rel_size_e = {ro: [[] for _ in range(n_pairs)] for ro in ("off_focal", "masked_focal")}

    t0 = time.monotonic()
    for m_i, f_idx in enumerate(m3_idxs):
        rec = focals[f_idx]
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        fw = rec["focal_word"]
        fwp = rec["focal_wp"]
        fslot = int(vocab_to_s[rec["focal_tok"]].item())

        po0 = singles_pack["p_all_off"][f_idx].to(device=device, dtype=torch.float64)
        pm0 = singles_pack["p_all_msk"][f_idx].to(device=device, dtype=torch.float64)
        eo0 = singles_pack["ell_all_off"][f_idx].to(device=device, dtype=torch.float64)
        em0 = singles_pack["ell_all_msk"][f_idx].to(device=device, dtype=torch.float64)
        Uo_f = singles_pack["U_off"][f_idx].to(device=device, dtype=torch.float64)  # [12, M]
        Um_f = singles_pack["U_msk"][f_idx].to(device=device, dtype=torch.float64)
        Uo_nF = fisher_norm2(Uo_f, po0).clamp_min(1e-30).sqrt()
        Um_nF = fisher_norm2(Um_f, pm0).clamp_min(1e-30).sqrt()
        Uo_nE = Uo_f.square().sum(-1).clamp_min(1e-30).sqrt()
        Um_nE = Um_f.square().sum(-1).clamp_min(1e-30).sqrt()

        # Collect active pairs for this focal
        act_pairs = []
        for p_i, (a, b) in enumerate(pair_list):
            if valid_slot[f_idx, a] and valid_slot[f_idx, b]:
                ja = rec["word_pieces"][fw + lags[a]][0]
                jb = rec["word_pieces"][fw + lags[b]][0]
                act_pairs.append((p_i, a, b, ja, jb))
        if not act_pairs:
            continue

        # Step 1: batch all double-masked proposals q(x_j | k masked) for all active pairs of this focal!
        n_ap = len(act_pairs)
        ids_jk = base[None].expand(n_ap, L).clone()
        jas = torch.tensor([x[3] for x in act_pairs], dtype=torch.long, device=device)
        jbs = torch.tensor([x[4] for x in act_pairs], dtype=torch.long, device=device)
        ar_ap = torch.arange(n_ap, device=device)
        ids_jk[ar_ap, jas] = mask_id
        ids_jk[ar_ap, jbs] = mask_id
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            l_j = encoder(ids_jk, torch.ones(n_ap, L, dtype=torch.bool, device=device), jas, mlm=True)["logits"].float()
        l_j = l_j.masked_fill(~non_special[None, :], -torch.inf)
        q_j_full = l_j.double().softmax(-1)
        qj_vals, xj_top = q_j_full.topk(kp, dim=-1)  # [n_ap, 16]
        qj_mass = qj_vals.sum(-1)  # [n_ap]
        qj_tilde = qj_vals / qj_mass[:, None].clamp_min(1e-30)

        # Step 2: batch all n_ap * 16 conditional proposals q(x_k | x'_j filled, k masked)
        ids_k = ids_jk[:, None, :].expand(n_ap, kp, L).reshape(n_ap * kp, L).clone()
        ja_rep = jas.repeat_interleave(kp)
        jb_rep = jbs.repeat_interleave(kp)
        ids_k[torch.arange(n_ap * kp, device=device), ja_rep] = xj_top.reshape(-1)
        l_k_chunks = []
        for s_st in range(0, n_ap * kp, bsz):
            s_en = min(n_ap * kp, s_st + bsz)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                lk = encoder(ids_k[s_st:s_en], torch.ones(s_en - s_st, L, dtype=torch.bool, device=device), jb_rep[s_st:s_en], mlm=True)["logits"].float()
            l_k_chunks.append(lk)
        l_k = torch.cat(l_k_chunks, dim=0).masked_fill(~non_special[None, :], -torch.inf)
        qk_full = l_k.double().softmax(-1)
        qk_vals, xk_top = qk_full.topk(kp, dim=-1)  # [n_ap * 16, 16]
        qk_vals = qk_vals.view(n_ap, kp, kp)
        xk_top = xk_top.view(n_ap, kp, kp)
        qk_mass = qk_vals.sum(-1)  # [n_ap, 16]
        qk_tilde = qk_vals / qk_mass[:, :, None].clamp_min(1e-30)
        joint_w = (qj_tilde[:, :, None] * qk_tilde).reshape(n_ap, kp * kp)  # [n_ap, 256]
        cov_mass = (qj_vals * qk_mass).sum(-1)  # exact covered joint mass [n_ap]
        pair_mass_buf.extend(cov_mass.cpu().tolist())

        # Step 3: evaluate filled pairs in chunks of 4 pairs (4 * 256 = 1024 filled -> 2048 w/ both readouts)
        for p_st in range(0, n_ap, 4):
            p_en = min(n_ap, p_st + 4)
            n_ch = p_en - p_st
            filled_ch = base[None].expand(n_ch * kp * kp, L).clone()
            for loc_i, pi_pos in enumerate(range(p_st, p_en)):
                _, _, _, ja, jb = act_pairs[pi_pos]
                sl = slice(loc_i * kp * kp, (loc_i + 1) * kp * kp)
                filled_ch[sl, ja] = xj_top[pi_pos].repeat_interleave(kp)
                filled_ch[sl, jb] = xk_top[pi_pos].reshape(-1)
            po_ch, pm_ch = eval_filled_both_readouts(encoder, filled_ch, fwp, mask_id, support_ids, fslot, bsz)
            po_ch = po_ch.view(n_ch, kp * kp, M)
            pm_ch = pm_ch.view(n_ch, kp * kp, M)

            for loc_i, pi_pos in enumerate(range(p_st, p_en)):
                p_i, a, b, _, _ = act_pairs[pi_pos]
                w = joint_w[pi_pos]
                p_marg_o = (w[:, None] * po_ch[loc_i]).sum(dim=0)
                p_marg_m = (w[:, None] * pm_ch[loc_i]).sum(dim=0)
                D_ab_o = eo0 - probs_to_centered_logp(p_marg_o, fslot, drop_focal=True)
                D_ab_m = em0 - probs_to_centered_logp(p_marg_m, fslot, drop_focal=False)
                I_o = Uo_f[a] + Uo_f[b] - D_ab_o
                I_m = Um_f[a] + Um_f[b] - D_ab_m
                I_off_buf[m_i, p_i] = I_o.half().cpu()
                I_msk_buf[m_i, p_i] = I_m.half().cpu()
                pair_valid[m_i, p_i] = True

                for ro, I_v, U_f, UnF, UnE, p0 in (
                    ("off_focal", I_o, Uo_f, Uo_nF, Uo_nE, po0),
                    ("masked_focal", I_m, Um_f, Um_nF, Um_nE, pm0),
                ):
                    in_f = float(fisher_norm2(I_v, p0).clamp_min(0.0).sqrt().item())
                    in_e = float(I_v.square().sum().clamp_min(0.0).sqrt().item())
                    rel_size[ro][p_i].append(in_f / max(1e-30, float(UnF[a].item() + UnF[b].item())))
                    rel_size_e[ro][p_i].append(in_e / max(1e-30, float(UnE[a].item() + UnE[b].item())))
                    dot_red = float(fisher_dot(I_v, U_f[a] + U_f[b], p0).item())
                    red_sign[ro][p_i].append(1.0 if dot_red > 0.0 else 0.0)

        if (m_i + 1) % 30 == 0:
            el = time.monotonic() - t0
            print(f"[M3] {m_i + 1}/{n_m3} focals ({el:.1f}s, ~{el / (m_i + 1) * (n_m3 - m_i - 1) / 60:.1f} min left)", flush=True)

    # Summarize M3 12x12 matrices, by gap |d-d'|, and by near/far blocks
    def _summarize_m3(ro):
        rel_mat = np.zeros((L_lags, L_lags), dtype=np.float64)
        red_mat = np.zeros((L_lags, L_lags), dtype=np.float64)
        rel_e_mat = np.zeros((L_lags, L_lags), dtype=np.float64)
        by_gap = defaultdict(lambda: {"rel": [], "red": []})
        by_blk = defaultdict(lambda: {"rel": [], "red": []})
        for p_i, (a, b) in enumerate(pair_list):
            if not rel_size[ro][p_i]:
                continue
            rm = float(np.mean(rel_size[ro][p_i]))
            rd = float(np.mean(red_sign[ro][p_i]))
            re_m = float(np.mean(rel_size_e[ro][p_i]))
            rel_mat[a, b] = rel_mat[b, a] = rm
            red_mat[a, b] = red_mat[b, a] = rd
            rel_e_mat[a, b] = rel_e_mat[b, a] = re_m
            da, db = lags[a], lags[b]
            gap = abs(da - db)
            by_gap[gap]["rel"].append(rm); by_gap[gap]["red"].append(rd)
            # Block classification (near = |d|<=2, far = |d|>=4)
            is_na, is_nb = abs(da) <= 2, abs(db) <= 2
            is_fa, is_fb = abs(da) >= 4, abs(db) >= 4
            if is_na and is_nb:
                by_blk["near_x_near"]["rel"].append(rm); by_blk["near_x_near"]["red"].append(rd)
            elif (is_na and is_fb) or (is_fa and is_nb):
                by_blk["near_x_far"]["rel"].append(rm); by_blk["near_x_far"]["red"].append(rd)
            elif is_fa and is_fb:
                by_blk["far_x_far"]["rel"].append(rm); by_blk["far_x_far"]["red"].append(rd)
        return {
            "rel_size_fisher_12x12": rel_mat.tolist(),
            "rel_size_euclid_12x12": rel_e_mat.tolist(),
            "redundancy_frac_12x12": red_mat.tolist(),
            "by_gap": {str(g): {"rel_mean": float(np.mean(v["rel"])), "red_mean": float(np.mean(v["red"]))} for g, v in sorted(by_gap.items())},
            "by_block": {k: {"rel_mean": float(np.mean(v["rel"])), "red_mean": float(np.mean(v["red"]))} for k, v in by_blk.items()},
        }

    mod_m3 = {
        "n_focals": n_m3, "lags": lags,
        "pair_covered_mass_mean": float(np.mean(pair_mass_buf)),
        "pair_covered_mass_median": float(np.median(pair_mass_buf)),
        "off_focal": _summarize_m3("off_focal"),
        "masked_focal": _summarize_m3("masked_focal"),
        "elapsed_seconds": float(time.monotonic() - t0),
    }

    # --- M2: Order-2 Sufficiency on 200 focals (subset of M3, reusing exact U & I!) ---
    t_m2 = time.monotonic()
    rng_t = random.Random(int(cfg.seed) + 202)
    near3_lidxs = [i for i, d in enumerate(lags) if abs(d) <= 3]
    near2_lidxs = [i for i, d in enumerate(lags) if abs(d) <= 2]
    far4_lidxs = [i for i, d in enumerate(lags) if abs(d) >= 4]

    # Pick 100 triples within ±3 and 100 triples spanning near (|d|<=2) and far (|d|>=4)
    m2_specs = []  # (m_i, f_idx, (a,b,c), group_name)
    for m_i, f_idx in enumerate(m3_idxs):
        if len(m2_specs) >= int(mcfg.m2_focals):
            break
        want_near = len(m2_specs) < (int(mcfg.m2_focals) // 2)
        if want_near:
            avail = [i for i in near3_lidxs if valid_slot[f_idx, i]]
            if len(avail) >= 3:
                trip = tuple(sorted(rng_t.sample(avail, 3)))
                m2_specs.append((m_i, f_idx, trip, "within_pm3"))
        else:
            av_n = [i for i in near2_lidxs if valid_slot[f_idx, i]]
            av_f = [i for i in far4_lidxs if valid_slot[f_idx, i]]
            if len(av_n) >= 1 and len(av_f) >= 2:
                trip = tuple(sorted([rng_t.choice(av_n), *rng_t.sample(av_f, 2)]))
                m2_specs.append((m_i, f_idx, trip, "near_and_far"))
            elif len(av_n) >= 2 and len(av_f) >= 1:
                trip = tuple(sorted([*rng_t.sample(av_n, 2), rng_t.choice(av_f)]))
                m2_specs.append((m_i, f_idx, trip, "near_and_far"))

    n_m2 = len(m2_specs)
    trip_D_off = torch.empty(n_m2, M, dtype=torch.float16)
    trip_D_msk = torch.empty(n_m2, M, dtype=torch.float16)
    trip_R2_off = torch.empty(n_m2, M, dtype=torch.float16)
    trip_R2_msk = torch.empty(n_m2, M, dtype=torch.float16)
    m2_metrics = {ro: {"within_pm3": {"R1_F": [], "R2_F": [], "R1_E": [], "R2_E": [], "ord3_rel_F": []},
                       "near_and_far": {"R1_F": [], "R2_F": [], "R1_E": [], "R2_E": [], "ord3_rel_F": []}}
                  for ro in ("off_focal", "masked_focal")}
    triple_mass_buf = []

    for t_i, (m_i, f_idx, (a, b, c), grp) in enumerate(m2_specs):
        rec = focals[f_idx]
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        fw, fwp = rec["focal_word"], rec["focal_wp"]
        fslot = int(vocab_to_s[rec["focal_tok"]].item())
        ja, jb, jc = (rec["word_pieces"][fw + lags[x]][0] for x in (a, b, c))

        # Step 1: mask a, b, c -> top-8 x'_a
        m_abc = base.clone(); m_abc[ja] = mask_id; m_abc[jb] = mask_id; m_abc[jc] = mask_id
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            la = encoder(m_abc[None], torch.ones(1, L, dtype=torch.bool, device=device), torch.tensor([ja], device=device), mlm=True)["logits"][0].float()
        qa = la.masked_fill(~non_special, -torch.inf).double().softmax(-1)
        qa_v, xa_top = qa.topk(kt)  # [8]
        qa_m = qa_v.sum()
        qa_t = qa_v / qa_m.clamp_min(1e-30)

        # Step 2: fill a (8 rows, b & c masked) -> top-8 x'_b
        ids_b = m_abc[None].expand(kt, L).clone(); ids_b[:, ja] = xa_top
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            lb = encoder(ids_b, torch.ones(kt, L, dtype=torch.bool, device=device), torch.full((kt,), jb, device=device), mlm=True)["logits"].float()
        qb = lb.masked_fill(~non_special[None, :], -torch.inf).double().softmax(-1)
        qb_v, xb_top = qb.topk(kt, dim=-1)  # [8, 8]
        qb_m = qb_v.sum(-1)
        qb_t = qb_v / qb_m[:, None].clamp_min(1e-30)

        # Step 3: fill a, b (64 rows, c masked) -> top-8 x'_c
        ids_c = ids_b[:, None, :].expand(kt, kt, L).reshape(kt * kt, L).clone()
        ids_c[:, jb] = xb_top.reshape(-1)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            lc = encoder(ids_c, torch.ones(kt * kt, L, dtype=torch.bool, device=device), torch.full((kt * kt,), jc, device=device), mlm=True)["logits"].float()
        qc = lc.masked_fill(~non_special[None, :], -torch.inf).double().softmax(-1)
        qc_v, xc_top = qc.topk(kt, dim=-1)  # [64, 8]
        qc_v = qc_v.view(kt, kt, kt); xc_top = xc_top.view(kt, kt, kt)
        qc_m = qc_v.sum(-1)  # [8, 8]
        qc_t = qc_v / qc_m[:, :, None].clamp_min(1e-30)

        w_trip = (qa_t[:, None, None] * qb_t[:, :, None] * qc_t).reshape(kt ** 3)  # [512]
        triple_mass_buf.append(float((qa_v[:, None] * qb_v * qc_m).sum().item()))

        # Step 4: 512 filled sentences -> both readouts
        ids_512 = ids_c[:, None, :].expand(kt * kt, kt, L).reshape(kt ** 3, L).clone()
        ids_512[:, jc] = xc_top.reshape(-1)
        po_512, pm_512 = eval_filled_both_readouts(encoder, ids_512, fwp, mask_id, support_ids, fslot, bsz)

        po0 = singles_pack["p_all_off"][f_idx].to(device=device, dtype=torch.float64)
        pm0 = singles_pack["p_all_msk"][f_idx].to(device=device, dtype=torch.float64)
        eo0 = singles_pack["ell_all_off"][f_idx].to(device=device, dtype=torch.float64)
        em0 = singles_pack["ell_all_msk"][f_idx].to(device=device, dtype=torch.float64)

        D_abc_o = eo0 - probs_to_centered_logp((w_trip[:, None] * po_512).sum(dim=0), fslot, drop_focal=True)
        D_abc_m = em0 - probs_to_centered_logp((w_trip[:, None] * pm_512).sum(dim=0), fslot, drop_focal=False)

        p_ab, p_ac, p_bc = pair_to_idx[(a, b)], pair_to_idx[(a, c)], pair_to_idx[(b, c)]
        Uo = singles_pack["U_off"][f_idx].to(device=device, dtype=torch.float64)
        Um = singles_pack["U_msk"][f_idx].to(device=device, dtype=torch.float64)
        Io = I_off_buf[m_i].to(device=device, dtype=torch.float64)
        Im = I_msk_buf[m_i].to(device=device, dtype=torch.float64)

        pred1_o = Uo[a] + Uo[b] + Uo[c]
        pred2_o = pred1_o - Io[p_ab] - Io[p_ac] - Io[p_bc]
        pred1_m = Um[a] + Um[b] + Um[c]
        pred2_m = pred1_m - Im[p_ab] - Im[p_ac] - Im[p_bc]

        trip_D_off[t_i] = D_abc_o.half().cpu(); trip_R2_off[t_i] = (D_abc_o - pred2_o).half().cpu()
        trip_D_msk[t_i] = D_abc_m.half().cpu(); trip_R2_msk[t_i] = (D_abc_m - pred2_m).half().cpu()

        for ro, D_v, p1, p2, p0 in (("off_focal", D_abc_o, pred1_o, pred2_o, po0), ("masked_focal", D_abc_m, pred1_m, pred2_m, pm0)):
            df2 = float(fisher_norm2(D_v, p0).clamp_min(1e-30).item())
            de2 = float(D_v.square().sum().clamp_min(1e-30).item())
            r1f = float(fisher_norm2(D_v - p1, p0).item() / df2)
            r2f = float(fisher_norm2(D_v - p2, p0).item() / df2)
            r1e = float((D_v - p1).square().sum().item() / de2)
            r2e = float((D_v - p2).square().sum().item() / de2)
            m2_metrics[ro][grp]["R1_F"].append(r1f); m2_metrics[ro][grp]["R2_F"].append(r2f)
            m2_metrics[ro][grp]["R1_E"].append(r1e); m2_metrics[ro][grp]["R2_E"].append(r2e)
            m2_metrics[ro][grp]["ord3_rel_F"].append(float(np.sqrt(max(0.0, r2f))))

    def _agg_m2(ro):
        res = {}
        for grp in ("within_pm3", "near_and_far"):
            d = m2_metrics[ro][grp]
            res[grp] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in d.items()}
        all_d = {k: m2_metrics[ro]["within_pm3"][k] + m2_metrics[ro]["near_and_far"][k] for k in ("R1_F", "R2_F", "R1_E", "R2_E", "ord3_rel_F")}
        res["overall"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in all_d.items()}
        return res

    mod_m2 = {
        "n_triples": n_m2,
        "triple_covered_mass_mean": float(np.mean(triple_mass_buf)),
        "triple_covered_mass_median": float(np.median(triple_mass_buf)),
        "off_focal": _agg_m2("off_focal"),
        "masked_focal": _agg_m2("masked_focal"),
        "elapsed_seconds": float(time.monotonic() - t_m2),
    }

    pairs_art = {"m3_focal_indices": m3_idxs, "pair_lags": [(lags[a], lags[b]) for a, b in pair_list], "pair_valid": pair_valid, "I_off": I_off_buf, "I_msk": I_msk_buf}
    triples_art = {"specs": [(f_idx, (lags[a], lags[b], lags[c]), grp) for _, f_idx, (a, b, c), grp in m2_specs], "D_off": trip_D_off, "D_msk": trip_D_msk, "resid2_off": trip_R2_off, "resid2_msk": trip_R2_msk}
    return mod_m3, mod_m2, pairs_art, triples_art


# ---------------------------------------------------------------------------
# M4: Stability of U_d (|d| <= 3) after replacing ONE word at |d| >= 5
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_m4_stability(encoder, tokenizer, focals, singles_pack, support_ids, vocab_to_s, non_special, cfg):
    device = cfg.runtime.device
    mcfg = cfg.marginal
    lags = list(mcfg.lags)
    mask_id = tokenizer.mask_token_id
    bsz = int(cfg.runtime.batch_size)
    k_def = int(mcfg.single_k)
    valid_slot = singles_pack["valid_slot"]
    top1_nonorig = singles_pack["top1_nonorig"]

    near_lags = [-3, -2, -1, 1, 2, 3]
    near_lidxs = [lags.index(d) for d in near_lags]
    far_pos_i = [lags.index(5), lags.index(6)]
    far_neg_i = [lags.index(-5), lags.index(-6)]

    pm6_focals = [r["focal_idx"] for r in focals if r["has_pm6"]]
    sub_idxs = pm6_focals[:int(mcfg.m4_focals)]

    res = {ro: {str(d): {"fcos": [], "fnrat": [], "ecos": []} for d in near_lags} for ro in ("off_focal", "masked_focal")}
    t0 = time.monotonic()

    for f_idx in sub_idxs:
        rec = focals[f_idx]
        base = torch.tensor(rec["ids"], dtype=torch.long, device=device)
        L = len(base)
        fw, fwp = rec["focal_word"], rec["focal_wp"]
        fslot = int(vocab_to_s[rec["focal_tok"]].item())

        po0 = singles_pack["p_all_off"][f_idx].to(device=device, dtype=torch.float64)
        pm0 = singles_pack["p_all_msk"][f_idx].to(device=device, dtype=torch.float64)
        Uo_orig = singles_pack["U_off"][f_idx].to(device=device, dtype=torch.float64)
        Um_orig = singles_pack["U_msk"][f_idx].to(device=device, dtype=torch.float64)

        # Pick one valid far slot on the positive side and one on the negative side so each near d gets opposite-side edit!
        fp_pick = next((li for li in far_pos_i if valid_slot[f_idx, li] and top1_nonorig[f_idx, li] >= 0), None)
        fn_pick = next((li for li in far_neg_i if valid_slot[f_idx, li] and top1_nonorig[f_idx, li] >= 0), None)

        # Precompute perturbed sentences for positive-side edit and negative-side edit (max 2 perturbed bases per focal!)
        pert_bases = {}
        for side_key, far_li in (("pos_far", fp_pick), ("neg_far", fn_pick)):
            if far_li is None:
                continue
            p_base = base.clone()
            f_wp = rec["word_pieces"][fw + lags[far_li]][0]
            p_base[f_wp] = int(top1_nonorig[f_idx, far_li])
            po_p, pm_p = eval_filled_both_readouts(encoder, p_base[None], fwp, mask_id, support_ids, fslot, bsz)
            eo_p = probs_to_centered_logp(po_p[0], fslot, drop_focal=True)
            em_p = probs_to_centered_logp(pm_p[0], fslot, drop_focal=False)
            pert_bases[side_key] = (p_base, eo_p, em_p)

        for l_i, d in zip(near_lidxs, near_lags):
            if not valid_slot[f_idx, l_i]:
                continue
            # Prefer opposite side of focal when possible
            pref = "pos_far" if d < 0 else "neg_far"
            alt = "neg_far" if d < 0 else "pos_far"
            side_key = pref if pref in pert_bases else (alt if alt in pert_bases else None)
            if side_key is None:
                continue
            p_base, eo_p, em_p = pert_bases[side_key]
            j_wp = rec["word_pieces"][fw + d][0]
            orig_j = int(p_base[j_wp].item())

            masked_p = p_base.clone(); masked_p[j_wp] = mask_id
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                lp = encoder(masked_p[None], torch.ones(1, L, dtype=torch.bool, device=device), torch.tensor([j_wp], device=device), mlm=True)["logits"][0].float()
            qp = lp.masked_fill(~non_special, -torch.inf).double().softmax(-1)
            cands = qp.topk(k_def).indices.tolist()
            if orig_j not in cands:
                cands.append(orig_j)
            cand_t = torch.tensor(cands, dtype=torch.long, device=device)
            wt = qp[cand_t] / qp[cand_t].sum().clamp_min(1e-30)

            rows = p_base[None].expand(len(cands), L).clone()
            rows[:, j_wp] = cand_t
            po_c, pm_c = eval_filled_both_readouts(encoder, rows, fwp, mask_id, support_ids, fslot, bsz)
            uo_new = eo_p - probs_to_centered_logp((wt[:, None] * po_c).sum(dim=0), fslot, drop_focal=True)
            um_new = em_p - probs_to_centered_logp((wt[:, None] * pm_c).sum(dim=0), fslot, drop_focal=False)

            for ro, u_old, u_new, p0 in (("off_focal", Uo_orig[l_i], uo_new, po0), ("masked_focal", Um_orig[l_i], um_new, pm0)):
                res[ro][str(d)]["fcos"].append(float(fisher_cos(u_old, u_new, p0).item()))
                nr = float((fisher_norm2(u_new, p0) / fisher_norm2(u_old, p0).clamp_min(1e-30)).sqrt().item())
                res[ro][str(d)]["fnrat"].append(nr)
                res[ro][str(d)]["ecos"].append(float(euclid_cos(u_old, u_new).item()))

    def _agg(ro):
        all_fc = [x for sub in res[ro].values() for x in sub["fcos"]]
        all_nr = [x for sub in res[ro].values() for x in sub["fnrat"]]
        all_ec = [x for sub in res[ro].values() for x in sub["ecos"]]
        return {
            "overall_fcos_mean": float(np.mean(all_fc)),
            "overall_fcos_median": float(np.median(all_fc)),
            "overall_fnrat_mean": float(np.mean(all_nr)),
            "overall_fnrat_median": float(np.median(all_nr)),
            "overall_ecos_mean": float(np.mean(all_ec)),
            "by_lag": {sd: {k + "_mean": float(np.mean(v)) for k, v in sub.items()} for sd, sub in res[ro].items()},
        }

    return {
        "n_focals": len(sub_idxs),
        "near_lags": near_lags,
        "off_focal": _agg("off_focal"),
        "masked_focal": _agg("masked_focal"),
        "elapsed_seconds": float(time.monotonic() - t0),
    }


# ---------------------------------------------------------------------------
# M5: What U_d moves (form / same-POS / diff-POS / unknown) for BOTH readouts
# ---------------------------------------------------------------------------

def run_m5_categories(focals, singles_pack, support_tokens, nltk_dir, cfg):
    import nltk
    from nltk.corpus import wordnet as wn
    npath = str(nltk_dir)
    if npath not in nltk.data.path:
        nltk.data.path.insert(0, npath)
    wn.ensure_loaded()

    M = len(support_tokens)
    lags = singles_pack["lags"]
    N = len(focals)
    valid_slot = singles_pack["valid_slot"]

    cache = {}
    def get_info(tok_l):
        if tok_l not in cache:
            syns = wn.synsets(tok_l)
            pos = {("a" if s.pos() == "s" else s.pos()) for s in syns}
            lems = {tok_l}
            for p in ("n", "v", "a", "r"):
                m = wn.morphy(tok_l, p)
                if m:
                    lems.add(m)
            cache[tok_l] = (pos, lems)
        return cache[tok_l]

    sup_is_sub = [t.startswith("##") for t in support_tokens]
    sup_lower = [t.lower() for t in support_tokens]
    sup_info = [get_info(tl) for tl in sup_lower]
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

    rng = np.random.default_rng(int(cfg.seed) + 505)
    perm_other = rng.permutation(N)
    if (perm_other == np.arange(N)).any():
        perm_other = np.roll(perm_other, 1)
    strata = np.asarray([r["stratum"] for r in focals])

    def _eval_readout(p_all_t, U_t):
        p_np = p_all_t.float().numpy()
        u_np = U_t.float().numpy()
        pos_sh = np.full((N, len(lags), 4), np.nan, dtype=np.float64)
        neg_sh = np.full((N, len(lags), 4), np.nan, dtype=np.float64)
        rand_pos = np.full((N, len(lags), 4), np.nan, dtype=np.float64)
        pall_sh = np.zeros((N, 4), dtype=np.float64)
        for i, rec in enumerate(focals):
            p = p_np[i]
            cats = type_cat[rec["word"]]
            cats_r = type_cat[focals[int(perm_other[i])]["word"]]
            for c in range(4):
                pall_sh[i, c] = float(p[cats == c].sum())
            for l_i in range(len(lags)):
                if not valid_slot[i, l_i]:
                    continue
                u = u_np[i, l_i]
                dp = p * (u - float((p * u).sum()))
                pm, nm = dp > 0, dp < 0
                pt, nt = float(dp[pm].sum()), float((-dp[nm]).sum())
                for c in range(4):
                    mc, mr = cats == c, cats_r == c
                    pos_sh[i, l_i, c] = float(dp[pm & mc].sum() / max(1e-30, pt))
                    neg_sh[i, l_i, c] = float((-dp[nm & mc].sum()) / max(1e-30, nt))
                    rand_pos[i, l_i, c] = float(dp[pm & mr].sum() / max(1e-30, pt))

        def _sum_mask(mask):
            return {
                "n": int(mask.sum()),
                "p_all_baseline": {cat_names[c]: float(pall_sh[mask, c].mean()) for c in range(4)},
                "by_lag": {
                    str(lags[l_i]): {
                        "pos": {cat_names[c]: float(np.nanmean(pos_sh[mask, l_i, c])) for c in range(4)},
                        "neg": {cat_names[c]: float(np.nanmean(neg_sh[mask, l_i, c])) for c in range(4)},
                        "rand_other_pos": {cat_names[c]: float(np.nanmean(rand_pos[mask, l_i, c])) for c in range(4)},
                    }
                    for l_i in range(len(lags))
                },
            }
        return {"overall": _sum_mask(np.ones(N, dtype=bool)), "by_stratum": {st: _sum_mask(strata == st) for st in ("function", "content", "proper")}}

    return {
        "lags": lags, "categories": list(cat_names),
        "off_focal": _eval_readout(singles_pack["p_all_off"], singles_pack["U_off"]),
        "masked_focal": _eval_readout(singles_pack["p_all_msk"], singles_pack["U_msk"]),
    }
