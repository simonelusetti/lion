"""Reusable SWORDS windowing, grammatical inflection, alphabetic candidate mask, and WordNet relation helpers."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import lemminflect
import numpy as np
import torch

from library.far_classes import eligible_slot_mask
from library.marginal import bert_full_vocab_logits


INFLECTED_TAGS = {"VBD", "VBZ", "VBG", "VBN", "NNS", "JJR", "JJS", "RBR", "RBS"}
SWORDS_POS_ORDER = ("NOUN", "VERB", "ADJ", "ADV")


def window_around_target(tokenizer, words, twi, max_len=128):
    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        per_w = [len(tokenizer(w, add_special_tokens=False)["input_ids"]) for w in words]
        budget = max_len - 2
        lo = hi = twi
        used = per_w[twi]
        if used > budget:
            return None
        while True:
            cl = lo > 0 and used + per_w[lo - 1] <= budget
            cr = hi + 1 < len(words) and used + per_w[hi + 1] <= budget
            if not cl and not cr:
                break
            if cl and (not cr or (twi - lo) <= (hi - twi)):
                lo -= 1
                used += per_w[lo]
            elif cr:
                hi += 1
                used += per_w[hi]
        words = words[lo:hi + 1]
        twi = twi - lo
        enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
        ids = enc["input_ids"]
        while len(ids) > max_len and len(words) > 1:
            if twi > len(words) - 1 - twi:
                words = words[1:]
                twi -= 1
            else:
                words = words[:-1]
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
    wids = enc.word_ids()
    wps = [[] for _ in range(len(words))]
    for p, wi in enumerate(wids):
        if wi is not None:
            wps[wi].append(p)
    return words, ids, wps, twi


def copy_case(target_word, inflected):
    if not inflected:
        return inflected
    if len(target_word) > 1 and target_word.isupper():
        return inflected.upper()
    if target_word[0].isupper():
        return inflected[0].upper() + inflected[1:]
    return inflected.lower()


def inflect_substitute(lemma, tag, target_word):
    base = lemma.strip().lower()
    if tag in INFLECTED_TAGS:
        forms = lemminflect.getInflection(base, tag=tag)
        form = forms[0] if forms else base
    else:
        form = base
    return copy_case(target_word, form)


def build_alpha_word_mask(tokenizer, cand_mask_device):
    """Subset of single-WP candidate mask containing strictly alphabetic word tokens."""
    cand_cpu = cand_mask_device.detach().cpu().numpy()
    toks = tokenizer.convert_ids_to_tokens(list(range(len(cand_cpu))))
    alpha = np.array([bool(cand_cpu[i] and isinstance(t, str) and len(t) > 0 and t.isalpha()) for i, t in enumerate(toks)], dtype=bool)
    return torch.tensor(alpha, dtype=torch.bool, device=cand_mask_device.device)


def weights_from_raw_p(p_raw, weight_name):
    C = len(p_raw)
    q = p_raw / max(1e-30, float(p_raw.sum()))
    unif = np.full(C, 1.0 / C, dtype=np.float64)
    if weight_name == "q_mix":
        return 0.5 * q + 0.5 * unif
    if weight_name == "q":
        w = np.maximum(q, 1e-12)
        return w / w.sum()
    if weight_name == "uniform":
        return unif
    raise ValueError(f"Unknown weight: {weight_name}")


@torch.no_grad()
def reconstruct_items_from_prev_artefacts(prev_records, assets_dir, bert_mlm, tokenizer, cand_mask, alpha_mask, *, max_len=128, k_candidates=32):
    """Reconstruct exact SWORDS item contexts and candidate token IDs aligned bit-for-bit to prev_records
    (reusing prev_records' ptb_tag, idx_b, p_raw_a, sub_cls_a, wn_rels_a, swords_pos without re-running spaCy or WordNet)."""
    device = cand_mask.device
    mask_id = tokenizer.mask_token_id
    cand_cpu = cand_mask.detach().cpu().numpy()
    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    wanted = {r["item_id"]: r for r in prev_records}

    def _swp_tid(word):
        ids = tokenizer(word, add_special_tokens=False)["input_ids"]
        return int(ids[0]) if len(ids) == 1 and bool(cand_cpu[ids[0]]) else -1

    raw_map = {}
    for split in ("dev", "test"):
        with gzip.open(Path(assets_dir) / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            subs_by_t[sub["target_id"]].append((sub["substitute"], labs.count("TRUE") / max(1, len(labs))))
        for tid_s, tinfo in data["targets"].items():
            iid = f"{split}/{tid_s}"
            if iid not in wanted:
                continue
            orig_w = tinfo["target"]
            orig_tid = _swp_tid(orig_w)
            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"])
            off_e = off_s + len(orig_w)
            spans = pretok(ctx)
            words = [w for w, _ in spans]
            twi = next(wi for wi, (w, (a, b)) in enumerate(spans) if (a <= off_s and b >= off_e and w == orig_w) or (a == off_s and w == orig_w))
            w_sub, ids, wps, new_twi = window_around_target(tokenizer, words, twi, max_len=max_len)
            elig, _ = eligible_slot_mask(w_sub, wps, ids, cand_cpu)
            elig[new_twi] = False
            raw_map[iid] = {
                "orig_word": orig_w, "orig_tid": orig_tid,
                "words": list(w_sub), "ids": list(ids), "word_pieces": list(wps),
                "elig": [bool(x) for x in elig], "target_wi": int(new_twi), "target_wp": int(wps[new_twi][0]),
                "raw_subs": subs_by_t.get(tid_s, []),
            }

    items = []
    max_p_err = 0.0
    for prev in prev_records:
        iid = prev["item_id"]
        rm = raw_map[iid]
        ptb_tag = prev["ptb_tag"]
        base = torch.tensor(rm["ids"], dtype=torch.long, device=device)
        L = len(base)
        fwp = rm["target_wp"]
        m_ids = base.clone()
        m_ids[fwp] = mask_id
        logits = bert_full_vocab_logits(
            bert_mlm, m_ids[None], torch.ones(1, L, dtype=torch.bool, device=device),
            torch.tensor([0], device=device), torch.tensor([fwp], device=device),
        )[0]
        p_full = logits.double().softmax(-1)
        p_alpha = logits.masked_fill(~alpha_mask, -torch.inf).double().softmax(-1)
        top32_ids = p_alpha.topk(k_candidates).indices.tolist()

        sub_tids = set()
        for raw_sub, _ in rm["raw_subs"]:
            rs = raw_sub.strip()
            if not rs or len(rs.split()) > 1:
                continue
            infl_w = inflect_substitute(rs, ptb_tag, rm["orig_word"])
            stid = _swp_tid(infl_w)
            if stid >= 0 and stid != rm["orig_tid"]:
                sub_tids.add(stid)

        cands_a = [rm["orig_tid"]]
        seen = {rm["orig_tid"]}
        for t in top32_ids:
            if t not in seen:
                cands_a.append(int(t))
                seen.add(int(t))
        for t in sorted(sub_tids):
            if t not in seen:
                cands_a.append(int(t))
                seen.add(int(t))

        p_check = p_full[torch.tensor(cands_a, dtype=torch.long, device=device)].cpu().numpy().astype(np.float64)
        assert len(cands_a) == len(prev["p_raw_a"]), f"Cand len mismatch on {iid}: {len(cands_a)} vs {len(prev['p_raw_a'])}"
        err = float(np.max(np.abs(p_check - prev["p_raw_a"])))
        max_p_err = max(max_p_err, err)
        assert err < 1e-4, f"p_raw_a mismatch {err} on {iid}"

        twi = rm["target_wi"]
        all_k = [k for k in range(len(rm["elig"])) if rm["elig"][k] and k != twi]
        abs_d = np.array([abs(k - twi) for k in all_k], dtype=np.int32)
        signed_d = np.array([k - twi for k in all_k], dtype=np.int32)
        assert len(all_k) == prev["n_slots"] and int(abs_d.max()) == prev["c_max"], f"Slot mismatch on {iid}"

        items.append({
            "item_id": iid,
            "orig_word": rm["orig_word"],
            "orig_tid": rm["orig_tid"],
            "swords_pos": prev["swords_pos"],
            "ptb_tag": ptb_tag,
            "words": rm["words"],
            "ids": rm["ids"],
            "word_pieces": rm["word_pieces"],
            "target_wi": twi,
            "target_wp": fwp,
            "all_k": all_k,
            "abs_d": abs_d,
            "signed_d": signed_d,
            "c_max": int(abs_d.max()),
            "cands_a": cands_a,
            "cand_words_a": tokenizer.convert_ids_to_tokens(cands_a),
            "idx_b": list(prev["idx_b"]),
            "p_raw_a": np.asarray(prev["p_raw_a"], dtype=np.float64),
            "sub_cls_a": list(prev["sub_cls_a"]),
            "wn_rels_a": list(prev["wn_rels_a"]),
            "prev_none_ref": prev["configs"]["b|r1|q_mix"],
        })
    return items, max_p_err
