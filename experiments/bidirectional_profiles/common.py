"""Shared marginalised-removal primitives, Fisher geometry, WordNet categories, and checkpointing."""
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

PRE_SENT_PUNCT = {".", "!", "?", ";", ":", '"', "'", "``", "''", "(", "["}
SENT_END_PUNCT = {".", "!", "?"}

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

CAT_NAMES = ("form_variant", "diff_lemma_same_pos", "diff_lemma_diff_pos", "unknown")


# ---------------------------------------------------------------------------
# Budget & atomic checkpoint helpers
# ---------------------------------------------------------------------------

class BudgetTracker:
    def __init__(self, total_hours, checkpoint_minutes=15.0):
        self.t0 = time.monotonic()
        self.total_sec = float(total_hours) * 3600.0
        self.ckpt_sec = float(checkpoint_minutes) * 60.0

    def elapsed(self):
        return time.monotonic() - self.t0

    def remaining(self):
        return max(0.0, self.total_sec - self.elapsed())

    def module_allowance(self, soft_hours, reserve_hours=0.5):
        rem = max(0.0, self.remaining() - reserve_hours * 3600.0)
        return min(float(soft_hours) * 3600.0, max(300.0, rem))


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# MLM head slicing on shared support S, probability/log-prob & Fisher algebra
# ---------------------------------------------------------------------------

def build_single_wp_candidate_mask(tokenizer, device):
    special = set(tokenizer.all_special_ids)
    V = len(tokenizer)
    toks = tokenizer.convert_ids_to_tokens(list(range(V)))
    mask = [
        (i not in special) and (not t.startswith("##")) and (not t.startswith("[unused"))
        for i, t in enumerate(toks)
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


def extract_mlm_support_head(bert_mlm, support_ids):
    """Extract (E_S [M, 768], b_S [M]) in float32 & float16 from BertForMaskedLM decoder."""
    dec = bert_mlm.cls.predictions.decoder
    w_s = dec.weight.detach()[support_ids]  # [M, 768]
    b_s = dec.bias.detach()[support_ids]    # [M]
    return {
        "E_S_f32": w_s.float().contiguous(),
        "b_S_f32": b_s.float().contiguous(),
        "E_S_f16": w_s.half().contiguous(),
        "b_S_f16": b_s.half().contiguous(),
    }


@torch.no_grad()
def bert_hidden_and_support_logits(bert_mlm, ids, attn, pos_b, pos_t, head_s):
    """Run BertModel in fp16, slice hidden[pos_b, pos_t], apply transform -> (h, t, logits_S [N, M])."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        hidden = bert_mlm.bert(input_ids=ids, attention_mask=attn, return_dict=False)[0]
        h_sel = hidden[pos_b, pos_t]  # [N, 768]
        t_sel = bert_mlm.cls.predictions.transform(h_sel)  # [N, 768]
        logits_s = torch.nn.functional.linear(t_sel, head_s["E_S_f16"], head_s["b_S_f16"])
    return h_sel, t_sel, logits_s


@torch.no_grad()
def bert_full_vocab_logits(bert_mlm, ids, attn, pos_b, pos_t):
    """Run BertModel in fp16, slice hidden[pos_b, pos_t], apply full MLM head -> logits [N, V] float32."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        hidden = bert_mlm.bert(input_ids=ids, attention_mask=attn, return_dict=False)[0]
        h_sel = hidden[pos_b, pos_t]
        logits = bert_mlm.cls(h_sel)
    return logits.float()


def support_probs_and_logp_vec(logits_s, focal_slots):
    """Vectorized [N, M] logits_s with per-row focal_slots [N] (-1 => no drop, >=0 => drop that slot).
    Returns (p [N, M], ell [N, M]) in float64."""
    l_s = logits_s.double().clone()
    N, M = l_s.shape
    drop = focal_slots >= 0
    if drop.any():
        d_rows = drop.nonzero(as_tuple=True)[0]
        d_cols = focal_slots[d_rows]
        l_s[d_rows, d_cols] = -torch.inf
        log_p = l_s.log_softmax(-1)
        p = log_p.exp()
        p[d_rows, d_cols] = 0.0
        log_p[d_rows, d_cols] = 0.0
        denom = torch.where(drop, float(M - 1), float(M))[:, None]
        mean_l = log_p.sum(-1, keepdim=True) / denom
        ell = log_p - mean_l
        ell[d_rows, d_cols] = 0.0
        return p, ell
    log_p = l_s.log_softmax(-1)
    p = log_p.exp()
    return p, log_p - log_p.mean(-1, keepdim=True)


def probs_to_centered_logp_vec(p_s, focal_slots):
    """Vectorized [N, M] probabilities -> centered log-probs in float64, respecting per-row focal_slots."""
    N, M = p_s.shape
    lp = p_s.clamp_min(1e-30).log()
    drop = focal_slots >= 0
    if drop.any():
        d_rows = drop.nonzero(as_tuple=True)[0]
        d_cols = focal_slots[d_rows]
        lp[d_rows, d_cols] = 0.0
        denom = torch.where(drop, float(M - 1), float(M))[:, None]
        mean_l = lp.sum(-1, keepdim=True) / denom
        ell = lp - mean_l
        ell[d_rows, d_cols] = 0.0
        return ell
    return lp - lp.mean(-1, keepdim=True)


def fisher_center(x, p):
    return x - (x * p).sum(-1, keepdim=True)


def fisher_dot(x, y, p):
    return (p * fisher_center(x, p) * fisher_center(y, p)).sum(-1)


def fisher_norm2(x, p):
    xc = fisher_center(x, p)
    return (p * xc * xc).sum(-1)


def fisher_norm(x, p):
    return fisher_norm2(x, p).clamp_min(0.0).sqrt()


def fisher_cos(x, y, p):
    nx = fisher_norm2(x, p).clamp_min(1e-30).sqrt()
    ny = fisher_norm2(y, p).clamp_min(1e-30).sqrt()
    return fisher_dot(x, y, p) / (nx * ny)


def kl_div_vec(p, q, focal_slots):
    """Vectorized KL(p || q) [N] in float64; masked slot has p=0 so contributes 0."""
    diff = p.clamp_min(1e-30).log() - q.clamp_min(1e-30).log()
    term = p * diff
    drop = focal_slots >= 0
    if drop.any():
        d_rows = drop.nonzero(as_tuple=True)[0]
        term[d_rows, focal_slots[d_rows]] = 0.0
    return term.sum(-1).clamp_min(0.0)


# ---------------------------------------------------------------------------
# WordNet POS / Lemma / Category classifier (matches interaction_expansion T5)
# ---------------------------------------------------------------------------

class CategoryClassifier:
    """Maps any word string -> [M] uint8 category vector over support S (0=form,1=samePOS,2=diffPOS,3=unk)."""

    def __init__(self, support_tokens, nltk_dir):
        import nltk
        from nltk.corpus import wordnet as wn
        npath = str(nltk_dir)
        if npath not in nltk.data.path:
            nltk.data.path.insert(0, npath)
        wn.ensure_loaded()
        self.wn = wn
        self.M = len(support_tokens)
        self._info_cache = {}
        self._cat_cache = {}
        self._sup_is_sub = [t.startswith("##") for t in support_tokens]
        self._sup_lower = [t.lower() for t in support_tokens]
        self._sup_info = [self.get_word_info(tl) for tl in self._sup_lower]

    def get_word_info(self, tok_l):
        if tok_l not in self._info_cache:
            syns = self.wn.synsets(tok_l)
            pos = {("a" if s.pos() == "s" else s.pos()) for s in syns}
            lems = {tok_l}
            for p in ("n", "v", "a", "r"):
                m = self.wn.morphy(tok_l, p)
                if m:
                    lems.add(m)
            self._info_cache[tok_l] = (pos, lems)
        return self._info_cache[tok_l]

    def wn_lemma_freq(self, word, wn_pos=None):
        syns = self.wn.synsets(word.lower(), pos=wn_pos) if wn_pos else self.wn.synsets(word.lower())
        return sum(l.count() for s in syns for l in s.lemmas())

    def categories_for_word(self, word):
        if word in self._cat_cache:
            return self._cat_cache[word]
        wl = word.lower()
        w_pos, w_lems = self.get_word_info(wl)
        uk_us = UK_US_MAP.get(wl, set())
        arr = np.full(self.M, 3, dtype=np.uint8)
        for v_i in range(self.M):
            if self._sup_is_sub[v_i]:
                arr[v_i] = 0
                continue
            vl = self._sup_lower[v_i]
            v_pos, v_lems = self._sup_info[v_i]
            if vl == wl or (vl in uk_us) or bool(w_lems & v_lems):
                arr[v_i] = 0
            elif w_pos and v_pos:
                arr[v_i] = 1 if bool(w_pos & v_pos) else 2
            else:
                arr[v_i] = 3
        self._cat_cache[word] = arr
        return arr

    def is_form_variant(self, w1, w2):
        a, b = w1.lower(), w2.lower()
        if a == b or b in UK_US_MAP.get(a, set()):
            return True
        _, la = self.get_word_info(a)
        _, lb = self.get_word_info(b)
        return bool(la & lb)


def linearized_cat_shares(U_vec, p_vec, cats_np):
    """Compute (pos_shares [4], neg_shares [4]) of dp = p * (U - E_p[U]) on full support S."""
    dp = (p_vec * fisher_center(U_vec, p_vec)).detach().cpu().numpy()
    pm = dp > 0.0
    nm = dp < 0.0
    pt = float(dp[pm].sum())
    nt = float((-dp[nm]).sum())
    pos = np.zeros(4, dtype=np.float32)
    neg = np.zeros(4, dtype=np.float32)
    if pt > 1e-30:
        for c in range(4):
            pos[c] = float(dp[pm & (cats_np == c)].sum() / pt)
    if nt > 1e-30:
        for c in range(4):
            neg[c] = float((-dp[nm & (cats_np == c)].sum()) / nt)
    return pos, neg


# ---------------------------------------------------------------------------
# Tokenization & target-centered windowing (<= max_length WordPieces)
# ---------------------------------------------------------------------------

def tokenize_words_windowed(tokenizer, words, target_wi, max_length=128):
    """Tokenize word list; if > max_length WPs, crop symmetrically around target_wi.
    Returns dict(words, ids, word_pieces, target_wi) or None if target out of bounds."""
    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=True, truncation=False)
    ids = enc["input_ids"]
    if len(ids) <= max_length:
        wids = enc.word_ids()
        wps = [[] for _ in range(len(words))]
        for p, wi in enumerate(wids):
            if wi is not None:
                wps[wi].append(p)
        return {"words": list(words), "ids": ids, "word_pieces": wps, "target_wi": target_wi}

    # Crop words around target_wi to fit within max_length (reserving 2 for [CLS]/[SEP])
    per_w = [len(tokenizer(w, add_special_tokens=False)["input_ids"]) for w in words]
    budget = max_length - 2
    lo = hi = target_wi
    used = per_w[target_wi]
    if used > budget:
        return None
    while True:
        can_l = lo > 0 and used + per_w[lo - 1] <= budget
        can_r = hi + 1 < len(words) and used + per_w[hi + 1] <= budget
        if not can_l and not can_r:
            break
        # Grow the side with fewer words from target_wi first
        if can_l and (not can_r or (target_wi - lo) <= (hi - target_wi)):
            lo -= 1
            used += per_w[lo]
        elif can_r:
            hi += 1
            used += per_w[hi]
    sub_words = words[lo:hi + 1]
    new_twi = target_wi - lo
    enc = tokenizer(sub_words, is_split_into_words=True, add_special_tokens=True, truncation=False)
    ids = enc["input_ids"]
    if len(ids) > max_length:
        # Rare WordPiece re-tokenization edge case: trim one more word from farther end
        while len(ids) > max_length and len(sub_words) > 1:
            if new_twi > len(sub_words) - 1 - new_twi:
                sub_words = sub_words[1:]
                new_twi -= 1
            else:
                sub_words = sub_words[:-1]
            enc = tokenizer(sub_words, is_split_into_words=True, add_special_tokens=True, truncation=False)
            ids = enc["input_ids"]
    wids = enc.word_ids()
    wps = [[] for _ in range(len(sub_words))]
    for p, wi in enumerate(wids):
        if wi is not None:
            wps[wi].append(p)
    return {"words": list(sub_words), "ids": ids, "word_pieces": wps, "target_wi": new_twi}


def load_token_frequencies(pmi_run_dir):
    """Load WikiText-103 token unigram counts if available from coupling_distribution Forge run."""
    p = Path(pmi_run_dir) / "corpus_pair_pmi.pt"
    if not p.exists():
        return None
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        for key in ("tok_counts", "unigram", "token_counts", "word_counts"):
            if key in obj:
                return obj[key]
    except Exception:
        return None
    return None
