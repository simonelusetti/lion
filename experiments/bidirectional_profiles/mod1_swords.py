"""Module 1 — SWORDS bidirectional profiles under ORIG / FORM / MEANING / PURE-FORM switches."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from experiments.bidirectional_profiles.common import (
    CAT_NAMES,
    SENT_END_PUNCT,
    UK_US_MAP,
    atomic_torch_save,
    bert_full_vocab_logits,
    bert_hidden_and_support_logits,
    fisher_cos,
    fisher_norm,
    fisher_norm2,
    kl_div_vec,
    linearized_cat_shares,
    load_token_frequencies,
    probs_to_centered_logp_vec,
    support_probs_and_logp_vec,
    tokenize_words_windowed,
)

SWORDS_TO_WN_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}


def _is_single_wp(tokenizer, word, cand_mask_cpu):
    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        return -1
    tid = int(ids[0])
    return tid if bool(cand_mask_cpu[tid]) else -1


def build_swords_instances(tokenizer, cat_clf, cand_mask, cfg):
    """Build SWORDS instances with ORIG, FORM, MEANING, PURE-FORM single-WP versions."""
    assets = Path(cfg.paths.assets_dir)
    pcfg = cfg.profiles
    max_len = int(cfg.encoder.max_length)
    form_hi = float(pcfg.swords_form_thresh)
    form_fb = float(pcfg.swords_form_fallback)
    max_per = int(pcfg.swords_max_per_cell)
    cand_mask_cpu = cand_mask.detach().cpu().numpy()

    # Load WikiText-103 token unigram counts if available for frequency matching
    tok_freq = load_token_frequencies(cfg.paths.pmi_run)
    freq_source = "wikitext103_token_counts" if tok_freq is not None else "wordnet_lemma_counts"

    def log_freq(word, tid, wn_pos):
        if tok_freq is not None:
            if isinstance(tok_freq, dict):
                c = float(tok_freq.get(tid, tok_freq.get(word, 0)))
            else:
                c = float(tok_freq[tid].item()) if tid < len(tok_freq) else 0.0
            if c > 0:
                return math.log1p(c)
        return math.log1p(float(cat_clf.wn_lemma_freq(word, wn_pos)))

    pretok = tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str
    instances = []
    stats = Counter()
    freq_gaps = []
    pure_form_kinds = Counter()

    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as f:
            data = json.load(f)
        subs_by_t = defaultdict(list)
        for sid, sub in data["substitutes"].items():
            labs = data["substitute_labels"][sid]
            sc = labs.count("TRUE") / max(1, len(labs))
            subs_by_t[sub["target_id"]].append((sub["substitute"], sc))

        for tid, tinfo in sorted(data["targets"].items()):
            stats["raw_targets"] += 1
            orig_w = tinfo["target"]
            orig_tid = _is_single_wp(tokenizer, orig_w, cand_mask_cpu)
            if orig_tid < 0:
                stats["skip_target_multi_wp"] += 1
                continue

            ctx = data["contexts"][tinfo["context_id"]]["context"]
            off_s = int(tinfo["offset"])
            off_e = off_s + len(orig_w)
            spans = pretok(ctx)
            words = [w for w, _ in spans]
            twi = None
            for wi, (w, (a, b)) in enumerate(spans):
                if a <= off_s and b >= off_e and w == orig_w:
                    twi = wi
                    break
            if twi is None:
                # Try substring alignment if attached to punctuation
                for wi, (w, (a, b)) in enumerate(spans):
                    if a == off_s and w == orig_w:
                        twi = wi
                        break
            if twi is None:
                stats["skip_align_fail"] += 1
                continue

            tok_pack = tokenize_words_windowed(tokenizer, words, twi, max_length=max_len)
            if tok_pack is None:
                stats["skip_window_fail"] += 1
                continue
            new_twi = tok_pack["target_wi"]
            if len(tok_pack["word_pieces"][new_twi]) != 1:
                stats["skip_ctx_multi_wp"] += 1
                continue
            fwp = tok_pack["word_pieces"][new_twi][0]
            if tok_pack["ids"][fwp] != orig_tid:
                stats["skip_tid_mismatch"] += 1
                continue

            wn_pos = SWORDS_TO_WN_POS.get(tinfo.get("pos", ""), None)
            orig_lf = log_freq(orig_w, orig_tid, wn_pos)

            # Deduplicate single-WP substitutes for this target
            cand_best = {}
            for sub_w, sc in subs_by_t.get(tid, []):
                if sub_w == orig_w or sub_w.lower() == orig_w.lower():
                    continue
                s_tid = _is_single_wp(tokenizer, sub_w, cand_mask_cpu)
                if s_tid < 0:
                    continue
                if sub_w not in cand_best or sc > cand_best[sub_w][1]:
                    cand_best[sub_w] = (s_tid, sc)

            # FORM switches: high acceptability tier & same WordNet POS
            def _pos_match(w):
                if wn_pos is None:
                    return True
                pos_set, _ = cat_clf.get_word_info(w.lower())
                return wn_pos in pos_set

            form_pool = [
                (sub_w, s_tid, sc, abs(log_freq(sub_w, s_tid, wn_pos) - orig_lf))
                for sub_w, (s_tid, sc) in cand_best.items()
                if sc >= form_hi and _pos_match(sub_w)
            ]
            used_thresh = form_hi
            if not form_pool:
                form_pool = [
                    (sub_w, s_tid, sc, abs(log_freq(sub_w, s_tid, wn_pos) - orig_lf))
                    for sub_w, (s_tid, sc) in cand_best.items()
                    if sc >= form_fb and _pos_match(sub_w)
                ]
                if form_pool:
                    used_thresh = form_fb
            form_pool.sort(key=lambda x: (-x[2], x[3], x[0]))
            form_picks = form_pool[:max_per]

            # MEANING switches: score == 0.0, same POS, not form variant, closest log-frequency
            mean_pool = [
                (sub_w, s_tid, sc, abs(log_freq(sub_w, s_tid, wn_pos) - orig_lf))
                for sub_w, (s_tid, sc) in cand_best.items()
                if sc == 0.0 and _pos_match(sub_w) and (not cat_clf.is_form_variant(orig_w, sub_w))
            ]
            mean_pool.sort(key=lambda x: (x[3], x[0]))
            mean_picks = mean_pool[:max_per]
            for x in mean_picks:
                freq_gaps.append(x[3])

            # PURE-FORM switch: UK/US spelling OR case-only (when not sentence-initial)
            pure_picks = []
            # 1) UK/US spelling
            for alt in sorted(UK_US_MAP.get(orig_w.lower(), set())):
                alt_cased = alt.capitalize() if orig_w[0].isupper() else alt
                a_tid = _is_single_wp(tokenizer, alt_cased, cand_mask_cpu)
                if a_tid >= 0 and a_tid != orig_tid:
                    pure_picks.append((alt_cased, a_tid, "uk_us"))
                    pure_form_kinds["uk_us"] += 1
                    break
            # 2) Case-only (if not sentence-initial and no UK/US found)
            if not pure_picks:
                not_sent_init = (new_twi > 0) and (tok_pack["words"][new_twi - 1] not in SENT_END_PUNCT)
                if not_sent_init and orig_w.isalpha():
                    alt_c = None
                    if orig_w.islower():
                        alt_c = orig_w.capitalize()
                    elif orig_w[0].isupper() and orig_w[1:].islower():
                        alt_c = orig_w.lower()
                    if alt_c and alt_c != orig_w:
                        a_tid = _is_single_wp(tokenizer, alt_c, cand_mask_cpu)
                        if a_tid >= 0 and a_tid != orig_tid:
                            pure_picks.append((alt_c, a_tid, "case_only"))
                            pure_form_kinds["case_only"] += 1

            versions = [{"cell": "ORIG", "word": orig_w, "tok_id": orig_tid, "score": 1.0, "meta": "orig"}]
            for sub_w, s_tid, sc, fg in form_picks:
                versions.append({"cell": "FORM", "word": sub_w, "tok_id": s_tid, "score": float(sc), "meta": f"thresh={used_thresh}"})
            for sub_w, s_tid, sc, fg in mean_picks:
                versions.append({"cell": "MEANING", "word": sub_w, "tok_id": s_tid, "score": 0.0, "meta": f"lfgap={fg:.3f}"})
            for sub_w, s_tid, kind in pure_picks:
                versions.append({"cell": "PURE_FORM", "word": sub_w, "tok_id": s_tid, "score": 1.0, "meta": kind})

            if len(versions) < 2:
                stats["skip_no_edits"] += 1
                continue

            stats["kept_instances"] += 1
            for v in versions:
                stats["ver_" + v["cell"]] += 1
            instances.append({
                "inst_id": f"{split}/{tid}",
                "split": split,
                "pos": tinfo.get("pos", "UNK"),
                "words": tok_pack["words"],
                "ids": tok_pack["ids"],
                "word_pieces": tok_pack["word_pieces"],
                "target_wi": new_twi,
                "target_wp": fwp,
                "versions": versions,
            })

    summary = {
        "counts": dict(stats),
        "form_score_threshold": form_hi,
        "form_score_fallback": form_fb,
        "meaning_freq_source": freq_source,
        "meaning_log_freq_gap_median": float(np.median(freq_gaps)) if freq_gaps else float("nan"),
        "meaning_log_freq_gap_p75": float(np.percentile(freq_gaps, 75)) if freq_gaps else float("nan"),
        "pure_form_breakdown": dict(pure_form_kinds),
    }
    return instances, summary


@torch.no_grad()
def _run_batched_support(bert_mlm, ids_2d, pos_b_list, pos_t_list, head_s, batch_size):
    """Evaluate ids_2d [N_rows, L] in chunks, extracting logits_S at per-row positions -> [N_pts, M].
    pos_b_list & pos_t_list index into ids_2d (sorted by pos_b_list!)."""
    device = ids_2d.device
    N_rows, L = ids_2d.shape
    M = head_s["E_S_f16"].shape[0]
    pos_b = torch.as_tensor(pos_b_list, dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pos_t_list, dtype=torch.long, device=device)
    out = torch.empty(len(pos_b), M, dtype=torch.float16, device=device)

    # Map row ranges [start, end) to point slices via searchsorted (pos_b is non-decreasing)
    for start in range(0, N_rows, batch_size):
        end = min(N_rows, start + batch_size)
        p0 = int(torch.searchsorted(pos_b, start, right=False).item())
        p1 = int(torch.searchsorted(pos_b, end, right=False).item())
        if p0 == p1:
            continue
        chunk_ids = ids_2d[start:end]
        attn = torch.ones(end - start, L, dtype=torch.bool, device=device)
        _, _, ls = bert_hidden_and_support_logits(
            bert_mlm, chunk_ids, attn, pos_b[p0:p1] - start, pos_t[p0:p1], head_s,
        )
        out[p0:p1] = ls
    return out


@torch.no_grad()
def compute_one_swords_instance(inst, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, batch_size, device):
    """Compute R_w(vis), E_w(vis), E_w(msk) for all versions of one SWORDS instance."""
    base = torch.tensor(inst["ids"], dtype=torch.long, device=device)
    L = len(base)
    twi = inst["target_wi"]
    fwp = inst["target_wp"]
    W = len(inst["words"])
    wps = inst["word_pieces"]
    M = head_s["E_S_f16"].shape[0]
    D_B = B_dev.shape[1]
    L_lags = len(lags)
    versions = inst["versions"]
    n_ver = len(versions)
    orig_tid = versions[0]["tok_id"]

    # Determine offset availability:
    # - emitter offsets: any in-bounds receiver r = twi + d (read at r's first WP)
    # - receiver offsets: in-bounds j = twi + d AND single-WP removable word
    emit_slots = []  # (l_i, d, r_wi, r_wp0, r_wps_all, r_slot_vis)
    recv_slots = []  # (l_i, d, j_wi, j_wp)
    skip_multi = 0
    in_bounds = 0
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

    # --- STEP A: Shared ell_{-w} for E_w(visible) & E_w(masked) (independent of version!) ---
    # A1. Visible emitter proposal q(x_w | rest)
    m_w = base.clone(); m_w[fwp] = mask_id
    lw = bert_full_vocab_logits(bert_mlm, m_w[None], torch.ones(1, L, dtype=torch.bool, device=device),
                                torch.tensor([0], device=device), torch.tensor([fwp], device=device))[0]
    qw = lw.masked_fill(~cand_mask, -torch.inf).double().softmax(-1)
    cands_w = qw.topk(K).indices.tolist()
    if orig_tid not in cands_w:
        cands_w.append(orig_tid)
    cw_t = torch.tensor(cands_w, dtype=torch.long, device=device)
    ww_vis = qw[cw_t] / qw[cw_t].sum().clamp_min(1e-30)
    qmass_emit_vis = float(qw[cw_t].sum().item())

    # Evaluate K+1 filled sentences at ALL emitter receivers r_wp0 simultaneously!
    ell_mw_vis = {}  # l_i -> [M] float64
    p_mw_vis = {}
    if emit_slots:
        rows_ev = base[None].expand(len(cands_w), L).clone()
        rows_ev[:, fwp] = cw_t
        pb, pt = [], []
        n_em = len(emit_slots)
        for row_i in range(len(cands_w)):
            for _, _, _, r_wp0, _, _ in emit_slots:
                pb.append(row_i); pt.append(r_wp0)
        ls_ev = _run_batched_support(bert_mlm, rows_ev, pb, pt, head_s, batch_size)  # [n_c * n_em, M]
        fslots_ev = torch.tensor([x[5] for x in emit_slots] * len(cands_w), dtype=torch.long, device=device)
        p_ev, _ = support_probs_and_logp_vec(ls_ev, fslots_ev)
        p_ev = p_ev.view(len(cands_w), n_em, M)
        p_marg_ev = (ww_vis[:, None, None] * p_ev).sum(dim=0)  # [n_em, M]
        e_marg_ev = probs_to_centered_logp_vec(p_marg_ev, torch.tensor([x[5] for x in emit_slots], dtype=torch.long, device=device))
        for ei, (l_i, *_rest) in enumerate(emit_slots):
            ell_mw_vis[l_i] = e_marg_ev[ei]
            p_mw_vis[l_i] = p_marg_ev[ei]

    # A2. Masked emitter proposal q(x_w | w masked AND receiver r masked) -> shared ell_{-w}^{msk}(r)
    ell_mw_msk = {}
    p_mw_msk = {}
    qmass_emit_msk_list = []
    if emit_slots:
        n_em = len(emit_slots)
        prop_m = base[None].expand(n_em, L).clone()
        for ei, (_, _, _, _, r_wps, _) in enumerate(emit_slots):
            prop_m[ei, fwp] = mask_id
            for rp in r_wps:
                prop_m[ei, rp] = mask_id
        lw_m = bert_full_vocab_logits(
            bert_mlm, prop_m, torch.ones(n_em, L, dtype=torch.bool, device=device),
            torch.arange(n_em, device=device), torch.full((n_em,), fwp, dtype=torch.long, device=device),
        )
        qw_m = lw_m.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)  # [n_em, V]

        filled_em_rows, pb_m, pt_m, em_slices, em_weights = [], [], [], [], []
        cur = 0
        for ei, (l_i, _, _, r_wp0, r_wps, _) in enumerate(emit_slots):
            c_m = qw_m[ei].topk(K).indices.tolist()
            if orig_tid not in c_m:
                c_m.append(orig_tid)
            ct = torch.tensor(c_m, dtype=torch.long, device=device)
            wt = qw_m[ei, ct] / qw_m[ei, ct].sum().clamp_min(1e-30)
            qmass_emit_msk_list.append(float(qw_m[ei, ct].sum().item()))
            rm = prop_m[ei][None].expand(len(c_m), L).clone()
            rm[:, fwp] = ct  # r remains masked, w filled!
            filled_em_rows.append(rm)
            for k_i in range(len(c_m)):
                pb_m.append(cur + k_i); pt_m.append(r_wp0)
            em_slices.append((l_i, cur, cur + len(c_m)))
            em_weights.append(wt)
            cur += len(c_m)

        all_em = torch.cat(filled_em_rows, dim=0)
        ls_em = _run_batched_support(bert_mlm, all_em, pb_m, pt_m, head_s, batch_size)
        p_em, _ = support_probs_and_logp_vec(ls_em, torch.full((len(ls_em),), -1, dtype=torch.long, device=device))
        for (l_i, a, b), wt in zip(em_slices, em_weights):
            pm = (wt[:, None] * p_em[a:b]).sum(dim=0)
            p_mw_msk[l_i] = pm
            ell_mw_msk[l_i] = probs_to_centered_logp_vec(pm[None], torch.tensor([-1], device=device))[0]

    # --- STEP B: Per-version computation (ORIG first so we hold ORIG reference p_all & U!) ---
    # Modes: 0=recv_vis, 1=emit_vis, 2=emit_msk
    U_B = np.zeros((n_ver, 3, L_lags, D_B), dtype=np.float16)
    ell_all_w_B = np.zeros((n_ver, D_B), dtype=np.float16)
    f_norm = np.full((n_ver, 3, L_lags), np.nan, dtype=np.float32)
    kl_arr = np.full((n_ver, 3, L_lags), np.nan, dtype=np.float32)
    cat_pos = np.full((n_ver, 3, L_lags, 4), np.nan, dtype=np.float32)
    cat_neg = np.full((n_ver, 3, L_lags, 4), np.nan, dtype=np.float32)
    valid = np.zeros((3, L_lags), dtype=bool)
    for l_i, *_ in recv_slots:
        valid[0, l_i] = True
    for l_i, *_ in emit_slots:
        valid[1, l_i] = True
        valid[2, l_i] = True

    # Exact full-support comparison vs ORIG (for Module 3a)
    c_F_vs_orig = np.full((n_ver, 3, L_lags), np.nan, dtype=np.float32)
    c_E_vs_orig = np.full((n_ver, 3, L_lags), np.nan, dtype=np.float32)
    cos_F_vs_orig = np.full((n_ver, 3, L_lags), np.nan, dtype=np.float32)

    orig_U_full = {}   # (mode, l_i) -> [M] float64
    orig_p_full = {}   # (mode, l_i) -> [M] float64
    orig_w_slot = int(vocab_to_s[orig_tid].item())
    qmass_recv_list = []

    for v_i, ver in enumerate(versions):
        v_tid = int(ver["tok_id"])
        v_slot = int(vocab_to_s[v_tid].item())
        v_base = base.clone()
        v_base[fwp] = v_tid

        # 1) Full-sentence visible pass -> w's ell_all/p_all AND all emitter receivers' ell_all/p_all!
        vis_pts = [fwp] + [x[3] for x in emit_slots]
        vis_slots = [v_slot] + [x[5] for x in emit_slots]
        ls_v0 = _run_batched_support(bert_mlm, v_base[None], [0] * len(vis_pts), vis_pts, head_s, batch_size)
        p_v0, e_v0 = support_probs_and_logp_vec(ls_v0, torch.tensor(vis_slots, dtype=torch.long, device=device))
        p_w_vis, e_w_vis = p_v0[0], e_v0[0]
        ell_all_w_B[v_i] = (e_w_vis.float() @ B_dev).half().cpu().numpy()

        # 2) Emitter VISIBLE: U = e_all(r) - ell_{-w}^{vis}(r)
        for ei, (l_i, d, r_wi, r_wp0, _, r_slot) in enumerate(emit_slots):
            pr, er = p_v0[1 + ei], e_v0[1 + ei]
            U_ev = er - ell_mw_vis[l_i]
            U_B[v_i, 1, l_i] = (U_ev.float() @ B_dev).half().cpu().numpy()
            f_norm[v_i, 1, l_i] = float(fisher_norm(U_ev, pr).item())
            kl_arr[v_i, 1, l_i] = float(kl_div_vec(pr[None], p_mw_vis[l_i][None], torch.tensor([r_slot], device=device))[0].item())
            cats_r = cat_clf.categories_for_word(inst["words"][r_wi])
            cp, cn = linearized_cat_shares(U_ev, pr, cats_r)
            cat_pos[v_i, 1, l_i] = cp; cat_neg[v_i, 1, l_i] = cn
            if v_i == 0:
                orig_U_full[(1, l_i)] = U_ev
                orig_p_full[(1, l_i)] = pr
            else:
                u0, p0 = orig_U_full[(1, l_i)], orig_p_full[(1, l_i)]
                c_F_vs_orig[v_i, 1, l_i] = float(fisher_norm(U_ev - u0, p0).item() / max(1e-30, float(fisher_norm(u0, p0).item())))
                c_E_vs_orig[v_i, 1, l_i] = float((U_ev - u0).norm().item() / max(1e-30, float(u0.norm().item())))
                cos_F_vs_orig[v_i, 1, l_i] = float(fisher_cos(U_ev, u0, p0).item())

        # 3) Emitter MASKED: 12 extra passes (receiver r masked, w = ver)
        if emit_slots:
            n_em = len(emit_slots)
            rm_v = v_base[None].expand(n_em, L).clone()
            pt_rm = []
            for ei, (_, _, _, r_wp0, r_wps, _) in enumerate(emit_slots):
                for rp in r_wps:
                    rm_v[ei, rp] = mask_id
                pt_rm.append(r_wp0)
            ls_rm = _run_batched_support(bert_mlm, rm_v, list(range(n_em)), pt_rm, head_s, batch_size)
            p_rm, e_rm = support_probs_and_logp_vec(ls_rm, torch.full((n_em,), -1, dtype=torch.long, device=device))
            for ei, (l_i, d, r_wi, _, _, _) in enumerate(emit_slots):
                pr, er = p_rm[ei], e_rm[ei]
                U_em = er - ell_mw_msk[l_i]
                U_B[v_i, 2, l_i] = (U_em.float() @ B_dev).half().cpu().numpy()
                f_norm[v_i, 2, l_i] = float(fisher_norm(U_em, pr).item())
                kl_arr[v_i, 2, l_i] = float(kl_div_vec(pr[None], p_mw_msk[l_i][None], torch.tensor([-1], device=device))[0].item())
                cats_r = cat_clf.categories_for_word(inst["words"][r_wi])
                cp, cn = linearized_cat_shares(U_em, pr, cats_r)
                cat_pos[v_i, 2, l_i] = cp; cat_neg[v_i, 2, l_i] = cn
                if v_i == 0:
                    orig_U_full[(2, l_i)] = U_em
                    orig_p_full[(2, l_i)] = pr
                else:
                    u0, p0 = orig_U_full[(2, l_i)], orig_p_full[(2, l_i)]
                    c_F_vs_orig[v_i, 2, l_i] = float(fisher_norm(U_em - u0, p0).item() / max(1e-30, float(fisher_norm(u0, p0).item())))
                    c_E_vs_orig[v_i, 2, l_i] = float((U_em - u0).norm().item() / max(1e-30, float(u0.norm().item())))
                    cos_F_vs_orig[v_i, 2, l_i] = float(fisher_cos(U_em, u0, p0).item())

        # 4) Receiver VISIBLE: marginalize each valid single-WP neighbor j, read at w's slot fwp
        if recv_slots:
            n_rc = len(recv_slots)
            prop_r = v_base[None].expand(n_rc, L).clone()
            jwps = torch.tensor([x[3] for x in recv_slots], dtype=torch.long, device=device)
            prop_r[torch.arange(n_rc, device=device), jwps] = mask_id
            lj = bert_full_vocab_logits(bert_mlm, prop_r, torch.ones(n_rc, L, dtype=torch.bool, device=device),
                                        torch.arange(n_rc, device=device), jwps)
            qj = lj.masked_fill(~cand_mask[None, :], -torch.inf).double().softmax(-1)

            rc_rows, rc_slices, rc_weights = [], [], []
            cur = 0
            for ri, (l_i, d, j_wi, j_wp) in enumerate(recv_slots):
                orig_j = int(v_base[j_wp].item())
                cj = qj[ri].topk(K).indices.tolist()
                if orig_j not in cj:
                    cj.append(orig_j)
                ct = torch.tensor(cj, dtype=torch.long, device=device)
                wt = qj[ri, ct] / qj[ri, ct].sum().clamp_min(1e-30)
                qmass_recv_list.append(float(qj[ri, ct].sum().item()))
                rr = v_base[None].expand(len(cj), L).clone()
                rr[:, j_wp] = ct
                rc_rows.append(rr)
                rc_slices.append((l_i, cur, cur + len(cj)))
                rc_weights.append(wt)
                cur += len(cj)

            all_rc = torch.cat(rc_rows, dim=0)
            ls_rc = _run_batched_support(bert_mlm, all_rc, list(range(cur)), [fwp] * cur, head_s, batch_size)
            p_rc, _ = support_probs_and_logp_vec(ls_rc, torch.full((cur,), v_slot, dtype=torch.long, device=device))
            cats_w = cat_clf.categories_for_word(ver["word"])

            # Common-support ORIG Fisher weight for comparing ver vs orig at w's slot (excludes both orig_w & ver_w)
            if v_i > 0:
                p0_w = orig_p_full[(0, -1)].clone()
                if v_slot >= 0:
                    p0_w[v_slot] = 0.0
                if orig_w_slot >= 0:
                    p0_w[orig_w_slot] = 0.0
                p0_w = p0_w / p0_w.sum().clamp_min(1e-30)
            else:
                orig_p_full[(0, -1)] = p_w_vis

            for (l_i, a, b), wt in zip(rc_slices, rc_weights):
                pm = (wt[:, None] * p_rc[a:b]).sum(dim=0)
                em = probs_to_centered_logp_vec(pm[None], torch.tensor([v_slot], device=device))[0]
                U_rc = e_w_vis - em
                U_B[v_i, 0, l_i] = (U_rc.float() @ B_dev).half().cpu().numpy()
                f_norm[v_i, 0, l_i] = float(fisher_norm(U_rc, p_w_vis).item())
                kl_arr[v_i, 0, l_i] = float(kl_div_vec(p_w_vis[None], pm[None], torch.tensor([v_slot], device=device))[0].item())
                cp, cn = linearized_cat_shares(U_rc, p_w_vis, cats_w)
                cat_pos[v_i, 0, l_i] = cp; cat_neg[v_i, 0, l_i] = cn
                if v_i == 0:
                    orig_U_full[(0, l_i)] = U_rc
                else:
                    u0 = orig_U_full[(0, l_i)]
                    c_F_vs_orig[v_i, 0, l_i] = float(fisher_norm(U_rc - u0, p0_w).item() / max(1e-30, float(fisher_norm(u0, p0_w).item())))
                    # Euclidean on common unmasked entries
                    diff_e = U_rc - u0
                    u0_e = u0.clone()
                    if v_slot >= 0:
                        diff_e[v_slot] = 0.0; u0_e[v_slot] = 0.0
                    if orig_w_slot >= 0:
                        diff_e[orig_w_slot] = 0.0; u0_e[orig_w_slot] = 0.0
                    c_E_vs_orig[v_i, 0, l_i] = float(diff_e.norm().item() / max(1e-30, float(u0_e.norm().item())))
                    cos_F_vs_orig[v_i, 0, l_i] = float(fisher_cos(U_rc, u0, p0_w).item())

    return {
        "inst_id": inst["inst_id"],
        "split": inst["split"],
        "pos": inst["pos"],
        "versions": versions,
        "valid": valid,
        "U_B": U_B,
        "ell_all_w_B": ell_all_w_B,
        "fisher_norm": f_norm,
        "kl": kl_arr,
        "cat_pos": cat_pos,
        "cat_neg": cat_neg,
        "c_F_vs_orig": c_F_vs_orig,
        "c_E_vs_orig": c_E_vs_orig,
        "cos_F_vs_orig": cos_F_vs_orig,
        "in_bounds": in_bounds,
        "skip_multi_recv": skip_multi,
        "qmass_recv_mean": float(np.mean(qmass_recv_list)) if qmass_recv_list else float("nan"),
        "qmass_emit_vis": qmass_emit_vis,
        "qmass_emit_msk_mean": float(np.mean(qmass_emit_msk_list)) if qmass_emit_msk_list else float("nan"),
    }


def run_module1_swords(bert_mlm, tokenizer, head_s, B_dev, vocab_to_s, cand_mask, cat_clf, budget, forge_dir, cfg):
    """Run Module 1 with 1% pilot budget check and periodic resumable checkpointing."""
    t0 = time.monotonic()
    device = cfg.runtime.device
    lags = list(cfg.profiles.lags)
    K = int(cfg.profiles.k_swords)
    min_k = int(cfg.profiles.min_k)
    bsz = int(cfg.runtime.batch_size)
    mask_id = tokenizer.mask_token_id
    ckpt_path = Path(forge_dir) / "checkpoints" / "mod1_swords_ckpt.pt"
    out_path = Path(forge_dir) / "module1_swords.pt"

    instances, build_info = build_swords_instances(tokenizer, cat_clf, cand_mask, cfg)
    rng = random.Random(int(cfg.seed) + 101)
    rng.shuffle(instances)

    # Check if already finished
    if out_path.exists():
        print(f"[MOD1] Found completed artefact at {out_path}; reusing.", flush=True)
        art = torch.load(out_path, map_location="cpu", weights_only=False)
        return art["summary"], out_path

    # Resume checkpoint if present
    done_records = []
    done_ids = set()
    pilot_info = None
    target_n = len(instances)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        done_records = ck["records"]
        done_ids = {r["inst_id"] for r in done_records}
        pilot_info = ck.get("pilot_info")
        K = int(ck.get("K_used", K))
        target_n = int(ck.get("target_n", target_n))
        print(f"[MOD1] Resumed checkpoint: {len(done_records)}/{target_n} instances done (K={K}).", flush=True)

    # 1% Pilot (if starting fresh)
    if pilot_info is None:
        n_pilot = max(10, min(20, len(instances) // 100 + 10))
        tp = time.monotonic()
        for inst in instances[:n_pilot]:
            rec = compute_one_swords_instance(
                inst, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, bsz, device,
            )
            done_records.append(rec)
            done_ids.add(rec["inst_id"])
        dt_p = time.monotonic() - tp
        sec_per = dt_p / max(1, n_pilot)
        allow = budget.module_allowance(cfg.budget.mod1_hours, reserve_hours=1.0)
        proj = sec_per * len(instances)
        reduction_note = "none"
        if proj > allow:
            # Reduce sample size first, then K (never below min_k)
            scale = allow / proj
            new_n = max(min(len(instances), 250), int(len(instances) * scale))
            if sec_per * new_n > allow and K > min_k:
                K_new = max(min_k, int(K * (allow / (sec_per * new_n))))
                K = min_k if K_new < 48 else 48
                reduction_note = f"sample {len(instances)}->{new_n}, K 64->{K}"
            else:
                reduction_note = f"sample {len(instances)}->{new_n}"
            target_n = new_n
        pilot_info = {
            "n_pilot": n_pilot, "pilot_sec": float(dt_p), "sec_per_instance": float(sec_per),
            "projected_full_min": float(proj / 60.0), "allowance_min": float(allow / 60.0),
            "target_n": target_n, "K_used": K, "reduction": reduction_note,
        }
        print(
            f"[MOD1 PILOT] {n_pilot} inst in {dt_p:.1f}s ({sec_per:.2f}s/inst) | proj={proj/60:.1f}m vs allow={allow/60:.1f}m | {reduction_note}",
            flush=True,
        )
        atomic_torch_save({"records": done_records, "pilot_info": pilot_info, "K_used": K, "target_n": target_n}, ckpt_path)

    # Main loop with ~15-min checkpoints
    last_ckpt = time.monotonic()
    t_loop = time.monotonic()
    todo = [inst for inst in instances[:target_n] if inst["inst_id"] not in done_ids]
    n_start = len(done_records)

    for idx_t, inst in enumerate(todo):
        rec = compute_one_swords_instance(
            inst, bert_mlm, head_s, B_dev, vocab_to_s, cand_mask, mask_id, cat_clf, lags, K, bsz, device,
        )
        done_records.append(rec)
        done_ids.add(rec["inst_id"])
        now = time.monotonic()
        if (idx_t + 1) % 50 == 0 or (now - last_ckpt) >= budget.ckpt_sec:
            el = now - t_loop
            rate = (idx_t + 1) / max(1e-6, el)
            eta_m = (len(todo) - idx_t - 1) / max(1e-6, rate) / 60.0
            print(f"[MOD1] {len(done_records)}/{target_n} ({el/60:.1f}m elapsed, ETA {eta_m:.1f}m)", flush=True)
            if (now - last_ckpt) >= budget.ckpt_sec:
                atomic_torch_save({"records": done_records, "pilot_info": pilot_info, "K_used": K, "target_n": target_n}, ckpt_path)
                last_ckpt = now

    tot_in = sum(r["in_bounds"] for r in done_records)
    tot_sk = sum(r["skip_multi_recv"] for r in done_records)
    summary = {
        "n_instances_completed": len(done_records),
        "K_used": K,
        "lags": lags,
        "build_info": build_info,
        "pilot_info": pilot_info,
        "recv_multi_wp_skip_frac": float(tot_sk / max(1, tot_in)),
        "qmass_recv_mean": float(np.nanmean([r["qmass_recv_mean"] for r in done_records])),
        "qmass_emit_vis_mean": float(np.nanmean([r["qmass_emit_vis"] for r in done_records])),
        "qmass_emit_msk_mean": float(np.nanmean([r["qmass_emit_msk_mean"] for r in done_records])),
        "elapsed_seconds": float(time.monotonic() - t0),
        "artefact_path": str(out_path),
    }
    atomic_torch_save({"summary": summary, "lags": lags, "records": done_records}, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return summary, out_path
