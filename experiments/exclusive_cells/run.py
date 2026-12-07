"""Resumable complete-only 4-cell XOR augmentation search (sentence or unused-word anchors).

Imports strictly downward from library/. Preserves full checkpoint compatibility
with results/exclusive_cells/ and results/exclusive_unused_words/.
"""
from pathlib import Path
import signal
import shutil
import time

import torch
from forge import run, start_run
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from library.augmentation import collate_cells, propose_cell, score_new_cells
from library.encoder import load_masked_encoder
from library.io import absolute, atomic_save, load_pt, save_json
from library.pools import mlm_vocab_mask
from library.runtime import configure
from library.taggers.ensemble import IndependentReadouts

NAMES = ("word_same", "word_flip", "context_same", "context_flip")
REASONS = {
    0: "unprocessed", 1: "complete", 2: "no_context",
    3: "word_budget_exhausted", 4: "context_budget_exhausted", 5: "in_progress",
}
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


class Anchors(Dataset):
    def __init__(self, packed, indices=None):
        self.data = packed
        self.indices = torch.arange(len(packed["fold"])) if indices is None else indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        i = int(self.indices[i])
        a = self.data
        row = int(a["anchor_sentence"][i]) if "anchor_sentence" in a else i
        lo, hi = a["offsets"][row:row + 2]
        f = int(a["focal"][i])
        return {
            "ids": a["input_ids"][lo:hi].long(),
            "word_ids": a["word_ids"][lo:hi].long(),
            "focal": f,
            "gold": int(a["gold"][a["word_offsets"][row] + f]),
            "fold": int(a["fold"][i]),
            "anchor": i,
        }


def load_models(cfg):
    crossfit = absolute(cfg.crossfit.results)
    a = load_pt(crossfit / "prepare/anchors.pt")
    teachers = []
    for half, seed in enumerate(cfg.crossfit.teacher_seeds):
        saved = load_pt(crossfit / "teachers" / f"half{half}" / f"seed{seed}/model.pt")
        model = IndependentReadouts(cfg.tagger, 768, len(a["labels"]), 1).to(cfg.runtime.device)
        model.load_state_dict(saved["state"])
        teachers.append(model.eval().requires_grad_(False))
    encoder = load_masked_encoder(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, local_files_only=True)
    allowed, _ = mlm_vocab_mask(tokenizer, cfg.runtime.device)
    return a, encoder, teachers, allowed


def unused_words(cfg):
    return cfg.exclusive.get("anchor_mode", "sentence") == "unused_words"


def remaining_anchors(a, cfg, out):
    folder = out / "prepare"
    folder.mkdir(exist_ok=True)
    path = folder / "anchor_map.pt"
    if path.exists():
        mapping = load_pt(path)
    else:
        lengths = a["word_offsets"][1:] - a["word_offsets"][:-1]
        owner = torch.arange(len(lengths)).repeat_interleave(lengths)
        global_word = torch.arange(len(a["gold"]))
        excluded = a["word_offsets"][:-1] + a["focal"]
        keep = torch.ones(len(global_word), dtype=torch.bool)
        keep[excluded] = False
        sentence = owner[keep]
        mapping = {
            "source_sentence": sentence,
            "focal": global_word[keep] - a["word_offsets"][sentence],
            "fold": a["fold"][sentence],
            "global_word": global_word[keep],
            "excluded_global_words": excluded.clone(),
            "source_anchors": str(absolute(cfg.crossfit.results) / "prepare/anchors.pt"),
        }
        atomic_save(mapping, path)
    return {
        **a,
        "anchor_sentence": mapping["source_sentence"],
        "anchor_global_word": mapping["global_word"],
        "focal": mapping["focal"],
        "fold": mapping["fold"],
    }


def new_state(a, cfg, V):
    S = cfg.exclusive.active_slots
    L = int((a["offsets"][1:] - a["offsets"][:-1]).max())
    N = len(a["fold"])
    return {
        "slot_anchor": torch.full((S,), -1, dtype=torch.long),
        "admission": torch.zeros(S, dtype=torch.long),
        "ids": torch.zeros(S, L, dtype=torch.long),
        "word_ids": torch.full((S, L), -1, dtype=torch.long),
        "lengths": torch.zeros(S, dtype=torch.long),
        "focal": torch.zeros(S, dtype=torch.long),
        "gold": torch.zeros(S, dtype=torch.long),
        "fold": torch.zeros(S, dtype=torch.long),
        "found": torch.zeros(S, 4, dtype=torch.bool),
        "out_ids": torch.zeros(S, 4, L, dtype=torch.int32),
        "out_wid": torch.full((S, 4, L), -1, dtype=torch.int32),
        "out_lengths": torch.zeros(S, 4, dtype=torch.long),
        "labels": torch.full((S, 4), -1, dtype=torch.long),
        "confidence": torch.zeros(S, 4),
        "accepted_at": torch.zeros(S, 4, dtype=torch.long),
        "attempts": torch.zeros(S, 2, dtype=torch.long),
        "word_pdf": torch.zeros(S, V),
        "pdf_ready": torch.zeros(S, dtype=torch.bool),
        "word_prediction": torch.full((S, V), -1, dtype=torch.int16),
        "word_confidence": torch.zeros(S, V),
        "status": torch.zeros(N, dtype=torch.int8),
        "anchor_attempts": torch.zeros(N, 2, dtype=torch.long),
        "cursor": 0, "next_shard": 0, "groups": 0, "warm_groups": 0, "new_groups": 0,
        "proposals": 0, "encoded": 0, "new_cells": 0, "warm_cells": 0,
        "last_success_unix": time.time(), "active_seconds": 0.0,
        "rng_state": torch.Generator().manual_seed(cfg.exclusive.seed).get_state(),
        "order": torch.randperm(N, generator=torch.Generator().manual_seed(cfg.exclusive.seed)),
    }


def export_groups(s, slots, out, a):
    if not len(slots):
        return
    anchors = s["slot_anchor"][slots]
    lengths = s["out_lengths"][slots].reshape(-1)
    L = s["ids"].shape[1]
    keep = torch.arange(L)[None] < lengths[:, None]
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    payload = {
        "groups": anchors.clone(),
        "anchor": anchors.repeat_interleave(4),
        "cell": torch.arange(4).repeat(len(slots)),
        "focal": s["focal"][slots].repeat_interleave(4),
        "source_gold": s["gold"][slots].repeat_interleave(4),
        "teacher": (1 - s["fold"][slots]).repeat_interleave(4),
        "y": s["labels"][slots].reshape(-1).clone(),
        "confidence": s["confidence"][slots].reshape(-1).clone(),
        "accepted_at": s["accepted_at"][slots].reshape(-1).clone(),
        "input_ids": s["out_ids"][slots].reshape(-1, L)[keep],
        "word_ids": s["out_wid"][slots].reshape(-1, L)[keep],
        "offsets": offsets,
        "attempts": s["attempts"][slots].clone(),
    }
    if "anchor_sentence" in a:
        payload["source_sentence"] = a["anchor_sentence"][anchors].repeat_interleave(4)
        payload["global_word"] = a["anchor_global_word"][anchors].repeat_interleave(4)
    atomic_save(payload, out / "parts" / f"{s['next_shard']:06d}.pt")
    s["next_shard"] += 1
    s["groups"] += len(slots)
    s["last_success_unix"] = time.time()
    s["status"][anchors] = 1
    s["anchor_attempts"][anchors] = s["attempts"][slots]
    s["slot_anchor"][slots] = -1


def warm_index(cfg, N, out):
    cached = out / "warm_index.pt"
    if cached.exists():
        return load_pt(cached)
    if unused_words(cfg):
        return {
            "paths": [], "part": torch.full((N,), -1, dtype=torch.long),
            "complete": torch.zeros(N, dtype=torch.bool),
            "prior_attempts": torch.zeros(N, 2, dtype=torch.long),
        }
    paths = sorted((absolute(cfg.crossfit.results) / "generate/parts").glob("*.pt"))
    lookup = torch.full((N,), -1, dtype=torch.long)
    complete = torch.zeros(N, dtype=torch.bool)
    prior_attempts = torch.zeros(N, 2, dtype=torch.long)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    for i, path in enumerate(paths):
        r = load_pt(path)
        lookup[r["batch_anchors"]] = i
        prior_attempts[r["batch_anchors"]] = r["attempts"][:, :2]
        done = r["found"][:, :4].all(-1)
        groups = r["batch_anchors"][done]
        complete[groups] = True
        if len(groups):
            take = torch.isin(r["anchor"], groups) & (r["cell"] < 4)
            lengths = r["offsets"][1:] - r["offsets"][:-1]
            keep = take.repeat_interleave(lengths)
            chosen = lengths[take]
            payload = {k: r[k][take].clone() for k in ("anchor", "cell", "focal", "source_gold", "teacher", "y", "confidence", "accepted_at")}
            payload.update(
                groups=groups.clone(), input_ids=r["input_ids"][keep].clone(),
                word_ids=r["word_ids"][keep].clone(),
                offsets=torch.cat((torch.zeros(1, dtype=torch.long), chosen.cumsum(0))),
                attempts=r["attempts"][done, :2].clone(),
            )
            atomic_save(payload, parts / f"warm_{i:06d}.pt")
    result = {"paths": [str(p) for p in paths], "part": lookup, "complete": complete, "prior_attempts": prior_attempts}
    torch.save(result, cached)
    return result


def admit(s, batch, warm):
    slots = (s["slot_anchor"] < 0).nonzero().flatten()[:len(batch["anchor"])]
    width = batch["ids"].shape[1]
    anchors = batch["anchor"]
    s["ids"][slots] = 0
    s["word_ids"][slots] = -1
    s["ids"][slots, :width] = batch["ids"]
    s["word_ids"][slots, :width] = batch["word_ids"]
    for key in ("lengths", "focal", "gold", "fold"):
        s[key][slots] = batch[key]
    s["slot_anchor"][slots] = anchors
    s["admission"][slots] = torch.arange(s["cursor"] - len(anchors), s["cursor"])
    s["found"][slots] = False
    s["out_ids"][slots] = 0
    s["out_wid"][slots] = -1
    s["out_lengths"][slots] = 0
    s["labels"][slots] = -1
    s["confidence"][slots] = 0
    s["attempts"][slots] = 0
    s["accepted_at"][slots] = 0
    s["pdf_ready"][slots] = False
    s["word_prediction"][slots] = -1
    s["word_confidence"][slots] = 0
    s["status"][anchors] = 5
    for part in warm["part"][anchors].unique().tolist():
        if part < 0:
            continue
        r = load_pt(warm["paths"][part])
        selected = (warm["part"][anchors] == part).nonzero().flatten()
        lookup = {int(a): int(slots[i]) for i, a in zip(selected.tolist(), anchors[selected].tolist())}
        for j, a in enumerate(r["batch_anchors"].tolist()):
            if a in lookup:
                s["attempts"][lookup[a]] = r["attempts"][j, :2]
        for j, (anchor, cell) in enumerate(zip(r["anchor"].tolist(), r["cell"].tolist())):
            if anchor not in lookup or cell >= 4:
                continue
            slot = lookup[anchor]
            lo, hi = r["offsets"][j:j + 2].tolist()
            n = hi - lo
            s["found"][slot, cell] = True
            s["out_ids"][slot, cell, :n] = r["input_ids"][lo:hi]
            s["out_wid"][slot, cell, :n] = r["word_ids"][lo:hi]
            s["out_lengths"][slot, cell] = n
            s["labels"][slot, cell] = r["y"][j]
            s["confidence"][slot, cell] = r["confidence"][j]
            s["accepted_at"][slot, cell] = r["accepted_at"][j]
            s["warm_cells"] += 1
    return slots


def choose(s, pattern, cfg):
    live = s["slot_anchor"] >= 0
    word_done = s["found"][:, :2].all(-1)
    pending = live & (~word_done if pattern == 0 else word_done & ~s["found"][:, 2:].all(-1))
    available = pending.nonzero().flatten()
    if not len(available):
        return available
    oldest = available[s["admission"][available].argmin()]
    others = available[available != oldest]
    others = others[(s["lengths"][others] - s["lengths"][oldest]).abs().argsort(stable=True)]
    ix = torch.cat((oldest[None], others))[:cfg.crossfit.anchor_batch_size]
    length = int(s["lengths"][ix].max())
    width = int(s["word_ids"][ix].max()) + 1
    size = max(1, min(len(ix), cfg.crossfit.attention_budget // (length * length),
                      cfg.crossfit.masked_position_budget // max(1, width)))
    return ix[:size]


def retire(s, cfg):
    live = s["slot_anchor"] >= 0
    context = s["word_ids"].max(-1).values >= 1
    word_done = s["found"][:, :2].all(-1)
    reason = torch.zeros(len(live), dtype=torch.int8)
    reason[live & ~context] = 2
    reason[live & ~word_done & (s["attempts"][:, 0] >= cfg.exclusive.proposals_per_pattern)] = 3
    reason[live & word_done & ~s["found"][:, 2:].all(-1) & (s["attempts"][:, 1] >= cfg.exclusive.proposals_per_pattern)] = 4
    ix = (reason > 0).nonzero().flatten()
    if len(ix):
        a = s["slot_anchor"][ix]
        s["status"][a] = reason[ix]
        s["anchor_attempts"][a] = s["attempts"][ix]
        s["slot_anchor"][ix] = -1


@torch.no_grad()
def step(s, pattern, ix, encoder, teachers, allowed, cfg, rng):
    sub = {k: s[k][ix] for k in ("ids", "word_ids", "lengths", "focal", "gold", "fold")}
    remaining = cfg.exclusive.proposals_per_pattern - s["attempts"][ix, pattern]
    draws = min(cfg.crossfit.draws_per_mask, int(remaining.min()))
    cache = {
        "slots": ix, "probabilities": s["word_pdf"], "ready": s["pdf_ready"],
        "prediction": s["word_prediction"], "confidence": s["word_confidence"],
    } if pattern == 0 else None
    candidates, wid, lens, valid, _, _ = propose_cell(sub, pattern, encoder, allowed, cfg, rng, draws, cache)
    pred, conf, encoded = score_new_cells(candidates, wid, lens, sub["focal"], sub["fold"], valid, encoder, teachers, cfg, cache)
    before = s["attempts"][ix, pattern].clone()
    s["attempts"][ix, pattern] += draws
    s["proposals"] += len(ix) * draws
    s["encoded"] += encoded
    for flip in (0, 1):
        cell = 2 * pattern + flip
        accept = valid & (conf >= cfg.crossfit.threshold) & ((pred != sub["gold"][:, None]) == bool(flip)) & ~s["found"][ix, cell, None]
        first = torch.where(accept, torch.arange(draws), draws).amin(-1)
        chosen = first < draws
        slot, local, draw = ix[chosen], chosen.nonzero().flatten(), first[chosen]
        width = candidates.shape[-1]
        s["found"][slot, cell] = True
        s["out_ids"][slot, cell, :width] = candidates[local, draw].int()
        s["out_wid"][slot, cell, :width] = wid[local].int()
        s["out_lengths"][slot, cell] = lens[local]
        s["labels"][slot, cell] = pred[local, draw]
        s["confidence"][slot, cell] = conf[local, draw]
        s["accepted_at"][slot, cell] = before[chosen] + draw + 1
        s["new_cells"] += len(slot)


def progress(s, session_start, cfg, out):
    elapsed = s["active_seconds"] + time.monotonic() - session_start
    return {
        "complete_groups": s["groups"],
        "original_focal_examples": s["groups"],
        "augmented_focal_examples": 4 * s["groups"],
        "total_focal_examples": 5 * s["groups"],
        "warm_complete_groups": s["warm_groups"],
        "additional_completed_groups": s["new_groups"],
        "new_proposals": s["proposals"],
        "unique_new_scorer_encodings": s["encoded"],
        "newly_found_cells": s["new_cells"],
        "reused_cells": s["warm_cells"],
        "admitted_anchors": s["cursor"],
        "status_counts": {name: int((s["status"] == code).sum()) for code, name in REASONS.items()},
        "active_seconds": elapsed,
        "seconds_since_last_complete_group": time.time() - s["last_success_unix"],
        "source_anchors": str(absolute(cfg.crossfit.results) / "prepare/anchors.pt"),
        "anchor_map": str(out / "prepare/anchor_map.pt") if unused_words(cfg) else None,
        "only_complete_four_cell_groups_exported": True,
    }


def run_search(cfg, out):
    global STOP
    STOP = False
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    a, encoder, teachers, allowed = load_models(cfg)
    if unused_words(cfg):
        a = remaining_anchors(a, cfg, out)
    N = len(a["fold"])
    warm = warm_index(cfg, N, out)
    checkpoint = out / "checkpoint.pt"
    s = load_pt(checkpoint) if checkpoint.exists() else new_state(a, cfg, len(allowed))
    s["status"][warm["complete"]] = 1
    if not checkpoint.exists():
        s["groups"] = s["warm_groups"] = int(warm["complete"].sum())
        s["warm_cells"] = 4 * s["warm_groups"]
        s["anchor_attempts"][warm["complete"]] = warm["prior_attempts"][warm["complete"]]
    rng = torch.Generator()
    rng.set_state(s["rng_state"])
    (out / "parts").mkdir(exist_ok=True)
    started = last_save = last_log = time.monotonic()
    reason = "all_anchors_finished"
    last_new_total, last_new_time = s["groups"], started
    s["last_success_unix"] = time.time()

    def save():
        s["rng_state"] = rng.get_state()
        atomic_save(s, checkpoint)
        save_json(out / "progress.json", progress(s, started, cfg, out))

    try:
        while True:
            if STOP or (out / "STOP").exists():
                reason = "stop_requested"
                break
            now = time.monotonic()
            if cfg.exclusive.wall_hours is not None and s["active_seconds"] + now - started >= cfg.exclusive.wall_hours * 3600:
                reason = "wall_budget"
                break
            if time.time() - s["last_success_unix"] >= cfg.exclusive.no_success_minutes * 60:
                reason = "no_complete_group_plateau"
                break
            retire(s, cfg)
            free = int((s["slot_anchor"] < 0).sum())
            if free and s["cursor"] < N:
                take = min(free, cfg.crossfit.anchor_batch_size, N - s["cursor"])
                indices = s["order"][s["cursor"]:s["cursor"] + take]
                s["cursor"] += take
                indices = indices[s["status"][indices] != 1]
                if not len(indices):
                    continue
                batch = next(iter(DataLoader(Anchors(a, indices), batch_size=len(indices), collate_fn=collate_cells, num_workers=0)))
                slots = admit(s, batch, warm)
                done = slots[s["found"][slots].all(-1)]
                s["warm_groups"] += len(done)
                export_groups(s, done, out, a)
                retire(s, cfg)
                save()
            if not (s["slot_anchor"] >= 0).any() and s["cursor"] >= N:
                break
            for pattern in (0, 1):
                ix = choose(s, pattern, cfg)
                if len(ix):
                    step(s, pattern, ix, encoder, teachers, allowed, cfg, rng)
                done = ((s["slot_anchor"] >= 0) & s["found"].all(-1)).nonzero().flatten()
                if len(done):
                    s["new_groups"] += len(done)
                    export_groups(s, done, out, a)
                    save()
                if STOP or (out / "STOP").exists():
                    break
            now = time.monotonic()
            if now - last_log >= cfg.exclusive.log_seconds:
                p = progress(s, started, cfg, out)
                delta = s["groups"] - last_new_total
                rate = delta / max(1, now - last_new_time) * 3600
                print(f"groups={s['groups']} (+{delta}, {rate:.1f}/h), admitted={s['cursor']}/{N}, elapsed={p['active_seconds']/3600:.2f}h", flush=True)
                save_json(out / "progress.json", p)
                last_log, last_new_total, last_new_time = now, s["groups"], now
            if now - last_save >= cfg.exclusive.checkpoint_seconds:
                save()
                last_save = now
    finally:
        s["active_seconds"] += time.monotonic() - started
        s["rng_state"] = rng.get_state()
        atomic_save(s, checkpoint)
        save_json(out / "progress.json", progress(s, time.monotonic(), cfg, out))
    p = progress(s, time.monotonic(), cfg, out)
    p["stop_reason"] = reason
    save_json(out / "summary.json", p)
    torch.save({"status": s["status"], "attempts": s["anchor_attempts"], "reason_codes": REASONS}, out / "anchor_status.pt")
    return p


def main(cfg):
    configure(cfg)
    OmegaConf.resolve(cfg)
    out = absolute(cfg.exclusive.results)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 2 * 2**30:
        raise OSError("Need at least 2 GiB free for checkpoints and completed shards")
    cfg.forge.store = str(absolute(cfg.forge.store))
    tracking = start_run(cfg)
    OmegaConf.save(cfg, out / "config.yaml")
    result = run_search(cfg, out)
    tracking.finish(result)
    return 0


if __name__ == "__main__":
    import sys
    run("experiments.exclusive_cells", sys.argv[1:], main_module="run",
        config_dir=str(Path(__file__).resolve().parent), config_name="unused_words")
