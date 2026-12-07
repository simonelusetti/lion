"""Batched per-example Layer-0 input-embedding and candidate-simplex probability-matrix inversion."""
import math
from pathlib import Path
import shutil
import time

import torch

from .data import attention_batches
from .encoder import load_eager_mlm
from .eval import stable_kl
from .io import atomic_save, load_pt


class InversionEngine:
    """Optimize a single Layer-0 embedding (or vocab simplex) to match leave-one-out MLM columns."""

    def __init__(self, cfg, q0, *, model=None, attn_implementation="sdpa"):
        self.cfg = cfg
        self.device = cfg.runtime.device
        self.model = model or load_eager_mlm(cfg, attn_implementation=attn_implementation)
        self.E = self.model.bert.embeddings.word_embeddings.weight.detach()
        self.mask = self.E[103]
        self.q0 = q0.to(self.device).log()
        self.E2 = self.E.square().sum(-1)

    def pack(self, rows, ids, attention, mode="far", include_self=True):
        owners, output, self_flag, column = [], [], [], []
        for b, row in enumerate(rows):
            if include_self:
                owners.append(b)
                output.append(row["i"])
                self_flag.append(True)
                column.append(-1)
            for c, j in enumerate(row[mode]):
                owners.append(b)
                output.append(j)
                self_flag.append(False)
                column.append(c)
        owner = torch.tensor(owners, device=self.device)
        out = torch.tensor(output, device=self.device)
        is_self = torch.tensor(self_flag, dtype=torch.bool, device=self.device)
        column = torch.tensor(column, device=self.device)
        copied = ids.to(self.device)[owner].clone()
        attention = attention.to(self.device)[owner]
        bi = torch.arange(len(copied), device=self.device)
        copied[bi[~is_self], out[~is_self]] = 103
        focal = torch.tensor([row["i"] for row in rows], device=self.device)[owner]
        visible = self.model.bert.embeddings.word_embeddings(copied).detach()
        selector = torch.arange(copied.shape[1], device=self.device)[None] == focal[:, None]
        return {
            "owner": owner, "out": out, "self": is_self, "column": column, "base": visible,
            "attention": attention, "selector": selector, "focal": focal, "rows": len(rows),
        }

    def forward(self, embedding, pack, states=False):
        embedded = torch.where(pack["selector"][..., None], embedding[pack["owner"], None, :], pack["base"])
        output = self.model.bert(inputs_embeds=embedded, attention_mask=pack["attention"], output_hidden_states=states)
        hidden = output.last_hidden_state
        index = torch.arange(len(hidden), device=self.device)
        logits = self.model.cls(hidden[index, pack["out"]])
        features = None
        if states:
            self_index = pack["self"].nonzero().flatten()
            focal = pack["focal"][self_index]
            features = torch.stack([output.hidden_states[layer][self_index, focal] for layer in self.cfg.layers], 1)
        return logits, features

    def nearest(self, embedding, k=5):
        distances = (embedding.square().sum(-1, keepdim=True) + self.E2[None] - 2 * embedding @ self.E.T).clamp_min(0)
        _, ids = distances.topk(k, largest=False)
        exact = (embedding[:, None] - self.E[ids]).norm(dim=-1)
        return ids, exact

    @torch.no_grad()
    def reference(self, rows, ids, attention, mode="far"):
        pack = self.pack(rows, ids, attention, mode)
        token = torch.tensor([r["ids"][r["i"]] for r in rows], device=self.device)
        raw = self.E[token]
        masked = self.mask[None].expand_as(raw)
        original, raw_features = self.forward(raw, pack, True)
        mask_logits, mask_features = self.forward(masked, pack, True)
        n, M = len(rows), max(len(r[mode]) for r in rows)
        other = torch.zeros(n, M, self.E.shape[0], device=self.device)
        select = ~pack["self"]
        owner, col = pack["owner"][select], pack["column"][select]
        other[owner, col] = original[select].log_softmax(-1)
        self_raw = original[pack["self"]].log_softmax(-1)
        self_mask = mask_logits[pack["self"]].log_softmax(-1)
        mask_other = torch.zeros(n, device=self.device).index_add_(0, owner, stable_kl(original[select], mask_logits[select]))
        counts = torch.tensor([len(r[mode]) for r in rows], device=self.device)
        nn, _ = self.nearest(raw, self.cfg.inversion.simplex_neighbors)
        top = self_mask.topk(self.cfg.inversion.simplex_prior_tokens, -1).indices
        candidate = [torch.unique(torch.cat([torch.tensor([103], device=self.device), top[b], nn[b]])) for b in range(n)]
        return {
            "indices": torch.tensor([r["index"] for r in rows]),
            "other": other.cpu(), "self_raw": self_raw.cpu(), "self_mask": self_mask.cpu(),
            "MASK_other": (mask_other / counts).cpu(),
            "raw_features": raw_features.cpu(), "mask_features": mask_features.cpu(),
            "candidates": [c.cpu() for c in candidate],
        }

    def losses(self, embedding, pack, reference, prior):
        logits, _ = self.forward(embedding, pack)
        select = ~pack["self"]
        owner, column = pack["owner"][select], pack["column"][select]
        target = reference["other"].to(self.device)[owner, column]
        counts = torch.bincount(owner, minlength=len(embedding)).float()
        other = torch.zeros(len(embedding), device=self.device).index_add_(0, owner, stable_kl(target, logits[select])) / counts
        self_kl = torch.zeros_like(other)
        if pack["self"].any():
            wanted = self.q0[None].expand(len(embedding), -1) if prior == "unigram" else reference["self_mask"].to(self.device)
            self_kl = stable_kl(logits[pack["self"]], wanted)
        trust = (embedding - self.mask).square().sum(-1)
        return other, self_kl, trust

    @torch.no_grad()
    def diagnose(self, embedding, rows, pack, reference, prior="mask", initial=None):
        logits, features = self.forward(embedding, pack, True)
        n = len(embedding)
        select = ~pack["self"]
        owner, column = pack["owner"][select], pack["column"][select]
        target = reference["other"].to(self.device)[owner, column]
        counts = torch.bincount(owner, minlength=n).float()
        other = torch.zeros(n, device=self.device).index_add_(0, owner, stable_kl(target, logits[select])) / counts
        self_logits = logits[pack["self"]]
        logp = self_logits.log_softmax(-1)
        p = logp.exp()
        token = torch.tensor([r["ids"][r["i"]] for r in rows], device=self.device)
        raw = self.E[token]
        wanted = self.q0[None].expand(n, -1) if prior == "unigram" else reference["self_mask"].to(self.device)
        nn, dist = self.nearest(embedding, 5)
        prob, top = p.topk(5, -1)
        physics = {
            "L_other": other.cpu(),
            "L_other_MASK_reference": reference["MASK_other"],
            "L_other_initial_actual": initial if initial is not None else reference["MASK_other"],
            "self_KL_to_target": stable_kl(self_logits, wanted).cpu(),
            "self_probability": p.gather(1, token[:, None]).squeeze(1).cpu(),
            "self_echo": (p.argmax(-1) == token).float().cpu(),
            "self_entropy": (-(p * logp).sum(-1)).cpu(),
            "distance_to_MASK": (embedding - self.mask).norm(dim=-1).cpu(),
            "distance_to_Raw": (embedding - raw).norm(dim=-1).cpu(),
            "cosine_to_Raw": torch.nn.functional.cosine_similarity(embedding, raw, dim=-1).cpu(),
            "nearest_embedding_distance": dist[:, 0].cpu(),
        }
        return {
            "indices": reference["indices"], "features": features.cpu(), "embedding": embedding.cpu(),
            "physics": physics, "top_ids": top.cpu(), "top_probabilities": prob.cpu(),
            "nearest_ids": nn.cpu(), "nearest_distances": dist.cpu(),
        }

    def optimize(self, arm, rows, ids, attention, reference, parameters, mode="far"):
        reference = {**reference, "other": reference["other"].to(self.device), "self_mask": reference["self_mask"].to(self.device)}
        do_self = arm != "Inv-OtherOnly"
        pack = self.pack(rows, ids, attention, mode, include_self=do_self)
        token = torch.tensor([r["ids"][r["i"]] for r in rows], device=self.device)
        raw = self.E[token]
        simplex = arm in ("Inv-Simplex", "Simplex-ExclSelf")
        prior = "unigram" if arm == "Inv-Unigram" else "mask"
        if simplex:
            candidates = []
            for b, c in enumerate(reference["candidates"]):
                c = c.to(self.device)
                if arm == "Simplex-ExclSelf":
                    c = c[c != token[b]]
                candidates.append(torch.cat([torch.tensor([103], device=self.device), c[c != 103]]))
            width = max(map(len, candidates))
            candidate_ids = torch.zeros(len(rows), width, dtype=torch.long, device=self.device)
            valid = torch.zeros_like(candidate_ids, dtype=torch.bool)
            start = torch.empty_like(candidate_ids, dtype=torch.float32)
            for b, c in enumerate(candidates):
                candidate_ids[b, :len(c)] = c
                valid[b, :len(c)] = True
                start[b] = math.log((1 - self.cfg.inversion.simplex_mask_mass) / (len(c) - 1))
                start[b, 0] = math.log(self.cfg.inversion.simplex_mask_mass)
            parameter = torch.nn.Parameter(start)
            candidate_embeddings = self.E[candidate_ids]
            def value():
                return torch.einsum("bc,bcd->bd", parameter.masked_fill(~valid, -1e9).softmax(-1), candidate_embeddings)
        else:
            start = raw.clone() if arm == "Inv-FromRaw" else self.mask[None].expand_as(raw).clone()
            parameter = torch.nn.Parameter(start)
            def value():
                return parameter
        optimizer = torch.optim.Adam([parameter], lr=parameters["lr"])
        curves, initial, started = [], None, time.monotonic()
        lam = 0.0 if arm == "Inv-OtherOnly" else parameters["self"]
        gamma = parameters["trust"]
        steps = self.cfg.inversion.steps
        for step in range(steps):
            lr = parameters["lr_end"] + 0.5 * (parameters["lr"] - parameters["lr_end"]) * (1 + math.cos(math.pi * step / (steps - 1)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            embedding = value()
            other, self_kl, trust = self.losses(embedding, pack, reference, prior)
            if step == 0:
                initial = other.detach().cpu()
            objective = other + lam * self_kl + gamma * trust
            if step in (0, 10, 20, steps - 1):
                curves.append({
                    "step": step, "other_mean": float(other.detach().mean()),
                    "self_KL_mean": float(self_kl.detach().mean()),
                    "trust_squared_mean": float(trust.detach().mean()),
                    "objective_mean": float(objective.detach().mean()), "lr": lr,
                })
            objective.sum().backward()
            optimizer.step()
        final = value().detach()
        result = self.diagnose(final, rows, self.pack(rows, ids, attention, mode), reference, prior, initial)
        result["curves"] = curves
        result["seconds"] = time.monotonic() - started
        if simplex:
            alpha = parameter.detach().masked_fill(~valid, -1e9).softmax(-1)
            result["simplex"] = {"candidate_ids": candidate_ids.cpu(), "weights": alpha.cpu()}
        return result


def _inversion_batches(rows, cfg, mode="far"):
    return attention_batches(rows, cfg, work_fn=lambda r: (len(r[mode]) + 1) * len(r["ids"])**2)


def reference_batches(engine, rows, cfg, folder, mode="far"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for b, (items, ids, attention) in enumerate(_inversion_batches(rows, cfg, mode)):
        path = folder / f"{b:05d}.pt"
        paths.append(path)
        if not path.exists():
            atomic_save(engine.reference(items, ids, attention, mode), path)
    return paths


def merge_parts(parts, n):
    result, sample = {}, parts[0]
    for name in ("features", "embedding", "top_ids", "top_probabilities", "nearest_ids", "nearest_distances"):
        result[name] = torch.empty(n, *sample[name].shape[1:], dtype=sample[name].dtype)
        for part in parts:
            result[name][part["indices"]] = part[name]
    result["physics"] = {}
    for name in sample["physics"]:
        result["physics"][name] = torch.empty(n)
        for part in parts:
            result["physics"][name][part["indices"]] = part["physics"][name]
    result["curves"] = [{"batch_indices": p["indices"].tolist(), "history": p.get("curves", [])} for p in parts]
    result["seconds"] = sum(p.get("seconds", 0.0) for p in parts)
    if "simplex" in sample:
        result["simplex_parts"] = [{"indices": p["indices"], "values": p["simplex"]} for p in parts]
    return result


def run_variant(engine, arm, rows, cfg, parameters, reference_folder, output, mode="far"):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        return load_pt(output)
    partial = output.parent / (output.stem + "_parts")
    partial.mkdir(exist_ok=True)
    paths = reference_batches(engine, rows, cfg, reference_folder, mode)
    parts = []
    for b, ((items, ids, attention), refpath) in enumerate(zip(_inversion_batches(rows, cfg, mode), paths)):
        path = partial / f"{b:05d}.pt"
        if path.exists():
            part = load_pt(path)
        else:
            part = engine.optimize(arm, items, ids, attention, load_pt(refpath), parameters, mode)
            atomic_save(part, path)
        parts.append(part)
    result = merge_parts(parts, len(rows))
    atomic_save(result, output)
    shutil.rmtree(partial)
    return result
