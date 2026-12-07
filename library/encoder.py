"""Frozen BERT/ELECTRA encoders, word pooling, and deduplicated feature extraction/memmap caching."""
from contextvars import ContextVar
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, BertForMaskedLM, BertModel

from .data import attention_batches, frozen_loader
from .io import DATA, absolute
from .runtime import autocast, parallel, pause

_final_positions = ContextVar("bert_final_positions", default=None)


def select_positions(hidden, positions):
    if positions.dtype == torch.bool:
        return hidden[positions]
    rows = torch.arange(len(hidden), device=hidden.device)
    return hidden[rows, positions] if positions.ndim == 1 else hidden[rows[:, None], positions]


def select_final_attention(_module, _inputs, output):
    positions = _final_positions.get()
    if positions is None:
        return output
    if isinstance(output, tuple):
        return (select_positions(output[0], positions), *output[1:])
    return select_positions(output, positions)


class FrozenBERT(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.model = BertModel.from_pretrained(name).eval().requires_grad_(False)
        self.dimension = self.model.config.hidden_size
        self.num_heads = self.model.config.num_attention_heads

    def head_projections(self):
        return torch.stack([layer.attention.output.dense.weight.detach()
                            for layer in self.model.encoder.layer])

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, ids, attention_mask, heads=False, all_layers=True):
        h = self.model.embeddings(ids)
        layers, contexts = [h] if all_layers else [], []
        bias = attention_mask[:, None, None, :].to(h.dtype).clamp_min(1e-9).log()
        for layer in self.model.encoder.layer:
            attention = layer.attention.self
            shape = (*h.shape[:2], attention.num_attention_heads, attention.attention_head_size)
            q, k, v = (projection(h).view(shape).transpose(1, 2)
                       for projection in (attention.query, attention.key, attention.value))
            if bias.requires_grad and h.is_cuda:
                with sdpa_kernel(SDPBackend.MATH):
                    context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            else:
                context = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            context = context.transpose(1, 2).reshape_as(h)
            if heads:
                contexts.append(context)
            a = layer.attention.output(context, h)
            h = layer.output(layer.intermediate(a), a)
            if all_layers:
                layers.append(h)
        output = {"features": torch.stack(layers, dim=2) if all_layers else h.unsqueeze(2)}
        if heads:
            output["heads"] = torch.stack(contexts, dim=2)
        return output


class FrozenMaskedBERT(nn.Module):
    """Pretrained BERT backbone with its MLM head, slicing requested positions before the last FFN."""

    def __init__(self, name):
        super().__init__()
        self.model = BertForMaskedLM.from_pretrained(name).eval().requires_grad_(False)
        last_layer = self.model.bert.encoder.layer[-1]
        self.select_before_feed_forward = last_layer.chunk_size_feed_forward == 0
        if self.select_before_feed_forward:
            last_layer.attention.register_forward_hook(select_final_attention)

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, ids, attention_mask, positions=None, mlm=False,
                replacement_ids=None, gates=None):
        if replacement_ids is None:
            inputs = {"input_ids": ids}
        else:
            embeddings = self.model.bert.embeddings.word_embeddings
            original = embeddings(ids)
            mixed = torch.lerp(embeddings(replacement_ids), original, gates[..., None].to(original.dtype))
            inputs = {"inputs_embeds": mixed}
        request = _final_positions.set(positions if self.select_before_feed_forward else None)
        try:
            hidden = self.model.bert(**inputs, attention_mask=attention_mask, return_dict=False)[0]
        finally:
            _final_positions.reset(request)
        if positions is not None and not self.select_before_feed_forward:
            hidden = select_positions(hidden, positions)
        return {"logits": self.model.cls(hidden)} if mlm else {"features": hidden}


def build_encoder(cfg):
    return {"bert": FrozenBERT}[cfg.family](cfg.name)


def build_masked_encoder(cfg):
    return {"bert": FrozenMaskedBERT}[cfg.family](cfg.name)


def load_masked_encoder(cfg):
    fp16 = str(cfg.runtime.device).startswith("cuda") and cfg.runtime.get("amp") == "fp16"
    dtype = torch.float16 if fp16 else torch.float32
    encoder = build_masked_encoder(cfg.encoder).to(device=cfg.runtime.device, dtype=dtype).eval()
    return parallel(encoder, cfg, frozen=True)


def load_eager_mlm(cfg, *, model_path=None, attn_implementation="eager", local_files_only=True):
    """Load frozen float32 BertForMaskedLM (defaulting to shared data/models/bert-base-uncased)."""
    source = model_path or cfg.encoder.get("path") or (DATA / "models/bert-base-uncased")
    return (
        BertForMaskedLM.from_pretrained(
            source, dtype=torch.float32,
            attn_implementation=attn_implementation, local_files_only=local_files_only,
        )
        .to(cfg.runtime.device)
        .eval()
        .requires_grad_(False)
    )


def word_features(encoded, positions):
    """Gather each word's first WordPiece: [B, T, L, D] -> [B, W, L, D]."""
    return {
        key: value.gather(1, positions[..., None, None].expand(-1, -1, value.shape[2], value.shape[3]))
        for key, value in encoded.items()
    }


def pool_words(hidden, word_ids, width):
    """Mean-pool subword hidden states [B, T, D] into word vectors [B, W, D]."""
    hidden = hidden.float()
    valid = word_ids >= 0
    slots = word_ids.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
    sums = hidden.new_zeros(hidden.shape[0], width, hidden.shape[-1])
    sums.scatter_add_(1, slots, hidden * valid.unsqueeze(-1))
    counts = hidden.new_zeros(hidden.shape[0], width)
    counts.scatter_add_(1, word_ids.clamp_min(0), valid.to(hidden.dtype))
    return sums / counts.clamp_min(1).unsqueeze(-1)


def expand_gates(gates, word_ids, attention_mask):
    words = gates.gather(1, word_ids.clamp_min(0))
    return torch.where(word_ids >= 0, words, attention_mask.to(words.dtype))


def focal_vectors(encoder, ids, attention, word_ids, focal, replacements=None, gates=None):
    positions = word_ids == focal[:, None]
    values = encoder(ids, attention, positions, replacement_ids=replacements, gates=gates)["features"].float()
    owners = positions.nonzero(as_tuple=True)[0]
    summed = values.new_zeros(len(ids), values.shape[-1]).index_add_(0, owners, values)
    return summed / positions.sum(-1, keepdim=True)


def _collate_word_rows(rows):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :len(r["ids"])] = r["ids"]
        attention[i, :len(r["ids"])] = True
    return ids, attention, rows


@torch.no_grad()
def encode_words(encoder, rows, cfg):
    """Extract mean-WordPiece word vectors for a list of tokenized sentence dicts."""
    chunks = []
    for ids, attention, batch_rows in DataLoader(
        rows, batch_size=cfg.runtime.batch_size, collate_fn=_collate_word_rows,
        num_workers=cfg.runtime.workers,
    ):
        with autocast(cfg):
            hidden = encoder(ids.to(cfg.runtime.device), attention.to(cfg.runtime.device))["features"]
        width = max(int(r["word_ids"].max()) + 1 for r in batch_rows)
        word_ids = torch.full_like(ids, -1, device=hidden.device)
        for i, r in enumerate(batch_rows):
            word_ids[i, :len(r["word_ids"])] = r["word_ids"].to(hidden.device)
        pooled = pool_words(hidden, word_ids, width)
        for i, r in enumerate(batch_rows):
            focals = r["focals"] if "focals" in r else torch.arange(int(r["word_ids"].max()) + 1)
            chunks.append(pooled[i, focals.to(hidden.device)].cpu())
        pause(cfg)
    return torch.cat(chunks)


@torch.no_grad()
def full_features(encoder, sets, cfg, dtype=torch.float16):
    result = {}
    device = cfg.runtime.device
    for name, rows in sets.items():
        parts = []
        for batch in frozen_loader(rows, cfg):
            with autocast(cfg):
                hidden = encoder(batch["ids"].to(device, non_blocking=True),
                                 batch["attention"].to(device, non_blocking=True))["features"]
            words = batch["word_ids"].to(device, non_blocking=True)
            pooled = pool_words(hidden, words, int(batch["focal"].max()) + 1)
            parts.append(pooled[batch["owner"].to(device, non_blocking=True),
                                batch["focal"].to(device, non_blocking=True)].to(device="cpu", dtype=dtype))
        result[name] = torch.cat(parts)
    return result


def feature_load(path, n, dim=768, dtype=torch.float32):
    """Memory-map a flat binary [n, dim] feature cache."""
    return torch.from_file(str(path), shared=False, size=n * dim, dtype=dtype).reshape(n, dim)


@torch.no_grad()
def encode_bank_memmap(model, bank_rows, layers, out_dir, cfg, *, mode="raw", mask_id=103):
    """Deduplicated multi-layer focal-span extraction streamed to float32 .bin memmaps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.runtime.device
    dim = model.config.hidden_size
    arrays = {
        layer: torch.from_file(str(out_dir / f"{mode}_layer{layer}.bin"), shared=True,
                               size=len(bank_rows) * dim, dtype=torch.float32).reshape(len(bank_rows), dim)
        for layer in layers
    }
    rows, grouped = [], {}
    for i, row in enumerate(bank_rows):
        ids = list(row["ids"])
        if mode == "mask":
            for p in row["pieces"]:
                ids[p] = mask_id
        key = tuple(ids)
        if key not in grouped:
            grouped[key] = len(rows)
            rows.append({"ids": ids, "targets": []})
        rows[grouped[key]]["targets"].append((i, row["pieces"]))
    for items, ids, attention in attention_batches(rows, cfg, batch_size=cfg.runtime.get("feature_batch_size", cfg.runtime.batch_size)):
        states = model.bert(ids.to(device), attention_mask=attention.to(device), output_hidden_states=True).hidden_states
        bi, pi, gi, targets = [], [], [], []
        for k, row in enumerate(items):
            for bank_id, pieces in row["targets"]:
                bi.extend([k] * len(pieces))
                pi.extend(pieces)
                gi.extend([len(targets)] * len(pieces))
                targets.append(bank_id)
        bi = torch.tensor(bi, device=device)
        pi = torch.tensor(pi, device=device)
        gi = torch.tensor(gi, device=device)
        counts = torch.bincount(gi, minlength=len(targets)).float()[:, None]
        for layer in layers:
            pooled = torch.zeros(len(targets), dim, device=device).index_add_(0, gi, states[layer][bi, pi]) / counts
            arrays[layer][targets] = pooled.cpu()
        pause(cfg)
    return {"rows": len(bank_rows), "unique_inputs": len(rows)}


def load_judge_encoder(cfg):
    options = {"cache_dir": str(absolute(cfg.joint.judge_cache)), "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(cfg.joint.judge_name, use_fast=True, **options)
    model = AutoModel.from_pretrained(cfg.joint.judge_name, **options).to(cfg.runtime.device).eval().requires_grad_(False)
    return model, tokenizer


@torch.no_grad()
def encode_judge(cfg, model, tokenizer, records):
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + len(r["focals"]))
    chunks = []
    for start in range(0, len(records), 512):
        block = records[start:start + 512]
        encoded = tokenizer(
            [r["words"] for r in block], is_split_into_words=True, add_special_tokens=True,
            truncation=True, max_length=cfg.encoder.max_length, return_overflowing_tokens=True,
        )
        for i, owner in enumerate(encoded["overflow_to_sample_mapping"]):
            mapping = {int(f): offsets[start + owner] + j for j, f in enumerate(block[owner]["focals"])}
            chunks.append({
                "ids": torch.tensor(encoded["input_ids"][i]),
                "dest": torch.tensor([mapping.get(w, -1) for w in encoded.word_ids(i)]),
            })

    def _collate(rows):
        width = max(len(r["ids"]) for r in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        dest = torch.full_like(ids, -1)
        for i, r in enumerate(rows):
            n = len(r["ids"])
            ids[i, :n] = r["ids"]
            attention[i, :n] = True
            dest[i, :n] = r["dest"]
        return ids, attention, dest

    total = offsets[-1]
    accum = torch.zeros(total, model.config.hidden_size)
    counts = torch.zeros(total)
    for ids, attention, dest in DataLoader(chunks, batch_size=cfg.runtime.batch_size,
                                           collate_fn=_collate, num_workers=cfg.runtime.workers):
        ids, attention = ids.to(cfg.runtime.device), attention.to(cfg.runtime.device)
        active = dest >= 0
        with autocast(cfg):
            hidden = model(input_ids=ids, attention_mask=attention).last_hidden_state
        target = dest[active]
        accum.index_add_(0, target, hidden.cpu()[active].float())
        counts.index_add_(0, target, torch.ones(len(target)))
    if (counts == 0).any():
        raise ValueError("Judge tokenizer omitted a requested focal word")
    accum /= counts[:, None]
    return accum.half(), {"sentences": len(records), "requested_words": total, "encoder_chunks": len(chunks)}
