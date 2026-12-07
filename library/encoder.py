"""Frozen BERT MLM backbone, layer continuation, word pooling, and memmap feature caching."""
from contextvars import ContextVar
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import BertForMaskedLM

from .data import attention_batches, collate_sequences
from .io import DATA
from .runtime import autocast, parallel, pause

_final_positions = ContextVar("bert_final_positions", default=None)


def select_positions(hidden, positions):
    if positions.dtype == torch.bool:
        return hidden[positions]
    rows = torch.arange(len(hidden), device=hidden.device)
    return hidden[rows, positions] if positions.ndim == 1 else hidden[rows[:, None], positions]


def _select_final_attention(_module, _inputs, output):
    positions = _final_positions.get()
    if positions is None:
        return output
    if isinstance(output, tuple):
        return (select_positions(output[0], positions), *output[1:])
    return select_positions(output, positions)


class FrozenMaskedBERT(nn.Module):
    """Pretrained BERT backbone with MLM head, slicing requested positions before the last FFN."""

    def __init__(self, name):
        super().__init__()
        self.model = BertForMaskedLM.from_pretrained(name).eval().requires_grad_(False)
        last_layer = self.model.bert.encoder.layer[-1]
        self.select_before_feed_forward = last_layer.chunk_size_feed_forward == 0
        if self.select_before_feed_forward:
            last_layer.attention.register_forward_hook(_select_final_attention)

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


def load_masked_encoder(cfg):
    fp16 = str(cfg.runtime.device).startswith("cuda") and cfg.runtime.get("amp") == "fp16"
    dtype = torch.float16 if fp16 else torch.float32
    encoder = FrozenMaskedBERT(cfg.encoder.name).to(device=cfg.runtime.device, dtype=dtype).eval()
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


def attention_bias(attention, dtype):
    """Additive attention mask matching BERT's encoder block signature."""
    return (~attention)[:, None, None].to(dtype) * torch.finfo(dtype).min


def continue_layers(model, hidden, attention, start_layer):
    """Propagate hidden states through BERT encoder layers [start_layer:]."""
    bias = attention_bias(attention, hidden.dtype)
    for block in model.bert.encoder.layer[start_layer:]:
        hidden = block(hidden, attention_mask=bias)
    return hidden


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


def focal_vectors(encoder, ids, attention, word_ids, focal, replacements=None, gates=None):
    positions = word_ids == focal[:, None]
    values = encoder(ids, attention, positions, replacement_ids=replacements, gates=gates)["features"].float()
    owners = positions.nonzero(as_tuple=True)[0]
    summed = values.new_zeros(len(ids), values.shape[-1]).index_add_(0, owners, values)
    return summed / positions.sum(-1, keepdim=True)


@torch.no_grad()
def encode_words(encoder, rows, cfg):
    """Extract mean-WordPiece word vectors for a list of tokenized sentence dicts."""
    chunks = []
    for batch_rows, ids, attention in DataLoader(
        rows, batch_size=cfg.runtime.batch_size, collate_fn=collate_sequences,
        num_workers=cfg.runtime.workers,
    ):
        with autocast(cfg):
            hidden = encoder(ids.to(cfg.runtime.device), attention.to(cfg.runtime.device))["features"]
        width = max(int(r["word_ids"].max()) + 1 for r in batch_rows)
        word_ids = torch.full_like(ids, -1, device=hidden.device)
        for i, r in enumerate(batch_rows):
            word_ids[i, :len(r["word_ids"])] = torch.as_tensor(r["word_ids"], device=hidden.device)
        pooled = pool_words(hidden, word_ids, width)
        for i, r in enumerate(batch_rows):
            focals = r["focals"] if "focals" in r else torch.arange(int(r["word_ids"].max()) + 1)
            chunks.append(pooled[i, focals.to(hidden.device)].cpu())
        pause(cfg)
    return torch.cat(chunks)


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
    batch_size = cfg.runtime.get("feature_batch_size", cfg.runtime.batch_size)
    for items, ids, attention in attention_batches(rows, cfg, batch_size=batch_size):
        states = model.bert(ids.to(device), attention_mask=attention.to(device), output_hidden_states=True).hidden_states
        bi, pi, gi, targets = [], [], [], []
        for k, row in enumerate(items):
            for bank_id, pieces in row["targets"]:
                bi.extend([k] * len(pieces))
                pi.extend(pieces)
                gi.extend([len(targets)] * len(pieces))
                targets.append(bank_id)
        bi, pi, gi = (torch.tensor(v, device=device) for v in (bi, pi, gi))
        counts = torch.bincount(gi, minlength=len(targets)).float()[:, None]
        for layer in layers:
            pooled = torch.zeros(len(targets), dim, device=device).index_add_(0, gi, states[layer][bi, pi]) / counts
            arrays[layer][targets] = pooled.cpu()
        pause(cfg)
    return {"rows": len(bank_rows), "unique_inputs": len(rows)}
