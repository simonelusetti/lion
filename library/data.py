"""Tensor padding, tokenization, attention-budget batching, and deduplicated focal TokenBank."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha1
from pathlib import Path
import re

import torch
from datasets import DatasetDict, load_from_disk
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer

from .datasets import BUILDERS
from .io import absolute, load_pt
from .labels import LABELS


def signature(value):
    return sha1(OmegaConf.to_yaml(value, resolve=True, sort_keys=True).encode()).hexdigest()[:12]


def token_path(cfg):
    key = signature(OmegaConf.create({
        "data": OmegaConf.to_container(cfg.data, resolve=True),
        "encoder": OmegaConf.to_container(cfg.encoder, resolve=True),
    }))
    return absolute(cfg.paths.cache) / "tokens" / key


def pad_rows(rows, fields, *, length_key="ids"):
    """Pad 1-D sequence fields from a list of dicts into a single batch dict with attention & lengths."""
    lengths = torch.tensor([len(r[length_key]) for r in rows], dtype=torch.long)
    width = int(lengths.max())
    batch = {
        "lengths": lengths,
        "attention": torch.arange(width)[None] < lengths[:, None],
    }
    for key, pad_value in fields.items():
        batch[key] = pad_sequence(
            [torch.as_tensor(r[key], dtype=torch.long) for r in rows],
            batch_first=True, padding_value=pad_value,
        )
    return batch


def prepare_data(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, use_fast=True)
    path = token_path(cfg)
    if path.exists():
        return load_from_disk(path), tokenizer
    raw = BUILDERS[cfg.data.name]()
    if "validation" not in raw:
        split = raw["train"].train_test_split(test_size=cfg.data.validation_fraction, seed=cfg.data.seed)
        raw = DatasetDict(train=split["train"], validation=split["test"], test=raw["test"])
    labels = LABELS[cfg.data.name]
    index = {str(i): i for i in range(len(labels))} | {name: i for i, name in enumerate(labels)}

    def encode(row, sentence_id):
        tokens = tokenizer(
            row["tokens"], is_split_into_words=True, truncation=True,
            max_length=cfg.encoder.max_length, add_special_tokens=cfg.encoder.special_tokens,
        )
        source_words = tokens.word_ids()
        starts = [i for i, w in enumerate(source_words)
                  if w is not None and (i == 0 or w != source_words[i - 1])]
        kept = [source_words[i] for i in starts]
        slots = {word: slot for slot, word in enumerate(kept)}
        return {
            "ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"],
            "word_ids": [-1 if w is None else slots[w] for w in source_words],
            "positions": starts,
            "labels": [-100 if row["labels"][w] is None else index[str(row["labels"][w])] for w in kept],
            "words": [row["tokens"][w] for w in kept], "sentence_id": sentence_id,
        }

    data = {}
    for name, split in raw.items():
        cap = cfg.data.cap[name]
        if cap is not None:
            split = split.shuffle(seed=cfg.data.seed).select(range(min(cap, len(split))))
        data[name] = split.map(
            encode, with_indices=True, remove_columns=split.column_names,
            load_from_cache_file=False, desc=f"Tokenize {cfg.data.name}/{name}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    data = DatasetDict(data)
    data.save_to_disk(path)
    return data, tokenizer


def collate_tokenized(rows, pad_id=0):
    batch = pad_rows(rows, {"ids": pad_id, "attention_mask": 0, "word_ids": -1, "positions": 0, "labels": -100})
    counts = torch.tensor([len(row["positions"]) for row in rows])
    batch["word_mask"] = torch.arange(batch["positions"].shape[1])[None] < counts[:, None]
    batch["sentence_ids"] = torch.tensor([row["sentence_id"] for row in rows])
    return batch


def collate_sequences(rows):
    batch = pad_rows(rows, {"ids": 0})
    return rows, batch["ids"], batch["attention"]


class BucketBatches(Sampler):
    """Sort by length once; shuffle batches rather than individual sentences."""

    def __init__(self, lengths, batch_size, shuffle, seed):
        order = torch.as_tensor(lengths).argsort().tolist()
        self.batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self), generator=generator).tolist() if self.shuffle else range(len(self))
        self.epoch += 1
        for index in order:
            yield self.batches[index]


def loader(dataset, cfg, tokenizer, train=False):
    options = dict(
        collate_fn=partial(collate_tokenized, pad_id=tokenizer.pad_token_id),
        num_workers=cfg.runtime.workers,
        pin_memory=str(cfg.runtime.device).startswith("cuda"),
        persistent_workers=cfg.runtime.workers > 0,
    )
    if train and cfg.train.bucket:
        sampler = BucketBatches([len(row) for row in dataset["ids"]], cfg.train.batch_size,
                                cfg.train.shuffle, cfg.seed)
        return DataLoader(dataset, batch_sampler=sampler, **options)
    return DataLoader(
        dataset, batch_size=cfg.train.batch_size if train else cfg.runtime.batch_size,
        shuffle=train and cfg.train.shuffle, **options,
    )


def attention_batches(rows, cfg, *, batch_size=None, work_fn=None):
    """Length-bucketed DataLoader bounded by quadratic attention cost."""
    size = batch_size or cfg.runtime.batch_size
    budget = cfg.runtime.attention_budget
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    groups, batch, used = [], [], 0
    for index in order:
        length = len(rows[index]["ids"])
        cost = work_fn(rows[index]) if work_fn is not None else length * length
        exceeds = used + cost > budget if work_fn is not None else (len(batch) + 1) * length**2 > budget
        if batch and (len(batch) >= size or exceeds):
            groups.append(batch)
            batch, used = [], 0
        batch.append(index)
        used += cost
    if batch:
        groups.append(batch)
    return DataLoader(
        rows, batch_sampler=groups, collate_fn=collate_sequences,
        num_workers=cfg.runtime.workers, pin_memory=str(cfg.runtime.device).startswith("cuda"),
    )


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def readout_data(rows, features, task):
    y = torch.cat([row["gold"][task] for row in rows])
    sentence = torch.repeat_interleave(
        torch.tensor([row["sentence"] for row in rows]),
        torch.tensor([len(row["focals"]) for row in rows]),
    )
    labeled = y >= 0
    return {"features": features[labeled, None], "y": y[labeled], "sentence": sentence[labeled]}


def full_readout_data(source_run, anchors):
    """Original full-train and raw native-dev views over saved frozen features."""
    source_run = Path(source_run)
    full = load_pt(source_run / "scorer/full_features.pt")
    bank = load_pt(source_run / "prepare/sentences.pt")
    lengths = anchors["word_offsets"][1:] - anchors["word_offsets"][:-1]
    raw = {"features": full["train"][:, None], "y": anchors["gold"], "sentence": anchors["sentence"].repeat_interleave(lengths)}
    validation = readout_data(bank["sets"]["validation"], full["validation"], "ner")
    return raw, validation, len(anchors["labels"])


class TokenBank:
    """Deduplicated sentence/focal-piece bank with centered 510-piece windowing."""

    def __init__(self, tokenizer, max_length=512):
        self.t = tokenizer
        self.max_length = max_length
        self.rows = []
        self.lookup = {}
        self.cropped = Counter()
        self.excluded = Counter()
        self.word_cache = {}

    def add(self, ids, pieces, surface, words, positions, word, source):
        if len(ids) > self.max_length:
            width = self.max_length - 2
            start = max(1, min(min(pieces) - width // 2, len(ids) - width - 1))
            end = start + width
            assert max(pieces) < end
            ids = [self.t.cls_token_id] + ids[start:end] + [self.t.sep_token_id]
            pieces = [p - start + 1 for p in pieces]
            positions = {w: [p - start + 1 for p in ps if start <= p < end] for w, ps in positions.items()}
            positions = {w: ps for w, ps in positions.items() if ps}
            self.cropped[source] += 1
        key = (tuple(ids), tuple(pieces))
        if key in self.lookup:
            return self.lookup[key]
        index = len(self.rows)
        self.lookup[key] = index
        self.rows.append({
            "ids": ids, "pieces": pieces, "surface": surface, "words": words,
            "positions": positions, "word": word, "bank": index,
        })
        return index

    def words(self, words, focal, source):
        key = tuple(words)
        if key not in self.word_cache:
            encoded = self.t(words, is_split_into_words=True)
            positions = defaultdict(list)
            for p, w in enumerate(encoded.word_ids()):
                if w is not None:
                    positions[w].append(p)
            self.word_cache[key] = (encoded["input_ids"], dict(positions))
        ids, positions = self.word_cache[key]
        focals = [focal] if isinstance(focal, int) else list(focal)
        if any(w not in positions for w in focals):
            self.excluded[source] += 1
            return None
        pieces = [p for w in focals for p in positions[w]]
        return self.add(ids, pieces, " ".join(words[w] for w in focals), words, positions, focals[0], source)

    def text(self, text, start, end, source):
        encoded = self.t(text, return_offsets_mapping=True)
        pieces = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > start and a < end and b > a]
        assert pieces, (text, start, end)
        spans = list(re.finditer(r"\S+", text))
        words = [s.group() for s in spans]
        positions = defaultdict(list)
        cursor = 0
        for i, (a, b) in enumerate(encoded["offset_mapping"]):
            if b <= a:
                continue
            while cursor + 1 < len(spans) and a >= spans[cursor].end():
                cursor += 1
            positions[cursor].append(i)
        word = next((w for w, s in enumerate(spans) if s.start() <= start < s.end()), 0)
        return self.add(encoded["input_ids"], pieces, text[start:end], words, dict(positions), word, source)

    def replace(self, index, token, surface, source="swords"):
        row = self.rows[index]
        assert len(row["pieces"]) == 1
        ids = list(row["ids"])
        ids[row["pieces"][0]] = token
        words = list(row["words"])
        words[row["word"]] = surface
        return self.add(ids, list(row["pieces"]), surface, words, row["positions"], row["word"], source)
