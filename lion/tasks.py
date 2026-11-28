"""Task metadata, tokenization, caching, and DataLoaders across sequence labelling tasks."""
from functools import partial
from pathlib import Path

import torch
from datasets import DatasetDict, load_from_disk
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer

from .datasets import BUILDERS
from .io import ROOT, signature

from .labels import LABELS

SHARED_NER = ["O", "PER", "ORG", "LOC"]
NER_TASKS = ("fewnerd", "conll2003", "wikiann", "wnut")

TASKS = {
    name: {
        "labels": labels,
        "is_bio": any(label.startswith(("B-", "I-")) for label in labels),
        "has_spans": name in (*NER_TASKS, "conll2000"),
        "shared": SHARED_NER if name in NER_TASKS else None,
        "transfer": tuple(t for t in NER_TASKS if t != name) if name in NER_TASKS else (),
    }
    for name, labels in LABELS.items()
}


from .metrics import shared_label


def shared_mapping(labels):
    return torch.tensor([SHARED_NER.index(shared_label(tag)) for tag in labels], dtype=torch.long)


def dataset_config(cfg, name):
    return OmegaConf.merge(cfg, {"data": OmegaConf.load(ROOT / "conf" / "data" / f"{name}.yaml")})


def token_cache_path(cfg):
    key = signature(OmegaConf.create({
        "data": OmegaConf.to_container(cfg.data, resolve=True),
        "encoder": OmegaConf.to_container(cfg.encoder, resolve=True),
    }))
    return Path(cfg.paths.cache) / "tokens" / key


def prepare_data(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, use_fast=True)
    path = token_cache_path(cfg)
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
            "ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
            "word_ids": [-1 if w is None else slots[w] for w in source_words],
            "positions": starts,
            "labels": [-100 if row["labels"][w] is None else index[str(row["labels"][w])] for w in kept],
            "words": [row["tokens"][w] for w in kept],
            "sentence_id": sentence_id,
        }

    data = {}
    for name, split in raw.items():
        cap = cfg.data.cap[name]
        if cap is not None:
            split = split.shuffle(seed=cfg.data.seed).select(range(min(cap, len(split))))
        data[name] = split.map(encode, with_indices=True, remove_columns=split.column_names,
                               load_from_cache_file=False, desc=f"Tokenize {cfg.data.name}/{name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = DatasetDict(data)
    data.save_to_disk(path)
    return data, tokenizer


def collate(rows, pad_id=0):
    padding = {"ids": pad_id, "attention_mask": 0, "word_ids": -1, "positions": 0, "labels": -100}
    batch = {
        key: pad_sequence([torch.tensor(row[key], dtype=torch.long) for row in rows],
                          batch_first=True, padding_value=value)
        for key, value in padding.items()
    }
    counts = torch.tensor([len(row["positions"]) for row in rows])
    batch["word_mask"] = torch.arange(batch["positions"].shape[1])[None] < counts[:, None]
    batch["sentence_ids"] = torch.tensor([row["sentence_id"] for row in rows])
    return batch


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
        collate_fn=partial(collate, pad_id=tokenizer.pad_token_id),
        num_workers=cfg.runtime.workers,
        pin_memory=cfg.runtime.device.startswith("cuda"),
        persistent_workers=cfg.runtime.workers > 0,
    )
    if train and cfg.train.bucket:
        sampler = BucketBatches([len(row) for row in dataset["ids"]], cfg.train.batch_size,
                                cfg.train.shuffle, cfg.seed)
        return DataLoader(dataset, batch_sampler=sampler, **options)
    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size if train else cfg.runtime.batch_size,
        shuffle=train and cfg.train.shuffle,
        **options,
    )


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def word_counts(words, labels, num_labels, num_types=None):
    n = int(words.max()) + 1 if num_types is None else num_types
    return torch.bincount(words * num_labels + labels, minlength=n * num_labels).reshape(n, num_labels)


def ambiguity_categories(counts, threshold=0.0):
    """Classify each word type as 0=unseen, 1=seen-unambiguous, 2=seen-ambiguous."""
    total = counts.sum(-1)
    valid = counts > 0 if threshold == 0 else (counts.double() >= threshold * total[:, None]) & (counts > 0)
    nlabels = valid.sum(-1)
    return torch.where(total == 0, 0, torch.where(nlabels <= 1, 1, 2)), nlabels


def fewnerd_parquet(split):
    from huggingface_hub import hf_hub_download
    rev = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b"
    return hf_hub_download("DFKI-SLT/few-nerd", f"supervised/{split}-00000-of-00001.parquet",
                           revision=rev, repo_type="dataset", local_files_only=True)


def collect_metadata(cfg, cache, originals_dir, return_rows=False):
    """Recover surface word forms aligned with cached training and evaluation splits."""
    import pyarrow.parquet as pq
    from .io import read_csv

    sentences = read_csv(Path(originals_dir) / "sentences.csv")
    native_train = pq.read_table(fewnerd_parquet("train"), columns=["tokens"]).to_pylist()
    forms = []
    for row in sentences:
        forms.extend(native_train[int(row["source_id"].split("/")[-1])]["tokens"][:int(row["words"])])
    tests, token_rows, sources = {}, {"id": []}, []
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, use_fast=True, local_files_only=True)
    raw = pq.read_table(fewnerd_parquet("test"), columns=["tokens", "ner_tags"]).to_pylist()
    words, gold = [], []
    for start in range(0, len(raw), 256):
        block = raw[start:start + 256]
        encoded = tokenizer([r["tokens"] for r in block], is_split_into_words=True,
                            add_special_tokens=True, truncation=True, max_length=cfg.encoder.max_length)
        for i, row in enumerate(block):
            kept = list(dict.fromkeys(w for w in encoded.word_ids(i) if w is not None))
            words.extend(row["tokens"][w] for w in kept)
            gold.extend(row["ner_tags"][w] for w in kept)
            if return_rows:
                packed = {w: j for j, w in enumerate(kept)}
                token_rows["id"].append({
                    "ids": encoded["input_ids"][i],
                    "word_ids": [packed.get(w, -1) for w in encoded.word_ids(i)],
                    "words": [row["tokens"][w] for w in kept],
                })
    tests["id"] = words
    if not torch.equal(torch.tensor(gold), cache["sets"]["id"]["data"]["y"]):
        raise ValueError("Native test words do not align with cached gold")
    for split, item in cache["sets"].items():
        if split == "id":
            continue
        target = item["target"]
        local = dataset_config(cfg, target)
        local.encoder.special_tokens = True
        path = token_cache_path(local)
        data = load_from_disk(path)
        rows = [r for r in data["test"] if r["labels"]]
        tests[split] = [w for r in rows for w in r["words"]]
        if not torch.equal(torch.tensor([y for r in rows for y in r["labels"]]), item["data"]["y"]):
            raise ValueError(f"{target}: cached word metadata/gold mismatch")
        sources.append({"target": target, "metadata_source": str(path), "word_metadata": "reused existing token cache"})
        if return_rows:
            token_rows[split] = rows
    return (forms, tests, sources, token_rows) if return_rows else (forms, tests, sources)


def cached_originals(source_run, originals_dir):
    """Load an explicitly saved fit subset and its frozen features, in bank order."""
    from .io import load_json, load_pt
    source_run, originals_dir = Path(source_run), Path(originals_dir)
    bank = load_pt(source_run / "prepare" / "sentences.pt")
    chosen = set(load_json(originals_dir / "subset.json")["source_ids"])
    rows = [r for r in bank["sets"]["train"] if r["source_id"] in chosen]
    raw = load_pt(originals_dir / "raw.pt")
    lengths = [len(r["focals"]) for r in rows]
    return bank, [{**r, "hidden": x} for r, x in zip(rows, raw["features"][:, 0].split(lengths))]
