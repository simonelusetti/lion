"""Tokenization, padded word alignment, attention-budget DataLoaders, and benchmark banks."""
from collections import Counter, defaultdict
from functools import partial
import gzip
from hashlib import sha1
import json
from pathlib import Path
import re

import torch
from datasets import DatasetDict, load_from_disk
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer

from .datasets import BUILDERS, UD_REPO, _gum_discourse_labels, fewnerd_parquet
from .io import DATA, absolute, dataset_config, load_json, load_pt, read_csv, write_csv
from .labels import LABELS, NER, TYPES, bio_targets


def signature(value):
    return sha1(OmegaConf.to_yaml(value, resolve=True, sort_keys=True).encode()).hexdigest()[:12]


def token_path(cfg):
    key = signature(OmegaConf.create({
        "data": OmegaConf.to_container(cfg.data, resolve=True),
        "encoder": OmegaConf.to_container(cfg.encoder, resolve=True),
    }))
    return absolute(cfg.paths.cache) / "tokens" / key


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


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def collate_sequences(rows):
    width = max(len(row["ids"]) for row in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        n = len(row["ids"])
        ids[i, :n] = torch.as_tensor(row["ids"], dtype=torch.long)
        attention[i, :n] = True
    return rows, ids, attention


def attention_batches(rows, cfg, *, batch_size=None, work_fn=None):
    """Length-bucketed DataLoader bounded by quadratic attention cost."""
    size = batch_size or cfg.runtime.batch_size
    budget = cfg.runtime.attention_budget
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    groups, batch, used = [], [], 0
    for index in order:
        length = len(rows[index]["ids"])
        cost = work_fn(rows[index]) if work_fn is not None else length * length
        if batch and (len(batch) >= size or (used + cost > budget if work_fn is not None else (len(batch) + 1) * length**2 > budget)):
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


# ---------------------------------------------------------------------------
# Deduplicated focal-span token bank & lexical/entity benchmark loaders
# ---------------------------------------------------------------------------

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


def strict_oracle_pairs(pairs, bank_rows):
    """Forbid fit-WordPiece identity overlap in held-out oracle evaluation endpoints."""
    fit_ids = {
        bank_rows[p[side]]["ids"][bank_rows[p[side]]["pieces"][0]]
        for p in pairs if p["cell"] == "SYN" and p["oracle_fit"] for side in ("a", "b")
    }
    removed = 0
    for pair in pairs:
        if pair["held"] and any(bank_rows[pair[s]]["ids"][bank_rows[pair[s]]["pieces"][0]] in fit_ids for s in ("a", "b")):
            pair["held"] = False
            removed += 1
    return {"oracle_fit_token_types": len(fit_ids), "held_pairs_excluded_fit_token_overlap": removed}


def semcor_data(bank, tokenizer, pairs_per_cell, rng, *, nltk_dir=None):
    import nltk
    from nltk.corpus import semcor, wordnet as wn
    nltk_path = str(nltk_dir or (DATA / "nltk_data"))
    if nltk_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_path)
    wn.ensure_loaded()
    semcor.ensure_loaded()
    sentences, occurrences, single = [], [], {}

    def eligible(word):
        if word not in single:
            ids = tokenizer(word, add_special_tokens=False)["input_ids"]
            single[word] = len(ids) == 1 and ids[0] != tokenizer.unk_token_id and word.isalpha()
        return single[word]

    for sid, sentence in enumerate(semcor.tagged_sents(tag="sem")):
        words, annotations = [], []
        for part in sentence:
            leaves = part.leaves() if isinstance(part, nltk.Tree) else list(part)
            start = len(words)
            words.extend(leaves)
            if isinstance(part, nltk.Tree) and len(leaves) == 1 and hasattr(part.label(), "synset"):
                label = part.label()
                syn = label.synset()
                pos = "a" if syn.pos() == "s" else syn.pos()
                if pos in ("n", "v", "a") and eligible(leaves[0]):
                    annotations.append((start, label.name().lower(), syn.name(), pos))
        sentences.append(words)
        for word, lemma, synset, pos in annotations:
            occurrences.append({"sentence": sid, "word": word, "lemma": lemma, "synset": synset, "pos": pos, "surface": words[word]})

    byword = defaultdict(lambda: defaultdict(list))
    bysense, bypos = defaultdict(list), defaultdict(list)
    for i, row in enumerate(occurrences):
        byword[row["lemma"]][row["synset"]].append(i)
        bysense[row["synset"]].append(i)
        bypos[row["pos"]].append(i)
    words = sorted(w for w, senses in byword.items() if sum(len(ids) >= 3 for ids in senses.values()) >= 2)
    vocabulary = sorted(byword)
    rng.shuffle(vocabulary)
    fit = set(vocabulary[:len(vocabulary) // 2])
    pairs, used, cell_counts = [], set(), Counter()
    for word in words:
        senses = {s: ids for s, ids in byword[word].items() if len(ids) >= 3}
        focal = [i for ids in senses.values() for i in ids]
        syn_focal = [i for i in focal if any(occurrences[j]["lemma"] != word for j in bysense[occurrences[i]["synset"]])]
        for cell in ("SL", "PS", "SYN", "CL"):
            unique = set()
            source = syn_focal if cell == "SYN" else focal
            if not source:
                continue
            for _ in range(pairs_per_cell * 30):
                a = rng.choice(source)
                row = occurrences[a]
                if cell == "SL":
                    pool = senses[row["synset"]]
                elif cell == "PS":
                    pool = [i for sense, ids in senses.items() if sense != row["synset"] for i in ids]
                elif cell == "SYN":
                    pool = bysense[row["synset"]]
                else:
                    pool = bypos[row["pos"]]
                b = rng.choice(pool)
                other = occurrences[b]
                if row["sentence"] == other["sentence"]:
                    continue
                if cell in ("SYN", "CL") and other["lemma"] == word:
                    continue
                if cell == "CL" and other["synset"] == row["synset"]:
                    continue
                unique.add((a, b))
                if len(unique) >= pairs_per_cell:
                    break
            for a, b in sorted(unique):
                pairs.append({
                    "target": word, "cell": cell, "a": a, "b": b,
                    "oracle_fit": occurrences[a]["lemma"] in fit and occurrences[b]["lemma"] in fit,
                    "held": occurrences[a]["lemma"] not in fit and occurrences[b]["lemma"] not in fit,
                })
                used.update([a, b])
                cell_counts[cell] += 1
    mapping = {}
    for i in sorted(used):
        row = occurrences[i]
        index = bank.words(sentences[row["sentence"]], row["word"], "semcor")
        bank.rows[index].update({k: row[k] for k in ("lemma", "synset", "pos")})
        mapping[i] = index
    for pair in pairs:
        for side in ("a", "b"):
            row = occurrences[pair[side]]
            pair[side + "_lemma"] = row["lemma"]
            pair[side + "_synset"] = row["synset"]
            pair[side] = mapping[pair[side]]
    oracle_counts = strict_oracle_pairs(pairs, bank.rows)
    sense_pool = defaultdict(list)
    for i in sorted(used):
        sense_pool[occurrences[i]["synset"]].append(mapping[i])
    return pairs, fit, dict(sense_pool), {
        "eligible_polysemous_lemmas": len(words), "all_occurrences": len(occurrences),
        "pairs_by_cell": dict(cell_counts), "used_occurrences": len(mapping),
        "source_sentences": len(sentences), **oracle_counts,
    }


def coarse_data(bank, assets, pairs_per_cell, rng, sense_pool):
    assets = Path(assets)
    rows, maps, mappings = [], {}, {}
    source = assets / "data/CoarseWSD-20"
    for line in (assets / "data/wn_mappings.tsv").read_text().splitlines()[1:]:
        fields = line.split("\t")
        mappings[(fields[0], fields[1])] = fields[3]
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        names = json.loads((folder / "classes_map.txt").read_text())
        maps[folder.name] = names
        for split in ("train", "test"):
            data = (folder / f"{split}.data.txt").read_text().splitlines()
            labels = (folder / f"{split}.gold.txt").read_text().splitlines()
            assert len(data) == len(labels)
            for i, (line, label) in enumerate(zip(data, labels)):
                position, text = line.split("\t", 1)
                words = text.split()
                index = bank.words(words, int(position), "coarsewsd")
                rows.append({
                    "bank": index, "word": folder.name, "label": int(label),
                    "source_split": split, "source_row": i,
                    "synset": mappings.get((folder.name, names[label]), "UNK"),
                })
    modern_pairs = []
    for word in maps:
        items = [r for r in rows if r["word"] == word and r["synset"] != "UNK" and sense_pool.get(r["synset"])]
        others = [r for r in rows if r["word"] != word and r["synset"] != "UNK"]
        if len({r["label"] for r in items}) < 2:
            continue
        for cell in ("SL", "PS", "SYN", "CL"):
            seen = set()
            for _ in range(pairs_per_cell * 40):
                a = rng.choice(items)
                if cell in ("SL", "PS"):
                    b = rng.choice(items)
                    if (a["label"] == b["label"]) != (cell == "SL"):
                        continue
                    bi = b["bank"]
                elif cell == "SYN":
                    pool = [b for b in sense_pool.get(a["synset"], []) if bank.rows[b].get("lemma") != word]
                    if not pool:
                        continue
                    bi = rng.choice(pool)
                else:
                    b = rng.choice(others)
                    if a["synset"] != "UNK" and b["synset"] == a["synset"]:
                        continue
                    bi = b["bank"]
                if tuple(bank.rows[a["bank"]]["ids"]) == tuple(bank.rows[bi]["ids"]):
                    continue
                seen.add((a["bank"], bi))
                if len(seen) >= pairs_per_cell:
                    break
            modern_pairs.extend({"target": word, "cell": cell, "a": a, "b": b, "held": False, "oracle_fit": False} for a, b in sorted(seen))
    return rows, modern_pairs, {
        "words": len(maps), "instances": len(rows),
        "splits": dict(Counter(r["source_split"] for r in rows)),
        "wordnet_mapped_instances": sum(r["synset"] != "UNK" for r in rows),
    }


def swords_data(bank, tokenizer, assets, fit=()):
    assets = Path(assets)
    rows, counts = [], Counter()
    for split in ("dev", "test"):
        with gzip.open(assets / f"swords-v1.1_{split}.json.gz", "rt") as stream:
            data = json.load(stream)
        counts[split + "_all_targets"] = len(data["targets"])
        targets = {}
        for tid, target in data["targets"].items():
            ids = tokenizer(target["target"], add_special_tokens=False)["input_ids"]
            if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
                continue
            text = data["contexts"][target["context_id"]]["context"]
            base = bank.text(text, target["offset"], target["offset"] + len(target["target"]), "swords")
            if len(bank.rows[base]["pieces"]) == 1:
                targets[tid] = base
        for sid, sub in data["substitutes"].items():
            if sub["target_id"] not in targets:
                continue
            ids = tokenizer(sub["substitute"], add_special_tokens=False)["input_ids"]
            if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
                continue
            labels = data["substitute_labels"][sid]
            score = labels.count("TRUE") / len(labels)
            base = targets[sub["target_id"]]
            generated = bank.replace(base, ids[0], sub["substitute"])
            rows.append({
                "original": base, "generated": generated, "target": split + "/" + sub["target_id"],
                "score": score, "binary": 1 if score > 0.5 else 0 if score == 0 else -1, "split": split,
                "held": bank.rows[base]["surface"].lower() not in fit and sub["substitute"].lower() not in fit,
            })
            counts[split + "_scored_candidates"] += 1
    counts["binary_candidates"] = sum(r["binary"] >= 0 for r in rows)
    counts["targets_kept"] = len({r["target"] for r in rows})
    return rows, dict(counts)


def scws_data(bank, assets):
    assets = Path(assets)
    rows = []
    for line in (assets / "SCWS_ratings.txt").read_text().splitlines():
        fields = line.split("\t")
        pair = {
            "source": int(fields[0]), "word1": fields[1], "word2": fields[3],
            "rating": float(fields[7]), "same_word": fields[1].lower() == fields[3].lower(),
        }
        for side, field in ((1, 5), (2, 6)):
            text = fields[field]
            match = re.search(r"<b>\s*(.*?)\s*</b>", text)
            assert match, text
            before = re.sub(r"<[^>]+>", "", text[:match.start()])
            word = match.group(1).strip()
            after = re.sub(r"<[^>]+>", "", text[match.end():])
            pair["a" if side == 1 else "b"] = bank.text(before + word + after, len(before), len(before) + len(word), "scws")
        pair["single_piece"] = all(len(bank.rows[pair[k]]["pieces"]) == 1 for k in ("a", "b"))
        rows.append(pair)
    return rows, {
        "pairs": len(rows),
        "same_word": sum(r["same_word"] for r in rows),
        "single_piece_pairs": sum(r["single_piece"] for r in rows),
    }


def ner_parquet(bank, repo, split, name, *, local_files_only=True):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    prefix = "conll2003" if name.startswith("conll") else "wnut_17"
    path = hf_hub_download(repo, f"{prefix}/{split}/0000.parquet", repo_type="dataset",
                           revision="refs/convert/parquet", local_files_only=local_files_only)
    table = pq.read_table(path)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["ner_tags"]["feature"]["names"]
    mapping = {"person": "PER", "location": "LOC", "corporation": "ORG", "group": "ORG",
               "creative-work": "MISC", "product": "MISC"}
    rows, sentences = [], []
    for sid, item in enumerate(table.to_pylist()):
        tags = []
        for label in item["ner_tags"]:
            tag = labels[label]
            if tag != "O" and name == "wnut":
                p, typ = tag.split("-", 1)
                tag = p + "-" + mapping[typ]
            tags.append(tag)
        encoded = bank.t(item["tokens"], is_split_into_words=True)
        sentences.append(tuple(encoded["input_ids"]))
        for positions, label in bio_targets(item["tokens"], tags):
            index = bank.words(item["tokens"], positions, name)
            if index is not None:
                rows.append({"bank": index, "label": TYPES.index(label), "source_sentence": sid, "words": positions})
    return rows, sentences, {
        "sentences": len(sentences), "focal_examples": len(rows),
        "labels": dict(Counter(TYPES[r["label"]] for r in rows)), "source": path,
    }


def ner_external(bank, path, name):
    words, tags, rows, sid = [], [], [], 0

    def flush():
        nonlocal sid
        if not words:
            return
        for focal, label in bio_targets(words, tags, annotated_only=True):
            index = bank.words(words, focal, name)
            if index is not None:
                rows.append({"bank": index, "label": TYPES.index(label), "source_sentence": sid, "words": focal})
        sid += 1
        words.clear()
        tags.clear()

    for line in Path(path).read_text().splitlines() + [""]:
        if not line.strip():
            flush()
            continue
        parts = line.split()
        tag = parts[-1]
        for source, target in (("PERSON", "PER"), ("LOCATION", "LOC"), ("ORGANIZATION", "ORG")):
            tag = tag.replace(source, target)
        words.append(parts[0])
        tags.append(tag)
    return rows, {
        "sentences": sid, "focal_examples": len(rows),
        "labels": dict(Counter(TYPES[r["label"]] for r in rows)), "source": str(path),
    }


# ---------------------------------------------------------------------------
# Frozen sentence banks & metadata alignment (NER / UD multi-split pipelines)
# ---------------------------------------------------------------------------

def collate_frozen(rows):
    lengths = torch.tensor([len(row["ids"]) for row in rows])
    ids = pad_sequence([row["ids"] for row in rows], batch_first=True, padding_value=0)
    counts = torch.tensor([len(row["focals"]) for row in rows])
    batch = {
        "ids": ids, "lengths": lengths,
        "attention": torch.arange(ids.shape[1])[None] < lengths[:, None],
        "word_ids": pad_sequence([row["word_ids"] for row in rows], batch_first=True, padding_value=-1),
        "owner": torch.arange(len(rows)).repeat_interleave(counts),
        "focal": torch.cat([row["focals"] for row in rows]),
        "sentence": torch.tensor([row["sentence"] for row in rows]).repeat_interleave(counts),
        "gold": {task: torch.cat([row["gold"][task] for row in rows]) for task in rows[0]["gold"]},
    }
    if "hidden" in rows[0]:
        batch["hidden"] = pad_sequence([row["hidden"] for row in rows], batch_first=True)
        batch["word_counts"] = torch.tensor([len(row["hidden"]) for row in rows])
    if "group" in rows[0]:
        batch["group"] = torch.cat([row["group"] for row in rows])
    return batch


def frozen_loader(rows, cfg, train=False):
    workers = cfg.runtime.workers
    options = {
        "collate_fn": collate_frozen, "num_workers": workers,
        "persistent_workers": workers > 0, "pin_memory": str(cfg.runtime.device).startswith("cuda"),
    }
    if train and cfg.train.bucket:
        sampler = BucketBatches([len(row["ids"]) for row in rows], cfg.train.batch_size, cfg.train.shuffle, cfg.seed)
        return DataLoader(rows, batch_sampler=sampler, **options)
    return DataLoader(
        rows, batch_size=cfg.train.batch_size if train else cfg.runtime.batch_size,
        shuffle=train and cfg.train.shuffle, **options,
    )


def frozen_ud_rows(cfg, tokenizer, labels):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    source = cfg.certification.source
    discourse = source == "ud_discourse"
    if discourse:
        sources = [("train", "en_gum", "train"), ("validation", "en_gum", "dev"), ("id", "en_gum", "test")]
    else:
        sources = [(name, source, split) for name, split in (("train", "train"), ("validation", "dev"), ("id", "test"))]
        if cfg.certification.get("include_ood", True):
            sources.append(("ood", cfg.certification.target, "test"))
    lookup = {task: {name: i for i, name in enumerate(names)} for task, names in labels.items()}
    columns = ["tokens", "sent_id", "misc"] if discourse else ["tokens", "sent_id", *lookup]
    held_out = cfg.certification.discourse_ood_genre
    for name, treebank, split in sources:
        path = hf_hub_download(UD_REPO, f"parquet/{treebank}/{split}.parquet",
                               repo_type="dataset", revision=cfg.certification.get("dataset_revision"))
        raw = pq.read_table(path, columns=columns).to_pylist()
        tokenized = tokenizer([row["tokens"] for row in raw], is_split_into_words=True,
                              add_special_tokens=True, truncation=True, max_length=cfg.encoder.max_length)
        for index, row in enumerate(raw):
            domain, subset = treebank, name
            if discourse:
                held = row["sent_id"].split("_")[1] == held_out
                if held and name != "id":
                    continue
                domain = f"en_gum/{held_out}" if held else "en_gum/train-genres"
                subset = "ood" if held else name
                row["discourse"] = _gum_discourse_labels(row)
            ids = tokenized["input_ids"][index]
            words = tokenized.word_ids(index)
            retained = list(dict.fromkeys(word for word in words if word is not None))
            slots = {word: slot for slot, word in enumerate(retained)}
            word_ids = [slots.get(word, -1) for word in words]
            gold = {}
            for task, mapping in lookup.items():
                names = [row[task][word] for word in retained]
                if task == "deprel":
                    names = [label.split(":")[0] if label else label for label in names]
                gold[task] = [mapping.get(label, -100) for label in names]
            yield subset, domain, row["sent_id"], row["sent_id"].rsplit("-", 1)[0], ids, word_ids, gold


def frozen_native_rows(cfg, task, domain):
    source = cfg.certification.source
    local = dataset_config(cfg, domain)
    local.encoder.special_tokens = True
    data, _ = prepare_data(local)
    splits = {"train": "train", "validation": "validation", "id": "test"} if domain == source else {f"ood_{domain}": "test"}
    for subset, split in splits.items():
        for index, row in enumerate(data[split]):
            key = f"{domain}/{split}/{index}"
            yield subset, domain, key, key, row["ids"], row["word_ids"], {task: row["labels"]}


def prepare_frozen_bank(cfg, output):
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder.name, use_fast=True)
    source = cfg.certification.source
    tasks = tuple(cfg.certification.tasks) if cfg.certification.tasks is not None else (
        ("ner",) if source in NER else {"en_ewt": ("upos", "deprel"), "ud_discourse": ("discourse",), "conll2000": ("chunk",)}[source]
    )
    ud_labels = {
        "upos": LABELS["ud_upos"],
        "deprel": sorted({label.split(":")[0] for label in LABELS["ud_deprel"]}),
        "discourse": LABELS["ud_discourse"],
    }
    grouped_by_document = source in ("en_ewt", "ud_discourse")
    if grouped_by_document:
        labels = {task: ud_labels[task] for task in tasks}
        examples = frozen_ud_rows(cfg, tokenizer, labels)
    else:
        labels = {tasks[0]: LABELS[source]}
        examples = frozen_native_rows(cfg, tasks[0], source)
    sets, domains = {}, {}
    for sentence, (subset, domain, source_id, document, ids, word_ids, gold) in enumerate(examples):
        count = len(gold[tasks[0]])
        if not count:
            continue
        targets = {task: torch.tensor(values) for task, values in gold.items()}
        sets.setdefault(subset, []).append({
            "ids": torch.tensor(ids), "word_ids": torch.tensor(word_ids),
            "focals": torch.arange(count), "gold": targets,
            "sentence": sentence, "source_id": source_id, "document": document,
        })
        domains[subset] = domain
    train = sets["train"]
    cap = cfg.certification.train_sentence_cap
    if cap is not None and cap < len(train):
        indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg.seed))[:cap]
        sets["train"] = [train[i] for i in indices.sort().values.tolist()]
    special = {"mask": tokenizer.mask_token_id, "excluded": tokenizer.all_special_ids}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "sets": sets, "labels": labels, "special": special, "domains": domains,
        "group_unit": "document" if grouped_by_document else "sentence",
    }, output / "sentences.pt")
    return {"train_sentences": len(sets["train"])}


def readout_data(rows, features, task):
    y = torch.cat([row["gold"][task] for row in rows])
    sentence = torch.repeat_interleave(
        torch.tensor([row["sentence"] for row in rows]),
        torch.tensor([len(row["focals"]) for row in rows]),
    )
    labeled = y >= 0
    return {"features": features[labeled, None], "y": y[labeled], "sentence": sentence[labeled]}


def full_readout_data(source_run, anchors):
    """Original full-train and raw native-dev views over existing frozen features."""
    source_run = Path(source_run)
    full = load_pt(source_run / "scorer/full_features.pt")
    bank = load_pt(source_run / "prepare/sentences.pt")
    lengths = anchors["word_offsets"][1:] - anchors["word_offsets"][:-1]
    raw = {"features": full["train"][:, None], "y": anchors["gold"], "sentence": anchors["sentence"].repeat_interleave(lengths)}
    validation = readout_data(bank["sets"]["validation"], full["validation"], "ner")
    return raw, validation, len(anchors["labels"])


def cached_originals(source_run, originals_dir):
    """Load an explicitly saved fit subset and its frozen features, in bank order."""
    source_run, originals_dir = Path(source_run), Path(originals_dir)
    bank = load_pt(source_run / "prepare/sentences.pt")
    chosen = set(load_json(originals_dir / "subset.json")["source_ids"])
    rows = [r for r in bank["sets"]["train"] if r["source_id"] in chosen]
    raw = load_pt(originals_dir / "raw.pt")
    lengths = [len(r["focals"]) for r in rows]
    return bank, [{**r, "hidden": x} for r, x in zip(rows, raw["features"][:, 0].split(lengths))]


def collect_metadata(cfg, cache, *, return_rows=False, training_forms=None, originals_dir=None):
    """Align raw Few-NERD and OOD test word strings to a cached evaluation feature bundle."""
    import pyarrow.parquet as pq
    forms = training_forms
    if forms is None:
        original = Path(originals_dir) if originals_dir is not None else absolute(cfg.matched.originals_run) / "prepare"
        sentences = read_csv(original / "sentences.csv")
        native = pq.read_table(fewnerd_parquet("train"), columns=["tokens"]).to_pylist()
        forms = []
        for row in sentences:
            forms.extend(native[int(row["source_id"].split("/")[-1])]["tokens"][:int(row["words"])])
    tests, token_rows = {}, {"id": []}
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
    sources = []
    for split, item in cache["sets"].items():
        if split == "id":
            continue
        target = item["target"]
        local = dataset_config(cfg, target)
        local.encoder.special_tokens = True
        path = token_path(local)
        data = load_from_disk(path)
        rows = [r for r in data["test"] if r["labels"]]
        split_words = [w for r in rows for w in r["words"]]
        split_gold = torch.tensor([y for r in rows for y in r["labels"]])
        if not torch.equal(split_gold, item["data"]["y"]):
            raise ValueError(f"{target}: cached word metadata/gold mismatch")
        tests[split] = split_words
        sources.append({"target": target, "metadata_source": str(path), "word_metadata": "reused token cache"})
        if return_rows:
            token_rows[split] = rows
    return (forms, tests, sources, token_rows) if return_rows else (forms, tests, sources)
