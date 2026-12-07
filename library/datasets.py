"""Dataset builders (HF/NLTK sequence labelling) and lexical/entity benchmark parsers."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from datasets import Dataset, DatasetDict, load_dataset

from .io import DATA
from .labels import TYPES, bio_targets

FEWNERD_REPO = "DFKI-SLT/few-nerd"
FEWNERD_REV = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b"
WNUT_REPO = "leondz/wnut_17"
UD_REPO = "universal-dependencies/universal_dependencies"


# ---------------------------------------------------------------------------
# Sequence-labelling corpora (native splits)
# ---------------------------------------------------------------------------

def fewnerd_parquet(split, *, local_files_only=True):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        FEWNERD_REPO, f"supervised/{split}-00000-of-00001.parquet",
        revision=FEWNERD_REV, repo_type="dataset", local_files_only=local_files_only,
    )


def _parquet_ner(repo, prefix, splits=("train", "validation", "test")):
    from huggingface_hub import hf_hub_download
    files = {
        s: hf_hub_download(repo, f"{prefix}/{s}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
        for s in splits
    }
    ds = load_dataset("parquet", data_files=files).rename_column("ner_tags", "labels")
    return ds.remove_columns([c for c in ds["train"].column_names if c not in ("tokens", "labels")])


def build_conll2003() -> DatasetDict:
    return _parquet_ner("eriktks/conll2003", "conll2003")


def build_wnut() -> DatasetDict:
    return _parquet_ner(WNUT_REPO, "wnut_17")


def build_wikiann() -> DatasetDict:
    return load_dataset("unimelb-nlp/wikiann", "en").rename_column("ner_tags", "labels").remove_columns(["spans", "langs"])


def build_fewnerd() -> DatasetDict:
    ds = load_dataset(FEWNERD_REPO, "supervised")
    return ds.remove_columns([c for c in ds["train"].column_names if c not in ("tokens", "ner_tags")]).rename_column("ner_tags", "labels")


def build_conll2000() -> DatasetDict:
    import nltk
    from nltk.corpus import conll2000
    try:
        conll2000.fileids()
    except LookupError:
        nltk.download("conll2000")

    def split(file_id: str) -> Dataset:
        return Dataset.from_list([
            {"tokens": [w for w, _, _ in s], "labels": [t for _, _, t in s]}
            for s in conll2000.iob_sents(file_id)
        ])
    return DatasetDict({"train": split("train.txt"), "test": split("test.txt")})


def _ud_split(treebank: str) -> DatasetDict:
    from huggingface_hub import hf_hub_download
    files = {s: hf_hub_download(UD_REPO, f"parquet/{treebank}/{s}.parquet", repo_type="dataset") for s in ("train", "dev", "test")}
    return load_dataset("parquet", data_files=files)


def _ud_with_labels(column: str) -> DatasetDict:
    raw = _ud_split("en_ewt")
    mapped = raw.map(lambda r: {"tokens": r["tokens"], "labels": r[column]}, remove_columns=raw["train"].column_names)
    return DatasetDict({"validation" if k == "dev" else k: v for k, v in mapped.items()})


def build_ud_upos() -> DatasetDict:
    return _ud_with_labels("upos")


def build_ud_deprel() -> DatasetDict:
    return _ud_with_labels("deprel")


def _gum_discourse_labels(example: dict) -> list[str]:
    labels, current = [], None
    for misc in example["misc"]:
        if misc and "Discourse=" in misc:
            current = misc.split("Discourse=")[1].split("|")[0].split(":")[0]
        labels.append(current)
    return labels


def build_ud_discourse() -> DatasetDict:
    raw = _ud_split("en_gum")
    mapped = raw.map(lambda r: {"tokens": r["tokens"], "labels": _gum_discourse_labels(r)}, remove_columns=raw["train"].column_names)
    return DatasetDict({"validation" if k == "dev" else k: v for k, v in mapped.items()})


BUILDERS = {
    "conll2000": build_conll2000,
    "ud_upos": build_ud_upos,
    "ud_deprel": build_ud_deprel,
    "ud_discourse": build_ud_discourse,
    "conll2003": build_conll2003,
    "wikiann": build_wikiann,
    "wnut": build_wnut,
    "fewnerd": build_fewnerd,
}


# ---------------------------------------------------------------------------
# Lexical-semantics & entity-typing benchmark parsers (into TokenBank)
# ---------------------------------------------------------------------------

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
                pool = (
                    senses[row["synset"]] if cell == "SL" else
                    [i for s, ids in senses.items() if s != row["synset"] for i in ids] if cell == "PS" else
                    bysense[row["synset"]] if cell == "SYN" else bypos[row["pos"]]
                )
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
                used.update((a, b))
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
            pair[side + "_lemma"], pair[side + "_synset"] = row["lemma"], row["synset"]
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
                index = bank.words(text.split(), int(position), "coarsewsd")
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
                    if b["synset"] == a["synset"]:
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
        "pairs": len(rows), "same_word": sum(r["same_word"] for r in rows),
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
        tags = [
            tag if tag == "O" or name != "wnut" else tag.split("-", 1)[0] + "-" + mapping[tag.split("-", 1)[1]]
            for label in item["ner_tags"] for tag in (labels[label],)
        ]
        sentences.append(tuple(bank.t(item["tokens"], is_split_into_words=True)["input_ids"]))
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
