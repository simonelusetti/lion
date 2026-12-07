"""Eight sequence labelling datasets (native splits) and pinned Few-NERD parquet access."""
from datasets import Dataset, DatasetDict, load_dataset

FEWNERD_REPO = "DFKI-SLT/few-nerd"
FEWNERD_REV = "205f3e9c9f3577ea2561d43f2f62dc249ab92d5b"
WNUT_REPO = "leondz/wnut_17"
UD_REPO = "universal-dependencies/universal_dependencies"


def fewnerd_parquet(split, *, local_files_only=True):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        FEWNERD_REPO, f"supervised/{split}-00000-of-00001.parquet",
        revision=FEWNERD_REV, repo_type="dataset", local_files_only=local_files_only,
    )


def build_conll2003() -> DatasetDict:
    from huggingface_hub import hf_hub_download
    files = {
        split: hf_hub_download(
            "eriktks/conll2003", f"conll2003/{split}/0000.parquet",
            repo_type="dataset", revision="refs/convert/parquet",
        )
        for split in ("train", "validation", "test")
    }
    return (
        load_dataset("parquet", data_files=files)
        .rename_column("ner_tags", "labels")
        .remove_columns(["id", "pos_tags", "chunk_tags"])
    )


def build_wikiann() -> DatasetDict:
    return (
        load_dataset("unimelb-nlp/wikiann", "en")
        .rename_column("ner_tags", "labels")
        .remove_columns(["spans", "langs"])
    )


def build_fewnerd() -> DatasetDict:
    dataset = load_dataset(FEWNERD_REPO, "supervised")
    dataset = dataset.remove_columns(
        [name for name in dataset["train"].column_names if name not in {"tokens", "ner_tags"}]
    )
    return dataset.rename_column("ner_tags", "labels")


def build_wnut() -> DatasetDict:
    from huggingface_hub import hf_hub_download
    files = {
        split: hf_hub_download(
            WNUT_REPO, f"wnut_17/{split}/0000.parquet",
            repo_type="dataset", revision="refs/convert/parquet",
        )
        for split in ("train", "validation", "test")
    }
    dataset = load_dataset("parquet", data_files=files).rename_column("ner_tags", "labels")
    return dataset.remove_columns(
        [name for name in dataset["train"].column_names if name not in ("tokens", "labels")]
    )


def build_conll2000() -> DatasetDict:
    import nltk
    from nltk.corpus import conll2000
    try:
        conll2000.fileids()
    except LookupError:
        nltk.download("conll2000")

    def split(file_id: str) -> Dataset:
        return Dataset.from_list([
            {"tokens": [word for word, _, _ in sentence], "labels": [tag for _, _, tag in sentence]}
            for sentence in conll2000.iob_sents(file_id)
        ])

    return DatasetDict({"train": split("train.txt"), "test": split("test.txt")})


def _ud_split(treebank: str) -> DatasetDict:
    from huggingface_hub import hf_hub_download
    files = {
        split: hf_hub_download(UD_REPO, f"parquet/{treebank}/{split}.parquet", repo_type="dataset")
        for split in ("train", "dev", "test")
    }
    return load_dataset("parquet", data_files=files)


def _ud_with_labels(column: str) -> DatasetDict:
    raw = _ud_split("en_ewt")
    mapped = raw.map(
        lambda row: {"tokens": row["tokens"], "labels": row[column]},
        remove_columns=raw["train"].column_names, desc=f"Extracting UD {column}",
    )
    return DatasetDict({"validation" if name == "dev" else name: split for name, split in mapped.items()})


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
    mapped = raw.map(
        lambda row: {"tokens": row["tokens"], "labels": _gum_discourse_labels(row)},
        remove_columns=raw["train"].column_names, desc="Extracting GUM discourse relations",
    )
    return DatasetDict({"validation" if name == "dev" else name: split for name, split in mapped.items()})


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
