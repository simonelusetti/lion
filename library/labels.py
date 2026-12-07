"""Standard sequence-labelling inventories, BIO conversion, and shared NER mappings."""

NER = ("fewnerd", "wikiann", "conll2003", "wnut")
SHARED = ["O", "PER", "ORG", "LOC"]
TYPES = ["O", "PER", "LOC", "ORG", "MISC"]

LABELS = {
    "conll2000": [
        "O", "B-ADJP", "I-ADJP", "B-ADVP", "I-ADVP", "B-CONJP", "I-CONJP", "B-INTJ",
        "I-INTJ", "B-LST", "I-LST", "B-NP", "I-NP", "B-PP", "I-PP", "B-PRT", "I-PRT",
        "B-SBAR", "I-SBAR", "B-UCP", "I-UCP", "B-VP", "I-VP",
    ],
    "ud_upos": [
        "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON",
        "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
    ],
    "ud_deprel": [
        "acl", "acl:relcl", "advcl", "advcl:relcl", "advmod", "amod", "appos", "aux",
        "aux:pass", "case", "cc", "cc:preconj", "ccomp", "compound", "compound:prt", "conj",
        "cop", "csubj", "csubj:outer", "csubj:pass", "dep", "det", "det:predet", "discourse",
        "dislocated", "expl", "fixed", "flat", "goeswith", "iobj", "list", "mark", "nmod",
        "nmod:desc", "nmod:poss", "nmod:unmarked", "nsubj", "nsubj:outer", "nsubj:pass",
        "nummod", "obj", "obl", "obl:agent", "obl:unmarked", "orphan", "parataxis", "punct",
        "reparandum", "root", "vocative", "xcomp",
    ],
    "ud_discourse": [
        "ROOT", "adversative-antithesis", "adversative-concession",
        "adversative-contrast_m", "attribution-negative", "attribution-positive",
        "causal-cause", "causal-result", "context-background", "context-circumstance",
        "contingency-condition", "elaboration-additional", "elaboration-attribute",
        "evaluation-comment", "explanation-evidence", "explanation-justify",
        "explanation-motivation", "joint-disjunction_m", "joint-list_m", "joint-other_m",
        "joint-sequence_m", "mode-manner", "mode-means", "organization-heading",
        "organization-phatic", "organization-preparation", "purpose-attribute",
        "purpose-goal", "restatement-partial", "restatement-repetition_m", "same-unit_m",
        "topic-question", "topic-solutionhood",
    ],
    "conll2003": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"],
    "wikiann": ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
    "wnut": [
        "O", "B-corporation", "I-corporation", "B-creative-work", "I-creative-work", "B-group",
        "I-group", "B-location", "I-location", "B-person", "I-person", "B-product", "I-product",
    ],
    "fewnerd": ["O", "art", "building", "event", "location", "organization", "other", "person", "product"],
}


def bio(tags):
    previous = "O"
    output = []
    for tag in tags:
        output.append("O" if tag == "O" else ("I-" if tag == previous else "B-") + tag)
        previous = tag
    return output


def shared_label(name):
    bare = name[2:] if name.startswith(("B-", "I-")) else name
    return {
        "person": "PER", "organization": "ORG", "location": "LOC", "building": "LOC",
        "corporation": "ORG", "group": "ORG", "PER": "PER", "ORG": "ORG", "LOC": "LOC",
    }.get(bare, "O")


def bio_targets(words, tags, annotated_only=False):
    """Extract gold entity spans (and optionally individual O words) from BIO tags."""
    result = []
    i = 0
    while i < len(words):
        tag = tags[i]
        if tag in ("O", "_", "?", "-100"):
            if not annotated_only and tag == "O":
                result.append(([i], "O"))
            i += 1
            continue
        typ = tag.split("-")[-1]
        j = i + 1
        while j < len(tags) and tags[j] == "I-" + typ:
            j += 1
        if typ in TYPES:
            result.append((list(range(i, j)), typ))
        i = j
    return result
