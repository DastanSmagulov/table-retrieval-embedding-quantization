import json
import re

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from common import DATA

REPO = "ibm-research/FeTaQARetrieval"
MODEL = "intfloat/e5-base-v2"
MAX_TOKENS = 512

NUMERIC = re.compile(r"^[\s$€£%+\-±~]*\d[\d,.\s]*%?\s*$")
EMPTY = {"", "-", "—", "–", "n-a", "N/A", "n/a", "None"}


def load_jsonl(name):
    path = hf_hub_download(REPO, name, repo_type="dataset")
    with open(path) as f:
        return [json.loads(line) for line in f]


def numeric_fraction(markdown):
    rows = [line for line in markdown.split("\n") if line.startswith("|")]
    cells = []
    for row in rows[2:]:
        cells += [c.strip() for c in row.strip().strip("|").split("|")]
    cells = [c for c in cells if c not in EMPTY]
    if not cells:
        return 0.0
    return sum(bool(NUMERIC.match(c)) for c in cells) / len(cells)


def content_type(fraction):
    if fraction < 0.25:
        return "text"
    if fraction < 0.75:
        return "mixed"
    return "numeric"


def tercile_labels(values, names):
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    return [names[0] if v <= q1 else names[1] if v <= q2 else names[2] for v in values], (q1, q2)


def main():
    DATA.mkdir(exist_ok=True)
    corpus = load_jsonl("corpus_md.jsonl")
    queries = load_jsonl("test_queries.jsonl")
    qrels = load_jsonl("test_qrels.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    tokens = {}
    for table in corpus:
        tokens[table["_id"]] = len(tokenizer("passage: " + table["text"])["input_ids"])

    kept_corpus = [t for t in corpus if tokens[t["_id"]] <= MAX_TOKENS]
    kept_ids = {t["_id"] for t in kept_corpus}
    relevant = {r["qid"]: r["did"] for r in qrels}
    kept_queries = [q for q in queries if relevant[q["_id"]] in kept_ids]

    with open(DATA / "corpus.jsonl", "w") as f:
        for t in kept_corpus:
            f.write(json.dumps({"_id": t["_id"], "text": t["text"], "tokens": tokens[t["_id"]]}) + "\n")
    with open(DATA / "queries.jsonl", "w") as f:
        for q in kept_queries:
            f.write(json.dumps({"_id": q["_id"], "text": q["text"], "did": relevant[q["_id"]]}) + "\n")

    text_by_id = {t["_id"]: t["text"] for t in kept_corpus}
    rows = []
    for q in kept_queries:
        did = relevant[q["_id"]]
        rows.append({
            "qid": q["_id"],
            "did": did,
            "tokens": tokens[did],
            "numeric_fraction": numeric_fraction(text_by_id[did]),
        })
    strata = pd.DataFrame(rows)
    strata["length"], length_bounds = tercile_labels(strata["tokens"].values, ["small", "medium", "large"])
    strata["content"] = strata["numeric_fraction"].map(content_type)
    strata["numeric_tercile"], numeric_bounds = tercile_labels(
        strata["numeric_fraction"].values, ["low_numeric", "mid_numeric", "high_numeric"]
    )
    strata.to_csv(DATA / "strata.csv", index=False)

    summary = {
        "corpus_total": len(corpus),
        "corpus_kept": len(kept_corpus),
        "queries_total": len(queries),
        "queries_kept": len(kept_queries),
        "token_median_all": float(np.median(list(tokens.values()))),
        "length_tercile_bounds": [float(b) for b in length_bounds],
        "numeric_tercile_bounds": [float(b) for b in numeric_bounds],
        "content_counts": strata["content"].value_counts().to_dict(),
        "length_counts": strata["length"].value_counts().to_dict(),
    }
    with open(DATA / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
