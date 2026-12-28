import json

import faiss
import numpy as np
import pandas as pd
from sentence_transformers.quantization import quantize_embeddings

from common import DATA, RESULTS, TOP_K, metrics, rank_of_relevant, read_jsonl

MULTIPLIERS = [1, 2, 4, 8, 16, 32]


def binary_search(corpus_codes, query_codes, k):
    index = faiss.IndexBinaryFlat(corpus_codes.shape[1] * 8)
    index.add(corpus_codes)
    _, ids = index.search(query_codes, k)
    return ids


def rescore(emb_queries, corpus_codes, ids, k):
    docs = np.unpackbits(corpus_codes[ids], axis=-1).astype(np.float32)
    scores = np.einsum("ij,ikj->ik", emb_queries, docs)
    order = np.argsort(-scores, axis=1)[:, :k]
    return ids[np.arange(len(ids))[:, None], order]


def sweep(variant, emb_corpus, emb_queries, corpus_ids, queries, multipliers):
    corpus_codes = quantize_embeddings(emb_corpus, precision="ubinary")
    query_codes = quantize_embeddings(emb_queries, precision="ubinary")
    rows = []
    for multiplier in multipliers:
        ids = binary_search(corpus_codes, query_codes, TOP_K * multiplier)
        if multiplier > 1:
            ids = rescore(emb_queries, corpus_codes, ids, TOP_K)
        row = {"variant": variant, "rescore_multiplier": multiplier}
        row.update(metrics(rank_of_relevant(ids, corpus_ids, queries)))
        rows.append(row)
    return rows


def sign_balance(emb_corpus):
    positive_share = (emb_corpus > 0).mean(axis=0)
    return {
        "dims_total": int(emb_corpus.shape[1]),
        "dims_over_90pct_same_sign": int(np.sum((positive_share > 0.9) | (positive_share < 0.1))),
        "dims_over_99pct_same_sign": int(np.sum((positive_share > 0.99) | (positive_share < 0.01))),
        "mean_abs_deviation_from_half": float(np.mean(np.abs(positive_share - 0.5))),
        "mean_vector_norm": float(np.linalg.norm(emb_corpus.mean(axis=0))),
        "mean_pairwise_cosine_sample": float(np.mean(emb_corpus[:2000] @ emb_corpus[2000:4000].T)),
    }


def main():
    corpus_ids = [t["_id"] for t in read_jsonl(DATA / "corpus.jsonl")]
    queries = read_jsonl(DATA / "queries.jsonl")
    emb_corpus = np.load(DATA / "emb_corpus.npy")
    emb_queries = np.load(DATA / "emb_queries.npy")
    mean = emb_corpus.mean(axis=0, keepdims=True)

    rows = sweep("binary", emb_corpus, emb_queries, corpus_ids, queries, MULTIPLIERS)
    rows += sweep("binary_centered", emb_corpus - mean, emb_queries - mean, corpus_ids, queries, [1, 4])
    extra = pd.DataFrame(rows)
    extra.to_csv(RESULTS / "extra_binary.csv", index=False)

    balance = sign_balance(emb_corpus)
    with open(RESULTS / "sign_balance.json", "w") as f:
        json.dump(balance, f, indent=2)
    print(json.dumps(balance, indent=2))
    print(extra.round(4).to_markdown(index=False))


if __name__ == "__main__":
    main()
