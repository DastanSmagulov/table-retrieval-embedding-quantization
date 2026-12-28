import json
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from common import DATA, read_jsonl

MODEL = "intfloat/e5-base-v2"
BATCH = 16


def main():
    corpus = read_jsonl(DATA / "corpus.jsonl")
    queries = read_jsonl(DATA / "queries.jsonl")
    model = SentenceTransformer(MODEL, device="cpu")
    model.max_seq_length = 512

    start = time.time()
    emb_corpus = model.encode(
        ["passage: " + t["text"] for t in corpus],
        batch_size=BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    corpus_seconds = time.time() - start

    start = time.time()
    emb_queries = model.encode(
        ["query: " + q["text"] for q in queries],
        batch_size=BATCH * 2,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    query_seconds = time.time() - start

    np.save(DATA / "emb_corpus.npy", emb_corpus)
    np.save(DATA / "emb_queries.npy", emb_queries)
    with open(DATA / "embed_log.json", "w") as f:
        json.dump({
            "model": MODEL,
            "dim": int(emb_corpus.shape[1]),
            "corpus": int(emb_corpus.shape[0]),
            "queries": int(emb_queries.shape[0]),
            "corpus_encode_seconds": corpus_seconds,
            "query_encode_seconds": query_seconds,
        }, f, indent=2)
    print(emb_corpus.shape, emb_queries.shape, f"{corpus_seconds:.0f}s corpus, {query_seconds:.0f}s queries")


if __name__ == "__main__":
    main()
