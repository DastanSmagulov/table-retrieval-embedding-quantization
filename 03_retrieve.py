import json
import platform
import time

import faiss
import numpy as np
import pandas as pd
import sentence_transformers
from sentence_transformers.quantization import quantize_embeddings

from common import DATA, RESULTS, SEED, TOP_K, rank_of_relevant, read_jsonl

RESCORE_MULTIPLIER = 4
LATENCY_QUERIES = 300
LATENCY_RUNS = 3

CONFIGS = [
    ("float32", "float32", False),
    ("int8", "uint8", False),
    ("int8_rescore", "uint8", True),
    ("binary", "ubinary", False),
    ("binary_rescore", "ubinary", True),
    ("binary_centered", "cbinary", False),
    ("binary_centered_rescore", "cbinary", True),
]


class Store:
    def __init__(self, emb_corpus, precision):
        self.precision = precision
        self.dim = emb_corpus.shape[1]
        self.ranges = None
        self.mean = 0.0
        if precision == "float32":
            self.codes = emb_corpus
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(self.codes)
        elif precision == "uint8":
            self.ranges = np.vstack([emb_corpus.min(axis=0), emb_corpus.max(axis=0)])
            self.codes = quantize_embeddings(emb_corpus, precision="uint8", ranges=self.ranges)
            self.index = faiss.IndexScalarQuantizer(self.dim, faiss.ScalarQuantizer.QT_8bit_direct, faiss.METRIC_INNER_PRODUCT)
            self.index.add(self.codes.astype(np.float32))
        else:
            if precision == "cbinary":
                self.mean = emb_corpus.mean(axis=0, keepdims=True)
            self.codes = quantize_embeddings(emb_corpus - self.mean, precision="ubinary")
            self.index = faiss.IndexBinaryFlat(self.dim)
            self.index.add(self.codes)

    def quantize_queries(self, emb_queries):
        if self.precision == "float32":
            return emb_queries
        if self.precision == "uint8":
            return quantize_embeddings(emb_queries, precision="uint8", ranges=self.ranges).astype(np.float32)
        return quantize_embeddings(emb_queries - self.mean, precision="ubinary")

    def candidates(self, query_codes, k):
        if self.precision in ("ubinary", "cbinary"):
            distances, ids = self.index.search(query_codes, k)
            return -distances.astype(np.float32), ids
        return self.index.search(query_codes, k)

    def rescore(self, emb_queries, ids):
        docs = self.codes[ids]
        if self.precision in ("ubinary", "cbinary"):
            docs = np.unpackbits(docs, axis=-1)
        scores = np.einsum("ij,ikj->ik", emb_queries - self.mean, docs.astype(np.float32))
        order = np.argsort(-scores, axis=1)[:, :TOP_K]
        rows = np.arange(len(ids))[:, None]
        return scores[rows, order], ids[rows, order]

    def search(self, emb_queries, query_codes, rescore):
        if rescore:
            _, ids = self.candidates(query_codes, TOP_K * RESCORE_MULTIPLIER)
            return self.rescore(emb_queries, ids)
        return self.candidates(query_codes, TOP_K)

    def nbytes(self):
        return int(self.codes.nbytes)


def measure_latency(store, emb_queries, query_codes, rescore, rng):
    sample = rng.choice(len(emb_queries), size=min(LATENCY_QUERIES, len(emb_queries)), replace=False)
    for i in sample[:20]:
        store.search(emb_queries[i : i + 1], query_codes[i : i + 1], rescore)
    times = []
    for _ in range(LATENCY_RUNS):
        for i in sample:
            start = time.perf_counter()
            store.search(emb_queries[i : i + 1], query_codes[i : i + 1], rescore)
            times.append(time.perf_counter() - start)
    times = np.array(times) * 1000
    return float(np.median(times)), float(np.percentile(times, 95))


def main():
    corpus = read_jsonl(DATA / "corpus.jsonl")
    queries = read_jsonl(DATA / "queries.jsonl")
    corpus_ids = [t["_id"] for t in corpus]
    emb_corpus = np.load(DATA / "emb_corpus.npy")
    emb_queries = np.load(DATA / "emb_queries.npy")
    rng = np.random.default_rng(SEED)
    faiss.omp_set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)

    stores = {}
    all_ranks = {}
    efficiency = []
    for name, precision, rescore in CONFIGS:
        if precision not in stores:
            stores[precision] = Store(emb_corpus, precision)
        store = stores[precision]
        query_codes = store.quantize_queries(emb_queries)
        start = time.perf_counter()
        _, ids = store.search(emb_queries, query_codes, rescore)
        batch_ms = (time.perf_counter() - start) * 1000
        all_ranks[name] = dict(zip((q["_id"] for q in queries), rank_of_relevant(ids, corpus_ids, queries)))
        median_ms, p95_ms = measure_latency(store, emb_queries, query_codes, rescore, rng)
        efficiency.append({
            "config": name,
            "precision": precision,
            "rescore": rescore,
            "corpus_bytes": store.nbytes(),
            "corpus_mb": store.nbytes() / 2**20,
            "bytes_per_vector": store.nbytes() / len(corpus),
            "batch_search_ms": batch_ms,
            "single_query_median_ms": median_ms,
            "single_query_p95_ms": p95_ms,
        })
        hit10 = np.mean([r is not None and r <= 10 for r in all_ranks[name].values()])
        print(f"{name:24s} {store.nbytes()/2**20:7.2f} MB  batch {batch_ms:8.1f} ms  single {median_ms:.3f} ms  R@10 {hit10:.4f}")

    with open(RESULTS / "ranks.json", "w") as f:
        json.dump(all_ranks, f)
    pd.DataFrame(efficiency).to_csv(RESULTS / "efficiency.csv", index=False)
    with open(RESULTS / "environment.json", "w") as f:
        json.dump({
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "faiss": faiss.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "numpy": np.__version__,
            "faiss_threads": 1,
            "top_k": TOP_K,
            "rescore_multiplier": RESCORE_MULTIPLIER,
            "latency_queries": LATENCY_QUERIES,
            "latency_runs": LATENCY_RUNS,
        }, f, indent=2)


if __name__ == "__main__":
    main()
