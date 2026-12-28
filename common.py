import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

TOP_K = 100
RECALL_KS = [1, 5, 10, 100]
MRR_K = 10
SEED = 0


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def metrics(ranks):
    ranks = np.array([r if r is not None else np.inf for r in ranks])
    out = {f"recall@{k}": float(np.mean(ranks <= k)) for k in RECALL_KS}
    out[f"mrr@{MRR_K}"] = float(np.mean(np.where(ranks <= MRR_K, 1.0 / ranks, 0.0)))
    return out


def rank_of_relevant(ids, corpus_ids, queries):
    ranks = []
    for query, row in zip(queries, ids):
        rank = None
        for position, doc in enumerate(row, start=1):
            if corpus_ids[doc] == query["did"]:
                rank = position
                break
        ranks.append(rank)
    return ranks
