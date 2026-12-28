import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA, FIGURES, RESULTS, SEED, metrics, read_jsonl

BASELINE = "float32"
BOOTSTRAP = 1000
NEIGHBOURS = 10
STRATA = {
    "length": ["small", "medium", "large"],
    "content": ["text", "mixed", "numeric"],
    "numeric_tercile": ["low_numeric", "mid_numeric", "high_numeric"],
    "similarity": ["low", "medium", "high"],
}


def bootstrap_relative_drop(base_ranks, cfg_ranks, metric, rng):
    n = len(base_ranks)
    base_ranks = np.array(base_ranks, dtype=object)
    cfg_ranks = np.array(cfg_ranks, dtype=object)
    drops = []
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, n, n)
        b = metrics(base_ranks[idx])[metric]
        c = metrics(cfg_ranks[idx])[metric]
        drops.append((c - b) / b if b > 0 else 0.0)
    drops = np.array(drops)
    point = metrics(cfg_ranks)[metric]
    base = metrics(base_ranks)[metric]
    return (point - base) / base if base > 0 else 0.0, float(np.percentile(drops, 2.5)), float(np.percentile(drops, 97.5))


def similarity_strata(strata, corpus_ids, emb_corpus):
    position = {cid: i for i, cid in enumerate(corpus_ids)}
    rel_idx = np.array([position[d] for d in strata["did"]])
    sims = emb_corpus[rel_idx] @ emb_corpus.T
    sims[np.arange(len(rel_idx)), rel_idx] = -np.inf
    top = np.sort(sims, axis=1)[:, -NEIGHBOURS:]
    mean_sim = top.mean(axis=1)
    q1, q2 = np.quantile(mean_sim, [1 / 3, 2 / 3])
    labels = ["low" if s <= q1 else "medium" if s <= q2 else "high" for s in mean_sim]
    return mean_sim, labels, (float(q1), float(q2))


def main():
    ranks = json.load(open(RESULTS / "ranks.json"))
    strata = pd.read_csv(DATA / "strata.csv", dtype={"qid": str})
    corpus_ids = [t["_id"] for t in read_jsonl(DATA / "corpus.jsonl")]
    emb_corpus = np.load(DATA / "emb_corpus.npy")
    rng = np.random.default_rng(SEED)
    FIGURES.mkdir(exist_ok=True)

    strata["mean_similarity"], strata["similarity"], sim_bounds = similarity_strata(strata, corpus_ids, emb_corpus)
    strata.to_csv(RESULTS / "strata_full.csv", index=False)

    configs = list(ranks.keys())
    overall = []
    for cfg in configs:
        row = {"config": cfg}
        row.update(metrics([ranks[cfg][q] for q in strata["qid"]]))
        overall.append(row)
    overall = pd.DataFrame(overall).set_index("config")
    for m in overall.columns:
        overall[f"{m}_retained"] = overall[m] / overall.loc[BASELINE, m]
    overall.to_csv(RESULTS / "rq1_overall.csv")

    efficiency = pd.read_csv(RESULTS / "efficiency.csv").set_index("config")
    tradeoff = efficiency.join(overall[["recall@10", "mrr@10", "recall@10_retained"]])
    tradeoff["memory_reduction"] = tradeoff.loc[BASELINE, "corpus_bytes"] / tradeoff["corpus_bytes"]
    tradeoff["speedup_single"] = tradeoff.loc[BASELINE, "single_query_median_ms"] / tradeoff["single_query_median_ms"]
    tradeoff.to_csv(RESULTS / "rq2_tradeoff.csv")

    rows = []
    for feature, groups in STRATA.items():
        for group in groups:
            qids = strata.loc[strata[feature] == group, "qid"].tolist()
            if not qids:
                continue
            base = [ranks[BASELINE][q] for q in qids]
            for cfg in configs:
                if cfg == BASELINE:
                    continue
                cur = [ranks[cfg][q] for q in qids]
                for metric in ["recall@10", "mrr@10"]:
                    drop, lo, hi = bootstrap_relative_drop(base, cur, metric, rng)
                    rows.append({
                        "feature": feature, "group": group, "n": len(qids), "config": cfg, "metric": metric,
                        "baseline": metrics(base)[metric], "value": metrics(cur)[metric],
                        "relative_change": drop, "ci_low": lo, "ci_high": hi,
                    })
    rq3 = pd.DataFrame(rows)
    rq3.to_csv(RESULTS / "rq3_strata.csv", index=False)

    with open(RESULTS / "summary.md", "w") as f:
        f.write("## RQ1 overall\n\n" + overall.round(4).to_markdown() + "\n\n")
        f.write("## RQ2 trade-off\n\n" + tradeoff.round(4).to_markdown() + "\n\n")
        f.write("## RQ3 strata (recall@10)\n\n")
        f.write(rq3[rq3.metric == "recall@10"].round(4).to_markdown(index=False) + "\n\n")
        f.write(f"similarity tercile bounds: {sim_bounds}\n")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    offsets = {"int8": (4, -10), "int8_rescore": (4, 3), "binary": (4, -3), "binary_rescore": (4, -3),
               "binary_centered": (4, -9), "binary_centered_rescore": (4, 4), "float32": (-6, -10)}
    ax.set_ylim(0.74, 0.965)
    for cfg, row in tradeoff.iterrows():
        ax.scatter(row["corpus_mb"], row["recall@10"], s=28)
        dx, dy = offsets.get(cfg, (4, 4))
        ax.annotate(cfg.replace("_", "+"), (row["corpus_mb"], row["recall@10"]), fontsize=6.5,
                    xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left")
    ax.set_xscale("log")
    ax.set_xlabel("Corpus vector memory (MB, log scale)", fontsize=8)
    ax.set_ylabel("Recall@10", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "rq2_tradeoff.pdf")

    plotted = ["int8_rescore", "binary", "binary_rescore", "binary_centered_rescore"]
    labels = {"int8_rescore": "int8 + rescore", "binary": "binary", "binary_rescore": "binary + rescore",
              "binary_centered_rescore": "centered binary + rescore"}
    for metric in ["recall@10", "mrr@10"]:
        sub = rq3[rq3.metric == metric]
        features = list(STRATA.keys())
        fig, axes = plt.subplots(1, len(features), figsize=(7.0, 2.6), sharey=True)
        for ax, feature in zip(axes, features):
            part = sub[sub.feature == feature]
            groups = STRATA[feature]
            width = 0.8 / len(plotted)
            for j, cfg in enumerate(plotted):
                vals = part[part.config == cfg].set_index("group").reindex(groups)
                x = np.arange(len(groups)) + j * width
                err = np.vstack([vals["relative_change"] - vals["ci_low"], vals["ci_high"] - vals["relative_change"]])
                ax.bar(x, vals["relative_change"] * 100, width=width, yerr=err * 100, label=labels[cfg], capsize=1.5, error_kw={"linewidth": 0.7})
            ax.set_xticks(np.arange(len(groups)) + width * (len(plotted) - 1) / 2)
            ax.set_xticklabels([g.replace("_numeric", "") for g in groups], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.axhline(0, color="black", linewidth=0.6)
            ax.set_title({"length": "Table length", "content": "Content type (25/75%)",
                          "numeric_tercile": "Numeric share (terciles)", "similarity": "Similarity to neighbours"}[feature], fontsize=8)
        axes[0].set_ylabel(f"Change in {metric} vs float32 (%)", fontsize=7.5)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, fontsize=7, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(FIGURES / f"rq3_{metric.replace('@', '_at_')}.pdf")

    print(open(RESULTS / "summary.md").read())


if __name__ == "__main__":
    main()
