# Embedding quantization for table retrieval

Experiments for the report *Embedding quantization for table retrieval: an analysis of effectiveness, efficiency and sensitivity to table characteristics* (Textual and Tabular Data Analytics, UNIMORE, 2026/27).

Dataset: [ibm-research/FeTaQARetrieval](https://huggingface.co/datasets/ibm-research/FeTaQARetrieval). Model: [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2).

## Setup

```
pip install -r requirements.txt
```

## Run

```
python 01_prepare.py    # download, filter tables to 512 tokens, compute strata
python 02_embed.py      # encode corpus and queries (CPU, about 11 min on an M2)
python 03_retrieve.py   # float32 / int8 / binary / centered binary, with and without rescoring
python 04_analyze.py    # metrics, stratified analysis with bootstrap CIs, figures
python 05_extra.py      # rescoring multiplier sweep and sign-balance statistics
```

Outputs go to `../data`, `../results` and `../figures`. `results/summary.md` contains all tables used in the report.
