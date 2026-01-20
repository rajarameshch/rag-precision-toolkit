# rag-precision-toolkit

A practical, **config-driven toolkit** to improve Retrieval-Augmented Generation (RAG) quality with:
- **Chunking strategies** (token/character/semantic-ish heuristics)
- **Hybrid search patterns** (BM25 + vector)
- **Reranking adapter** (pluggable cross-encoder / LLM rerank)
- **Recall/Precision evaluation** (MRR, nDCG, Recall@K, Precision@K, Hit@K)

> This repo is a scaffold: you can wire it to your actual vector DB / embedding model / reranker.
> The default implementation runs locally with lightweight dependencies.

## Quickstart

### 1) Create a venv and install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run the demo pipeline
```bash
python -m rag_precision_toolkit.cli run-demo --config examples/config.local.yaml
```

### 3) Evaluate retrieval quality
```bash
python -m rag_precision_toolkit.cli evaluate --qrels examples/qrels.json --runs out/run.json
```

## Project layout

- `rag_precision_toolkit/chunking/` — chunking strategies
- `rag_precision_toolkit/retrieval/` — vector + BM25 + hybrid retrieval
- `rag_precision_toolkit/rerank/` — reranking adapter interface + sample reranker
- `rag_precision_toolkit/eval/` — IR metrics + helpers
- `examples/` — sample config + tiny dataset

## Configuration

See `examples/config.local.yaml`.

## Notes
- The demo uses **FAISS** for vector search and **rank-bm25** for lexical search.
- Reranking is pluggable; the sample uses a simple scoring baseline.
- Swap in your embedding model (OpenAI, Bedrock Titan, SBERT, etc.) in `rag_precision_toolkit/embeddings/`.

## License
MIT
