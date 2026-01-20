from __future__ import annotations
import argparse, json, os
from pathlib import Path
import yaml

from .utils import Document, Query, stable_id
from .pipeline import build_indices, retrieve, rerank
from .eval.evaluator import evaluate_run

def load_docs(path: str):
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    docs = []
    for it in items:
        text = it["text"]
        doc_id = it.get("doc_id") or stable_id(text)
        docs.append(Document(doc_id=doc_id, text=text, metadata=it.get("metadata", {})))
    return docs

def load_queries(path: str):
    with open(path, "r", encoding="utf-8") as f:
        items = json.load(f)
    qs = []
    for it in items:
        qtext = it["text"]
        qid = it.get("qid") or stable_id(qtext)
        qs.append(Query(qid=qid, text=qtext, metadata=it.get("metadata", {})))
    return qs

def cmd_run_demo(args):
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    docs = load_docs(cfg["data"]["documents_json"])
    queries = load_queries(cfg["data"]["queries_json"])

    chunks, bm25, vec = build_indices(
        docs,
        chunker_name=cfg["chunking"]["strategy"],
        chunker_args=cfg["chunking"].get("args", {}),
        embedder_args=cfg["embeddings"].get("args", {}),
    )

    out_dir = Path(cfg.get("output_dir", "out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    run = {}
    for q in queries:
        retrieved_chunks, debug = retrieve(bm25, vec, q, top_k=cfg["retrieval"]["top_k"], hybrid=cfg["retrieval"].get("hybrid", True))
        rr = rerank(q, [(c, 0.0) for c in retrieved_chunks], top_k=cfg["rerank"]["top_k"])
        # For evaluation we output doc_ids (chunk-level eval is possible too; start doc-level for simplicity)
        run[q.qid] = [c.doc_id for (c, _s) in rr]

    run_path = out_dir / "run.json"
    run_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Wrote run to: {run_path}")

def cmd_evaluate(args):
    qrels = json.loads(Path(args.qrels).read_text(encoding="utf-8"))
    run = json.loads(Path(args.runs).read_text(encoding="utf-8"))
    scores = evaluate_run(qrels=qrels, run=run, ks=[1,3,5,10])
    print(json.dumps(scores, indent=2))

def build_parser():
    p = argparse.ArgumentParser(prog="rag-precision-toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("run-demo", help="Run demo indexing + retrieval + rerank pipeline")
    d.add_argument("--config", required=True)
    d.set_defaults(func=cmd_run_demo)

    e = sub.add_parser("evaluate", help="Evaluate a run.json against qrels")
    e.add_argument("--qrels", required=True)
    e.add_argument("--runs", required=True)
    e.set_defaults(func=cmd_evaluate)
    return p

def main():
    p = build_parser()
    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
