from __future__ import annotations
from typing import Dict, List, Tuple
from .metrics import precision_at_k, recall_at_k, hit_at_k, mrr, ndcg

def evaluate_run(
    qrels: Dict[str, Dict[str, int]],
    run: Dict[str, List[str]],
    ks: List[int] = [1, 3, 5, 10],
) -> Dict[str, float]:
    """qrels: {qid: {doc_id: 0/1}}
    run:   {qid: [doc_id_rank1, doc_id_rank2, ...]}
    """
    agg = {f"precision@{k}": 0.0 for k in ks}
    agg |= {f"recall@{k}": 0.0 for k in ks}
    agg |= {f"hit@{k}": 0.0 for k in ks}
    agg["mrr"] = 0.0
    agg["ndcg@10"] = 0.0

    n = 0
    for qid, ranked in run.items():
        if qid not in qrels:
            continue
        rel_map = qrels[qid]
        total_rel = sum(1 for v in rel_map.values() if v > 0)
        rels = [1 if rel_map.get(doc_id, 0) > 0 else 0 for doc_id in ranked]

        for k in ks:
            agg[f"precision@{k}"] += precision_at_k(rels, k)
            agg[f"recall@{k}"] += recall_at_k(rels, total_rel, k)
            agg[f"hit@{k}"] += hit_at_k(rels, k)

        agg["mrr"] += mrr(rels)
        agg["ndcg@10"] += ndcg(rels, 10)
        n += 1

    if n == 0:
        return {k: 0.0 for k in agg}
    return {k: v / n for k, v in agg.items()}
