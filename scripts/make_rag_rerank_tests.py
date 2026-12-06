"""Rebuilds the three RAG test files with the reranked retriever (same questions, same references) in data/qa/rag_rr/."""
import json
from pathlib import Path

import rag

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/qa/rag_rr"
OUT.mkdir(exist_ok=True)
for t in ("seen", "unseen", "new"):
    rows = [json.loads(l) for l in open(ROOT / f"data/qa/rag/test_{t}.jsonl", encoding="utf-8")]
    qs = [r["prompt"][-1]["content"].split("Question: ")[-1] for r in rows]
    ids = rag.retrieve(qs, k=2, rerank=True)
    with open(OUT / f"test_{t}.jsonl", "w", encoding="utf-8") as f:
        for r, q, c in zip(rows, qs, ids):
            r["prompt"] = rag.prompt(q, c)
            r["gold_in_context"] = r["chunk_id"] in c
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(t, len(rows), "right chunk in context:", sum(json.loads(l)["gold_in_context"] for l in open(OUT / f"test_{t}.jsonl")), flush=True)
