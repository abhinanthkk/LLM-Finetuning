"""On-topic audit of the long answers: for each answer, the lowest embedding similarity between the question and any
sentence after the first. Compares answer files, e.g. topic_audit.py data/qa/long_answers_v1.json data/qa/long_answers.json"""
import json, re, sys
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
ROOT = Path(__file__).resolve().parent.parent
q = {p["id"]: p["question"] for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
for f in sys.argv[1:]:
    d = json.load(open(ROOT / f)); low = []
    for i, a in d.items():
        s = [x for x in re.split(r"(?<=[.!?])\s+", a) if len(x.split()) >= 4][1:]
        if not s: continue
        E = emb.encode([q[i]] + s, normalize_embeddings=True)
        low.append(float((E[1:] @ E[0]).min()))
    low = np.array(low)
    print(f"{f}: answers {len(d)}; lowest added-sentence similarity: mean {low.mean():.3f}, share below 0.55: {np.mean(low < 0.55):.2f}, below 0.5: {np.mean(low < 0.5):.2f}")
