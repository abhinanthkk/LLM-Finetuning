"""Do the held-out 'unseen' facts appear in the training answers? For each unseen test pair, the share of its evidence
word 5-grams found in the long answers of training pairs from the same chunk (answers were expanded from the whole chunk).
Usage: leak_check.py [--data data/qa/long]"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
data = ROOT / (sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "data/qa/long")
raw = {p["id"]: p for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
grams = lambda s, n=5: {tuple(w[i:i + n]) for w in [re.findall(r"\w+", s.lower())] for i in range(len(w) - n + 1)}
train = {}
for r in map(json.loads, open(data / "train.jsonl", encoding="utf-8")):
    train.setdefault(r["chunk_id"], {})[r["base_id"]] = r["completion"][0]["content"]
unseen = {r["base_id"] for f in ("test_unseen.jsonl", "test_new.jsonl") if (data / f).exists() for r in map(json.loads, open(data / f, encoding="utf-8"))}
rows = []
for b in sorted(unseen):
    p = raw[b]; ev = grams(p["evidence"]) or {tuple(re.findall(r"\w+", p["evidence"].lower()))}
    text = " ".join(train.get(p["chunk_id"], {}).values())
    cover = len(ev & grams(text)) / len(ev) if len(ev) else 0
    nums = set(re.findall(r"\d+(?:\.\d+)?", p["answer"]))
    rows.append((b, round(cover, 2), p["kind"] if "kind" in p else "?", bool(train.get(p["chunk_id"])), nums and nums <= set(re.findall(r"\d+(?:\.\d+)?", text))))
leaked = [r for r in rows if r[1] >= 0.5]
print(f"unseen base pairs: {len(rows)}; chunk has training pairs: {sum(r[3] for r in rows)}")
print(f"evidence >= 50% present in training answers: {len(leaked)}; any 5-gram overlap: {sum(r[1] > 0 for r in rows)}")
print(f"answer numbers all present in training answers of the chunk: {sum(1 for r in rows if r[4])}")
json.dump([r[0] for r in leaked], open(ROOT / "data/qa/leaked_unseen.json", "w"))
