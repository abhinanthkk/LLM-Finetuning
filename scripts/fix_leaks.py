"""Removes from data/qa/long_answers_v2.json every training answer that repeats a held-out fact (>= 30% of the held-out
evidence 5-grams), so expand_answers.py --v2 regenerates it from the masked source. Prints how many were removed."""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
raw = {p["id"]: p for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
frozen = json.loads((ROOT / "data/qa/split_frozen.json").read_text(encoding="utf-8"))
held = [b for b, v in frozen.items() if v["split"] == "test_unseen"] + [b for b, p in raw.items() if p.get("holdout") and b not in frozen]
grams = lambda s, n=5: {tuple(w[i:i + n]) for w in [re.findall(r"\w+", s.lower())] for i in range(len(w) - n + 1)}
long = json.loads((ROOT / "data/qa/long_answers_v2.json").read_text(encoding="utf-8"))
split = {}
for f in ("train", "test_seen"):
    for r in map(json.loads, open(ROOT / f"data/qa/long/{f}.jsonl", encoding="utf-8")):
        split[r["base_id"]] = f
gone = set()
for b in held:
    ev = grams(raw[b]["evidence"])
    if not ev:
        continue
    for k, p in raw.items():
        if k != b and p["chunk_id"] == raw[b]["chunk_id"] and k in long and k not in held and len(ev & grams(long[k])) / len(ev) >= 0.3:
            gone.add(k)
for k in gone:
    long.pop(k)
(ROOT / "data/qa/long_answers_v2.json").write_text(json.dumps(long, ensure_ascii=False), encoding="utf-8")
print(f"removed {len(gone)} training answers that repeat a held-out fact")
