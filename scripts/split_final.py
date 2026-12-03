"""Splits the QA pairs and their question rewordings into train / validation / test (about 70 / 20 / 10 per document).
A base pair and all its rewordings stay in one split, and every validation or test pair shares its source chunk (same passage, table or figure)
with at least one training pair (new question, fact seen in training)."""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from split_qa import QA, to_row

SHARE = {"val": 0.20, "test": 0.10}              # the rest stays in train (70 percent)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()


def assign(pairs, weight, seed=42):
    """Split name per pair id: per document, move random pairs to test then validation until each holds its share of
    the document's rows, never removing the last training pair of a chunk."""
    rng = random.Random(seed)
    split = {p["id"]: "train" for p in pairs}
    by_doc = defaultdict(list)
    for p in pairs:
        by_doc[p["doc"]].append(p)
    for doc, ps in sorted(by_doc.items()):
        total = sum(weight[p["id"]] for p in ps)
        in_train = Counter(p["chunk_id"] for p in ps)
        held = {"val": 0, "test": 0}
        rng.shuffle(ps)
        for p in ps:
            e = p["chunk_id"]
            if in_train[e] < 2:
                continue
            for name in ("test", "val"):                         # test first: it is the smaller, harder-to-fill share
                if held[name] + weight[p["id"]] <= SHARE[name] * total + 2:
                    split[p["id"]] = name
                    held[name] += weight[p["id"]]
                    in_train[e] -= 1
                    break
    return split


def main():
    """Write train/val/test.jsonl from qa_raw.jsonl + paraphrases.jsonl and check the split rules."""
    pairs = [json.loads(l) for l in open(QA / "qa_raw.jsonl", encoding="utf-8")]
    para = {r["id"]: r["paraphrases"] for r in map(json.loads, open(QA / "paraphrases.jsonl", encoding="utf-8"))}
    weight = {p["id"]: 1 + len(para.get(p["id"], [])) for p in pairs}
    split = assign(pairs, weight)

    rows = {"train": [], "val": [], "test": []}
    seen = {}                                                    # question text -> split that already holds it
    for p in pairs:
        for k, q in enumerate([p["question"]] + para.get(p["id"], [])):
            if seen.setdefault(norm(q), split[p["id"]]) != split[p["id"]]:
                continue                                         # same wording already in another split: drop it
            r = to_row({**p, "question": q})
            r.update(id=p["id"] if k == 0 else f"{p['id']}-r{k}", base_id=p["id"], kind=p["kind"], reworded=k > 0)
            rows[split[p["id"]]].append(r)

    train_ev = {p["chunk_id"] for p in pairs if split[p["id"]] == "train"}
    for p in pairs:
        assert split[p["id"]] == "train" or p["chunk_id"] in train_ev, p["id"]          # fact seen in training
    for a in rows:
        for b in rows:
            if a < b:
                both = {norm(r["prompt"][1]["content"]) for r in rows[a]} & {norm(r["prompt"][1]["content"]) for r in rows[b]}
                assert not both, (a, b, list(both)[:2])                                          # no shared question text
    assert all(len({split[r["base_id"]] for r in rs} | {n}) == 1 for n, rs in rows.items())      # groups stay whole

    for name, rs in rows.items():
        with open(QA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    total = sum(map(len, rows.values()))
    print(f"{total} rows from {len(pairs)} base pairs")
    for name, rs in rows.items():
        print(f"  {name:5s} {len(rs):5d} ({len(rs) / total:5.1%})  base {len({r['base_id'] for r in rs}):4d}  "
              f"kinds {dict(Counter(r['kind'] for r in rs))}")
    for doc in sorted({p["doc"] for p in pairs}):
        c = Counter(n for n, rs in rows.items() for r in rs if r["doc"] == doc)
        print(f"  {doc:32s} " + "  ".join(f"{n} {c[n]:4d}" for n in rows))


if __name__ == "__main__":
    main()
