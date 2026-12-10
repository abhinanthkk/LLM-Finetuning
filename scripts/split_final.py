"""Splits the QA pairs and their question rewordings into train / validation / test (about 70 / 20 / 10 per document).
Pairs whose evidence overlaps form one fact. The test holds whole base pairs with their rewordings: test_seen asks new
questions about facts that also appear in training, test_unseen takes whole facts out of training. Validation holds
rewordings of training questions (fact and answer seen, wording new), the signal for early stopping."""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from split_qa import QA, to_row

norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
words = lambda s: set(re.findall(r"[a-z0-9.]+", s.lower())) - {"the", "a", "of", "and", "to", "in", "is", "for"}


def same_fact(a, b):
    """True if two pairs rest on the same evidence: one contains the other, or (prose only) most words are shared.
    Table rows share header words, so they must match as text."""
    ea, eb = norm(a["evidence"]), norm(b["evidence"])
    if ea in eb or eb in ea:
        return True
    if a["kind"] == "table" or b["kind"] == "table":
        return False
    wa, wb = words(ea), words(eb)
    return len(wa & wb) / max(1, min(len(wa), len(wb))) >= 0.6


def facts_of(pairs):
    """Fact id per pair id: union-find over pairs of the same chunk that rest on the same evidence."""
    parent = {p["id"]: p["id"] for p in pairs}

    def find(x):
        """Root of x's fact (union-find with path shortening)."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_chunk = defaultdict(list)
    for p in pairs:
        by_chunk[p["chunk_id"]].append(p)
    for ps in by_chunk.values():
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                if same_fact(a, b):
                    parent[find(a["id"])] = find(b["id"])
    return {p["id"]: find(p["id"]) for p in pairs}


def assign(pairs, weight, fact, seed=42):
    """Split name per pair id. Per document: whole facts go to test_unseen (5 percent of its rows); then single pairs
    go to test_seen (5 percent), never taking the last training pair of a fact; the rest is train."""
    frozen = QA / "split_frozen.json"
    if frozen.exists():                                          # test_seen / test_unseen / train of the first 1,122 pairs never move
        fr = json.loads(frozen.read_text(encoding="utf-8"))
        for p in pairs:
            assert p["id"] not in fr or fr[p["id"]]["q"] == p["question"], f"id {p['id']} now holds a different question"
        split = {p["id"]: fr[p["id"]]["split"] if p["id"] in fr else ("test_new" if p.get("holdout") else "train") for p in pairs}
        in_train = {fact[i] for i, s in split.items() if s == "train"}
        for i, s in split.items():                               # a held-out pair that shares a fact with a training pair is not unseen: train on it
            if s == "test_new" and fact[i] in in_train:
                split[i] = "train"
        return split
    rng = random.Random(seed)
    split = {p["id"]: "train" for p in pairs}
    by_doc = defaultdict(list)
    for p in pairs:
        by_doc[p["doc"]].append(p)
    for doc, ps in sorted(by_doc.items()):
        total = sum(weight[p["id"]] for p in ps)
        members = defaultdict(list)
        for p in ps:
            members[fact[p["id"]]].append(p)
        facts = list(members.values())
        rng.shuffle(facts)
        held = Counter()
        for g in facts:                                          # whole facts out of training
            w = sum(weight[p["id"]] for p in g)
            if len(g) <= 3 and held["test_unseen"] + w <= 0.05 * total + 2:
                for p in g:
                    split[p["id"]] = "test_unseen"
                held["test_unseen"] += w
        in_train = Counter(fact[p["id"]] for p in ps if split[p["id"]] == "train")
        rest = [p for p in ps if split[p["id"]] == "train"]
        rng.shuffle(rest)
        for p in rest:
            if in_train[fact[p["id"]]] < 2:
                continue
            for name, share in (("test_seen", 0.05),):
                if held[name] + weight[p["id"]] <= share * total + 2:
                    split[p["id"]] = name
                    held[name] += weight[p["id"]]
                    in_train[fact[p["id"]]] -= 1
                    break
    return split


def main():
    """Write train/val/test (+ test_seen, test_unseen) .jsonl from qa_raw.jsonl + paraphrases.jsonl and check the rules."""
    pairs = [json.loads(l) for l in open(QA / "qa_raw.jsonl", encoding="utf-8")]
    long = json.loads((QA / "long_answers.json").read_text(encoding="utf-8")) if "--long" in sys.argv else {}
    for p in pairs:                                            # --long: 50-100 word answers (expand_answers.py), written to data/qa/long/
        assert not long or p["id"] in long, f"no long answer for {p['id']}"
        p["short_answer"], p["answer"] = p["answer"], long.get(p["id"], p["answer"])
    out_dir = (QA / "long_all" if long else QA / "short_all") if "--all-train" in sys.argv else QA / "long" if long else QA
    out_dir.mkdir(exist_ok=True)
    para = {r["id"]: r["paraphrases"] for r in map(json.loads, open(QA / "paraphrases.jsonl", encoding="utf-8"))}
    weight = {p["id"]: 1 + len(para.get(p["id"], [])) for p in pairs}
    fact = facts_of(pairs)
    split = assign(pairs, weight, fact)
    if "--all-train" in sys.argv:                              # final model: every fact is trained on; there is no held-out test
        split = {p["id"]: "train" for p in pairs}

    rows = defaultdict(list)
    rng = random.Random(7)
    total_doc = Counter()
    for p in pairs:
        total_doc[p["doc"]] += weight[p["id"]]
    val_left = {d: 0.20 * t for d, t in total_doc.items()}      # validation rows still to take, per document
    val_pick = defaultdict(set)                                  # base id -> reworded positions held out for validation
    train_pairs = [p for p in pairs if split[p["id"]] == "train" and para.get(p["id"])]
    rng.shuffle(train_pairs)
    for rnd in range(3):                                         # at most 3 rewordings per question, and keep one in train
        for p in train_pairs:
            ks = [k for k in range(1, 1 + len(para[p["id"]])) if k not in val_pick[p["id"]]]
            if val_left[p["doc"]] >= 1 and len(ks) >= 2:
                val_pick[p["id"]].add(rng.choice(ks))
                val_left[p["doc"]] -= 1
    seen = {}                                                    # question text -> split that already holds it
    for p in pairs:
        for k, q in enumerate([p["question"]] + para.get(p["id"], [])):
            if seen.setdefault(norm(q), split[p["id"]]) != split[p["id"]]:
                continue                                         # same wording already in another split: drop it
            r = to_row({**p, "question": q})
            r.update(id=p["id"] if k == 0 else f"{p['id']}-r{k}", base_id=p["id"], fact=fact[p["id"]],
                     kind=p["kind"], reworded=k > 0)
            rows["val" if k in val_pick[p["id"]] else split[p["id"]]].append(r)

    train_facts = {fact[p["id"]] for p in pairs if split[p["id"]] == "train"}
    for p in pairs:
        s, f = split[p["id"]], fact[p["id"]]
        assert (s in ("test_unseen", "test_new")) == (f not in train_facts) or s == "train", p["id"]   # seen / unseen as named
    names = list(rows)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = {norm(r["prompt"][1]["content"]) for r in rows[a]} & {norm(r["prompt"][1]["content"]) for r in rows[b]}
            assert not both, (a, b, list(both)[:2])                                           # no shared question text
    assert all(len({split[r["base_id"]] for r in rs}) == 1 for n, rs in rows.items() if n != "val")   # groups stay whole
    assert all(split[r["base_id"]] == "train" and r["reworded"] for r in rows["val"])                  # val = reworded train

    rows["test"] = rows["test_seen"] + rows["test_unseen"]
    for name in ("train", "val", "test", "test_seen", "test_unseen", "test_new"):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[name])
    total = sum(len(rows[n]) for n in ("train", "val", "test", "test_new"))
    print(f"{total} rows from {len(pairs)} base pairs")
    for name in ("train", "val", "test", "test_seen", "test_unseen", "test_new"):
        rs = rows[name]
        print(f"  {name:11s} {len(rs):5d} ({len(rs) / total:5.1%})  base {len({r['base_id'] for r in rs}):4d}  "
              f"kinds {dict(Counter(r['kind'] for r in rs))}")
    print("  fact sizes (pairs per fact):", dict(sorted(Counter(Counter(fact.values()).values()).items())))
    for doc in sorted({p["doc"] for p in pairs}):
        c = Counter(n for n in ("train", "val", "test_seen", "test_unseen", "test_new") for r in rows[n] if r["doc"] == doc)
        print(f"  {doc:32s} " + "  ".join(f"{n} {c[n]:4d}" for n in ("train", "val", "test_seen", "test_unseen", "test_new")))


if __name__ == "__main__":
    main()
