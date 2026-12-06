"""Builds data/qa/rag/: the long-answer split with retrieved excerpts in every prompt. Training and validation rows get the
right chunk plus the best wrong one (85%), or only wrong chunks with the refusal as the answer (15%); test rows get
what the retriever really returns (no oracle). test_nogold: seen-test questions with the right chunk removed (answer = refusal)."""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import rag

ROOT = rag.ROOT
REFUSE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15   # share of training rows with only wrong chunks
OUT = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "data/qa/rag")
OUT.mkdir(exist_ok=True)
K = 2


def rows_of(name):
    return [json.loads(l) for l in open(ROOT / f"data/qa/long/{name}.jsonl", encoding="utf-8")]


def build(rows, mode, seed=0):
    rng = random.Random(seed)
    qs = [r["prompt"][-1]["content"] for r in rows]
    gold = [r["chunk_id"] for r in rows]
    top = rag.retrieve(qs, K)                                       # what the retriever really returns
    wrong = rag.retrieve(qs, K, exclude=gold)                       # best chunks that are not the right one
    far = wrong
    if REFUSE < 0.15 and mode == "train":                           # refusal rows: wrong chunks from another document only
        S = rag.scores(qs)
        far = [[rag.IDS[j] for j in S[i].argsort()[::-1] if rag.CHUNKS[rag.IDS[j]]["doc"] != rag.CHUNKS[g]["doc"]][:K]
               for i, g in enumerate(gold)]
    out = []
    for r, q, g, t, w, fr in zip(rows, qs, gold, top, wrong, far):
        answer = r["completion"][0]["content"]
        if mode == "test":
            ctx, flag = t, g in t
        elif mode == "nogold":
            ctx, answer, flag = w, rag.REFUSAL, False
        elif mode == "train" and rng.random() < REFUSE:
            ctx, answer, flag = fr, rag.REFUSAL, False
        else:
            ctx, flag = [g] + w[:K - 1], True
            rng.shuffle(ctx)
        out.append({**r, "prompt": rag.prompt(q, ctx), "completion": [{"role": "assistant", "content": answer}], "gold_in_context": flag})
    return out


for name, mode in (("train", "train"), ("val", "train"), ("test_seen", "test"), ("test_unseen", "test"), ("test_new", "test")):
    rows = build(rows_of(name), mode, seed=hash(name) % 1000 if False else {"train": 1, "val": 2}.get(name, 0))
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    n_ref = sum(r["completion"][0]["content"] == rag.REFUSAL for r in rows)
    print(f"{name}: {len(rows)} rows, {n_ref} refusal targets, right chunk in context {sum(r['gold_in_context'] for r in rows)}")
ng = build(random.Random(5).sample(rows_of("test_seen"), 150), "nogold")
with open(OUT / "test_nogold.jsonl", "w", encoding="utf-8") as f:
    f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ng))
print("test_nogold:", len(ng))
