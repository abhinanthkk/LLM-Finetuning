"""After make_qa.py --from-cache: removes the extra questions (generator "gemini-more") that could touch the test sets,
so the test files stay exactly as they are. A new question is dropped when it rests on the same fact as a held-out pair
(unseen test or held-out new) or when it is a near-copy (embedding cosine >= 0.9) of a test question.
Rewrites data/qa/qa_raw.jsonl; ids of the remaining pairs do not change."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from split_final import facts_of

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "data/qa"
NEAR = 0.9


def main():
    pairs = [json.loads(l) for l in open(QA / "qa_raw.jsonl", encoding="utf-8")]
    frozen = json.loads((QA / "split_frozen.json").read_text(encoding="utf-8"))
    held = {i for i, v in frozen.items() if v["split"] == "test_unseen"} | {p["id"] for p in pairs if p.get("holdout")}
    fact = facts_of(pairs)
    held_facts = {fact[i] for i in held if i in fact}
    new = [p for p in pairs if p.get("generator") == "gemini-more"]
    drop = {p["id"] for p in new if fact[p["id"]] in held_facts}
    near = 0
    if new:
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
        test_q = [json.loads(l)["prompt"][-1]["content"] for f in ("test_seen", "test_unseen", "test_new")
                  for l in open(QA / "long" / f"{f}.jsonl", encoding="utf-8")]
        T = emb.encode(test_q, normalize_embeddings=True)
        N = emb.encode([p["question"] for p in new], normalize_embeddings=True)
        for p, sims in zip(new, N @ T.T):
            if p["id"] not in drop and sims.max() >= NEAR:
                drop.add(p["id"])
                near += 1
    keep = [p for p in pairs if p["id"] not in drop]
    with open(QA / "qa_raw.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in keep)
    print(f"{len(new)} extra questions: dropped {len(drop)} ({len(drop) - near} on held-out facts, {near} near-copies of test "
          f"questions), kept {len(new) - len(drop)}; qa_raw now has {len(keep)} pairs")


if __name__ == "__main__":
    main()
