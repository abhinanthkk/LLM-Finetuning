"""Lists the document chunks that have fewer question-answer pairs than they should, and saves hand-written pairs into
the QA cache after checking them.
  python scripts/claude_batch.py status        pairs per chunk compared with the target, and the totals
  python scripts/claude_batch.py show N        the N chunks furthest below target, with the questions they already have
  python scripts/claude_batch.py save FILE     FILE = {"<chunk_id>": [pairs...]}; each pair is checked (evidence verbatim in
                                               the chunk, every answer number in the evidence, not a near-copy of another
                                               question of the chunk) and the passing ones are added to the cache"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_qa as m

chunks = {c["id"]: c for c in map(json.loads, open(m.CHUNKS, encoding="utf-8"))}
SIMILAR = 0.95                                                         # questions this close in meaning count as copies


def existing():
    """Questions per chunk id: the pairs in qa_raw.jsonl (restored cache + templates) plus anything already saved."""
    out = {}
    for line in open(m.OUT_DIR / "qa_raw.jsonl", encoding="utf-8"):
        p = json.loads(line)
        out.setdefault(p["chunk_id"], []).append(p["question"])
    return out


def deficits():
    """[(chunk, missing)] for chunks below their target, figures first, then by size of the gap."""
    have = existing()
    rows = [(c, m.n_pairs(c) - len(have.get(c["id"], []))) for c in chunks.values()]
    return sorted([r for r in rows if r[1] > 0], key=lambda r: -r[1])


def too_similar(question, others):
    """True if the question is a near-copy (embedding cosine >= SIMILAR) of one of the others."""
    if not others:
        return False
    from sentence_transformers import SentenceTransformer
    global _emb
    _emb = globals().get("_emb") or SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    e = _emb.encode([question] + others, normalize_embeddings=True)
    return float((e[1:] @ e[0]).max()) >= SIMILAR


def main():
    """Run the status, show or save command."""
    cmd = sys.argv[1]
    if cmd == "status":
        d = deficits()
        have = existing()
        print(f"{sum(len(v) for v in have.values())} base pairs now; target {sum(m.n_pairs(c) for c in chunks.values())}; "
              f"{len(d)} chunks below target, {sum(x for _, x in d)} pairs missing "
              f"({sum(x for c, x in d if '-fig-' in c['id'])} of them in figure chunks)")
    elif cmd == "show":
        have = existing()
        for c, missing in deficits()[:int(sys.argv[2])]:
            print(f"=== {c['id']} | write {missing} more | {c['doc_title']} | {c['section']}")
            print(c["text"])
            print("ALREADY ASKED:", " || ".join(have.get(c["id"], [])) or "(none)", "\n")
    elif cmd == "rich":                                            # rich N [SKIP]: content-heavy text chunks with the fewest questions per word
        have = existing()
        skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        rank = sorted((c for c in chunks.values() if "-fig-" not in c["id"] and not c["text"].lstrip().startswith("Table")
                       and len(c["text"].split()) > 90),
                      key=lambda c: -len(c["text"].split()) / (len(have.get(c["id"], [])) + 1))
        for c in rank[skip:skip + int(sys.argv[2])]:
            print(f"=== {c['id']} | {len(c['text'].split())} words, {len(have.get(c['id'], []))} questions | {c['section']}")
            print(c["text"])
            print("ALREADY ASKED:", " || ".join(have.get(c["id"], [])) or "(none)", "\n")
    elif cmd == "save":
        have = existing()
        m.CACHE.mkdir(parents=True, exist_ok=True)
        for cid, pairs in json.load(open(sys.argv[2], encoding="utf-8")).items():
            kept, asked = [], list(have.get(cid, []))
            for i, p in enumerate(pairs):
                reason = m.check_pair(p, chunks[cid]["text"]) or ("near-copy of another question" if too_similar(p["question"], asked) else None)
                if reason:
                    print(f"  {cid} pair {i}: {reason} | {p.get('question', '')[:70]}")
                else:
                    kept.append(dict(p, generator="claude-in-chat")); asked.append(p["question"])
            path = m.CACHE / f"{cid}.new.json"
            old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            if kept:
                path.write_text(json.dumps(old + kept, ensure_ascii=False), encoding="utf-8")
            print(f"saved {cid}: {len(kept)}/{len(pairs)} pass")


if __name__ == "__main__":
    main()
