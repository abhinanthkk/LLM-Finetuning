"""Asks the LLM for extra, different questions about the facts each chunk already has pairs for, so that a fact is
reachable through several questions and not only one. New pairs are checked like every other pair (evidence verbatim
in the chunk, answer numbers in the evidence) and cached as data/qa/cache/<chunk id>.zmore.json ("z" sorts them after
the older cache files, so the ids of existing pairs do not move). Resumable: chunks with a cache file are skipped.
Then run: make_qa.py --from-cache, then drop_held_out_siblings.py.
Usage: more_questions.py MODEL[,MODEL...] [--limit N]. With several models, one whose free daily quota runs out is
skipped for the rest of the run (each model has its own quota)."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import httpx

import make_qa as mq

ROOT = Path(__file__).resolve().parent.parent
ANGLES = """Choose a clearly different angle than the existing questions: what it is or is for, why, how much or how many,
which one, under what condition, what happens if, or how it differs from a neighbouring item in the passage."""
PROMPT = mq.RULES + """
This PASSAGE already has the questions listed below. Do not repeat them or reword them lightly.
{angles}
Do not ask for plain numeric look-ups of table rows (those exist already).

EXISTING QUESTIONS:
{existing}

Write {n} NEW question-answer pairs about facts in the PASSAGE. Return only a JSON array, no other text:
[""" + mq.PAIR.replace("{", "{{").replace("}", "}}") + """]

DOCUMENT: {doc_title}
SECTION: {section}
PASSAGE:
{text}"""


def main():
    models, dead = sys.argv[1].split(","), set()
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    chunks = {c["id"]: c for c in map(json.loads, open(mq.CHUNKS, encoding="utf-8"))}
    asked = defaultdict(list)                                   # chunk id -> existing questions, and how many are not templates
    for p in map(json.loads, open(mq.OUT_DIR / "qa_raw.jsonl", encoding="utf-8")):
        asked[p["chunk_id"]].append(p)
    todo = [(cid, ps) for cid, ps in asked.items() if any(p["source"] != "template" for p in ps)
            and not (mq.CACHE / f"{cid}.zmore.json").exists()][:limit]
    def one(job):
        """Ask for one chunk; returns (chunk id, valid pairs, number dropped, how many were asked) or (chunk id, error)."""
        cid, ps = job
        c = chunks[cid]
        n = min(max(2, 2 * sum(p["source"] != "template" for p in ps)), 16)
        prompt = PROMPT.format(angles=ANGLES, n=n, doc_title=c["doc_title"], section=c["section"], text=c["text"],
                               existing="\n".join(f"- {p['question']}" for p in ps))
        items = None
        for model in [m for m in models if m not in dead]:        # first model that still has quota and answers
            try:
                raw = mq.ask(model, prompt)
                raw = raw.split("</thought>")[-1]                  # some models put their reasoning in the reply
                items = mq.parse_json_array(raw)
                break
            except mq.DailyQuota:
                dead.add(model)
                print(f"  {model}: daily quota used up, skipping it from now on", flush=True)
            except (ValueError, json.JSONDecodeError, RuntimeError, httpx.HTTPError):
                continue
        if items is None:
            return cid, "quota" if len(dead) == len(models) else "no usable reply"
        seen, good, dropped = {mq.norm(p["question"]) for p in ps}, [], 0
        for p in items:
            reason = mq.check_pair(p, c["text"])
            if not reason and mq.norm(p["question"]) in seen:
                reason = "duplicate question"
            if reason:
                dropped += 1
                continue
            seen.add(mq.norm(p["question"]))
            good.append({**p, "generator": "gemini-more", "model": model})
        return cid, good, dropped, n

    from concurrent.futures import ThreadPoolExecutor
    kept = dropped = 0
    with ThreadPoolExecutor(max_workers=3) as pool:               # the calls are independent: three at a time
        for k, res in enumerate(pool.map(one, todo), 1):
            if isinstance(res[1], str):
                print(f"[{k}/{len(todo)}] {res[0]}: skipped ({res[1]})", flush=True)
                if res[1] == "quota":
                    print("daily quota reached; run the same command again after it resets")
                    pool.shutdown(cancel_futures=True)
                    break
                continue
            cid, good, d, n = res
            (mq.CACHE / f"{cid}.zmore.json").write_text(json.dumps(good, ensure_ascii=False), encoding="utf-8")
            kept += len(good)
            dropped += d
            print(f"[{k}/{len(todo)}] {cid}: asked {n}, kept {len(good)}", flush=True)
    print(f"kept {kept} new pairs, dropped {dropped} that failed the checks")


if __name__ == "__main__":
    main()
