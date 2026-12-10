"""Rewrites each short answer as a 50-100 word answer using only its source chunk (Gemini), keeping every number
checkable; writes data/qa/long_answers.json {pair id: answer}. Resumable. Usage: expand_answers.py MODEL[,MODEL...] [--limit N] [--v2]. With several models, one whose free daily
quota runs out is skipped for the rest of the run (each model has its own quota)."""
import json, os, re, sys
from pathlib import Path
import httpx
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
load_dotenv(ROOT / ".env")
import make_qa

V2 = "--v2" in sys.argv                                        # v2: held-out evidence removed from the source, stricter on-topic rule
OUT = ROOT / ("data/qa/long_answers_v2.json" if V2 else "data/qa/long_answers.json")
PROMPT = """You expand short answers about methane emissions in oil and gas (OGMP technical guidance) into complete answers.
For each item write ONE answer of 55 to 95 words that:
- starts by directly answering the QUESTION and keeps every fact and number of the SHORT ANSWER;
- then adds relevant context, conditions, reasons or related values taken ONLY from the SOURCE text;
- never adds a fact, number or name that is not in the SOURCE; never mentions "the passage", "the text" or "the source";
- is plain sentences in one paragraph (no lists, no markdown).
{extra}Return only a JSON object mapping each item id to its answer.

{items}"""
nums = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))


STRICT = """- every added sentence must stay about THIS question's item (its purpose, conditions, scope, how it is used, or related
  values for the same item); do not describe other items or other table rows as if they answered the question;
- the answer MUST be at least 55 words: if the source says little about the item, use the surrounding details of the same
  section that explain it, without drifting to other topics.
"""


def held_out():
    """({chunk id: [evidence text]}, {ids}) of the held-out pairs (unseen test + new held-out): these facts must not reach the training answers."""
    raw = {p["id"]: p for p in map(json.loads, open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8"))}
    frozen = json.loads((ROOT / "data/qa/split_frozen.json").read_text(encoding="utf-8"))
    ids = {b for b, v in frozen.items() if v["split"] == "test_unseen"} | {b for b, p in raw.items() if p.get("holdout")}
    out = {}
    for b in ids:
        out.setdefault(raw[b]["chunk_id"], []).append(raw[b]["evidence"])
    return out, ids


def ok(ans, pair, chunk):
    n = len(ans.split())
    return 50 <= n <= 110 and nums(ans) <= nums(chunk) | nums(pair["question"]) and nums(pair["answer"]) <= nums(ans)


def main():
    models, dead, fails = sys.argv[1].split(","), set(), {}
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    pairs = [json.loads(l) for l in open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8")]
    chunks = {c["id"]: c["text"] for c in map(json.loads, open(ROOT / "data/chunks.jsonl", encoding="utf-8"))}
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    held, unseen = held_out() if V2 else ({}, set())
    for c, evs in held.items():                                # remove each held-out evidence from the chunk the OTHER pairs are expanded from
        sents = re.split(r"(?<=[.!?])\s+|\n", chunks[c])      # whole sentences go: a figure description packs several facts in one sentence
        chunks[c + "#masked"] = " ".join(x for x in sents if not any(e.strip(" .;") in x or x.strip(" .;") in e for e in evs if x.strip()))
    src = lambda p: chunks[p["chunk_id"] + "#masked"] if p["chunk_id"] in held and p["id"] not in unseen else chunks[p["chunk_id"]]
    todo = [p for p in pairs if p["id"] not in done][:limit]
    for k in range(0, len(todo), 25):
        group = todo[k:k + 25]
        text = "\n\n".join(f"ITEM {p['id']}\nQUESTION: {p['question']}\nSHORT ANSWER: {p['answer']}\nSOURCE: {src(p)}" for p in group)
        raw = None
        for model in [m for m in models if m not in dead]:        # first model that still has quota and answers
            try:
                raw = make_qa.ask(model, PROMPT.format(items=text, extra=STRICT if V2 else "")).split("</thought>")[-1]
                fails[model] = 0
                break
            except make_qa.DailyQuota:
                dead.add(model)
                print(f"{model}: daily quota used up, skipping it from now on", flush=True)
            except (RuntimeError, httpx.HTTPError):
                fails[model] = fails.get(model, 0) + 1
                if fails[model] >= 3:                              # a model that keeps failing is skipped for the rest of the run
                    dead.add(model)
                    print(f"{model}: failed 3 times in a row, skipping it from now on", flush=True)
                continue
        if raw is None:
            print("no model with quota left: run the same command again later (finished answers are kept)")
            break
        try:
            got = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
            got = {k.removeprefix("ITEM ").strip(): v for k, v in got.items()}      # the model sometimes echoes the "ITEM " label
        except json.JSONDecodeError:                           # malformed reply: leave this batch for the next pass
            print(f"batch {k // 25}: unreadable reply, skipped", flush=True)
            continue
        good = {p["id"]: got[p["id"]].strip() for p in group if isinstance(got.get(p["id"]), str) and ok(got[p["id"]], p, src(p))}
        done.update(good)
        OUT.write_text(json.dumps(done, indent=0, ensure_ascii=False))
        print(f"batch {k // 25}: {len(good)}/{len(group)} accepted; total {len(done)}", flush=True)


if __name__ == "__main__":
    main()
