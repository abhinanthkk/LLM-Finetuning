"""Rewrites each short answer as a 50-100 word answer using only its source chunk (Gemini), keeping every number
checkable; writes data/qa/long_answers.json {pair id: answer}. Resumable. Usage: expand_answers.py MODEL [--limit N]"""
import json, os, re, sys
from pathlib import Path
import httpx
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
load_dotenv(ROOT / ".env")
import make_qa

OUT = ROOT / "data/qa/long_answers.json"
PROMPT = """You expand short answers about methane emissions in oil and gas (OGMP technical guidance) into complete answers.
For each item write ONE answer of 55 to 95 words that:
- starts by directly answering the QUESTION and keeps every fact and number of the SHORT ANSWER;
- then adds relevant context, conditions, reasons or related values taken ONLY from the SOURCE text;
- never adds a fact, number or name that is not in the SOURCE; never mentions "the passage", "the text" or "the source";
- is plain sentences in one paragraph (no lists, no markdown).
Return only a JSON object mapping each item id to its answer.

{items}"""
nums = lambda s: set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))


def ok(ans, pair, chunk):
    n = len(ans.split())
    return 50 <= n <= 110 and nums(ans) <= nums(chunk) | nums(pair["question"]) and nums(pair["answer"]) <= nums(ans)


def main():
    model = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    pairs = [json.loads(l) for l in open(ROOT / "data/qa/qa_raw.jsonl", encoding="utf-8")]
    chunks = {c["id"]: c["text"] for c in map(json.loads, open(ROOT / "data/chunks.jsonl", encoding="utf-8"))}
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [p for p in pairs if p["id"] not in done][:limit]
    client = httpx.Client(base_url=make_qa.BASE_URL, timeout=300,
                          headers={"Authorization": f"Bearer {os.environ['GEMINI_API_KEY']}"})
    for k in range(0, len(todo), 25):
        group = todo[k:k + 25]
        text = "\n\n".join(f"ITEM {p['id']}\nQUESTION: {p['question']}\nSHORT ANSWER: {p['answer']}\nSOURCE: {chunks[p['chunk_id']]}" for p in group)
        raw = make_qa.call_llm(client, model, PROMPT.format(items=text))
        try:
            got = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        except json.JSONDecodeError:                           # malformed reply: leave this batch for the next pass
            print(f"batch {k // 25}: unreadable reply, skipped", flush=True)
            continue
        good = {p["id"]: got[p["id"]].strip() for p in group if isinstance(got.get(p["id"]), str) and ok(got[p["id"]], p, chunks[p["chunk_id"]])}
        done.update(good)
        OUT.write_text(json.dumps(done, indent=0, ensure_ascii=False))
        print(f"batch {k // 25}: {len(good)}/{len(group)} accepted; total {len(done)}", flush=True)


if __name__ == "__main__":
    main()
