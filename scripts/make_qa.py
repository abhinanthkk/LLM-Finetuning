"""Creates the question-answer pairs (data/qa/qa_raw.jsonl): look-up pairs built from table rows, and pairs written
from the prose by a language model; every pair must quote its evidence from the document."""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=ROOT / ".env"):
    """Read KEY=value lines from the project's private .env file into the environment (if not already set)."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip().removeprefix("export ").strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


load_env()
CHUNKS, OUT_DIR = ROOT / "data" / "chunks.jsonl", ROOT / "data" / "qa"
CACHE = OUT_DIR / "cache"
BASE_URL = os.environ.get("QA_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
TYPES = {"definition", "lookup", "quantification", "mitigation", "why", "comparison"}
TABLE_ROW = re.compile(r"^(Table \d+\.\d+): (.+?): (.+)$")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def norm(s):
    """Whitespace and quote-style insensitive form, for checking that a quote is verbatim."""
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def snap(ev, text):
    """The chunk's own spelling of a quote that matches it up to case, spacing, quote and dash style, so that stored
    evidence is exactly what the chunk says (split_final.py compares evidence as raw text)."""
    table = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"})
    out, idx = [], []
    for i, ch in enumerate(text):
        ch = ch.translate(table).lower()
        if ch.isspace():
            if out and out[-1] == " ":
                continue
            ch = " "
        out.append(ch); idx.append(i)
    n = norm(ev)
    k = "".join(out).find(n)
    return text[idx[k]: idx[k + len(n) - 1] + 1] if k >= 0 else ev


def numbers(s):
    """Every number in a text, commas removed ("1,000" -> "1000"), for the answer-vs-evidence check."""
    return {n.replace(",", "") for n in NUMBER.findall(s)}


def split_caption(rest):
    """'Caption (Source: API): Service: X; ...' -> ('Caption (Source: API)', 'Service: X; ...'): the caption
    ends at the first ': ' outside parentheses (captions can contain colons)."""
    depth = 0
    for i, ch in enumerate(rest):
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and rest.startswith(": ", i):
            return rest[:i], rest[i + 2:]
    return None, None


def parse_row(line):
    """'Table 2.3: Caption: Service: X; Component: Y; EF (scf/h): 4.9.' -> ('Table 2.3', 'Caption', [(field, value)])"""
    m = re.match(r"^(Table \d+\.\d+): (.+)$", line.rstrip("."))
    if not m:
        return None
    caption, body = split_caption(m.group(2))
    if not caption:
        return None
    fields = []
    for part in body.split("; "):
        if ": " not in part:
            return None                                # unlabelled values (multi-level header): don't guess
        k, v = part.split(": ", 1)
        fields.append((k.strip(), v.strip()))
    return m.group(1), caption, fields


def is_value(v):
    """True for a table value: a number with optional $, %, ~ or a range like "10 to 40"; anything else is a label."""
    return bool(re.fullmatch(r"[$<>~≈±-]?\s*\d[\d,]*(?:\.\d+)?\s*%?(?:\s*(?:-|to)\s*\d[\d,]*(?:\.\d+)?%?)?", v))


def stem(field):
    """Column name without its unit in brackets: "Emission Factor (scf/h)" -> "Emission Factor"."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", field).strip()


# tables that can't be phrased as one question (2.5: correlation formulas); their content still reaches the model
# through the prose pairs. 2.7 and 3.3 have clean multi-level headers since the gold tables replaced Docling's.
SKIP_TABLES = {"Table 2.5"}


def drop_ambiguous(pairs):
    """Drop template pairs whose table + row label occurs more than once with different values (Table 1.5 lists
    'Invalco CTU, Pump' five times): the same question would have contradictory answers."""
    key = lambda p: p["answer"].rsplit(" is ", 1)[0]          # 'According to OGMP Table 1.5 (...), the rate for X
    answers = {}
    for p in pairs:
        answers.setdefault(key(p), set()).add(p["answer"])
    return [p for p in pairs if len(answers[key(p)]) == 1], sum(len(a) for a in answers.values() if len(a) > 1)


def template_pairs(chunk):
    """One look-up question per numeric table row in the chunk; the answer copies the row's values exactly."""
    pairs, seen = [], set()
    topic = re.sub(r"^Number \d+:\s*", "", chunk["doc_title"])
    for line in chunk["text"].split("\n"):
        row = parse_row(line)
        if not row:
            continue
        table, caption, fields = row
        keys = [(k, v) for k, v in fields if not is_value(v) and re.search(r"[A-Za-z]", v)]
        vals = [(k, v) for k, v in fields if is_value(v)]
        if not keys or not vals or any(len(v) > 80 for _, v in keys):
            continue                                   # descriptive rows (configuration tables) go to the LLM
        if table in SKIP_TABLES or any(re.search(r"E-0|x \(SV\)", v) for _, v in keys):
            continue
        # footnote letter left after a label ('controller vents A'); not after 'Option'/'Type'/'Level'
        subject = ", ".join(re.sub(r"(?<!Option)(?<!Type)(?<!Level)(?<=[a-z]) [A-C]$", "", v) for _, v in keys)
        words = [k.split() for k, _ in vals]
        common = []                                      # the words every value column starts with (a prefix, not every position that happens to agree)
        for w in (zip(*words) if len(vals) > 1 else []):
            if len(set(w)) > 1:
                break
            common.append(w[0])
        stems = {stem(k) for k, _ in vals}
        if len(common) >= 2 and len(stems) > 1:   # "Methane Emissions Factor scm/event", "... scf/event"
            what = re.sub(r"\s+for$", "", " ".join(common))          # 'Emission Factor (g/h/component) for' + '3 g/h Leak Definition'
            rest = lambda k: " ".join(k.split()[len(common):]).strip("()")
            # a column that starts with a number (a leak definition) goes before its value, so '3 g/h Leak Definition: 0.019' is not read as two numbers
            answer_vals = "; ".join(f"{rest(k)}: {v}" if re.match(r"\d", rest(k)) else f"{v} {rest(k)}" for k, v in vals)
        elif len(stems) == 1:          # one quantity in several units: "4.9 scf/hour/component; 0.14 scm/hour/component"
            what = stems.pop()
            unit = lambda k: (re.search(r"\((.*)\)", k) or [None, ""])[1]
            answer_vals = "; ".join(f"{v} {unit(k)}".strip() for k, v in vals)
        else:                        # different quantities: "Implementation Costs: $12,500; Annual Costs: ..."
            what = " and ".join(stem(k) for k, _ in vals)
            answer_vals = "; ".join(f"{k}: {v}" for k, v in vals)
        what = re.sub(r"\b(.{4,}?) \1\b", r"\1", what)            # 'emission factor emission factor'
        what = " ".join(w if re.search(r"[A-Z].*[A-Z0-9]|\d", w) else w.lower() for w in what.split())  # keep CH4, THC
        # rotate phrasings so the model doesn't learn a single question pattern; every phrasing names the table,
        # because the same row label can appear in two tables with different units (e.g. Tables 7.2 and 7.3)
        h = int(hashlib.md5(line.encode()).hexdigest(), 16) % 3      # same phrasing for the same row on every run
        question = [f"What is the {what} for {subject} in OGMP {table} ({topic})?",
                    f"According to OGMP {table} ({caption}), what is the {what} for {subject}?",
                    f"For {subject}, what {what} does OGMP {table} of the {topic} guidance give?"][h]
        answer_vals = answer_vals.replace("/ ", "/")              # 'scm/minute/ compressor' -> 'scm/minute/compressor'
        answer = f"According to OGMP {table} ({caption}), the {what} for {subject} is {answer_vals}."
        if question in seen:
            continue
        seen.add(question)
        pairs.append({"chunk_id": chunk["id"], "doc": chunk["doc"], "section": chunk["section"], "type": "lookup",
                      "source": "template", "question": question, "answer": answer, "evidence": line.strip()})
    return pairs


RULES = """You are writing training data for a question-answering assistant for oil and gas engineers.
The assistant answers questions about methane emissions using the OGMP (Oil & Gas Methane Partnership)
technical guidance documents.

Rules:
1. Every answer must be fully supported by its PASSAGE. No outside knowledge.
2. Each question must make sense on its own, without the passage: name the equipment or emission source
   (for example "for glycol dehydrators", "for centrifugal compressors with wet seals").
3. Mix question types: definition, quantification (how emissions are estimated), mitigation, why, comparison.
   Only make a comparison question when the passage itself states the comparison.
4. Answers: 1 to 4 sentences, specific, in your own words, but copy every number and unit exactly.
5. "evidence" must be copied VERBATIM from the passage: one sentence or clause (at most 50 words)
   that supports the answer. Every number in the answer must appear in the evidence.
6. Do not ask about document codes, dates, footnotes, citations or webinars.
7. Do not ask two questions about the same fact.
"""
PAIR = '{"type": "definition|quantification|mitigation|why|comparison|lookup", "question": "...", "answer": "...", "evidence": "..."}'
PROMPT = RULES + """
Write {n} question-answer pairs from the PASSAGE below.
Return only a JSON array, no other text:
[""" + PAIR.replace("{", "{{").replace("}", "}}") + """]

DOCUMENT: {doc_title}
SECTION: {section}
PASSAGE:
{text}"""
BATCH_PROMPT = RULES + """
Below are several PASSAGES, each with an ID. For EACH passage, write the number of question-answer pairs
it asks for, using only that passage. Return only a JSON object mapping each passage ID to its array:
{{"<ID>": [""" + PAIR.replace("{", "{{").replace("}", "}}") + """, ...], ...}}

{passages}"""


class DailyQuota(Exception):
    """The API's free daily request limit is used up: stop now, rerun after it resets."""
    pass


def prose_of(chunk):
    """Chunk text without table-row sentences (those are covered by templates and are where models err)."""
    return "\n".join(l for l in chunk["text"].split("\n") if not TABLE_ROW.match(l)).strip()


NIM_URL = "https://integrate.api.nvidia.com/v1"
_CLIENTS = {}


def ask(model, prompt):
    """call_llm for either service: "nim:<model>" goes to NVIDIA's endpoint (NVIDIA_API_KEY), any other name to Gemini."""
    nim = model.startswith("nim:")
    if nim not in _CLIENTS:
        url, key = (NIM_URL, os.environ.get("NVIDIA_API_KEY")) if nim else (BASE_URL, os.environ.get("QA_API_KEY") or os.environ.get("GEMINI_API_KEY"))
        _CLIENTS[nim] = httpx.Client(base_url=url, timeout=180 if nim else 300, headers={"Authorization": f"Bearer {key}"})   # a hung NVIDIA call must not stall a long run
    # NVIDIA's big models think silently before answering (thousands of tokens, minutes per batch); a grading or
    # rewriting job does not need that, so thinking is switched off
    return call_llm(_CLIENTS[nim], model.removeprefix("nim:"), prompt,
                    extra={"chat_template_kwargs": {"enable_thinking": False}} if nim else None)


def call_llm(client, model, prompt, retries=6, extra=None):
    """Send one prompt to the chat endpoint and return the reply text; waits and retries when busy or offline."""
    for attempt in range(retries):
        try:
            r = client.post("/chat/completions", json={"model": model, "temperature": 0.2, **(extra or {}),
                                                       "messages": [{"role": "user", "content": prompt}]})
            if r.status_code == 429 and "PerDay" in r.text:
                raise DailyQuota(r.text)
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(60, 5 * 2 ** attempt)
                print(f"    HTTP {r.status_code}, retrying in {wait}s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""       # a reasoning model can return no content
        except httpx.TransportError as e:
            time.sleep(5 * 2 ** attempt)
            print(f"    network error {e!r}, retrying")
    raise RuntimeError("LLM call failed after retries")


def parse_json_array(text):
    """The JSON array inside a model reply, ignoring ```json fences and any text around it."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("["), text.rfind("]")
    return json.loads(text[start:end + 1])


def check_pair(p, chunk_text):
    """Return None if the pair is usable, else the reason it is dropped."""
    if not isinstance(p, dict) or not all(isinstance(p.get(k), str) and p[k].strip()
                                          for k in ("type", "question", "answer", "evidence")):
        return "missing field"
    if p["type"] not in TYPES:
        return "bad type"
    if norm(p["evidence"]) not in norm(chunk_text):
        return "evidence not verbatim in chunk"
    if not numbers(p["answer"]) <= numbers(p["evidence"]):
        return "answer number not in evidence"
    if len(p["answer"].split()) > 120:
        return "answer too long"
    return None


def wants_llm(chunk):
    """Only chunks with at least 60 words of prose get prose pairs."""
    return len(prose_of(chunk).split()) >= 60


def n_pairs(chunk):
    """How many pairs a chunk should have: one per about 60 tokens (at least 3), 8 for a figure and 4 for an equation."""
    if "-fig-equation-" in chunk["id"]:
        return 4
    return 8 if "-fig-" in chunk["id"] else max(3, round(chunk["n_tokens"] / 60))


def fill_cache(client, model, chunks, per_call):
    """Ask the LLM for every chunk that has no cached answer yet, per_call chunks per request.
    Returns False if the daily quota ran out (run again later: finished chunks are kept)."""
    todo = [c for c in chunks if wants_llm(c) and not (CACHE / f"{c['id']}.json").exists()]
    print(f"LLM: {len(todo)} chunks to generate, {per_call} per request -> {-(-len(todo) // per_call)} requests")
    for k in range(0, len(todo), per_call):
        group = todo[k:k + per_call]
        try:
            if len(group) == 1:
                c = group[0]
                prompt = PROMPT.format(n=n_pairs(c), doc_title=c["doc_title"], section=c["section"], text=prose_of(c))
                raw = call_llm(client, model, prompt)
                try:
                    parse_json_array(raw)
                except (ValueError, json.JSONDecodeError):
                    raw = call_llm(client, model, prompt + "\n\nReturn ONLY the JSON array.")
                (CACHE / f"{c['id']}.json").write_text(raw, encoding="utf-8")
            else:
                passages = "\n\n".join(
                    f"=== ID: {c['id']} | write {n_pairs(c)} pairs | DOCUMENT: {c['doc_title']} | "
                    f"SECTION: {c['section']}\nPASSAGE:\n{prose_of(c)}" for c in group)
                prompt = BATCH_PROMPT.format(passages=passages)
                obj = None
                for extra in ("", "\n\nReturn ONLY the JSON object."):
                    raw = call_llm(client, model, prompt + extra)
                    try:
                        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                        obj = json.loads(text[text.find("{"):text.rfind("}") + 1])
                        break
                    except (ValueError, json.JSONDecodeError):
                        continue
                for c in group:                          # chunks missing from the reply are retried next run
                    if obj and isinstance(obj.get(c["id"]), list):
                        (CACHE / f"{c['id']}.json").write_text(json.dumps(obj[c["id"]], ensure_ascii=False), encoding="utf-8")
        except DailyQuota:
            left = len(todo) - k
            print(f"\nDaily quota reached for {model}: {left} chunks still to generate. "
                  f"Run the same command again after the quota resets (finished chunks are cached).")
            return False
        print(f"  request {k // per_call + 1}: {', '.join(c['id'] for c in group)}", flush=True)
    return True


def cached_llm_pairs(chunks, drops):
    """All cached LLM pairs, each attached to the chunk of its document that contains its evidence verbatim.
    Matching by evidence rather than by cache file name keeps pairs valid when re-extraction moves chunk
    boundaries (and with them the chunk ids)."""
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc"], []).append((c, norm(c["text"])))
    out, seen = [], set()
    for f in sorted(CACHE.glob("*.json")):
        doc = next((d for d in by_doc if f.stem.startswith(d)), "")       # file names start with the document id
        try:
            items = parse_json_array(f.read_text(encoding="utf-8"))
        except (ValueError, json.JSONDecodeError):
            drops["unparseable JSON (chunk)"] += 1
            continue
        for p in items:
            ev = norm(p.get("evidence", "")) if isinstance(p, dict) else ""
            home = next((c for c, t in by_doc.get(doc, []) if ev and ev in t), None)
            reason = check_pair(p, home["text"]) if home else "evidence not verbatim in chunk"
            if not reason and norm(p["question"]) in seen:
                reason = "duplicate question"
            if reason:
                drops[reason] += 1
                continue
            seen.add(norm(p["question"]))
            out.append({"chunk_id": home["id"], "doc": home["doc"], "section": home["section"], "type": p["type"],
                        "source": "llm", "generator": p.get("generator", "gemini"), "kind": p.get("kind"), "holdout": bool(p.get("holdout")),
                        "question": p["question"].strip(), "answer": p["answer"].strip(),
                        "evidence": snap(p["evidence"], home["text"]).strip()})
    covered = {p["chunk_id"] for p in out}
    drops["prose chunk without LLM pairs"] += sum(1 for c in chunks if wants_llm(c) and c["id"] not in covered)
    return out


def self_check():
    """Small known cases for the template builder and the pair checks; runs at every start."""
    line = ("Table 2.3: Onshore Operations Methane Emission Factors: Service: All Components – Gas Service; "
            "Component: Valve; Leaker Emission Factor (scf/hour/component): 4.9; "
            "Leaker Emission Factor (scm/hour/component): 0.14.")
    chunk = {"id": "t-00", "doc": "TGD2", "section": "s", "doc_title": "Number 2: Fugitive Component and Equipment Leaks",
             "text": line}
    assert split_caption("Factors (Source: API): Source: Venting; EF: 2") == ("Factors (Source: API)", "Source: Venting; EF: 2")
    p = template_pairs(chunk)[0]
    assert "4.9 scf/hour/component; 0.14 scm/hour/component" in p["answer"], p["answer"]
    assert "All Components – Gas Service, Valve" in p["question"] and "Table 2.3" in p["question"], p["question"]
    a = dict(chunk_id="x", answer="According to OGMP Table 1.5 (T), the rate for Invalco CTU, Pump is 8.07 scm/hr.")
    b = dict(a, answer=a["answer"].replace("8.07", "15.28"))
    assert drop_ambiguous([a, b, dict(a, answer=a["answer"].replace("CTU", "CTS"))])[1] == 2
    ok = {"type": "why", "question": "q", "answer": "It is 4.9.", "evidence": "Valve; Leaker"}
    assert check_pair(dict(ok, evidence="Leaker Emission Factor (scf/hour/component): 4.9"), line) is None
    t27 = dict(chunk, text="Table 2.7: Leaks: Component Type: Valves; Emission Factor Type: leak; Emission Factor (g/h/component) for 3 g/h Leak Definition: 55; "
                           "Emission Factor (g/h/component) for 6 g/h Leak Definition: 73.")
    assert "3 g/h Leak Definition: 55; 6 g/h Leak Definition: 73" in template_pairs(t27)[0]["answer"], template_pairs(t27)[0]["answer"]
    assert snap("table 2.3 – x", "A  Table 2.3 - X, y") == "Table 2.3 - X"          # dash, case and spacing follow the chunk
    assert check_pair(dict(ok, evidence="Valve; Leaker"), line) == "answer number not in evidence"
    assert check_pair(dict(ok, evidence="not in the text"), line) == "evidence not verbatim in chunk"


def kind_of(pair, chunk):
    """What the pair is about: 'table' (a table row), 'equation', 'diagram' or 'photo' (a figure), or 'text'."""
    if pair.get("kind") in ("diagram", "photo", "equation", "text", "table"):
        return pair["kind"]                                            # a pair written for a figure says what it is about
    if pair["source"] == "template" or pair["evidence"].startswith("Table "):
        return "table"
    if "-fig-equation-" in chunk["id"]:
        return "equation"
    m = re.match(r"(.+)-fig-(.+)-p(\d+)$", chunk["id"])
    if m:
        figs = json.loads((ROOT / "data/figures/descriptions.json").read_text(encoding="utf-8"))
        return figs.get(f"{m.group(1)}-p{m.group(3)}-{m.group(2)}", {}).get("visual", "diagram")
    return "text"


def main():
    """Generate or load pairs for every chunk, check them, and write data/qa/qa_raw.jsonl with a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model id, e.g. from --list-models")
    ap.add_argument("--limit", type=int, help="only the first N chunks (for a test run)")
    ap.add_argument("--templates-only", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--per-call", type=int, default=1, help="chunks per LLM request (fewer requests, same checks)")
    ap.add_argument("--from-cache", action="store_true", help="no API calls: build pairs from cached answers only")
    args = ap.parse_args()
    self_check()

    client = None
    if not args.templates_only and not args.from_cache:
        key = os.environ.get("QA_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("No key found. Put GEMINI_API_KEY=... in /home/abee/usecase/.env, or use --templates-only.")
        client = httpx.Client(base_url=BASE_URL, timeout=180, headers={"Authorization": f"Bearer {key}"})
        if args.list_models:
            r = client.get("/models"); r.raise_for_status()
            print("\n".join(sorted(m["id"].removeprefix("models/") for m in r.json()["data"])))
            return
        if not args.model:
            sys.exit("Pass --model (see --list-models).")

    chunks = [json.loads(l) for l in open(CHUNKS, encoding="utf-8")][:args.limit]
    CACHE.mkdir(parents=True, exist_ok=True)
    drops, pairs = Counter(), []
    complete = fill_cache(client, args.model, chunks, args.per_call) if client else True
    # table-row pairs, then the cached prose pairs, each re-checked against its chunk
    templates, n_ambiguous = drop_ambiguous([p for c in chunks for p in template_pairs(c)])
    drops["ambiguous table row (same label, different values)"] += n_ambiguous
    llm = cached_llm_pairs(chunks, drops) if not args.templates_only else []
    for i, c in enumerate(chunks, 1):
        got = [p for p in templates + llm if p["chunk_id"] == c["id"]]
        got.sort(key=lambda p: p.get("generator") == "gemini-more")     # extra questions are numbered last: ids of existing pairs never move
        for j, p in enumerate(got, 1):
            pairs.append({"id": f"{c['id']}-q{j:02d}", **p, "kind": kind_of(p, c)})
        print(f"[{i}/{len(chunks)}] {c['id']}: {len(got)} pairs", flush=True)

    out = OUT_DIR / ("qa_raw.jsonl" if not args.limit else "qa_sample.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(pairs)} pairs to {out.relative_to(ROOT)}")
    print("by source:", dict(Counter(p.get("generator", p["source"]) for p in pairs)))
    print("by type:  ", dict(Counter(p["type"] for p in pairs)))
    print("by doc:   ", dict(Counter(p["doc"] for p in pairs)))
    print("dropped:  ", dict(drops) or "none")
    if not complete:
        print("INCOMPLETE: some chunks have no LLM pairs yet (see 'chunk not generated yet').")


if __name__ == "__main__":
    main()
