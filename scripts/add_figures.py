"""Adds one chunk per described figure to data/chunks.jsonl (after extract.py), so the question-answer step can read
what the diagrams and photos show. Running it again replaces the figure chunks instead of adding them twice."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks.jsonl"


def main():
    """Append a chunk for every accepted description in data/figures/descriptions.json."""
    chunks = [c for c in map(json.loads, open(CHUNKS, encoding="utf-8")) if "-fig-" not in c["id"]]
    titles = {c["doc"]: c["doc_title"] for c in chunks}
    figures = {f["id"]: f for f in json.load(open(ROOT / "data/figures/figures.json"))}
    added = 0
    for fid, d in json.load(open(ROOT / "data/figures/descriptions.json")).items():
        if d["status"] != "accepted":
            continue
        f = figures[fid]
        caption = re.sub(r"(?<=[A-Za-z)])\d{1,3}(,\d{1,3})*$", "", d["caption"])          # footnote numbers glued to the end
        text = f"[{caption}]\nFigure description: {d['description']}"
        chunks.append({"id": f"{f['doc']}-fig-{fid.rsplit('-', 1)[-1]}-p{f['page']}", "doc": f["doc"], "doc_title": titles[f["doc"]],
                       "section": caption, "pages": [f["page"]] + ([f["page2"]] if "page2" in f else []),
                       "n_tokens": len(text.split()) * 4 // 3, "text": text})
        added += 1
    with open(CHUNKS, "w", encoding="utf-8") as out:
        for c in chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{added} figure chunks added; {len(chunks)} chunks in total")


assert re.sub(r"(?<=[A-Za-z)])\d{1,3}(,\d{1,3})*$", "", "Exhibit A Control Loop39,40") == "Exhibit A Control Loop"
assert re.sub(r"(?<=[A-Za-z)])\d{1,3}(,\d{1,3})*$", "", "Figure 3.1: Typical Wet Seal Setup3") == "Figure 3.1: Typical Wet Seal Setup"

if __name__ == "__main__":
    main()
