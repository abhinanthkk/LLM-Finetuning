"""Hand-verification helper for tables.
  python scripts/gold_tables.py draft   -> data/gold/drafts/<doc>__Table_X.Y.json (Docling's raw grid + page numbers)
                                           and data/gold/pages/<doc>_p<N>.png to compare against.
  python scripts/gold_tables.py check   -> every gold table in data/gold/tables.json: shape is rectangular and every
                                           number appears in the text of its PDF pages.
Verified tables go in data/gold/tables.json (same format as the existing Table 2.3 entry); extract.py swaps them in."""
import json
import re
import sys
from pathlib import Path

import pymupdf
from docling_core.types.doc import DoclingDocument

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"
clean = lambda s: re.sub(r"\s+", " ", s).strip()


def pdf_of(short):
    return next((ROOT / "OGMP docs").glob(f"*OGMP-{short}_CCAC.pdf"))


def draft():
    (GOLD / "drafts").mkdir(parents=True, exist_ok=True)
    (GOLD / "pages").mkdir(exist_ok=True)
    for cache in sorted((ROOT / "data" / "docling_cache").glob("*.json")):
        short, doc = cache.stem, DoclingDocument.load_from_json(cache)
        tables, last = {}, None
        for it, _ in doc.iterate_items():
            if it.label.value != "table":
                continue
            cap = clean(it.caption_text(doc))
            m = re.match(r"Table \d+\.\d+", cap)
            key = m.group(0) if m else last           # a table without a caption continues the previous one
            if key is None:
                continue
            last = key
            t = tables.setdefault(key, {"caption": cap, "pages": [], "header_rows": 0, "grid": []})
            t["pages"] += [p.page_no for p in it.prov]
            t["header_rows"] = t["header_rows"] or sum(all(c.column_header for c in r) for r in it.data.grid)
            t["grid"] += [[clean(c.text) for c in r] for r in it.data.grid]
        pdf = pymupdf.open(pdf_of(short))
        for key, t in tables.items():
            t["pages"] = sorted(set(t["pages"]))
            for p in t["pages"]:
                png = GOLD / "pages" / f"{short}_p{p}.png"
                if not png.exists():
                    pdf[p - 1].get_pixmap(dpi=110).save(png)
            name = f"{short}__{key.replace(' ', '_')}.json"
            (GOLD / "drafts" / name).write_text(json.dumps({"key": f"{short}|{key}", **t}, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"{short:36s} {key:11s} pages {t['pages']}  {len(t['grid'])} grid rows")


def check():
    gold = json.loads((GOLD / "tables.json").read_text(encoding="utf-8"))
    bad = 0
    for key, g in gold.items():
        short, _ = key.split("|")
        pdf = pymupdf.open(pdf_of(short))
        text = " ".join(p.get_text() for p in pdf).replace(",", "")
        width = len(g["header"])
        wrong_shape = [r for r in g["rows"] if len(r) != width]
        missing = sorted({n for r in g["rows"] for c in r for n in re.findall(r"\d+(?:\.\d+)?", c) if n not in text})
        ok = not wrong_shape and not missing
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {key:45s} {len(g['rows']):3d} rows"
              + (f"  ragged rows: {len(wrong_shape)}" if wrong_shape else "") + (f"  numbers not in PDF: {missing}" if missing else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    {"draft": draft, "check": check}[sys.argv[1]]()
