"""Reads the OGMP PDFs with Docling and turns them into clean text chunks (data/chunks.jsonl) and a readable copy of
each document (data/extracted/): body text, headings, footnotes, captions and tables (one sentence per row). The
repeated page header is kept once per document; the "Page N of M" footer is dropped. Pictures and diagrams are not
read yet (their captions are kept)."""
import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "OGMP docs", ROOT / "data"
MAX_TOKENS, MIN_TOKENS = 500, 120      # chunk size in Qwen tokens

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
ntok = lambda s: len(tok(s)["input_ids"])


def clean(s):
    """Normalise unicode, turn bullet symbols into "-" and collapse repeated spaces."""
    s = unicodedata.normalize("NFKC", s).replace("•", "-").replace("", "-").replace("", "-")
    return re.sub(r"[ \t]+", " ", s).strip()


def is_number(v):
    """True for a cell that is a plain number, money or percentage (these are never copied down to empty cells)."""
    return bool(re.fullmatch(r"[$<>~±-]?\s*[\d.,]+\s*%?", v))


def drop_marker(cell):
    """Remove a footnote letter left after a label ('controller vents A'); 'Option A', 'Type B', 'Level A' stay."""
    cell = re.sub(r"(?<!Option)(?<!Type)(?<!Level)(?<=[a-z)”\"]) [A-C]$", "", cell)
    return re.sub(r"(?<!Option)(?<!Type)(?<!Level)(?<=[A-Za-z)])\s\d{1,2}$", "", cell).strip()     # 'Production (Well Pads) 17'


def drop_header_marker(h):
    """Footnote marks in a header: 'Service a' -> 'Service', 'EF (scf) b' -> 'EF (scf)', 'Factor A' / 'Factor 7' -> 'Factor'."""
    h = re.sub(r"\s+[a-c](?=\s|$)", "", h)
    h = re.sub(r"(?<=[a-z])\s+(?:[A-C]|\d{1,2})(?=\s*\()", "", h)          # 'Factor A (scm/h)' -> 'Factor (scm/h)'
    return re.sub(r"(?<=[a-z)])\s+[A-C]$", "", h).strip()                    # a trailing number is kept: it can be a real column value


def table_sentences(rows, header, caption, state=None, strip=True):
    """One sentence per data row: 'Caption: column: value; column: value.'
    - An empty LABEL cell inherits from the row above (merged cells); an empty NUMBER cell never does.
    - A row whose filled cells are all identical, or that has only its first cell filled, is a section heading
      ('Gas Transmission & Storage'): it is not a data row, and the rows under it are named 'Section – Row'.
    state = (previous row, current section), carried over for a table that continues on the next page."""
    prev, section = state or ([""] * len(header), "")
    out = []
    for row in rows:
        row = [drop_marker(c) if strip else c for c in row]          # gold cells are already clean: "Exhibit A" must keep its letter
        filled = [c for c in row if c]
        if len(row) > 1 and len(filled) >= 1 and (len(set(filled)) == 1 and (len(filled) > 1 or row[0])) and not is_number(filled[0]):
            section, prev = filled[0], [""] * len(header)       # heading row: Docling repeats a merged cell in every column
            continue
        row = [c if c else (prev[i] if i < len(prev) and not is_number(prev[i]) else "") for i, c in enumerate(row)]
        prev = row
        cells = list(row)
        if section and cells and cells[0] and cells[0] != section:
            cells[0] = f"{section} – {cells[0]}"
        pairs = [f"{h}: {v}" if h else v for h, v in zip(header, cells) if v]
        if len(pairs) > 1:                                       # a lone value is a spanning label, not a row
            out.append((f"{caption}: " if caption else "") + "; ".join(pairs) + ".")
    return out, (prev, section)


def table_parts(table):
    """(header, rows) of a Docling table. The header is the rows Docling flags as column headers, plus a following
    row without numbers when the header has merged (empty or repeated) cells: 'Methane Emission Factor' over
    '(scm/hour)' becomes 'Methane Emission Factor (scm/hour)'. Footnote marks are removed from it."""
    grid = [[clean(c.text) for c in row] for row in table.data.grid]
    flags = [all(c.column_header for c in row) for row in table.data.grid]
    n = next((i for i, f in enumerate(flags) if not f), len(grid)) or 1       # leading header rows, at least one
    merged = lambda row: any(not c for c in row) or any(a == b for a, b in zip(row, row[1:]))
    has_number = lambda row: any(re.search(r"\d", c) and is_number(c) for c in row)
    while n < len(grid) - 1 and merged(grid[n - 1]) and any(grid[n]) and not has_number(grid[n]) and n < 3:
        n += 1
    header = []
    for j in range(len(grid[0])):
        parts = []
        for r in grid[:n]:
            if r[j] and r[j] not in parts:
                parts.append(r[j])
        parts = [p for p in parts if not any(p != q and p in q for q in parts)]   # 'Factor' inside 'Factor (scm/h)': keep the longer
        header.append(drop_header_marker(" ".join(parts).replace("Classificatio n", "Classification")))   # word wrapped by the PDF cell
    return header, grid[n:]


def tidy_caption(text):
    """Caption without trailing footnote numbers ('... Devices 37'), with a space after 'Table 4.3:'."""
    text = re.sub(r"\s+\d{1,3}(,\d{1,3})*$", "", clean(text))
    text = re.sub(r"(?<!Option)(?<!Type)(?<!Level)(?<=[a-z)])\s+[A-C](,[A-C])*$", "", text)       # 'Rod Packing A,B,C'

    return re.sub(r"^(Table \d+\.\d+):(?=\S)", r"\1: ", text)


def header_words(pdf):
    """The words of the page header: the longest word sequence that at least half of the pages begin with (the
    first words in the top 130 pt of each page). It is the same on every page whatever way the lines wrap."""
    pages = []
    for pg in pymupdf.open(pdf):
        lines = sorted((ln["bbox"][1], ln["bbox"][0], clean("".join(s["text"] for s in ln["spans"])))
                       for b in pg.get_text("dict")["blocks"] for ln in b.get("lines", []) if ln["bbox"][1] < 130)
        pages.append(" ".join(t for _, _, t in lines if t).split())
    ref, need = pages[1] if len(pages) > 1 else pages[0], max(2, len(pages) // 2)
    for n in range(len(ref), 0, -1):                             # longest prefix shared by enough pages
        if sum(1 for w in pages if w[:n] == ref[:n]) >= need:
            return ref[:n]
    return []


def strip_header(text, words):
    """Remove the header from a text, also when Docling split it into pieces or glued it to a heading: every run of
    3 or more consecutive header words is removed, longest runs first (shorter runs stay: they are real words)."""
    toks = re.findall(r"\w+", " ".join(words))                 # real words only, punctuation does not count
    for k in range(len(toks), 2, -1):
        for i in range(len(toks) - k + 1):
            text = re.sub(rf"\b{r'\W*'.join(map(re.escape, toks[i:i + k]))}\b", " ", text, flags=re.I)
    return clean(text)


def doc_title(header):
    """The document title from the header text, e.g. 'Number 5: Glycol Dehydrators' or the Appendix A title."""
    m = re.search(r"(Number\s+\d+:?.*?|APPENDIX A:.*?)\s+(?:Modified|May)\b", header, re.S)
    assert m, f"no title found in header: {header[:80]!r}"
    return re.sub(r"^Number (\d+):?\s*", r"Number \1: ", re.sub(r"\s+", " ", m.group(1)).strip(" :"))


GOLD = json.loads((OUT / "gold" / "tables.json").read_text(encoding="utf-8")) if (OUT / "gold" / "tables.json").exists() else {}


def read_document(doc, words, short=""):
    """Walk a Docling document in reading order and return (title, sections), sections being a list of
    (heading, pages, text). The page header `words` are stripped wherever Docling put them, footers are dropped,
    footnotes are kept."""
    title = doc_title(" ".join(words))

    sections, heading, pages, buf, last_table, pending = [], "Introduction", set(), [], None, ""
    for it, _ in doc.iterate_items():
        label, page = it.label.value, (it.prov[0].page_no if it.prov else 0)
        if label == "picture":
            continue                                             # pictures are not read yet; captions are kept below
        if label == "table":
            header_row, rows = table_parts(it)
            first = [clean(c.text) for c in it.data.grid[0]]
            own, stale = tidy_caption(it.caption_text(doc)), pending
            caption = own or pending                                    # Docling sometimes leaves a caption unattached
            pending = ""
            num = lambda c: (re.match(r"Table \d+\.\d+", c) or [None])[0]
            if not own and last_table and num(stale) and num(stale) == num(last_table[1]):
                caption = ""                                         # Docling repeats the caption after the table: this page continues it
            # a table without caption continues the previous one when it has no header of its own: its first row is data
            # (it has numbers) or repeats the previous header
            continued = (not caption and last_table is not None and len(header_row) == len(last_table[0])
                         and (last_table[3] or any(is_number(c) for c in first) or header_row == last_table[0]))   # after a gold table: gold already holds every page
            if continued and last_table[3]:
                continue                                           # continuation of a table replaced by its verified version
            gold = GOLD.get(f"{short}|{(re.match(r'Table \d+\.\d+', caption) or re.match('x', 'x')).group(0)}")
            if gold:                                               # hand-verified rows replace Docling's (merged cells were split)
                header_row, rows, caption = gold["header"], gold["rows"], gold["caption"]
            state = None
            if continued:
                if any(is_number(c) for c in first):
                    rows = [first] + rows                          # the first row is data, not a header
                elif rows and [clean(c) for c in rows[0]] == last_table[0]:
                    rows = rows[1:]
                header_row, caption, state = last_table[0], last_table[1], last_table[2]
            sents, state = table_sentences(rows, header_row, caption, state, strip=not gold)
            if not sents and caption and any(header_row):          # a blank form: keep its column names
                sents = [f"[{caption}] This form has the columns: " + "; ".join(h for h in header_row if h) + "."]
            last_table = (header_row, caption, state, bool(gold))
            if sents:
                buf.append("\n".join(sents)); pages.add(page)
            continue
        text = strip_header(clean(it.text), words)
        if not re.search(r"[A-Za-z]", text):
            continue                                             # stray symbols, or an item that was only the header
        if label == "section_header" and re.match(r"^Table \d+\.\d+", text):
            label = "caption"                                    # Docling sometimes reads a table caption as a heading
        if label == "section_header":
            if re.match(r"^(TECHNICAL GUIDANCE DOCUMENT|APPENDIX A)", text):
                continue                                         # document title block
            if buf:
                sections.append((heading, pages, "\n\n".join(buf)))
            heading, pages, buf = text, set(), []
            continue
        pending = tidy_caption(text) if label == "caption" and text.startswith("Table") else ""     # a caption right before a table
        if label == "caption":
            text = f"[{tidy_caption(text) if text.startswith('Table') else text}]"
        elif label == "list_item":
            text = text if text.startswith("-") else f"- {text}"
        buf.append(text); pages.add(page)
    if buf:
        sections.append((heading, pages, "\n\n".join(buf)))
    return title, sections


def chunk_sections(sections):
    """sections: list of (heading, pages, text). Merge small sections forward, split big ones on paragraphs."""
    merged = []
    for h, pages, text in sections:
        if merged and ntok(merged[-1][2]) < MIN_TOKENS:
            ph, pp, pt = merged[-1]
            merged[-1] = (ph, pp | pages, f"{pt}\n\n{h}\n{text}")
        else:
            merged.append((h, set(pages), text))
    chunks = []
    for h, pages, text in merged:
        cur = ""
        pieces = []
        for para in text.split("\n\n"):
            if ntok(para) <= MAX_TOKENS:
                pieces.append(para)
            else:   # big table -> its row sentences; long paragraph -> its sentences
                pieces += para.split("\n") if "\n" in para else re.split(r"(?<=[.;])\s+(?=[A-Z(])", para)
        for para in pieces:
            sep = "\n" if para.startswith(cur.split(":")[0]) and cur.startswith("Table") else "\n\n"
            if cur and ntok(cur + sep + para) > MAX_TOKENS:
                chunks.append((h, pages, cur))
                cur = para
            else:
                cur = f"{cur}{sep}{para}" if cur else para
        if cur:
            chunks.append((h, pages, cur))
    return chunks


def drop_redundant(chunks, max_overlap=0.5, min_words=40):
    """Drop (1) chunks that repeat another document's text, e.g. the shared OGMP introduction that opens every
    TGD (kept once, from the first document), and (2) chunks that are mostly figure captions."""
    shingles = lambda t: {tuple(w[i:i + 5]) for w in [re.findall(r"\w+", t.lower())] for i in range(max(1, len(w) - 4))}
    kept, kept_sh = [], []
    for c in chunks:
        if len(re.sub(r"\[[^\]]*\]", "", c["text"]).split()) < min_words:
            print(f"  dropped {c['id']}: mostly captions"); continue
        sh = shingles(c["text"])
        twin = next((k for k, ks in zip(kept, kept_sh)
                     if k["doc"] != c["doc"] and len(sh & ks) > max_overlap * len(sh | ks)), None)
        if twin:
            print(f"  dropped {c['id']}: repeats {twin['id']}"); continue
        kept.append(c); kept_sh.append(sh)
    return kept


def convert(converter, pdf, short):
    """Docling's document for a PDF; the conversion (about 30 s per PDF) is cached in data/docling_cache/ and reused
    until that file is deleted."""
    cache = OUT / "docling_cache" / f"{short}.json"
    if cache.exists():
        return DoclingDocument.load_from_json(cache)
    doc = converter.convert(pdf).document
    cache.parent.mkdir(parents=True, exist_ok=True)
    doc.save_as_json(cache)
    return doc


def main():
    """Convert every PDF with Docling, chunk it, drop repeats, write chunks.jsonl and readable .md copies."""
    (OUT / "extracted").mkdir(parents=True, exist_ok=True)
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)          # no OCR yet: pictures are skipped
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    all_chunks, headers, pdf_numbers = [], {}, {}
    for pdf in sorted(SRC.glob("*.pdf")):
        short = re.search(r"OGMP-(.+?)_CCAC", pdf.name).group(1)              # short document id, e.g. TGD3-Centrifugal-Compressors
        words = headers[short] = header_words(pdf)
        title, sections = read_document(convert(converter, pdf, short), words, short)
        sections[0:0] = [("Introduction", {1}, " ".join(words))]              # the page header, kept once at the start
        md = [f"# {title}\n"] + [f"\n## {h}\n\n{t}\n" for h, _, t in sections]
        (OUT / "extracted" / f"{short}.md").write_text("\n".join(md), encoding="utf-8")
        for i, (h, pg, text) in enumerate(chunk_sections(sections)):
            all_chunks.append({"id": f"{short}-{i:02d}", "doc": short, "doc_title": title, "section": h,
                               "pages": sorted(pg), "n_tokens": ntok(text), "text": text})
        # the PDF's text without thousands commas, to check that no table number was invented
        pdf_numbers[short] = " ".join(p.get_text() for p in pymupdf.open(pdf)).replace(",", "")
    all_chunks = drop_redundant(all_chunks)
    for d, words in headers.items():                             # a dropped repeat may have carried the header: keep it once
        mine = [c for c in all_chunks if c["doc"] == d]
        if not any(" ".join(words) in c["text"] for c in mine):
            mine[0]["text"] = " ".join(words) + "\n\n" + mine[0]["text"]
            mine[0]["n_tokens"] = ntok(mine[0]["text"])
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # self-check: nothing we meant to drop leaked in, and no table number is missing from the PDF
    joined = "\n".join(c["text"] for c in all_chunks)
    assert not re.search(r"Page \d+ of \d+", joined), "page footer leaked"
    assert all(c["n_tokens"] <= MAX_TOKENS * 1.5 for c in all_chunks), "oversized chunk"
    for d in sorted({c["doc"] for c in all_chunks}):
        text = "\n".join(c["text"] for c in all_chunks if c["doc"] == d)
        rows = [l for l in text.split("\n") if re.match(r"Table \d+\.\d+:", l)]
        invented = {n for l in rows for n in re.findall(r"\d[\d,]*(?:\.\d+)?", l.split(": ", 2)[-1])
                    if n.replace(",", "") not in pdf_numbers[d]}      # footnote refs glue onto numbers in the PDF text
        cs = [c for c in all_chunks if c["doc"] == d]
        print(f"  {d:40s} {len(cs):3d} chunks  {sum(c['n_tokens'] for c in cs):6,} tokens  {len(rows):3d} table rows"
              f"  numbers not in the PDF: {sorted(invented) or 'none'}")
        assert not invented, f"{d}: table numbers not found in the PDF: {sorted(invented)}"
    print(f"{len(all_chunks)} chunks, {sum(c['n_tokens'] for c in all_chunks):,} tokens")


assert drop_marker("Intermittent bleed vents A") == "Intermittent bleed vents" and drop_marker("Option A") == "Option A"
assert drop_marker('Mitigated vents ("Unmitigated") B') == 'Mitigated vents ("Unmitigated")' and drop_marker("Fisher 546") == "Fisher 546"
assert table_sentences([["", "Pump Seal", "3.7"]], ["Service", "Component", "EF"], "T", (["Gas", "Valve", "4.9"], ""))[0] == [
    "T: Service: Gas; Component: Pump Seal; EF: 3.7."]
assert table_sentences([["Transmission", "Transmission", "Transmission"], ["High bleed", "0.5", "18.2"], ["Low bleed", "", "1.4"]],
                       ["Source", "EF (scm)", "EF (scf)"], "T")[0] == [
    "T: Source: Transmission – High bleed; EF (scm): 0.5; EF (scf): 18.2.",
    "T: Source: Transmission – Low bleed; EF (scf): 1.4."]          # repeated merged cell = section row; number not copied down
assert tidy_caption("Table 1.5: High-Bleed Pneumatic Devices 37") == "Table 1.5: High-Bleed Pneumatic Devices"
assert tidy_caption("Table 4.3:Typical Costs") == "Table 4.3: Typical Costs"
assert tidy_caption("Table 4.2: Default Factors for Rod Packing A,B,C") == "Table 4.2: Default Factors for Rod Packing"
assert drop_header_marker("Methane Emission Factor A (scm/h)") == "Methane Emission Factor (scm/h)" and drop_header_marker("Service a") == "Service"
assert drop_header_marker("Leak Definition (g/h) a 3") == "Leak Definition (g/h) 3"           # thresholds stay
assert drop_header_marker("EF (scf THC/h/source) b") == "EF (scf THC/h/source)" and drop_header_marker("Methane Emissions Factor 14 (scf)") == "Methane Emissions Factor (scf)"
assert doc_title("CCAC OGMP - Technical Guidance Document Number 5 Glycol Dehydrators Modified: April 2017") == "Number 5: Glycol Dehydrators"
assert doc_title("APPENDIX A: CONDUCTING EMISSIONS SURVEYS, INCLUDING EMISSION DETECTION AND QUANTIFICATION EQUIPMENT May 2017") == (
    "APPENDIX A: CONDUCTING EMISSIONS SURVEYS, INCLUDING EMISSION DETECTION AND QUANTIFICATION EQUIPMENT")
assert strip_header("Economic Considerations CCAC OGMP - Technical Guidance Document Number 5 Glycol Dehydrators Modified: April 2017",
                    "CCAC OGMP – Technical Guidance Document Number 5 Glycol Dehydrators Modified: April 2017".split()) == "Economic Considerations"
assert strip_header("Oil and Gas Methane Partnership gives technical guidance", "CCAC O&G Methane Partnership – Technical Guidance Document Number 1".split()) == "Oil and Gas Methane Partnership gives technical guidance"
assert strip_header("see Number 3 above", "CCAC OGMP Number 3 Modified".split()) == "see Number 3 above"          # a run under 3 words stays

if __name__ == "__main__":
    main()
