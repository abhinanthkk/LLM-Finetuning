"""Compares every table that Docling extracted with a second, independent extraction (PyMuPDF's line-based table
finder, each cell read from its own box), cell by cell, and lists the rows where they disagree so they can be checked
against the page image. Reads data/docling_cache/ (run extract.py first)."""
import glob
import json
import re
import sys
from pathlib import Path

import pymupdf
from docling_core.types.doc import DoclingDocument

ROOT = Path(__file__).resolve().parent.parent


def norm(s):
    """Letters and digits only, lower case: spacing, punctuation and case do not count as differences."""
    return re.sub(r"[^a-z0-9.]", "", s.lower().replace("\n", " "))


def docling_tables(doc):
    """[(page, rows)] for every Docling table; rows = cell texts per row."""
    return [(t.prov[0].page_no, [[c.text for c in row] for row in t.data.grid]) for t in doc.tables]


def pymupdf_tables(pdf):
    """[(page, rows)] for every table PyMuPDF finds (2+ rows and columns), cells read from their own boxes."""
    out = []
    for pg in pymupdf.open(pdf):
        for t in pg.find_tables().tables:
            if t.row_count >= 2 and t.col_count >= 2:
                out.append((pg.number + 1, [[pg.get_textbox(pymupdf.Rect(c)).replace("\n", " ") if c else "" for c in r.cells] for r in t.rows]))
    return out


def row_key(row):
    """A row as its non-empty normalised cells in order; a merged cell repeated in several columns counts once."""
    cells = [norm(c) for c in row if norm(c)]
    return [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]


def compare(a, b):
    """Rows of table a (Docling) with no identical row in table b (PyMuPDF), and the other way round."""
    ka, kb = [row_key(r) for r in a], [row_key(r) for r in b]
    return [r for r, k in zip(a, ka) if k and k not in kb], [r for r, k in zip(b, kb) if k and k not in ka]


def numeric_cells(row):
    """The numeric cells of a row as normalised strings, in order (thousands commas dropped)."""
    return [re.sub(r"[,\s]", "", c) for c in row if re.fullmatch(r"[$<>~±-]?\s*[\d.,]+\s*%?", c.strip()) and re.search(r"\d", c)]


def verify_extraction():
    """Final check of the chunks against the PDFs. For every row that PyMuPDF finds with 2+ numbers: (1) a table sentence
    of the same document must contain exactly that row's numbers, in order; (2) that sentence must also contain the
    row's own label cells (text compared without spaces, case or dash styles). Prints every row that fails either."""
    sentences = {}
    for line in open(ROOT / "data/chunks.jsonl", encoding="utf-8"):
        c = json.loads(line)
        for x in c["text"].split("\n"):
            if re.match(r"Table \d+\.\d+:", x):
                body = x.split(": ", 2)[-1]
                nums = [re.sub(r"[,\s]", "", n) for n in re.findall(r"(?<=: )[$<>~±-]?[\d][\d,]*(?:\.\d+)?%?(?=[;.]|$)", body)]
                sentences.setdefault(c["doc"], []).append((nums, norm(x)))
    total = no_numbers = bad_labels = 0
    for pdf in sorted(glob.glob(str(ROOT / "OGMP docs/*.pdf"))):
        short = re.search(r"OGMP-(.+?)_CCAC", pdf).group(1)
        for page, rows in pymupdf_tables(pdf):
            for r in rows:
                nums = numeric_cells(r)
                if len(nums) < 2 or set(nums) <= {"3", "6", "30", "60"}:      # (3, 6, 30, 60) is a header row of leak limits
                    continue
                total += 1
                hits = [s for ns, s in sentences.get(short, []) if any(nums == ns[i:i + len(nums)] for i in range(len(ns)))]
                if not hits:
                    no_numbers += 1; print(f"   {short[:14]} p{page}: numbers {nums} not found; row {[c.strip()[:22] for c in r][:2]}")
                    continue
                labels = [re.sub(r"(?<=[A-Za-z)])\d{1,2}$|\s[A-C]$|(?<=[a-z)”\"])[A-C]$", "", c.strip()) for c in r if len(re.findall(r"[A-Za-z]", c)) >= 3]
                lost = [[l for l in labels if norm(re.sub(r"[–-]", "", l)) not in h.replace(norm("-"), "")] for h in hits]
                if all(lost):                                           # no sentence with these numbers has all the labels
                    bad_labels += 1; print(f"   {short[:14]} p{page}: label not in its sentence: {[l[:34] for l in min(lost, key=len)]}")
    print(f"rows checked: {total}; numbers found in order: {total - no_numbers}; rows whose labels are also all present: {total - no_numbers - bad_labels}")


def main():
    """For each document: pair the tables by page and order, compare, print agreement and the disagreeing rows."""
    show = "--show" in sys.argv
    total_rows = agree_rows = 0
    for pdf in sorted(glob.glob(str(ROOT / "OGMP docs/*.pdf"))):
        short = re.search(r"OGMP-(.+?)_CCAC", pdf).group(1)
        dl = docling_tables(DoclingDocument.load_from_json(ROOT / f"data/docling_cache/{short}.json"))
        pm = pymupdf_tables(pdf)
        print(f"== {short}: Docling {len(dl)} tables, PyMuPDF {len(pm)}")
        used = set()
        for page, rows in dl:
            j = next((i for i, (p, _) in enumerate(pm) if p == page and i not in used), None)
            if j is None:
                print(f"   p{page}: Docling table ({len(rows)} rows) has no PyMuPDF table on this page"); continue
            used.add(j)
            only_dl, only_pm = compare(rows, pm[j][1])
            n = len([r for r in rows if row_key(r)])
            total_rows += n; agree_rows += n - len(only_dl)
            print(f"   p{page}: {n} rows | rows only in Docling: {len(only_dl)} | rows only in PyMuPDF: {len(only_pm)}")
            if show:
                for r in only_dl: print("      DOCLING :", [c[:34] for c in r])
                for r in only_pm: print("      PYMUPDF :", [c[:34] for c in r])
    print(f"\nDocling rows identical to a PyMuPDF row: {agree_rows} of {total_rows}")


assert row_key(["Gas", "Gas", "4.9"]) == ["gas", "4.9"] and norm("Leaker  Factor (scf/h)") == "leakerfactorscfh"
assert compare([["a", "1"], ["b", "2"]], [["a", "1"], ["b", "3"]]) == ([["b", "2"]], [["b", "3"]])

if __name__ == "__main__":
    verify_extraction() if "--verify" in sys.argv else main()
