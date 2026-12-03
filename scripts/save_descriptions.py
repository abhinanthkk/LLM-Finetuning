"""Saves hand-written figure descriptions into data/figures/descriptions.json after checking them: every number in a
description must appear in the figure's caption, its real text or its OCR text, so no value is invented.
usage: python scripts/save_descriptions.py FILE      FILE = {"<figure id>": "description", ...}; a value may also be
{"text": ..., "verified_numbers": [...]} for numbers read from the image that OCR got wrong."""
import json
import re
import sys
from pathlib import Path

import pytesseract

from figures import render_region

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "figures" / "descriptions.json"


def numbers(text):
    """Every number in a text, thousands commas removed."""
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def ocr(image):
    """Lines of text that Tesseract reads in a PIL image (sparse-text mode); lines without 3 letters are dropped."""
    lines = pytesseract.image_to_string(image, config="--psm 11").split("\n")
    return [l.strip() for l in lines if len(re.findall(r"[A-Za-z]", l)) >= 3]


def accept(description, hints):
    """None if every number in the description appears in the hints, else the reason it is rejected."""
    extra = numbers(description) - numbers(hints)
    return f"numbers not in the figure: {sorted(extra)}" if extra else None


def main():
    """Check each description in the given file against its figure's text and store it in descriptions.json."""
    figures = {f["id"]: f for f in json.load(open(ROOT / "data/figures/figures.json"))}
    done = json.load(open(OUT)) if OUT.exists() else {}
    for fid, text in json.load(open(sys.argv[1], encoding="utf-8")).items():
        f = figures[fid]
        verified = []                                            # numbers read from the image where OCR misread a decimal point
        if isinstance(text, dict):
            text, verified = text["text"], text["verified_numbers"]
        ocr_text = ocr(render_region(f, 300))
        reason = accept(text, " ".join([f["caption"]] + f["real_text"] + ocr_text + verified))
        done[fid] = {"caption": f["caption"], "description": text, "real_text": f["real_text"], "ocr_text": ocr_text,
                     "generator": "claude-in-chat", "status": "accepted" if reason is None else f"rejected: {reason}"}
        print(f"{fid}: {done[fid]['status']}")
    OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")


assert numbers("psi 20 - 30, 1,000 scf and 0.17") == {"20", "30", "1000", "0.17"}
assert accept("flows at 20 psi", "Regulated 20 - 30 psi") is None and accept("flows at 25 psi", "20 - 30 psi")

if __name__ == "__main__":
    main()
