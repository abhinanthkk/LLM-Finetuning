"""Finds every captioned figure and exhibit in the OGMP PDFs, saves each as a PNG (data/figures/) and records its
caption, page, the real text inside it (labels of vector diagrams) and how many labels are pictures of words
(data/figures/figures.json). The pictures are described later from these images."""
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "OGMP docs", ROOT / "data" / "figures"
CAPTION = re.compile(r"^(Figure|Exhibit)\s+([A-Z0-9][\w.]*)", re.I)
HEADER_Y, FOOTER_Y, SIDE = 75, 735, 36     # the header ends before 75 pt on every page; page is 612 x 792 pt
DPI = 150


def captions(page):
    """Caption lines below the header: (y_top, y_bottom, text). An exhibit caption is bold, has a title (an 'Exhibit A'
    alone is a label inside a table) and sits above its picture; a 'Figure 3.1:' caption may be plain text and sits
    below its picture."""
    found = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            spans = [s for s in ln["spans"] if s["text"].strip()]
            text = "".join(s["text"] for s in ln["spans"]).strip()
            if not spans or ln["bbox"][1] <= HEADER_Y or not CAPTION.match(text):
                continue
            bold = all("Bold" in s["font"] for s in spans)
            if (bold and len(text.split()) >= 3) or re.match(r"^Figure\s+\d+\.\d+\s*:", text):
                found.append((ln["bbox"][1], ln["bbox"][3], text))
    return sorted(found)


def footnote_top(page, below):
    """y of the first footnote line below `below` (small text that starts with a footnote number, low on the page),
    else the footer position. Small labels inside a diagram do not count."""
    ys = [ln["bbox"][1] for b in page.get_text("dict")["blocks"] for ln in b.get("lines", [])
          if ln["bbox"][1] > max(below, 450) and ln["spans"] and ln["spans"][0]["size"] < 9.6
          and re.match(r"\d{1,2}\s+[A-Z]", "".join(s["text"] for s in ln["spans"]).strip())]
    return min(ys + [FOOTER_Y])


def picture_rects(page):
    """Boxes of the page's photos and diagram-sized drawings (not the logo, not tiny label pictures)."""
    imgs = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()
            if i["bbox"][1] > HEADER_Y and i["bbox"][2] - i["bbox"][0] > 60 and i["bbox"][3] - i["bbox"][1] > 40]
    return imgs + [r for r in page.cluster_drawings() if r.width > 100 and r.height > 60 and r.y0 > HEADER_Y]


def find_figures(pdf, short):
    """One record per captioned figure: its region (caption to the next caption or the footnotes), label, caption,
    real text inside, and the number of tiny pictures of words (labels stored as images)."""
    figures = []
    doc = pymupdf.open(pdf)
    for page in doc:
        caps = captions(page)
        for i, (y0, y1, text) in enumerate(caps):
            if re.match(r"Figure", text, re.I):                  # caption under its picture: region runs up from it
                above = [r for r in picture_rects(page) if r.y1 <= y0 + 5 and y0 - r.y1 < 80]
                top = min([r.y0 for r in above] + [y0 - 250])
                rect = pymupdf.Rect(SIDE, max(top - 3, HEADER_Y), page.rect.width - SIDE, y1 + 3)
            else:
                bottom = min(caps[i + 1][0] - 4 if i + 1 < len(caps) else FOOTER_Y, footnote_top(page, y1))
                rect = pymupdf.Rect(SIDE, y0 - 3, page.rect.width - SIDE, bottom)
            inside = [ln for ln in page.get_text("text", clip=rect).split("\n") if ln.strip()]
            extra = {}
            if not any(p.intersects(rect) for p in picture_rects(page)) and page.number + 1 < len(doc):
                nxt = doc[page.number + 1]                       # caption at the page bottom, figure on the next page
                near = [p for p in picture_rects(nxt) if p.y0 < 450]
                if any(p.y0 < 200 for p in near):
                    rect2 = pymupdf.Rect(SIDE, HEADER_Y, nxt.rect.width - SIDE, max(p.y1 for p in near) + 5)
                    extra = {"page2": page.number + 2, "rect2": [round(v, 1) for v in rect2]}
                    inside += [ln for ln in nxt.get_text("text", clip=rect2).split("\n") if ln.strip()]
            label = CAPTION.match(text)
            figures.append({
                "id": f"{short}-p{page.number + 1}-{label.group(1).lower()}{re.sub(r'[^A-Za-z0-9]', '', label.group(2))}",
                "doc": short, "page": page.number + 1, "rect": [round(v, 1) for v in rect],
                "caption": re.sub(r"\s+\d{1,3}(,\d{1,3})*$", "", text),
                "real_text": [t.strip() for t in inside if not t.strip().startswith(text[:12])],
                "label_images": sum(1 for im in page.get_image_info() if pymupdf.Rect(im["bbox"]).intersects(rect)
                                    and im["bbox"][3] - im["bbox"][1] < 20),
                "page_ref": page.number, **extra})
    return figures


def render_region(figure, dpi=DPI):
    """The figure as a PIL image; a figure that continues on the next page is stacked under its first part."""
    from PIL import Image
    pdf = next(SRC.glob(f"*{figure['doc'].split('-')[0]}*.pdf"))
    doc = pymupdf.open(pdf)
    parts = [(figure["page"], figure["rect"])] + ([(figure["page2"], figure["rect2"])] if "rect2" in figure else [])
    imgs = []
    for page_no, rect in parts:
        pix = doc[page_no - 1].get_pixmap(clip=pymupdf.Rect(rect), dpi=dpi)
        imgs.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    out = Image.new("RGB", (max(i.width for i in imgs), sum(i.height for i in imgs)), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y)); y += i.height
    return out


def main():
    """Find the figures of all PDFs, render each to a PNG and write figures.json."""
    OUT.mkdir(parents=True, exist_ok=True)
    allf = []
    for pdf in sorted(SRC.glob("*.pdf")):
        short = re.search(r"OGMP-(.+?)_CCAC", pdf.name).group(1)
        for f in find_figures(pdf, short):
            f.pop("page_ref")
            render_region(f).save(OUT / f"{f['id']}.png")
            f["image"] = f"data/figures/{f['id']}.png"
            allf.append(f)
        print(f"  {short:34s} {sum(1 for f in allf if f['doc'] == short):3d} figures")
    extra = OUT / "extra_figures.json"                           # figures and equations the finder cannot see (plain captions, pictures of equations)
    for e in (json.loads(extra.read_text(encoding="utf-8")) if extra.exists() else []):
        pdf = next(SRC.glob(f"*{e['doc'].split('-')[0]}*.pdf"))
        lines = [t.strip() for t in pymupdf.open(pdf)[e["page"] - 1].get_text("text", clip=pymupdf.Rect(e["rect"])).split("\n") if t.strip()]
        f = {**e, "real_text": [t for t in lines if not t.startswith(e["caption"][:12])], "label_images": 0, "extra": True}
        render_region(f, 200).save(OUT / f"{f['id']}.png")
        f["image"] = f"data/figures/{f['id']}.png"
        allf.append(f)
    (OUT / "figures.json").write_text(json.dumps(allf, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(allf)} figures, {sum(f['label_images'] for f in allf)} labels stored as pictures")


assert CAPTION.match("Exhibit A – Wet (Oil) Seal") and CAPTION.match("Figure 3.1: Typical") and not CAPTION.match("Table 1.1: x")

if __name__ == "__main__":
    main()
