"""Deney çıktıları ve akademik slayt içeriğinden PDF sunumları üretir."""
import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

W, H = 1100, 618
PAPER, INK, MUTED, LINE = "#F3F6FC", "#132343", "#465977", "#D0DBEE"
DARK, GLOW = "#0D1934", "#44D8CB"


def txt(c, text, x, y, size=16, color=INK, bold=False):
    c.setFont("Bold" if bold else "Book", size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, str(text))


def paragraph(c, text, x, top, width, size, color=INK, bold=False):
    style = ParagraphStyle("p", fontName="Bold" if bold else "Book", fontSize=size,
                           textColor=HexColor(color), leading=size * 1.42)
    p = Paragraph(escape(str(text)), style)
    _, h = p.wrap(width, H)
    if top - h < 49:
        raise ValueError(f"Metin taşması: {text}")
    p.drawOn(c, x, top - h)
    return top - h


def rectangle(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


def rule(c, x, y, x2, y2, color=LINE):
    c.setStrokeColor(HexColor(color))
    c.line(x, y, x2, y2)


def cover(c, deck):
    rectangle(c, 0, 0, W, H, DARK)
    accent = deck["accent"]
    for z in range(11):
        rule(c, 684+42*z, 0, 684+42*z, H, "#213457")
    for z in range(16):
        rule(c, 680, z*42, W, z*42, "#213457")
    index = deck["index"]
    for set_idx in range(3):
        for j in range(15):
            t = j * .46
            x = 755 + 110*set_idx + 29*math.cos(t + index)
            y = 162 + 111*set_idx + 54*math.sin(t*1.2 + index)
            c.setFillColor(HexColor(accent if set_idx == 1 else "#6078AD"))
            c.circle(x, y, 3 + (j % 4), stroke=0, fill=1)
        if index == 1:
            for k in range(5):
                rule(c, 735+123*set_idx, 158+49*k, 826+123*set_idx, 215+30*k, "#45678B")
    rectangle(c, 64, 426, 102, 4, accent)
    txt(c, f"DERS PROJESİ   /   {index:02}", 64, 466, 17, accent, True)
    y = paragraph(c, deck["title"], 64, 388, 593, 50, "#F6F9FF", True)
    paragraph(c, deck["subtitle"], 68, y-25, 547, 19, "#C1CEED")
    txt(c, "Yapay Sinir Ağları  •  Burak Şanlı", 68, 83, 15, "#C1CEED")
    txt(c, "Aralık 2026", 68, 59, 12, "#C1CEED")
    c.showPage()


def draw(c, deck, page, n, total):
    a = deck["accent"]
    rectangle(c, 0, 0, W, H, PAPER)
    rectangle(c, 0, H-9, W, 9, DARK)
    tag = page.get("tag", "YÖNTEM VE BULGULAR")
    txt(c, tag, 62, 562, 13, MUTED, True)
    y = paragraph(c, page["title"], 60, 540, 980, 33, INK, True)
    y = paragraph(c, page["lead"], 62, y-10, 965, 16, MUTED)
    y -= 32
    rule(c, 62, y, 1038, y)
    if "bars" in page:
        bars = page["bars"]
        base = y-55
        mx = page["max"]
        for i, b in enumerate(bars):
            name, val, label = b
            by = base-i*46
            txt(c, name, 63, by, 13, INK, True)
            rectangle(c, 238, by-1, 345, 15, "#DDE6F5")
            rectangle(c, 238, by-1, max(2, 345*val/mx), 15, "#267288" if i else "#475DA5")
            txt(c, label, 596, by, 13, MUTED, True)
        x, width = 710, 320
    elif "image" in page:
        c.drawImage(str(ROOT / page["image"]), 62, 95, width=635, height=284,
                    preserveAspectRatio=True, anchor="c")
        x, width = 722, 310
    else:
        x, width = 62, 970
    y -= 22
    for j, (head, body) in enumerate(page["body"]):
        if x == 62:
            txt(c, f"{j+1:02}", x, y-19, 13, "#267288", True)
            px, pw = x+43, width-43
        else:
            px, pw = x, width
        y = paragraph(c, head, px, y, pw, 18, INK, True)
        y = paragraph(c, body, px, y-3, pw, 15, MUTED)-20
    rule(c, 62, 54, 1038, 54)
    txt(c, page.get("source", deck["footer"]), 62, 31, 10, MUTED)
    txt(c, f"{n:02} / {total:02}", 972, 30, 11, MUTED, True)
    c.showPage()


ROOT = Path(__file__).resolve().parents[1]


def run(out, fonts):
    pdfmetrics.registerFont(TTFont("Book", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Bold", str(fonts / "DejaVuSans-Bold.ttf")))
    decks = json.loads((ROOT / "sunumlar" / "icerik.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    for deck in decks:
        file = out / deck["file"]
        c = Canvas(str(file), pagesize=(W, H), invariant=1)
        c.setTitle(deck["title"])
        c.setAuthor("Burak Şanlı")
        cover(c, deck)
        for n, page in enumerate(deck["pages"], 2):
            draw(c, deck, page, n, len(deck["pages"])+1)
        c.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "sunumlar")
    p.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/truetype/dejavu"))
    args = p.parse_args()
    run(args.output, args.fonts)
