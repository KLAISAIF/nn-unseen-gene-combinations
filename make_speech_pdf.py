"""Render a Markdown document to a plain black-on-white PDF.

    python make_speech_pdf.py path/to/file.md

Handles headings, paragraphs, bold/italic, bullet and numbered lists, fenced code blocks
and Markdown tables. Set in larger type than the report, because these pages are read on
screen or while standing up.
"""
import os
import re
import sys
import html

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, HRFlowable,
                                ListFlowable, ListItem, PageBreak, Table, TableStyle,
                                Preformatted)

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 2:
    sys.exit("usage: python make_speech_pdf.py <file.md>")
SRC = os.path.abspath(sys.argv[1])
DST = os.path.splitext(SRC)[0] + ".pdf"

FONT, BOLD, ITAL = "Times-Roman", "Times-Bold", "Times-Italic"

title = ParagraphStyle("title", fontName=BOLD, fontSize=17, leading=21, alignment=1,
                       spaceAfter=4, textColor=colors.black)
slide = ParagraphStyle("slide", fontName=BOLD, fontSize=13.5, leading=17,
                       spaceBefore=14, spaceAfter=6, textColor=colors.black)
sub3 = ParagraphStyle("sub3", fontName=BOLD, fontSize=11.8, leading=15, spaceBefore=10,
                      spaceAfter=4, textColor=colors.black)
qa = ParagraphStyle("qa", fontName=BOLD, fontSize=14.5, leading=18, spaceBefore=16,
                    spaceAfter=7, textColor=colors.black)
body = ParagraphStyle("body", fontName=FONT, fontSize=11.5, leading=16.5, spaceAfter=7,
                      textColor=colors.black)
cue = ParagraphStyle("cue", parent=body, fontName=ITAL, textColor=colors.Color(.33, .33, .33),
                     leftIndent=10, spaceAfter=6)
note = ParagraphStyle("note", parent=body, fontSize=10.5, leading=14.5, leftIndent=10)
lead = ParagraphStyle("lead", parent=body, alignment=1, fontSize=11, spaceAfter=10)


def inline(t):
    """Markdown bold/italic/code to reportlab markup, everything else escaped."""
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<font name='Courier' size='9.5'>\1</font>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", t)
    return t


mono = ParagraphStyle("mono", fontName="Courier", fontSize=9, leading=11.5,
                      textColor=colors.black)
cellst = ParagraphStyle("cellst", fontName=FONT, fontSize=10, leading=12.5,
                        textColor=colors.black)
cellhd = ParagraphStyle("cellhd", parent=cellst, fontName=BOLD)

AVAIL = A4[0] - 40 * mm            # page width minus margins


def make_table(rows):
    """rows: list of lists of raw Markdown cell text; first row is the header."""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    # width each column by the longest cell it holds, then scale to the page
    weight = [max(len(rows[r][c]) for r in range(len(rows))) ** 0.75 for c in range(ncol)]
    tot = sum(weight) or 1
    widths = [max(28.0, AVAIL * w / tot) for w in weight]
    scale = AVAIL / sum(widths)
    widths = [w * scale for w in widths]
    data = [[Paragraph(inline(c), cellhd if i == 0 else cellst) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.Color(.68, .68, .68)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ]))
    return t


def split_row(line):
    s = line.strip().strip("|")
    return [c.strip() for c in s.split("|")]


def is_divider(line):
    return bool(re.fullmatch(r"\|?[\s:\-|]+\|?", line.strip())) and "-" in line


def build():
    lines = open(SRC, encoding="utf-8").read().split("\n")
    S, para, bullets, in_qa = [], [], [], False
    table_rows, code, in_code = [], [], False

    def flush_table():
        if table_rows:
            S.append(make_table([r for r in table_rows]))
            S.append(Spacer(1, 9))
            table_rows.clear()

    def flush_code():
        if code:
            S.append(Preformatted("\n".join(code), mono))
            S.append(Spacer(1, 8))
            code.clear()

    def flush_para():
        if not para:
            return
        txt = " ".join(para).strip()
        para.clear()
        if not txt:
            return
        st = cue if txt.startswith("*(") and txt.endswith(")*") else body
        if txt.startswith("**If you only have") or txt.startswith("**Never cut"):
            st = body
        S.append(Paragraph(inline(txt), st))

    def flush_bullets():
        if not bullets:
            return
        items = [ListItem(Paragraph(inline(b), note), leftIndent=12, spaceBefore=1)
                 for b in bullets]
        S.append(ListFlowable(items, bulletType="bullet", start="•",
                              leftIndent=14, bulletFontSize=10.5,
                              bulletOffsetY=-1.5, bulletFontName=FONT))
        S.append(Spacer(1, 5))
        bullets.clear()

    def flush_all():
        flush_para(); flush_bullets(); flush_table()

    for raw in lines:
        ln = raw.rstrip()
        s = ln.strip()

        if s.startswith("```"):
            if in_code:
                flush_code()
            else:
                flush_all()
            in_code = not in_code
            continue
        if in_code:
            code.append(ln)
            continue

        # markdown table
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
            if is_divider(s):
                continue                       # the |---|---| separator line
            flush_para(); flush_bullets()
            table_rows.append(split_row(s))
            continue
        if table_rows:
            flush_table()

        if s.startswith("# "):
            flush_para(); flush_bullets()
            t = s[2:]
            if t.lower().startswith("possible questions"):
                in_qa = True
                S.append(PageBreak())
                S.append(Paragraph(inline(t), qa))
            else:
                S.append(Paragraph(inline(t), title))
            continue
        if s.startswith("### "):
            flush_para(); flush_bullets()
            S.append(Paragraph(inline(s[4:]), sub3))
            continue
        if s.startswith("## "):
            flush_para(); flush_bullets()
            S.append(Paragraph(inline(s[3:]), slide))
            continue
        if s == "---":
            flush_para(); flush_bullets()
            S.append(Spacer(1, 3))
            S.append(HRFlowable(width="100%", thickness=0.5, color=colors.Color(.7, .7, .7)))
            S.append(Spacer(1, 3))
            continue
        if re.match(r"^(-|\d+\.)\s+", s):
            flush_para()
            bullets.append(re.sub(r"^(-|\d+\.)\s+", "", s))
            continue
        if not s:
            flush_para(); flush_bullets()
            continue
        # continuation of a wrapped bullet (any indent, 2 spaces or more)
        if bullets and raw.startswith("  "):
            bullets[-1] += " " + s
            continue
        flush_bullets()
        para.append(s)

    flush_code(); flush_all()

    doc_name = os.path.splitext(os.path.basename(SRC))[0].replace("_", " ")

    def footer(cv, doc):
        cv.saveState(); cv.setFont(FONT, 8.5); cv.setFillColor(colors.black)
        cv.drawString(18 * mm, 11 * mm, f"Team 22 - {doc_name.lower()}")
        cv.drawCentredString(A4[0] / 2, 11 * mm, str(doc.page))
        cv.drawRightString(A4[0] - 18 * mm, 11 * mm, "Saif KLAI")
        cv.restoreState()

    SimpleDocTemplate(DST, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=17 * mm, bottomMargin=17 * mm,
                      title=f"Team 22 - {doc_name}",
                      author="Saif KLAI").build(S, onFirstPage=footer, onLaterPages=footer)
    print("wrote", DST)
    return DST


if __name__ == "__main__":
    p = build()
    import pymupdf
    d = pymupdf.open(p)
    print(f"  {d.page_count} pages, {os.path.getsize(p)/1e6:.2f} MB")
