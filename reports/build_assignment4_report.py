"""Build cumulative Assignment 4 Final Report (DOCX & PDF) in NUTECH academic style.

Mirrors the Assignment 3 NUTECH cover page, Deep Forest Green (#1B4D3E) palette,
clean table formatting, and 300 DPI embedded figures from:
    reports/Assignment_4_Final_Report.md
to:
    reports/Assignment_4_Final_Report.docx
    reports/Assignment_4_Final_Report.pdf
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPORTS_DIR = Path(__file__).resolve().parent
MD_PATH = REPORTS_DIR / "Assignment_4_Final_Report.md"
DOCX_PATH = REPORTS_DIR / "Assignment_4_Final_Report.docx"
PDF_PATH = REPORTS_DIR / "Assignment_4_Final_Report.pdf"
LOGO_PATH = REPORTS_DIR / "assets" / "nutech_logo.png"

PRIMARY_HEX = "1B4D3E"
SUBHEAD_HEX = "2C3E50"
BODY_HEX = "1F2937"
TINT_HEX = "F0F7F4"
ZEBRA_HEX = "F7FAF8"
BORDER_HEX = "D1DDD8"
CODE_BG_HEX = "F3F4F6"

PRIMARY_RGB = RGBColor(0x1B, 0x4D, 0x3E)
SUBHEAD_RGB = RGBColor(0x2C, 0x3E, 0x50)
BODY_RGB = RGBColor(0x1F, 0x29, 0x37)
MUTED_RGB = RGBColor(0x4B, 0x55, 0x63)

CHROME_CANDIDATES = [
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
]


# ---------------------------------------------------------------------------
# XML helpers for python-docx
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = BORDER_HEX, sz: str = "4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_page_number_field(run) -> None:
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_bottom_border(paragraph, color: str = PRIMARY_HEX, sz: str = "8") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


# ---------------------------------------------------------------------------
# Inline Markdown tokenizer (bold, italic, inline code, links)
# ---------------------------------------------------------------------------
INLINE_RE = re.compile(
    r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[([^\]]+)\]\(([^)]+)\))"
)


def add_inline_runs(
    paragraph,
    text: str,
    *,
    base_size: float = 9.5,
    base_color: RGBColor = BODY_RGB,
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos : m.start()])
            r.font.name = "Calibri"
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
            r.bold = base_bold
            r.italic = base_italic
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            add_inline_runs(
                paragraph,
                inner,
                base_size=base_size,
                base_color=base_color,
                base_bold=True,
                base_italic=base_italic,
            )
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Menlo"
            r.font.size = Pt(max(base_size - 1.0, 7.2))
            r.font.color.rgb = PRIMARY_RGB if base_color == BODY_RGB else base_color
            r.bold = base_bold
        elif tok.startswith("*") and tok.endswith("*"):
            add_inline_runs(
                paragraph,
                tok[1:-1],
                base_size=base_size,
                base_color=base_color,
                base_bold=base_bold,
                base_italic=True,
            )
        else:
            label = m.group(2)
            r = paragraph.add_run(label)
            r.font.name = "Calibri"
            r.font.size = Pt(base_size)
            r.font.color.rgb = PRIMARY_RGB
            r.bold = base_bold
        pos = m.end()

    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        r.font.name = "Calibri"
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color
        r.bold = base_bold
        r.italic = base_italic


def inline_md_to_html(text: str) -> str:
    out: list[str] = []
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            out.append(html.escape(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            out.append(f"<strong>{inline_md_to_html(tok[2:-2])}</strong>")
        elif tok.startswith("`") and tok.endswith("`"):
            out.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(f"<em>{inline_md_to_html(tok[1:-1])}</em>")
        else:
            label, url = m.group(2), m.group(3)
            out.append(f'<a href="{html.escape(url)}">{html.escape(label)}</a>')
        pos = m.end()
    if pos < len(text):
        out.append(html.escape(text[pos:]))
    return "".join(out)


# ---------------------------------------------------------------------------
# Block-level Markdown parser
# ---------------------------------------------------------------------------
def parse_markdown_blocks(md_text: str) -> list[dict]:
    lines = md_text.splitlines()
    blocks: list[dict] = []
    i = 0

    # Skip top-level metadata header before first --- (rendered on cover page)
    while i < len(lines) and lines[i].strip() != "---":
        i += 1
    if i < len(lines) and lines[i].strip() == "---":
        i += 1

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()

        if not s or s == "---":
            i += 1
            continue

        # Fenced code block
        if s.startswith("```"):
            lang = s[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(code_lines)})
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", s)
        if hm:
            blocks.append({"type": "heading", "level": len(hm.group(1)), "text": hm.group(2).strip()})
            i += 1
            continue

        # Blockquote
        if s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(q_lines)})
            continue

        # Image (+ optional italic caption on next non-empty line)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if im:
            alt, rel_path = im.group(1), im.group(2)
            caption = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*") and lines[j].strip().endswith("*"):
                caption = lines[j].strip().strip("*")
                i = j + 1
            else:
                i += 1
            blocks.append({"type": "image", "alt": alt, "path": rel_path, "caption": caption})
            continue

        # Markdown pipe table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            header = [c.strip() for c in s.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                while len(row) < len(header):
                    row.append("")
                rows.append(row[: len(header)])
                i += 1
            blocks.append({"type": "table", "header": header, "rows": rows})
            continue

        # Bullet / numbered list
        if re.match(r"^(\s*[-*]\s+|\s*\d+\.\s+)", raw):
            items: list[tuple[bool, str]] = []
            while i < len(lines) and re.match(r"^(\s*[-*]\s+|\s*\d+\.\s+)", lines[i]):
                line_s = lines[i].strip()
                is_ordered = bool(re.match(r"^\d+\.\s+", line_s))
                cleaned = re.sub(r"^([-*]|\d+\.)\s+", "", line_s)
                items.append((is_ordered, cleaned))
                i += 1
            blocks.append({"type": "list", "items": items})
            continue

        # Paragraph
        para_lines = [s]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", ">", "```", "![", "---"))
            and not re.match(r"^(\s*[-*]\s+|\s*\d+\.\s+)", lines[i])
        ):
            para_lines.append(lines[i].strip())
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(para_lines)})

    return blocks


# ---------------------------------------------------------------------------
# DOCX Builder (Exact NUTECH A3 Style)
# ---------------------------------------------------------------------------
def build_docx(blocks: list[dict]) -> None:
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.80)
    sec.bottom_margin = Inches(0.80)
    sec.left_margin = Inches(0.90)
    sec.right_margin = Inches(0.90)
    sec.different_first_page_header_footer = True

    # Running Header & Footer (pages 2+)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("AI-Based Airline Flight Delay Prediction and Management System  |  Assignment 4")
    hr.font.name = "Calibri"
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = MUTED_RGB

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp.add_run("NUTECH — BS Software Engineering  |  Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = MUTED_RGB
    fr2 = fp.add_run()
    fr2.font.name = "Calibri"
    fr2.font.size = Pt(8.5)
    fr2.font.color.rgb = MUTED_RGB
    add_page_number_field(fr2)

    # --- Cover Page (1:1 NUTECH Template) ---
    def add_cover_line(text: str, size: float, color: RGBColor, bold: bool = False, after: float = 4, before: float = 0):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.bold = bold
        return p

    add_cover_line("National University of Technology", 20.0, PRIMARY_RGB, bold=True, before=12, after=12)

    if LOGO_PATH.exists():
        lp = doc.add_paragraph()
        lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lp.paragraph_format.space_before = Pt(4)
        lp.paragraph_format.space_after = Pt(14)
        lp.add_run().add_picture(str(LOGO_PATH), width=Inches(1.65))

    add_cover_line("Computer Science Department", 16.5, PRIMARY_RGB, bold=True, after=14)
    add_cover_line("Semester: Fall – 2026", 14.0, BODY_RGB, after=4)
    add_cover_line("Program: Software Engineering", 14.0, BODY_RGB, after=4)
    add_cover_line("Batch: 2024", 14.0, BODY_RGB, after=4)
    add_cover_line("Course: Data Science (Theory)", 14.0, BODY_RGB, after=4)
    add_cover_line("Assignment: 04", 14.5, PRIMARY_RGB, bold=True, after=4)
    add_cover_line("Due Date: 20th Dec, 2026", 13.5, BODY_RGB, after=18)

    # 1x1 Project Banner Box
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(banner, color=PRIMARY_HEX, sz="12")
    bcell = banner.cell(0, 0)
    bcell.width = Inches(6.5)
    set_cell_shading(bcell, TINT_HEX)
    set_cell_margins(bcell, top=140, bottom=140, left=180, right=180)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    br1 = bp.add_run("Project: AI-Based Airline Flight Delay Prediction and Management System\n")
    br1.font.name = "Calibri"
    br1.font.size = Pt(13.0)
    br1.font.color.rgb = PRIMARY_RGB
    br1.bold = True
    br2 = bp.add_run("Cumulative Assignment 4 Report (Part A: Revised Assignment 3 + Part B: Tasks 1–6)")
    br2.font.name = "Calibri"
    br2.font.size = Pt(10.0)
    br2.font.color.rgb = SUBHEAD_RGB
    br2.italic = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(16)
    sp.paragraph_format.space_after = Pt(4)

    # 2x2 Submitted To / Submitted By Table
    sub_tbl = doc.add_table(rows=2, cols=2)
    sub_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(sub_tbl, color=BORDER_HEX, sz="6")
    widths = [Inches(2.4), Inches(4.1)]
    headers = ["Submitted To:", "Submitted By:"]
    values = [
        "Ma’am Hafsa",
        "Ammad Hassan Khan Baloch (F24608018)\nDua Wahab Khan (F24608017)",
    ]
    for c_idx in range(2):
        hc = sub_tbl.cell(0, c_idx)
        hc.width = widths[c_idx]
        set_cell_shading(hc, PRIMARY_HEX)
        set_cell_margins(hc, top=90, bottom=90, left=140, right=140)
        hp_c = hc.paragraphs[0]
        hr_c = hp_c.add_run(headers[c_idx])
        hr_c.font.name = "Calibri"
        hr_c.font.size = Pt(11.0)
        hr_c.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        hr_c.bold = True

        vc = sub_tbl.cell(1, c_idx)
        vc.width = widths[c_idx]
        set_cell_margins(vc, top=100, bottom=100, left=140, right=140)
        vp_c = vc.paragraphs[0]
        vr_c = vp_c.add_run(values[c_idx])
        vr_c.font.name = "Calibri"
        vr_c.font.size = Pt(10.5)
        vr_c.font.color.rgb = BODY_RGB
        vr_c.bold = True

    doc.add_page_break()

    # --- Body Blocks ---
    usable_w = 6.70
    for blk in blocks:
        btype = blk["type"]

        if btype == "heading":
            lvl = blk["level"]
            txt = blk["text"]
            if lvl == 1:
                doc.add_page_break()
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(8)
                p.paragraph_format.keep_with_next = True
                add_bottom_border(p, color=PRIMARY_HEX, sz="12")
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(15.5)
                r.font.color.rgb = PRIMARY_RGB
                r.bold = True
            elif lvl == 2:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(5)
                p.paragraph_format.keep_with_next = True
                add_bottom_border(p, color=BORDER_HEX, sz="6")
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(13.5)
                r.font.color.rgb = PRIMARY_RGB
                r.bold = True
            elif lvl == 3:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(11.2)
                r.font.color.rgb = SUBHEAD_RGB
                r.bold = True
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(10.2)
                r.font.color.rgb = SUBHEAD_RGB
                r.bold = True

        elif btype == "paragraph":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.15
            add_inline_runs(p, blk["text"], base_size=9.5, base_color=BODY_RGB)

        elif btype == "quote":
            qt = doc.add_table(rows=1, cols=1)
            qt.alignment = WD_TABLE_ALIGNMENT.CENTER
            qc = qt.cell(0, 0)
            qc.width = Inches(usable_w)
            set_cell_shading(qc, TINT_HEX)
            set_cell_margins(qc, top=80, bottom=80, left=140, right=120)
            tcPr = qc._tc.get_or_add_tcPr()
            tcPr.append(
                parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    f'  <w:left w:val="single" w:sz="24" w:space="0" w:color="{PRIMARY_HEX}"/>'
                    f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
                    f"</w:tcBorders>"
                )
            )
            qp = qc.paragraphs[0]
            qp.paragraph_format.space_after = Pt(0)
            add_inline_runs(qp, blk["text"], base_size=9.2, base_color=SUBHEAD_RGB)
            sp_q = doc.add_paragraph()
            sp_q.paragraph_format.space_after = Pt(3)

        elif btype == "list":
            for idx, (is_ordered, item_text) in enumerate(blk["items"], 1):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.24)
                p.paragraph_format.first_line_indent = Inches(-0.16)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.13
                prefix = f"{idx}. " if is_ordered else "• "
                pr = p.add_run(prefix)
                pr.font.name = "Calibri"
                pr.font.size = Pt(9.5)
                pr.font.color.rgb = PRIMARY_RGB
                pr.bold = True
                add_inline_runs(p, item_text, base_size=9.5, base_color=BODY_RGB)

        elif btype == "code":
            ct = doc.add_table(rows=1, cols=1)
            ct.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(ct, color=BORDER_HEX, sz="4")
            cc = ct.cell(0, 0)
            cc.width = Inches(usable_w)
            set_cell_shading(cc, CODE_BG_HEX)
            set_cell_margins(cc, top=80, bottom=80, left=110, right=110)
            cp = cc.paragraphs[0]
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.08
            cr = cp.add_run(blk["text"])
            cr.font.name = "Menlo"
            cr.font.size = Pt(7.6)
            cr.font.color.rgb = BODY_RGB
            sp_c = doc.add_paragraph()
            sp_c.paragraph_format.space_after = Pt(3)

        elif btype == "table":
            header = blk["header"]
            rows = blk["rows"]
            ncols = len(header)
            tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            set_table_borders(tbl, color=BORDER_HEX, sz="4")

            # Proportional column widths based on average text length
            col_weights = []
            for ci in range(ncols):
                lengths = [len(header[ci])] + [len(r[ci]) for r in rows]
                avg_len = max(min(sum(lengths) / len(lengths), 65), 6)
                col_weights.append(avg_len)
            total_w = sum(col_weights)
            col_widths = [Inches(usable_w * (w / total_w)) for w in col_weights]

            font_sz = 7.4 if ncols >= 9 else (8.0 if ncols >= 6 else 8.6)

            set_row_header(tbl.rows[0])
            set_row_cant_split(tbl.rows[0])
            for ci, htext in enumerate(header):
                cell = tbl.cell(0, ci)
                cell.width = col_widths[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, PRIMARY_HEX)
                set_cell_margins(cell, top=65, bottom=65, left=70, right=70)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                add_inline_runs(
                    p, htext, base_size=font_sz, base_color=RGBColor(0xFF, 0xFF, 0xFF), base_bold=True
                )

            for ri, rdata in enumerate(rows):
                row_obj = tbl.rows[ri + 1]
                set_row_cant_split(row_obj)
                fill = ZEBRA_HEX if ri % 2 == 1 else "FFFFFF"
                for ci, val in enumerate(rdata):
                    cell = tbl.cell(ri + 1, ci)
                    cell.width = col_widths[ci]
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    if fill != "FFFFFF":
                        set_cell_shading(cell, fill)
                    set_cell_margins(cell, top=55, bottom=55, left=70, right=70)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.08
                    add_inline_runs(p, val, base_size=font_sz, base_color=BODY_RGB)

            sp_t = doc.add_paragraph()
            sp_t.paragraph_format.space_after = Pt(4)

        elif btype == "image":
            img_path = REPORTS_DIR / blk["path"]
            if img_path.exists():
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(6)
                ip.paragraph_format.space_after = Pt(2)
                ip.paragraph_format.keep_with_next = True
                ip.add_run().add_picture(str(img_path), width=Inches(6.2))
                if blk["caption"]:
                    cp = doc.add_paragraph()
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.space_before = Pt(0)
                    cp.paragraph_format.space_after = Pt(7)
                    add_inline_runs(cp, blk["caption"], base_size=8.6, base_color=MUTED_RGB, base_italic=True)

    doc.save(str(DOCX_PATH))
    print(f"Wrote DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# HTML -> PDF Builder via Headless Chrome (1:1 NUTECH Style)
# ---------------------------------------------------------------------------
def img_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_pdf(blocks: list[dict]) -> None:
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome is None:
        raise FileNotFoundError("Google Chrome or Brave Browser not found in /Applications/")

    logo_uri = img_to_data_uri(LOGO_PATH) if LOGO_PATH.exists() else ""

    body_parts: list[str] = []
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = blk["level"]
            cls = ' class="part-break"' if lvl == 1 else ""
            body_parts.append(f"<h{lvl}{cls}>{inline_md_to_html(blk['text'])}</h{lvl}>")
        elif btype == "paragraph":
            body_parts.append(f"<p>{inline_md_to_html(blk['text'])}</p>")
        elif btype == "quote":
            body_parts.append(f"<blockquote>{inline_md_to_html(blk['text'])}</blockquote>")
        elif btype == "list":
            tag = "ol" if blk["items"][0][0] else "ul"
            lis = "".join(f"<li>{inline_md_to_html(t)}</li>" for _, t in blk["items"])
            body_parts.append(f"<{tag}>{lis}</{tag}>")
        elif btype == "code":
            body_parts.append(f"<pre><code>{html.escape(blk['text'])}</code></pre>")
        elif btype == "table":
            ncols = len(blk["header"])
            tcls = "dense-table" if ncols >= 9 else ("med-table" if ncols >= 6 else "std-table")
            colgroup = ""
            if tcls == "med-table":
                col_weights = []
                for ci in range(ncols):
                    lengths = [len(blk["header"][ci])] + [len(r[ci]) for r in blk["rows"]]
                    avg_len = max(min(sum(lengths) / len(lengths), 55), 10)
                    col_weights.append(avg_len)
                total_w = sum(col_weights)
                colgroup = "<colgroup>" + "".join(
                    f'<col style="width:{(w / total_w) * 100:.1f}%"/>' for w in col_weights
                ) + "</colgroup>"
            ths = "".join(f"<th>{inline_md_to_html(h)}</th>" for h in blk["header"])
            trs = []
            for r in blk["rows"]:
                tds = "".join(f"<td>{inline_md_to_html(c)}</td>" for c in r)
                trs.append(f"<tr>{tds}</tr>")
            body_parts.append(
                f'<div class="table-wrap"><table class="{tcls}">{colgroup}<thead><tr>{ths}</tr></thead>'
                f"<tbody>{''.join(trs)}</tbody></table></div>"
            )
        elif btype == "image":
            img_path = REPORTS_DIR / blk["path"]
            if img_path.exists():
                uri = img_to_data_uri(img_path)
                cap_html = f"<figcaption>{inline_md_to_html(blk['caption'])}</figcaption>" if blk["caption"] else ""
                body_parts.append(
                    f'<figure><img src="{uri}" alt="{html.escape(blk["alt"])}"/>{cap_html}</figure>'
                )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Assignment 4 Final Report — AI-Based Airline Flight Delay Prediction</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.65in 0.65in 0.65in;
  }}
  @page :first {{
    margin: 0.72in 0.78in 0.72in 0.78in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Calibri, Helvetica, Arial, sans-serif;
    color: #{BODY_HEX};
    font-size: 9.2pt;
    line-height: 1.40;
    margin: 0;
  }}
  /* Cover Page */
  .cover {{
    page-break-after: always;
    text-align: center;
    padding-top: 18pt;
  }}
  .cover .uni {{
    font-size: 21pt;
    font-weight: 700;
    color: #{PRIMARY_HEX};
    margin: 0 0 14pt 0;
  }}
  .cover .logo {{
    width: 122pt;
    height: auto;
    margin: 4pt auto 14pt auto;
    display: block;
  }}
  .cover .dept {{
    font-size: 16.5pt;
    font-weight: 700;
    color: #{PRIMARY_HEX};
    margin: 0 0 16pt 0;
  }}
  .cover .meta {{
    font-size: 13.5pt;
    line-height: 1.65;
    color: #{BODY_HEX};
    margin: 0 0 20pt 0;
  }}
  .cover .meta .assign {{
    color: #{PRIMARY_HEX};
    font-weight: 700;
    font-size: 14.5pt;
  }}
  .cover .banner {{
    background: #{TINT_HEX};
    border: 1.5pt solid #{PRIMARY_HEX};
    border-radius: 4pt;
    padding: 14pt 16pt;
    margin: 0 auto 24pt auto;
    max-width: 94%;
  }}
  .cover .banner .proj-title {{
    font-size: 13pt;
    font-weight: 700;
    color: #{PRIMARY_HEX};
    margin-bottom: 4pt;
  }}
  .cover .banner .proj-sub {{
    font-size: 9.8pt;
    font-style: italic;
    color: #{SUBHEAD_HEX};
  }}
  .cover .sub-table {{
    width: 94%;
    margin: 0 auto;
    border-collapse: collapse;
    text-align: left;
  }}
  .cover .sub-table th {{
    background: #{PRIMARY_HEX};
    color: #FFFFFF;
    padding: 8pt 12pt;
    font-size: 10.5pt;
    border: 0.75pt solid #{PRIMARY_HEX};
  }}
  .cover .sub-table td {{
    padding: 10pt 12pt;
    font-size: 10.5pt;
    font-weight: 600;
    border: 0.75pt solid #{BORDER_HEX};
    vertical-align: top;
    line-height: 1.5;
  }}

  /* Headings */
  h1.part-break {{
    page-break-before: always;
    font-size: 15.5pt;
    color: #{PRIMARY_HEX};
    border-bottom: 2pt solid #{PRIMARY_HEX};
    padding-bottom: 4pt;
    margin: 0 0 10pt 0;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 13pt;
    color: #{PRIMARY_HEX};
    border-bottom: 1pt solid #{BORDER_HEX};
    padding-bottom: 3pt;
    margin: 14pt 0 7pt 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.8pt;
    color: #{SUBHEAD_HEX};
    margin: 10pt 0 4pt 0;
    page-break-after: avoid;
  }}
  h4 {{
    font-size: 9.8pt;
    color: #{SUBHEAD_HEX};
    margin: 8pt 0 3pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6pt 0; text-align: left; }}
  ul, ol {{ margin: 0 0 7pt 0; padding-left: 18pt; }}
  li {{ margin-bottom: 3pt; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 8.2pt;
    background: #{CODE_BG_HEX};
    color: #{PRIMARY_HEX};
    padding: 0.5pt 3pt;
    border-radius: 2pt;
  }}
  pre {{
    background: #{CODE_BG_HEX};
    border: 0.75pt solid #{BORDER_HEX};
    border-radius: 3pt;
    padding: 8pt 10pt;
    overflow-x: hidden;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 5pt 0 8pt 0;
    page-break-inside: avoid;
  }}
  pre code {{
    background: transparent;
    color: #{BODY_HEX};
    font-size: 7.4pt;
    line-height: 1.38;
    padding: 0;
  }}
  blockquote {{
    background: #{TINT_HEX};
    border-left: 3.5pt solid #{PRIMARY_HEX};
    margin: 6pt 0 8pt 0;
    padding: 7pt 10pt;
    color: #{SUBHEAD_HEX};
    font-size: 9.1pt;
    page-break-inside: avoid;
  }}

  /* Tables */
  .table-wrap {{ margin: 6pt 0 9pt 0; width: 100%; }}
  table.std-table, table.dense-table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: auto;
  }}
  table.med-table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
  }}
  table.std-table {{ font-size: 8.3pt; }}
  table.med-table {{ font-size: 7.4pt; }}
  table.dense-table {{ font-size: 6.8pt; }}
  table.std-table th, table.med-table th, table.dense-table th {{
    background: #{PRIMARY_HEX};
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 4pt 4.5pt;
    border: 0.6pt solid #{PRIMARY_HEX};
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
  }}
  table.std-table td, table.dense-table td {{
    padding: 3.8pt 4.5pt;
    border: 0.6pt solid #{BORDER_HEX};
    vertical-align: top;
    word-wrap: break-word;
  }}
  table.med-table td {{
    padding: 3.8pt 4.5pt;
    border: 0.6pt solid #{BORDER_HEX};
    vertical-align: top;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  table.dense-table td code {{
    white-space: nowrap;
    font-size: 6.7pt;
  }}
  td code {{
    font-size: 7.4pt;
  }}
  table.std-table tbody tr:nth-child(even),
  table.med-table tbody tr:nth-child(even),
  table.dense-table tbody tr:nth-child(even) {{
    background: #{ZEBRA_HEX};
  }}
  thead {{ display: table-header-group; }}
  tr {{ page-break-inside: avoid; }}

  /* Figures */
  figure {{
    margin: 8pt 0 10pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 96%;
    max-height: 3.7in;
    width: auto;
    height: auto;
    border: 0.5pt solid #{BORDER_HEX};
    border-radius: 2pt;
  }}
  figcaption {{
    font-size: 8.3pt;
    font-style: italic;
    color: #4B5563;
    margin-top: 4pt;
    text-align: center;
  }}
  a {{ color: #{PRIMARY_HEX}; text-decoration: none; }}
</style>
</head>
<body>
  <section class="cover">
    <div class="uni">National University of Technology</div>
    {f'<img class="logo" src="{logo_uri}" alt="NUTECH Logo"/>' if logo_uri else ''}
    <div class="dept">Computer Science Department</div>
    <div class="meta">
      Semester: Fall – 2026<br/>
      Program: Software Engineering<br/>
      Batch: 2024<br/>
      Course: Data Science (Theory)<br/>
      <span class="assign">Assignment: 04</span><br/>
      Due Date: 20th Dec, 2026
    </div>
    <div class="banner">
      <div class="proj-title">Project: AI-Based Airline Flight Delay Prediction and Management System</div>
      <div class="proj-sub">Cumulative Assignment 4 Report (Part A: Revised Assignment 3 + Part B: Tasks 1–6)</div>
    </div>
    <table class="sub-table">
      <thead>
        <tr><th style="width:36%">Submitted To:</th><th style="width:64%">Submitted By:</th></tr>
      </thead>
      <tbody>
        <tr>
          <td>Ma’am Hafsa</td>
          <td>Ammad Hassan Khan Baloch (F24608018)<br/>Dua Wahab Khan (F24608017)</td>
        </tr>
      </tbody>
    </table>
  </section>

  {''.join(body_parts)}
</body>
</html>
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "assignment_4_report.html"
        html_path.write_text(full_html, encoding="utf-8")
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not PDF_PATH.exists():
            raise RuntimeError(f"Chrome PDF export failed (rc={res.returncode}): {res.stderr}")
    print(f"Wrote PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    blocks = parse_markdown_blocks(md_text)
    build_docx(blocks)
    build_pdf(blocks)


if __name__ == "__main__":
    main()
