"""Build Final CCP Submission Report (DOCX & PDF) and Presentation Slides (PPTX).

Renders ``reports/Final_CCP_Report.md`` into:
  - ``reports/Final_CCP_Report.docx``
  - ``reports/Final_CCP_Report.pdf``
mirroring the NUTECH cover page (``reports/assets/nutech_logo.png``) and Deep
Forest Green (``#1B4D3E``) academic palette, and programmatically verifies via
``pypdfium2`` that the PDF main body (Abstract through Section 8, excluding
Cover Page, References, and Appendices) is strictly <= 12 pages.
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
import tempfile
from pathlib import Path

import docx
import pypdfium2 as pdfium
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPORTS_DIR = Path(__file__).resolve().parent
MD_PATH = REPORTS_DIR / "Final_CCP_Report.md"
DOCX_PATH = REPORTS_DIR / "Final_CCP_Report.docx"
PDF_PATH = REPORTS_DIR / "Final_CCP_Report.pdf"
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


def set_cell_margins(cell, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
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
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


# ---------------------------------------------------------------------------
# Inline Markdown tokenizer (bold, italic, inline code, links)
# ---------------------------------------------------------------------------
INLINE_RE = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[([^\]]+)\]\(([^)]+)\))")


def add_inline_runs(
    paragraph,
    text: str,
    *,
    base_size: float = 9.2,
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
            add_inline_runs(
                paragraph,
                tok[2:-2],
                base_size=base_size,
                base_color=base_color,
                base_bold=True,
                base_italic=base_italic,
            )
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Menlo"
            r.font.size = Pt(max(base_size - 1.0, 6.8))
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

        hm = re.match(r"^(#{1,4})\s+(.*)$", s)
        if hm:
            blocks.append({"type": "heading", "level": len(hm.group(1)), "text": hm.group(2).strip()})
            i += 1
            continue

        if s.startswith(">"):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(q_lines)})
            continue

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
# DOCX Builder (1:1 NUTECH Academic Style)
# ---------------------------------------------------------------------------
def build_docx(blocks: list[dict]) -> None:
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.62)
    sec.bottom_margin = Inches(0.62)
    sec.left_margin = Inches(0.70)
    sec.right_margin = Inches(0.70)
    sec.different_first_page_header_footer = True

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("AI-Based Airline Flight Delay Prediction — Final CCP Submission  |  Week 3 of 3")
    hr.font.name = "Calibri"
    hr.font.size = Pt(8.2)
    hr.font.color.rgb = MUTED_RGB

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = fp.add_run("NUTECH — Data Science (Theory), BS Software Engineering  |  Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8.2)
    fr1.font.color.rgb = MUTED_RGB
    fr2 = fp.add_run()
    fr2.font.name = "Calibri"
    fr2.font.size = Pt(8.2)
    fr2.font.color.rgb = MUTED_RGB
    add_page_number_field(fr2)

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

    add_cover_line("National University of Technology", 20.0, PRIMARY_RGB, bold=True, before=14, after=12)

    if LOGO_PATH.exists():
        lp = doc.add_paragraph()
        lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lp.paragraph_format.space_before = Pt(4)
        lp.paragraph_format.space_after = Pt(14)
        lp.add_run().add_picture(str(LOGO_PATH), width=Inches(1.65))

    add_cover_line("Computer Science Department", 16.5, PRIMARY_RGB, bold=True, after=14)
    add_cover_line("Semester: Fall – 2026", 13.5, BODY_RGB, after=4)
    add_cover_line("Course: Data Science (Theory), BS Software Engineering", 13.5, BODY_RGB, after=4)
    add_cover_line("Batch: 2024", 13.5, BODY_RGB, after=6)
    add_cover_line("Submission: Final CCP Report (Week 3 of 3)", 14.5, PRIMARY_RGB, bold=True, after=4)
    add_cover_line("Due Date: 25th Dec, 2026", 13.5, BODY_RGB, after=18)

    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(banner, color=PRIMARY_HEX, sz="12")
    bcell = banner.cell(0, 0)
    bcell.width = Inches(6.7)
    set_cell_shading(bcell, TINT_HEX)
    set_cell_margins(bcell, top=140, bottom=140, left=180, right=180)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    br1 = bp.add_run("AI-Based Airline Flight Delay Prediction — Final CCP Submission\n")
    br1.font.name = "Calibri"
    br1.font.size = Pt(13.2)
    br1.font.color.rgb = PRIMARY_RGB
    br1.bold = True
    br2 = bp.add_run(
        "End-to-End Leak-Free Pre-Departure Modeling, DayofMonth Ablation & Held-Out Nov–Dec 2025 Evaluation"
    )
    br2.font.name = "Calibri"
    br2.font.size = Pt(9.8)
    br2.font.color.rgb = SUBHEAD_RGB
    br2.italic = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(16)
    sp.paragraph_format.space_after = Pt(4)

    sub_tbl = doc.add_table(rows=2, cols=2)
    sub_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(sub_tbl, color=BORDER_HEX, sz="6")
    widths = [Inches(2.4), Inches(4.3)]
    headers = ["Submitted To:", "Submitted By:"]
    values = [
        "Ma’am Hafsa",
        "Ammad Hassan Khan Baloch (F24608018) &\nDua Wahab Khan (F24608017)",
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

    usable_w = 7.10
    for blk in blocks:
        btype = blk["type"]

        if btype == "heading":
            lvl = blk["level"]
            txt = blk["text"]
            if lvl == 1:
                doc.add_page_break()
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.keep_with_next = True
                add_bottom_border(p, color=PRIMARY_HEX, sz="12")
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(14.0)
                r.font.color.rgb = PRIMARY_RGB
                r.bold = True
            elif lvl == 2:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.keep_with_next = True
                add_bottom_border(p, color=BORDER_HEX, sz="6")
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(12.2)
                r.font.color.rgb = PRIMARY_RGB
                r.bold = True
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(7)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(txt)
                r.font.name = "Calibri"
                r.font.size = Pt(10.4)
                r.font.color.rgb = SUBHEAD_RGB
                r.bold = True

        elif btype == "paragraph":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.12
            add_inline_runs(p, blk["text"], base_size=9.0, base_color=BODY_RGB)

        elif btype == "quote":
            qt = doc.add_table(rows=1, cols=1)
            qt.alignment = WD_TABLE_ALIGNMENT.CENTER
            qc = qt.cell(0, 0)
            qc.width = Inches(usable_w)
            set_cell_shading(qc, TINT_HEX)
            set_cell_margins(qc, top=65, bottom=65, left=120, right=100)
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
            add_inline_runs(qp, blk["text"], base_size=8.8, base_color=SUBHEAD_RGB)

        elif btype == "list":
            for idx, (is_ordered, item_text) in enumerate(blk["items"], 1):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.22)
                p.paragraph_format.first_line_indent = Inches(-0.15)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2.5)
                p.paragraph_format.line_spacing = 1.10
                prefix = f"{idx}. " if is_ordered else "• "
                pr = p.add_run(prefix)
                pr.font.name = "Calibri"
                pr.font.size = Pt(9.0)
                pr.font.color.rgb = PRIMARY_RGB
                pr.bold = True
                add_inline_runs(p, item_text, base_size=9.0, base_color=BODY_RGB)

        elif btype == "code":
            ct = doc.add_table(rows=1, cols=1)
            ct.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(ct, color=BORDER_HEX, sz="4")
            cc = ct.cell(0, 0)
            cc.width = Inches(usable_w)
            set_cell_shading(cc, CODE_BG_HEX)
            set_cell_margins(cc, top=65, bottom=65, left=95, right=95)
            cp = cc.paragraphs[0]
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.06
            cr = cp.add_run(blk["text"])
            cr.font.name = "Menlo"
            cr.font.size = Pt(7.4)
            cr.font.color.rgb = BODY_RGB

        elif btype == "table":
            header = blk["header"]
            rows = blk["rows"]
            ncols = len(header)
            tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            set_table_borders(tbl, color=BORDER_HEX, sz="4")

            col_weights = []
            for ci in range(ncols):
                lengths = [len(header[ci])] + [len(r[ci]) for r in rows]
                avg_len = max(min(sum(lengths) / len(lengths), 60), 6)
                col_weights.append(avg_len)
            total_w = sum(col_weights)
            col_widths = [Inches(usable_w * (w / total_w)) for w in col_weights]

            font_sz = 7.0 if ncols >= 8 else (7.6 if ncols >= 6 else 8.3)

            set_row_header(tbl.rows[0])
            set_row_cant_split(tbl.rows[0])
            for ci, htext in enumerate(header):
                cell = tbl.cell(0, ci)
                cell.width = col_widths[ci]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_shading(cell, PRIMARY_HEX)
                set_cell_margins(cell, top=50, bottom=50, left=60, right=60)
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
                    set_cell_margins(cell, top=45, bottom=45, left=60, right=60)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.05
                    add_inline_runs(p, val, base_size=font_sz, base_color=BODY_RGB)

            sp_t = doc.add_paragraph()
            sp_t.paragraph_format.space_after = Pt(3)

        elif btype == "image":
            img_path = REPORTS_DIR / blk["path"]
            if img_path.exists():
                ip = doc.add_paragraph()
                ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(4)
                ip.paragraph_format.space_after = Pt(1)
                ip.paragraph_format.keep_with_next = True
                ip.add_run().add_picture(str(img_path), width=Inches(5.85))
                if blk["caption"]:
                    cp = doc.add_paragraph()
                    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    cp.paragraph_format.space_before = Pt(0)
                    cp.paragraph_format.space_after = Pt(5)
                    add_inline_runs(cp, blk["caption"], base_size=8.1, base_color=MUTED_RGB, base_italic=True)

    doc.save(str(DOCX_PATH))
    print(f"Wrote DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# HTML -> PDF Builder via Headless Chrome + Exact Main-Body Page Verification
# ---------------------------------------------------------------------------
def img_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_pdf_and_verify_pages(blocks: list[dict]) -> tuple[int, int]:
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if chrome is None:
        raise FileNotFoundError("Google Chrome or Brave Browser not found in /Applications/")

    logo_uri = img_to_data_uri(LOGO_PATH) if LOGO_PATH.exists() else ""

    body_parts: list[str] = []
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = blk["level"]
            cls = ' class="backmatter-break"' if lvl == 1 else ""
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
            tcls = "dense-table" if ncols >= 8 else ("med-table" if ncols >= 6 else "std-table")
            colgroup = ""
            if tcls == "med-table":
                col_weights = []
                for ci in range(ncols):
                    lengths = [len(blk["header"][ci])] + [len(r[ci]) for r in blk["rows"]]
                    avg_len = max(min(sum(lengths) / len(lengths), 52), 9)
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
<title>AI-Based Airline Flight Delay Prediction — Final CCP Submission</title>
<style>
  @page {{
    size: letter;
    margin: 0.56in 0.58in 0.58in 0.58in;
  }}
  @page :first {{
    margin: 0.72in 0.78in 0.72in 0.78in;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Calibri, Helvetica, Arial, sans-serif;
    color: #{BODY_HEX};
    font-size: 9.05pt;
    line-height: 1.38;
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
    font-size: 13pt;
    line-height: 1.65;
    color: #{BODY_HEX};
    margin: 0 0 20pt 0;
  }}
  .cover .meta .assign {{
    color: #{PRIMARY_HEX};
    font-weight: 700;
    font-size: 14pt;
  }}
  .cover .banner {{
    background: #{TINT_HEX};
    border: 1.5pt solid #{PRIMARY_HEX};
    border-radius: 4pt;
    padding: 14pt 16pt;
    margin: 0 auto 24pt auto;
    max-width: 96%;
  }}
  .cover .banner .proj-title {{
    font-size: 13pt;
    font-weight: 700;
    color: #{PRIMARY_HEX};
    margin-bottom: 5pt;
  }}
  .cover .banner .proj-sub {{
    font-size: 9.6pt;
    font-style: italic;
    color: #{SUBHEAD_HEX};
  }}
  .cover .sub-table {{
    width: 96%;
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
  h1.backmatter-break {{
    page-break-before: always;
    font-size: 13.5pt;
    color: #{PRIMARY_HEX};
    border-bottom: 1.8pt solid #{PRIMARY_HEX};
    padding-bottom: 3pt;
    margin: 0 0 8pt 0;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11.6pt;
    color: #{PRIMARY_HEX};
    border-bottom: 0.9pt solid #{BORDER_HEX};
    padding-bottom: 2pt;
    margin: 10pt 0 5pt 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #{SUBHEAD_HEX};
    margin: 7pt 0 3pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.5pt 0; text-align: left; }}
  ul, ol {{ margin: 0 0 5pt 0; padding-left: 16pt; }}
  li {{ margin-bottom: 2pt; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 7.7pt;
    background: #{CODE_BG_HEX};
    color: #{PRIMARY_HEX};
    padding: 0.4pt 2.5pt;
    border-radius: 2pt;
  }}

  /* Tables */
  .table-wrap {{ margin: 4.5pt 0 6.5pt 0; width: 100%; }}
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
  table.std-table {{ font-size: 7.9pt; }}
  table.med-table {{ font-size: 7.1pt; }}
  table.dense-table {{ font-size: 6.45pt; }}
  table.std-table th, table.med-table th, table.dense-table th {{
    background: #{PRIMARY_HEX};
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 3.2pt 4pt;
    border: 0.55pt solid #{PRIMARY_HEX};
  }}
  th code {{
    background: rgba(255, 255, 255, 0.18);
    color: #FFFFFF;
  }}
  table.std-table td, table.dense-table td {{
    padding: 3pt 4pt;
    border: 0.55pt solid #{BORDER_HEX};
    vertical-align: top;
    word-wrap: break-word;
  }}
  table.med-table td {{
    padding: 3pt 4pt;
    border: 0.55pt solid #{BORDER_HEX};
    vertical-align: top;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  table.dense-table td code {{
    white-space: nowrap;
    font-size: 6.35pt;
  }}
  td code {{
    font-size: 7.0pt;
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
    margin: 6pt 0 8pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 96%;
    max-height: 2.95in;
    width: auto;
    height: auto;
    border: 0.5pt solid #{BORDER_HEX};
    border-radius: 2pt;
  }}
  figcaption {{
    font-size: 7.8pt;
    font-style: italic;
    color: #4B5563;
    margin-top: 2.5pt;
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
      Course: Data Science (Theory), BS Software Engineering<br/>
      Batch: 2024<br/>
      <span class="assign">Submission: Final CCP Report (Week 3 of 3)</span><br/>
      Due Date: 25th Dec, 2026
    </div>
    <div class="banner">
      <div class="proj-title">AI-Based Airline Flight Delay Prediction — Final CCP Submission</div>
      <div class="proj-sub">End-to-End Leak-Free Pre-Departure Modeling, DayofMonth Ablation &amp; Held-Out Nov–Dec 2025 Evaluation</div>
    </div>
    <table class="sub-table">
      <thead>
        <tr><th style="width:36%">Submitted To:</th><th style="width:64%">Submitted By:</th></tr>
      </thead>
      <tbody>
        <tr>
          <td>Ma’am Hafsa</td>
          <td>Ammad Hassan Khan Baloch (F24608018) &amp;<br/>Dua Wahab Khan (F24608017)</td>
        </tr>
      </tbody>
    </table>
  </section>

  {''.join(body_parts)}
</body>
</html>
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = Path(tmpdir) / "final_ccp_report.html"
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

    pdf = pdfium.PdfDocument(str(PDF_PATH))
    total_pages = len(pdf)
    ref_page_1idx: int | None = None
    for idx in range(total_pages):
        norm_txt = " ".join(pdf[idx].get_textpage().get_text_range().split())
        if "14 CFR Part 234 Technical Directive" in norm_txt and "References" in norm_txt:
            ref_page_1idx = idx + 1
            break
    pdf.close()

    if ref_page_1idx is None:
        raise RuntimeError("Could not locate References page in generated PDF for page-budget check.")

    # Page 1 = Cover Page; Pages 2..(ref_page_1idx - 1) = Main Body
    main_body_pages = ref_page_1idx - 2
    backmatter_pages = total_pages - ref_page_1idx + 1
    print(
        f"Wrote PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes) | "
        f"Cover=1p, Main Body={main_body_pages}p (limit <=12p), "
        f"References+Appendices={backmatter_pages}p, Total={total_pages}p"
    )
    assert 1 <= main_body_pages <= 12, (
        f"Main body exceeded 12-page limit: got {main_body_pages} pages!"
    )
    return main_body_pages, total_pages


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    blocks = parse_markdown_blocks(md_text)
    build_docx(blocks)
    build_pdf_and_verify_pages(blocks)
    try:
        from build_final_ccp_presentation import build_presentation
    except ModuleNotFoundError:
        from reports.build_final_ccp_presentation import build_presentation
    build_presentation()


if __name__ == "__main__":
    main()
