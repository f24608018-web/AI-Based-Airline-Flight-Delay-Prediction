"""Generate the 11-slide Final CCP Presentation deck (reports/Final_CCP_Presentation.pptx).

Uses python-pptx with a 16:9 widescreen canvas (13.333" x 7.5"), the NUTECH
Deep Forest Green (#1B4D3E) academic theme, clean metric cards and tables, and
aspect-ratio-preserved 300 DPI PNG figures:
  - reports/assets/nutech_logo.png
  - reports/figures/architecture_diagram.png
  - reports/figures/final_test_comparison.png
  - reports/figures/final_test_calibration_pr.png
  - reports/figures/a4_feature_importance.png
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPORTS_DIR = Path(__file__).resolve().parent
PPTX_PATH = REPORTS_DIR / "Final_CCP_Presentation.pptx"
LOGO_PATH = REPORTS_DIR / "assets" / "nutech_logo.png"
FIG_DIR = REPORTS_DIR / "figures"

# NUTECH Deep Forest Green Palette
C_GREEN = RGBColor(0x1B, 0x4D, 0x3E)
C_DARK_GREEN = RGBColor(0x11, 0x33, 0x29)
C_SLATE = RGBColor(0x2C, 0x3E, 0x50)
C_BODY = RGBColor(0x1F, 0x29, 0x37)
C_MUTED = RGBColor(0x4B, 0x55, 0x63)
C_TINT = RGBColor(0xF0, 0xF7, 0xF4)
C_ZEBRA = RGBColor(0xF7, 0xFA, 0xF8)
C_BORDER = RGBColor(0xD1, 0xDD, 0xD8)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_CODE_BG = RGBColor(0x0F, 0x17, 0x2A)
C_CODE_FG = RGBColor(0xE2, 0xE8, 0xF0)

SLIDE_W = 13.333
SLIDE_H = 7.500
TOTAL_SLIDES = 11


def add_header_and_footer(slide, title: str, subtitle: str, slide_num: int) -> None:
    """Render top Deep Forest Green banner and clean bottom academic footer."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(SLIDE_W), Inches(0.95)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_GREEN
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.11), Inches(11.4), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = "Calibri"
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.name = "Calibri"
    r2.font.size = Pt(11.5)
    r2.font.italic = True
    r2.font.color.rgb = RGBColor(0xD1, 0xFA, 0xE5)

    # Bottom thin divider + footer
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.06), Inches(SLIDE_W - 1.10), Inches(0.015)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.10), Inches(10.5), Inches(0.30))
    fp = ft.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = (
        "NUTECH Islamabad  |  Data Science (Theory) Final CCP  |  "
        "Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017)"
    )
    fr.font.name = "Calibri"
    fr.font.size = Pt(9.5)
    fr.font.color.rgb = C_MUTED

    nt = slide.shapes.add_textbox(Inches(11.4), Inches(7.10), Inches(1.38), Inches(0.30))
    np_p = nt.text_frame.paragraphs[0]
    np_p.alignment = PP_ALIGN.RIGHT
    nr = np_p.add_run()
    nr.text = f"Slide {slide_num} / {TOTAL_SLIDES}"
    nr.font.name = "Calibri"
    nr.font.size = Pt(9.5)
    nr.font.bold = True
    nr.font.color.rgb = C_GREEN


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: list[tuple[str, str]],
    *,
    fill_rgb: RGBColor = C_WHITE,
    border_rgb: RGBColor = C_BORDER,
    font_pt: float = 12.0,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.adjustments[0] = 0.03
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.color.rgb = border_rgb
    box.line.width = Pt(1.1)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(height - 0.22)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    ph = tf.paragraphs[0]
    ph.space_after = Pt(6)
    rh = ph.add_run()
    rh.text = heading
    rh.font.name = "Calibri"
    rh.font.size = Pt(14.5)
    rh.font.bold = True
    rh.font.color.rgb = C_GREEN

    for lead, body in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4.5)
        rb = p.add_run()
        rb.text = f"• {lead}: " if lead else "• "
        rb.font.name = "Calibri"
        rb.font.size = Pt(font_pt)
        rb.font.bold = True
        rb.font.color.rgb = C_SLATE

        rt = p.add_run()
        rt.text = body
        rt.font.name = "Calibri"
        rt.font.size = Pt(font_pt)
        rt.font.color.rgb = C_BODY


def add_kpi_tile(
    slide, left: float, top: float, width: float, height: float, label: str, value: str, sub: str
) -> None:
    tile = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tile.adjustments[0] = 0.05
    tile.fill.solid()
    tile.fill.fore_color.rgb = C_TINT
    tile.line.color.rgb = C_GREEN
    tile.line.width = Pt(1.25)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.10), Inches(top + 0.08), Inches(width - 0.20), Inches(height - 0.14)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    r1.font.color.rgb = C_SLATE

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(2)
    p2.space_after = Pt(2)
    r2 = p2.add_run()
    r2.text = value
    r2.font.name = "Calibri"
    r2.font.size = Pt(20)
    r2.font.bold = True
    r2.font.color.rgb = C_GREEN

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = "Calibri"
    r3.font.size = Pt(9.2)
    r3.font.color.rgb = C_MUTED


def add_fitted_image(
    slide, img_path: Path, box_left: float, box_top: float, box_w: float, box_h: float
) -> None:
    """Place PNG centered inside bounding box while strictly preserving aspect ratio."""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    aspect = px_w / px_h
    box_aspect = box_w / box_h
    if aspect >= box_aspect:
        draw_w = box_w
        draw_h = box_w / aspect
    else:
        draw_h = box_h
        draw_w = box_h * aspect
    x = box_left + (box_w - draw_w) / 2.0
    y = box_top + (box_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(draw_w), height=Inches(draw_h))


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    *,
    font_pt: float = 10.2,
    highlight_last_row: bool = False,
) -> None:
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, h_txt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_GREEN
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_txt
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, r_vals in enumerate(rows):
        is_hi = highlight_last_row and (ri == len(rows) - 1)
        bg = C_TINT if is_hi else (C_ZEBRA if ri % 2 == 1 else C_WHITE)
        for ci, val in enumerate(r_vals):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = "Calibri"
            r.font.size = Pt(font_pt)
            r.font.bold = is_hi or (ci == 0)
            r.font.color.rgb = C_GREEN if is_hi else C_BODY


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # Slide 1: Cover / Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg_band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(SLIDE_W), Inches(2.15))
    bg_band.fill.solid()
    bg_band.fill.fore_color.rgb = C_GREEN
    bg_band.line.fill.background()

    if LOGO_PATH.is_file():
        add_fitted_image(s1, LOGO_PATH, 0.65, 0.28, 1.55, 1.55)

    t1 = s1.shapes.add_textbox(Inches(2.40), Inches(0.38), Inches(10.3), Inches(1.45))
    tf1 = t1.text_frame
    tf1.word_wrap = True
    p_u = tf1.paragraphs[0]
    ru = p_u.add_run()
    ru.text = "NATIONAL UNIVERSITY OF TECHNOLOGY (NUTECH), ISLAMABAD"
    ru.font.name = "Calibri"
    ru.font.size = Pt(15)
    ru.font.bold = True
    ru.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    p_d = tf1.add_paragraph()
    rd = p_d.add_run()
    rd.text = "Computer Science Department  •  BS Software Engineering (Batch 2024)  •  Data Science (Theory)"
    rd.font.name = "Calibri"
    rd.font.size = Pt(13)
    rd.font.color.rgb = C_WHITE

    p_w = tf1.add_paragraph()
    rw = p_w.add_run()
    rw.text = "Final CCP Presentation (Week 3 of 3)  |  Due Date: 25th Dec, 2026"
    rw.font.name = "Calibri"
    rw.font.size = Pt(13)
    rw.font.bold = True
    rw.font.color.rgb = C_WHITE

    # Main Title Banner Card
    card1 = s1.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(2.50), Inches(11.83), Inches(2.25)
    )
    card1.adjustments[0] = 0.03
    card1.fill.solid()
    card1.fill.fore_color.rgb = C_TINT
    card1.line.color.rgb = C_GREEN
    card1.line.width = Pt(1.8)

    ctb = s1.shapes.add_textbox(Inches(1.05), Inches(2.75), Inches(11.23), Inches(1.80))
    ctf = ctb.text_frame
    ctf.word_wrap = True
    cp1 = ctf.paragraphs[0]
    cr1 = cp1.add_run()
    cr1.text = "AI-Based Airline Flight Delay Prediction — Final CCP Submission"
    cr1.font.name = "Calibri"
    cr1.font.size = Pt(28)
    cr1.font.bold = True
    cr1.font.color.rgb = C_GREEN

    cp2 = ctf.add_paragraph()
    cp2.space_before = Pt(8)
    cr2 = cp2.add_run()
    cr2.text = (
        "Leak-Free Pre-Departure Modeling, DayofMonth Validation Ablation, Platt Calibration & "
        "One-Time Held-Out Nov–Dec 2025 Evaluation Across 7.00M U.S. BTS Flight Records"
    )
    cr2.font.name = "Calibri"
    cr2.font.size = Pt(15)
    cr2.font.color.rgb = C_SLATE

    # KPI Strip + Authors on Cover
    add_kpi_tile(s1, 0.75, 5.02, 2.80, 1.15, "2025 BTS CENSUS", "7,001,619", "6,879,483 Completed Flights")
    add_kpi_tile(s1, 3.76, 5.02, 2.80, 1.15, "LOCKED FEATURES", "15 Cols", "+0.0186 Val PR-AUC Ablation")
    add_kpi_tile(s1, 6.77, 5.02, 2.80, 1.15, "NOV–DEC TEST PR-AUC", "0.3383", "95% CI [0.3368, 0.3397] (+42.7%)")
    add_kpi_tile(s1, 9.78, 5.02, 2.80, 1.15, "GREEN CPU COMPUTE", "1.995 Wh", "478.8s Total  •  49/49 Pytest")

    sub_tb = s1.shapes.add_textbox(Inches(0.75), Inches(6.42), Inches(11.83), Inches(0.75))
    sp = sub_tb.text_frame.paragraphs[0]
    sr = sp.add_run()
    sr.text = (
        "Submitted To: Ma’am Hafsa     |     "
        "Submitted By: Ammad Hassan Khan Baloch (F24608018)  &  Dua Wahab Khan (F24608017)"
    )
    sr.font.name = "Calibri"
    sr.font.size = Pt(14)
    sr.font.bold = True
    sr.font.color.rgb = C_SLATE

    # ------------------------------------------------------------------
    # Slide 2: Problem Formulation & Stakeholder Conflicts
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s2,
        "1. Problem Formulation & Stakeholder Ecosystem",
        "Predicting U.S. DOT arrival delays (ArrDelay >= 15 min) strictly prior to pushback",
        2,
    )
    add_card(
        s2,
        0.55,
        1.20,
        5.95,
        5.60,
        "Operational Problem & Federal Target Rule",
        [
            (
                "Cascading Rotational Bottleneck",
                "71.64% of 2025 delay minutes stem from LateAircraftDelay (39.19%) and CarrierDelay (32.45%); delayed flights average 72.94 min late vs. -6.00 min overall median.",
            ),
            (
                "Canonical DOT Target (14 CFR Part 234)",
                "IsDelayed = 1(ArrDelay >= 15) on completed flights — verified 0 mismatches against ArrDel15 across all 6,879,483 deduplicated flights.",
            ),
            (
                "Structural Disruption Separation",
                "102,876 Cancelled (1.47%) and 19,258 Diverted (0.28%) flights lack ArrDelay and are audited separately rather than fabricated.",
            ),
            (
                "Moderate Imbalance (3.48 : 1)",
                "77.69% On-Time vs. 22.31% Delayed requires PR-AUC selection, threshold tuning, and probability calibration instead of raw accuracy.",
            ),
        ],
        font_pt=12.2,
    )
    add_card(
        s2,
        6.80,
        1.20,
        5.98,
        5.60,
        "Stakeholders & Competing Operational Goals",
        [
            (
                "Traveling Passengers",
                "Prioritize high Delayed Recall (62.57% @ t_raw=0.4583) to protect tight hub layovers, accepting precautionary alerts.",
            ),
            (
                "Airline Network Operations (NOCs)",
                "Balance Recall vs. Precision — reserve-crew dispatches and aircraft swaps penalize false alarms; excessive padding idles fleets.",
            ),
            (
                "Airport Authorities & FAA ATC",
                "Need calibrated hourly/hub risk curves (05:00 trough -> 19:00 peak) to stage gates, de-icing, and Ground Delay Programs.",
            ),
            (
                "U.S. DOT Regulators",
                "Require honest calibrated probabilities (Brier < Prior) plus mandatory cancellation co-reporting to prevent gaming.",
            ),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=12.2,
    )

    # ------------------------------------------------------------------
    # Slide 3: Dataset Audit & Locked 15-Feature Pre-Departure Pipeline
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s3,
        "2. 2025 BTS Data Audit & 15-Feature Leak-Free Schema",
        "Strict forward-chaining chronological split across 6,879,483 deduplicated completed flights",
        3,
    )
    add_styled_table(
        s3,
        0.55,
        1.18,
        12.23,
        1.95,
        ["Chronological Split", "Date Range (2025)", "Completed Rows", "Delayed (>=15m)", "Delay Rate", "Strict Pipeline Role"],
        [
            ["Train Split", "Jan 1 – Aug 31", "4,592,366", "1,052,245", "22.91%", "Fit m=100 encoders, scalers, HGB & 500k tail Platt"],
            ["Validation Split", "Sep 1 – Oct 31", "1,159,898", "215,110", "18.55%", "HGB grid tuning, opt threshold, DayofMonth ablation"],
            ["Held-Out Test (Locked)", "Nov 1 – Dec 31", "1,127,219", "267,283", "23.71%", "Unlocked ONCE in final_test_eval.py (1,000 bootstraps)"],
        ],
        [2.05, 1.75, 1.55, 1.55, 1.18, 4.15],
        font_pt=10.5,
        highlight_last_row=True,
    )
    add_card(
        s3,
        0.55,
        3.35,
        6.00,
        3.48,
        "Locked 15 Pre-Departure Features (0 Leakage)",
        [
            ("Schedule & Calendar (5)", "Distance, Month, DayOfWeek, is_weekend, dep_hour (with 2400 -> 0000 wrap)."),
            ("Cyclical Clock Sin/Cos (6)", "month_sin/cos, crs_dep_sin/cos, crs_arr_sin/cos preserving midnight continuity."),
            ("Train-Only Target Encodings (4)", "origin_te (349), dest_te (349), airline_te (14), airline_origin_te (1,611) with m=100 smoothing."),
            ("Pruned Overfit Feature (-1)", "DayofMonth removed in Week 3 after scoring -0.0103 in permutation importance."),
        ],
        font_pt=11.5,
    )
    add_card(
        s3,
        6.80,
        3.35,
        5.98,
        3.48,
        "Leakage Firewall & Data Hygiene Guards",
        [
            ("13 Forbidden Columns Stripped", "DepTime, DepDelay, ArrTime, ArrDelay, ArrDel15, Cancelled, Diverted & 5 cause cols blocked."),
            ("Duplicate Resolution", "1 exact completed duplicate dropped; 2,656 distinct multi-leg key collisions preserved."),
            ("Unseen Category Safety", "Cold-start Val/Test routes fall back cleanly to global Train mean (0.229129) with 0 NaNs."),
            ("Static Holdout Guard", "Automated pytest check verifies train/tuning/ablation scripts never reference test.parquet."),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.5,
    )

    # ------------------------------------------------------------------
    # Slide 4: Modular Solution Architecture
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s4,
        "3. End-to-End Modular Solution Architecture",
        "Native scikit-learn HistGradientBoostingClassifier + single entry-point run_pipeline.py",
        4,
    )
    arch_png = FIG_DIR / "architecture_diagram.png"
    if arch_png.is_file():
        add_fitted_image(s4, arch_png, 0.50, 1.12, 8.35, 5.75)

    add_card(
        s4,
        9.05,
        1.15,
        3.75,
        5.70,
        "Engineering Highlights",
        [
            ("Native Histogram GBDT", "Avoids macOS LightGBM libomp.dylib failure while keeping O(bins) speed on 4.59M rows."),
            ("Train-Only State", "Encoders (m=100), StandardScaler, and 500k Train-tail Platt sigmoid fit strictly on Train."),
            ("Single CLI Orchestrator", "run_pipeline.py (--sample, --skip-preprocess, --run-final-test)."),
            ("49/49 Pytest Gate", "Covers leakage, 15.0m boundary, 2400 wrap, CIs, slice conservation & holdout lock."),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.3,
    )

    # ------------------------------------------------------------------
    # Slide 5: Validation Feature Ablation (DayofMonth Check)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s5,
        "4. Validation Feature Ablation: Pruning DayofMonth",
        "Explainability-driven pruning tested strictly on Sep–Oct Validation (n = 1,159,898) prior to Test",
        5,
    )
    add_styled_table(
        s5,
        0.55,
        1.25,
        12.23,
        2.35,
        [
            "Validation Variant (lr=0.05, leaves=127)",
            "Cols",
            "Val PR-AUC",
            "Val ROC-AUC",
            "F1 @ 0.50",
            "F1 @ 0.4583",
            "Uncal Brier",
            "Platt Brier",
            "Platt ECE",
        ],
        [
            ["16 Features (with DayofMonth)", "16", "0.283014", "0.656028", "0.3697", "0.3724", "0.2242", "0.1500", "0.0459"],
            ["15 Features (no DayofMonth) — WINNER", "15", "0.301565", "0.672307", "0.3832", "0.3818", "0.2212", "0.1447", "0.0280"],
            ["Ablation Improvement (15 minus 16)", "-1", "+0.018551", "+0.016279", "+0.0134", "+0.0094", "-0.0030", "-0.0054", "-0.0179"],
        ],
        [3.35, 0.72, 1.25, 1.25, 1.10, 1.16, 1.15, 1.15, 1.10],
        font_pt=10.5,
        highlight_last_row=True,
    )
    add_card(
        s5,
        0.55,
        3.90,
        12.23,
        2.90,
        "Why Dropping DayofMonth Improved Out-of-Month Generalization",
        [
            (
                "Root Cause Diagnosed in Week 2",
                "5-repeat permutation importance scored DayofMonth at -0.0103 +/- 0.0006 — deep 127-leaf trees used integer days (1..31) to memorize date-specific Jan–Aug convective storm episodes that did not repeat on the same calendar numbers in autumn.",
            ),
            (
                "Across-the-Board Validation Lift",
                "Removing DayofMonth boosted Sep–Oct Validation PR-AUC past 0.30 (+0.0186), raised ROC-AUC by +0.0163, improved Delayed Recall by +2.85 pp at t=0.4583 (65.89% -> 68.73%), and slashed Platt calibration ECE by 38.9% (0.0459 -> 0.0280).",
            ),
            (
                "Strict Protocol Integrity",
                "The 15-feature winner and all baseline models were locked into locked_final_models.joblib before test.parquet was ever opened.",
            ),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.8,
    )

    # ------------------------------------------------------------------
    # Slide 6: Held-Out Nov-Dec 2025 Final Test Results (95% CIs)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s6,
        "5. Held-Out Nov–Dec 2025 Test Evaluation (95% Bootstrap CIs)",
        "Evaluated ONCE on n = 1,127,219 flights (267,283 delayed / 23.71%) with 1,000 paired stratified resamples",
        6,
    )
    comp_png = FIG_DIR / "final_test_comparison.png"
    if comp_png.is_file():
        add_fitted_image(s6, comp_png, 0.45, 1.08, 12.43, 4.15)

    add_styled_table(
        s6,
        0.55,
        5.30,
        12.23,
        1.65,
        ["Locked Model (Nov–Dec Test)", "Test PR-AUC [95% CI]", "Test ROC-AUC", "F1 @ Locked Opt", "Recall @ Opt", "Test Brier [95% CI]", "ECE"],
        [
            ["DummyClassifier (prior)", "0.2371 [0.2371, 0.2371]", "0.5000", "0.0000", "0.00%", "0.1810 [0.1810, 0.1810]", "0.0080"],
            ["LogisticRegression (balanced)", "0.3004 [0.2992, 0.3016]", "0.5992", "0.0147 (extrap. drop)", "0.75%", "0.1811 [0.1809, 0.1812]", "0.0612"],
            ["Platt-Calibrated 15-Feat HGB (FINAL)", "0.3383 [0.3368, 0.3397]", "0.6374", "0.4162 [0.4152, 0.4174]", "62.57%", "0.1757 [0.1755, 0.1758]", "0.0459"],
        ],
        [3.15, 2.35, 1.25, 1.75, 1.15, 1.83, 0.75],
        font_pt=9.6,
        highlight_last_row=True,
    )

    # ------------------------------------------------------------------
    # Slide 7: Calibration Reliability & Feature Explainability
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s7,
        "6. Test PR Curve, Platt Calibration & Global Explainability",
        "Platt Scaling cuts Test Brier by -0.0492 (0.2248 -> 0.1757, p < 0.001) while preserving exact PR-AUC ranking",
        7,
    )
    cal_pr_png = FIG_DIR / "final_test_calibration_pr.png"
    imp_png = FIG_DIR / "a4_feature_importance.png"
    if cal_pr_png.is_file():
        add_fitted_image(s7, cal_pr_png, 0.45, 1.15, 7.55, 4.10)
    if imp_png.is_file():
        add_fitted_image(s7, imp_png, 8.10, 1.15, 4.78, 4.10)

    add_card(
        s7,
        0.55,
        5.38,
        12.23,
        1.52,
        "Calibration & Explainability Takeaways",
        [
            (
                "Honest Holiday Probabilities",
                "Observed Nov–Dec delay rates climb monotonically across Platt bins from 11.99% in [0.0, 0.1) to 74.29% in [0.7, 0.8), beating Dummy Prior Brier (0.1757 vs. 0.1810) despite +5.16 pp autumn-to-winter prevalence shift.",
            ),
            (
                "Domain-Consistent Drivers",
                "Scheduled departure phase (crs_dep_sin #1), carrier-hub congestion (airline_origin_te #2), destination congestion (dest_te #3), and DayOfWeek (#4) dominate predictive signal.",
            ),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=10.8,
    )

    # ------------------------------------------------------------------
    # Slide 8: Trade-off Resolutions & Stakeholder Balancing
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s8,
        "7. Quantitative Trade-off Resolutions (Task 3)",
        "Every design trade-off resolved with empirical Validation/Test metrics and stakeholder conflict handling",
        8,
    )
    add_styled_table(
        s8,
        0.55,
        1.15,
        12.23,
        5.70,
        ["Trade-off Dimension", "Empirical Val / Test Evidence", "Locked Decision & What Was Given Up", "Stakeholder Conflict Resolution"],
        [
            ["1. DayofMonth Pruning (15 vs 16)", "+0.0186 Val PR-AUC (0.3016); Test 0.3383 PR-AUC", "Locked 15 features; gave up fixed date memorization", "Eliminates spurious Jan–Aug storm-date echoes for NOCs"],
            ["2. Recall vs. Precision Boundary", "Opt t_raw=0.4583: 62.57% Rec (+23,779 TPs), 0.4162 F1", "Primary t_platt=0.1887; gave up 1.29 pp Precision", "Tiered cutoffs: 0.19 traveler alerts vs. 0.45+ crew call-outs"],
            ["3. Platt Calibration vs. Balanced", "Test Brier 0.2248 -> 0.1757 (-0.0492), ECE 0.0459", "Train-tail Platt HGB; requires mapped threshold", "Delivers honest P(Delay) % for passengers & DOT oversight"],
            ["4. HGB Power vs. Linear LogReg", "+0.0379 PR-AUC; LogReg F1 collapsed to 0.0147", "127-leaf HGB + perm. importance; 70.3s vs 3.0s fit", "Captures non-linear hour x hub cascades + explainability"],
            ["5. Temporal Split vs. Random CV", "Measured 18.55% -> 23.71% winter holiday shift", "Chronological split; gave up inflated in-sample CV", "Prevents same-day storm leakage in airline deployment"],
            ["6. Target Encoding & Hub Equity", "Hubs 70.16% Rec vs. Low-Vol <1,000 57.03% Rec", "m=100 encoding (<1.2 GB RAM); -13.1 pp regional Rec", "Preserves regional Brier (0.1700); use tier-specific cutoffs"],
        ],
        [2.45, 3.15, 3.30, 3.33],
        font_pt=10.0,
    )

    # ------------------------------------------------------------------
    # Slide 9: Impact Assessment, Fairness & Green Compute Cost
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s9,
        "8. Impact Assessment: Fairness, Safety & Carbon Footprint (Task 4)",
        "Audited across all 1,127,219 Nov–Dec 2025 test flights and measured on Apple Silicon CPU hardware",
        9,
    )
    add_card(
        s9,
        0.55,
        1.18,
        6.00,
        5.65,
        "Privacy, Subgroup Fairness & Misuse Safeguards",
        [
            ("Privacy (14 CFR Part 234)", "100% public federal flight-leg census; zero passenger PII, PNRs, or crew IDs (zero re-identification risk)."),
            ("Volume-Tier Disparity", "Top-10 Hubs (0.3384 PR-AUC, 70.16% Rec) vs. 215 Low-Volume <1,000 stations (0.3093 PR-AUC, 57.03% Rec, +13.13 pp FNR gap; Brier 0.1700)."),
            ("Carrier & Diurnal Spread", "14 carriers span 0.2790 (MQ) to 0.4290 (B6) PR-AUC; evening 18:00–19:00 hits 89.7% Recall vs. 2.8%–4.0% at 05:00–06:00."),
            ("Anti-Gaming & Weather Guard", "Co-report Cancelled == 1 to block cancellation gaming; mandate live FAA/NOAA weather checks within 24h."),
        ],
        font_pt=11.3,
    )
    add_card(
        s9,
        6.80,
        1.18,
        5.98,
        5.65,
        "Societal Benefit & Measured Carbon Footprint",
        [
            ("Proactive Disruption Relief", "Flags 167,247 delayed Nov–Dec flights pre-departure (~90% of evening bank delays), aiding passenger rebooking & buffer staging."),
            ("CPU-Only Architecture", "8-core Apple Silicon arm64 CPU, 1,181.34 MB peak RSS RAM, zero discrete GPU hardware required."),
            ("478.83s (7.98 min) Full Lifecycle", "Preprocess 51.2s + Week 2 Grid 188.1s + Calibration/Perm 19.7s + Ablation 157.6s + 1.13M Test & 1,000 Bootstraps 62.3s (2.88s inference)."),
            ("Negligible Energy & Carbon", "~1.995 Wh (0.0020 kWh @ 15 W SoC) = ~0.80 gCO2e (@ 400 gCO2e/kWh) — >100x greener than GPU deep tabular models."),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.3,
    )

    # ------------------------------------------------------------------
    # Slide 10: A3 Requirements Verification & Limitations
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s10,
        "9. Requirements Verification, Limitations & Future Work",
        "Honest traceability against Assignment 3 requirements (REQ-1 through REQ-6)",
        10,
    )
    add_styled_table(
        s10,
        0.55,
        1.15,
        7.35,
        5.65,
        ["Requirement", "Status", "Verified Test / Repo Evidence"],
        [
            ["REQ-1: ArrDelay >= 15 & Disruptions", "Met", "0 ArrDel15 mismatches; 102.9k Canc. / 19.3k Div. separated"],
            ["REQ-2: Zero Post-Departure Leakage", "Met", "15 locked schedule/TE cols; 0 post-departure fields"],
            ["REQ-3: Chronological Split & Lock", "Met", "Jan–Aug < Sep–Oct < Nov–Dec; static pytest holdout guard"],
            ["REQ-4: Significant Baseline Lift", "Met", "0.3383 PR-AUC (+42.7% vs Prior, +0.0379 vs LogReg, p<0.001)"],
            ["REQ-5: Calibration & Slice Fairness", "Partly Met", "Brier 0.1757 < 0.1810 Prior; -13.1 pp regional Rec & NOAA open"],
            ["REQ-6: CLI & Pytest Reproducibility", "Met", "run_pipeline.py --sample exits 0; 49/49 pytest passing"],
        ],
        [2.35, 1.05, 3.95],
        font_pt=9.8,
    )
    add_card(
        s10,
        8.12,
        1.15,
        4.66,
        5.65,
        "Limitations & Next Steps",
        [
            ("Unjoined Live Weather", "Static schedules miss sudden morning blizzards/fog (05:00–07:00 Recall < 10%). Next: join hourly NOAA ASOS/METAR."),
            ("Completion Survivorship", "Predicts P(Delay | Completed); extend to 3-class (On-Time, Delayed, Cancelled/Diverted)."),
            ("Holiday & Regional Tuning", "Add multi-year holiday flags, +/-60m bank-density counts, and tier-specific regional cutoffs."),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.2,
    )

    # ------------------------------------------------------------------
    # Slide 11: Single-Command Live Demo & Reproducibility
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header_and_footer(
        s11,
        "10. Single-Command Reproducibility & Live Demo",
        "End-to-end execution from raw/sample CSVs to calibrated evaluation and 49/49 automated tests",
        11,
    )
    code_box = s11.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.18), Inches(12.23), Inches(3.35)
    )
    code_box.adjustments[0] = 0.02
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = C_CODE_BG
    code_box.line.color.rgb = C_GREEN
    code_box.line.width = Pt(1.5)

    ct = s11.shapes.add_textbox(Inches(0.80), Inches(1.32), Inches(11.75), Inches(3.10))
    ctf11 = ct.text_frame
    ctf11.word_wrap = True
    demo_cmds = (
        "# 1. Fast offline end-to-end smoke test on tracked 30-row fixture (~25s, isolated outputs, exit code 0)\n"
        "python run_pipeline.py --sample\n\n"
        "# 2. Full 6.88M-flight pipeline reusing Parquet splits + one-time Nov–Dec holdout evaluation (1,000 CIs)\n"
        "python run_pipeline.py --skip-preprocess --run-final-test\n\n"
        "# 3. Automated quality, leakage, holdout-lock & 95% CI verification suite (49/49 passed)\n"
        ".venv/bin/pytest -v tests/ src/test_pipeline.py"
    )
    cp = ctf11.paragraphs[0]
    cr = cp.add_run()
    cr.text = demo_cmds
    cr.font.name = "Menlo"
    cr.font.size = Pt(12.5)
    cr.font.color.rgb = C_CODE_FG

    add_card(
        s11,
        0.55,
        4.75,
        12.23,
        2.05,
        "Final Deliverables Verified on Repository (main & dev)",
        [
            (
                "Code & Tests",
                "run_pipeline.py  •  src/ablation_dayofmonth.py  •  src/final_test_eval.py  •  tests/test_final_pipeline.py (49/49 passed).",
            ),
            (
                "Machine-Readable Audits",
                "reports/ablation_summary.json  •  reports/final_test_results.json  •  reports/figures/final_test_{comparison,calibration_pr}.png.",
            ),
            (
                "Final CCP Documentation",
                "reports/Final_CCP_Report.{md,docx,pdf} (<=12-page main body)  •  reports/Final_CCP_Presentation.pptx  •  Thank You & Q&A!",
            ),
        ],
        fill_rgb=C_TINT,
        border_rgb=C_GREEN,
        font_pt=11.8,
    )

    prs.save(str(PPTX_PATH))
    print(
        f"Wrote PPTX: {PPTX_PATH} ({PPTX_PATH.stat().st_size:,} bytes, {len(prs.slides)} slides)"
    )
    return PPTX_PATH


if __name__ == "__main__":
    build_presentation()
