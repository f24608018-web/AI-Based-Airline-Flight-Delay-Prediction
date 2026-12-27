"""Generate an uncluttered 12-slide keynote deck (reports/Final_CCP_Presentation.pptx).

Design Principles:
  - 16:9 widescreen (13.333" x 7.5") with ~45-50% open whitespace per slide.
  - Deep NUTECH Forest Green (#1B4D3E), dark bookend slides (#112922), crisp
    white content ground (#FFFFFF) with soft card surfaces (#F5F7F6), and warm
    amber accents (#C27803 / #D99B26).
  - Zero header/footer chrome clutter and zero drop-shadow noise.
  - Consistent 3-part labeling on every content slide (Slides 2-11):
      1. Top-left uppercase Kicker Tag (10.5 pt)
      2. Bold Action Title (28-30 pt)
      3. Single-line Description / Caption with split & sample size (14.5 pt)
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

# Palette
C_DARK_BG = RGBColor(0x11, 0x29, 0x22)      # #112922 bookend dark forest ground
C_GREEN = RGBColor(0x1B, 0x4D, 0x3E)        # #1B4D3E NUTECH Deep Forest Green
C_GREEN_MID = RGBColor(0x2D, 0x6A, 0x56)    # #2D6A56 secondary bar shade
C_GREEN_TINT = RGBColor(0xEA, 0xF2, 0xEE)   # #EAF2EE subtle winner card surface
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)        # #FFFFFF pure content ground
C_OFFWHITE = RGBColor(0xF5, 0xF7, 0xF6)     # #F5F7F6 clean flat card surface
C_BORDER = RGBColor(0xDC, 0xE4, 0xE0)       # #DCE4E0 crisp hairline border
C_INK = RGBColor(0x11, 0x18, 0x27)          # #111827 primary dark ink
C_SLATE = RGBColor(0x4B, 0x55, 0x63)        # #4B5563 caption / secondary ink
C_MUTED = RGBColor(0x64, 0x74, 0x8B)        # #64748B muted label / baseline bar
C_BAR_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)    # #CBD5E1 light baseline bar
C_AMBER = RGBColor(0xC2, 0x78, 0x03)        # #C27803 muted amber on light slides
C_AMBER_WARM = RGBColor(0xD9, 0x9B, 0x26)   # #D99B26 warm amber on dark slides
C_MINT_TEXT = RGBColor(0xD1, 0xFA, 0xE5)    # #D1FAE5 soft light subtitle on dark
C_GRAY_DARK = RGBColor(0x9C, 0xA3, 0xAF)    # #9CA3AF subtle credit text on dark

SLIDE_W = 13.333
SLIDE_H = 7.500
MARGIN_X = 0.90
CONTENT_W = SLIDE_W - 2 * MARGIN_X  # 11.533"


def _flat_shape(
    slide,
    shape_type,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_rgb: RGBColor,
    border_rgb: RGBColor | None = None,
    border_pt: float = 1.0,
    radius: float | None = None,
):
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shp.shadow.inherit = False
    if radius is not None and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(border_pt)
    return shp


def _add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    *,
    size: float,
    color: RGBColor,
    bold: bool = False,
    font_name: str = "Calibri",
    align=PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_fitted_logo(slide, img_path: Path, left: float, top: float, target_h: float) -> None:
    if not img_path.is_file():
        return
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    draw_w = target_h * (w_px / h_px)
    slide.shapes.add_picture(
        str(img_path), Inches(left), Inches(top), width=Inches(draw_w), height=Inches(target_h)
    )


def _add_content_header(slide, kicker: str, title: str, description: str) -> None:
    """Render consistent 3-part labeling on content slides (Slides 2-11)."""
    _set_slide_bg(slide, C_WHITE)
    _add_text(
        slide,
        MARGIN_X,
        0.58,
        CONTENT_W,
        0.30,
        kicker.upper(),
        size=10.5,
        color=C_AMBER,
        bold=True,
    )
    _add_text(
        slide,
        MARGIN_X,
        0.88,
        CONTENT_W,
        0.56,
        title,
        size=28.5,
        color=C_INK,
        bold=True,
    )
    _add_text(
        slide,
        MARGIN_X,
        1.48,
        CONTENT_W,
        0.38,
        description,
        size=14.5,
        color=C_SLATE,
        bold=False,
    )


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # Slide 1: Title (Dark #112922)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, C_DARK_BG)
    _add_fitted_logo(s1, LOGO_PATH, MARGIN_X, 0.78, 0.86)

    _add_text(
        s1,
        MARGIN_X,
        2.15,
        CONTENT_W,
        0.32,
        "FINAL CCP · WEEK 3",
        size=11.0,
        color=C_AMBER_WARM,
        bold=True,
    )
    _add_text(
        s1,
        MARGIN_X,
        2.52,
        CONTENT_W,
        0.90,
        "Airline Flight Delay Prediction",
        size=44.0,
        color=C_WHITE,
        bold=True,
    )
    _flat_shape(s1, MSO_SHAPE.RECTANGLE, MARGIN_X, 3.48, 1.15, 0.045, C_AMBER_WARM)
    _add_text(
        s1,
        MARGIN_X,
        3.74,
        CONTENT_W,
        0.48,
        "Pre-departure modeling on 7.00M U.S. BTS 2025 flight records · 15 leak-free features",
        size=17.5,
        color=C_MINT_TEXT,
    )
    _add_text(
        s1,
        MARGIN_X,
        6.22,
        CONTENT_W,
        0.40,
        "Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017) · Ma’am Hafsa",
        size=14.0,
        color=C_GRAY_DARK,
    )

    # ==================================================================
    # Slide 2: The Delay Problem
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    _add_content_header(
        s2,
        "01 · PROBLEM",
        "Most Delay Minutes Cascade From Earlier Legs",
        "Share of 2025 delay minutes from late aircraft (39.2%) and carrier bottlenecks (32.5%); ArrDelay ≥ 15 min target (22.3% delayed).",
    )

    # Left oversized hero stat card
    _flat_shape(
        s2, MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN_X, 2.45, 4.70, 3.70, C_GREEN_TINT, C_BORDER, 1.0, 0.04
    )
    _add_text(s2, MARGIN_X + 0.40, 2.95, 3.90, 1.30, "71.6%", size=70.0, color=C_GREEN, bold=True)
    _add_text(
        s2,
        MARGIN_X + 0.42,
        4.35,
        3.90,
        0.95,
        "of all 2025 delay minutes\ncascade from aircraft & carrier ops",
        size=16.5,
        color=C_INK,
        bold=True,
    )

    # Right clean 3-bar breakdown
    cause_rows = [
        ("Late Aircraft Rotation", "39.2%", 3.92, C_GREEN),
        ("Carrier Turnaround", "32.5%", 3.25, C_GREEN_MID),
        ("NAS & Weather Other", "28.4%", 2.84, C_BAR_LIGHT),
    ]
    for idx, (lbl, pct_txt, bar_len, bar_col) in enumerate(cause_rows):
        y = 2.68 + idx * 1.15
        _add_text(s2, 6.15, y, 4.20, 0.34, lbl, size=16.0, color=C_INK, bold=True)
        _add_text(
            s2, 10.60, y, 1.80, 0.34, pct_txt, size=17.0, color=C_GREEN if idx < 2 else C_MUTED, bold=True, align=PP_ALIGN.RIGHT
        )
        _flat_shape(s2, MSO_SHAPE.ROUNDED_RECTANGLE, 6.15, y + 0.42, 6.25, 0.24, C_OFFWHITE, None, radius=0.35)
        _flat_shape(
            s2, MSO_SHAPE.ROUNDED_RECTANGLE, 6.15, y + 0.42, 6.25 * (bar_len / 5.0), 0.24, bar_col, None, radius=0.35
        )

    # ==================================================================
    # Slide 3: Key Stakeholders
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    _add_content_header(
        s3,
        "02 · STAKEHOLDERS",
        "Three Groups With Competing Alert Needs",
        "One shared model must balance missed delays against unnecessary operational alerts.",
    )

    stakeholder_cards = [
        (
            "Passengers",
            "High recall for tight connections",
            "Early warnings (62.6% recall) protect hub layovers even with extra precautionary alerts.",
            C_GREEN,
        ),
        (
            "Airlines",
            "Fewer false-alarm swaps",
            "Reserve crew call-outs and spare aircraft swaps are costly when false alarms fire.",
            C_AMBER,
        ),
        (
            "Regulators",
            "Honest calibrated probabilities",
            "U.S. DOT oversight needs calibrated risk scores (Brier < prior) and zero cancellation gaming.",
            C_GREEN,
        ),
    ]
    card_w = 3.58
    card_gap = 0.395
    for idx, (grp, headline, body, top_col) in enumerate(stakeholder_cards):
        x = MARGIN_X + idx * (card_w + card_gap)
        _flat_shape(s3, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.50, card_w, 3.70, C_OFFWHITE, C_BORDER, 1.0, 0.04)
        _flat_shape(s3, MSO_SHAPE.RECTANGLE, x, 2.50, card_w, 0.07, top_col)
        _add_text(s3, x + 0.30, 2.86, card_w - 0.60, 0.45, grp, size=22.0, color=C_GREEN, bold=True)
        _add_text(s3, x + 0.30, 3.45, card_w - 0.60, 0.65, headline, size=16.5, color=C_INK, bold=True)
        _add_text(s3, x + 0.30, 4.25, card_w - 0.60, 1.55, body, size=14.5, color=C_SLATE)

    # ==================================================================
    # Slide 4: Strict Chronological Split
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    _add_content_header(
        s4,
        "03 · DATA & SPLIT",
        "Forward-Chaining Split Prevents Leakage",
        "6,879,483 deduplicated completed flights; 13 post-departure leakage columns stripped before training.",
    )

    split_cols = [
        ("JAN – AUG 2025 · TRAIN", "4.59M", "22.9% delayed", "Fits encoders, trees & Platt", C_OFFWHITE, C_BORDER, C_MUTED),
        ("SEP – OCT 2025 · VALIDATION", "1.16M", "18.6% delayed", "Tuning, threshold & ablation", C_OFFWHITE, C_BORDER, C_MUTED),
        ("NOV – DEC 2025 · LOCKED TEST", "1.13M", "23.7% delayed", "Unlocked once (1,000 CIs)", C_GREEN_TINT, C_GREEN, C_AMBER),
    ]
    for idx, (tag, big_num, rate_txt, role_txt, bg_c, bdr_c, tag_c) in enumerate(split_cols):
        x = MARGIN_X + idx * (card_w + card_gap)
        bdr_w = 1.8 if idx == 2 else 1.0
        _flat_shape(s4, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.50, card_w, 3.70, bg_c, bdr_c, bdr_w, 0.04)
        _add_text(s4, x + 0.30, 2.82, card_w - 0.60, 0.30, tag, size=10.5, color=tag_c, bold=True)
        _add_text(s4, x + 0.30, 3.30, card_w - 0.60, 1.10, big_num, size=56.0, color=C_GREEN, bold=True)
        _add_text(s4, x + 0.30, 4.58, card_w - 0.60, 0.40, rate_txt, size=18.0, color=C_INK, bold=True)
        _add_text(s4, x + 0.30, 5.12, card_w - 0.60, 0.60, role_txt, size=14.5, color=C_SLATE)

    # ==================================================================
    # Slide 5: End-to-End Pipeline (Native 5-Step Flow)
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    _add_content_header(
        s5,
        "04 · ARCHITECTURE",
        "Single-Command 15-Feature ML Pipeline",
        "Orchestrated by run_pipeline.py with train-only encoders and 49/49 passing pytest guards.",
    )

    steps = [
        ("01", "Ingest", "Filter cancellations & ArrDelay ≥ 15"),
        ("02", "Split", "Chronological Jan–Aug / Sep–Oct / Nov–Dec"),
        ("03", "Features", "15 schedule, cyclical & m=100 TE cols"),
        ("04", "HGB Model", "127-leaf balanced boosted trees"),
        ("05", "Platt Calibration", "Honest probabilities on 500k Train tail"),
    ]
    step_w = 2.02
    arrow_gap = 0.358
    for idx, (num_txt, st_title, st_desc) in enumerate(steps):
        x = MARGIN_X + idx * (step_w + arrow_gap)
        is_final = idx == 4
        bg_c = C_GREEN if is_final else C_OFFWHITE
        bdr_c = C_GREEN if is_final else C_BORDER
        _flat_shape(s5, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.75, step_w, 2.95, bg_c, bdr_c, 1.2, 0.06)
        _add_text(
            s5,
            x + 0.20,
            3.02,
            step_w - 0.40,
            0.30,
            f"STEP {num_txt}",
            size=10.5,
            color=C_AMBER_WARM if is_final else C_AMBER,
            bold=True,
        )
        _add_text(
            s5,
            x + 0.20,
            3.48,
            step_w - 0.40,
            0.65,
            st_title,
            size=18.0,
            color=C_WHITE if is_final else C_GREEN,
            bold=True,
        )
        _add_text(
            s5,
            x + 0.20,
            4.35,
            step_w - 0.40,
            1.10,
            st_desc,
            size=13.8,
            color=C_MINT_TEXT if is_final else C_SLATE,
        )
        if idx < 4:
            _add_text(
                s5,
                x + step_w,
                3.95,
                arrow_gap,
                0.45,
                "→",
                size=22.0,
                color=C_AMBER,
                bold=True,
                align=PP_ALIGN.CENTER,
            )

    # ==================================================================
    # Slide 6: DayofMonth Ablation (Before vs. After)
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    _add_content_header(
        s6,
        "05 · ABLATION",
        "Dropping DayofMonth Boosted Generalization",
        "Pruning integer days removed Jan–Aug storm memorization before unlocking the test set.",
    )

    col_w = 5.48
    # Left: 16 Features (Before)
    _flat_shape(s6, MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN_X, 2.45, col_w, 3.85, C_OFFWHITE, C_BORDER, 1.0, 0.04)
    _add_text(s6, MARGIN_X + 0.36, 2.78, col_w - 0.72, 0.32, "16 FEATURES · WITH DAYOFMONTH", size=11.0, color=C_MUTED, bold=True)
    _add_text(s6, MARGIN_X + 0.36, 3.22, 3.20, 1.05, "0.2830", size=56.0, color=C_INK, bold=True)
    _add_text(s6, MARGIN_X + 0.38, 4.35, col_w - 0.72, 0.35, "Validation PR-AUC (Sep–Oct 2025, n = 1.16M)", size=14.5, color=C_SLATE)
    _flat_shape(s6, MSO_SHAPE.RECTANGLE, MARGIN_X + 0.36, 4.92, col_w - 0.72, 0.02, C_BORDER)
    _add_text(s6, MARGIN_X + 0.36, 5.18, 2.30, 0.70, "ROC-AUC\n0.6560", size=16.0, color=C_SLATE, bold=True)
    _add_text(s6, MARGIN_X + 2.85, 5.18, 2.30, 0.70, "Platt ECE\n0.0459", size=16.0, color=C_SLATE, bold=True)

    # Right: 15 Features (Winner)
    rx = MARGIN_X + col_w + 0.57
    _flat_shape(s6, MSO_SHAPE.ROUNDED_RECTANGLE, rx, 2.45, col_w, 3.85, C_GREEN_TINT, C_GREEN, 1.8, 0.04)
    _add_text(s6, rx + 0.36, 2.78, col_w - 0.72, 0.32, "15 FEATURES — WINNER (LOCKED)", size=11.0, color=C_GREEN, bold=True)
    _add_text(s6, rx + 0.36, 3.22, 3.10, 1.05, "0.3016", size=56.0, color=C_GREEN, bold=True)

    badge = _flat_shape(s6, MSO_SHAPE.ROUNDED_RECTANGLE, rx + 3.45, 3.52, 1.55, 0.50, C_AMBER, None, radius=0.25)
    badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = badge.text_frame.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    br = bp.add_run()
    br.text = "+0.0186"
    br.font.name = "Calibri"
    br.font.size = Pt(16.5)
    br.font.bold = True
    br.font.color.rgb = C_WHITE

    _add_text(s6, rx + 0.38, 4.35, col_w - 0.72, 0.35, "Validation PR-AUC (Sep–Oct 2025, n = 1.16M)", size=14.5, color=C_GREEN, bold=True)
    _flat_shape(s6, MSO_SHAPE.RECTANGLE, rx + 0.36, 4.92, col_w - 0.72, 0.02, C_BORDER)
    _add_text(s6, rx + 0.36, 5.18, 2.30, 0.70, "ROC-AUC\n0.6723", size=16.0, color=C_INK, bold=True)
    _add_text(s6, rx + 2.85, 5.18, 2.40, 0.70, "Platt ECE\n0.0280 (−38.9%)", size=16.0, color=C_GREEN, bold=True)

    # ==================================================================
    # Slide 7: Held-Out Test Results (Clean Horizontal Bar Comparison)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    _add_content_header(
        s7,
        "06 · TEST RESULTS",
        "Final Model Beats Every Baseline (p < 0.001)",
        "One-time Nov–Dec 2025 test (n = 1,127,219, 1,000 bootstraps): +42.7% lift, 95% CI [0.3368, 0.3397].",
    )

    test_bars = [
        ("Dummy Prior", 0.2371, "0.2371", "Prevalence floor", C_BAR_LIGHT, False),
        ("LogisticRegression", 0.3004, "0.3004", "95% CI [0.2992, 0.3016]", C_MUTED, False),
        ("Platt HGB (Final)", 0.3383, "0.3383", "+42.7% lift · 62.6% Recall", C_GREEN, True),
    ]
    bar_x = 3.55
    max_bar_w = 5.45
    for idx, (m_name, score, score_txt, note_txt, col, is_win) in enumerate(test_bars):
        y = 2.65 + idx * 1.15
        _add_text(
            s7, MARGIN_X, y + 0.06, 2.55, 0.45, m_name, size=18.0, color=C_GREEN if is_win else C_INK, bold=is_win
        )
        _flat_shape(s7, MSO_SHAPE.ROUNDED_RECTANGLE, bar_x, y, max_bar_w, 0.54, C_OFFWHITE, None, radius=0.18)
        w = max_bar_w * (score / 0.36)
        _flat_shape(s7, MSO_SHAPE.ROUNDED_RECTANGLE, bar_x, y, w, 0.54, col, None, radius=0.18)
        _add_text(
            s7, 9.22, y + 0.03, 1.35, 0.48, score_txt, size=22.0, color=C_GREEN if is_win else C_INK, bold=True
        )
        _add_text(
            s7, 10.55, y + 0.11, 2.00, 0.40, note_txt, size=13.5, color=C_AMBER if is_win else C_SLATE, bold=is_win
        )

    # ==================================================================
    # Slide 8: Probability Calibration (Split Hero + 3 Comparison Rows)
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    _add_content_header(
        s8,
        "07 · CALIBRATION",
        "Platt Scaling Makes Probabilities Honest",
        "Calibration removes class-weight score inflation while preserving exact 0.3383 PR-AUC ranking.",
    )

    _flat_shape(s8, MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN_X, 2.45, 4.55, 3.80, C_GREEN_TINT, C_GREEN, 1.6, 0.04)
    _add_text(s8, MARGIN_X + 0.36, 2.78, 3.85, 0.32, "NOV–DEC TEST BRIER SCORE", size=11.0, color=C_GREEN, bold=True)
    _add_text(s8, MARGIN_X + 0.36, 3.22, 3.85, 1.15, "0.1757", size=64.0, color=C_GREEN, bold=True)
    _add_text(s8, MARGIN_X + 0.38, 4.52, 3.85, 0.45, "−0.0492 vs. Uncalibrated HGB", size=17.0, color=C_AMBER, bold=True)
    _add_text(s8, MARGIN_X + 0.38, 5.10, 3.85, 0.65, "Lower is better · 95% CI [0.1755, 0.1758]", size=14.0, color=C_SLATE)

    cal_rows = [
        ("Uncalibrated HGB", "ECE 0.2140  ·  Brier 0.2248", False),
        ("Dummy Prior", "Brier 0.1810  ·  0.0% Recall", False),
        ("Platt HGB Final", "ECE 0.0459  ·  Brier 0.1757", True),
    ]
    rx8 = 5.85
    rw8 = 6.58
    for idx, (r_title, r_stat, is_win) in enumerate(cal_rows):
        y = 2.45 + idx * 1.33
        _flat_shape(
            s8,
            MSO_SHAPE.ROUNDED_RECTANGLE,
            rx8,
            y,
            rw8,
            1.12,
            C_GREEN if is_win else C_OFFWHITE,
            C_GREEN if is_win else C_BORDER,
            1.2,
            0.08,
        )
        _add_text(
            s8, rx8 + 0.32, y + 0.34, 2.85, 0.45, r_title, size=18.0, color=C_WHITE if is_win else C_INK, bold=True
        )
        _add_text(
            s8,
            rx8 + 3.15,
            y + 0.35,
            3.10,
            0.45,
            r_stat,
            size=16.5,
            color=C_AMBER_WARM if is_win else C_SLATE,
            bold=is_win,
            align=PP_ALIGN.RIGHT,
        )

    # ==================================================================
    # Slide 9: Top Feature Drivers (Top 5 Permutation Importance Drops)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    _add_content_header(
        s9,
        "08 · EXPLAINABILITY",
        "Departure Phase & Hub Congestion Drive Risk",
        "Mean PR-AUC drop over 5 permutation repeats on n = 100,000 validation flights.",
    )

    top_feats = [
        ("crs_dep_sin", "Scheduled departure phase", 0.0338, "+0.0338"),
        ("airline_origin_te", "Carrier × origin hub rate", 0.0159, "+0.0159"),
        ("dest_te", "Destination airport rate", 0.0129, "+0.0129"),
        ("DayOfWeek", "Day-of-week schedule cycle", 0.0113, "+0.0113"),
        ("crs_arr_cos", "Scheduled arrival phase", 0.0113, "+0.0113"),
    ]
    fx_bar = 4.65
    f_max_w = 6.10
    for idx, (fname, fdesc, fval, ftxt) in enumerate(top_feats):
        y = 2.38 + idx * 0.80
        _add_text(s9, MARGIN_X, y, 3.60, 0.32, fname, size=15.5, color=C_INK, bold=True, font_name="Menlo")
        _add_text(s9, MARGIN_X, y + 0.31, 3.60, 0.28, fdesc, size=12.5, color=C_SLATE)
        _flat_shape(s9, MSO_SHAPE.ROUNDED_RECTANGLE, fx_bar, y + 0.12, f_max_w, 0.36, C_OFFWHITE, None, radius=0.25)
        fw = f_max_w * (fval / 0.036)
        _flat_shape(
            s9,
            MSO_SHAPE.ROUNDED_RECTANGLE,
            fx_bar,
            y + 0.12,
            fw,
            0.36,
            C_GREEN if idx == 0 else C_GREEN_MID,
            None,
            radius=0.25,
        )
        _add_text(
            s9, 10.95, y + 0.10, 1.48, 0.40, ftxt, size=17.0, color=C_GREEN if idx == 0 else C_INK, bold=True, align=PP_ALIGN.RIGHT
        )

    # ==================================================================
    # Slide 10: Fairness & Footprint (3 Equal Cards)
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    _add_content_header(
        s10,
        "09 · IMPACT & FAIRNESS",
        "Low Carbon Cost With Clear Regional Gap",
        "Audited across 3 airport tiers, 14 carriers, and measured Apple Silicon M1 runtime (1.995 Wh).",
    )

    impact_cards = [
        (
            "REGIONAL GAP",
            "+13.1 pp",
            "Higher miss rate at small stations",
            "70.2% hub vs. 57.0% low-volume (<1,000 flights) recall.",
            C_AMBER,
            C_INK,
        ),
        (
            "PRIVACY & DATA",
            "Zero PII",
            "Public U.S. DOT census data",
            "14 CFR Part 234 flight-leg schedules with zero passenger data.",
            C_GREEN,
            C_GREEN,
        ),
        (
            "CARBON COST",
            "0.80 gCO₂e",
            "CPU-only run in 7.98 min",
            "1.995 Wh total energy and 1.18 GB peak RAM; zero GPU.",
            C_GREEN,
            C_GREEN,
        ),
    ]
    for idx, (k_lbl, big_stat, sub_head, desc_txt, top_c, stat_c) in enumerate(impact_cards):
        x = MARGIN_X + idx * (card_w + card_gap)
        _flat_shape(s10, MSO_SHAPE.ROUNDED_RECTANGLE, x, 2.50, card_w, 3.70, C_OFFWHITE, C_BORDER, 1.0, 0.04)
        _flat_shape(s10, MSO_SHAPE.RECTANGLE, x, 2.50, card_w, 0.07, top_c)
        _add_text(s10, x + 0.30, 2.80, card_w - 0.60, 0.30, k_lbl, size=10.5, color=top_c, bold=True)
        _add_text(s10, x + 0.30, 3.25, card_w - 0.60, 0.95, big_stat, size=44.0, color=stat_c, bold=True)
        _add_text(s10, x + 0.30, 4.35, card_w - 0.60, 0.45, sub_head, size=15.5, color=C_INK, bold=True)
        _add_text(s10, x + 0.30, 4.92, card_w - 0.60, 1.00, desc_txt, size=14.0, color=C_SLATE)

    # ==================================================================
    # Slide 11: Requirements Check (Clean 6-Row Table)
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    _add_content_header(
        s11,
        "10 · VERIFICATION",
        "Five Requirements Met, One Partly Met",
        "REQ-5 is Partly Met due to the regional recall gap and unjoined live NOAA weather feeds.",
    )

    req_rows = [
        ("REQ-1", "Official ArrDelay ≥ 15 min target & separate disruption tracking", "Met"),
        ("REQ-2", "Strict pre-departure feature set with zero post-departure leakage", "Met"),
        ("REQ-3", "Forward-chaining temporal split & one-time test holdout lock", "Met"),
        ("REQ-4", "Statistically significant PR-AUC & F1 lift over baselines (p < 0.001)", "Met"),
        ("REQ-5", "Calibrated probabilities (Brier < prior) & regional subgroup parity", "Partly Met"),
        ("REQ-6", "Single-command CLI reproducibility & 49/49 passing pytest suite", "Met"),
    ]
    tbl_shape = s11.shapes.add_table(
        len(req_rows), 3, Inches(MARGIN_X), Inches(2.32), Inches(CONTENT_W), Inches(4.25)
    )
    tbl = tbl_shape.table
    col_ws = [1.45, 8.133, 1.95]
    for ci, cw in enumerate(col_ws):
        tbl.columns[ci].width = Inches(cw)

    for ri, (rid, rphrase, rstatus) in enumerate(req_rows):
        is_part = rstatus == "Partly Met"
        row_bg = RGBColor(0xFE, 0xF3, 0xC7) if is_part else (C_OFFWHITE if ri % 2 == 0 else C_WHITE)
        for ci, txt in enumerate((rid, rphrase, rstatus)):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.18)
            cell.margin_right = Inches(0.18)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci == 2 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = txt
            r.font.name = "Calibri"
            r.font.size = Pt(15.0)
            r.font.bold = ci in (0, 2)
            if ci == 2:
                r.font.color.rgb = C_AMBER if is_part else C_GREEN
            elif ci == 0:
                r.font.color.rgb = C_GREEN
            else:
                r.font.color.rgb = C_INK

    # ==================================================================
    # Slide 12: Closing & Live Demo (Dark #112922)
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    _set_slide_bg(s12, C_DARK_BG)

    _add_text(
        s12,
        MARGIN_X,
        1.65,
        CONTENT_W,
        0.32,
        "11 · DEMO & WRAP-UP",
        size=11.0,
        color=C_AMBER_WARM,
        bold=True,
    )
    _add_text(
        s12,
        MARGIN_X,
        2.05,
        CONTENT_W,
        0.95,
        "Thank You & Q&A",
        size=46.0,
        color=C_WHITE,
        bold=True,
    )

    cmd_box = _flat_shape(
        s12, MSO_SHAPE.ROUNDED_RECTANGLE, MARGIN_X, 3.38, 7.60, 1.18, C_GREEN, C_AMBER_WARM, 1.6, 0.08
    )
    cmd_box.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    cmd_box.text_frame.margin_left = Inches(0.42)
    cp = cmd_box.text_frame.paragraphs[0]
    cp.alignment = PP_ALIGN.LEFT
    cr_prompt = cp.add_run()
    cr_prompt.text = "$  "
    cr_prompt.font.name = "Menlo"
    cr_prompt.font.size = Pt(21.0)
    cr_prompt.font.bold = True
    cr_prompt.font.color.rgb = C_AMBER_WARM

    cr_cmd = cp.add_run()
    cr_cmd.text = "python run_pipeline.py --sample"
    cr_cmd.font.name = "Menlo"
    cr_cmd.font.size = Pt(21.0)
    cr_cmd.font.bold = True
    cr_cmd.font.color.rgb = C_WHITE

    _add_text(
        s12,
        MARGIN_X,
        5.05,
        CONTENT_W,
        0.45,
        "49/49 Pytest Passing · github.com/f24608018-web/AI-Based-Airline-Flight-Delay-Prediction",
        size=16.0,
        color=C_MINT_TEXT,
    )
    _add_text(
        s12,
        MARGIN_X,
        6.22,
        CONTENT_W,
        0.40,
        "Ammad Hassan Khan Baloch (F24608018) & Dua Wahab Khan (F24608017) · NUTECH Islamabad",
        size=13.5,
        color=C_GRAY_DARK,
    )

    prs.save(str(PPTX_PATH))
    print(f"Wrote PPTX: {PPTX_PATH} ({PPTX_PATH.stat().st_size:,} bytes, {len(prs.slides)} slides)")
    return PPTX_PATH


if __name__ == "__main__":
    build_presentation()
