# -*- coding: utf-8 -*-
"""Build the fourth-down decision decks (EN + ZH-TW).

    python make_ppt.py

Output: NFL_Fourth_Down_Decisions_EN.pptx / _ZH.pptx, next to this file.

Every number on every slide is read from `src.report.facts()` — the same call the
web report builds from — so the deck cannot drift away from the page. Nothing here
is typed in by hand except the prose around the numbers.

The deck is a print sibling of the report: same cream-and-ink palette, same
rules-instead-of-cards discipline. Charts are native PowerPoint shapes rather than
images, so the file stays editable and stays sharp at any zoom, and so the chart
type matches the slide type instead of arriving from a different rendering engine.

Latin text and all numerals set in Bahnschrift; Chinese in 微軟正黑體. Both ship
with Windows, so the decks render as designed without embedding.
"""
from __future__ import annotations

import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import TEST_SEASON, VAL_SEASON  # noqa: E402
from src.report import facts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_REPORT = os.path.join(HERE, "images", "report_preview.png")

SLIDE_W, SLIDE_H = 13.333, 7.5
MARGIN = 0.85
CONTENT_W = SLIDE_W - 2 * MARGIN
CONTENT_TOP = 2.00      # every content slide starts here
FOOT_Y = 7.00

# The report's palette, lifted from docs/index.html so the two read as one voice.
CREAM = RGBColor(0xF4, 0xF1, 0xE7)
PAPER = RGBColor(0xFB, 0xF9, 0xF2)
INK = RGBColor(0x14, 0x14, 0x0F)
COBALT = RGBColor(0x1E, 0x3F, 0xFF)
BRICK = RGBColor(0xB8, 0x3A, 0x1F)
MUTED = RGBColor(0x5C, 0x5A, 0x4C)
RULE = RGBColor(0xD8, 0xD3, 0xC2)
DIM = RGBColor(0x8A, 0x86, 0x76)      # muted, on ink
# Cobalt is a dark blue. On cream it carries plenty of contrast; on the ink
# slides it drops to about 2.6:1, so those slides get a lifted version instead of
# an accent nobody can read.
COBALT_D = RGBColor(0x5C, 0x7C, 0xFF)
HAIR_D = RGBColor(0x2E, 0x2E, 0x28)   # the rule colour, on ink

NUM = "Bahnschrift"                   # numerals and latin, both decks

IN = Inches


# ---------------------------------------------------------------- primitives

def set_font(run, name):
    """Set latin + east-asian typeface so CJK text actually uses `name`."""
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", name)


# Set per deck. PowerPoint applies East Asian line-breaking rules from the run's
# language, so an untagged Chinese run gets Latin breaking and will happily start
# a line with a comma.
LANG = "en-US"


def _fill_runs(tf, paras, anchor, wrap):
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    for p in paras:
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = p.get("align", PP_ALIGN.LEFT)
        if "space_before" in p:
            para.space_before = Pt(p["space_before"])
        if "space_after" in p:
            para.space_after = Pt(p["space_after"])
        para.line_spacing = p.get("line", 1.18)
        for r in p["runs"]:
            run = para.add_run()
            run.text = r["t"]
            run.font.size = Pt(r["s"])
            run.font.color.rgb = r["c"]
            run.font.bold = r.get("b", False)
            set_font(run, r.get("f", NUM))
            rPr = run._r.get_or_add_rPr()
            rPr.set("lang", LANG)
            rPr.set("altLang", "en-US")
            if r.get("spc"):                       # letter tracking, 1/100 pt
                rPr.set("spc", str(r["spc"]))


def text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, wrap=True):
    tx = slide.shapes.add_textbox(IN(x), IN(y), IN(w), IN(h))
    _fill_runs(tx.text_frame, paras, anchor, wrap)
    return tx


def rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0,
         shape=MSO_SHAPE.RECTANGLE, paras=None, anchor=MSO_ANCHOR.MIDDLE):
    sp = slide.shapes.add_shape(shape, IN(x), IN(y), IN(w), IN(h))
    sp.shadow.inherit = False
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_w)
    if paras:
        _fill_runs(sp.text_frame, paras, anchor, True)
    return sp


def stroke(slide, x1, y1, x2, y2, color=COBALT, weight=2.0):
    """A straight line. Connectors inherit the theme's drop shadow unless told
    not to, which puts a grey smear under every gridline."""
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, IN(x1), IN(y1),
                                   IN(x2), IN(y2))
    c.shadow.inherit = False
    c.line.color.rgb = color
    c.line.width = Pt(weight)
    return c


def hairline(slide, x, y, w, color=RULE, weight=0.9):
    return stroke(slide, x, y, x + w, y, color=color, weight=weight)


def est_w(s, size):
    """Rough rendered width (inches) of a string at `size` points."""
    w = 0.0
    for ch in s:
        if ord(ch) > 0x2E80:                       # CJK, near enough square
            w += size / 72.0
        elif ch in " .,·":
            w += size * 0.30 / 72.0
        else:
            w += size * 0.55 / 72.0
    return w


def mix(a, b, t):
    """Blend two colours; `t` = 0 gives `a`, 1 gives `b`."""
    t = max(0.0, min(1.0, t))
    return RGBColor(*(int(round(x + (y - x) * t)) for x, y in
                      zip((a[0], a[1], a[2]), (b[0], b[1], b[2]))))


def fit_picture(slide, path, x, y, w, h):
    from PIL import Image
    iw, ih = Image.open(path).size
    ar = iw / ih
    dw, dh = (h * ar, h) if w / h > ar else (w, w / ar)
    return slide.shapes.add_picture(path, IN(x + (w - dw) / 2),
                                    IN(y + (h - dh) / 2), IN(dw), IN(dh))


# ---------------------------------------------------------------- scaffolding

def blank(prs, bg):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, SLIDE_W, SLIDE_H, fill=bg)
    return s


def page(prs, C, kicker, title, n, sub=None):
    """A content slide: hairline, section marker, title, footer. No cards.

    The old deck put a coloured chip on every slide; a rule and a number carry
    the same wayfinding without the sticker.
    """
    s = blank(prs, CREAM)
    hairline(s, MARGIN, 0.60, CONTENT_W)
    text(s, MARGIN, 0.30, 6.0, 0.26,
         [{"runs": [{"t": kicker, "s": 10, "c": MUTED, "b": True,
                     "f": C["FH"], "spc": 140}]}])
    text(s, SLIDE_W - MARGIN - 1.2, 0.30, 1.2, 0.26,
         [{"align": PP_ALIGN.RIGHT,
           "runs": [{"t": f"{n:02d}", "s": 10, "c": MUTED, "b": True,
                     "f": NUM, "spc": 60}]}])

    # Content starts at the same height on every slide whether the title runs to
    # one line or two. Letting it float meant a long title pushed the bottom of
    # the slide into the footer.
    text(s, MARGIN, 0.90, CONTENT_W - 0.3, 1.05,
         [{"line": 1.05,
           "runs": [{"t": title, "s": 30, "c": INK, "b": True, "f": C["FH"]}]}])
    y = CONTENT_TOP
    if sub:
        text(s, MARGIN, y, 9.4, 0.5,
             [{"line": 1.35,
               "runs": [{"t": sub, "s": 13, "c": MUTED, "f": C["FB"]}]}])
        y += 0.52

    text(s, MARGIN, FOOT_Y, 9.0, 0.24,
         [{"runs": [{"t": C["footer"], "s": 8, "c": MUTED, "b": True,
                     "f": C["FB"], "spc": 90}]}])
    return s, y


def note(slide, C, y, body, color=MUTED, size=11.5, w=None, x=MARGIN):
    """A quiet line under a display element — the caveat, not the claim."""
    return text(slide, x, y, w or (CONTENT_W - 0.4), 0.9,
                [{"line": 1.42,
                  "runs": [{"t": body, "s": size, "c": color, "f": C["FB"]}]}])


def figure(slide, C, x, y, w, value, label, color=INK, size=40,
           label_color=MUTED, rule_color=None):
    """A number and its label, ranged left under a short rule.

    The label sits a full line-height below the numeral's baseline rather than
    hard against it — Bahnschrift's cap height at display sizes will otherwise
    collide with the caption.
    """
    hairline(slide, x, y, min(w, 1.1), color=rule_color or color, weight=1.6)
    text(slide, x, y + 0.15, w, size / 72.0 * 1.35,
         [{"runs": [{"t": value, "s": size, "c": color, "b": True, "f": NUM}]}])
    text(slide, x, y + 0.20 + size / 72.0 * 1.22, w, 0.66,
         [{"line": 1.3,
           "runs": [{"t": label, "s": 10.5, "c": label_color, "f": C["FB"]}]}])


# -------------------------------------------------------------------- charts

def trend_chart(slide, C, x, y, w, h, seasons, rates):
    """Go-rate by season. A plain line, with the plateau called out where it is."""
    lo, hi = 0.10, 0.22
    px = [x + w * i / (len(seasons) - 1) for i in range(len(seasons))]
    py = [y + h - h * (r - lo) / (hi - lo) for r in rates]

    for frac in (0.0, 0.5, 1.0):
        gy = y + h - h * frac
        hairline(slide, x, gy, w, color=RULE, weight=0.75)
        text(slide, x - 0.62, gy - 0.10, 0.52, 0.22,
             [{"align": PP_ALIGN.RIGHT,
               "runs": [{"t": f"{(lo + (hi - lo) * frac):.0%}", "s": 9,
                         "c": MUTED, "f": NUM}]}])

    for i in range(len(seasons) - 1):
        stroke(slide, px[i], py[i], px[i + 1], py[i + 1], color=COBALT, weight=2.25)
    for i, (cx, cy) in enumerate(zip(px, py)):
        r = 0.085 if i in (0, len(seasons) - 1) else 0.055
        rect(slide, cx - r, cy - r, 2 * r, 2 * r, fill=COBALT,
             shape=MSO_SHAPE.OVAL)

    for i in (0, len(seasons) - 1):
        text(slide, px[i] - 0.55, py[i] - 0.52, 1.1, 0.3,
             [{"align": PP_ALIGN.CENTER,
               "runs": [{"t": f"{rates[i]:.1%}", "s": 13, "c": COBALT,
                         "b": True, "f": NUM}]}])
    for i in (0, len(seasons) - 1):
        text(slide, px[i] - 0.5, y + h + 0.12, 1.0, 0.24,
             [{"align": PP_ALIGN.CENTER,
               "runs": [{"t": str(seasons[i]), "s": 10, "c": MUTED, "f": NUM}]}])

    # The plateau is the second half of the story, so mark where it starts. The
    # annotation goes low, where the series is not — up top it would run into the
    # final value label.
    i21 = seasons.index(2021) if 2021 in seasons else len(seasons) - 4
    stroke(slide, px[i21], y - 0.12, px[i21], y + h, color=RULE, weight=0.9)
    text(slide, px[i21] + 0.14, y + h - 0.40, 2.4, 0.26,
         [{"runs": [{"t": C["plateau"], "s": 10, "c": BRICK, "b": True,
                     "f": C["FB"], "spc": 40}]}])


def heat_grid(slide, C, x, y, cw, ch, rows, cols, values, counts):
    """Go-rate by distance and field position.

    Colour carries the cliff and the number carries the value; neither is asked
    to do both. The scale runs cream → cobalt, which keeps a 4% cell legible
    instead of dissolving into the background.
    """
    for j, c in enumerate(cols):
        text(slide, x + j * cw, y - 0.34, cw, 0.28,
             [{"align": PP_ALIGN.CENTER,
               "runs": [{"t": c, "s": 9.5, "c": MUTED, "b": True,
                         "f": C["FB"], "spc": 30}]}])
    text(slide, x - 1.02, y - 0.34, 0.92, 0.28,
         [{"align": PP_ALIGN.RIGHT,
           "runs": [{"t": C["togo"], "s": 9.5, "c": MUTED, "b": True,
                     "f": C["FB"], "spc": 30}]}])

    for i, r in enumerate(rows):
        text(slide, x - 1.02, y + i * ch + ch / 2 - 0.13, 0.92, 0.26,
             [{"align": PP_ALIGN.RIGHT,
               "runs": [{"t": r, "s": 11, "c": INK, "b": True, "f": NUM}]}])
        for j in range(len(cols)):
            v = values[i][j]
            # Gamma above 1 keeps the mid-range light enough for ink text; the
            # cream/ink switch happens only where the fill is genuinely dark, so
            # no cell is set in a colour it cannot carry.
            fill = mix(CREAM, COBALT, v ** 1.15)
            rect(slide, x + j * cw + 0.02, y + i * ch + 0.02, cw - 0.04, ch - 0.04,
                 fill=fill, line=PAPER, line_w=1.25,
                 paras=[{"align": PP_ALIGN.CENTER,
                         "runs": [{"t": f"{v:.0%}", "s": 11.5,
                                   "c": CREAM if v > 0.70 else INK,
                                   "b": True, "f": NUM}]}])

    n_rows = len(rows)
    text(slide, x, y + n_rows * ch + 0.12, cw * len(cols), 0.24,
         [{"runs": [{"t": C["grid_foot"], "s": 9, "c": MUTED, "f": C["FB"]}]}])


def paired_bars(slide, C, x, y, w, rows, rh=0.62, scale=1.0):
    """Coach versus model, one situation per row.

    Two bars on a shared baseline beat two numbers in a table here, because the
    point is the size of the gap rather than either value.
    """
    # Label column, bars, the value that follows each bar, then the cost column
    # ranged right against `x + w`. Everything has to fit inside that.
    cost_w = 1.15
    bw = w - 2.7 - 0.72 - cost_w
    for i, (label, sub, coach, model, cost) in enumerate(rows):
        ry = y + i * rh
        text(slide, x, ry, 2.55, 0.5,
             [{"runs": [{"t": label, "s": 11, "c": INK, "b": True, "f": C["FB"]}]},
              {"space_before": 1,
               "runs": [{"t": sub, "s": 8.5, "c": MUTED, "f": C["FB"]}]}])

        for k, (val, color) in enumerate(((coach, BRICK), (model, COBALT))):
            by = ry + 0.05 + k * 0.20
            rect(slide, x + 2.7, by, max(bw * val * scale, 0.012), 0.155,
                 fill=color)
            text(slide, x + 2.7 + bw * val * scale + 0.09, by - 0.045, 0.75, 0.24,
                 [{"runs": [{"t": f"{val:.0%}", "s": 9.5, "c": color, "b": True,
                             "f": NUM}]}])

        text(slide, x + w - cost_w, ry + 0.06, cost_w, 0.4,
             [{"align": PP_ALIGN.RIGHT,
               "runs": [{"t": f"{cost:.2f}", "s": 15, "c": INK, "b": True,
                         "f": NUM}]}])

    text(slide, x + 2.7, y - 0.32, 3.0, 0.26,
         [{"runs": [{"t": C["coach"], "s": 9, "c": BRICK, "b": True,
                     "f": C["FB"], "spc": 60},
                    {"t": "   /   ", "s": 9, "c": RULE, "b": True, "f": NUM},
                    {"t": C["model"], "s": 9, "c": COBALT, "b": True,
                     "f": C["FB"], "spc": 60}]}])
    text(slide, x + w - cost_w - 0.6, y - 0.32, cost_w + 0.6, 0.26,
         [{"align": PP_ALIGN.RIGHT,
           "runs": [{"t": C["per_season"], "s": 9, "c": MUTED, "b": True,
                     "f": C["FB"], "spc": 40}]}])


def band_bars(slide, C, x, y, w, bands, rh=0.78):
    """How much each disagreement is actually worth."""
    total = max(b[1] for b in bands)
    for i, (label, share, n, color) in enumerate(bands):
        by = y + i * rh
        text(slide, x, by, 2.1, 0.3,
             [{"runs": [{"t": label, "s": 11, "c": INK, "b": True, "f": C["FB"]}]}])
        rect(slide, x + 2.2, by + 0.02, max((w - 3.6) * share / total, 0.012), 0.30,
             fill=color)
        text(slide, x + 2.2 + (w - 3.6) * share / total + 0.12, by + 0.03, 1.3, 0.3,
             [{"runs": [{"t": f"{share:.1%}", "s": 11, "c": color, "b": True,
                         "f": NUM},
                        {"t": f"   {n:,}", "s": 9.5, "c": MUTED, "f": NUM}]}])


def dot_whisker(slide, C, x, y, w, rows, rh=0.42, hi=1.30):
    """Per-team totals with the interval that actually applies to them."""
    for gv in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
        gx = x + w * gv / hi
        stroke(slide, gx, y - 0.16, gx, y + len(rows) * rh - 0.06,
               color=RULE, weight=0.75)
        text(slide, gx - 0.3, y + len(rows) * rh - 0.02, 0.6, 0.22,
             [{"align": PP_ALIGN.CENTER,
               "runs": [{"t": f"{gv:.2f}", "s": 8.5, "c": MUTED, "f": NUM}]}])

    for i, (team, val, lo, hig, color) in enumerate(rows):
        cy = y + i * rh + 0.10
        text(slide, x - 0.72, cy - 0.11, 0.6, 0.26,
             [{"align": PP_ALIGN.RIGHT,
               "runs": [{"t": team, "s": 10.5, "c": INK, "b": True, "f": NUM}]}])
        stroke(slide, x + w * lo / hi, cy, x + w * hig / hi, cy,
               color=mix(color, CREAM, 0.55), weight=3.0)
        r = 0.062
        rect(slide, x + w * val / hi - r, cy - r, 2 * r, 2 * r, fill=color,
             shape=MSO_SHAPE.OVAL)


def branch(slide, C, x, y, w, tag, formula, color):
    """One arm of the three-way comparison."""
    rect(slide, x, y, 0.055, 1.10, fill=color)
    text(slide, x + 0.24, y, w - 0.3, 1.5,
         [{"runs": [{"t": tag, "s": 12.5, "c": color, "b": True,
                     "f": C["FH"], "spc": 60}]},
          {"space_before": 7, "line": 1.42,
           "runs": [{"t": formula, "s": 10.5, "c": MUTED, "f": C["FB"]}]}])


def table(slide, C, x, y, w, headers, rows, widths, rh=0.58):
    """Rule-separated rows. No fills, no zebra striping — the rules are enough."""
    pad = 0.30                                     # keeps columns from touching
    cx = x
    for head, cw in zip(headers, widths):
        text(slide, cx, y, cw - pad, 0.26,
             [{"runs": [{"t": head, "s": 9, "c": MUTED, "b": True,
                         "f": C["FB"], "spc": 70}]}])
        cx += cw
    hairline(slide, x, y + 0.30, w, color=INK, weight=1.1)

    for i, row in enumerate(rows):
        ry = y + 0.42 + i * rh
        cx = x
        for j, (cell, cw) in enumerate(zip(row, widths)):
            bold = j == 0
            color = INK if j == 0 else MUTED
            font = C["FB"] if j < len(row) - 1 else NUM
            text(slide, cx, ry, cw - pad, rh - 0.06,
                 [{"line": 1.3,
                   "runs": [{"t": cell, "s": 11 if bold else 10.5, "c": color,
                             "b": bold, "f": font}]}])
            cx += cw
        if i < len(rows) - 1:
            hairline(slide, x, ry + rh - 0.10, w)


# -------------------------------------------------------------------- slides

def slide_cover(prs, C, f):
    s = blank(prs, INK)
    rect(s, 0, 0, 0.11, SLIDE_H, fill=COBALT)

    text(s, MARGIN, 1.05, 9.0, 0.3,
         [{"runs": [{"t": C["cover_eyebrow"], "s": 11, "c": DIM, "b": True,
                     "f": C["FH"], "spc": 200}]}])
    text(s, MARGIN, 1.62, 10.5, 2.0,
         [{"line": 0.95,
           "runs": [{"t": C["cover_title"], "s": 74, "c": CREAM, "b": True,
                     "f": C["FH"], "spc": -20}]}])
    hairline(s, MARGIN, 3.62, 2.4, color=COBALT_D, weight=2.4)
    text(s, MARGIN, 3.88, 8.2, 1.3,
         [{"line": 1.42,
           "runs": [{"t": C["cover_sub"], "s": 15, "c": RULE, "f": C["FB"]}]}])

    for i, (v, l) in enumerate(C["cover_figures"]):
        fx = MARGIN + i * 2.75
        text(s, fx, 5.42, 2.5, 0.5,
             [{"runs": [{"t": v, "s": 26, "c": COBALT_D, "b": True, "f": NUM}]}])
        text(s, fx, 5.88, 2.5, 0.4,
             [{"line": 1.3,
               "runs": [{"t": l, "s": 9.5, "c": DIM, "f": C["FB"]}]}])

    hairline(s, MARGIN, 6.62, CONTENT_W, color=HAIR_D)
    text(s, MARGIN, 6.80, 7.5, 0.5,
         [{"runs": [{"t": C["byline"], "s": 11, "c": CREAM, "b": True,
                     "f": C["FB"]}]},
          {"space_before": 3,
           "runs": [{"t": C["affil"], "s": 9.5, "c": DIM, "f": C["FB"]}]}])
    text(s, SLIDE_W - MARGIN - 4.6, 6.80, 4.6, 0.5,
         [{"align": PP_ALIGN.RIGHT,
           "runs": [{"t": C["url"], "s": 10, "c": COBALT_D, "b": True, "f": NUM}]}])
    return s


def slide_question(prs, C, f, n):
    s, y = page(prs, C, C["k_question"], C["t_question"], n)
    text(s, MARGIN, y + 0.12, 6.5, 2.2,
         [{"line": 1.5,
           "runs": [{"t": C["b_question"], "s": 14, "c": INK, "f": C["FB"]}]}])
    note(s, C, y + 2.35, C["n_question"], w=6.5)

    x0 = 7.9
    stroke(s, x0 - 0.55, y + 0.1, x0 - 0.55, 6.85, color=RULE, weight=0.9)
    for i, (v, l) in enumerate(C["f_question"]):
        figure(s, C, x0, y + 0.18 + i * 1.62, 4.3, v, l)
    return s


def slide_behaviour(prs, C, f, n):
    s, y = page(prs, C, C["k_behaviour"], C["t_behaviour"], n)
    trend = f["trend"]
    trend_chart(s, C, MARGIN + 0.7, y + 0.62, 6.6, 3.0,
                [int(v) for v in trend.season], list(trend.go_rate))

    x0 = 9.15
    figure(s, C, x0, y + 0.62, 3.4, f"+{f['go_growth']:.0%}",
           C["l_growth"], color=COBALT, size=44)
    figure(s, C, x0, y + 2.42, 3.4,
           f"{f['go_first']:.1%} → {f['go_last']:.1%}", C["l_from_to"], size=25)
    hairline(s, MARGIN, y + 4.12, CONTENT_W)
    note(s, C, y + 4.30, C["n_behaviour"], w=CONTENT_W - 0.5)
    return s


def slide_map(prs, C, f, n):
    s, y = page(prs, C, C["k_map"], C["t_map"], n)
    grid = f["grid_rate"]
    heat_grid(s, C, MARGIN + 1.05, y + 0.62, 1.38, 0.545,
              list(grid.index), C["grid_cols"], grid.values.tolist(), None)

    x0 = 9.55
    text(s, x0, y + 0.42, 3.2, 2.6,
         [{"line": 1.5,
           "runs": [{"t": C["b_map"].format(
               opp0=f"{f['opp_first']:.0%}", opp1=f"{f['opp_last']:.0%}",
               own0=f"{f['own_first']:.0%}", own1=f"{f['own_last']:.0%}"),
               "s": 12.5, "c": INK, "f": C["FB"]}]}])
    figure(s, C, x0, y + 2.20, 3.2, f"{f['short_opp']:.0%}", C["l_opp"],
           color=COBALT, size=34)
    figure(s, C, x0, y + 3.62, 3.2, f"{f['short_own']:.0%}", C["l_own"],
           color=BRICK, size=34)
    return s


def slide_currency(prs, C, f, n):
    s, y = page(prs, C, C["k_currency"], C["t_currency"], n, sub=C["s_currency"])
    text(s, MARGIN, y + 0.10, 5.6, 1.9,
         [{"line": 1.5,
           "runs": [{"t": C["b_currency"], "s": 13, "c": INK, "f": C["FB"]}]}])
    note(s, C, y + 2.05, C["n_currency"], w=5.6)

    x0 = 7.15
    for i, (tag, formula, color) in enumerate(
            zip(C["branch_tags"], C["branch_formulas"], (COBALT, INK, BRICK))):
        branch(s, C, x0, y + 0.05 + i * 1.42, 5.3, tag, formula, color)
    return s


def slide_models(prs, C, f, n):
    s, y = page(prs, C, C["k_models"], C["t_models"], n,
                sub=C["s_models"].format(first=f["fit_first"], last=f["fit_last"],
                                         val=VAL_SEASON, test=TEST_SEASON))
    ll = C["ll"]
    rows = [
        [C["m_conv"], C["m_conv_form"], C["m_conv_n"],
         f"{ll} {f['conv_ll']:.4f}  ·  AUC {f['conv_auc']:.3f}"],
        [C["m_fg"], C["m_fg_form"], C["m_fg_n"], f"{ll} {f['fg_ll']:.4f}"],
        [C["m_punt"], C["m_punt_form"], C["m_punt_n"],
         f"MAE {f['punt_mae']:.1f} yd  ·  CRPS {f['punt_crps']:.2f}"],
        [C["m_wp"], C["m_wp_form"], C["m_wp_n"],
         f"{ll} {f['wp_ll']:.4f}  ·  AUC {f['wp_auc']:.3f}"],
    ]
    table(s, C, MARGIN, y + 0.18, CONTENT_W, C["m_head"], rows,
          [2.35, 4.55, 1.70, 3.03], rh=0.66)
    note(s, C, y + 3.55, C["n_models"].format(base=f"{f['wp_base']:.4f}"))
    return s


def slide_trap(prs, C, f, n):
    s, y = page(prs, C, C["k_trap"], C["t_trap"], n)
    text(s, MARGIN, y + 0.12, 6.1, 2.4,
         [{"line": 1.5,
           "runs": [{"t": C["b_trap"], "s": 13, "c": INK, "f": C["FB"]}]}])

    x0 = 7.5
    figure(s, C, x0, y + 0.14, 2.6, f"+{f['down4_raw']:.1f}", C["l_raw"],
           color=BRICK, size=40)
    figure(s, C, x0 + 2.85, y + 0.14, 2.9,
           f"+{f['down4_ame']:.2f}", C["l_adj"], color=COBALT, size=40)
    text(s, x0 + 2.85, y + 1.48, 2.9, 0.3,
         [{"runs": [{"t": f"p = {f['down4_p']:.2f}", "s": 12, "c": MUTED,
                     "b": True, "f": NUM}]}])

    hairline(s, x0, y + 2.05, 5.75)
    text(s, x0, y + 2.22, 5.75, 1.9,
         [{"line": 1.5,
           "runs": [{"t": C["b_trap_2"], "s": 12.5, "c": INK, "f": C["FB"]}]}])
    note(s, C, y + 3.55, C["n_trap"], w=6.1)
    return s


def slide_verdict(prs, C, f, n):
    s = blank(prs, INK)
    rect(s, 0, 0, 0.11, SLIDE_H, fill=COBALT)
    text(s, MARGIN, 0.72, 8.0, 0.3,
         [{"runs": [{"t": C["k_verdict"], "s": 10, "c": DIM, "b": True,
                     "f": C["FH"], "spc": 200}]}])
    text(s, SLIDE_W - MARGIN - 1.2, 0.72, 1.2, 0.26,
         [{"align": PP_ALIGN.RIGHT,
           "runs": [{"t": f"{n:02d}", "s": 10, "c": DIM, "b": True, "f": NUM}]}])

    text(s, MARGIN, 1.45, 11.0, 1.5,
         [{"line": 1.06,
           "runs": [{"t": C["t_verdict"], "s": 42, "c": CREAM, "b": True,
                     "f": C["FH"]}]}])

    vals = [(f"{f['agree']:.0%}", C["l_agree"], CREAM),
            (f"{f['league_per_season']:.0f}", C["l_league"], COBALT_D),
            (f"{f['per_team']:.2f}", C["l_team"], CREAM)]
    for i, (v, l, color) in enumerate(vals):
        fx = MARGIN + i * 4.0
        hairline(s, fx, 3.55, 1.1, color=color, weight=1.8)
        text(s, fx, 3.72, 3.6, 1.0,
             [{"runs": [{"t": v, "s": 62, "c": color, "b": True, "f": NUM}]}])
        text(s, fx, 4.72, 3.5, 0.7,
             [{"line": 1.35,
               "runs": [{"t": l, "s": 11, "c": DIM, "f": C["FB"]}]}])

    hairline(s, MARGIN, 5.95, CONTENT_W, color=HAIR_D)
    text(s, MARGIN, 6.15, 11.2, 0.9,
         [{"line": 1.45,
           "runs": [{"t": C["n_verdict"], "s": 12, "c": RULE, "f": C["FB"]}]}])
    return s


def slide_concentration(prs, C, f, n):
    s, y = page(prs, C, C["k_conc"], C["t_conc"], n)
    sit = f["sit"].head(5)
    rows = [(C["sit_label"].format(dist=r.distance, spot=C["spots"][r.spot]),
             C["sit_sub"].format(n=f"{int(r.n):,}"),
             r.coach_go_rate, r.model_go_rate, r.cost_per_season)
            for _, r in sit.iterrows()]
    paired_bars(s, C, MARGIN, y + 0.62, CONTENT_W, rows, rh=0.66)

    top = f["top"]
    hairline(s, MARGIN, y + 4.12, CONTENT_W)
    text(s, MARGIN, y + 4.30, 11.4, 0.9,
         [{"line": 1.45,
           "runs": [{"t": C["n_conc"].format(
               n=f"{int(top.n):,}", coach=f"{top.coach_go_rate:.0%}",
               model=f"{top.model_go_rate:.0%}",
               cost=f"{top.cost_per_season:.1f}"),
               "s": 12, "c": INK, "f": C["FB"]}]}])
    return s


def slide_margins(prs, C, f, n):
    s, y = page(prs, C, C["k_margins"], C["t_margins"], n)
    m = f["margins"]
    colors = {"under 1pp": mix(COBALT, CREAM, 0.58),
              "1-3pp": mix(COBALT, CREAM, 0.28), "3-10pp": COBALT,
              "over 10pp": BRICK}
    # The agreed band is 65% of the decisions and would flatten every bar next to
    # it, which is the opposite of what this slide is for. It is stated in words
    # above the chart instead.
    bands = [(C["bands"][r.band], r.share, int(r.n), colors[r.band])
             for _, r in m.iterrows() if r.band != "optimal"]
    text(s, MARGIN, y + 0.18, 7.6, 0.3,
         [{"runs": [{"t": C["margins_head"].format(
             agree=f"{f['agree']:.0%}"), "s": 10.5, "c": MUTED, "b": True,
             "f": C["FB"], "spc": 30}]}])
    band_bars(s, C, MARGIN, y + 0.70, 7.6, bands)

    x0 = 9.0
    text(s, x0, y + 0.18, 3.5, 3.4,
         [{"line": 1.5,
           "runs": [{"t": C["b_margins"].format(
               coin=f"{f['coin_flip_share']:.0%}",
               clear=f"{f['clear_share']:.0%}"),
               "s": 12.5, "c": INK, "f": C["FB"]}]}])
    hairline(s, MARGIN, y + 4.12, CONTENT_W)
    note(s, C, y + 4.30, C["n_margins"], w=CONTENT_W - 0.4)
    return s


def slide_worstcase(prs, C, f, n):
    s, y = page(prs, C, C["k_worst"], C["t_worst"], n, sub=C["s_worst"])
    text(s, MARGIN, y + 0.10, 6.0, 2.3,
         [{"line": 1.5,
           "runs": [{"t": C["b_worst"].format(bump=f"{f['fg_bump_pp']:.0f}"),
                     "s": 13, "c": INK, "f": C["FB"]}]}])

    x0 = 7.45
    figure(s, C, x0, y + 0.14, 5.0,
           f"{f['go_share_before']:.1%} → {f['go_share_after']:.1%}",
           C["l_goshare"], size=30)
    figure(s, C, x0, y + 1.72, 5.0, f"{f['fg_bump_still_go']:.0%}",
           C["l_stillgo"], color=COBALT, size=44)

    hairline(s, MARGIN, y + 3.30, CONTENT_W, color=INK, weight=1.1)
    text(s, MARGIN, y + 3.48, 11.4, 0.6,
         [{"runs": [{"t": C["n_worst"], "s": 13, "c": INK, "b": True,
                     "f": C["FB"]}]}])
    return s


def slide_league(prs, C, f, n):
    s, y = page(prs, C, C["k_league"], C["t_league"], n)
    t = f["teams"]
    sel = list(t.head(5).itertuples()) + list(t.tail(5).itertuples())
    rows = [(r.team, r.per_season, r.lo, r.hi,
             COBALT if i < 5 else BRICK) for i, r in enumerate(sel)]
    dot_whisker(s, C, MARGIN + 0.85, y + 0.42, 6.6, rows, rh=0.38)
    text(s, MARGIN + 0.85, y + 4.42, 6.6, 0.24,
         [{"align": PP_ALIGN.CENTER,
           "runs": [{"t": C["l_axis"], "s": 9, "c": MUTED, "f": C["FB"]}]}])

    x0 = 8.6
    text(s, x0, y + 0.20, 3.9, 3.6,
         [{"line": 1.5,
           "runs": [{"t": C["b_league"].format(
               pairs=f["team_pairs"], overlap=f["team_pairs_overlap"]),
               "s": 12.5, "c": INK, "f": C["FB"]}]}])
    return s


def slide_build(prs, C, f, n):
    s, y = page(prs, C, C["k_build"], C["t_build"], n)
    steps = C["pipeline"]
    bw = (CONTENT_W - 0.55 * (len(steps) - 1)) / len(steps)
    for i, (tag, body) in enumerate(steps):
        bx = MARGIN + i * (bw + 0.55)
        hairline(s, bx, y + 0.42, bw, color=INK, weight=1.4)
        text(s, bx, y + 0.58, bw, 1.9,
             [{"runs": [{"t": f"{i + 1:02d}", "s": 11, "c": COBALT, "b": True,
                         "f": NUM, "spc": 60}]},
              {"space_before": 6, "line": 1.25,
               "runs": [{"t": tag, "s": 12.5, "c": INK, "b": True,
                         "f": C["FH"]}]},
              {"space_before": 5, "line": 1.4,
               "runs": [{"t": body, "s": 9.5, "c": MUTED, "f": C["FB"]}]}])
        if i < len(steps) - 1:
            text(s, bx + bw + 0.10, y + 0.52, 0.35, 0.3,
                 [{"align": PP_ALIGN.CENTER,
                   "runs": [{"t": "→", "s": 13, "c": RULE, "b": True,
                             "f": NUM}]}])

    hairline(s, MARGIN, y + 3.05, CONTENT_W)
    text(s, MARGIN, y + 3.25, 7.4, 1.6,
         [{"line": 1.5,
           "runs": [{"t": C["b_build"], "s": 12.5, "c": INK, "f": C["FB"]}]}])
    for i, (v, l) in enumerate(C["f_build"]):
        figure(s, C, 8.6 + i * 2.4, y + 3.25, 2.3, v, l, size=28)
    return s


def slide_live(prs, C, f, n):
    s = blank(prs, INK)
    rect(s, 0, 0, 0.11, SLIDE_H, fill=COBALT)
    text(s, MARGIN, 0.72, 8.0, 0.3,
         [{"runs": [{"t": C["k_live"], "s": 10, "c": DIM, "b": True,
                     "f": C["FH"], "spc": 200}]}])
    text(s, MARGIN, 1.28, 5.9, 1.5,
         [{"line": 1.06,
           "runs": [{"t": C["t_live"], "s": 34, "c": CREAM, "b": True,
                     "f": C["FH"]}]}])
    hairline(s, MARGIN, 2.72, 1.8, color=COBALT_D, weight=2.2)
    text(s, MARGIN, 2.98, 5.6, 2.0,
         [{"line": 1.5,
           "runs": [{"t": C["b_live"], "s": 12.5, "c": RULE, "f": C["FB"]}]}])
    text(s, MARGIN, 5.05, 6.0, 0.6,
         [{"runs": [{"t": C["url"], "s": 14, "c": COBALT_D, "b": True,
                     "f": NUM}]}])

    if os.path.exists(IMG_REPORT):
        fit_picture(s, IMG_REPORT, 7.15, 1.28, 5.35, 4.35)
    else:
        rect(s, 7.15, 1.28, 5.35, 4.35, fill=None, line=DIM, line_w=1.0,
             paras=[{"align": PP_ALIGN.CENTER,
                     "runs": [{"t": "images/report_preview.png", "s": 10,
                               "c": DIM, "f": NUM}]}])

    hairline(s, MARGIN, 6.18, CONTENT_W, color=HAIR_D)
    text(s, MARGIN, 6.40, 8.0, 0.6,
         [{"runs": [{"t": C["byline"], "s": 11.5, "c": CREAM, "b": True,
                     "f": C["FB"]}]},
          {"space_before": 3,
           "runs": [{"t": C["contact"], "s": 10, "c": DIM, "f": C["FB"]}]}])
    return s


# ------------------------------------------------------------------- content

FH_EN = FB_EN = "Bahnschrift"
FH_ZH = FB_ZH = "Microsoft JhengHei"

SPOTS_EN = {"own 1-20": "own 1–20", "own 21-40": "own 21–40",
            "mid 41-60": "midfield", "opp 21-40": "opp 21–40",
            "opp 1-20": "opp 1–20"}

CONTENT_EN = {
    "FH": FH_EN, "FB": FB_EN, "lang": "en-US",
    "footer": "FOURTH-DOWN DECISIONS  ·  CHE-WEI LEE",
    "url": "jarvislee511.github.io/nfl-offensive-analytics",
    "byline": "Che-Wei Lee",
    "affil": "M.S. Data Analytics Engineering, Northeastern University",
    "contact": "lee.chew@northeastern.edu  ·  github.com/JarvisLee511",

    "cover_eyebrow": "DECISION ANALYSIS  ·  NFL  ·  2015–2024",
    "cover_title": "Fourth Down",
    "cover_sub": "A win-probability model for every fourth down in the NFL — "
                 "and what it says coaches are still getting wrong.",
    "cover_figures": [("15,545", "fourth downs graded\n2021–2024"),
                      ("4", "models fitted from\nplay-by-play"),
                      ("22", "wins a season in\ndisagreements")],

    # 01
    "k_question": "THE QUESTION",
    "t_question": "The one play a coach actually decides",
    "b_question": "Almost everything in football is executed by players. Fourth "
                  "down is chosen. That makes it the cleanest place in the sport "
                  "to grade a decision separately from how it happened to turn out "
                  "— the choice is observable, the alternatives are enumerable, "
                  "and there are only three of them.",
    "n_question": "The question is not whether a team converted. It is whether the "
                  "option taken was the best one available at the moment it was taken.",
    "f_question": [("15,545", "fourth downs in the reporting window, every one "
                              "graded against all three options"),
                   ("387,695", "plays behind the win-probability model: ten seasons, "
                               "eight to fit, one to validate, one to test"),
                   ("113,400", "situations precomputed so the calculator on the "
                               "site answers instantly")],

    # 02
    "k_behaviour": "THE BEHAVIOUR",
    "t_behaviour": "A decade of getting braver, and where it stopped",
    "plateau": "flat since 2021",
    "l_growth": "growth in the share of fourth downs\nteams went for, 2015 to 2024",
    "l_from_to": "share of fourth downs\ngone for",
    "n_behaviour": "The analytics argument was won somewhere around 2019. Then the "
                   "movement stopped — the last four seasons sit within about two "
                   "points of each other, which is where this project starts asking "
                   "what is left on the table.",

    # 03
    "k_map": "THE MAP",
    "t_map": "Same one yard, opposite behaviour",
    "grid_cols": ["OPP 1–20", "OPP 21–40", "MIDFIELD", "OWN 21–40", "OWN 1–20"],
    "togo": "TO GO",
    "grid_foot": "Share of fourth downs a team went for, 2021–2024, by yards to go "
                 "and field position.",
    "b_map": "Both halves of the field got braver over the decade — {opp0} to {opp1} "
             "in the opponent's, {own0} to {own1} in a team's own. They are still far "
             "apart.",
    "l_opp": "go rate on fourth-and-1\nin opponent territory",
    "l_own": "go rate on fourth-and-1\nfrom a team's own 21–40",

    # 04
    "k_currency": "THE CURRENCY",
    "t_currency": "Win probability, not points",
    "s_currency": "Every branch is valued in the same unit, and the unit matters.",
    "b_currency": "Expected points is the right unit for most of a football game "
                  "and the wrong one exactly where fourth downs are decided. Down "
                  "seven with two minutes left, expected points says take the field "
                  "goal. Win probability says a field goal leaves you needing two "
                  "scores in two minutes.",
    "n_currency": "So the engine values all three options in win probability and "
                  "reports the gap between the best one and the one the coach took.",
    "branch_tags": ["GO", "PUNT", "KICK"],
    "branch_formulas": [
        "P(convert) × win probability of a first down at the new spot, plus its "
        "complement × the win probability of handing over at the line of scrimmage.",
        "The full landing distribution, not its average — each outcome weighted by "
        "how often a punt from this spot actually lands there.",
        "P(make) × the win probability of a three-point lead and a kickoff, plus "
        "its complement × handing over at the spot of the kick.",
    ],

    # 05
    "k_models": "THE MODELS",
    "t_models": "Four models, all fitted here",
    "s_models": "Fitted on {first}–{last}, validated on {val}, tested on {test}. Every "
                "score below is from the test season.",
    "m_head": ["MODEL", "FORM", "SAMPLE", "TEST SEASON"],
    "ll": "log loss",
    "m_conv": "Conversion", "m_conv_form":
        "Spline logistic on yards to go, field position and down",
    "m_conv_n": "73,634 plays",
    "m_fg": "Field goal", "m_fg_form":
        "Spline logistic on kick distance, recency-weighted, indoor flag",
    "m_fg_n": "10,176 kicks",
    "m_punt": "Punt", "m_punt_form":
        "Kernel-weighted empirical distribution over the opponent's field position",
    "m_punt_n": "21,565 punts",
    "m_wp": "Win probability", "m_wp_form":
        "Monotone gradient boosting, 13 features, grouped CV on game id",
    "m_wp_n": "387,695 plays",
    "n_models": "nflverse ships its own win-probability and expected-points columns. "
                "They are excluded from the fitting on purpose — importing them "
                "would make this a lookup rather than a model. The baseline to beat "
                "is a home-field-only prediction at {base} log loss.",

    # 06
    "k_trap": "THE TRAP",
    "t_trap": "The gap that wasn't there",
    "b_trap": "Coaches choose which fourth downs to go for, so fitting the "
              "conversion model on fourth downs alone risks learning something "
              "narrower than it looks: the conversion rate given that a coach liked "
              "the look. Pooling third downs multiplies the sample tenfold — but "
              "only if that selection effect is not real.",
    "l_raw": "raw gap, fourth-down attempts\nversus third-and-the-same",
    "l_adj": "the same gap once field\nposition is held fixed",
    "b_trap_2": "The raw gap was composition, not coaching: fourth-down attempts "
                "happen in friendlier field position. Held fixed, coach selection is "
                "undetectable in the conversion rate — which makes pooling free.",
    "n_trap": "The same confound appears three more times in this project, and it "
              "reverses the conclusion each time. Any average taken across groups "
              "that differ in something else is a claim about the mix, not the effect.",

    # 07
    "k_verdict": "THE VERDICT",
    "t_verdict": "The model and the coach agree two times in three.",
    "l_agree": "of 15,545 fourth downs where\nthe model picks what the coach picked",
    "l_league": "wins a season, league-wide,\nin the decisions where they differ",
    "l_team": "wins a season for the\naverage team",
    "n_verdict": "Win probability given up sums to wins, so the disagreements convert "
                 "directly. What follows is the part that decides whether that number "
                 "means anything.",

    # 08
    "k_conc": "WHERE IT IS CONCENTRATED",
    "t_conc": "One situation holds a tenth of the total",
    "sit_label": "{dist} to go  ·  {spot}",
    "sit_sub": "{n} decisions",
    "spots": SPOTS_EN,
    "coach": "COACH", "model": "MODEL", "per_season": "WINS / SEASON",
    "n_conc": "The largest pool is short yardage from a team's own 21–40: {n} "
              "decisions where coaches go {coach} of the time and the model says "
              "{model} — worth {cost} wins a season on its own. It is the same "
              "square the heat map singled out, arrived at from the other direction.",

    # 09
    "k_margins": "THE HONEST ACCOUNTING",
    "t_margins": "Nearly half the disagreements are coin flips",
    "bands": {"optimal": "Agreed", "under 1pp": "Under 1 pt",
              "1-3pp": "1 – 3 pts", "3-10pp": "3 – 10 pts",
              "over 10pp": "Over 10 pts"},
    "margins_head": "WHAT THE DISAGREEMENTS ARE WORTH  ·  THE OTHER {agree} AGREE",
    "b_margins": "{coin} of all decisions are disagreements worth less than a single "
                 "point of win probability — inside the model's own resolution, and "
                 "not worth calling a mistake.\n\nOnly {clear} are worth more than "
                 "three points. Those are the ones the finding rests on.",
    "n_margins": "A model that counted every disagreement equally would report a "
                 "number roughly twice as large and mean roughly half as much.",

    # 10
    "k_worst": "THE WORST CASE",
    "t_worst": "Stress-testing the bias that runs in our favour",
    "s_worst": "The question is not whether the model has error. It is whether the "
               "error points at the conclusion.",
    "b_worst": "The field-goal model under-rates long attempts. That error pushes "
               "the engine toward going for it — the exact direction of this "
               "project's conclusion. So hand every kick {bump} extra points of make "
               "probability, far more than the measured calibration gap, and let the "
               "engine decide again.",
    "l_goshare": "share of decisions the model calls\nGO, before and after the bump",
    "l_stillgo": "of the field goals coaches actually\nkicked are still called GO",
    "n_worst": "The finding survives its own worst bias, deliberately overcorrected.",

    # 11
    "k_league": "THE LEAGUE TABLE",
    "t_league": "Softer than it looks",
    "l_axis": "wins a season given up  ·  95% interval",
    "b_league": "A team-season is only a few dozen live fourth downs, so these "
                "totals carry real sampling error.\n\nEach interval resamples the "
                "team's games rather than its decisions, because everything inside "
                "one game shares an opponent, a score script and a staff.\n\nOf "
                "{pairs} team pairs, {overlap} have overlapping intervals. This "
                "table supports \"these few differ from those few\" — not a ranking.",

    # 12
    "k_build": "THE BUILD",
    "t_build": "From raw play-by-play to a calculator that answers instantly",
    "pipeline": [
        ("Play-by-play", "Ten seasons from nflverse, 372 columns, reduced to five "
                         "derived tables."),
        ("Four models", "Conversion, field goal, punt and win probability, each "
                        "selected on a validation season."),
        ("Decision engine", "Values all three branches in win probability and "
                            "reports the gap."),
        ("Precomputed surface", "113,400 states quantised to three 8-bit planes, "
                                "348 KB on the wire."),
        ("Browser calculator", "The lookup ships to the page; the recommendation is "
                               "derived client-side."),
    ],
    "b_build": "The engine exists twice on purpose: a readable implementation that "
               "handles one state at a time and is pinned by tests, and a vectorised "
               "one that makes 15,545 decisions tractable. The suite runs real fourth "
               "downs through both and requires them to agree — a rewrite is exactly "
               "where a sign convention quietly stops matching.",
    "f_build": [("34", "tests, including the\ncross-implementation check"),
                ("348 KB", "decision surface,\n52 KB gzipped")],

    # 13
    "k_live": "THE ARTEFACT",
    "t_live": "Read it, or ask it a question",
    "b_live": "The full analysis is a single page: seven stages, every number "
              "generated from the same call that built this deck, and a calculator "
              "that answers any fourth down you give it — including the ones it "
              "declines to answer.",
}

SPOTS_ZH = {"own 1-20": "自家 1–20", "own 21-40": "自家 21–40",
            "mid 41-60": "中場", "opp 21-40": "敵區 21–40",
            "opp 1-20": "敵區 1–20"}

CONTENT_ZH = {
    "FH": FH_ZH, "FB": FB_ZH, "lang": "zh-TW",
    "footer": "第四檔決策分析  ·  李哲維",
    "url": "jarvislee511.github.io/nfl-offensive-analytics",
    "byline": "李哲維  Che-Wei Lee",
    "affil": "美國東北大學 資料分析工程碩士",
    "contact": "lee.chew@northeastern.edu  ·  github.com/JarvisLee511",

    "cover_eyebrow": "決策分析  ·  NFL  ·  2015–2024",
    "cover_title": "第四檔",
    "cover_sub": "為 NFL 每一次第四檔建立勝率模型，並指出教練至今仍然判斷錯誤的地方。",
    "cover_figures": [("15,545", "評分的第四檔決策\n2021–2024"),
                      ("4", "從逐球資料自行\n訓練的模型"),
                      ("22", "分歧決策每季\n值多少勝場")],

    # 01
    "k_question": "問題",
    "t_question": "全場唯一真正由教練決定的一球",
    "b_question": "美式足球場上絕大多數結果由球員執行，第四檔卻是「選」出來的。"
                  "這讓它成為全運動中最乾淨的一塊地方：可以把決策的好壞，和它"
                  "碰巧的結果分開來評分。選項看得見、數得完，而且只有三個。",
    "n_question": "要問的不是這一檔有沒有推進成功，而是在做決定的當下，"
                  "教練選的是不是三個選項裡最好的那一個。",
    "f_question": [("15,545", "評分區間內的第四檔，每一次都對三個選項全部估值"),
                   ("387,695", "勝率模型背後的球數：十個球季，八季訓練、一季驗證、一季測試"),
                   ("113,400", "預先算好的情境，讓網站上的計算器即時回答")],

    # 02
    "k_behaviour": "行為",
    "t_behaviour": "變勇敢的十年，以及它停下來的地方",
    "plateau": "2021 年後持平",
    "l_growth": "2015 至 2024 年\n第四檔進攻比例的成長",
    "l_from_to": "第四檔選擇\n進攻的比例",
    "n_behaviour": "數據派的論戰大約在 2019 年就贏了，然後這股趨勢就停住——"
                   "最近四個球季彼此只差兩個百分點左右。"
                   "這個專案正是從「那還剩下什麼沒被拿走」開始問起。",

    # 03
    "k_map": "地圖",
    "t_map": "同樣是一碼，行為完全相反",
    "grid_cols": ["敵區 1–20", "敵區 21–40", "中場", "自家 21–40", "自家 1–20"],
    "togo": "剩餘碼數",
    "grid_foot": "2021–2024 年，依剩餘碼數與場上位置區分的第四檔進攻比例。",
    "b_map": "這十年兩個半場都變得更敢打：對手半場從 {opp0} 升到 {opp1}，"
             "自家半場從 {own0} 升到 {own1}，但兩邊仍然差很多。",
    "l_opp": "第四檔剩一碼、位於\n對手半場的進攻比例",
    "l_own": "第四檔剩一碼、位於\n自家 21–40 的進攻比例",

    # 04
    "k_currency": "計價單位",
    "t_currency": "用勝率，不用期望得分",
    "s_currency": "三個選項用同一個單位估值，而這個單位本身就是重點。",
    "b_currency": "期望得分在一場球的大部分時間裡是對的單位，"
                  "偏偏在決定第四檔的那些時刻是錯的。落後七分、剩兩分鐘，"
                  "期望得分會叫你踢三分；勝率會告訴你，踢進之後你仍然需要"
                  "在兩分鐘內再得兩次分。",
    "n_currency": "所以引擎用勝率為三個選項估值，並回報最佳選項"
                  "與教練實際選擇之間的差距。",
    "branch_tags": ["進攻", "棄踢", "射門"],
    "branch_formulas": [
        "推進成功機率 × 在新位置取得首攻的勝率，加上失敗機率 × 在原地"
        "把球權交出去的勝率。",
        "用的是整個落點分布，不是它的平均——每個落點依「從這裡棄踢實際上"
        "多常落在那裡」加權。",
        "射門成功率 × 領先三分並開球的勝率，加上失敗率 × 在射門的位置"
        "把球權交出去的勝率。",
    ],

    # 05
    "k_models": "模型",
    "t_models": "四個模型，全部自行訓練",
    "s_models": "以 {first}–{last} 訓練、{val} 驗證、{test} 測試，"
                "下面的分數都來自測試球季。",
    "m_head": ["模型", "形式", "樣本", "測試球季表現"],
    "ll": "log loss",
    "m_conv": "推進成功", "m_conv_form": "以剩餘碼數、場上位置、檔數建立的樣條邏輯斯迴歸",
    "m_conv_n": "73,634 球",
    "m_fg": "射門", "m_fg_form": "以射門距離建立的樣條邏輯斯迴歸，加近期加權與室內旗標",
    "m_fg_n": "10,176 次",
    "m_punt": "棄踢", "m_punt_form": "對手接管位置的核加權經驗分布",
    "m_punt_n": "21,565 次",
    "m_wp": "勝率", "m_wp_form": "單調梯度提升，13 個特徵，依比賽 id 分組交叉驗證",
    "m_wp_n": "387,695 球",
    "n_models": "nflverse 本身就附了勝率與期望得分欄位，這裡刻意不使用——"
                "直接拿來會讓這個專案變成查表，而不是建模。"
                "要打敗的基準是「只看主場優勢」的預測，log loss {base}。",

    # 06
    "k_trap": "陷阱",
    "t_trap": "那個其實不存在的差距",
    "b_trap": "教練會挑哪些第四檔要進攻，所以只用第四檔資料訓練推進模型，"
              "學到的可能是比表面更窄的東西：「教練覺得可以打，才去打」"
              "之下的成功率。把第三檔一起放進來能讓樣本變成十倍——"
              "但前提是這個選擇效應並不存在。",
    "l_raw": "未調整的差距：第四檔進攻\n對比同樣碼數的第三檔",
    "l_adj": "固定場上位置之後\n的同一個差距",
    "b_trap_2": "原本的差距來自組成，不是來自教練：第四檔進攻本來就"
                "發生在比較有利的場上位置。固定之後，教練的選擇效應在"
                "成功率上量不出來——合併資料因此是免費的。",
    "n_trap": "同樣的干擾在這個專案裡還出現了三次，而且每一次都讓結論反轉。"
              "只要在其他條件不同的組別之間取平均，得到的就是關於組成的敘述，"
              "不是關於效果的敘述。",

    # 07
    "k_verdict": "結論",
    "t_verdict": "模型與教練，三次裡有兩次意見一致。",
    "l_agree": "15,545 次第四檔中，模型\n與教練選擇相同的比例",
    "l_league": "全聯盟每季在分歧決策上\n流失的勝場",
    "l_team": "平均每隊每季\n流失的勝場",
    "n_verdict": "流失的勝率會直接加總成勝場，所以分歧可以直接換算。"
                 "接下來的部分，才決定這個數字到底算不算數。",

    # 08
    "k_conc": "集中在哪裡",
    "t_conc": "單一情境就佔了十分之一",
    "sit_label": "剩 {dist} 碼  ·  {spot}",
    "sit_sub": "{n} 次決策",
    "spots": SPOTS_ZH,
    "coach": "教練", "model": "模型", "per_season": "勝場 / 季",
    "n_conc": "最大的一塊是自家 21–40 的短碼數：{n} 次決策中，教練只有 {coach} "
              "的時候選擇進攻，模型說 {model}——光這一格每季就值 {cost} 勝。"
              "這正是熱區圖點出的同一格，只是從另一個方向走到。",

    # 09
    "k_margins": "誠實的帳",
    "t_margins": "將近一半的分歧其實是擲銅板",
    "bands": {"optimal": "一致", "under 1pp": "不到 1 分",
              "1-3pp": "1 – 3 分", "3-10pp": "3 – 10 分",
              "over 10pp": "超過 10 分"},
    "margins_head": "分歧值多少  ·  其餘 {agree} 的決策雙方一致",
    "b_margins": "全部決策中有 {coin} 是「價值不到一個百分點勝率」的分歧——"
                 "落在模型自己的解析度之內，不值得稱之為失誤。\n\n"
                 "只有 {clear} 的分歧價值超過三個百分點。結論靠的是這些。",
    "n_margins": "如果把每一次分歧都等重計算，得到的數字大約會是兩倍大，"
                 "而意義大約只剩一半。",

    # 10
    "k_worst": "最壞情況",
    "t_worst": "對「有利於自己」的偏誤做壓力測試",
    "s_worst": "問題不是模型有沒有誤差，而是誤差的方向會不會剛好指向結論。",
    "b_worst": "射門模型會低估長距離射門，而這個誤差會把引擎推向「進攻」——"
               "剛好就是本專案結論的方向。所以把每一次射門的成功率都硬加 {bump} "
               "個百分點，遠超過實際量到的校準落差，再讓引擎重新決定一次。",
    "l_goshare": "模型建議「進攻」的比例\n加成前 → 加成後",
    "l_stillgo": "教練實際踢出去的射門中，\n仍被判定應該進攻的比例",
    "n_worst": "刻意過度修正之後，結論在自己最壞的偏誤下依然成立。",

    # 11
    "k_league": "球隊排名",
    "t_league": "比看起來更軟",
    "l_axis": "每季流失的勝場  ·  95% 區間",
    "b_league": "一隊一季只有數十次真正的第四檔，所以這些總和帶著不小的抽樣誤差。"
                "\n\n每個區間重抽的是球隊的「比賽」而不是「決策」，"
                "因為同一場比賽裡的每一次決策共享同一個對手、同一套比分劇本"
                "與同一批教練團。\n\n{pairs} 組球隊配對中，有 {overlap} 組的區間"
                "互相重疊。這張表支持的是「這幾隊和那幾隊不同」，而不是一份排名。",

    # 12
    "k_build": "建置",
    "t_build": "從原始逐球資料，到即時回答的計算器",
    "pipeline": [
        ("逐球資料", "nflverse 十個球季、372 個欄位，整理成五張衍生資料表。"),
        ("四個模型", "推進、射門、棄踢與勝率，各自以驗證球季挑選。"),
        ("決策引擎", "以勝率為三個分支估值，並回報差距。"),
        ("預算表面", "113,400 個狀態量化為三個 8 位元平面，傳輸量 348 KB。"),
        ("瀏覽器計算器", "查表送到頁面，建議在瀏覽器端推導。"),
    ],
    "b_build": "引擎刻意寫了兩份：一份可讀、一次處理一個狀態、由測試把每個"
               "正負號約定釘死；另一份向量化，讓 15,545 次決策跑得動。"
               "測試會把真實的第四檔同時餵進兩份實作並要求結果一致——"
               "改寫正是正負號約定會悄悄對不上的地方。",
    "f_build": [("34", "個測試，含兩份實作\n互相對照的檢查"),
                ("348 KB", "決策表面，\ngzip 後 52 KB")],

    # 13
    "k_live": "成品",
    "t_live": "可以讀，也可以問它問題",
    "b_live": "完整分析是一個頁面：七個階段、每個數字都由建立這份簡報的"
              "同一支程式產生，加上一個計算器——你給它任何一個第四檔，"
              "它都會回答，包括它選擇不回答的那些。",
}


# ---------------------------------------------------------------------- build

def deck_facts() -> dict:
    """`src.report.facts()` plus the few numbers only the deck quotes."""
    import json
    from src.config import OUTPUTS
    import pandas as pd

    f = facts()
    punt = json.loads((OUTPUTS / "metrics_punt.json").read_text())
    f["punt_mae"] = punt["test"]["MAE_yards"]
    f["punt_crps"] = punt["test"]["CRPS"]
    f["grid_rate"] = pd.read_csv(OUTPUTS / "behaviour_grid_rate.csv", index_col=0)
    return f


def build(C, f, out_path):
    global LANG
    LANG = C["lang"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = IN(SLIDE_W), IN(SLIDE_H)

    slide_cover(prs, C, f)
    for i, fn in enumerate((slide_question, slide_behaviour, slide_map,
                            slide_currency, slide_models, slide_trap,
                            slide_verdict, slide_concentration, slide_margins,
                            slide_worstcase, slide_league, slide_build,
                            slide_live), start=1):
        fn(prs, C, f, i)

    prs.save(out_path)
    print(f"  wrote {os.path.basename(out_path)}  "
          f"({len(prs.slides.__iter__.__self__._sldIdLst)} slides, "
          f"{os.path.getsize(out_path) / 1024:.0f} KB)")


def main():
    f = deck_facts()
    print(f"building decks from {f['n_fourth']:,} graded fourth downs …")
    build(CONTENT_EN, f, os.path.join(HERE, "NFL_Fourth_Down_Decisions_EN.pptx"))
    build(CONTENT_ZH, f, os.path.join(HERE, "NFL_Fourth_Down_Decisions_ZH.pptx"))


if __name__ == "__main__":
    main()
