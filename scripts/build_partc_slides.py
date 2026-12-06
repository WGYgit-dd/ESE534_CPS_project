#!/usr/bin/env python3
"""Append the Part C (sensor faults & telemetry loss) slides to the proposal deck.

    python scripts/build_partc_slides.py SRC.pptx OUT.pptx [--figs results/faults/deck]

Styling is copied from the existing deck (slide 5 'Forecast results'): the title
text box and slide-number placeholder are deep-copied from it, and cards use the
same rounded rectangle + 0.04" colour band + numbered circle, Play font, and the
deck palette.  Requires python-pptx.
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

NAVY, PURPLE, GREEN, RED, ORANGE = "1F4E79", "7A4FA3", "1D7A44", "B02418", "C2610A"
INK, INK2, MUTED, BORDER, PANEL = "141414", "3A3A3A", "6B7280", "D4D8DD", "F6F7F9"
FONT = "Play"
REF_SLIDE = 4  # 0-based index of 'Forecast results'


def rgb(h):
    return RGBColor.from_string(h)


class Builder:
    def __init__(self, src: Path, figs: Path):
        self.prs = Presentation(str(src))
        self.figs = figs
        ref = self.prs.slides[REF_SLIDE]
        self.layout = ref.slide_layout
        self._title_xml = self._sldnum_xml = None
        for sh in ref.shapes:
            if sh.is_placeholder and sh.placeholder_format.type is not None and "SLIDE_NUMBER" in str(sh.placeholder_format.type):
                self._sldnum_xml = sh._element
            elif sh.has_text_frame and sh.text_frame.text.strip() == "Forecast results":
                self._title_xml = sh._element
        assert self._title_xml is not None and self._sldnum_xml is not None

    # -- slide frame ------------------------------------------------------ #

    def new_slide(self, title: str, notes: str = ""):
        s = self.prs.slides.add_slide(self.layout)
        for ph in list(s.placeholders):  # keep the frame bare, like the reference slide
            ph._element.getparent().remove(ph._element)
        tree = s.shapes._spTree
        tree.append(copy.deepcopy(self._sldnum_xml))
        t = copy.deepcopy(self._title_xml)
        tree.append(t)
        runs = t.findall(".//" + qn("a:r"))
        runs[0].find(qn("a:t")).text = title
        for r in runs[1:]:
            r.getparent().remove(r)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        self.s = s
        return s

    # -- primitives ------------------------------------------------------- #

    def rect(self, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, adj=None, lw=1.0, name=None):
        sh = self.s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if adj is not None:
            sh.adjustments[0] = adj
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(lw)
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        if name:
            sh.name = name
        return sh

    def text(self, x, y, w, h, paras, size=10, color=INK2, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, space_after=0, line=1.0, name=None):
        """paras: str | list[str | list[(text, {opts})]]"""
        tb = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        if isinstance(paras, str):
            paras = [paras]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space_after)
            p.line_spacing = line
            runs = [(para, {})] if isinstance(para, str) else para
            for txt, o in runs:
                r = p.add_run()
                r.text = txt
                f = r.font
                f.name = FONT
                f.size = Pt(o.get("size", size))
                f.bold = o.get("bold", bold)
                f.italic = o.get("italic", False)
                f.color.rgb = rgb(o.get("color", color))
        if name:
            tb.name = name
        return tb

    def card(self, x, y, w, h, color, num, heading, body, body_size=9.5, body_color=None, body_bold=True,
             fill="FFFFFF"):
        self.rect(x, y, w, h, fill=fill, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.07,
                  name=f"Card {num}")
        self.rect(x, y, w, 0.04, fill=color, name=f"Card {num} band")
        cy = y + 0.18
        if num is not None:
            c = self.rect(x + 0.16, cy, 0.22, 0.22, fill=color, shape=MSO_SHAPE.OVAL, name=f"Card {num} badge")
            tf = c.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(num)
            r.font.name, r.font.size, r.font.bold = FONT, Pt(9), True
            r.font.color.rgb = rgb("FFFFFF")
            hx = x + 0.48
        else:
            hx = x + 0.16
        self.text(hx, cy - 0.01, w - (hx - x) - 0.14, 0.24, heading, size=11, color=INK, bold=True,
                  anchor=MSO_ANCHOR.MIDDLE)
        self.text(x + 0.16, cy + 0.34, w - 0.32, h - 0.62, body, size=body_size,
                  color=body_color or color, bold=body_bold, space_after=3)

    def panel(self, x, y, w, h, fill=PANEL):
        return self.rect(x, y, w, h, fill=fill, line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.06)

    def rule(self, x, y, w, color=BORDER, h=0.02):
        return self.rect(x, y, w, h, fill=color)

    def pic(self, name, x, y, w=None, h=None, alt=""):
        p = self.s.shapes.add_picture(str(self.figs / name), Inches(x), Inches(y),
                                      Inches(w) if w else None, Inches(h) if h else None)
        p._element.nvPicPr.cNvPr.set("descr", alt or name)
        return p

    def grid(self, x, y, widths, rows, header=None, size=9.5, row_h=0.27, first_bold=True, colors=None):
        """Text-box table in the deck's style: bold header, a hairline, plain rows."""
        cy = y
        if header:
            cx = x
            for wcol, hd in zip(widths, header):
                self.text(cx, cy, wcol - 0.05, row_h, hd, size=8.5, color=MUTED, bold=True)
                cx += wcol
            cy += row_h - 0.04
            self.rule(x, cy, sum(widths))
            cy += 0.07
        for ri, row in enumerate(rows):
            cx = x
            for ci, (wcol, cell) in enumerate(zip(widths, row)):
                color = (colors[ri][ci] if colors and colors[ri] and colors[ri][ci] else (INK if ci == 0 else INK2))
                self.text(cx, cy, wcol - 0.05, row_h, cell, size=size, color=color,
                          bold=(first_bold and ci == 0))
                cx += wcol
            cy += row_h
        return cy


# --------------------------------------------------------------------------- #
# slides                                                                       #
# --------------------------------------------------------------------------- #


def slide_setup(b: Builder, notes: str):
    b.new_slide("Part C: Sensor faults", notes)
    b.text(0.45, 1.78, 12.4, 0.3,
           "Faults change only what the controller is told, never the physics  ·  ground truth = the injection window",
           size=11, color=MUTED)
    b.rule(0.45, 2.2, 12.5)

    # left: fault models
    b.text(0.45, 2.35, 7.6, 0.3, [[("1 · Fault models", {"color": NAVY})]], size=14, bold=True)
    rows = [
        ("SOC step bias", "y = E + b", "BMS re-zeroed after maintenance", "b = 1 – 35 % of capacity"),
        ("SOC slow drift", "y = E + r (t − t₀)", "coulomb-count error, temperature", "r = 0.25 – 5 kWh/h, 48 h"),
        ("SOC stuck", "y = y(t₀)", "BMS board hangs", "12 h, start 0 / 6 / 12 / 18 h"),
        ("PV stuck", "y_pv = y_pv(t₀)", "inverter logger hangs", "start hour 0 – 23"),
        ("Telemetry outage", "valid = False", "link down", "1 – 48 h"),
        ("Packet loss", "drop each hour w.p. p", "lossy radio link", "p = 5, 10, 30 %"),
        ("Model mismatch", "η̂ = η (1 + ε)", "battery efficiency mis-set", "ε = 0, ± 3 %"),
    ]
    b.grid(0.45, 2.75, [1.55, 1.75, 2.35, 2.0], rows, header=["FAULT", "MODEL", "REAL-WORLD CAUSE", "SWEEP"],
           size=9.5, row_h=0.29)

    # right: detector + predictions
    x0 = 8.6
    b.text(x0, 2.35, 4.35, 0.3, [[("2 · Detector under test", {"color": NAVY})]], size=14, bold=True)
    b.card(x0, 2.75, 4.35, 1.38, NAVY, None, "Kalman filter + CUSUM", [
        "Predict E from battery power, correct with the SOC reading",
        "Q = R = 4 kWh²  →  steady gain K ≈ 0.62",
        "CUSUM on the innovation: drift k = 2 kWh, alarm at h = 25 kWh",
    ], body_size=9.5, body_color=INK2, body_bold=False)
    b.card(x0, 4.25, 4.35, 1.08, ORANGE, None, "Theory predicts two blind spots", [
        "Step bias below ≈ 20 kWh (5 %) is absorbed into Ê",
        "Drift is never flagged while r < k·K ≈ 1.24 kWh/h",
    ], body_size=9.5, body_color=ORANGE, body_bold=True)

    # bottom: experiment chips
    b.text(0.45, 5.15, 7.6, 0.3, [[("3 · Seven experiments", {"color": NAVY})]], size=14, bold=True)
    chips = [("E1", "False alarms", "no fault, 14 d"), ("E2", "Bias", "detect vs b"), ("E3", "Drift", "detect vs r"),
             ("E4", "Stuck", "SOC & PV"), ("E5", "Link loss", "error vs time"), ("E6", "Recovery", "re-trust?"),
             ("E7", "Closed loop", "3 stacks × 6 faults")]
    cw, gap, cx = 1.7, 0.103, 0.45
    for i, (k, a, c) in enumerate(chips):
        col = GREEN if k == "E7" else NAVY
        b.rect(cx, 5.55, cw, 0.62, fill="FFFFFF", line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.1)
        b.text(cx + 0.12, 5.62, cw - 0.2, 0.22, [[(k + "  ", {"color": col}), (a, {"color": INK})]], size=10.5,
               bold=True)
        b.text(cx + 0.12, 5.88, cw - 0.2, 0.2, c, size=8.5, color=MUTED)
        cx += cw + gap
    b.panel(0.45, 6.32, 12.5, 0.42)
    b.text(0.62, 6.32, 12.2, 0.42,
           [[("E1–E6: ", {"bold": True, "color": INK}),
             ("rule controller + persistence, 5 seeds; the estimator only sees the battery-power trajectory, so no MILP is needed.   ", {}),
             ("E7: ", {"bold": True, "color": INK}), ("full stacks, 1 seed, each run paired with its no-fault twin.", {})]],
           size=9.5, color=INK2, anchor=MSO_ANCHOR.MIDDLE)


def slide_detect(b: Builder, notes: str):
    b.new_slide("Detectability results", notes)
    b.rule(0.45, 2.2, 12.5)
    w, g = 4.03, 0.205
    b.card(0.45, 2.3, w, 1.12, NAVY, 1, "No false alarms",
           ["0 alarms in 8 400 h — clouds, genset failure and", "load surges never trip the SOC detector."])
    b.card(0.45 + w + g, 2.3, w, 1.12, ORANGE, 2, "Small bias is absorbed",
           ["≤ 4 % (16 kWh) is never flagged and becomes", "estimate error; ≥ 8 % is flagged at once."])
    b.card(0.45 + 2 * (w + g), 2.3, w, 1.12, RED, 3, "Slow drift is invisible",
           ["r ≤ 0.5 kWh/h: 0 of 10 runs caught in 48 h.", "Faster drift follows TTD = h / (r/K − k)."])
    # figures
    b.pic("fig1_bias_detectability.png", 0.45, 3.55, h=2.75, alt="Detection rate and estimate error vs SOC bias")
    b.text(0.45, 6.33, 3.4, 0.3, "E2 · 24 h step bias, 5 seeds. Grey band: absorbed zone.", size=8, color=MUTED)
    b.pic("fig2_drift_ttd.png", 4.05, 3.55, h=2.75, alt="Time to detect vs drift rate with theory curve")
    b.text(4.05, 6.33, 4.3, 0.3, "E3 · 48 h drift, 5 seeds. Dashed: theory. ×: not caught during the fault.",
           size=8, color=MUTED)
    # right summary panel
    b.panel(8.45, 3.55, 4.5, 2.95)
    b.text(8.62, 3.67, 4.2, 0.25, "Simulation vs theory", size=11, color=ORANGE, bold=True)
    rows = [("Bias threshold", "≈ 20 kWh", "16 – 20 kWh"),
            ("Drift threshold", "1.24 kWh/h", "1.0 – 1.5"),
            ("TTD, r = 2", "20 h", "22 h"),
            ("TTD, r = 5", "4.1 h", "4.4 h"),
            ("False alarms", "≈ 0", "0 / 8 400 h")]
    b.grid(8.62, 4.0, [1.6, 1.25, 1.3], rows, header=["", "THEORY", "MEASURED"], size=9.5, row_h=0.27)
    b.text(8.62, 5.72, 4.2, 0.7,
           "An undetectable SOC error of ≈ 20 kWh is the price of the detector — Part 3's reserve has to carry it.",
           size=9.5, color=NAVY, bold=True)


def slide_stuck(b: Builder, notes: str):
    b.new_slide("Stuck sensors and lost telemetry", notes)
    b.rule(0.45, 2.2, 12.5)
    # left column
    b.text(0.45, 2.32, 6.0, 0.3, [[("1 · Stuck channels  ", {"color": NAVY}),
                                    ("E4 · 12 h freeze, 5 seeds", {"color": MUTED, "size": 9, "bold": False})]],
           size=14, bold=True)
    b.pic("fig3_pv_freeze_by_hour.png", 0.45, 2.72, h=2.8, alt="PV freeze detection rate by start hour")
    b.text(0.45, 5.72, 6.0, 1.05, [
        [("PV: ", {"bold": True, "color": INK}), ("a daytime freeze is caught in ≈ 3 h; one that starts 21:00–03:00 is stuck at 0 and never caught.", {})],
        [("Isolation error: ", {"bold": True, "color": RED}), ("a PV alarm also stops the SOC correction — the healthy sensor is distrusted, the bad one keeps feeding the forecaster.", {})],
        [("SOC stuck: ", {"bold": True, "color": INK}), ("caught in 2.4–3.4 h at every start hour.", {})],
    ], size=9.5, color=INK2, space_after=4)
    # right column
    x0 = 6.95
    b.text(x0, 2.32, 6.0, 0.3, [[("2 · Telemetry loss  ", {"color": NAVY}),
                                  ("E5 · run on the model, 5 seeds", {"color": MUTED, "size": 9, "bold": False})]],
           size=14, bold=True)
    b.pic("fig4_outage_drift.png", x0, 2.72, h=2.8, alt="Estimate error vs outage length for three model errors")
    b.text(x0, 5.72, 6.0, 1.05, [
        [("ε = 0: ", {"bold": True, "color": NAVY}), ("error stays at 1.6 kWh for 48 h — the estimator uses the plant's own battery model.", {})],
        [("ε = ± 3 %: ", {"bold": True, "color": ORANGE}), ("6 kWh after 8 h, 15 kWh after 24 h, ≈ 30 kWh after 48 h.", {})],
        [("Packet loss ≤ 30 %: ", {"bold": True, "color": INK}), ("max error stays ≤ 6 kWh.", {})],
    ], size=9.5, color=INK2, space_after=4)


def slide_closed(b: Builder, notes: str):
    b.new_slide("Closed loop: the hidden violation", notes)
    b.text(0.45, 1.78, 12.4, 0.3,
           "The controller believes h = Ê − E_backup ≥ 0, while the true margin E − E_backup is already negative",
           size=11, color=MUTED)
    b.rule(0.45, 2.2, 12.5)
    b.pic("fig5_trace_drift.png", 0.45, 2.35, h=3.75, alt="Closed-loop SOC trace under an undetected drift")
    b.text(0.45, 6.15, 7.0, 0.3,
           "Undetected 1 kWh/h SOC drift · MPC + copula + safety filter · cloudy · 5 h of hidden violation (shaded)",
           size=8, color=MUTED)
    x0 = 7.85
    b.text(x0, 2.35, 5.1, 0.3, [[("E7 · safety-filtered stack", {"color": GREEN})]], size=14, bold=True)
    b.text(x0, 2.68, 5.1, 0.25, "Δ vs the same-seed no-fault run · 96 h · calm / cloudy", size=8.5, color=MUTED)
    rows = [("SOC bias 4 %", "+44 / +5", "3 / 3", "no"),
            ("Drift 1 kWh/h", "+121 / +28", "3 / 5", "70 h / no"),
            ("SOC stuck 12 h", "+49 / +6", "0 / 3", "2 h"),
            ("PV stuck", "0 / +0.3", "0 / 1", "3 h"),
            ("Outage 24 h, ε = 3 %", "+11 / +14", "0 / 2", "—")]
    colors = [[None, ORANGE, ORANGE, None], [None, RED, RED, None], [None, None, None, None],
              [None, None, None, None], [None, None, None, None]]
    end = b.grid(x0, 3.0, [1.75, 1.25, 1.1, 1.0], rows,
                 header=["FAULT", "ΔUNSERVED kWh", "HIDDEN h", "DETECTED"], size=9.5, row_h=0.3, colors=colors)
    b.text(x0, end + 0.02, 5.1, 0.25, "No-fault baseline: 1.5 / 0.5 kWh unserved, 0 hidden steps.", size=8.5,
           color=MUTED)
    b.panel(x0, 5.2, 5.1, 1.12)
    b.text(x0 + 0.17, 5.3, 4.8, 0.95, [
        [("Drift is the most dangerous fault, ", {"bold": True, "color": RED}),
         ("then bias and stuck SOC; a stuck PV channel costs almost nothing.", {})],
        [("Without the filter, ", {"bold": True, "color": INK}),
         ("Δunserved ≈ −Δshed: an over-estimated SOC turns planned shedding into an unplanned blackout.", {})],
    ], size=9.5, color=INK2, space_after=5)


def slide_next(b: Builder, notes: str):
    b.new_slide("Findings and next steps", notes)
    b.rule(0.45, 2.2, 12.5)
    w, g, y = 4.03, 0.205, 2.3
    b.card(0.45, y, w, 1.45, RED, 1, "Alarm lock-in", [
        "CUSUM keeps growing while alarmed.",
        "10 % bias for 6 h → 109 h to re-trust; 35 % → never within 240 h (E6).",
        [("Fix: freeze CUSUM during an alarm, clear on a sliding window.", {"color": INK2, "bold": False})],
    ])
    b.card(0.45 + w + g, y, w, 1.45, ORANGE, 2, "One trust flag for all", [
        "A PV fault stops the SOC correction, and the stuck PV keeps feeding the forecaster (E4).",
        [("Fix: a trust flag per channel; fall back to clear-sky × NWP for PV.", {"color": INK2, "bold": False})],
    ])
    b.card(0.45 + 2 * (w + g), y, w, 1.45, PURPLE, 3, "Model is too ideal", [
        "Noise-free battery power and an exact η make open-loop error flat (E5).",
        [("Fix: add η mismatch, self-discharge and power-sensor noise.", {"color": INK2, "bold": False})],
    ])
    # hand-over
    b.text(0.45, 3.98, 7.5, 0.3, [[("Hand-over to Part 3 · a detection-aware barrier", {"color": GREEN})]],
           size=14, bold=True)
    b.rect(0.45, 4.38, 7.4, 1.07, fill="E6F2EA", shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.07)
    b.text(0.65, 4.5, 7.0, 0.9, [
        [("h = Ê − (E_backup + b_max),   b_max ≈ 20 kWh", {"bold": True, "color": GREEN, "size": 12})],
        [("In degraded mode, add z·√P for the open-loop variance.", {})],
        [("Drift has no fixed bound: it needs a periodic full-charge recalibration.", {})],
    ], size=10, color=INK2, space_after=4)
    # next
    b.panel(8.25, 3.98, 4.7, 1.47)
    b.text(8.42, 4.1, 4.4, 0.25, "Next", size=11, color=ORANGE, bold=True)
    b.text(8.42, 4.43, 4.4, 0.95, [
        "Apply fixes 1–3, re-run E4–E6: before / after",
        "Re-run E7 with 3 seeds and the new barrier",
        "Re-run E1 on the real Rye data",
    ], size=9.5, color=INK2, space_after=4)
    b.panel(0.45, 5.7, 12.5, 0.45)
    b.text(0.62, 5.7, 12.2, 0.45,
           [[("Also fixed: ", {"bold": True, "color": INK}),
             ("telemetry logs the true SOC at the end of a step but the estimate at its start — compared directly, this showed a fake 40–60 kWh error.", {})]],
           size=9.5, color=INK2, anchor=MSO_ANCHOR.MIDDLE)


def load_notes(path: Path | None) -> list[str]:
    """Speaker notes from the script markdown: one '## Slide …' section per slide, in order."""
    if not path or not path.exists():
        return [""] * 5
    sections = re.split(r"^## Slide .*$", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    return [re.sub(r"\n-{3,}\s*$", "", s).strip() for s in sections]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--figs", type=Path, default=Path("results/faults/deck"))
    ap.add_argument("--notes", type=Path, help="speaker-script markdown with '## Slide' sections")
    args = ap.parse_args()
    b = Builder(args.src, args.figs)
    notes = load_notes(args.notes) + [""] * 5
    for fn, note in zip((slide_setup, slide_detect, slide_stuck, slide_closed, slide_next), notes):
        fn(b, note)
    b.prs.save(str(args.out))
    print("wrote", args.out, "slides:", len(b.prs.slides))


if __name__ == "__main__":
    main()
