#!/usr/bin/env python3
"""Append the Part 3 (attack-aware safety margin) slides to the deck.

    python scripts/build_part3_slides.py SRC.pptx OUT.pptx [--figs results/part3/deck] [--notes script.md]

Same styling as build_partc_slides.py (its Builder is reused).  Numbers come
from results/part3/p1-p4.csv; see results/part3/结果摘要.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_partc_slides import (  # noqa: E402
    BORDER, GREEN, INK, INK2, MUTED, NAVY, ORANGE, PURPLE, RED, Builder, load_notes,
)
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR  # noqa: E402


def slide_setup(b: Builder, notes: str):
    b.new_slide("Part 3: Margin for hidden error", notes)
    b.text(0.45, 1.78, 12.4, 0.3,
           "Part C: h = Ê − E_backup ≥ 0 can hold while the true margin is negative  ·  "
           "Part 3 sizes that gap and reserves it",
           size=11, color=MUTED)
    b.rule(0.45, 2.2, 12.5)

    # left: the bound
    b.text(0.45, 2.35, 6.2, 0.3, [[("1 · Worst error an attack can hide", {"color": NAVY})]], size=14, bold=True)
    b.panel(0.45, 2.75, 6.2, 1.62)
    b.text(0.62, 2.85, 5.9, 1.45, [
        [("Exact battery-power model  ⇒  ", {}), ("e_t = e_{t−1} + K·ν_t", {"bold": True, "color": INK})],
        [("No alarm  ⇒  ", {}), ("Σ (ν_t − δ) ≤ τ", {"bold": True, "color": INK}), ("  over any window", {})],
        [("δ_attack(N) = K (δN + τ) + 3σ  ≈  1.24·N + 20 kWh", {"bold": True, "color": GREEN, "size": 13})],
        [("K = 0.618 · δ = 2 kWh · τ = 25 kWh · σ = 1.57 kWh  →  N_max = 24 h: ", {}),
         ("49.8 kWh", {"bold": True, "color": INK})],
    ], size=9.5, color=INK2, space_after=5)

    b.text(0.45, 4.5, 6.2, 0.3, [[("2 · Three corrections to the plan", {"color": NAVY})]], size=14, bold=True)
    rows = [("δ_attack ≈ Nδ + τ", "K(δN+τ)+3σ — the plan is 1.6× too loose (73 vs 50 kWh)"),
            ("Stealthy ramp = δ / h", "caught after ≈ 20 h; the stealthy rate is Kδ ≈ 1.24 kWh/h"),
            ("Any attack length N", "the bound grows forever, so assume N ≤ N_max")]
    colors = [[None, ORANGE], [None, ORANGE], [None, ORANGE]]
    b.grid(0.45, 4.88, [1.9, 4.3], rows, header=["PLAN SAID", "MEASURED"], size=9.5, row_h=0.3, colors=colors)

    # right: implementation + attacks
    x0, w = 6.95, 6.0
    b.text(x0, 2.35, w, 0.3, [[("3 · Implementation", {"color": NAVY})]], size=14, bold=True)
    b.card(x0, 2.75, w, 1.62, GREEN, None, "h = Ê − E_backup ≥ δ_attack(N_max)", [
        "Added to E_backup: the MPC reserve and the CBF filter tighten together",
        "Also on the hard SOC floor while the genset runs",
        "One switch: control.attack_margin = none | tight | naive  (default none)",
    ], body_size=9.5, body_color=INK2, body_bold=False)
    b.text(x0, 4.5, w, 0.3, [[("4 · Attacks  ", {"color": NAVY}),
                              ("all inflate the SOC reading", {"color": MUTED, "size": 9, "bold": False})]],
           size=14, bold=True)
    rows = [("Bias 4 %", "+16 kWh step (Part C's worst undetected bias)"),
            ("Ramp δ / h", "the plan's 'inject exactly δ per step'"),
            ("Stealthy ramp", "10 kWh jump, then 0.95·Kδ per hour"),
            ("Worst case", "reads the filter, keeps CUSUM at τ − 1 every hour")]
    b.grid(x0, 4.88, [1.55, 4.45], rows, header=None, size=9.5, row_h=0.3)

    # bottom: experiments
    chips = [("P1", "Bound", "open loop, 5 seeds"), ("P2", "Closed loop", "3 margins × 5 attacks"),
             ("P3", "Price", "N_max = 6 – 48 h"), ("P4", "Limits", "attack > N_max")]
    cw, gap, cx = 2.0, 0.12, 0.45
    for k, a, c in chips:
        b.rect(cx, 6.17, cw, 0.6, fill="FFFFFF", line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.1)
        b.text(cx + 0.12, 6.23, cw - 0.2, 0.22, [[(k + "  ", {"color": GREEN}), (a, {"color": INK})]], size=10.5,
               bold=True)
        b.text(cx + 0.12, 6.49, cw - 0.2, 0.2, c, size=8.5, color=MUTED)
        cx += cw + gap
    b.text(cx + 0.1, 6.17, 12.95 - cx - 0.1, 0.6,
           "P2–P4: MPC + copula + safety filter, 1 seed, calm and 72 h cloudy, 24 h attack from hour 24. "
           "5 new unit tests check the bound against the real estimator.",
           size=9, color=INK2, anchor=MSO_ANCHOR.MIDDLE)


def slide_bound(b: Builder, notes: str):
    b.new_slide("The bound holds", notes)
    b.rule(0.45, 2.2, 12.5)
    w, g = 4.03, 0.205
    b.card(0.45, 2.3, w, 1.12, NAVY, 1, "Nothing beats the bound",
           ["The worst-case attacker never alarms and", "stays under K(δN+τ)+3σ at every N."])
    b.card(0.45 + w + g, 2.3, w, 1.12, ORANGE, 2, "δ per hour is caught",
           ["Detected after 20–22 h: 3 / 5 runs at 24 h,", "5 / 5 at 48 h. It cannot test the margin."])
    b.card(0.45 + 2 * (w + g), 2.3, w, 1.12, RED, 3, "Kδ per hour is not",
           ["1.24 kWh/h looks like noise forever, so the", "error has no fixed bound: N_max is a choice."])
    b.pic("fig1_bound.png", 0.45, 3.52, h=3.0, alt="Max over-estimate vs attack length against the bound")
    b.text(0.45, 6.55, 7.4, 0.3,
           "P1 · rule controller, 5 seeds. Hollow: detected during the attack. "
           "The worst case bends at 48 h only because Ê hits the 400 kWh ceiling.",
           size=8, color=MUTED)
    px = 5.85
    b.panel(px, 3.6, 12.95 - px, 2.9)
    b.text(px + 0.2, 3.72, 6.6, 0.25, "Max over-estimate Ê − E (kWh), 5 seeds", size=11, color=ORANGE, bold=True)
    rows = [("6 h", "27.6", "22.2", "11.3"),
            ("12 h", "35.0", "28.6", "22.3"),
            ("24 h", "49.8", "37.7", "34.2 ✕"),
            ("48 h", "79.5", "51.5", "34.2 ✕")]
    end = b.grid(px + 0.2, 4.05, [1.1, 1.75, 1.75, 2.0], rows,
                 header=["ATTACK N", "BOUND K(δN+τ)+3σ", "WORST CASE", "RAMP δ / h"], size=9.5, row_h=0.27)
    b.text(px + 0.2, end + 0.02, 6.6, 0.25, "✕ caught by the CUSUM during the attack", size=8, color=MUTED)
    b.text(px + 0.2, end + 0.38, 6.6, 0.6,
           "N = 0 gives Kτ + 3σ ≈ 20 kWh, the b_max that Part C handed over: the two results agree.",
           size=9.5, color=NAVY, bold=True)


def slide_closed(b: Builder, notes: str):
    b.new_slide("Closed loop: hidden violations removed", notes)
    b.text(0.45, 1.78, 12.4, 0.3,
           "Hidden violation: the filter sees Ê − E_backup − δ ≥ 0 while the true E − E_backup < 0",
           size=11, color=MUTED)
    b.rule(0.45, 2.2, 12.5)
    b.pic("fig4_trace.png", 0.45, 2.3, h=3.95, alt="True and believed margin under the worst-case attack")
    b.text(0.45, 6.28, 6.4, 0.3,
           "Worst-case attack (shaded) on a cloudy day · ✕ = hidden violation · top: original, bottom: tight margin",
           size=8, color=MUTED)
    x0 = 6.95
    b.text(x0, 2.35, 6.0, 0.3, [[("P2 · calm / cloudy", {"color": GREEN})]], size=14, bold=True)
    rows = [("Bias 4 %", "0 / 2", "0 / 0", "22 / 5", "0 / 0"),
            ("Ramp δ / h", "1 / 16", "0 / 0", "70 / 87", "0 / 0"),
            ("Stealthy ramp", "1 / 16", "0 / 0", "79 / 117", "0 / 0"),
            ("Worst case", "1 / 23", "0 / 0", "90 / 160", "0 / 0.1")]
    colors = [[None, RED, GREEN, RED, GREEN]] * 4
    end = b.grid(x0, 2.75, [1.45, 1.1, 1.05, 1.25, 1.15], rows,
                 header=["ATTACK", "HIDDEN h≥0", "HIDDEN TIGHT", "UNSERVED h≥0", "UNSERVED TIGHT"],
                 size=9.5, row_h=0.3, colors=colors)
    b.text(x0, end + 0.02, 6.0, 0.25,
           "Hidden = steps · unserved = kWh over 72 h · the looser δN + τ also gives 0 / 0 everywhere.",
           size=8.5, color=MUTED)
    b.panel(x0, 4.85, 6.0, 1.4)
    b.text(x0 + 0.17, 4.95, 5.7, 1.25, [
        [("Remaining dips are visible, not hidden. ", {"bold": True, "color": ORANGE}),
         ("On the cloudy day the true h still drops below 0 for 2–3 h (to −25 kWh), but the filter sees it too.", {})],
        [("Cause: ", {"bold": True, "color": INK}),
         ("a forecast update lifts E_backup by ≈ 30 kWh in one hour and the genset needs an hour to start. "
          "The no-attack baseline shows the same (5 h).", {})],
    ], size=9.5, color=INK2, space_after=5)


def slide_limits(b: Builder, notes: str):
    b.new_slide("Price of the margin, and where it stops", notes)
    b.rule(0.45, 2.2, 12.5)
    b.text(0.45, 2.32, 7.2, 0.3, [[("1 · Price  ", {"color": NAVY}),
                                   ("P3 · tight margin, sweep N_max", {"color": MUTED, "size": 9, "bold": False})]],
           size=14, bold=True)
    b.pic("fig3_cost.png", 0.45, 2.7, w=7.1, alt="Fuel vs N_max and hidden violations vs N_max")
    b.text(0.45, 5.52, 7.1, 0.5, [
        [("No attack, fuel over 72 h: ", {"bold": True, "color": INK}),
         ("calm 131 → 150 L (+15 %), cloudy +1 %. The plan's δN + τ costs +23 % / +7 %.", {})],
        [("N_max must cover the attack: ", {"bold": True, "color": INK}),
         ("6 h or 12 h against a 24 h attack lets 9 or 1 hidden hours through.", {})],
    ], size=9.5, color=INK2, space_after=3)

    x0 = 7.85
    b.text(x0, 2.32, 5.1, 0.3, [[("2 · Limit  ", {"color": NAVY}),
                                 ("P4 · attack longer than N_max = 24 h", {"color": MUTED, "size": 9, "bold": False})]],
           size=14, bold=True)
    rows = [("24 h", "44 / 44", "0 / 0", "0 / 0"),
            ("48 h", "66 / 74", "0 / 2", "1.6 / 21"),
            ("72 h", "75 / 96", "0 / 1", "11 / 27")]
    colors = [[None, None, None, None], [None, RED, RED, RED], [None, RED, RED, RED]]
    end = b.grid(x0, 2.72, [1.1, 1.4, 1.2, 1.4], rows, header=["ATTACK", "OVER-EST kWh", "HIDDEN h", "UNSERVED"],
                 size=9.5, row_h=0.3, colors=colors)
    b.text(x0, end + 0.02, 5.1, 0.25, "calm / cloudy · δ = 49.8 kWh", size=8.5, color=MUTED)
    b.panel(x0, 4.25, 5.1, 1.77)
    b.text(x0 + 0.17, 4.35, 4.8, 1.6, [
        [("Once the hidden error passes δ, violations and lost load return.", {"bold": True, "color": RED})],
        [("The guarantee holds only if:", {"bold": True, "color": INK})],
        "•  the battery-power model is exact",
        "•  the attack lasts no longer than N_max",
        "•  the attack never trips an alarm",
    ], size=9.5, color=INK2, space_after=3)

    w, g, y = 4.03, 0.205, 6.15
    for i, (col, head, body) in enumerate((
        (RED, "Lock-up after the attack", "Sensor recovers → alarm that never clears; Ê stays frozen high"),
        (ORANGE, "Alarm–clear cycles", "Each cleared alarm refills τ; keep the margin after an alarm"),
        (PURPLE, "Next", "Forecast-revision allowance in the CBF · 3 seeds · re-anchor Ê"),
    )):
        x = 0.45 + i * (w + g)
        b.rect(x, y, w, 0.62, fill="FFFFFF", line=BORDER, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.1)
        b.rect(x, y, 0.05, 0.62, fill=col)
        b.text(x + 0.18, y + 0.06, w - 0.3, 0.22, head, size=10.5, color=col, bold=True)
        b.text(x + 0.18, y + 0.32, w - 0.3, 0.25, body, size=8.5, color=INK2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--figs", type=Path, default=Path("results/part3/deck"))
    ap.add_argument("--notes", type=Path)
    args = ap.parse_args()
    b = Builder(args.src, args.figs)
    notes = load_notes(args.notes) + [""] * 4
    for fn, note in zip((slide_setup, slide_bound, slide_closed, slide_limits), notes):
        fn(b, note)
    b.prs.save(str(args.out))
    print("wrote", args.out, "slides:", len(b.prs.slides))


if __name__ == "__main__":
    main()
