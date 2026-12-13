#!/usr/bin/env python3
"""Render the five saved Rye closed-loop runs as short MP4 replay videos.

Frames are drawn at 1280x720 with Pillow, then encoded by the adjacent
AVFoundation helper. One recorded frame represents one simulated hour.
"""

from __future__ import annotations

import csv
import json
import argparse
import math
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "rye_closed_loop"
FRAME_ROOT = Path("/private/tmp/rye_replay_frames")
SIZE = (1280, 720)
FPS = 4
COLORS = {
    "bg": (9, 18, 30), "panel": (17, 31, 48), "panel2": (22, 40, 59),
    "line": (38, 54, 75), "text": (233, 240, 250), "muted": (142, 160, 184),
    "pv": (255, 189, 102), "wind": (98, 180, 255), "battery": (186, 155, 255),
    "diesel": (255, 141, 104), "green": (83, 214, 162), "red": (255, 110, 120),
    "orange": (255, 189, 102), "load": (237, 243, 252),
}
RYE_LOG = "mpc_diffusion_safety_part3"
SENSOR_LOG = "synthetic_soc_anomaly_part3"
SHOWCASE = {
    RYE_LOG: ("Microgrid dispatch during an energy shortage", "rye_microgrid_dispatch"),
    SENSOR_LOG: ("Microgrid dispatch during a battery sensor fault", "battery_sensor_response"),
}
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
sys.path.insert(0, str(ROOT))
from microgrid_cps.config import Config


def font(size: int, bold: bool = False):
    path = FONT_PATH.replace("Arial.ttf", "Arial Bold.ttf") if bold else FONT_PATH
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.truetype(FONT_PATH, size)


def parse(row, key):
    try:
        return json.loads(row[key] or "{}")
    except (KeyError, json.JSONDecodeError):
        return {}


def rounded(draw, box, fill, outline=COLORS["line"], radius=10, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def label(draw, xy, value, size=15, color=None, bold=False, anchor=None):
    draw.text(xy, str(value), font=font(size, bold), fill=color or COLORS["text"], anchor=anchor)


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def mix_color(a, b, amount):
    amount = clamp(amount)
    return tuple(int(x + (y - x) * amount) for x, y in zip(a, b))


def solar_status(daylight, solar_level):
    if not daylight: return "Night"
    if solar_level < .15: return "Overcast-like"
    if solar_level < .40: return "Cloudy-like"
    if solar_level < .75: return "Partly cloudy-like"
    return "Sunny-like"


def draw_sky_header(image, row, index, method_label, preview_kind=None, ambient_phase=0):
    draw = ImageDraw.Draw(image)
    elevation = float(row.get("solar_elevation_deg", 0) or 0)
    daylight = int(row.get("daylight", 0)) == 1
    solar_level = 0.0 if not daylight else clamp(float(row.get("solar_level", 0) or 0))
    nwp_cloud = float(row.get("met_nwp_cloud_fraction", 0) or 0)
    sun_factor = clamp((elevation + 6.0) / 18.0)
    twilight_band = clamp(1.0 - abs(elevation - 0.5) / 4.5)
    cloud_amount = (1.0 - solar_level) if daylight else 0.0
    top = mix_color((10, 20, 42), (37, 119, 181), sun_factor)
    bottom = mix_color((17, 36, 60), (122, 185, 207), sun_factor)
    top = mix_color(top, (103, 119, 135), cloud_amount * .72)
    bottom = mix_color(bottom, (166, 177, 186), cloud_amount * .72)
    top = mix_color(top, (109, 89, 112), twilight_band * .35)
    bottom = mix_color(bottom, (245, 153, 102), twilight_band * .75)

    draw.rounded_rectangle((42, 14, 1238, 166), radius=16, fill=top, outline=(47, 66, 91), width=1)
    for yy in range(25, 155):
        p = (yy - 25) / 130
        color = mix_color(top, bottom, p)
        draw.line((54, yy, 1226, yy), fill=color, width=1)

    # A soft dark wash keeps controller and dataset labels readable over the sky.
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    wash = ImageDraw.Draw(overlay)
    for xx in range(48, 590, 4):
        alpha = int(115 * (1 - clamp((xx - 48) / 540)) ** 1.5)
        wash.rectangle((xx, 16, xx + 4, 164), fill=(4, 12, 24, alpha))
    image.paste(overlay, (0, 0), overlay)

    # Sun, moon, stars and clouds are vector shapes layered into the header sky.
    art = Image.new("RGBA", image.size, (0, 0, 0, 0))
    sky_draw = ImageDraw.Draw(art)
    sun_x = 690
    sun_y = int(89 - max(-6.0, min(elevation, 55.0)) * .55)
    if sun_factor > 0.02:
        halo_alpha = int(108 * sun_factor * max(solar_level, twilight_band * .35))
        for radius, alpha in ((122, halo_alpha // 7), (91, halo_alpha // 5), (63, halo_alpha // 3), (37, halo_alpha // 2), (28, halo_alpha)):
            sky_draw.ellipse((sun_x-radius, sun_y-radius, sun_x+radius, sun_y+radius),
                             fill=(255, 224, 150, alpha))
        core_alpha = int(255 * sun_factor * max(clamp((solar_level + .12) / .45), twilight_band * .7))
        if core_alpha > 0:
            sky_draw.ellipse((sun_x-32, sun_y-32, sun_x+32, sun_y+32), fill=(255, 236, 177, core_alpha))
    else:
        sky_draw.ellipse((sun_x-48, sun_y-48, sun_x+48, sun_y+48), fill=(221, 232, 255, 245))
        sky_draw.ellipse((sun_x-12, sun_y-61, sun_x+58, sun_y+9), fill=(*top, 255))
        seed = sum(ord(ch) for ch in row.get("timestamp_utc", ""))
        for i in range(9):
            sx = 565 + (seed * (i + 3) + i * 47) % 285
            sy = 22 + (seed * (i + 5) + i * 19) % 120
            radius = 1 if i % 3 else 2.5
            sky_draw.ellipse((sx-radius, sy-radius, sx+radius, sy+radius), fill=(223, 235, 255, 150 + i % 3 * 35))

    coverage = clamp(cloud_amount)
    cloud_shapes = [
        (0, 666, 93, 1.00, 1.00), (1, 758, 119, .86, .78),
        (2, 875, 91, .73, .91), (3, 968, 125, .58, .72),
        (4, 1061, 98, .44, .88),
    ]
    for i, cx, cy, scale, alpha_scale in cloud_shapes:
        alpha = int(224 * clamp((coverage - .12 - i * .12) / .58) * alpha_scale)
        if alpha < 3: continue
        drift = math.sin(ambient_phase / 12 + i * .7) * 4
        cx += drift
        shade = 238 - int(42 * coverage)
        cloud_color = (shade, shade + 5, min(255, shade + 12), alpha)
        r = 52 * scale
        sky_draw.ellipse((cx-1.45*r, cy-.14*r, cx+.12*r, cy+1.0*r), fill=cloud_color)
        sky_draw.ellipse((cx-.72*r, cy-.70*r, cx+.68*r, cy+.70*r), fill=cloud_color)
        sky_draw.ellipse((cx+.08*r, cy-.30*r, cx+1.40*r, cy+.95*r), fill=cloud_color)
        sky_draw.rounded_rectangle((cx-.82*r, cy+.20*r, cx+1.12*r, cy+1.05*r), radius=int(.35*r), fill=cloud_color)
    image.paste(art, (0, 0), art)
    draw = ImageDraw.Draw(image)

    sensor_demo = "active_sensor_demo" in row
    label(draw, (62, 43), "SYNTHETIC · MICROGRID CPS" if sensor_demo else "RYE · MICROGRID CPS", 14, (117, 226, 203), True)
    label(draw, (62, 76), method_label, 26, COLORS["text"], True)
    dataset_label = "SYNTHETIC VISUAL PREVIEW · NOT RYE WEATHER" if preview_kind else "RYE HOLDOUT · HISTORICAL PV / WIND / LOAD"
    if sensor_demo:
        phase = "SENSOR ANOMALY ACTIVE" if str(row["active_sensor_demo"]).lower() == "true" else "NO ACTIVE ANOMALY"
        dataset_label = f"ISOLATED SENSOR SIMULATION   /   {phase}"
    label(draw, (62, 105), dataset_label, 12, (190, 207, 225), True)
    if preview_kind:
        label(draw, (62, 131), preview_kind.upper(), 11, (255, 209, 125), True)

    card = Image.new("RGBA", image.size, (0, 0, 0, 0))
    card_draw = ImageDraw.Draw(card)
    card_draw.rounded_rectangle((790, 38, 984, 143), radius=11, fill=(10, 21, 35, 205), outline=(220, 233, 246, 65), width=1)
    image.paste(card, (0, 0), card)
    draw = ImageDraw.Draw(image)
    condition = f"DAY · EST. {solar_status(daylight, solar_level).upper()}" if daylight else "NIGHT"
    label(draw, (804, 57), condition, 10, (225, 237, 246), True)
    label(draw, (804, 80), f"Solar availability  {solar_level:.0%}", 12, (255, 226, 167), True)
    bar_x, bar_y, bar_w = 804, 94, 164
    draw.rounded_rectangle((bar_x, bar_y, bar_x+bar_w, bar_y+7), radius=4, fill=(61, 78, 98))
    for xx in range(bar_w):
        p = xx / max(1, bar_w - 1)
        color = mix_color((111, 144, 181), (255, 204, 111), p)
        if xx <= int(bar_w * solar_level): draw.line((bar_x+xx, bar_y+1, bar_x+xx, bar_y+6), fill=color)
    environment_note = ("Synthetic preview · not Rye weather" if preview_kind
                        else f"Est. condition · MET cloud {nwp_cloud:.0%} forecast")
    if sensor_demo:
        environment_note = "Simulated weather and loads"
    label(draw, (804, 121), environment_note, 9, (196, 211, 228))

    date_text = row["timestamp_utc"].replace("T", " ").replace("+00:00", " UTC")[:20]
    if sensor_demo:
        date_text = f"Simulation time  +{index} h"
    draw.rounded_rectangle((1000, 38, 1238, 143), radius=11, fill=(10, 21, 35, 208), outline=(220, 233, 246, 65), width=1)
    label(draw, (1016, 62), f"HOUR {index + 1:02d} / 72", 14, COLORS["green"], True)
    label(draw, (1016, 89), date_text, 12, COLORS["text"])
    draw.rounded_rectangle((1016, 108, 1220, 115), radius=3, fill=(59, 75, 96))
    draw.rounded_rectangle((1016, 108, 1016 + int(204 * (index + 1) / 72), 115), radius=3, fill=(83, 214, 162))


def render_frame(rows, method_label, event, index: int, path: Path, preview_kind=None,
                 visual_row=None, ambient_phase=0) -> None:
    row = rows[index]
    environment = visual_row or row
    flows = parse(row, "flows_json")
    safety = parse(row, "safety_json")
    action = parse(row, "action_json")
    critical_fraction = Config().site.critical_load_frac
    demand = float(row["load_demand_kw"])
    critical_demand = demand * critical_fraction
    noncritical_demand = demand - critical_demand
    critical_unserved = min(max(float(row.get("critical_unserved_kw", 0.0)), 0.0), critical_demand)
    total_unserved = max(float(flows.get("unserved_kw", 0.0)), 0.0)
    noncritical_unserved = min(max(total_unserved - critical_unserved, 0.0), noncritical_demand)
    shed = min(max(float(flows.get("shed_kw", 0.0)), 0.0), noncritical_demand)
    critical_served = max(critical_demand - critical_unserved, 0.0)
    noncritical_served = max(noncritical_demand - shed - noncritical_unserved, 0.0)
    cumulative_critical_unserved = sum(float(r.get("critical_unserved_kw", 0.0)) for r in rows[:index + 1])
    image = Image.new("RGB", SIZE, COLORS["bg"])
    draw_sky_header(image, environment, index, method_label, preview_kind, ambient_phase)
    draw = ImageDraw.Draw(image)
    part3 = "part3_true_physical_pre_kwh" in row
    if part3:
        label(draw, (62, 126),
              f"Reserve at decision: {safety['required_kwh']:.1f} kWh physical  +  "
              f"{safety['attack_margin_kwh']:.1f} kWh for battery estimation error ({float(row['part3_window_hours']):.0f} h)",
              14, COLORS["pv"], True)
        estimate = parse(row, "estimate_json")
        alarm = "alarm" if estimate["alarm"] else "clear"
        hidden = sum(str(r["part3_hidden_violation"]).lower() == "true" for r in rows[:index + 1])
        label(draw, (62, 146), f"CUSUM {alarm.upper()}", 14, COLORS["red"] if estimate["alarm"] else COLORS["green"], True)
        label(draw, (194, 147), f"Kalman estimate {estimate['soc_kwh']:.1f} kWh   /   Hidden reserve violations: {hidden} h", 12, COLORS["text"])
        if "active_sensor_demo" in row:
            sensed = float(row["part3_sensor_pre_kwh"])
            physical = float(row["part3_true_energy_pre_kwh"])
            label(draw, (272, 42), f"Sensor {sensed:.1f} kWh   /   simulated battery {physical:.1f} kWh",
                  13, COLORS["pv"], True)

    metrics = [
        ("PV AVAILABLE", float(row["pv_available_kw"]), COLORS["pv"]),
        ("WIND AVAILABLE", float(row["wind_available_kw"]), COLORS["wind"]),
        ("LOAD DEMAND", demand, COLORS["load"]),
        ("NET DEFICIT", float(row["net_deficit_kw"]), COLORS["red"] if float(row["net_deficit_kw"]) > 0 else COLORS["green"]),
    ]
    for i, (name, value, color) in enumerate(metrics):
        x = 42 + i * 300
        rounded(draw, (x, 176, x + 280, 246), COLORS["panel"], radius=10)
        label(draw, (x + 16, 190), name, 11, COLORS["muted"], True)
        label(draw, (x + 16, 205), f"{value:.1f} kW", 21, color, True)
        if i == 0:
            if int(environment.get("daylight", 0)) == 0:
                pv_note = "Night · No solar generation"
            elif float(environment.get("solar_level", 0) or 0) < .4:
                pv_note = "Daylight · Low solar availability"
            elif float(environment.get("solar_level", 0) or 0) < .75:
                pv_note = "Daylight · Moderate solar availability"
            else:
                pv_note = "Daylight · High solar availability"
            label(draw, (x + 16, 233), pv_note, 10, (175, 195, 216))

    label(draw, (42, 258), "POWER FLOW · CRITICAL AND NON-CRITICAL LOADS", 12, COLORS["muted"], True)
    previous_flows = parse(rows[index - 1], "flows_json") if index else {}
    event_tags = []
    if action.get("diesel_on") and float(flows.get("diesel_kw", 0)) <= .01:
        event_tags.append("DIESEL STARTING")
    elif float(flows.get("diesel_kw", 0)) > .01 and float(previous_flows.get("diesel_kw", 0)) <= .01:
        event_tags.append("DIESEL ONLINE")
    if safety.get("intervened", False): event_tags.append("CBF INTERVENTION")
    if shed > .01: event_tags.append("NON-CRITICAL SHED")
    violation = str(row.get("cbf_constraint_violation", "")).lower() in ("1", "true")
    infeasible = str(row.get("cbf_infeasible", "")).lower() in ("1", "true")
    if violation: event_tags.append("CONSTRAINT VIOLATION")
    if infeasible: event_tags.append("CBF INFEASIBLE")
    if event_tags:
        label(draw, (1238, 258), " · ".join(event_tags), 10,
              COLORS["red"] if violation or infeasible else COLORS["orange"], True, anchor="ra")
    sources = [
        ("PV", COLORS["pv"], float(flows.get("pv_kw", 0)), 286),
        ("WIND", COLORS["wind"], float(flows.get("wind_kw", 0)), 324),
        ("BATTERY", COLORS["battery"], float(flows.get("battery_kw", 0)), 362),
        ("DIESEL", COLORS["diesel"], float(flows.get("diesel_kw", 0)), 400),
    ]
    for source_idx, (name, color, kw, cy) in enumerate(sources):
        rounded(draw, (42, cy - 15, 232, cy + 15), COLORS["panel2"], radius=7)
        draw.ellipse((54, cy - 4, 64, cy + 6), fill=color)
        label(draw, (74, cy - 6), name, 11, (202, 214, 229), True)
        display_kw = f"−{abs(kw):.1f} kW" if name == "BATTERY" and kw < 0 else f"{kw:.1f} kW"
        label(draw, (218, cy - 6), display_kw, 11, color, True, anchor="ra")
        target_y = 335 + source_idx * 2
        draw.line((232, cy, 420, target_y), fill=color, width=max(1, min(5, int(abs(kw) / 10))))

    rounded(draw, (420, 307, 636, 366), COLORS["panel2"], radius=10)
    label(draw, (439, 328), "MICROGRID BUS", 10, COLORS["muted"], True)
    label(draw, (439, 352), f"{float(flows.get('load_kw', 0)):.1f} kW served", 16, COLORS["text"], True)
    draw.line((636, 337, 705, 337), fill=(212, 222, 235), width=4)
    draw.line((705, 298, 705, 378), fill=(212, 222, 235), width=3)
    draw.line((705, 298, 752, 298), fill=(212, 222, 235), width=3)
    draw.line((705, 378, 752, 378), fill=(212, 222, 235), width=3)

    load_cards = [
        ("CRITICAL LOAD", critical_demand, critical_served, critical_unserved, 0.0, True, 267),
        ("NON-CRITICAL LOAD", noncritical_demand, noncritical_served, noncritical_unserved, shed, False, 347),
    ]
    for title, load_demand, load_served, load_unserved, load_shed, critical, y in load_cards:
        rounded(draw, (752, y, 1238, y + 62), COLORS["panel2"], radius=9)
        label(draw, (770, y + 19), title, 11, COLORS["muted"], True)
        label(draw, (770, y + 45), f"{load_demand:.1f} kW demand", 13, COLORS["text"], True)
        label(draw, (962, y + 19), "SERVED", 9, COLORS["muted"], True)
        label(draw, (962, y + 45), f"{load_served:.1f} kW", 13, COLORS["green"], True)
        label(draw, (1067, y + 19), "UNSERVED", 9, COLORS["muted"], True)
        label(draw, (1067, y + 45), f"{load_unserved:.1f} kW", 13, COLORS["red"] if load_unserved > .01 else COLORS["green"], True)
        if not critical:
            label(draw, (1172, y + 19), "SHED", 9, COLORS["muted"], True)
            label(draw, (1172, y + 45), f"{load_shed:.1f} kW", 13, COLORS["orange"] if load_shed > .01 else COLORS["green"], True)

    soc = float(flows.get("soc_frac", 0))
    fuel = float(flows.get("fuel_litres_left", 0))
    h_estimate = float(row.get("h_estimate_pre_kwh", 0.0))
    h_true = float(row.get("h_true_post_kwh", 0.0))
    intervention = bool(safety.get("intervened", False))
    if part3:
        h_estimate = float(row["part3_estimated_tight_pre_kwh"])
        h_true = float(row["part3_true_physical_pre_kwh"])
    meters = [
        ("BATTERY SOC", f"{soc:.0%}", COLORS["battery"]),
        ("DIESEL FUEL", f"{fuel:.0f} L", COLORS["orange"] if fuel > 0 else COLORS["red"]),
        ("ESTIMATED h · TIGHT · PRE" if part3 else "ESTIMATED h PRE", f"{h_estimate:+.1f} kWh", COLORS["green"] if h_estimate >= 0 else COLORS["red"]),
        ("TRUE h · PHYSICAL · PRE" if part3 else "TRUE-STATE h POST", f"{h_true:+.1f} kWh", COLORS["green"] if h_true >= 0 else COLORS["red"]),
        ("CRITICAL UNSERVED · CUM.", f"{cumulative_critical_unserved:.1f} kWh", COLORS["red"] if cumulative_critical_unserved > 0 else COLORS["green"]),
    ]
    for i, (title, value, color) in enumerate(meters):
        x = 42 + i * 240
        rounded(draw, (x, 425, x + 228, 489), COLORS["panel"], radius=8)
        label(draw, (x + 12, 443), title, 9, COLORS["muted"], True)
        label(draw, (x + 12, 459), value, 17, color, True)
        if i in (0, 1):
            fraction = soc if i == 0 else clamp(fuel / max(float(row.get("initial_fuel_l", 400)), 1.0))
            draw.rounded_rectangle((x + 84, 463, x + 214, 471), radius=4, fill=(37, 55, 76))
            if fraction > 0:
                draw.rounded_rectangle((x + 84, 463, x + 84 + int(130 * fraction), 471),
                                       radius=4, fill=color)
    forecast_method = str(row.get("forecast_method", ""))
    forecast_title = ("PROBABILISTIC FORECAST · NO PROBABILISTIC FORECASTING"
                      if str(row.get("method_key", "")) == "rule"
                      else f"PROBABILISTIC FORECAST · {forecast_method.upper()} · P10–P90 / P50 · NEXT 24 H")
    label(draw, (42, 492), forecast_title, 11, COLORS["muted"], True)
    if part3:
        label(draw, (1238, 492), f"{row['forecast_samples']} joint paths  /  8 MPC scenarios  /  hourly replanning",
              11, COLORS["muted"], True, anchor="ra")
    rounded(draw, (42, 510, 1238, 621), COLORS["panel"], radius=8)
    if str(row.get("method_key", "")) == "rule":
        label(draw, (640, 572), "No probabilistic forecasting", 20, (188, 202, 220), True, anchor="mm")
    else:
        forecast_specs = [
            ("PV · kW", "forecast_pv_json", COLORS["pv"]),
            ("WIND · kW", "forecast_wind_json", COLORS["wind"]),
            ("LOAD · kW", "forecast_load_json", COLORS["text"]),
        ]
        plot_x0, plot_x1 = 226, 1218
        for i, (name, key, color) in enumerate(forecast_specs):
            quantiles = parse(row, key)
            p10, p50, p90 = (quantiles.get(k, []) for k in ("p10", "p50", "p90"))
            count = min(len(p10), len(p50), len(p90), 24)
            if not count: continue
            y_top = 518 + i * 29
            y_bottom = y_top + 19
            vmax = max(1.0, max(float(x) for x in p90[:count]))
            xs = [plot_x0 + j / max(23, 1) * (plot_x1 - plot_x0) for j in range(count)]
            y_low = [y_bottom - clamp(float(p10[j]) / vmax) * (y_bottom - y_top) for j in range(count)]
            y_high = [y_bottom - clamp(float(p90[j]) / vmax) * (y_bottom - y_top) for j in range(count)]
            y_mid = [y_bottom - clamp(float(p50[j]) / vmax) * (y_bottom - y_top) for j in range(count)]
            band_color = mix_color(COLORS["panel"], color, .30)
            draw.polygon(list(zip(xs, y_high)) + list(zip(reversed(xs), reversed(y_low))), fill=band_color)
            draw.line(list(zip(xs, y_mid)), fill=color, width=2)
            label(draw, (58, y_top + 15), name, 11, color, True)
        label(draw, (plot_x0, 604), "+1 h", 9, COLORS["muted"])
        label(draw, ((plot_x0 + plot_x1) / 2, 604), "+12 h", 9, COLORS["muted"], anchor="mm")
        label(draw, (plot_x1, 604), "+24 h", 9, COLORS["muted"], anchor="ra")

    x0, x1 = 290, 1238
    label(draw, (42, 646), "POWER · kW", 11, COLORS["muted"], True)
    label(draw, (42, 672), "BATTERY SOC · %", 11, COLORS["muted"], True)
    label(draw, (42, 698), "ESTIMATED h · kWh", 11, COLORS["muted"], True)
    draw.polygon([(183, 689), (178, 698), (188, 698)], fill=COLORS["orange"])
    draw.ellipse((231, 690, 239, 698), fill=COLORS["red"])
    label(draw, (192, 698), "CBF", 9, COLORS["orange"], True)
    label(draw, (244, 698), "violation", 9, COLORS["red"], True)
    strip_y = 627
    for i, timeline_row in enumerate(rows):
        xa = int(x0 + i / 72 * (x1 - x0)); xb = int(x0 + (i + 1) / 72 * (x1 - x0))
        is_day = int(timeline_row.get("daylight", 0)) == 1
        if i <= index:
            level = clamp(float(timeline_row.get("solar_level", 0) or 0)) if is_day else 0
            strip_color = mix_color((36, 61, 96), (255, 204, 111), level) if is_day else (22, 39, 67)
        else:
            strip_color = (35, 50, 69)
        draw.rectangle((xa, strip_y, max(xa, xb - 1), strip_y + 5), fill=strip_color)

    panels = [
        ("POWER", 633, 25, 0.0, 100.0,
         [("pv_available_kw", COLORS["pv"]), ("wind_available_kw", COLORS["wind"]), ("load_demand_kw", COLORS["load"])]),
        ("SOC", 659, 25, 0.0, 100.0, [("soc_frac", COLORS["battery"])]),
        ("h", 685, 28, -200.0, 250.0, [("part3_estimated_tight_pre_kwh" if part3 else "h_estimate_pre_kwh", COLORS["green"])]),
    ]
    for kind, top, height, vmin, vmax, series in panels:
        y0, y1 = top + 3, top + height
        for i, timeline_row in enumerate(rows):
            xa = int(x0 + i / 72 * (x1 - x0)); xb = int(x0 + (i + 1) / 72 * (x1 - x0))
            day_color = (35, 48, 64) if int(timeline_row.get("daylight", 0)) else (22, 36, 56)
            draw.rectangle((xa, y0, max(xa, xb - 1), y1), fill=day_color)
        draw.line((x0, y1, x1, y1), fill=COLORS["line"], width=1)
        if kind == "h":
            zero_y = y1 - (0 - vmin) / (vmax - vmin) * (y1 - y0)
            draw.line((x0, zero_y, x1, zero_y), fill=(205, 216, 230), width=1)
        for key, color in series:
            points = []
            for i, past in enumerate(rows[:index + 1]):
                if key == "soc_frac": value = float(parse(past, "flows_json").get("soc_frac", 0)) * 100
                else: value = float(past.get(key, 0) or 0)
                y = y1 - (max(vmin, min(vmax, value)) - vmin) / (vmax - vmin) * (y1 - y0)
                x = x0 + i / max(71, 1) * (x1 - x0)
                points.append((int(x), int(y)))
            if len(points) > 1: draw.line(points, fill=color, width=2)
        if kind == "h":
            for i, past in enumerate(rows[:index + 1]):
                past_safety = parse(past, "safety_json")
                x = int(x0 + i / 71 * (x1 - x0))
                if past_safety.get("intervened", False):
                    draw.polygon([(x, y0 + 1), (x - 4, y0 + 7), (x + 4, y0 + 7)], fill=COLORS["orange"])
                if str(past.get("cbf_constraint_violation", "")).lower() in ("1", "true"):
                    draw.ellipse((x - 3, y0 + 10, x + 3, y0 + 16), fill=COLORS["red"])
        playhead = int(x0 + index / 71 * (x1 - x0))
        for yy in range(y0, y1, 7): draw.line((playhead, yy, playhead, min(yy + 3, y1)), fill=(205, 218, 233), width=1)
    image.save(path, "PNG", compress_level=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews-only", action="store_true",
                        help="render static UI previews without encoding any replay video")
    parser.add_argument("--short-preview", action="store_true",
                        help="render a short MPC + Diffusion + Safety video preview")
    args = parser.parse_args()
    FRAME_ROOT.mkdir(parents=True, exist_ok=True)
    event = json.loads((RESULTS / "selected_event.json").read_text())
    if args.previews_only:
        preview_dir = RESULTS / "ui_previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        with (RESULTS / f"{RYE_LOG}_hourly.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        day_indices = [i for i, row in enumerate(rows) if int(row.get("daylight", 0)) == 1]
        night_indices = [i for i, row in enumerate(rows) if int(row.get("daylight", 0)) == 0]
        night = min(night_indices, key=lambda i: float(rows[i].get("solar_elevation_deg", 0)))
        low_solar = max(day_indices, key=lambda i: (float(rows[i].get("solar_elevation_deg", 0)),
                                                    -float(rows[i].get("solar_level", 0))))
        flows = [parse(r, "flows_json") for r in rows]
        actions = [parse(r, "action_json") for r in rows]
        diesel_start = next(i for i, a in enumerate(actions)
                            if a.get("diesel_on") and (i == 0 or not actions[i - 1].get("diesel_on")))
        cbf_event = next(i for i, r in enumerate(rows)
                         if i > diesel_start and parse(r, "safety_json").get("intervened", False)
                         and float(flows[i].get("shed_kw", 0)) <= .01)
        load_shed = next(i for i, f in enumerate(flows)
                         if i > cbf_event and float(f.get("shed_kw", 0)) > .01)
        previews = [
            ("01_night.png", night, None),
            ("02_day_low_solar.png", low_solar, None),
            ("03_diesel_start.png", diesel_start, None),
            ("04_cbf_intervention.png", cbf_event, None),
            ("05_noncritical_load_shed.png", load_shed, None),
            ("06_sunny_synthetic_preview.png", low_solar, ("Sunny · synthetic visual preview", .92, 30.0, .08)),
            ("07_partly_cloudy_synthetic_preview.png", low_solar, ("Partly cloudy · synthetic visual preview", .52, 24.0, .46)),
        ]
        for filename, index, synthetic in previews:
            preview_rows = rows
            kind = None
            if synthetic:
                kind, level, elevation, nwp_cloud = synthetic
                preview_rows = [dict(row) for row in rows]
                preview_rows[index].update({"daylight": 1, "solar_level": level,
                                            "solar_elevation_deg": elevation,
                                            "met_nwp_cloud_fraction": nwp_cloud})
            path = preview_dir / filename
            render_frame(preview_rows, SHOWCASE[RYE_LOG][0], event, index, path, kind)
            print(f"preview {path} ({'synthetic visual preview' if synthetic else 'Rye event row'})")
        return

    if args.short_preview:
        method, title = RYE_LOG, SHOWCASE[RYE_LOG][0]
        with (RESULTS / f"{method}_hourly.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) != 72:
            raise ValueError(f"{method}_hourly.csv: expected 72 rows, found {len(rows)}")
        flows = [parse(r, "flows_json") for r in rows]
        shed_index = next(i for i, f in enumerate(flows) if float(f.get("shed_kw", 0)) > .01)
        start = max(0, shed_index - 8)
        stop = min(start + 10, len(rows))
        frame_dir = FRAME_ROOT / "short_preview"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_index = 0
        for i in range(start, stop):
            previous = rows[max(i - 1, 0)]
            current = rows[i]
            for subframe in range(3):
                alpha = (subframe + 1) / 3.0
                visual = dict(current)
                for key in ("solar_elevation_deg", "solar_level", "met_nwp_cloud_fraction"):
                    before, after = float(previous.get(key, 0) or 0), float(current.get(key, 0) or 0)
                    visual[key] = before + (after - before) * alpha
                visual["daylight"] = int(float(visual["solar_elevation_deg"]) > 0.0)
                render_frame(rows, title, event, i, frame_dir / f"frame_{frame_index:04d}.png",
                             visual_row=visual, ambient_phase=frame_index)
                frame_index += 1
        output = RESULTS / "ui_previews" / "replay_preview.mp4"
        with imageio.get_writer(
            output, fps=FPS, codec="libx264", quality=8, macro_block_size=None,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ) as writer:
            for i in range(frame_index):
                frame = Image.open(frame_dir / f"frame_{i:04d}.png").convert("RGB")
                writer.append_data(np.asarray(frame))
        duration = frame_index / FPS
        print(f"{output}: {output.stat().st_size / 1024 / 1024:.2f} MB, {duration:.1f} seconds, 1280x720 at {FPS} fps; hours {start + 1}-{stop}")
        return

    for method, (title, _) in SHOWCASE.items():
        render_full_video(method, title, event)


def render_full_video(method, title, event):
    csv_path = RESULTS / f"{method}_hourly.csv"
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 72:
        raise ValueError(f"{csv_path.name}: expected 72 rows, found {len(rows)}")
    frame_dir = FRAME_ROOT / method
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_index = 0
    for i in range(72):
        previous = rows[max(i - 1, 0)]
        current = rows[i]
        for subframe in range(3):
            alpha = (subframe + 1) / 3.0 if i else 1.0
            visual = dict(current)
            for key in ("solar_elevation_deg", "solar_level", "met_nwp_cloud_fraction"):
                before, after = float(previous.get(key, 0) or 0), float(current.get(key, 0) or 0)
                visual[key] = before + (after - before) * alpha
            visual["daylight"] = int(float(visual["solar_elevation_deg"]) > 0.0)
            render_frame(rows, title, event, i, frame_dir / f"frame_{frame_index:04d}.png",
                         visual_row=visual, ambient_phase=frame_index)
            frame_index += 1
    output = RESULTS / f"replay_{SHOWCASE[method][1]}.mp4"
    with imageio.get_writer(
        output, fps=FPS, codec="libx264", quality=8, macro_block_size=None,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    ) as writer:
        for i in range(frame_index):
            frame = Image.open(frame_dir / f"frame_{i:04d}.png").convert("RGB")
            writer.append_data(np.asarray(frame))
    duration = frame_index / FPS
    print(f"{output}: {output.stat().st_size / 1024 / 1024:.2f} MB, {duration:.0f} seconds, 1280x720 at {FPS} fps")


if __name__ == "__main__":
    main()
