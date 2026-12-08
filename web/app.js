/* Digital-twin console.
 *
 * One EventSource carries telemetry in; every POST goes to /api/command or
 * /api/event.  No framework and no build step: the page is small enough that
 * direct DOM updates stay readable, and a course project should be clonable
 * and runnable without a toolchain.
 *
 * Rule for every visual element: it renders one quantity that exists in the
 * telemetry, and the comment next to it names that quantity.  Nothing here is
 * decorative weather (there is no precipitation variable, so there is no rain).
 */

const HISTORY = 120;                      // steps kept for the time charts
const FAN_PAST = 12;                      // realised steps shown left of "now" in the fan
const state = { config: null, history: [], latest: null, playing: false, view: 'cps' };
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function svgEl(tag, attrs = {}, parent = null) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}

/* ====================================================== minimal charting */

/* Series types: line | band | bars | hline | vline | shade | dots.
 * null entries in line/band data are gaps, so a series may cover only part of
 * the x-range (the fan's realised past and forecast future share one axis). */
function drawChart(canvas, spec) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 10, right: spec.right ? 44 : 12, bottom: 20, left: 44 };
  const box = {
    x: pad.left, y: pad.top,
    w: width - pad.left - pad.right, h: height - pad.top - pad.bottom,
  };
  const n = Math.max(spec.n, 2);
  const sx = (i) => box.x + (i / (n - 1)) * box.w;
  const scale = (axis) => (v) => {
    const a = spec[axis];
    return box.y + box.h - ((v - a.min) / (a.max - a.min || 1)) * box.h;
  };
  const sy = { left: scale('left'), right: spec.right ? scale('right') : null };
  const ok = (v) => v != null && !Number.isNaN(v);

  // grid + axis labels
  ctx.strokeStyle = css('--line');
  ctx.fillStyle = css('--muted');
  ctx.font = '10px ui-sans-serif, system-ui, sans-serif';
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const y = box.y + (k / 4) * box.h;
    ctx.globalAlpha = 0.55;
    ctx.beginPath(); ctx.moveTo(box.x, y); ctx.lineTo(box.x + box.w, y); ctx.stroke();
    ctx.globalAlpha = 1;
    const value = spec.left.max - (k / 4) * (spec.left.max - spec.left.min);
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(spec.left.fmt ? spec.left.fmt(value) : value.toFixed(0), box.x - 6, y);
    if (spec.right) {
      const rv = spec.right.max - (k / 4) * (spec.right.max - spec.right.min);
      ctx.textAlign = 'left';
      ctx.fillText(spec.right.fmt ? spec.right.fmt(rv) : rv.toFixed(0), box.x + box.w + 6, y);
    }
  }
  (spec.ticks || []).forEach(({ i, label }) => {
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(label, sx(i), box.y + box.h + 5);
  });

  for (const s of spec.series) {
    const y = sy[s.axis || 'left'];
    if (s.type === 'shade') {               // vertical bands where mask[i] is true
      ctx.fillStyle = s.color; ctx.globalAlpha = s.alpha ?? 0.15;
      const w = box.w / (n - 1);
      s.mask.forEach((on, i) => { if (on) ctx.fillRect(sx(i) - w / 2, box.y, w, box.h); });
      ctx.globalAlpha = 1;
    } else if (s.type === 'band') {
      ctx.fillStyle = s.color; ctx.globalAlpha = s.alpha ?? 0.18;
      let i = 0;
      while (i < n) {                       // one polygon per contiguous defined run
        while (i < n && !(ok(s.upper[i]) && ok(s.lower[i]))) i++;
        const start = i;
        while (i < n && ok(s.upper[i]) && ok(s.lower[i])) i++;
        if (i - start < 2) continue;
        ctx.beginPath();
        for (let j = start; j < i; j++) (j === start ? ctx.moveTo : ctx.lineTo).call(ctx, sx(j), y(s.upper[j]));
        for (let j = i - 1; j >= start; j--) ctx.lineTo(sx(j), y(s.lower[j]));
        ctx.closePath(); ctx.fill();
      }
      ctx.globalAlpha = 1;
    } else if (s.type === 'bars') {
      ctx.fillStyle = s.color;
      const w = Math.max(1.5, box.w / n - 1);
      s.data.forEach((v, i) => {
        if (!v) return;
        const top = y(v), base = y(0);
        ctx.fillRect(sx(i) - w / 2, Math.min(top, base), w, Math.max(Math.abs(base - top), 1.2));
      });
    } else if (s.type === 'hline' || s.type === 'vline') {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1; ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      if (s.type === 'hline') { ctx.moveTo(box.x, y(s.value)); ctx.lineTo(box.x + box.w, y(s.value)); }
      else { ctx.moveTo(sx(s.i), box.y); ctx.lineTo(sx(s.i), box.y + box.h); }
      ctx.stroke(); ctx.setLineDash([]);
      if (s.label) {
        ctx.fillStyle = s.color; ctx.textBaseline = 'bottom';
        ctx.textAlign = s.type === 'hline' ? 'right' : 'left';
        s.type === 'hline'
          ? ctx.fillText(s.label, box.x + box.w - 2, y(s.value) - 2)
          : ctx.fillText(s.label, sx(s.i) + 3, box.y + 10);
      }
    } else if (s.type === 'dots') {
      ctx.fillStyle = s.color;
      s.data.forEach((v, i) => { if (ok(v)) { ctx.beginPath(); ctx.arc(sx(i), y(v), s.r || 2.6, 0, 2 * Math.PI); ctx.fill(); } });
    } else {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.8;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      let started = false;
      s.data.forEach((v, i) => {
        if (!ok(v)) { started = false; return; }
        started ? ctx.lineTo(sx(i), y(v)) : ctx.moveTo(sx(i), y(v));
        started = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
}

/* ================================================================ scene */

const HORIZON_Y = 150;                    // sun elevation 0 deg
const SUN_DEG_PER_PX = 60 / 132;          // 60 deg of elevation spans the sky band
const sunX = (hourOfDay) => 30 + (hourOfDay / 24) * 700;
const sunY = (deg) => HORIZON_Y - deg / SUN_DEG_PER_PX;

const SOURCES = {                         // left column; each feeds the load bus
  pv:      { y: 166, label: 'PV',      colour: '--pv' },
  wind:    { y: 224, label: 'Wind',    colour: '--wind' },
  battery: { y: 282, label: 'Battery', colour: '--battery' },
  diesel:  { y: 340, label: 'Genset',  colour: '--diesel' },
};
const SRC_X = 26, SRC_W = 158, SRC_H = 48;
const LOAD = { x: 430, y: 166, w: 304, h: 58 };
const HOUSES = { x: 436, y: 244, cols: 15, cellW: 20, cellH: 38 };
const KW_FULL = 160;                      // line width saturates here (largest unit is 150 kW)
const PX_PER_S_PER_KW = 0.9;              // dash speed: 100 kW -> 90 px/s

const anim = { links: {}, rotor: { angle: 0, rpm: 0 }, last: null };

function buildScene() {
  const links = $('links'), nodes = $('nodes');
  links.innerHTML = ''; nodes.innerHTML = '';

  Object.entries(SOURCES).forEach(([key, src], k) => {
    const a = [SRC_X + SRC_W, src.y + SRC_H / 2];
    const b = [LOAD.x, LOAD.y + 12 + k * 11];
    const mid = (a[0] + b[0]) / 2;
    const d = `M ${a[0]} ${a[1]} C ${mid} ${a[1]}, ${mid} ${b[1]}, ${b[0]} ${b[1]}`;
    svgEl('path', { d, class: 'flow-base', stroke: css(src.colour) }, links);
    const path = svgEl('path', { d, class: 'flow-dash', stroke: css(src.colour), id: `link-${key}` }, links);
    svgEl('text', { x: mid, y: (a[1] + b[1]) / 2 - 6, 'text-anchor': 'middle', class: 'unit', id: `label-${key}` }, links);
    anim.links[key] = { path, kw: 0, offset: 0 };

    const g = svgEl('g', { id: `node-${key}` }, nodes);
    svgEl('rect', { class: 'node-box', id: `box-${key}`, x: SRC_X, y: src.y, width: SRC_W, height: SRC_H, rx: 9 }, g);
    svgEl('text', { x: SRC_X + 46, y: src.y + 20, class: 'node-label' }, g).textContent = src.label;
    svgEl('text', { x: SRC_X + 46, y: src.y + 36, class: 'unit', id: `val-${key}` }, g).textContent = '--';
    drawGlyph(key, g, SRC_X + 22, src.y + SRC_H / 2);
  });

  const g = svgEl('g', {}, nodes);
  svgEl('rect', { class: 'node-box', id: 'box-load', x: LOAD.x, y: LOAD.y, width: LOAD.w, height: LOAD.h, rx: 9 }, g);
  svgEl('text', { x: LOAD.x + 14, y: LOAD.y + 22, class: 'node-label' }, g).textContent = 'Community load';
  svgEl('text', { x: LOAD.x + 14, y: LOAD.y + 41, class: 'unit', id: 'val-load' }, g).textContent = '--';
}

function drawGlyph(key, g, cx, cy) {
  if (key === 'pv') {                     // static panel icon
    svgEl('polygon', { points: `${cx - 13},${cy + 8} ${cx - 6},${cy - 8} ${cx + 13},${cy - 8} ${cx + 6},${cy + 8}`, class: 'glyph pv' }, g);
  } else if (key === 'wind') {            // rotor speed tracks wind_available_kw
    svgEl('line', { x1: cx, y1: cy, x2: cx, y2: cy + 16, class: 'glyph-stroke' }, g);
    const rotor = svgEl('g', { id: 'rotor', transform: `translate(${cx} ${cy - 2})` }, g);
    for (let k = 0; k < 3; k++) {
      svgEl('path', { d: 'M 0 0 L -2.2 -13 L 0 -15 L 2.2 -13 Z', class: 'glyph wind', transform: `rotate(${k * 120})` }, rotor);
    }
  } else if (key === 'battery') {         // fill height = soc_frac
    svgEl('rect', { x: cx - 8, y: cy - 13, width: 16, height: 26, rx: 2, class: 'glyph-stroke' }, g);
    svgEl('rect', { x: cx - 3, y: cy - 16, width: 6, height: 3, class: 'glyph battery' }, g);
    svgEl('rect', { x: cx - 6, y: cy + 11, width: 12, height: 0, class: 'glyph battery', id: 'battery-fill' }, g);
  } else if (key === 'diesel') {          // LED: running / starting / off
    svgEl('circle', { cx, cy, r: 7, class: 'led-svg off', id: 'led-diesel' }, g);
  }
}

function buildHouses(count, criticalFrac) {
  const root = $('houses');
  root.innerHTML = '';
  const critical = Math.round(count * criticalFrac);
  for (let i = 0; i < count; i++) {
    const col = i % HOUSES.cols, row = Math.floor(i / HOUSES.cols);
    const x = HOUSES.x + col * HOUSES.cellW, y = HOUSES.y + row * HOUSES.cellH;
    const g = svgEl('g', { class: 'house lit', id: `house-${i}` }, root);
    svgEl('polygon', { points: `${x + 2},${y + 10} ${x + 8},${y + 3} ${x + 14},${y + 10}`, class: 'roof' }, g);
    svgEl('rect', { x: x + 3, y: y + 10, width: 10, height: 10, class: 'body' }, g);
    svgEl('rect', { x: x + 6, y: y + 13, width: 4, height: 4, class: 'window' }, g);
    if (i < critical) svgEl('line', { x1: x + 2, y1: y + 23, x2: x + 14, y2: y + 23, class: 'crit-mark' }, g);
  }
  root.dataset.count = count;
  root.dataset.critical = critical;
}

/* Houses: served / shed / unserved, as shares of demand.
 *   demand    = flows.load_kw (served) + shed_kw + unserved_kw
 *   critical  = the first round(N * critical_load_frac) icons
 *   shed only ever touches non-critical load (plant.py), so shed icons are
 *   non-critical; critical icons go dark only when served < critical demand,
 *   which is exactly the STL "critical" condition. */
function renderHouses(flows) {
  const root = $('houses');
  const n = +root.dataset.count || 0, nCrit = +root.dataset.critical || 0;
  if (!n) return;
  const frac = state.config.site.critical_load_frac;
  const demand = flows.load_kw + flows.shed_kw + flows.unserved_kw;
  const share = (kw) => (demand > 1e-6 ? kw / demand : 0);
  const critDark = clamp(Math.round(n * share(Math.max(0, frac * demand - flows.load_kw))), 0, nCrit);
  const nonCrit = n - nCrit;
  const shed = clamp(Math.round(n * share(flows.shed_kw)), 0, nonCrit);
  const litNonCrit = clamp(Math.round(n * share(Math.max(0, flows.load_kw - frac * demand))), 0, nonCrit - shed);
  for (let i = 0; i < n; i++) {
    let cls;
    if (i < nCrit) cls = i < nCrit - critDark ? 'lit' : 'out';
    else {
      const j = i - nCrit;
      cls = j < litNonCrit ? 'lit' : j < litNonCrit + shed ? 'shed' : 'out';
    }
    $(`house-${i}`).setAttribute('class', `house ${cls}`);
  }
}

/* Sky: two inputs only.
 *   brightness b from P_clear(t) / PV nameplate  (0 at night, whatever the clock says)
 *   grey       from exogenous.cloud_effective      (dataset cloud + injected overcast) */
const SKY = {
  night:    ['#060b1c', '#142046'],
  clear:    ['#2f7fd6', '#a7d6f6'],
  overcast: ['#6c7682', '#aeb5bd'],
};
const hex = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16));
const mix = (a, b, t) => {
  const [x, y] = [hex(a), hex(b)];
  return '#' + x.map((v, k) => Math.round(v + (y[k] - v) * t).toString(16).padStart(2, '0')).join('');
};

function renderSky(x, hourOfDay) {
  const pvKw = state.config?.site?.pv_kw || 1;
  const b = x.clearsky_kw > 0 ? clamp(Math.sqrt(x.clearsky_kw / (0.5 * pvKw)), 0, 1) : 0;
  const c = clamp(x.cloud_effective ?? x.cloud, 0, 1);
  for (const [k, id] of [[0, 'sky-top'], [1, 'sky-bottom']]) {
    const day = mix(SKY.clear[k], SKY.overcast[k], c);
    $(id).setAttribute('stop-color', mix(SKY.night[k], day, b));
  }
  $('ground').setAttribute('fill', mix('#0b1018', '#1f2a24', b * (1 - 0.5 * c)));

  const path = x.sun_path_deg || [];
  $('sun-arc').setAttribute('d', path.map((deg, k) => `${k ? 'L' : 'M'} ${sunX(k * 24 / (path.length - 1))} ${sunY(deg)}`).join(' '));
  const sun = $('sun'), el = x.sun_elevation_deg;
  sun.setAttribute('cx', sunX(hourOfDay));
  sun.setAttribute('cy', sunY(Math.max(el, 0)));
  sun.style.opacity = el > 0 ? 1 - 0.75 * c : 0;
  $('sky-readout').textContent =
    `sun ${el.toFixed(1)}°  ·  P_clear ${x.clearsky_kw.toFixed(0)} kW  ·  cloud ${(c * 100).toFixed(0)}%`;
}

function renderScene(stack, payload) {
  const f = stack.flows;
  const values = { pv: f.pv_kw, wind: f.wind_kw, battery: f.battery_kw, diesel: f.diesel_kw };
  for (const key of Object.keys(SOURCES)) {
    const kw = values[key];
    const link = anim.links[key];
    link.kw = kw;                                           // signed: battery < 0 = charging
    link.path.setAttribute('stroke-width', 1.2 + 10 * Math.min(Math.abs(kw), KW_FULL) / KW_FULL);
    link.path.style.opacity = Math.abs(kw) > 0.5 ? 0.95 : 0;
    $(`label-${key}`).textContent = Math.abs(kw) > 0.5 ? `${Math.abs(kw).toFixed(0)} kW` : '';
  }

  $('val-pv').textContent = `${f.pv_kw.toFixed(0)} of ${f.pv_available_kw.toFixed(0)} kW`;
  $('val-wind').textContent = `${f.wind_kw.toFixed(0)} of ${f.wind_available_kw.toFixed(0)} kW`;
  $('val-battery').textContent = f.battery_kw > 0.5 ? `${(f.soc_frac * 100).toFixed(0)}% · ${f.battery_kw.toFixed(0)} kW out`
    : f.battery_kw < -0.5 ? `${(f.soc_frac * 100).toFixed(0)}% · ${(-f.battery_kw).toFixed(0)} kW in`
    : `${(f.soc_frac * 100).toFixed(0)}% · idle`;
  $('battery-fill').setAttribute('height', 22 * f.soc_frac);
  $('battery-fill').setAttribute('y', +$('box-battery').getAttribute('y') + SRC_H / 2 + 11 - 22 * f.soc_frac);

  // LED from flows.diesel_kw (running) and action.diesel_on (commanded).  Commanded
  // but producing nothing has three real causes, kept apart so the lamp never lies:
  // empty tank (flows.fuel_litres_left), an active diesel_failure event, or start delay.
  const running = f.diesel_kw > 0, commanded = !running && stack.action?.diesel_on;
  const noFuel = commanded && f.fuel_litres_left <= 0.05;
  const failed = commanded && !noFuel && payload.events.some((e) => e.name === 'diesel_failure');
  const lamp = running ? 'on' : noFuel || failed ? 'blocked' : commanded ? 'starting' : 'off';
  $('led-diesel').setAttribute('class', `led-svg ${lamp}`);
  $('val-diesel').textContent = running ? `running · ${f.diesel_kw.toFixed(0)} kW`
    : noFuel ? 'commanded · tank empty' : failed ? 'commanded · unavailable'
    : commanded ? 'starting…' : 'off';
  $('box-diesel').classList.toggle('off', lamp === 'off');

  const demand = f.load_kw + f.shed_kw + f.unserved_kw;
  $('val-load').textContent = `served ${f.load_kw.toFixed(0)} of ${demand.toFixed(0)} kW`
    + (f.shed_kw > 0.1 ? ` · shed ${f.shed_kw.toFixed(0)}` : '')
    + (f.unserved_kw > 0.1 ? ` · unserved ${f.unserved_kw.toFixed(0)}` : '');
  $('box-load').classList.toggle('alarm', f.unserved_kw > 0.1);

  anim.rotor.rpm = 40 * Math.min(f.wind_available_kw / (state.config?.site?.wind_kw || 100), 1.2);
  renderHouses(f);
  renderSky(payload.exogenous, payload.hour % 24);
}

function animate(now) {                   // dash offset advances at a speed proportional to |kW|
  const dt = anim.last == null ? 0 : Math.min((now - anim.last) / 1000, 0.1);
  anim.last = now;
  for (const link of Object.values(anim.links)) {
    if (Math.abs(link.kw) <= 0.5) continue;
    link.offset -= Math.sign(link.kw) * Math.abs(link.kw) * PX_PER_S_PER_KW * dt;
    link.path.style.strokeDashoffset = link.offset.toFixed(1);
  }
  anim.rotor.angle = (anim.rotor.angle + anim.rotor.rpm * 6 * dt) % 360;
  const rotor = $('rotor');
  if (rotor) rotor.setAttribute('transform', rotor.getAttribute('transform').replace(/ rotate\([^)]*\)|$/, ` rotate(${anim.rotor.angle.toFixed(1)})`));
  requestAnimationFrame(animate);
}

/* ======================================================== fuel + meters */

function renderFuel(stacks) {                       // flows.fuel_litres_left, both stacks
  const tank = state.config?.diesel?.tank_litres || 400;
  const dt = state.config?.sim?.dt_hours || 1;
  for (const key of ['baseline', 'cps']) {
    const s = stacks[key];
    if (!s) continue;
    const left = s.flows.fuel_litres_left, frac = left / tank;
    const fill = $(`fuel-fill-${key}`);
    fill.style.width = `${frac * 100}%`;
    fill.classList.toggle('low', frac < 0.2);
    $(`fuel-num-${key}`).textContent = left <= 0.05 ? 'EMPTY' : `${left.toFixed(0)} L`;
    $(`fuel-num-${key}`).classList.toggle('empty', left <= 0.05);
    $(`fuel-rate-${key}`).textContent = s.flows.fuel_l > 0
      ? `of ${tank.toFixed(0)} · burning ${(s.flows.fuel_l / dt).toFixed(1)} L/h`
      : `of ${tank.toFixed(0)} · genset off`;
  }
}

function renderBattery(stack) {
  const cap = state.config?.battery?.capacity_kwh || 400;
  const f = stack.flows;
  $('soc-fill').style.width = `${f.soc_frac * 100}%`;
  $('soc-fill').style.background = f.soc_frac < 0.2 ? css('--bad') : css('--battery');
  $('soc-text').textContent = `${f.soc_kwh.toFixed(0)} / ${cap.toFixed(0)} kWh`;
  $('reserve-mark').style.left = `${Math.min(100, (stack.safety.required_kwh / cap) * 100)}%`;
}

/* ============================================================== panels */

const KPI_ROWS = [
  { key: 'unserved_kwh', label: 'unserved energy', unit: 'kWh', lower: true },
  { key: 'shed_kwh', label: 'shed (controlled)', unit: 'kWh', lower: true },
  { key: 'fuel_left_l', label: 'fuel left', unit: 'L', lower: false },
  { key: 'diesel_hours', label: 'genset runtime', unit: 'h', lower: true },
  { key: 'min_soc_frac', label: 'lowest SOC', unit: '', lower: false, pct: true },
  { key: 'interventions', label: 'safety actions', unit: '', neutral: true },
  { key: 'alarm_steps', label: 'detector alarms', unit: 'h', neutral: true },
];

function renderKpis(stacks) {
  const [a, b] = [stacks.baseline, stacks.cps];
  $('name-a').textContent = a.label;
  $('name-b').textContent = b.label;
  $('kpi-body').innerHTML = KPI_ROWS.map((row) => {
    const va = a.kpis[row.key], vb = b.kpis[row.key];
    const show = (v) => (row.pct ? `${(v * 100).toFixed(0)}%` : `${v.toFixed(0)}${row.unit ? ' ' + row.unit : ''}`);
    let cls = ['', ''];
    if (!row.neutral && Math.abs(va - vb) > 1e-6) {
      const bBetter = row.lower ? vb < va : vb > va;
      cls = bBetter ? ['', 'win'] : ['win', ''];
    }
    return `<tr><td>${row.label}</td><td class="${cls[0]}">${show(va)}</td><td class="${cls[1]}">${show(vb)}</td></tr>`;
  }).join('');

  const saved = a.kpis.unserved_kwh - b.kpis.unserved_kwh;
  $('kpi-hint').textContent = saved > 1
    ? `The CPS stack has avoided ${saved.toFixed(0)} kWh of uncontrolled outage so far.`
    : 'Both stacks are coping; inject a disturbance to separate them.';
}

function renderSafety(stack) {
  const s = stack.safety;
  $('safety-margin').textContent = `${s.margin_kwh.toFixed(0)} kWh`;
  $('safety-margin').className = s.margin_kwh < 0 ? 'alert' : '';
  $('safety-required').textContent = `${s.required_kwh.toFixed(0)} kWh`;
  $('safety-reason').textContent = s.reason || 'no intervention';
  $('safety-count').textContent = stack.kpis.interventions;

  const e = stack.estimate;
  $('est-soc').textContent = `${e.soc_kwh.toFixed(0)} kWh`;
  $('est-true').textContent = `${e.true_soc_kwh.toFixed(0)} kWh`;
  $('est-true').className = Math.abs(e.soc_kwh - e.true_soc_kwh) > 15 ? 'alert' : '';
  $('est-verdict').textContent = e.alarm ? e.reason : 'consistent';
  $('est-verdict').className = `wrap${e.alarm ? ' alert' : ''}`;

  const chip = $('chip-mode');
  chip.textContent = stack.mode;
  chip.className = 'chip' + ({ normal: '', protected: ' warn', guarded: ' bad', degraded: ' warn' }[stack.mode] || '');
  $('chip-method').textContent = `${stack.forecast.method} · ${stack.label}`;
}

function renderStl(stack) {
  $('stl-list').innerHTML = Object.entries(stack.stl).map(([name, spec]) => {
    const led = spec.satisfied ? (spec.robustness === null ? 'pending' : '') : 'bad';
    const robustness = spec.robustness === null ? 'n/a' : spec.robustness.toFixed(2);
    return `<li>
      <span class="led ${led}"></span>
      <span class="formula">${name}<small>${spec.formula}</small></span>
      <span class="rob">${robustness}${spec.violations ? ` &middot; ${spec.violations} viol.` : ''}</span>
    </li>`;
  }).join('');
}

/* ============================================================== charts */

const timeTicks = (rows) => rows.flatMap((r, i) => (r.hour % 12 === 0
  ? [{ i, label: `${String(r.hour % 24).padStart(2, '0')}:00` }] : []));
const renewableRealised = (s) => s.flows.pv_available_kw + s.flows.wind_available_kw;
const demandRealised = (s) => s.flows.load_kw + s.flows.shed_kw + s.flows.unserved_kw;

/* Fan: x = -FAN_PAST .. +H-1 hours around now (index FAN_PAST = horizon step 0).
 *   band/median   forecast.renewable p10/p50/p90 issued this step (selected stack)
 *   realised      flows.pv_available_kw + wind_available_kw of past steps
 *   ghost band    the p10-p90 issued FAN_PAST steps ago, so the realised line
 *                 can be read against a forecast that has had time to verify
 *   load          forecast.load p50 (future), realised demand (past) */
function renderFan() {
  const last = state.latest, rows = state.history, view = state.view;
  if (!last) return;
  const fc = last.stacks[view].forecast;
  const H = fc.renewable.p50.length, n = FAN_PAST + H;
  const empty = () => Array(n).fill(null);
  const future = (arr) => { const out = empty(); arr.forEach((v, k) => { out[FAN_PAST + k] = v; }); return out; };

  const real = empty(), realLoad = empty();
  for (let j = 0; j <= FAN_PAST; j++) {
    const row = rows[rows.length - 1 - FAN_PAST + j];
    if (row) { real[j] = renewableRealised(row[view]); realLoad[j] = demandRealised(row[view]); }
  }
  const ghostRow = rows[rows.length - 1 - FAN_PAST];
  const ghostLo = empty(), ghostHi = empty();
  if (ghostRow) {
    const g = ghostRow[view].forecast.renewable;
    g.p10.forEach((v, k) => { if (k < n) { ghostLo[k] = v; ghostHi[k] = g.p90[k]; } });
  }

  const all = [...fc.renewable.p90, ...fc.load.p50, ...real, ...realLoad, ...ghostHi].filter((v) => v != null);
  $('fan-meta').textContent = `· ${fc.n ?? '?'} samples · ${fc.method} · ${view === 'cps' ? 'CPS stack' : 'rule-based'}`;
  drawChart($('chart-fan'), {
    n,
    left: { min: 0, max: Math.max(20, ...all) * 1.05, fmt: (v) => `${v.toFixed(0)}kW` },
    ticks: Array.from({ length: n }, (_, i) => i).filter((i) => (i - FAN_PAST) % 6 === 0)
      .map((i) => ({ i, label: i === FAN_PAST ? 'now' : `${i - FAN_PAST > 0 ? '+' : ''}${i - FAN_PAST}h` })),
    series: [
      { type: 'band', lower: ghostLo, upper: ghostHi, color: css('--muted'), alpha: 0.13 },
      { type: 'band', lower: future(fc.renewable.p10), upper: future(fc.renewable.p90), color: css('--wind'), alpha: 0.28 },
      { type: 'line', data: future(fc.renewable.p50), color: css('--wind'), width: 1.8 },
      { type: 'line', data: future(fc.load.p50), color: css('--load'), width: 1.2, dash: [5, 4] },
      { type: 'line', data: realLoad, color: css('--load'), width: 1.2, dash: [2, 3] },
      { type: 'line', data: real, color: css('--text'), width: 2.2 },
      { type: 'vline', i: FAN_PAST, color: css('--muted'), dash: [3, 3] },
    ],
  });
}

function renderCharts() {
  const rows = state.history;
  if (!rows.length) return;
  const cap = state.config?.battery?.capacity_kwh || 400;
  const pick = (fn) => rows.map(fn);
  const ticks = timeTicks(rows);

  // --- SOC & lost load (history, both stacks)
  const maxLoss = Math.max(10, ...rows.map((r) => Math.max(r.cps.flows.unserved_kw + r.cps.flows.shed_kw, r.baseline.flows.unserved_kw)));
  drawChart($('chart-soc'), {
    n: rows.length,
    left: { min: 0, max: 1, fmt: (v) => `${(v * 100).toFixed(0)}%` },
    right: { min: 0, max: maxLoss, fmt: (v) => `${v.toFixed(0)}kW` },
    ticks,
    series: [
      { type: 'bars', data: pick((r) => r.cps.flows.shed_kw), color: 'rgba(245,158,11,.55)', axis: 'right' },
      { type: 'bars', data: pick((r) => r.baseline.flows.unserved_kw), color: 'rgba(148,163,184,.5)', axis: 'right' },
      { type: 'bars', data: pick((r) => r.cps.flows.unserved_kw), color: css('--bad'), axis: 'right' },
      { type: 'line', data: pick((r) => r.baseline.flows.soc_frac), color: css('--a'), dash: [4, 4] },
      { type: 'line', data: pick((r) => r.cps.flows.soc_frac), color: css('--b'), width: 2.2 },
    ],
  });

  // --- h = E_hat - E_backup  (safety.margin_kwh)
  const hC = pick((r) => r.cps.safety.margin_kwh), hB = pick((r) => r.baseline.safety.margin_kwh);
  const hLo = Math.min(-20, ...hC, ...hB), hHi = Math.max(20, ...hC, ...hB);
  drawChart($('chart-h'), {
    n: rows.length,
    left: { min: hLo * 1.05, max: hHi * 1.05, fmt: (v) => `${v.toFixed(0)}` },
    ticks,
    series: [
      { type: 'shade', mask: hC.map((v) => v < 0), color: css('--bad'), alpha: 0.16 },
      { type: 'hline', value: 0, color: css('--bad'), dash: [4, 3], label: 'h = 0' },
      { type: 'line', data: hB, color: css('--a'), dash: [4, 4], width: 1.4 },
      { type: 'line', data: hC, color: css('--b'), width: 2 },
      { type: 'dots', data: rows.map((r, i) => (r.cps.safety.intervened ? hC[i] : null)), color: css('--warn') },
    ],
  });

  // --- CUSUM statistic vs threshold  (estimate.cusum, detector.cusum_threshold)
  const thr = state.config?.detector?.cusum_threshold || 25;
  const cC = pick((r) => r.cps.estimate.cusum), cB = pick((r) => r.baseline.estimate.cusum);
  drawChart($('chart-cusum'), {
    n: rows.length,
    left: { min: 0, max: Math.max(thr * 1.4, ...cC, ...cB), fmt: (v) => `${v.toFixed(0)}` },
    ticks,
    series: [
      { type: 'shade', mask: pick((r) => r.cps.estimate.alarm), color: css('--warn'), alpha: 0.18 },
      { type: 'hline', value: thr, color: css('--bad'), dash: [5, 4], label: `threshold ${thr}` },
      { type: 'line', data: cB, color: css('--a'), dash: [4, 4], width: 1.4 },
      { type: 'line', data: cC, color: css('--b'), width: 2 },
    ],
  });

  renderFan();

  // --- MPC plan (selected stack): planned SOC and backup floor over the horizon
  const last = state.latest, s = last?.stacks[state.view];
  if (!s) return;
  const plan = s.plan, fc = s.forecast;
  const hasPlan = plan && plan.status === 'ok' && plan.soc_kwh;
  $('plan-meta').textContent = hasPlan ? '' : plan?.status === 'infeasible'
    ? '· MILP infeasible, fallback rule acted' : '· no plan (rule-based controller)';
  const horizon = Math.max(fc.backup_kwh.length, hasPlan ? plan.soc_kwh.length : 0);
  drawChart($('chart-plan'), {
    n: horizon,
    left: { min: 0, max: cap, fmt: (v) => `${v.toFixed(0)}kWh` },
    ticks: Array.from({ length: horizon }, (_, i) => i).filter((i) => i % 6 === 0).map((i) => ({ i, label: `+${i}h` })),
    series: [
      { type: 'line', data: fc.backup_kwh, color: css('--battery'), width: 1.6, dash: [2, 3] },
      ...(hasPlan ? [{ type: 'line', data: plan.soc_kwh, color: css('--b'), width: 2 }] : []),
    ],
  });
}

/* ============================================================ controls */

function post(url, body) {
  return fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
}

const SPEEDS = [0.1, 0.4, 1.0, 2.0, 4.0];

function wireControls() {
  $('btn-play').onclick = () => post('/api/command', { action: state.playing ? 'pause' : 'play' });
  $('btn-step').onclick = () => post('/api/command', { action: 'step' });
  $('btn-reset').onclick = () => { state.history = []; post('/api/command', { action: 'reset' }); };
  $('speed').oninput = (e) => {
    const seconds = SPEEDS[+e.target.value];
    $('speed-label').textContent = `${seconds.toFixed(1)} s/h`;
    post('/api/command', { action: 'speed', seconds_per_step: seconds });
  };
  $('btn-clear').onclick = () => post('/api/events/clear');

  const reconfigure = () => post('/api/command', {
    action: 'configure',
    forecaster: $('cfg-forecaster').value,
    controller: $('cfg-controller').value,
    safety_filter: $('cfg-safety').checked,
  }).then(() => { state.history = []; });
  $('cfg-forecaster').onchange = reconfigure;
  $('cfg-controller').onchange = reconfigure;
  $('cfg-safety').onchange = reconfigure;

  for (const button of $('view-toggle').querySelectorAll('button')) {
    button.onclick = () => {
      state.view = button.dataset.view;
      $('view-toggle').querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === button));
      if (state.latest) renderView(state.latest);
      renderCharts();
    };
  }
}

function renderControlState(payload) {
  state.playing = payload.playing;
  state.config = payload.config;
  $('btn-play').textContent = payload.playing ? 'Pause' : 'Run';
  $('btn-play').classList.toggle('on', payload.playing);

  const site = payload.config.site;
  if (+$('houses').dataset.count !== site.households) buildHouses(site.households, site.critical_load_frac);

  if (!$('events-physical').childElementCount) {
    for (const event of payload.events) {
      const button = document.createElement('button');
      button.textContent = event.label;
      button.className = event.family;
      button.title = `${event.name}  (${JSON.stringify(event.defaults)})`;
      button.onclick = () => post('/api/event', { name: event.name });
      $(event.family === 'physical' ? 'events-physical' : 'events-cyber').appendChild(button);
    }
    const fill = (select, names, chosen) => {
      select.innerHTML = names.map((n) => `<option ${n === chosen ? 'selected' : ''}>${n}</option>`).join('');
    };
    fill($('cfg-forecaster'), payload.forecasters, payload.config.control.forecaster);
    fill($('cfg-controller'), payload.controllers, payload.config.control.controller);
    $('cfg-safety').checked = payload.config.control.safety_filter;
  }
}

function renderActiveEvents(events) {
  $('active-events').innerHTML = events.length
    ? events.map((e) => `<span class="tag ${e.family}">${e.label} &middot; ${e.remaining}h left</span>`).join('')
    : '<span class="rob">no active disturbance</span>';
}

/* =============================================================== stream */

function renderView(payload) {            // everything that follows the scene toggle
  const s = payload.stacks[state.view];
  renderScene(s, payload);
  renderBattery(s);
  renderSafety(s);
  renderStl(s);
}

function onTelemetry(payload) {
  if (!state.config) return;              // the state message (config) always arrives first
  state.latest = payload;
  state.history.push({ hour: payload.hour, baseline: payload.stacks.baseline, cps: payload.stacks.cps });
  if (state.history.length > HISTORY) state.history.shift();

  $('clock').textContent = payload.clock;
  const x = payload.exogenous;
  $('weather').textContent = `cloud ${(x.cloud_effective * 100).toFixed(0)}% · ${x.temp_c.toFixed(1)}°C · clear-sky ${x.clearsky_kw.toFixed(0)} kW`;

  renderView(payload);
  renderFuel(payload.stacks);
  renderKpis(payload.stacks);
  renderActiveEvents(payload.events);
  renderCharts();
}

function connect() {
  const source = new EventSource('/api/stream');
  source.onopen = () => $('link-dot').classList.add('live');
  source.onerror = () => $('link-dot').classList.remove('live');
  source.onmessage = (message) => {
    const { type, payload } = JSON.parse(message.data);
    if (type === 'telemetry') onTelemetry(payload);
    else if (type === 'state') renderControlState(payload);
  };
}

buildScene();
wireControls();
connect();
requestAnimationFrame(animate);
window.addEventListener('resize', renderCharts);
