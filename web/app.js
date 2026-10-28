/* Digital-twin console.
 *
 * One EventSource carries telemetry in; every POST goes to /api/command or
 * /api/event.  No framework and no build step: the page is small enough that
 * direct DOM updates stay readable, and a course project should be clonable
 * and runnable without a toolchain.
 */

const HISTORY = 120;                      // steps kept for the time charts
const state = { config: null, history: [], latest: null, playing: false };
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (id) => document.getElementById(id);

/* ====================================================== minimal charting */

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
    if (s.type === 'band') {
      ctx.fillStyle = s.color; ctx.globalAlpha = s.alpha ?? 0.18;
      ctx.beginPath();
      s.upper.forEach((v, i) => (i ? ctx.lineTo(sx(i), y(v)) : ctx.moveTo(sx(i), y(v))));
      for (let i = s.lower.length - 1; i >= 0; i--) ctx.lineTo(sx(i), y(s.lower[i]));
      ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
    } else if (s.type === 'bars') {
      ctx.fillStyle = s.color;
      const w = Math.max(1.5, box.w / n - 1);
      s.data.forEach((v, i) => {
        if (!v) return;
        const top = y(v), base = y(0);
        ctx.fillRect(sx(i) - w / 2, Math.min(top, base), w, Math.max(Math.abs(base - top), 1.2));
      });
    } else {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.8;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      let started = false;
      s.data.forEach((v, i) => {
        if (v == null || Number.isNaN(v)) { started = false; return; }
        started ? ctx.lineTo(sx(i), y(v)) : ctx.moveTo(sx(i), y(v));
        started = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
}

/* ================================================== power-flow diagram */

const NODES = {
  pv:      { x: 30,  y: 26,  label: 'PV',      colour: '--pv' },
  wind:    { x: 30,  y: 118, label: 'Wind',    colour: '--wind' },
  diesel:  { x: 30,  y: 210, label: 'Genset',  colour: '--diesel' },
  bus:     { x: 330, y: 112, label: 'AC bus',  colour: '--load', w: 100, h: 76 },
  load:    { x: 610, y: 56,  label: 'Load',    colour: '--load' },
  battery: { x: 610, y: 190, label: 'Battery', colour: '--battery' },
};
const NODE_W = 118, NODE_H = 52;

// from, to, and which side of each box the link leaves
const LINKS = [
  { key: 'pv',      from: 'pv',      to: 'bus',     colour: '--pv' },
  { key: 'wind',    from: 'wind',    to: 'bus',     colour: '--wind' },
  { key: 'diesel',  from: 'diesel',  to: 'bus',     colour: '--diesel' },
  { key: 'load',    from: 'bus',     to: 'load',    colour: '--load' },
  { key: 'battery', from: 'bus',     to: 'battery', colour: '--battery' },
];

function anchor(node, side) {
  const w = node.w || NODE_W, h = node.h || NODE_H;
  if (side === 'right') return [node.x + w, node.y + h / 2];
  if (side === 'left') return [node.x, node.y + h / 2];
  return [node.x + w / 2, node.y + h / 2];
}

function buildDiagram() {
  const links = $('links'), nodes = $('nodes');
  links.innerHTML = ''; nodes.innerHTML = '';

  for (const link of LINKS) {
    const a = anchor(NODES[link.from], 'right');
    const b = anchor(NODES[link.to], 'left');
    const mid = (a[0] + b[0]) / 2;
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', `M ${a[0]} ${a[1]} C ${mid} ${a[1]}, ${mid} ${b[1]}, ${b[0]} ${b[1]}`);
    path.setAttribute('class', 'flow-line');
    path.setAttribute('stroke', css(link.colour));
    path.id = `link-${link.key}`;
    links.appendChild(path);

    const text = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    text.setAttribute('x', mid); text.setAttribute('y', (a[1] + b[1]) / 2 - 7);
    text.setAttribute('text-anchor', 'middle');
    text.setAttribute('class', 'unit');
    text.id = `label-${link.key}`;
    links.appendChild(text);
  }

  for (const [key, node] of Object.entries(NODES)) {
    const w = node.w || NODE_W, h = node.h || NODE_H;
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.innerHTML = `
      <rect class="node-box" id="box-${key}" x="${node.x}" y="${node.y}" width="${w}" height="${h}" rx="9"></rect>
      <text x="${node.x + w / 2}" y="${node.y + h / 2 - 4}" text-anchor="middle">${node.label}</text>
      <text x="${node.x + w / 2}" y="${node.y + h / 2 + 13}" text-anchor="middle" class="unit" id="val-${key}">0 kW</text>`;
    nodes.appendChild(g);
  }
}

function updateDiagram(stack) {
  const f = stack.flows;
  const values = {
    pv: f.pv_kw, wind: f.wind_kw, diesel: f.diesel_kw,
    load: f.load_kw, battery: f.battery_kw,
  };
  const scale = (kw) => 1.5 + 9 * Math.sqrt(Math.min(Math.abs(kw), 160) / 160);

  for (const link of LINKS) {
    const kw = values[link.key];
    const path = $(`link-${link.key}`);
    path.setAttribute('stroke-width', scale(kw));
    path.setAttribute('class', `flow-line${Math.abs(kw) > 0.5 ? ' animated' : ''}${kw < -0.5 ? ' reverse' : ''}`);
    path.style.opacity = Math.abs(kw) > 0.5 ? 0.95 : 0.25;
    $(`label-${link.key}`).textContent = `${Math.abs(kw).toFixed(0)} kW`;
  }

  $('val-pv').textContent = `${f.pv_kw.toFixed(0)} / ${f.pv_available_kw.toFixed(0)} kW`;
  $('val-wind').textContent = `${f.wind_kw.toFixed(0)} / ${f.wind_available_kw.toFixed(0)} kW`;
  $('val-diesel').textContent = f.diesel_kw > 0 ? `${f.diesel_kw.toFixed(0)} kW` : 'off';
  $('val-battery').textContent = `${(f.soc_frac * 100).toFixed(0)} %`;
  $('val-load').textContent = f.unserved_kw > 0.1
    ? `${f.load_kw.toFixed(0)} kW  (-${f.unserved_kw.toFixed(0)})`
    : `${f.load_kw.toFixed(0)} kW`;

  $('box-diesel').classList.toggle('off', f.diesel_kw <= 0);
  $('box-load').setAttribute('stroke', f.unserved_kw > 0.1 ? css('--bad') : css('--line'));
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
    const show = (v) => (row.pct ? `${(v * 100).toFixed(0)}%` : `${v.toFixed(row.unit === 'kWh' || row.unit === 'L' ? 0 : 0)}${row.unit ? ' ' + row.unit : ''}`);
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
  const gap = Math.abs(e.soc_kwh - e.true_soc_kwh);
  $('est-true').className = gap > 15 ? 'alert' : '';
  const threshold = state.config?.detector?.cusum_threshold || 25;
  $('cusum-fill').style.width = `${Math.min(100, (e.cusum / threshold) * 100)}%`;
  $('est-verdict').textContent = e.alarm ? e.reason : 'consistent';
  $('est-verdict').className = `wrap${e.alarm ? ' alert' : ''}`;

  const chip = $('chip-mode');
  chip.textContent = stack.mode;
  chip.className = 'chip' + ({ normal: '', protected: ' warn', guarded: ' bad', degraded: ' warn' }[stack.mode] || '');
  $('chip-method').textContent = `${stack.forecast.method} + ${state.config?.control?.controller || 'mpc'}`;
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

function renderMeters(stack) {
  const cap = state.config?.battery?.capacity_kwh || 400;
  const tank = state.config?.diesel?.tank_litres || 400;
  const f = stack.flows;
  $('soc-fill').style.width = `${f.soc_frac * 100}%`;
  $('soc-fill').style.background = f.soc_frac < 0.2 ? css('--bad') : css('--battery');
  $('soc-text').textContent = `${f.soc_kwh.toFixed(0)} / ${cap.toFixed(0)} kWh`;
  $('reserve-mark').style.left = `${Math.min(100, (stack.safety.required_kwh / cap) * 100)}%`;
  $('fuel-fill').style.width = `${(f.fuel_litres_left / tank) * 100}%`;
  $('fuel-text').textContent = `${f.fuel_litres_left.toFixed(0)} / ${tank.toFixed(0)} L`;
}

/* ============================================================== charts */

function renderCharts() {
  const rows = state.history;
  if (!rows.length) return;
  const cap = state.config?.battery?.capacity_kwh || 400;
  const pick = (fn) => rows.map(fn);
  const maxLoss = Math.max(10, ...rows.map((r) => Math.max(r.cps.flows.unserved_kw + r.cps.flows.shed_kw, r.baseline.flows.unserved_kw)));

  const ticks = [];
  rows.forEach((r, i) => {
    if (r.hour % 12 === 0) ticks.push({ i, label: `${String(r.hour % 24).padStart(2, '0')}:00` });
  });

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

  const last = state.latest;
  if (!last) return;
  const fc = last.stacks.cps.forecast;
  const plan = last.stacks.cps.plan;
  const horizon = fc.renewable.p50.length;
  const maxPower = Math.max(20, ...fc.renewable.p90, ...fc.load.p90);

  drawChart($('chart-forecast'), {
    n: horizon,
    left: { min: 0, max: maxPower, fmt: (v) => `${v.toFixed(0)}kW` },
    right: { min: 0, max: cap, fmt: (v) => `${v.toFixed(0)}` },
    ticks: Array.from({ length: horizon }, (_, i) => i).filter((i) => i % 6 === 0)
      .map((i) => ({ i, label: `+${i}h` })),
    series: [
      { type: 'band', lower: fc.renewable.p10, upper: fc.renewable.p90, color: css('--wind'), alpha: 0.22 },
      { type: 'line', data: fc.renewable.p50, color: css('--wind'), width: 1.8 },
      { type: 'line', data: fc.load.p50, color: css('--load'), width: 1.4, dash: [5, 4] },
      { type: 'line', data: fc.backup_kwh, color: css('--battery'), width: 1.6, axis: 'right', dash: [2, 3] },
      ...(plan && plan.soc_kwh ? [{ type: 'line', data: plan.soc_kwh, color: css('--b'), width: 2, axis: 'right' }] : []),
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
}

function renderControlState(payload) {
  state.playing = payload.playing;
  state.config = payload.config;
  $('btn-play').textContent = payload.playing ? 'Pause' : 'Run';
  $('btn-play').classList.toggle('on', payload.playing);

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

function onTelemetry(payload) {
  state.latest = payload;
  state.history.push({ hour: payload.hour, baseline: payload.stacks.baseline, cps: payload.stacks.cps });
  if (state.history.length > HISTORY) state.history.shift();

  $('clock').textContent = payload.clock;
  const x = payload.exogenous;
  $('weather').textContent = `cloud ${(x.cloud * 100).toFixed(0)}% · ${x.temp_c.toFixed(1)}°C · clear-sky ${x.clearsky_kw.toFixed(0)} kW`;

  const cps = payload.stacks.cps;
  updateDiagram(cps);
  renderMeters(cps);
  renderSafety(cps);
  renderStl(cps);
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

buildDiagram();
wireControls();
connect();
window.addEventListener('resize', renderCharts);
