const METHODS = [
  ['rule', 'Rule-based'],
  ['mpc_copula', 'MPC + Copula'],
  ['mpc_copula_safety', 'MPC + Copula + Safety'],
  ['mpc_diffusion', 'MPC + Diffusion'],
  ['mpc_diffusion_safety', 'MPC + Diffusion + Safety'],
];
const COLORS = { pv: '#ffbd66', wind: '#62b4ff', battery: '#ba9bff', diesel: '#ff8d68', load: '#edf3fc', green: '#53d6a2', red: '#ff6e78', muted: '#8ea0b8', grid: '#26364b' };
const canvas = document.getElementById('frame');
const ctx = canvas.getContext('2d');
const el = (id) => document.getElementById(id);
const state = { method: 'mpc_diffusion_safety', rows: [], event: {}, index: 0, playing: false, timer: null, busy: false };

function parse(row, key) { try { return JSON.parse(row[key] || '{}'); } catch { return {}; } }
function number(x, digits = 1) { return Number(x || 0).toFixed(digits); }
function setStatus(message, error = false) { el('status').textContent = message; el('status').classList.toggle('error', error); }
function roundedRect(x, y, w, h, r, fill, stroke = null) {
  ctx.beginPath(); ctx.roundRect(x, y, w, h, r); ctx.fillStyle = fill; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}
function text(value, x, y, size = 16, color = '#e9f0fa', weight = 500, align = 'left') {
  ctx.fillStyle = color; ctx.font = `${weight} ${size}px Inter, ui-sans-serif, system-ui, sans-serif`; ctx.textAlign = align; ctx.textBaseline = 'alphabetic'; ctx.fillText(value, x, y);
}
function clamp01(value) { return Math.max(0, Math.min(1, value)); }
function mixRGB(a, b, amount) { return a.map((v, i) => Math.round(v + (b[i] - v) * clamp01(amount))); }
function rgb(color) { return `rgb(${color.join(',')})`; }
function drawSky(row) {
  const day = Number(row.daylight) > 0;
  const elevation = Number(row.solar_elevation_deg || 0);
  const solarLevel = day ? clamp01(Number(row.solar_level || 0)) : 0;
  const nwpCloud = Number(row.met_nwp_cloud_fraction || 0);
  const twilight = clamp01((elevation + 6) / 18);
  const twilightBand = clamp01(1 - Math.abs(elevation - 0.5) / 4.5);
  const cloudCover = day ? (1 - solarLevel) : 0;
  let top = mixRGB([10, 20, 42], [37, 119, 181], twilight);
  let bottom = mixRGB([17, 36, 60], [122, 185, 207], twilight);
  top = mixRGB(top, [103, 119, 135], cloudCover * .72);
  bottom = mixRGB(bottom, [166, 177, 186], cloudCover * .72);
  top = mixRGB(top, [109, 89, 112], twilightBand * .35);
  bottom = mixRGB(bottom, [245, 153, 102], twilightBand * .75);
  roundedRect(42, 14, 1196, 152, 16, '#102138', '#2b4059');
  ctx.save(); ctx.beginPath(); ctx.roundRect(44, 16, 1192, 148, 14); ctx.clip();
  const sky = ctx.createLinearGradient(0, 16, 0, 164); sky.addColorStop(0, rgb(top)); sky.addColorStop(1, rgb(bottom));
  ctx.fillStyle = sky; ctx.fillRect(44, 16, 1192, 148);
  const shade = ctx.createLinearGradient(42, 0, 620, 0); shade.addColorStop(0, 'rgba(4,12,24,.88)'); shade.addColorStop(.72, 'rgba(4,12,24,.48)'); shade.addColorStop(1, 'rgba(4,12,24,0)');
  ctx.fillStyle = shade; ctx.fillRect(42, 14, 600, 152);

  const sunX = 690, sunY = 89 - Math.max(-6, Math.min(elevation, 55)) * .55;
  if (twilight > .02) {
    const halo = ctx.createRadialGradient(sunX, sunY, 5, sunX, sunY, 122);
    halo.addColorStop(0, `rgba(255,224,150,${.78 * Math.max(twilight * solarLevel, twilightBand * .5)})`);
    halo.addColorStop(.32, `rgba(255,210,145,${.36 * Math.max(twilight * solarLevel, twilightBand * .55)})`);
    halo.addColorStop(.72, `rgba(255,190,130,${.14 * twilightBand})`);
    halo.addColorStop(1, 'rgba(255,224,150,0)');
    ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(sunX, sunY, 122, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = Math.max(twilight * clamp01((solarLevel + .12) / .45), twilightBand * .7);
    ctx.fillStyle = '#ffecb1'; ctx.beginPath(); ctx.arc(sunX, sunY, 32, 0, Math.PI * 2); ctx.fill(); ctx.globalAlpha = 1;
  } else {
    ctx.fillStyle = '#e5edff'; ctx.beginPath(); ctx.arc(sunX, sunY, 48, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = rgb(top); ctx.beginPath(); ctx.arc(sunX + 28, sunY - 42, 37, 0, Math.PI * 2); ctx.fill();
    const seed = [...String(row.timestamp_utc)].reduce((s, c) => s + c.charCodeAt(0), 0);
    for (let i = 0; i < 13; i++) {
      const sx = 548 + ((seed * (i + 3) + i * 47) % 300), sy = 20 + ((seed * (i + 5) + i * 19) % 133);
      ctx.globalAlpha = .48 + (i % 3) * .15; ctx.fillStyle = '#eaf2ff'; ctx.beginPath(); ctx.arc(sx, sy, i % 3 ? 1.7 : 2.6, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
  const cloudColor = mixRGB([238, 245, 250], [155, 170, 184], cloudCover);
  const cloudShapes = [[670, 88, 1.05, 1], [780, 122, .9, .82], [887, 91, .78, .92], [988, 125, .62, .74], [1080, 92, .48, .86]];
  cloudShapes.forEach(([cx0, cy, scale, layer], i) => {
    const alpha = clamp01((cloudCover - .12 - i * .12) / .58) * layer;
    if (alpha < .015) return;
    const cx = cx0 + Math.sin(performance.now() / 12000 + i * .7) * 4, r = 48 * scale;
    ctx.globalAlpha = alpha * .82; ctx.fillStyle = rgb(cloudColor); ctx.beginPath();
    ctx.ellipse(cx - .62 * r, cy + .15 * r, .72 * r, .56 * r, 0, 0, Math.PI * 2);
    ctx.ellipse(cx, cy - .22 * r, .67 * r, .72 * r, 0, 0, Math.PI * 2);
    ctx.ellipse(cx + .64 * r, cy + .08 * r, .72 * r, .6 * r, 0, 0, Math.PI * 2);
    ctx.fill(); ctx.globalAlpha = 1;
  });
  ctx.restore();

  const status = !day ? 'NIGHT' : solarLevel < .15 ? 'OVERCAST-LIKE' : solarLevel < .4 ? 'CLOUDY-LIKE' : solarLevel < .75 ? 'PARTLY CLOUDY-LIKE' : 'SUNNY-LIKE';
  text('RYE · MICROGRID CPS', 62, 43, 14, '#75e2cb', 750);
  text(state.label || METHODS.find((m) => m[0] === state.method)[1], 62, 76, 26, '#f1f6ff', 700);
  text('Rye holdout · historical PV / wind / load · simulated plant', 62, 105, 12, '#c1d1e2', 550);

  roundedRect(790, 38, 194, 105, 11, 'rgba(10,21,35,.82)', 'rgba(220,233,246,.24)');
  text(day ? `DAY · EST. ${status}` : 'NIGHT', 804, 61, 10, '#e1edf6', 700);
  text(`Solar availability  ${Math.round(solarLevel * 100)}%`, 804, 84, 12, '#ffe2a7', 700);
  roundedRect(804, 94, 164, 7, 4, '#3d4e62');
  const barGradient = ctx.createLinearGradient(804, 0, 968, 0); barGradient.addColorStop(0, '#6f90b5'); barGradient.addColorStop(1, '#ffcc6f');
  if (solarLevel > 0) roundedRect(804, 94, 164 * solarLevel, 7, 4, barGradient);
  text(`Est. condition · MET cloud ${Math.round(nwpCloud * 100)}% forecast`, 804, 127, 9, '#c4d3e4', 500);

  roundedRect(1000, 38, 238, 105, 11, 'rgba(10,21,35,.84)', 'rgba(220,233,246,.24)');
  const dateText = new Date(row.timestamp_utc).toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  text(`HOUR ${String(state.index + 1).padStart(2, '0')} / ${state.rows.length}`, 1016, 64, 14, COLORS.green, 750);
  text(dateText, 1016, 91, 12, '#d6e0ed', 550);
  roundedRect(1016, 108, 204, 7, 3, '#3b4b60'); roundedRect(1016, 108, 204 * (state.index + 1) / state.rows.length, 7, 3, COLORS.green);
}
function line(x1, y1, x2, y2, color, width = 1, dash = []) {
  ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]);
}
function drawFrame() {
  if (!state.rows.length) return;
  const row = state.rows[state.index], flows = parse(row, 'flows_json');
  const safety = parse(row, 'safety_json'), action = parse(row, 'action_json');
  const demand = Number(row.load_demand_kw || 0), deficit = Number(row.net_deficit_kw || 0);
  const pv = Number(row.pv_available_kw || 0), wind = Number(row.wind_available_kw || 0);
  const soc = Number(flows.soc_frac || 0), fuel = Number(flows.fuel_litres_left || 0);
  const served = Number(flows.load_kw || 0), totalUnserved = Number(flows.unserved_kw || 0), shed = Number(flows.shed_kw || 0);
  const criticalFraction = 0.35; // Config.site.critical_load_frac used by these Rye runs.
  const criticalDemand = demand * criticalFraction, noncriticalDemand = demand - criticalDemand;
  const criticalUnserved = Math.min(Math.max(Number(row.critical_unserved_kw || 0), 0), criticalDemand);
  const noncriticalUnserved = Math.min(Math.max(totalUnserved - criticalUnserved, 0), noncriticalDemand);
  const criticalServed = Math.max(criticalDemand - criticalUnserved, 0);
  const noncriticalServed = Math.max(noncriticalDemand - shed - noncriticalUnserved, 0);
  const cumulativeCritical = state.rows.slice(0, state.index + 1).reduce((sum, r) => sum + Number(r.critical_unserved_kw || 0), 0);
  const hEstimated = Number(row.h_estimate_pre_kwh || 0), hTrue = Number(row.h_true_post_kwh || 0);
  const violation = String(row.cbf_constraint_violation).toLowerCase() === 'true';
  const infeasible = String(row.cbf_infeasible).toLowerCase() === 'true';
  ctx.clearRect(0, 0, 1280, 720);
  const grad = ctx.createLinearGradient(0, 0, 1280, 720); grad.addColorStop(0, '#0d1a29'); grad.addColorStop(1, '#09121e');
  ctx.fillStyle = grad; ctx.fillRect(0, 0, 1280, 720);
  drawSky(row);

  const cards = [
    ['PV AVAILABLE', `${number(pv)} kW`, COLORS.pv], ['WIND AVAILABLE', `${number(wind)} kW`, COLORS.wind],
    ['LOAD DEMAND', `${number(demand)} kW`, '#d9e3f0'], ['NET DEFICIT', `${number(deficit)} kW`, deficit > 0 ? COLORS.red : COLORS.green],
  ];
  cards.forEach((c, i) => {
    const x = 42 + i * 300;
    roundedRect(x, 176, 280, 70, 10, '#111f30', '#22344a');
    text(c[0], x + 16, 190, 11, COLORS.muted, 750); text(c[1], x + 16, 216, 21, c[2], 700);
    if (i === 0) {
      const level = Number(row.solar_level || 0), isDay = Number(row.daylight) > 0;
      const reason = !isDay ? 'Night · No solar generation' : level < .4 ? 'Daylight · Low solar availability' : level < .75 ? 'Daylight · Moderate solar availability' : 'Daylight · High solar availability';
      text(reason, x + 16, 232, 10, '#afc3d8', 550);
    }
  });

  text('POWER FLOW · CRITICAL AND NON-CRITICAL LOADS', 42, 258, 12, COLORS.muted, 750);
  const sources = [
    ['PV', COLORS.pv, Number(flows.pv_kw || 0), 286], ['WIND', COLORS.wind, Number(flows.wind_kw || 0), 324],
    ['BATTERY', COLORS.battery, Number(flows.battery_kw || 0), 362], ['DIESEL', COLORS.diesel, Number(flows.diesel_kw || 0), 400],
  ];
  sources.forEach(([name, color, kw, cy], i) => {
    roundedRect(42, cy - 15, 190, 30, 7, '#142235', '#26394e');
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(58, cy, 5, 0, Math.PI * 2); ctx.fill();
    text(name, 74, cy + 4, 11, '#cad6e5', 700);
    const shown = name === 'BATTERY' && kw < 0 ? `−${number(Math.abs(kw))} kW` : `${number(kw)} kW`;
    text(shown, 218, cy + 4, 11, color, 650, 'right');
    line(232, cy, 420, 335 + i * 2, color, Math.max(1, Math.min(5, Math.abs(kw) / 10)));
    if (Math.abs(kw) > .3) {
      const phase = (performance.now() / 550 + state.index * 2 + i * 3) % 16;
      for (let j = 0; j < 3; j++) {
        const p = ((phase + j * 5.33) % 16) / 16;
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(232 + 188 * p, cy + (335 + i * 2 - cy) * p, 2.4, 0, Math.PI * 2); ctx.fill();
      }
    }
  });
  roundedRect(420, 307, 216, 59, 10, '#17283a', '#31475f');
  text('MICROGRID BUS', 439, 328, 10, COLORS.muted, 750); text(`${number(served)} kW served`, 439, 352, 16, '#edf3fc', 700);
  line(636, 337, 705, 337, '#d4deeb', 4); line(705, 298, 705, 378, '#d4deeb', 3);
  line(705, 298, 752, 298, '#d4deeb', 3); line(705, 378, 752, 378, '#d4deeb', 3);
  const loadCards = [
    ['CRITICAL LOAD', criticalDemand, criticalServed, criticalUnserved, null, 267],
    ['NON-CRITICAL LOAD', noncriticalDemand, noncriticalServed, noncriticalUnserved, shed, 347],
  ];
  loadCards.forEach(([title, loadDemand, loadServed, loadUnserved, loadShed, y]) => {
    roundedRect(752, y, 486, 62, 9, '#17283a', '#31475f');
    text(title, 770, y + 19, 11, COLORS.muted, 750); text(`${number(loadDemand)} kW demand`, 770, y + 45, 13, '#edf3fc', 700);
    text('SERVED', 962, y + 19, 9, COLORS.muted, 750); text(`${number(loadServed)} kW`, 962, y + 45, 13, COLORS.green, 700);
    text('UNSERVED', 1067, y + 19, 9, COLORS.muted, 750); text(`${number(loadUnserved)} kW`, 1067, y + 45, 13, loadUnserved > .01 ? COLORS.red : COLORS.green, 700);
    if (loadShed !== null) { text('SHED', 1172, y + 19, 9, COLORS.muted, 750); text(`${number(loadShed)} kW`, 1172, y + 45, 13, loadShed > .01 ? COLORS.orange : COLORS.green, 700); }
  });
  const eventTags = [];
  if (Boolean(action.diesel_on) && Number(flows.diesel_kw || 0) <= .01) eventTags.push('DIESEL STARTING');
  else if (Number(flows.diesel_kw || 0) > .01 && (state.index === 0 || Number(parse(state.rows[state.index - 1], 'flows_json').diesel_kw || 0) <= .01)) eventTags.push('DIESEL ONLINE');
  if (Boolean(safety.intervened)) eventTags.push('CBF INTERVENTION');
  if (shed > .01) eventTags.push('NON-CRITICAL SHED');
  if (violation) eventTags.push('CONSTRAINT VIOLATION');
  if (infeasible) eventTags.push('CBF INFEASIBLE');
  if (eventTags.length) text(eventTags.join(' · '), 1238, 258, 10, violation || infeasible ? COLORS.red : COLORS.orange, 750, 'right');

  const fuelInitial = Number(row.initial_fuel_l || 400) || 400;
  const meters = [
    ['BATTERY SOC', `${number(soc * 100, 0)}%`, COLORS.battery], ['DIESEL FUEL', `${number(fuel, 0)} L`, fuel > 0 ? COLORS.orange : COLORS.red],
    ['ESTIMATED h PRE', `${hEstimated >= 0 ? '+' : ''}${number(hEstimated)} kWh`, hEstimated >= 0 ? COLORS.green : COLORS.red],
    ['TRUE-STATE h POST', `${hTrue >= 0 ? '+' : ''}${number(hTrue)} kWh`, hTrue >= 0 ? COLORS.green : COLORS.red],
    ['CRITICAL UNSERVED · CUM.', `${number(cumulativeCritical)} kWh`, cumulativeCritical > 0 ? COLORS.red : COLORS.green],
  ];
  meters.forEach(([title, value, color], i) => {
    const x = 42 + i * 240; roundedRect(x, 425, 228, 64, 8, '#111f30', '#22344a');
    text(title, x + 12, 443, 9, COLORS.muted, 750); text(value, x + 12, 469, 17, color, 700);
    if (i === 0 || i === 1) {
      const fraction = i === 0 ? soc : clamp01(fuel / fuelInitial);
      roundedRect(x + 84, 462, 130, 8, 4, '#25374c');
      if (fraction > 0) roundedRect(x + 84, 462, 130 * fraction, 8, 4, color);
    }
  });
  const forecastMethod = String(row.forecast_method || '').toUpperCase();
  const forecastTitle = state.method === 'rule' ? 'PROBABILISTIC FORECAST · NOT AVAILABLE' : `PROBABILISTIC FORECAST · ${forecastMethod || 'MODEL'} · P10–P90 / P50 · NEXT 24 H`;
  text(forecastTitle, 42, 504, 11, COLORS.muted, 750);
  roundedRect(42, 510, 1196, 111, 8, '#111f30', '#22344a');
  if (state.method === 'rule') {
    text('No probabilistic forecasting', 640, 575, 20, '#bccada', 650, 'center');
  } else {
    const forecastSpecs = [['PV · kW', 'forecast_pv_json', COLORS.pv], ['WIND · kW', 'forecast_wind_json', COLORS.wind], ['LOAD · kW', 'forecast_load_json', COLORS.load]];
    const plotX0 = 226, plotX1 = 1218;
    forecastSpecs.forEach(([name, key, color], i) => {
      const q = parse(row, key), p10 = q.p10 || [], p50 = q.p50 || [], p90 = q.p90 || [];
      const count = Math.min(24, p10.length, p50.length, p90.length); if (!count) return;
      const yTop = 518 + i * 29, yBottom = yTop + 19, maxV = Math.max(1, ...p90.slice(0, count).map(Number));
      const xs = Array.from({ length: count }, (_, j) => plotX0 + j / 23 * (plotX1 - plotX0));
      const yLow = p10.slice(0, count).map((v) => yBottom - clamp01(Number(v) / maxV) * (yBottom - yTop));
      const yHigh = p90.slice(0, count).map((v) => yBottom - clamp01(Number(v) / maxV) * (yBottom - yTop));
      const yMid = p50.slice(0, count).map((v) => yBottom - clamp01(Number(v) / maxV) * (yBottom - yTop));
      ctx.save(); ctx.globalAlpha = .22; ctx.fillStyle = color; ctx.beginPath();
      xs.forEach((x, j) => j ? ctx.lineTo(x, yHigh[j]) : ctx.moveTo(x, yHigh[j]));
      for (let j = count - 1; j >= 0; j--) ctx.lineTo(xs[j], yLow[j]); ctx.closePath(); ctx.fill(); ctx.restore();
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2; xs.forEach((x, j) => j ? ctx.lineTo(x, yMid[j]) : ctx.moveTo(x, yMid[j])); ctx.stroke();
      text(name, 58, yTop + 15, 11, color, 700);
    });
    text('+1 h', plotX0, 616, 9, COLORS.muted, 500); text('+12 h', (plotX0 + plotX1) / 2, 616, 9, COLORS.muted, 500, 'center'); text('+24 h', plotX1, 616, 9, COLORS.muted, 500, 'right');
  }

  const x0 = 290, x1 = 1238, chartW = x1 - x0;
  text('POWER · kW', 42, 646, 11, COLORS.muted, 750);
  text('BATTERY SOC · %', 42, 672, 11, COLORS.muted, 750);
  text('ESTIMATED h · kWh', 42, 698, 11, COLORS.muted, 750);
  ctx.fillStyle = COLORS.orange; ctx.beginPath(); ctx.moveTo(183, 688); ctx.lineTo(178, 698); ctx.lineTo(188, 698); ctx.closePath(); ctx.fill();
  text('CBF', 193, 698, 9, COLORS.orange, 700);
  ctx.fillStyle = COLORS.red; ctx.beginPath(); ctx.arc(231, 694, 4, 0, Math.PI * 2); ctx.fill(); text('violation', 240, 698, 9, COLORS.red, 700);
  state.rows.forEach((r, i) => {
    const x = x0 + i / 72 * chartW, w = chartW / 72;
    const day = Number(r.daylight) > 0; ctx.fillStyle = day ? 'rgba(255,195,95,.08)' : 'rgba(51,91,145,.14)';
    ctx.fillRect(x, 637, Math.ceil(w), 72);
    if (i <= state.index) {
      const level = day ? clamp01(Number(r.solar_level || 0)) : 0;
      ctx.fillStyle = rgb(mixRGB(day ? [67, 94, 126] : [26, 47, 76], [255, 204, 111], level)); ctx.fillRect(x, 627, Math.ceil(w), 5);
    } else { ctx.fillStyle = '#233245'; ctx.fillRect(x, 627, Math.ceil(w), 5); }
  });
  const charts = [
    { y: 633, h: 25, keys: [['pv_available_kw', COLORS.pv], ['wind_available_kw', COLORS.wind], ['load_demand_kw', COLORS.load]], min: 0, max: 100 },
    { y: 659, h: 25, keys: [['soc', COLORS.battery]], min: 0, max: 100 },
    { y: 685, h: 28, keys: [['h_estimate_pre_kwh', COLORS.green]], min: -200, max: 250 },
  ];
  charts.forEach((chart, ci) => {
    if (ci === 2) { const yZero = chart.y + chart.h - (0 - chart.min) / (chart.max - chart.min) * chart.h; line(x0, yZero, x1, yZero, '#cbd7e6', 1); }
    chart.keys.forEach(([key, color]) => {
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 1.8;
      state.rows.slice(0, state.index + 1).forEach((r, i) => {
        const value = key === 'soc' ? Number(parse(r, 'flows_json').soc_frac || 0) * 100 : Number(r[key] || 0);
        const x = x0 + i / 71 * chartW, y = chart.y + chart.h - (Math.max(chart.min, Math.min(chart.max, value)) - chart.min) / (chart.max - chart.min) * chart.h;
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }); ctx.stroke();
    });
    if (ci === 2) state.rows.slice(0, state.index + 1).forEach((r, i) => {
      const x = x0 + i / 71 * chartW, safetyRow = parse(r, 'safety_json');
      if (safetyRow.intervened) { ctx.fillStyle = COLORS.orange; ctx.beginPath(); ctx.moveTo(x, chart.y + 1); ctx.lineTo(x - 4, chart.y + 8); ctx.lineTo(x + 4, chart.y + 8); ctx.closePath(); ctx.fill(); }
      if (String(r.cbf_constraint_violation).toLowerCase() === 'true' || String(r.cbf_infeasible).toLowerCase() === 'true') { ctx.fillStyle = COLORS.red; ctx.beginPath(); ctx.arc(x, chart.y + 14, 3, 0, Math.PI * 2); ctx.fill(); }
    });
    const px = x0 + state.index / 71 * chartW; line(px, chart.y - 1, px, chart.y + chart.h, '#ffffffa8', 1, [3, 4]);
  });
}
async function loadMethod(method, reset = true) {
  state.playing = false; clearTimeout(state.timer); el('play').textContent = '▶ Play';
  const response = await fetch(`/api/rye-replay?method=${encodeURIComponent(method)}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Could not load replay data');
  state.method = method; state.label = data.label; state.rows = data.rows; state.event = data.event;
  if (reset) state.index = 0;
  const event = data.event;
  el('event-range').textContent = `${event.start_utc.replace('T', ' ').slice(0, 16)} — ${event.end_utc_exclusive.replace('T', ' ').slice(0, 16)} UTC · fixed 72 h Rye holdout event`;
  el('scrub').max = String(state.rows.length - 1); el('scrub').value = String(state.index);
  el('hour-label').textContent = `Hour ${state.index + 1} / ${state.rows.length}`;
  drawFrame(); setStatus(`${data.label} · loaded ${state.rows.length} hourly simulation records.`);
}
function advance() {
  if (!state.playing) return;
  if (state.index >= state.rows.length - 1) { state.playing = false; el('play').textContent = '▶ Play'; return; }
  state.index += 1; el('scrub').value = String(state.index); el('hour-label').textContent = `Hour ${state.index + 1} / ${state.rows.length}`;
  drawFrame(); state.timer = setTimeout(advance, Number(el('speed').value));
}
function setIndex(index) {
  state.index = Math.max(0, Math.min(state.rows.length - 1, index));
  el('scrub').value = String(state.index); el('hour-label').textContent = `Hour ${state.index + 1} / ${state.rows.length}`; drawFrame();
}

async function recordOne(method) {
  await loadMethod(method);
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
  if (!mime) throw new Error('This browser does not support WebM recording. Open this page in Chrome or Edge.');
  const stream = canvas.captureStream(5), chunks = [], recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 2_000_000 });
  const done = new Promise((resolve, reject) => {
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => reject(recorder.error || new Error('Video recording failed'));
    recorder.onstop = resolve;
  });
  recorder.start(300);
  for (let i = 0; i < state.rows.length; i++) { setIndex(i); await new Promise((resolve) => setTimeout(resolve, 250)); }
  recorder.stop(); await done; stream.getTracks().forEach((track) => track.stop());
  const blob = new Blob(chunks, { type: mime });
  const response = await fetch(`/api/rye-replay/video/${method}`, { method: 'POST', headers: { 'Content-Type': 'video/webm' }, body: blob });
  const result = await response.json(); if (!response.ok) throw new Error(result.error || 'Could not save video');
  return result;
}

el('play').addEventListener('click', () => {
  state.playing = !state.playing; el('play').textContent = state.playing ? '❚❚ Pause' : '▶ Play';
  if (state.playing) { if (state.index >= state.rows.length - 1) setIndex(0); advance(); } else clearTimeout(state.timer);
});
el('step-back').addEventListener('click', () => { state.playing = false; clearTimeout(state.timer); el('play').textContent = '▶ Play'; setIndex(state.index - 1); });
el('step-forward').addEventListener('click', () => { state.playing = false; clearTimeout(state.timer); el('play').textContent = '▶ Play'; setIndex(state.index + 1); });
el('scrub').addEventListener('input', (event) => { state.playing = false; clearTimeout(state.timer); el('play').textContent = '▶ Play'; setIndex(Number(event.target.value)); });
el('method').addEventListener('change', (event) => loadMethod(event.target.value).catch((error) => setStatus(error.message, true)));
el('record').addEventListener('click', async () => {
  if (state.busy) return;
  state.busy = true; el('record').disabled = true; el('method').disabled = true;
  try {
    const saved = [];
    for (const [method, label] of METHODS) {
      setStatus(`Recording ${label}… this takes about 18 seconds per video.`);
      const result = await recordOne(method); saved.push(result.saved);
      setStatus(`Saved ${saved.length}/5: ${label} (${Math.round(result.bytes / 1024)} KB).`);
    }
    setStatus(`All five videos saved in results/rye_closed_loop: ${saved.map((path) => path.split('/').pop()).join(', ')}`);
  } catch (error) { setStatus(error.message, true); }
  finally { state.busy = false; el('record').disabled = false; el('method').disabled = false; await loadMethod(el('method').value); }
});

loadMethod(state.method).catch((error) => setStatus(error.message, true));
window.addEventListener('resize', drawFrame);
