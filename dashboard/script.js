'use strict';
/* AeroNexus dashboard. Every number on screen comes from the backend:
   /api/health, /api/config, /api/predict, /api/dataset, /api/scan */

const $ = s => document.querySelector(s), el = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = v => (typeof v === 'number' && Number.isFinite(v)) ? v : null;
const pct = v => num(v) === null ? '—' : (v * 100).toFixed(1) + '%';
const fmt = v => num(v) === null ? '—' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2);
const pick = (o, ks) => { if (o) for (const k of ks) if (o[k] != null) return o[k]; return null; };
const errText = e => e instanceof TypeError ? 'Cannot reach the backend. Check that uvicorn is running.' : e.message;

// Same allowed values as app.py
const SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004'];
const SCEN = ['Normal Corridor', 'Minor Route Deviation', 'Severe Altitude Anomaly'];
const KEYS = ['m1', 'm2', 'm3', 'm4'];
const TITLE = { m1: 'Engine maintenance', m2: 'Trajectory analysis', m3: 'Aircraft recognition', m4: 'Readiness simulation' };
const MT = { m1: 'M1: Engine maintenance', m2: 'M2: Trajectory analysis', m3: 'M3: Aircraft recognition', m4: 'M4: Readiness simulation', fusion: 'Fusion report', scan: 'Aircraft scanner' };
const RAMP = ['#2dd4bf', '#fbbf24', '#fb923c', '#f43f5e'], GREY = '#64748b';

const S = {
  cfg: null, online: false, busy: false, res: null, lastRun: null, dsKey: '', modal: null,
  enabled: { m1: true, m2: true, m3: true, m4: true }, logs: [],
  inp: { subset: 'FD001', split: 'test', engine_id: 1, traj: SCEN[0], img: null, m4: {} }
};
const SC = { file: null, url: null, xhr: null, busy: false, status: null, last: null };
const CH = {};

Chart.defaults.color = '#8795b0';
Chart.defaults.borderColor = '#1f2d47';
Chart.defaults.font.family = '"Segoe UI",system-ui,sans-serif';
const mk = (id, cfg) => { CH[id]?.destroy(); return CH[id] = new Chart(el(id), cfg); };

/* ---------- helpers ---------- */
async function api(url, opt) {
  const r = await fetch(url, opt); let d = null;
  try { d = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) { const m = d && d.detail; throw new Error(typeof m === 'string' ? m : m ? JSON.stringify(m) : 'Request failed (HTTP ' + r.status + ')'); }
  return d;
}
function toast(m, t = '') { const d = document.createElement('div'); d.className = 'toast ' + t; d.textContent = m; el('toasts').append(d); setTimeout(() => d.remove(), 5500); }
function log(t, m) {
  S.logs.unshift({ t, m, time: new Date().toISOString().slice(11, 19) }); S.logs.length = Math.min(S.logs.length, 30);
  el('log').innerHTML = S.logs.map(l => `<li class="${l.t}"><time>${l.time}</time><span>${esc(l.m)}</span></li>`).join('');
}
function band(score) {
  const s = num(score), b = S.cfg?.risk_bands || [];
  if (s === null) return { label: 'No data', color: GREY };
  if (!b.length) return s < .33 ? { label: 'Low', color: RAMP[0] } : s < .66 ? { label: 'Medium', color: RAMP[1] } : { label: 'High', color: RAMP[3] };
  let i = b.findIndex(x => s >= x.min && s < x.max); if (i < 0) i = b.length - 1;
  return { label: b[i].label, color: RAMP[Math.round(b.length > 1 ? i / (b.length - 1) * 3 : 0)] };
}
function kv(v) {  // shows any backend structure without assuming its shape
  if (v === null || v === undefined) return '<span class="mu">none</span>';
  if (Array.isArray(v)) {
    if (!v.length) return '<span class="mu">none</span>';
    return v.every(x => x === null || typeof x !== 'object') ? '<ul class="notes">' + v.map(x => `<li>${esc(x)}</li>`).join('') + '</ul>' : v.map(x => kv(x)).join('<hr>');
  }
  if (typeof v === 'object') return '<table class="t">' + Object.entries(v).map(([k, x]) => `<tr><th>${esc(k.replace(/_/g, ' '))}</th><td>${kv(x)}</td></tr>`).join('') + '</table>';
  return typeof v === 'number' ? String(Number.isInteger(v) ? v : +v.toFixed(4)) : esc(v);
}

/* ---------- connection and startup ---------- */
function setOnline(on) {
  const was = S.online; S.online = on;
  el('conn').className = 'pill ' + (on ? 'on' : 'off'); el('conn').lastElementChild.textContent = on ? 'Backend online' : 'Backend offline';
  el('banner').classList.toggle('hidden', on);
  el('banner').textContent = 'The backend is offline. Start it with: python -m uvicorn dashboard.app:app --reload';
  chrome(); if (on && !was) init();
}
async function health() { let ok = false; try { ok = (await fetch('/api/health', { cache: 'no-store' })).ok; } catch { /* offline */ } setOnline(ok); }
async function init() {
  if (!S.cfg) {
    try {
      S.cfg = await api('/api/config');
      for (const f of S.cfg.feature_columns) { const r = S.cfg.feature_ranges[f]; if (r) S.inp.m4[f] = +((r.min + r.max) / 2).toFixed(4); }
      if (!Object.keys(S.inp.m4).length) { S.enabled.m4 = false; syncToggles(); log('err', 'M4 turned off: the backend returned no feature ranges.'); }
    } catch (e) { log('err', 'Could not load configuration: ' + errText(e)); return; }
  }
  render(); loadSensors();
  if (!S.res) run();
}
const syncToggles = () => document.querySelectorAll('[data-en]').forEach(c => c.checked = !!S.enabled[c.dataset.en]);

/* ---------- analysis ---------- */
async function run() {
  if (S.busy || !S.cfg) return;
  if (!KEYS.some(k => S.enabled[k])) return toast('Turn on at least one module.', 'err');
  S.busy = true; chrome();
  const i = S.inp;
  const body = { subset: i.subset, engine_id: i.engine_id, split: i.split, traj_scenario: i.traj, recog_image: i.img?.id ?? null, m4_inputs: S.enabled.m4 ? i.m4 : {}, enabled: S.enabled };
  try {
    const d = await api('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    S.res = d; S.lastRun = new Date();
    for (const k of KEYS) {
      if (!S.enabled[k]) continue; const m = d.modules?.[k]; if (!m) continue;
      m.status === 'unavailable' ? log('err', `${k.toUpperCase()} ${TITLE[k]}: ${m.explanation?.[0] || 'unavailable'}`) : log('ok', `${k.toUpperCase()} ${TITLE[k]}: risk ${pct(m.risk_score)}`);
    }
    const x = fx(); log('ok', `Fusion: risk ${x.risk === null ? 'n/a' : pct(x.risk)}, coverage ${x.cov === null ? 'n/a' : (x.cov * 100).toFixed(0) + '%'}`);
  } catch (e) { log('err', 'Analysis failed: ' + errText(e)); toast(errText(e), 'err'); }
  S.busy = false; render(); loadSensors();
}
function fx() {
  const f = S.res?.fusion || null;
  return { f, risk: num(pick(f, ['overall_risk', 'fused_risk', 'fusion_score'])), cat: pick(f, ['category', 'risk_level', 'level']), cov: num(pick(f, ['coverage', 'module_coverage'])), note: pick(f, ['explanation', 'explanations', 'summary', 'key_drivers', 'drivers', 'reasons']) };
}
function headline(k, m) {
  const p = m.prediction, r = num(m.risk_score);
  if (k === 'm1' && num(p) !== null) return { v: p.toFixed(1), u: 'cycles left' };
  if (k === 'm3' && Array.isArray(p)) return { v: p.length, u: 'aircraft' };
  if (k === 'm4') { const q = num(p) ?? num(p?.readiness_score); if (q !== null) return { v: (q <= 1 ? q * 100 : q).toFixed(0), u: '% ready' }; }
  return { v: r === null ? '—' : (r * 100).toFixed(0), u: '% risk' };
}

/* ---------- rendering ---------- */
function kpi(k) {
  const m = S.res?.modules?.[k]; let v = '—', u = '', c = GREY, chip = '', l1 = S.busy ? 'Running…' : 'Not run yet', l2 = '';
  if (!S.enabled[k]) { v = 'Off'; l1 = 'Excluded from the analysis'; }
  else if (m) {
    if (m.status === 'unavailable') { v = 'n/a'; l1 = esc(m.explanation?.[0] || 'Unavailable'); }
    else { const h = headline(k, m), b = band(m.risk_score); v = h.v; u = h.u; c = b.color; chip = `<span class="chip">${esc(b.label)}</span>`; l1 = 'Risk ' + pct(m.risk_score); l2 = 'Confidence ' + pct(m.confidence); }
  }
  return `<button class="kpi" data-open="${k}" style="--c:${c}"><span class="kt">${TITLE[k]}</span><span class="kv">${v}<small>${u}</small></span>${chip}<span class="ks">${l1}</span><span class="ks">${l2}</span></button>`;
}
function chrome() {
  el('kpis').innerHTML = KEYS.map(kpi).join(''); el('kpis').classList.toggle('loading', S.busy);
  const b = el('runBtn'); b.disabled = S.busy || !S.online || !S.cfg; b.textContent = S.busy ? 'Running…' : 'Run analysis';
  el('lastRun').textContent = S.lastRun ? 'Last run ' + S.lastRun.toISOString().slice(11, 19) + ' UTC' : 'No analysis yet';
  if (KEYS.includes(S.modal)) { el('mres').innerHTML = resHtml(S.modal); el('mrun').disabled = S.busy; }
}
function render() { chrome(); renderFusion(); renderMods(); renderRmse(); }
function renderFusion() {
  const x = fx(), c = x.risk === null ? GREY : band(x.risk).color, r = x.risk ?? 0;
  mk('cGauge', { type: 'doughnut', data: { datasets: [{ data: [r, 1 - r], backgroundColor: [c, '#1b2a45'], borderWidth: 0 }] }, options: { rotation: -90, circumference: 180, cutout: '78%', events: [], maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { enabled: false } } } });
  el('gv').innerHTML = x.risk === null ? `<b>—</b><span class="mu">${S.res ? 'No risk value in the report' : 'Run an analysis'}</span>` : `<b style="color:${c}">${(x.risk * 100).toFixed(0)}%</b><span class="mu">${esc(x.cat || band(x.risk).label)}</span>`;
  const notes = Array.isArray(x.note) ? x.note : x.note ? [x.note] : [];
  el('fusionInfo').innerHTML = `Module coverage <b>${x.cov === null ? '—' : (x.cov * 100).toFixed(0) + '%'}</b>`
    + (notes.length ? '<ul class="notes">' + notes.slice(0, 4).map(n => `<li>${esc(typeof n === 'object' ? JSON.stringify(n) : n)}</li>`).join('') + '</ul>' : '')
    + (S.res ? '<br><button class="btn sm" data-open="fusion">View full fusion report</button>' : '');
}
function renderMods() {
  const ks = KEYS.filter(k => S.enabled[k] && S.res?.modules?.[k] && S.res.modules[k].status !== 'unavailable');
  el('eMods').textContent = ks.length ? '' : 'No module results yet.';
  if (!ks.length) return CH.cMods?.destroy();
  const M = k => S.res.modules[k];
  mk('cMods', { type: 'bar', data: { labels: ks.map(k => TITLE[k]), datasets: [
    { label: 'Risk', data: ks.map(k => M(k).risk_score), backgroundColor: ks.map(k => band(M(k).risk_score).color), borderRadius: 4 },
    { label: 'Confidence', data: ks.map(k => M(k).confidence), backgroundColor: '#33486b', borderRadius: 4 }] },
    options: { indexAxis: 'y', maintainAspectRatio: false, scales: { x: { min: 0, max: 1, ticks: { callback: v => Math.round(v * 100) + '%' } } }, plugins: { legend: { labels: { boxWidth: 10 } } } } });
}
function renderRmse() {
  const m = S.cfg?.m1_metrics?.[S.inp.subset], names = m ? Object.keys(m) : [];
  el('rmseTitle').textContent = `M1 model error on ${S.inp.subset} (test RMSE, lower is better)`;
  el('eRmse').textContent = names.length ? '' : 'No M1 metrics found. Expected outputs/metrics/m1_metrics.json.';
  if (!names.length) return CH.cRmse?.destroy();
  const vals = names.map(n => m[n].test_rmse), lo = Math.min(...vals);
  mk('cRmse', { type: 'bar', data: { labels: names, datasets: [{ data: vals, backgroundColor: vals.map(v => v === lo ? '#22d3ee' : '#33486b'), borderRadius: 4 }] }, options: { maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => 'RMSE ' + c.parsed.y.toFixed(3) } } } } });
}
async function loadSensors() {
  const i = S.inp, key = [i.subset, i.split, i.engine_id].join('|');
  if (key === S.dsKey) return; S.dsKey = key;
  el('sensTitle').textContent = `Sensor trend: ${i.subset} ${i.split}, engine ${i.engine_id}`; el('eSens').textContent = 'Loading…';
  try {
    const d = await api(`/api/dataset?subset=${i.subset}&split=${i.split}&engine_id=${i.engine_id}`);
    const sensors = Object.keys(d.trajectory[0] || {}).filter(k => k !== 'cycle'), cols = ['#22d3ee', '#a78bfa', '#fbbf24', '#2dd4bf', '#fb923c', '#f472b6', '#94a3b8'];
    const ds = sensors.map((s, j) => { const v = d.trajectory.map(p => p[s]), lo = Math.min(...v), hi = Math.max(...v); return { label: s.replace('_', ' '), data: v.map(x => hi > lo ? (x - lo) / (hi - lo) : 0), borderColor: cols[j % 7], borderWidth: 1.6, pointRadius: 0, tension: .25 }; });
    el('sensTitle').textContent += ` (${d.engine_rows} cycles, ${d.total_engines} engines in the set)`; el('eSens').textContent = '';
    mk('cSens', { type: 'line', data: { labels: d.trajectory.map(p => p.cycle), datasets: ds }, options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales: { x: { title: { display: true, text: 'Cycle' } }, y: { title: { display: true, text: 'Normalised sensor value' } } }, plugins: { legend: { labels: { boxWidth: 10 } } } } });
  } catch (e) { CH.cSens?.destroy(); el('eSens').textContent = errText(e); S.dsKey = ''; }
}

/* ---------- module popups ---------- */
const sel = (k, opts, cur) => `<select data-k="${k}">${opts.map(o => `<option${o === cur ? ' selected' : ''}>${esc(o)}</option>`).join('')}</select>`;
function form(k) {
  const i = S.inp;
  if (k === 'm1') return `<div class="grid2"><div class="fg"><label>Dataset</label>${sel('subset', SUBSETS, i.subset)}</div><div class="fg"><label>Split</label>${sel('split', ['test', 'train'], i.split)}</div></div><div class="fg"><label>Engine ID (1 to 100)</label><input type="number" min="1" max="100" step="1" data-k="engine_id" value="${i.engine_id}"></div>`;
  if (k === 'm2') return `<div class="fg"><label>Flight scenario</label>${sel('traj', SCEN, i.traj)}</div>`;
  if (k === 'm3') return `<div class="fg"><label>Image analysed by this module</label><div class="note">${i.img ? 'Your image: ' + esc(i.img.name) : 'Default sample image from your project'}</div>${i.img?.url ? `<img class="big" src="${i.img.url}" alt="Chosen image" style="max-height:180px;width:auto">` : ''}<input id="m3File" type="file" accept="image/*" hidden><div class="grid2"><button class="btn" id="m3Pick">Choose an image</button>${i.img ? '<button class="btn" id="m3Clear">Use the default sample</button>' : '<button class="btn" data-open="scan">Scan a photo or video</button>'}</div></div>`;
  const cols = (S.cfg?.feature_columns || []).filter(f => S.cfg.feature_ranges[f]);
  return cols.length ? '<div class="sliders">' + cols.map(f => { const r = S.cfg.feature_ranges[f], v = i.m4[f]; return `<div class="fg"><label>${esc(f.replace(/_/g, ' '))}: <b id="v-${esc(f)}">${fmt(v)}</b></label><input type="range" data-k="m4:${esc(f)}" min="${r.min}" max="${r.max}" step="${(r.max - r.min) / 100}" value="${v}"></div>`; }).join('') + '</div>' : '<p class="mu">No feature ranges were provided by the backend.</p>';
}
function resHtml(k) {
  const m = S.res?.modules?.[k];
  if (!m) return `<p class="mu res">${S.busy ? 'Running…' : 'No result yet. Run an analysis.'}</p>`;
  if (!S.enabled[k] || m.status === 'unavailable') return `<div class="res"><span class="chip" style="--c:${GREY}">Unavailable</span><p class="mu">${esc(m.explanation?.[0] || '')}</p></div>`;
  const b = band(m.risk_score);
  return `<div class="res" style="--c:${b.color}"><div class="rh"><span>Risk ${pct(m.risk_score)}</span><span class="chip">${esc(b.label)}</span></div><div class="bar"><i style="width:${(num(m.risk_score) ?? 0) * 100}%"></i></div>
  <div class="meta"><div><span>Confidence</span>${pct(m.confidence)}</div><div><span>Status</span>${esc(m.status)}</div><div><span>Model version</span>${esc(m.model_version)}</div></div>
  <h4>Prediction</h4>${kv(m.prediction)}<h4>Explanation</h4>${kv(m.explanation)}<details><summary>Raw response</summary><pre>${esc(JSON.stringify(m, null, 2))}</pre></details></div>`;
}
function openModal(k) {
  S.modal = k; el('overlay').classList.remove('hidden'); document.querySelector('.modal').classList.toggle('wide', k === 'scan'); drawModal(); el('mx').focus();
}
function closeModal() { S.modal = null; scanReset(); el('overlay').classList.add('hidden'); }
function drawModal() {
  const k = S.modal, b = el('mb'); el('mt').textContent = MT[k];
  if (k === 'scan') { scanReset(); b.innerHTML = scanUI(); return scanInit(); }
  if (k === 'fusion') { b.innerHTML = kv(S.res?.fusion) + `<details><summary>Raw response</summary><pre>${esc(JSON.stringify(S.res?.fusion, null, 2))}</pre></details>`; return; }
  b.innerHTML = form(k) + `<div class="actions"><button class="btn primary" id="mrun"${S.busy ? ' disabled' : ''}>Run analysis</button></div><div id="mres">${resHtml(k)}</div>`;
}
async function m3Upload(f) {
  if (!f) return;
  if (!f.type.startsWith('image/')) return toast('Choose an image file.', 'err');
  if (f.size > 15 * 1048576) return toast('That image is larger than 15 MB.', 'err');
  const fd = new FormData(); fd.append('file', f);
  try {
    const d = await api('/api/scan/image', { method: 'POST', body: fd });
    S.inp.img = { id: d.image_id, name: f.name, url: URL.createObjectURL(f) }; log('ok', 'M3 image set: ' + f.name);
    if (S.modal === 'm3') drawModal();
  } catch (e) { toast(/not found/i.test(e.message) ? 'Image upload needs scan_api.py and python-multipart. Install it and restart the backend.' : errText(e), 'err'); }
}
function useForM3() {
  if (!SC.last) return;
  S.inp.img = { id: SC.last.id, name: SC.last.name, url: SC.last.url }; S.enabled.m3 = true; syncToggles(); SC.last = null; closeModal(); run();
}
function setInp(k, e) {
  const i = S.inp;
  if (k.startsWith('m4:')) { const f = k.slice(3); i.m4[f] = parseFloat(e.value); const l = el('v-' + f); if (l) l.textContent = fmt(i.m4[f]); return; }
  if (k === 'engine_id') { const n = parseInt(e.value, 10); i.engine_id = Number.isFinite(n) ? Math.min(100, Math.max(1, n)) : 1; return; }
  i[k] = e.value; if (k === 'subset') renderRmse();
}

/* ---------- aircraft scanner (image or video) ---------- */
const scanUI = () => `<div id="scanStat" class="note">Checking the detector…</div>
  <div class="drop" id="drop" tabindex="0" role="button">Drop an image or video here, or click to choose a file</div>
  <input id="scanFile" type="file" accept="image/*,video/*" hidden>
  <div id="scanPrev"></div>
  <div id="scanProg" class="hidden"><div class="prog"><i id="progBar"></i></div><p class="mu" id="progTxt" style="margin-top:6px"></p></div>
  <div class="actions" style="margin-top:14px"><button class="btn primary" id="scanGo" disabled>Scan for aircraft</button></div>`;
function scanReset() { SC.xhr?.abort(); SC.busy = false; if (SC.url) URL.revokeObjectURL(SC.url); SC.file = SC.url = null; CH.cScan?.destroy(); }
const updateGo = () => { const b = el('scanGo'); if (b) b.disabled = !(SC.file && SC.status?.available && !SC.busy); };
async function scanInit() {
  try { SC.status = await api('/api/scan/status'); }
  catch (e) { SC.status = { available: false, reason: /not found|404/i.test(e.message) ? 'The scanner API is not installed. Add scan_api.py to the dashboard folder and restart the backend.' : errText(e) }; }
  const n = el('scanStat'); if (!n || S.modal !== 'scan') return;
  n.className = 'note ' + (SC.status.available ? 'ok' : 'warn');
  n.textContent = SC.status.available ? `Detector ready: ${SC.status.model}. Images up to ${SC.status.max_image_mb} MB, videos up to ${SC.status.max_video_mb} MB.` : SC.status.reason;
  updateGo();
}
function pickFile(f) {
  if (!f || SC.busy) return;
  const img = f.type.startsWith('image/'), vid = f.type.startsWith('video/');
  if (!img && !vid) return toast('Choose an image or a video file.', 'err');
  const max = img ? 15 : 100; if (f.size > max * 1048576) return toast(`That ${img ? 'image' : 'video'} is larger than ${max} MB.`, 'err');
  if (SC.url) URL.revokeObjectURL(SC.url);
  SC.file = f; SC.url = URL.createObjectURL(f);
  el('scanPrev').innerHTML = `<div class="prev" id="prevBox">${img ? `<img src="${SC.url}" alt="Selected image">` : `<video src="${SC.url}" controls muted></video>`}</div><p class="mu" style="margin-top:6px">${esc(f.name)}, ${(f.size / 1048576).toFixed(1)} MB</p>`;
  updateGo();
}
function scanFail(msg) {
  SC.busy = false; log('err', 'Scan failed: ' + msg); toast(msg, 'err');
  if (S.modal !== 'scan') return;
  el('prevBox')?.classList.remove('busy'); el('scanProg').classList.add('hidden');
  const n = el('scanStat'); n.className = 'note err'; n.textContent = msg; updateGo();
}
function scanGo() {
  const fd = new FormData(); fd.append('file', SC.file);
  const x = new XMLHttpRequest(); SC.xhr = x; SC.busy = true; updateGo();
  el('prevBox').classList.add('busy'); el('scanProg').classList.remove('hidden'); el('progBar').style.width = '0';
  el('progTxt').textContent = 'Uploading…';
  x.open('POST', '/api/scan');
  x.upload.onprogress = e => { if (e.lengthComputable) { const p = e.loaded / e.total * 100; el('progBar').style.width = p + '%'; el('progTxt').textContent = p < 100 ? `Uploading ${p.toFixed(0)}%` : 'Detecting aircraft. The first scan also loads the model, so it can take a while.'; } };
  x.onload = () => {
    SC.busy = false; let d = {}; try { d = JSON.parse(x.responseText); } catch { /* keep {} */ }
    if (x.status < 200 || x.status >= 300) return scanFail(typeof d.detail === 'string' ? d.detail : `Scan failed (HTTP ${x.status}).`);
    const n = d.kind === 'image' ? d.count : d.peak_count;
    SC.last = d.image_id ? { id: d.image_id, name: SC.file?.name || 'scanned image', url: URL.createObjectURL(SC.file) } : null;
    log('ok', `Scan of ${SC.file?.name}: ${n} aircraft${d.kind === 'video' ? ' at peak' : ''} (${(d.elapsed_ms / 1000).toFixed(1)} s)`);
    toast(n ? `Scan complete: ${n} aircraft found.` : 'Scan complete: no aircraft found.', 'ok');
    if (S.modal === 'scan') showScan(d);
  };
  x.onerror = () => scanFail('Cannot reach the backend. Check that uvicorn is running.');
  x.send(fd);
}
function showScan(d) {
  const img = d.kind === 'image', n = img ? d.count : d.peak_count, c = n ? '#2dd4bf' : GREY;
  const tiles = img ? [['Aircraft detected', d.count], ['Top confidence', pct(d.max_confidence)], ['Image size', `${d.width}×${d.height}`], ['Processing time', (d.elapsed_ms / 1000).toFixed(1) + ' s']]
    : [['Peak aircraft in a frame', d.peak_count], ['Frames with aircraft', `${d.frames_with_aircraft} of ${d.frames_sampled}`], ['Top confidence', pct(d.max_confidence)], ['Processing time', (d.elapsed_ms / 1000).toFixed(1) + ' s']];
  let body = '';
  if (img) {
    body = `<img class="big" src="${esc(d.annotated)}" alt="Scan result">` + (d.detections.length ? `<table class="t"><tr><th>Aircraft</th><th>Confidence</th><th>Box (x1, y1, x2, y2)</th></tr>${d.detections.map(t => `<tr><td>${esc(t.label)}</td><td><span class="cbar"><i style="width:${t.confidence * 100}%"></i></span>${pct(t.confidence)}</td><td>${t.box.map(v => Math.round(v)).join(', ')}</td></tr>`).join('')}</table>` : '<p class="mu">No aircraft were found in this image. Try a clearer or higher resolution photo.</p>');
  } else {
    body = `<h4>Aircraft per sampled frame${d.duration_s ? ` (video length ${d.duration_s} s)` : ''}</h4><div class="cv"><canvas id="cScan"></canvas></div>`
      + (d.keyframes.length ? `<h4>Frames with the most aircraft</h4><div class="frames">${d.keyframes.map(f => `<figure><img src="${esc(f.image)}" alt="Frame ${f.frame}"><figcaption>${f.time_s === null ? 'Frame ' + f.frame : f.time_s + ' s'}: ${f.count} aircraft</figcaption></figure>`).join('')}</div>` : '<p class="mu">No aircraft were found in the sampled frames.</p>');
  }
  el('mt').textContent = 'Scan results';
  el('mb').innerHTML = `<div class="verdict" style="--c:${c}"><i></i>${n ? (img ? `${n} aircraft detected` : `Aircraft found, up to ${n} at once`) : 'No aircraft found'}</div>
    <div class="meta">${tiles.map(t => `<div><span>${t[0]}</span>${t[1]}</div>`).join('')}</div>${body}
    <div class="actions" style="margin-top:14px">${d.image_id ? '<button class="btn primary" id="useM3" style="margin-bottom:8px">Use this image in aircraft recognition (M3) and run the analysis</button>' : ''}<button class="btn" id="scanAgain">Scan another file</button></div><p class="mu">Model: ${esc(d.model)}</p>`;
  if (!img) mk('cScan', { type: 'bar', data: { labels: d.timeline.map(t => t.time_s === null ? 'f' + t.frame : t.time_s + ' s'), datasets: [{ data: d.timeline.map(t => t.count), backgroundColor: d.timeline.map(t => t.count ? '#22d3ee' : '#33486b'), borderRadius: 3 }] }, options: { maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } }, plugins: { legend: { display: false } } } });
}

/* ---------- events ---------- */
document.addEventListener('click', e => {
  const t = e.target, o = t.closest('[data-open]');
  if (o) return openModal(o.dataset.open);
  if (t.closest('#drop')) return el('scanFile').click();
  if (t.id === 'scanGo') return scanGo();
  if (t.id === 'scanAgain') return drawModal();
  if (t.id === 'm3Pick') return el('m3File').click();
  if (t.id === 'm3Clear') { S.inp.img = null; return drawModal(); }
  if (t.id === 'useM3') return useForM3();
  if (t.id === 'mrun') { S.enabled[S.modal] = true; syncToggles(); return run(); }
  if (t.id === 'mx') return closeModal();
});
document.addEventListener('input', e => { const k = e.target.dataset?.k; if (k) setInp(k, e.target); });
document.addEventListener('change', e => {
  if (e.target.id === 'scanFile') pickFile(e.target.files[0]);
  if (e.target.id === 'm3File') { m3Upload(e.target.files[0]); e.target.value = ''; }
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && S.modal) closeModal();
  if ((e.key === 'Enter' || e.key === ' ') && e.target.id === 'drop') { e.preventDefault(); el('scanFile').click(); }
});
window.addEventListener('dragover', e => { e.preventDefault(); el('drop')?.classList.toggle('over', !!e.target.closest?.('#drop')); });
window.addEventListener('drop', e => { e.preventDefault(); el('drop')?.classList.remove('over'); if (e.target.closest?.('#drop')) pickFile(e.dataTransfer.files[0]); });
el('overlay').addEventListener('mousedown', e => { if (e.target.id === 'overlay') closeModal(); });
el('runBtn').onclick = run;
el('scanOpen').onclick = () => openModal('scan');
document.querySelectorAll('[data-en]').forEach(c => c.onchange = () => { S.enabled[c.dataset.en] = c.checked; chrome(); });

/* ---------- background video (file: aircraft-bg.mp4 or .webm in the dashboard folder) ---------- */
const BG = { on: true, ok: false };
function bgApply() {
  const v = el('bgVideo'), b = el('bgToggle');
  if (b.disabled) return;
  v.classList.toggle('hidden', !BG.on);
  document.body.classList.toggle('has-bg', BG.on && BG.ok);
  if (BG.on) v.play().catch(() => { /* needs a loaded file */ }); else v.pause();
  b.textContent = BG.on ? 'Hide video' : 'Show video'; b.setAttribute('aria-pressed', String(BG.on));
}
function bgInit() {
  let saved = null; try { saved = localStorage.getItem('aeronexus.bg'); } catch { /* storage blocked */ }
  BG.on = saved ? saved === 'on' : !matchMedia('(prefers-reduced-motion: reduce)').matches;
  const v = el('bgVideo'), srcs = v.querySelectorAll('source');
  v.addEventListener('loadeddata', () => { BG.ok = true; bgApply(); });
  srcs[srcs.length - 1].addEventListener('error', () => {  // every source failed
    BG.ok = false; const b = el('bgToggle'); b.disabled = true; b.textContent = 'No video file';
    b.title = 'Save a clip as aircraft-bg.mp4 in the dashboard folder'; document.body.classList.remove('has-bg');
    toast('Background video not found. Save a clip as aircraft-bg.mp4 in the dashboard folder.');
  });
  el('bgToggle').onclick = () => { BG.on = !BG.on; try { localStorage.setItem('aeronexus.bg', BG.on ? 'on' : 'off'); } catch { /* storage blocked */ } bgApply(); };
  bgApply();
}

setInterval(() => { el('clock').textContent = new Date().toISOString().slice(11, 19) + ' UTC'; }, 1000);
bgInit(); render(); health(); setInterval(health, 8000);

/* ---------- background video MUTE / UNMUTE ---------- */
function initMuteToggle() {
  const video = el('bgVideo');
  const btn = el('muteBtn');
  if (!video || !btn) return;

  video.volume = 0.4; // Default volume

  function updateButton() {
    if (video.muted) {
      btn.textContent = '🔇 Muted';
      btn.setAttribute('aria-pressed', 'true');
    } else {
      btn.textContent = '🔊 Sound On';
      btn.setAttribute('aria-pressed', 'false');
    }
  }

  // Toggle logic on button click
  btn.onclick = (e) => {
    e.stopPropagation(); // Prevents the background click from triggering
    video.muted = !video.muted;
    if (!video.muted) video.play().catch(() => {});
    updateButton();
  };

  // Auto-unmute on the first user click anywhere on the page
  let hasInteracted = false;
  document.body.addEventListener('click', () => {
    if (!hasInteracted && video.muted) {
      hasInteracted = true;
      video.muted = false;
      video.play().catch(() => {});
      updateButton();
    }
  }, { once: true });

  updateButton();
}

// Call it on load
document.addEventListener('DOMContentLoaded', initMuteToggle);

/* ---------- background video time cropping ---------- */
(function() {
  const video = el('bgVideo');
  if (!video) return;

  // -------- SET YOUR START AND END TIME (in seconds) --------
  const VIDEO_START = 0;   // Example: start at 10 seconds
  const VIDEO_END   = 11;   // Example: end at 35 seconds
  // ----------------------------------------------------------

  let ready = false;

  // When the video metadata is loaded, jump to start time
  video.addEventListener('loadedmetadata', () => {
    video.currentTime = VIDEO_START;
  });

  // Once the video has actually loaded the data at that point
  video.addEventListener('loadeddata', () => {
    if (video.currentTime < VIDEO_START) {
      video.currentTime = VIDEO_START;
    }
    ready = true;
  });

  // Loop the section
  video.addEventListener('timeupdate', () => {
    if (!ready) return;
    if (video.currentTime >= VIDEO_END || video.currentTime < VIDEO_START) {
      video.currentTime = VIDEO_START;
    }
  });
})();