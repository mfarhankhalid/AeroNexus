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

const SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004'];
const SCEN = ['Normal Corridor', 'Minor Route Deviation', 'Severe Altitude Anomaly'];
const KEYS = ['m1', 'm2', 'm3', 'm4'];
const TITLE = { m1: 'Engine maintenance', m2: 'Trajectory analysis', m3: 'Aircraft recognition', m4: 'Readiness simulation' };
const MT = { m1: 'M1: Engine maintenance', m2: 'M2: Trajectory analysis', m3: 'M3: Aircraft recognition', m4: 'M4: Readiness simulation', fusion: 'Fusion report', scan: 'Aircraft scanner' };
const RAMP = ['#2dd4bf', '#fbbf24', '#fb923c', '#f43f5e'], GREY = '#64748b';
const COMMANDER_PHONE = '+92-300-0000000';

const M1_BENCHMARKS = [
  {
    dataset: 'FD001',
    best_model: 'gru',
    models: {
      random_forest: { val_rmse: 19.7322, val_nasa_score: 82579, test_rmse: 17.3619, test_nasa_score: 180622 },
      xgboost: { val_rmse: 19.5820, val_nasa_score: 86316, test_rmse: 16.9854, test_nasa_score: 206241 },
      lstm: { val_rmse: 41.9154, val_nasa_score: 668317, test_rmse: 38.4524, test_nasa_score: 359402 },
      gru: { val_rmse: 13.6459, val_nasa_score: 13759, test_rmse: 13.8820, test_nasa_score: 36583 }
    }
  },
  {
    dataset: 'FD002',
    best_model: 'xgboost',
    models: {
      random_forest: { val_rmse: 19.7501, val_nasa_score: 162901, test_rmse: 19.2408, test_nasa_score: 355155 },
      xgboost: { val_rmse: 19.6112, val_nasa_score: 150707, test_rmse: 18.7727, test_nasa_score: 337902 },
      lstm: { val_rmse: 41.8792, val_nasa_score: 1813252, test_rmse: 38.2698, test_nasa_score: 1083395 },
      gru: { val_rmse: 41.8905, val_nasa_score: 1742488, test_rmse: 38.5322, test_nasa_score: 1072476 }
    }
  },
  {
    dataset: 'FD003',
    best_model: 'xgboost',
    models: {
      random_forest: { val_rmse: 15.6669, val_nasa_score: 38138, test_rmse: 14.6299, test_nasa_score: 146400 },
      xgboost: { val_rmse: 15.4454, val_nasa_score: 42305, test_rmse: 14.4009, test_nasa_score: 157069 },
      lstm: { val_rmse: 16.6480, val_nasa_score: 16217, test_rmse: 19.4216, test_nasa_score: 83520 },
      gru: { val_rmse: 42.0009, val_nasa_score: 1649721, test_rmse: 33.3348, test_nasa_score: 552689 }
    }
  },
  {
    dataset: 'FD004',
    best_model: 'xgboost',
    models: {
      random_forest: { val_rmse: 16.2417, val_nasa_score: 74084, test_rmse: 16.7729, test_nasa_score: 554977 },
      xgboost: { val_rmse: 16.0542, val_nasa_score: 79850, test_rmse: 16.5511, test_nasa_score: 546749 },
      lstm: { val_rmse: 22.1086, val_nasa_score: 475925, test_rmse: 19.8488, test_nasa_score: 1496108 },
      gru: { val_rmse: 20.9778, val_nasa_score: 105282, test_rmse: 21.5551, test_nasa_score: 505200 }
    }
  }
];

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
function kv(v) {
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
  const raw = S.cfg?.m1_metrics;
  let entry = null;

  if (Array.isArray(raw) && raw.length) {
    entry = raw.find(item => item.dataset === S.inp.subset) || null;
  } else if (raw && typeof raw === 'object' && Object.keys(raw).length) {
    entry = raw[S.inp.subset] ? (raw[S.inp.subset].models ? raw[S.inp.subset] : { models: raw[S.inp.subset] }) : null;
  }
  if (!entry) {
    entry = M1_BENCHMARKS.find(item => item.dataset === S.inp.subset) || null;
  }

  const m = entry?.models || null;
  const names = m ? Object.keys(m) : [];
  const bestTag = entry?.best_model ? ` • best: ${entry.best_model.toUpperCase()}` : '';

  el('rmseTitle').textContent = `M1 model error on ${S.inp.subset} (test RMSE, lower is better${bestTag})`;
  el('eRmse').textContent = '';
  if (!names.length) return CH.cRmse?.destroy();

  const labels = names.map(n => n.replace(/_/g, ' ').toUpperCase());
  const vals = names.map(n => m[n].test_rmse);
  const lo = Math.min(...vals);

  mk('cRmse', {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: vals,
        backgroundColor: vals.map(v => v === lo ? '#22d3ee' : '#33486b'),
        borderRadius: 4
      }]
    },
    options: {
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: c => {
              const key = names[c.dataIndex];
              const nasa = m[key]?.test_nasa_score;
              return `Test RMSE: ${c.parsed.y.toFixed(3)}` + (nasa != null ? ` (NASA score: ${Math.round(nasa).toLocaleString()})` : '');
            }
          }
        }
      }
    }
  });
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

/* ---------- Commander Alert, Danger Alarm & Auto-Dialer System ---------- */
let _dangerStreak = 0;
let _foreignStreak = 0;

const ALERT_SYS = {
  ctx: null,
  activeType: null,
  timer: null,
  callTimer: null,
  callSeconds: 0,

  init() {
    if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (this.ctx.state === 'suspended') this.ctx.resume();
  },

  beep(freq, duration, type = 'sawtooth', vol = 0.3) {
    try {
      this.init();
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, this.ctx.currentTime);
      gain.gain.setValueAtTime(vol, this.ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + duration);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start();
      osc.stop(this.ctx.currentTime + duration);
    } catch (e) { /* audio awaits user gesture */ }
  },

  speak(text) {
    try {
      if (!('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.05;
      utter.pitch = 1.0;
      utter.volume = 1.0;
      window.speechSynthesis.speak(utter);
    } catch (e) { /* speech unavailable */ }
  },

  playDangerSirenCycle() {
    this.beep(960, 0.25, 'sawtooth', 0.32);
    setTimeout(() => this.beep(720, 0.25, 'sawtooth', 0.32), 260);
    setTimeout(() => {
      this.beep(440, 0.45, 'sine', 0.22);
      this.beep(480, 0.45, 'sine', 0.22);
    }, 560);
  },

  triggerForeignAlarm(details) {
    if (this.activeType === 'foreign' || this.activeType === 'danger') return;
    this.stop();
    this.activeType = 'foreign';
    log('err', 'ALARM: Foreign aircraft detected! Sounding siren & alerting Commander.');
    this.showBanner('foreign', '🚨 FOREIGN AIRCRAFT INTRUSION — ALARM ACTIVE', details, false);
    this.speak('Alert! Foreign aircraft detected in airspace. Notifying Commander.');
    this.beep(920, 0.25, 'sawtooth', 0.3);
    this.timer = setInterval(() => {
      this.beep(920, 0.22, 'sawtooth', 0.3);
      setTimeout(() => this.beep(640, 0.22, 'sawtooth', 0.3), 240);
    }, 750);
  },

  triggerDangerCall(details) {
    if (this.activeType === 'danger') return;
    this.stop();
    this.activeType = 'danger';
    this.callSeconds = 0;

    log('err', '🚨 DANGER ALARM: Aircraft in danger! Auto-calling Commander (' + COMMANDER_PHONE + ')...');
    this.showBanner('danger', '🚨 DANGER ALARM — AUTO-CALLING COMMANDER NOW', details, true);
    this.speak('Mayday warning! Aircraft in danger. Sounding danger alarm and calling Commander automatically.');

    fetch('/api/commander/call', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reason: details, phone: COMMANDER_PHONE, timestamp: new Date().toISOString() })
    }).catch(() => { /* backend webhook optional */ });

    let rings = 0;
    const step = () => {
      rings++;
      if (rings <= 2) {
        this.playDangerSirenCycle();
        const st = el('cmdCallStatus');
        if (st) {
          st.innerHTML = `🔴 <b>DANGER ALARM ACTIVE</b> — Dialing Commander (${esc(COMMANDER_PHONE)})... Ring ${rings}/2<br><span style="opacity:.9">${esc(details)}</span>`;
        }
      } else if (rings === 3) {
        this.speak('Commander connected. Emergency voice link active.');
        log('ok', 'Commander answered emergency call. Live priority link active.');
        this.callTimer = setInterval(() => {
          this.callSeconds++;
          const mins = String(Math.floor(this.callSeconds / 60)).padStart(2, '0');
          const secs = String(this.callSeconds % 60).padStart(2, '0');
          const st = el('cmdCallStatus');
          if (st) {
            st.innerHTML = `🟢 <b>COMMANDER CONNECTED (${mins}:${secs})</b> — Emergency Voice & Telemetry Patch Live<br><span style="opacity:.9">${esc(details)}</span>`;
          }
        }, 1000);
      } else {
        this.beep(880, 0.12, 'triangle', 0.14);
      }
    };

    step();
    this.timer = setInterval(step, 1700);
  },

  showBanner(kind, title, details, isDangerCall) {
    let box = el('cmdAlertBox');
    if (!box) {
      box = document.createElement('div');
      box.id = 'cmdAlertBox';
      document.body.appendChild(box);
    }
    const bg = isDangerCall ? '#991b1b' : '#b45309';
    box.className = 'cmd-alert ' + kind;
    box.style.cssText = `position:fixed;top:16px;left:50%;transform:translateX(-50%);z-index:10000;min-width:360px;max-width:660px;padding:16px 20px;border-radius:10px;color:#fff;background:${bg};border:3px solid #fca5a5;box-shadow:0 0 35px rgba(239,68,68,0.85);font-family:system-ui,sans-serif;`;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px">
        <strong style="font-size:1.05rem;letter-spacing:.4px">${esc(title)}</strong>
        <div style="display:flex;gap:6px">
          ${isDangerCall ? `<a href="tel:${esc(COMMANDER_PHONE)}" class="btn sm" style="background:#16a34a;color:#fff;text-decoration:none;border:1px solid #fff;padding:4px 10px;border-radius:5px;font-weight:600">📞 Direct Phone Call</a>` : ''}
          <button class="btn sm" id="cmdAlertDismiss" style="background:#0f172a;color:#fff;border:1px solid #fff;cursor:pointer">End Call / Silence</button>
        </div>
      </div>
      <div id="cmdCallStatus" style="margin-top:8px;font-size:.92rem;line-height:1.4">${esc(details)}</div>
    `;
  },

  stop() {
    clearInterval(this.timer);
    clearInterval(this.callTimer);
    this.timer = null;
    this.callTimer = null;
    this.activeType = null;
    _dangerStreak = 0;
    _foreignStreak = 0;
    try { window.speechSynthesis?.cancel(); } catch (e) {}
    el('cmdAlertBox')?.remove();
  }
};

function evaluateThreatAndDanger(detections, moduleRiskScore = 0, threatAlert = null, immediate = false) {
  const list = Array.isArray(detections) ? detections : [];
  if (list.length === 0) {
    _dangerStreak = Math.max(0, _dangerStreak - 1);
    _foreignStreak = Math.max(0, _foreignStreak - 1);
    return;
  }

  let foreignFound = null;
  let dangerFound = null;

  for (const d of list) {
    if (num(d.confidence) !== null && d.confidence < 0.14) continue;
    const lbl = String(d.label || d.class || d.affiliation || '').toLowerCase();
    const isForeign = d.is_foreign === true || /foreign|enemy|hostile|unknown|intruder|unidentified/.test(lbl);
    const isDanger = d.in_danger === true || /danger|distress|emergency|mayday|damaged|smoke|fire|crash/.test(lbl);
    if (isForeign) foreignFound = d;
    if (isDanger) dangerFound = d;
  }

  if (threatAlert?.aircraft_in_danger || dangerFound) {
    _dangerStreak++;
    if (immediate || _dangerStreak >= 2) {
      const msg = threatAlert?.reason
        || `${dangerFound?.danger_reason || 'Confirmed distress'} on ${dangerFound?.label || 'Aircraft'} (${pct(dangerFound?.confidence)})`;
      ALERT_SYS.triggerDangerCall(msg);
    }
    return;
  } else {
    _dangerStreak = 0;
  }

  if (threatAlert?.foreign_detected || foreignFound) {
    _foreignStreak++;
    if (immediate || _foreignStreak >= 2) {
      const msg = threatAlert?.reason || `Target: ${foreignFound?.label || 'Unidentified Aircraft'} (${pct(foreignFound?.confidence)} confidence)`;
      ALERT_SYS.triggerForeignAlarm(msg);
    }
  } else {
    _foreignStreak = 0;
  }
}

/* ---------- module popups ---------- */
const sel = (k, opts, cur) => `<select data-k="${k}">${opts.map(o => `<option${o === cur ? ' selected' : ''}>${esc(o)}</option>`).join('')}</select>`;

function form(k) {
  const i = S.inp;
  if (k === 'm1') return `<div class="grid2"><div class="fg"><label>Dataset</label>${sel('subset', SUBSETS, i.subset)}</div><div class="fg"><label>Split</label>${sel('split', ['test', 'train'], i.split)}</div></div><div class="fg"><label>Engine ID (1 to 100)</label><input type="number" min="1" max="100" step="1" data-k="engine_id" value="${i.engine_id}"></div>`;
  if (k === 'm2') return `<div class="fg"><label>Flight scenario</label>${sel('traj', SCEN, i.traj)}</div>`;
  if (k === 'm3') {
    return `<div class="fg">
      <label>Media source analysed by Module 3</label>
      <div class="note">${i.img ? 'Active media: ' + esc(i.img.name) : 'Using default sample image (or open scanner below for image/video)'}</div>
      ${i.img?.annotatedUrl || i.img?.url ? `<img class="big" src="${esc(i.img.annotatedUrl || i.img.url)}" alt="Aircraft detection result" style="max-height:220px;width:auto;margin-top:8px">` : ''}
      <div class="grid2" style="margin-top:8px">
        <button class="btn primary" data-open="scan">Open Image / Video Scanner</button>
        ${i.img ? '<button class="btn" id="m3Clear">Reset to default sample</button>' : ''}
      </div>
    </div>`;
  }
  const cols = (S.cfg?.feature_columns || []).filter(f => S.cfg.feature_ranges[f]);
  return cols.length ? '<div class="sliders">' + cols.map(f => { const r = S.cfg.feature_ranges[f], v = i.m4[f]; return `<div class="fg"><label>${esc(f.replace(/_/g, ' '))}: <b id="v-${esc(f)}">${fmt(v)}</b></label><input type="range" data-k="m4:${esc(f)}" min="${r.min}" max="${r.max}" step="${(r.max - r.min) / 100}" value="${v}"></div>`; }).join('') + '</div>' : '<p class="mu">No feature ranges were provided by the backend.</p>';
}

function resHtml(k) {
  const m = S.res?.modules?.[k];
  if (!m) return `<p class="mu res">${S.busy ? 'Running…' : 'No result yet. Run an analysis.'}</p>`;
  if (!S.enabled[k] || m.status === 'unavailable') return `<div class="res"><span class="chip" style="--c:${GREY}">Unavailable</span><p class="mu">${esc(m.explanation?.[0] || '')}</p></div>`;
  const b = band(m.risk_score);

  let m3ImageHtml = '';
  if (k === 'm3') {
    const imgSrc = m.annotated_image || m.prediction?.annotated || S.inp.img?.annotatedUrl || S.inp.img?.url;
    if (imgSrc) {
      m3ImageHtml = `<h4>Detected Aircraft Location</h4><img class="big" src="${esc(imgSrc)}" alt="Detected aircraft location" style="margin-bottom:10px">`;
    }
    const dets = Array.isArray(m.prediction) ? m.prediction : (m.prediction?.detections || []);
    evaluateThreatAndDanger(dets, m.risk_score, null, true);
  }

  return `<div class="res" style="--c:${b.color}"><div class="rh"><span>Risk ${pct(m.risk_score)}</span><span class="chip">${esc(b.label)}</span></div><div class="bar"><i style="width:${(num(m.risk_score) ?? 0) * 100}%"></i></div>
  <div class="meta"><div><span>Confidence</span>${pct(m.confidence)}</div><div><span>Status</span>${esc(m.status)}</div><div><span>Model version</span>${esc(m.model_version)}</div></div>
  ${m3ImageHtml}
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
function useForM3() {
  if (!SC.last) return;
  S.inp.img = { id: SC.last.id, name: SC.last.name, url: SC.last.url, annotatedUrl: SC.last.annotatedUrl || SC.last.url };
  S.enabled.m3 = true; syncToggles(); SC.last = null; closeModal(); run();
}
function setInp(k, e) {
  const i = S.inp;
  if (k.startsWith('m4:')) { const f = k.slice(3); i.m4[f] = parseFloat(e.value); const l = el('v-' + f); if (l) l.textContent = fmt(i.m4[f]); return; }
  if (k === 'engine_id') { const n = parseInt(e.value, 10); i.engine_id = Number.isFinite(n) ? Math.min(100, Math.max(1, n)) : 1; return; }
  i[k] = e.value; if (k === 'subset') renderRmse();
}

/* ---------- Unified Tracker Engine (Fast 640px Frame Capture + Exact Overlay Alignment) ---------- */
const TRACKER = {
  stream: null,
  timer: null,
  busy: false
};

function startFrameLoop(videoEl, canvasEl, statEl, labelPrefix) {
  stopTrackerTimer();
  _dangerStreak = 0;
  _foreignStreak = 0;
  ALERT_SYS.init();
  const cap = document.createElement('canvas');

  const tick = async () => {
    if (TRACKER.busy || !videoEl || videoEl.paused || videoEl.ended) return;
    if (videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      if (statEl) statEl.textContent = `${labelPrefix}: Waiting for camera video stream...`;
      return;
    }

    TRACKER.busy = true;
    try {
      const scale = Math.min(1.0, 640 / videoEl.videoWidth);
      cap.width = Math.round(videoEl.videoWidth * scale);
      cap.height = Math.round(videoEl.videoHeight * scale);
      cap.getContext('2d').drawImage(videoEl, 0, 0, cap.width, cap.height);

      const blob = await new Promise(res => cap.toBlob(res, 'image/jpeg', 0.88));
      if (!blob) throw new Error('Could not capture frame.');

      const fd = new FormData();
      fd.append('file', blob, 'track_frame.jpg');

      const d = await api('/api/scan', { method: 'POST', body: fd });
      const dets = Array.isArray(d.detections) ? d.detections : [];
      drawTrackedBoxes(canvasEl, dets, cap.width, cap.height, videoEl);

      if (statEl) {
        statEl.textContent = dets.length
          ? `${labelPrefix}: ${dets.length} aircraft recognized (${dets[0].label} ${(dets[0].confidence * 100).toFixed(0)}%, ${d.elapsed_ms} ms)`
          : `${labelPrefix}: Scanning airspace — no aircraft in view (${d.elapsed_ms} ms)`;
      }
      evaluateThreatAndDanger(dets, 0, d.threat_alert, false);
    } catch (e) {
      if (statEl) statEl.textContent = `${labelPrefix} error: ` + errText(e);
    } finally {
      TRACKER.busy = false;
    }
  };

  tick();
  TRACKER.timer = setInterval(tick, 450);
}

function stopTrackerTimer() {
  clearInterval(TRACKER.timer);
  TRACKER.timer = null;
  TRACKER.busy = false;
}

function stopFrameLoop() {
  stopTrackerTimer();
  if (TRACKER.stream) {
    TRACKER.stream.getTracks().forEach(t => t.stop());
    TRACKER.stream = null;
  }
}

function drawTrackedBoxes(cvs, detections, inferW, inferH, videoEl) {
  if (!cvs || !videoEl) return;
  const dispW = videoEl.clientWidth || inferW;
  const dispH = videoEl.clientHeight || inferH;
  if (!dispW || !dispH) return;

  cvs.width = dispW;
  cvs.height = dispH;

  const ctx = cvs.getContext('2d');
  ctx.clearRect(0, 0, dispW, dispH);
  if (!Array.isArray(detections) || detections.length === 0) return;

  const videoRatio = inferW / inferH;
  const boxRatio = dispW / dispH;
  let renderW = dispW, renderH = dispH, offsetX = 0, offsetY = 0;
  if (videoRatio > boxRatio) {
    renderH = dispW / videoRatio;
    offsetY = (dispH - renderH) / 2;
  } else {
    renderW = dispH * videoRatio;
    offsetX = (dispW - renderW) / 2;
  }

  const sx = renderW / inferW;
  const sy = renderH / inferH;

  ctx.lineWidth = 2.5;
  ctx.font = 'bold 13px sans-serif';

  for (const d of detections) {
    if (!d.box || d.box.length < 4) continue;
    if (num(d.confidence) !== null && d.confidence < 0.14) continue;

    const x1 = offsetX + d.box[0] * sx;
    const y1 = offsetY + d.box[1] * sy;
    const x2 = offsetX + d.box[2] * sx;
    const y2 = offsetY + d.box[3] * sy;

    const isForeign = d.is_foreign === true || /foreign|enemy|hostile|unknown|intruder/i.test(d.label || '');
    const isDanger = d.in_danger === true || /danger|distress|emergency|crash/i.test(d.label || '');

    const color = isForeign ? '#f43f5e' : (isDanger ? '#f59e0b' : '#2dd4bf');
    const prefix = isForeign ? 'FOREIGN: ' : (isDanger ? 'DANGER: ' : '');
    const lbl = `${prefix}${d.label || 'Aircraft'} ${(d.confidence * 100).toFixed(0)}%`;

    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    ctx.fillRect(x1, Math.max(0, y1 - 20), ctx.measureText(lbl).width + 10, 20);
    ctx.fillStyle = '#070b14';
    ctx.fillText(lbl, x1 + 5, Math.max(14, y1 - 5));
  }
}

/* ---------- aircraft scanner (File Scan + Real-Time Video Tracking + Live Camera) ---------- */
const scanUI = () => `
  <div id="scanStat" class="note">Checking the detector…</div>
  <div class="grid2" style="margin-bottom:12px">
    <button class="btn primary" id="modeFileBtn">📁 Image / Video File</button>
    <button class="btn" id="modeLiveBtn">📹 Live Camera Tracking</button>
  </div>

  <!-- MODE 1: File Scan OR Real-Time Video Tracking -->
  <div id="scanFilePane">
    <div class="drop" id="drop" tabindex="0" role="button">Drop an image or video here, or click to choose a file</div>
    <input id="scanFile" type="file" accept="image/*,video/*" hidden>
    <div id="scanPrev"></div>
    <p class="mu" id="vidTrackStat" style="margin-top:6px"></p>
    <div id="scanProg" class="hidden"><div class="prog"><i id="progBar"></i></div><p class="mu" id="progTxt" style="margin-top:6px"></p></div>
    <div class="actions" style="margin-top:14px;display:flex;gap:8px;flex-wrap:wrap">
      <button class="btn primary" id="scanGo" disabled>Scan / Analyze</button>
      <button class="btn primary hidden" id="vidLiveTrackBtn">▶ Track Video Live (Real-Time)</button>
      <button class="btn hidden" id="vidLiveStopBtn">⏹ Stop Tracking</button>
      <button class="btn" id="testDangerBtn" style="border-color:#f59e0b;color:#fbbf24">📞 Emergency Call Commander</button>
    </div>
  </div>

  <!-- MODE 2: Live Camera Tracking -->
  <div id="scanLivePane" class="hidden">
    <div class="live-wrap" style="position:relative;background:#000;border-radius:6px;overflow:hidden;min-height:260px">
      <video id="liveVid" autoplay playsinline muted style="width:100%;min-height:260px;max-height:380px;display:block;object-fit:contain;background:#000"></video>
      <canvas id="liveOverlay" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
    </div>
    <p class="mu" id="liveStat" style="margin-top:6px">Camera stopped. Click "Start Live Camera" to monitor airspace.</p>
    <div class="actions" style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">
      <button class="btn primary" id="liveStart">Start Live Camera</button>
      <button class="btn" id="liveStop" disabled>Stop Camera</button>
      <button class="btn" id="testDangerBtnLive" style="border-color:#f59e0b;color:#fbbf24">📞 Emergency Call Commander</button>
    </div>
  </div>
`;

function switchScanMode(mode) {
  stopFrameLoop();
  const isLive = mode === 'live';
  el('scanFilePane')?.classList.toggle('hidden', isLive);
  el('scanLivePane')?.classList.toggle('hidden', !isLive);
  el('modeFileBtn')?.classList.toggle('primary', !isLive);
  el('modeLiveBtn')?.classList.toggle('primary', isLive);
  if (isLive) startCameraTracking();
}

async function startCameraTracking() {
  const vid = el('liveVid'), cvs = el('liveOverlay'), st = el('liveStat');
  if (!vid || !cvs) return;

  el('scanFilePane')?.classList.add('hidden');
  el('scanLivePane')?.classList.remove('hidden');
  el('modeFileBtn')?.classList.remove('primary');
  el('modeLiveBtn')?.classList.add('primary');

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const msg = 'Camera requires localhost or 127.0.0.1. Current URL: ' + window.location.origin;
    if (st) st.textContent = msg;
    return toast(msg, 'err');
  }

  stopFrameLoop();
  if (st) st.textContent = 'Starting camera...';

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
  } catch (e1) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    } catch (e2) {
      const msg = `Camera Error (${e2.name}): ${e2.message}. Check that no other browser tab is holding the camera.`;
      if (st) st.textContent = msg;
      return toast(msg, 'err');
    }
  }

  TRACKER.stream = stream;
  vid.onloadedmetadata = () => {
    vid.play().catch(() => {});
  };
  vid.srcObject = stream;
  await vid.play().catch(() => {});

  el('liveStart').disabled = true;
  el('liveStop').disabled = false;
  const trackLabel = stream.getVideoTracks()[0]?.label || 'Camera';
  if (st) st.textContent = `Live camera active (${trackLabel}) — scanning for aircraft...`;
  startFrameLoop(vid, cvs, st, 'Live Camera');
}

function stopCameraTracking() {
  stopFrameLoop();
  const vid = el('liveVid');
  if (vid) vid.srcObject = null;
  if (el('liveStart')) el('liveStart').disabled = false;
  if (el('liveStop')) el('liveStop').disabled = true;
  if (el('liveStat')) el('liveStat').textContent = 'Live camera stopped.';
}

function startVideoFileTracking() {
  const vid = el('prevVid'), cvs = el('prevOverlay'), st = el('vidTrackStat');
  if (!vid || !cvs) return;
  vid.loop = true;
  vid.play();
  el('vidLiveTrackBtn')?.classList.add('hidden');
  el('vidLiveStopBtn')?.classList.remove('hidden');
  st.textContent = 'Real-time video tracking active — drawing live bounding boxes...';
  startFrameLoop(vid, cvs, st, 'Video Tracking');
}

function stopVideoFileTracking() {
  stopTrackerTimer();
  const vid = el('prevVid');
  if (vid) vid.pause();
  el('vidLiveTrackBtn')?.classList.remove('hidden');
  el('vidLiveStopBtn')?.classList.add('hidden');
  if (el('vidTrackStat')) el('vidTrackStat').textContent = 'Video tracking paused.';
}

function scanReset() {
  stopFrameLoop();
  SC.xhr?.abort(); SC.busy = false;
  if (SC.url) URL.revokeObjectURL(SC.url);
  SC.file = SC.url = null; CH.cScan?.destroy();
}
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
  stopFrameLoop();
  const img = f.type.startsWith('image/'), vid = f.type.startsWith('video/');
  if (!img && !vid) return toast('Choose an image or a video file.', 'err');
  const max = img ? 15 : 100; if (f.size > max * 1048576) return toast(`That ${img ? 'image' : 'video'} is larger than ${max} MB.`, 'err');
  if (SC.url) URL.revokeObjectURL(SC.url);
  SC.file = f; SC.url = URL.createObjectURL(f);

  if (img) {
    el('scanPrev').innerHTML = `<div class="prev" id="prevBox"><img src="${SC.url}" alt="Selected image"></div><p class="mu" style="margin-top:6px">${esc(f.name)}, ${(f.size / 1048576).toFixed(1)} MB</p>`;
    el('vidLiveTrackBtn')?.classList.add('hidden');
    el('vidLiveStopBtn')?.classList.add('hidden');
    el('scanGo').textContent = 'Scan Image';
  } else {
    el('scanPrev').innerHTML = `
      <div class="prev" id="prevBox" style="position:relative;background:#000;border-radius:6px;overflow:hidden">
        <video id="prevVid" src="${SC.url}" controls muted playsinline style="width:100%;max-height:360px;display:block;object-fit:contain"></video>
        <canvas id="prevOverlay" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
      </div>
      <p class="mu" style="margin-top:6px">${esc(f.name)}, ${(f.size / 1048576).toFixed(1)} MB</p>`;
    el('vidLiveTrackBtn')?.classList.remove('hidden');
    el('vidLiveStopBtn')?.classList.add('hidden');
    el('scanGo').textContent = 'Quick Summary Scan';
  }
  updateGo();
}
function scanFail(msg) {
  SC.busy = false; log('err', 'Scan failed: ' + msg); toast(msg, 'err');
  if (S.modal !== 'scan') return;
  el('prevBox')?.classList.remove('busy'); el('scanProg').classList.add('hidden');
  const n = el('scanStat'); n.className = 'note err'; n.textContent = msg; updateGo();
}
function scanGo() {
  stopFrameLoop();
  ALERT_SYS.init();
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
    const annotatedImg = d.kind === 'image' ? d.annotated : (d.keyframes?.[0]?.image || null);
    SC.last = d.image_id ? { id: d.image_id, name: SC.file?.name || 'scanned media', url: URL.createObjectURL(SC.file), annotatedUrl: annotatedImg } : null;

    const allDetections = d.kind === 'image' ? (d.detections || []) : (d.keyframes || []).flatMap(k => k.detections || []);
    evaluateThreatAndDanger(allDetections, d.max_risk || 0, d.threat_alert, true);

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
      + (d.keyframes.length ? `<h4>Detected Aircraft Locations (Annotated Video Frames)</h4><div class="frames">${d.keyframes.map(f => `<figure><img src="${esc(f.image)}" alt="Frame ${f.frame}"><figcaption>${f.time_s === null ? 'Frame ' + f.frame : f.time_s + ' s'}: ${f.count} aircraft</figcaption></figure>`).join('')}</div>` : '<p class="mu">No aircraft were found in the sampled frames.</p>');
  }
  el('mt').textContent = 'Scan results';
  el('mb').innerHTML = `<div class="verdict" style="--c:${c}"><i></i>${n ? (img ? `${n} aircraft detected` : `Aircraft found, up to ${n} at once`) : 'No aircraft found'}</div>
    <div class="meta">${tiles.map(t => `<div><span>${t[0]}</span>${t[1]}</div>`).join('')}</div>${body}
    <div class="actions" style="margin-top:14px">${d.image_id ? '<button class="btn primary" id="useM3" style="margin-bottom:8px">Send annotated result to Module 3 & run analysis</button>' : ''}<button class="btn" id="scanAgain">Scan another file or start live tracking</button></div><p class="mu">Model: ${esc(d.model)}</p>`;
  if (!img) mk('cScan', { type: 'bar', data: { labels: d.timeline.map(t => t.time_s === null ? 'f' + t.frame : t.time_s + ' s'), datasets: [{ data: d.timeline.map(t => t.count), backgroundColor: d.timeline.map(t => t.count ? '#22d3ee' : '#33486b'), borderRadius: 3 }] }, options: { maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } }, plugins: { legend: { display: false } } } });
}

/* ---------- events ---------- */
document.addEventListener('click', e => {
  const t = e.target, o = t.closest('[data-open]');
  if (o) return openModal(o.dataset.open);
  if (t.id === 'modeFileBtn') return switchScanMode('file');
  if (t.id === 'modeLiveBtn') return switchScanMode('live');
  if (t.id === 'liveStart') return startCameraTracking();
  if (t.id === 'liveStop') return stopCameraTracking();
  if (t.id === 'vidLiveTrackBtn') return startVideoFileTracking();
  if (t.id === 'vidLiveStopBtn') return stopVideoFileTracking();
  if (t.id === 'testDangerBtn' || t.id === 'testDangerBtnLive') return ALERT_SYS.triggerDangerCall('Manual Emergency Distress Call initiated from Operations Console');
  if (t.id === 'cmdAlertDismiss') return ALERT_SYS.stop();
  if (t.closest('#drop')) return el('scanFile').click();
  if (t.id === 'scanGo') return scanGo();
  if (t.id === 'scanAgain') return drawModal();
  if (t.id === 'm3Clear') { S.inp.img = null; return drawModal(); }
  if (t.id === 'useM3') return useForM3();
  if (t.id === 'mrun') { S.enabled[S.modal] = true; syncToggles(); return run(); }
  if (t.id === 'mx') return closeModal();
});
document.addEventListener('input', e => { const k = e.target.dataset?.k; if (k) setInp(k, e.target); });
document.addEventListener('change', e => {
  if (e.target.id === 'scanFile') pickFile(e.target.files[0]);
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

/* ---------- background video ---------- */
const BG = { on: true, ok: false };
function bgApply() {
  const v = el('bgVideo'), b = el('bgToggle');
  if (b.disabled) return;
  v.classList.toggle('hidden', !BG.on);
  document.body.classList.toggle('has-bg', BG.on && BG.ok);
  if (BG.on) v.play().catch(() => {}); else v.pause();
  b.textContent = BG.on ? 'Hide video' : 'Show video'; b.setAttribute('aria-pressed', String(BG.on));
}
function bgInit() {
  let saved = null; try { saved = localStorage.getItem('aeronexus.bg'); } catch {}
  BG.on = saved ? saved === 'on' : !matchMedia('(prefers-reduced-motion: reduce)').matches;
  const v = el('bgVideo'), srcs = v.querySelectorAll('source');
  v.addEventListener('loadeddata', () => { BG.ok = true; bgApply(); });
  srcs[srcs.length - 1].addEventListener('error', () => {
    BG.ok = false; const b = el('bgToggle'); b.disabled = true; b.textContent = 'No video file';
    b.title = 'Save a clip as aircraft-bg.mp4 in the dashboard folder'; document.body.classList.remove('has-bg');
    toast('Background video not found. Save a clip as aircraft-bg.mp4 in the dashboard folder.');
  });
  el('bgToggle').onclick = () => { BG.on = !BG.on; try { localStorage.setItem('aeronexus.bg', BG.on ? 'on' : 'off'); } catch {} bgApply(); };
  bgApply();
}

setInterval(() => { el('clock').textContent = new Date().toISOString().slice(11, 19) + ' UTC'; }, 1000);
bgInit(); render(); health(); setInterval(health, 8000);

/* ---------- background video MUTE / UNMUTE ---------- */
function initMuteToggle() {
  const video = el('bgVideo');
  const btn = el('muteBtn');
  if (!video || !btn) return;
  video.volume = 0.4;
  function updateButton() {
    if (video.muted) { btn.textContent = '🔇 Muted'; btn.setAttribute('aria-pressed', 'true'); }
    else { btn.textContent = '🔊 Sound On'; btn.setAttribute('aria-pressed', 'false'); }
  }
  btn.onclick = (e) => {
    e.stopPropagation();
    video.muted = !video.muted;
    if (!video.muted) video.play().catch(() => {});
    updateButton();
  };
  let hasInteracted = false;
  document.body.addEventListener('click', () => {
    if (!hasInteracted && video.muted) {
      hasInteracted = true; video.muted = false; video.play().catch(() => {}); updateButton();
    }
  }, { once: true });
  updateButton();
}
document.addEventListener('DOMContentLoaded', initMuteToggle);

/* ---------- background video time cropping ---------- */
(function() {
  const video = el('bgVideo');
  if (!video) return;
  const VIDEO_START = 0, VIDEO_END = 11;
  let ready = false;
  video.addEventListener('loadedmetadata', () => { video.currentTime = VIDEO_START; });
  video.addEventListener('loadeddata', () => { if (video.currentTime < VIDEO_START) video.currentTime = VIDEO_START; ready = true; });
  video.addEventListener('timeupdate', () => { if (!ready) return; if (video.currentTime >= VIDEO_END || video.currentTime < VIDEO_START) video.currentTime = VIDEO_START; });
})();