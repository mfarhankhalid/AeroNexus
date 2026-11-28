(() => {
  "use strict";

  const api = {
    post: (path, body) => fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(r => r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))),
  };

  // Chart instances
  let charts = {};

  const initCharts = () => {
    const ctx1 = document.getElementById('m1-metrics-canvas')?.getContext('2d');
    if (ctx1) charts.m1 = new Chart(ctx1, { type: 'bar', data: { labels: [], datasets: [] }, options: { responsive: true, maintainAspectRatio: false } });

    const ctx2 = document.getElementById('m2-altitude-canvas')?.getContext('2d');
    if (ctx2) charts.m2 = new Chart(ctx2, { type: 'line', data: { labels: [], datasets: [] }, options: { responsive: true, maintainAspectRatio: false } });

    const ctx3 = document.getElementById('m3-class-canvas')?.getContext('2d');
    if (ctx3) charts.m3 = new Chart(ctx3, { type: 'pie', data: { labels: [], datasets: [] }, options: { responsive: true, maintainAspectRatio: false } });

    const ctx4 = document.getElementById('m4-parameter-canvas')?.getContext('2d');
    if (ctx4) charts.m4 = new Chart(ctx4, { type: 'radar', data: { labels: [], datasets: [] }, options: { responsive: true, maintainAspectRatio: false } });
  };

  const updateCharts = (data) => {
    // Basic example: update M1 chart
    if (charts.m1) {
      charts.m1.data.labels = ['M1 Model A', 'M1 Model B'];
      charts.m1.data.datasets = [{ label: 'RMSE', data: [Math.random()*0.1, Math.random()*0.1], backgroundColor: '#10b981' }];
      charts.m1.update();
    }
    // Similar updates for other charts...
  };

  const logFusion = (msg, type = 'info') => {
    const feed = document.getElementById("fusion-log");
    if (!feed) return;
    const el = document.createElement('div');
    el.className = `mb-2 text-xs mono border-l-2 pl-2 pb-2 border-b ${type === 'error' ? 'border-l-red-500' : 'border-l-teal-500'}`;
    el.innerHTML = `[${new Date().toLocaleTimeString()}] ${msg}`;
    feed.prepend(el);
  };

  const initRadar = () => {
    const canvas = document.getElementById('radarCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let angle = 0;
    const draw = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.strokeStyle = '#2dd4bf'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(canvas.width/2, 0); ctx.lineTo(canvas.width/2, canvas.height);
        ctx.moveTo(0, canvas.height/2); ctx.lineTo(canvas.width, canvas.height/2);
        ctx.stroke();
        angle += 0.05;
        requestAnimationFrame(draw);
    };
    draw();
  };

  const refreshPrediction = async () => {
    try {
      const resp = await api.post("/api/predict", {
        subset: document.getElementById("subset-select")?.value || "FD001",
        engine_id: parseInt(document.getElementById("engine-slider")?.value || "1", 10),
        traj_scenario: document.getElementById("traj-select")?.value || "Normal Corridor",
        recog_view: document.getElementById("recog-select")?.value || "Clear Apron View",
        enabled: { m1: true, m2: true, m3: true, m4: true }
      });

      const fusion = resp.fusion || {};
      const score = (fusion.fused_risk_score ?? 0.2) * 100;
      document.getElementById('engagement-score').innerText = Math.floor(100 - score);
      document.getElementById('engagement-gauge').style.strokeDashoffset = 283 - (283 * ((100 - score) / 100));

      updateCharts(resp);
      logFusion(`Prediction synced. Fused risk: ${score.toFixed(1)}%`);
    } catch (e) {
      logFusion("Error: " + e.message, 'error');
    }
  };

  const initUI = () => {
    document.querySelectorAll('.tab').forEach(t => {
      t.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach(btn => btn.setAttribute('aria-selected', 'false'));
        document.querySelectorAll('.tab-panel').forEach(p => p.hidden = true);
        t.setAttribute('aria-selected', 'true');
        document.getElementById(`panel-${t.dataset.tab}`).hidden = false;
      });
    });

    document.getElementById("sidebar-toggle")?.addEventListener("click", () => document.getElementById("control-panel")?.classList.toggle("hidden"));
    document.getElementById("sidebar-close")?.addEventListener("click", () => document.getElementById("control-panel")?.classList.add("hidden"));
    ["subset-select", "traj-select", "recog-select", "toggle-m1", "toggle-m2", "toggle-m3", "toggle-m4"].forEach(id => {
      document.getElementById(id)?.addEventListener("change", refreshPrediction);
    });
    document.getElementById("engine-slider")?.addEventListener("input", (e) => {
        document.getElementById("engine-value").textContent = e.target.value;
        refreshPrediction();
    });

    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        refreshPrediction();
        logFusion(`Preset loaded: ${btn.textContent}`);
      });
    });
  };

  const boot = async () => {
    initUI();
    initRadar();
    initCharts();
    setInterval(() => {
      const clock = document.getElementById('clock');
      if (clock) clock.innerText = new Date().toISOString().split('T')[1].split('.')[0] + " Z";
    }, 1000);
    await refreshPrediction();
    logFusion("System initialized.", "success");
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
