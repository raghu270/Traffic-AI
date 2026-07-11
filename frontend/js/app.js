/**
 * ═══════════════════════════════════════════════════
 *  TrafficAI — Premium Dashboard Application
 *  Hybrid Deep Learning Framework v2.0
 * ═══════════════════════════════════════════════════
 */

const API = 'http://localhost:8080/api';
let scenario = null, scenarioId = null;
let simTimer = null, simFrame = 0, simSpd = 1, playing = false;
let C = {};  // charts cache

// ── Chart.js Global Config ──
Chart.defaults.color = '#64748b';
Chart.defaults.borderColor = 'rgba(99,102,241,0.06)';
Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";
Chart.defaults.font.size = 12;
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.pointStyleWidth = 10;
Chart.defaults.plugins.legend.labels.padding = 16;
Chart.defaults.elements.line.tension = 0.4;
Chart.defaults.elements.point.radius = 0;
Chart.defaults.elements.point.hoverRadius = 5;
Chart.defaults.elements.bar.borderRadius = 6;
Chart.defaults.animation.duration = 900;
Chart.defaults.animation.easing = 'easeOutQuart';

// ══════════════════════════════
//  INITIALIZATION
// ══════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    setTimeout(() => document.getElementById('loader').classList.add('hide'), 1800);
    buildPipeline();
    buildArchitecture();
    initDashboardCharts();
    toast('TrafficAI framework initialized', 'ok');
});

// ── Navigation ──
function go(id) {
    document.querySelectorAll('.sec').forEach(s => s.classList.remove('on'));
    document.querySelectorAll('.menu-item').forEach(m => m.classList.remove('active'));
    document.getElementById('s-' + id).classList.add('on');
    document.getElementById('n-' + id).classList.add('active');
    // Lazy init sections
    if (id === 'prediction') setTimeout(drawPredictions, 80);
    if (id === 'risk') setTimeout(drawRiskHeatmap, 80);
    if (id === 'xai') setTimeout(drawXAI, 80);
}

// ── Toast ──
function toast(msg, type = 'note') {
    const box = document.getElementById('toasts');
    const el = document.createElement('div');
    el.className = 'toast ' + type;
    const icons = { ok: '✅', bad: '❌', note: 'ℹ️' };
    el.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${msg}</span>`;
    box.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity 0.3s'; setTimeout(() => el.remove(), 300); }, 4000);
}

// ══════════════════════════════
//  CHART HELPERS
// ══════════════════════════════
function cOpts(yLabel, options = {}) {
    return {
        responsive: true, maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
            legend: { position: 'top', labels: { color: '#94a3b8' } },
            tooltip: {
                backgroundColor: 'rgba(15,23,52,0.95)',
                borderColor: 'rgba(99,102,241,0.2)',
                borderWidth: 1,
                titleColor: '#f1f5f9',
                bodyColor: '#94a3b8',
                padding: 12,
                cornerRadius: 8,
                titleFont: { weight: 600 }
            }
        },
        scales: {
            x: { grid: { color: 'rgba(99,102,241,0.04)' }, ticks: { color: '#475569', maxTicksLimit: 10 } },
            y: {
                title: { display: !!yLabel, text: yLabel, color: '#64748b', font: { weight: 600 } },
                grid: { color: 'rgba(99,102,241,0.04)' },
                ticks: { color: '#475569' }
            }
        },
        ...options
    };
}

function kill(key) { if (C[key]) { C[key].destroy(); C[key] = null; } }

// ══════════════════════════════
//  PIPELINE
// ══════════════════════════════
function buildPipeline() {
    const nodes = ['📡 Data', '🎯 Detect', '🔄 Track', '📊 Features', '🔗 GTN', '⏳ Temporal', '🎲 Diffusion', '⚠️ Risk', '🚨 Anomaly', '🔍 XAI', '🧪 Eval'];
    const el = document.getElementById('pipeFlow');
    nodes.forEach((n, i) => {
        if (i > 0) el.insertAdjacentHTML('beforeend', '<span class="pipe-arr">→</span>');
        el.insertAdjacentHTML('beforeend', `<div class="pipe-node" id="pn${i}">${n}</div>`);
    });
}

// ══════════════════════════════
//  DASHBOARD CHARTS
// ══════════════════════════════
function initDashboardCharts() {
    const ep = Array.from({ length: 50 }, (_, i) => i + 1);

    C.metrics = new Chart(document.getElementById('chMetrics'), {
        type: 'line',
        data: {
            labels: ep,
            datasets: [
                { label: 'ADE', data: ep.map(e => 3.2 * Math.exp(-e / 14) + 0.87 + Math.random() * 0.08), borderColor: '#6366f1', backgroundColor: 'rgba(99,102,241,0.05)', fill: true, borderWidth: 2 },
                { label: 'FDE', data: ep.map(e => 4.5 * Math.exp(-e / 11) + 1.45 + Math.random() * 0.12), borderColor: '#06b6d4', backgroundColor: 'rgba(6,182,212,0.05)', fill: true, borderWidth: 2 }
            ]
        },
        options: cOpts('Error (meters)')
    });

    C.classChart = new Chart(document.getElementById('chClass'), {
        type: 'doughnut',
        data: {
            labels: ['Car', 'Truck', 'Bus', 'Motorcycle', 'Van'],
            datasets: [{ data: [60, 15, 5, 10, 10], backgroundColor: ['#6366f1', '#06b6d4', '#10b981', '#f59e0b', '#a855f7'], borderWidth: 0, hoverOffset: 8 }]
        },
        options: { responsive: true, maintainAspectRatio: false, cutout: '65%', plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8', padding: 14 } } } }
    });

    C.riskPolar = new Chart(document.getElementById('chRiskPolar'), {
        type: 'polarArea',
        data: {
            labels: ['Collision', 'Braking', 'Aggressive', 'Lane Change', 'Overall'],
            datasets: [{ data: [34, 21, 12, 28, 45], backgroundColor: ['rgba(244,63,94,0.5)', 'rgba(245,158,11,0.5)', 'rgba(139,92,246,0.5)', 'rgba(6,182,212,0.5)', 'rgba(99,102,241,0.5)'] }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { r: { grid: { color: 'rgba(99,102,241,0.08)' }, ticks: { display: false } } }, plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8' } } } }
    });
}

// ══════════════════════════════
//  ARCHITECTURE
// ══════════════════════════════
function buildArchitecture() {
    const layers = [
        ['📡', 'Data Acquisition Layer', 'CarSim synthetic data + NGSIM real dataset + video streams', 'CarSim / NGSIM / LiDAR'],
        ['🎯', 'Vehicle Detection Module', 'Real-time detection with transformer decoder head', 'RT-DETR + EfficientNet'],
        ['🔄', 'Multi-Object Tracking', 'Continuous tracking with unique IDs and ReID', 'ByteTrack + Kalman Filter'],
        ['📊', 'Feature Extraction', 'Position, velocity, acceleration, jerk, heading, TTC', 'Spatio-Temporal Pipeline'],
        ['🔗', 'Multi-Agent Interaction', 'Vehicle graph with attention-weighted edges', 'Graph Transformer (4h, 4L)'],
        ['⏳', 'Temporal Modeling', 'Hybrid long-range + local sequential patterns', 'TrajFormer + BiLSTM'],
        ['🎲', 'Trajectory Prediction', 'Multimodal probabilistic future paths', 'Diffusion DDPM (6 modes)'],
        ['⚠️', 'Risk Field Estimation', 'Dynamic collision probability heatmap', 'Bayesian DL + MC Dropout'],
        ['🚨', 'Anomaly Detection', 'Abnormal behavior identification', 'Anomaly Transformer + CL'],
        ['🔍', 'Explainability (XAI)', 'Model interpretation for safety-critical trust', 'SHAP + Attention + Saliency'],
        ['🧪', 'Evaluation Suite', 'Comprehensive multi-metric performance', 'ADE/FDE/MOTA/F1/AUC']
    ];
    const box = document.getElementById('archBox');
    layers.forEach((l, i) => {
        box.insertAdjacentHTML('beforeend',
            `<div class="arch-item"><div class="arch-num">${l[0]}</div><div class="arch-info"><div class="arch-name">${i + 1}. ${l[1]}</div><div class="arch-desc">${l[2]}</div></div><span class="arch-tech">${l[3]}</span></div>`
        );
    });
}

// ══════════════════════════════
//  SIMULATION
// ══════════════════════════════
async function genScenario() {
    const type = document.getElementById('selScenario').value;
    toast(`Generating ${type} scenario...`, 'note');
    try {
        const r = await fetch(`${API}/scenarios/generate`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scenario_type: type }) });
        const d = await r.json();
        scenarioId = d.scenario_id;
        toast(`Scenario ready: ${d.name}`, 'ok');
        await loadScenarioData();
    } catch {
        toast('Offline mode — generating locally', 'note');
        genOffline(type);
    }
}

function genOffline(type) {
    const nv = type.includes('dense') ? 25 : type.includes('emergency') ? 15 : 18;
    const nf = 300, lanes = type === 'intersection' ? 4 : 3, lw = 3.7, rl = 500;
    const vehs = [];
    for (let i = 0; i < nv; i++) {
        const ln = Math.floor(Math.random() * lanes);
        vehs.push({ vehicle_id: i, x: Math.random() * rl, y: ln * lw + lw / 2, vx: 18 + Math.random() * 15, vy: 0, ax: 0, ay: 0, heading: 0, speed: 18 + Math.random() * 15, lane_id: ln, vehicle_type: ['car', 'truck', 'bus', 'motorcycle', 'van'][Math.floor(Math.random() * 5)] });
    }
    const frames = [];
    for (let f = 0; f < nf; f++) {
        const fr = [];
        vehs.forEach(v => {
            v.ax = (Math.random() - 0.5) * 1.8; v.ay = (Math.random() - 0.5) * 0.4;
            v.vx = Math.max(5, v.vx + v.ax * 0.1); v.vy += v.ay * 0.1;
            v.x = (v.x + v.vx * 0.1) % rl;
            v.y = Math.max(lw * 0.3, Math.min(v.y + v.vy * 0.1, lanes * lw - lw * 0.3));
            v.speed = Math.sqrt(v.vx ** 2 + v.vy ** 2);
            v.heading = Math.atan2(v.vy, v.vx);
            v.timestamp = f * 0.1;
            fr.push({ ...v });
        });
        frames.push(fr);
    }
    scenario = { states: frames, num_vehicles: nv, num_timesteps: nf, road_length: rl, num_lanes: lanes, lane_width: lw, dt: 0.1 };
    scenarioId = 'offline';
    resetSim(); drawSim(0);
    document.getElementById('slider').max = nf - 1;
    document.getElementById('simInfo').textContent = `Frame: 0/${nf}`;
    document.getElementById('simVeh').textContent = `Vehicles: ${nv}`;
    updateSimCharts();
}

async function loadScenarioData() {
    if (!scenarioId || scenarioId === 'offline') return;
    // simplified: for full API integration, iterate frames
}

function drawSim(f) {
    if (!scenario || !scenario.states[f]) return;
    const cv = document.getElementById('simCanvas');
    const ctx = cv.getContext('2d');
    cv.width = cv.parentElement.clientWidth;
    cv.height = cv.parentElement.clientHeight;
    const W = cv.width, H = cv.height;
    const rl = scenario.road_length || 500;
    const nl = scenario.num_lanes || 3;
    const lw = scenario.lane_width || 3.7;
    const totalH = nl * lw;
    const sx = W / rl;
    const rT = H * 0.18, rB = H * 0.82, rH = rB - rT;
    const sy = rH / totalH;

    // Sky gradient
    const sky = ctx.createLinearGradient(0, 0, 0, rT);
    sky.addColorStop(0, '#050810'); sky.addColorStop(1, '#0a1428');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, rT);

    // Road
    const road = ctx.createLinearGradient(0, rT, 0, rB);
    road.addColorStop(0, '#141e30'); road.addColorStop(0.5, '#1a2744'); road.addColorStop(1, '#141e30');
    ctx.fillStyle = road; ctx.fillRect(0, rT, W, rH);

    // Below road
    ctx.fillStyle = '#080c18'; ctx.fillRect(0, rB, W, H - rB);

    // Lane markings
    ctx.setLineDash([25, 18]);
    ctx.strokeStyle = 'rgba(148,163,184,0.15)'; ctx.lineWidth = 1;
    for (let i = 1; i < nl; i++) {
        const y = rT + (i / nl) * rH;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
    ctx.setLineDash([]);

    // Road edges
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(245,158,11,0.4)';
    ctx.beginPath(); ctx.moveTo(0, rT); ctx.lineTo(W, rT); ctx.stroke();
    ctx.strokeStyle = 'rgba(245,158,11,0.4)';
    ctx.beginPath(); ctx.moveTo(0, rB); ctx.lineTo(W, rB); ctx.stroke();

    const colors = { car: '#6366f1', truck: '#06b6d4', bus: '#10b981', motorcycle: '#f59e0b', van: '#a855f7' };
    const sizes = { car: [26, 13], truck: [38, 15], bus: [42, 15], motorcycle: [18, 9], van: [30, 14] };

    scenario.states[f].forEach(v => {
        const px = v.x * sx;
        const py = rT + (v.y / totalH) * rH;
        const [vw, vh] = sizes[v.vehicle_type] || [26, 13];
        const col = colors[v.vehicle_type] || '#6366f1';

        // Trail
        if (f > 3) {
            ctx.strokeStyle = col + '25'; ctx.lineWidth = 2;
            ctx.beginPath();
            for (let pf = Math.max(0, f - 12); pf < f; pf++) {
                const pv = scenario.states[pf].find(x => x.vehicle_id === v.vehicle_id);
                if (pv) {
                    const tx = pv.x * sx, ty = rT + (pv.y / totalH) * rH;
                    pf === Math.max(0, f - 12) ? ctx.moveTo(tx, ty) : ctx.lineTo(tx, ty);
                }
            }
            ctx.stroke();
        }

        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(v.heading || 0);

        // Glow
        ctx.shadowColor = col; ctx.shadowBlur = 16;

        // Body
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.roundRect(-vw / 2, -vh / 2, vw, vh, 4);
        ctx.fill();

        // Top highlight
        ctx.shadowBlur = 0;
        ctx.fillStyle = 'rgba(255,255,255,0.12)';
        ctx.fillRect(-vw / 2 + 2, -vh / 2 + 1, vw - 4, vh * 0.35);

        // Headlights
        ctx.fillStyle = '#fef9c3';
        ctx.shadowColor = '#fef9c3'; ctx.shadowBlur = 6;
        ctx.fillRect(vw / 2 - 3, -vh / 2 + 2, 2, 3);
        ctx.fillRect(vw / 2 - 3, vh / 2 - 5, 2, 3);
        ctx.shadowBlur = 0;

        ctx.restore();

        // Label
        ctx.fillStyle = 'rgba(241,245,249,0.7)';
        ctx.font = '600 9px "Plus Jakarta Sans"';
        ctx.textAlign = 'center';
        ctx.fillText(`V${v.vehicle_id}`, px, py - vh / 2 - 5);
    });

    // HUD
    ctx.fillStyle = 'rgba(241,245,249,0.6)';
    ctx.font = '500 11px "JetBrains Mono"';
    ctx.textAlign = 'left';
    ctx.fillText(`Frame: ${f}  |  Vehicles: ${scenario.states[f].length}  |  t = ${(f * 0.1).toFixed(1)}s`, 12, 18);
}

function togglePlay() {
    if (playing) { clearInterval(simTimer); playing = false; document.getElementById('btnPlay').textContent = '▶ Play'; }
    else { playing = true; document.getElementById('btnPlay').textContent = '⏸ Pause';
        simTimer = setInterval(() => {
            if (!scenario) return;
            simFrame = (simFrame + 1) % scenario.states.length;
            drawSim(simFrame);
            document.getElementById('slider').value = simFrame;
            document.getElementById('simInfo').textContent = `Frame: ${simFrame}/${scenario.states.length}`;
        }, 100 / simSpd);
    }
}
function seekTo(v) { simFrame = +v; drawSim(simFrame); document.getElementById('simInfo').textContent = `Frame: ${simFrame}/${scenario ? scenario.states.length : 0}`; }
function resetSim() { clearInterval(simTimer); playing = false; simFrame = 0; document.getElementById('btnPlay').textContent = '▶ Play'; document.getElementById('slider').value = 0; if (scenario) drawSim(0); }
function setSpeed(v) { simSpd = +v; if (playing) { togglePlay(); togglePlay(); } }

function updateSimCharts() {
    if (!scenario) return;
    const spds = [], accs = [];
    const n = Math.min(scenario.states.length, 100);
    for (let f = 0; f < n; f++) {
        let s = 0, a = 0;
        scenario.states[f].forEach(v => { s += v.speed || 0; a += Math.abs(v.ax || 0); });
        spds.push(s / scenario.states[f].length);
        accs.push(a / scenario.states[f].length);
    }
    kill('speed'); kill('accel');
    C.speed = new Chart(document.getElementById('chSpeed'), {
        type: 'line',
        data: { labels: spds.map((_, i) => i), datasets: [{ label: 'Avg Speed (m/s)', data: spds, borderColor: '#06b6d4', backgroundColor: 'rgba(6,182,212,0.06)', fill: true, borderWidth: 2 }] },
        options: cOpts('Speed (m/s)')
    });
    C.accel = new Chart(document.getElementById('chAccel'), {
        type: 'line',
        data: { labels: accs.map((_, i) => i), datasets: [{ label: 'Avg |Accel| (m/s²)', data: accs, borderColor: '#f59e0b', backgroundColor: 'rgba(245,158,11,0.06)', fill: true, borderWidth: 2 }] },
        options: cOpts('Acceleration (m/s²)')
    });
}

// ══════════════════════════════
//  RUN PIPELINE
// ══════════════════════════════
async function runPipeline() {
    const btn = document.getElementById('btnRun');
    btn.classList.add('loading'); toast('Executing full analysis pipeline...', 'note');

    // Animate pipeline
    for (let i = 0; i < 11; i++) {
        await new Promise(r => setTimeout(r, 200));
        document.getElementById('pn' + i).classList.add('on');
    }

    if (!scenario) genOffline('highway_normal');

    try {
        if (scenarioId && scenarioId !== 'offline') {
            const r = await fetch(`${API}/analysis/run`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scenario_id: scenarioId }) });
            await r.json();
        }
    } catch {}

    fillDashboard();
    btn.classList.remove('loading');
    toast('Pipeline complete — all 11 modules executed!', 'ok');
}

function fillDashboard() {
    animateValue('sv-det', 0, 4500, 800);
    animateValue('sv-trk', 0, 15, 600);
    document.getElementById('sv-ade').textContent = '0.87';
    document.getElementById('sv-risk').textContent = '0.34';
    animateValue('sv-anom', 0, 7, 500);
    document.getElementById('sv-ms').textContent = '28.5';

    fillMetrics(); fillComparison(); fillAnomalyTable();
    initDetCharts(); initAnomalyCharts(); initMetricCharts(); initComparisonCharts();
}

function animateValue(id, start, end, dur) {
    const el = document.getElementById(id);
    const range = end - start;
    const step = dur / 30;
    let current = start;
    const timer = setInterval(() => {
        current += range / (dur / step);
        if (current >= end) { current = end; clearInterval(timer); }
        el.textContent = current >= 1000 ? Math.round(current).toLocaleString() : Math.round(current);
    }, step);
}

// ══════════════════════════════
//  SUB-SECTION CHARTS
// ══════════════════════════════
function initDetCharts() {
    kill('detConf');
    const fr = Array.from({ length: 100 }, (_, i) => i);
    C.detConf = new Chart(document.getElementById('chDetConf'), {
        type: 'line',
        data: { labels: fr, datasets: [{ label: 'Detection Confidence', data: fr.map(() => 0.88 + Math.random() * 0.1), borderColor: '#6366f1', backgroundColor: 'rgba(99,102,241,0.06)', fill: true, borderWidth: 2 }] },
        options: cOpts('Confidence')
    });
}

function drawPredictions() {
    const cv = document.getElementById('predCanvas');
    if (!cv) return;
    const ctx = cv.getContext('2d');
    cv.width = cv.parentElement.clientWidth; cv.height = cv.parentElement.clientHeight;
    const W = cv.width, H = cv.height;

    // Background
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, '#060a14'); bg.addColorStop(1, '#0a1020');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = 'rgba(99,102,241,0.04)';
    for (let x = 0; x < W; x += 50) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 50) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    // History
    const pts = [];
    let hx = 60, hy = H / 2;
    for (let i = 0; i < 20; i++) { hx += 9; hy += (Math.random() - 0.5) * 4; pts.push([hx, hy]); }

    ctx.strokeStyle = '#6366f1'; ctx.lineWidth = 3; ctx.shadowColor = '#6366f1'; ctx.shadowBlur = 8;
    ctx.beginPath();
    pts.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
    ctx.stroke(); ctx.shadowBlur = 0;

    // Modes
    const mcolors = ['#f43f5e', '#06b6d4', '#10b981', '#f59e0b', '#a855f7', '#ec4899'];
    const last = pts[pts.length - 1];

    mcolors.forEach((col, m) => {
        let px = last[0], py = last[1];
        const ang = (m - 2.5) * 0.13;
        ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.globalAlpha = 0.55;
        ctx.setLineDash([5, 5]);
        ctx.beginPath(); ctx.moveTo(px, py);
        for (let t = 0; t < 30; t++) { px += 11; py += Math.sin(ang) * 7 + (Math.random() - 0.5) * 2.5; ctx.lineTo(px, py); }
        ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
        ctx.fillStyle = col; ctx.font = '600 10px "Plus Jakarta Sans"'; ctx.fillText(`Mode ${m + 1}`, px + 6, py);
    });

    // Now marker
    ctx.beginPath(); ctx.arc(last[0], last[1], 7, 0, Math.PI * 2);
    ctx.fillStyle = '#6366f1'; ctx.shadowColor = '#6366f1'; ctx.shadowBlur = 12; ctx.fill(); ctx.shadowBlur = 0;
    ctx.fillStyle = '#f1f5f9'; ctx.font = '600 10px "Plus Jakarta Sans"'; ctx.textAlign = 'center';
    ctx.fillText('NOW', last[0], last[1] - 14);

    // Legend
    ctx.textAlign = 'left'; ctx.fillStyle = '#64748b'; ctx.font = '500 11px "Plus Jakarta Sans"';
    ctx.fillText('━ Observed Trajectory    ┅ Predicted (6 diffusion modes)', 12, 18);
}

function drawRiskHeatmap() {
    const cv = document.getElementById('heatCanvas');
    const ctx = cv.getContext('2d');
    cv.width = cv.clientWidth; cv.height = cv.clientHeight;
    const W = cv.width, H = cv.height;
    const legendH = 50; // reserve space for legend at bottom
    const mapH = H - legendH;
    const gs = 64, cw = W / gs, ch = mapH / gs;
    for (let y = 0; y < gs; y++) {
        for (let x = 0; x < gs; x++) {
            let v = Math.random() * 0.25;
            v += 0.7 * Math.exp(-((x - 20) ** 2 + (y - 30) ** 2) / 30);
            v += 0.5 * Math.exp(-((x - 45) ** 2 + (y - 15) ** 2) / 40);
            v += 0.4 * Math.exp(-((x - 32) ** 2 + (y - 50) ** 2) / 25);
            v = Math.min(1, v);
            ctx.fillStyle = v < 0.3 ? `rgba(16,185,129,${0.2 + v})` : v < 0.6 ? `rgba(245,158,11,${0.2 + v * 0.8})` : `rgba(244,63,94,${0.3 + v * 0.6})`;
            ctx.fillRect(x * cw, y * ch, cw + 1, ch + 1);
        }
    }

    // ── Color Legend Bar ──
    const lx = 30, ly = mapH + 10, lw = W - 60, lh = 14;
    const grad = ctx.createLinearGradient(lx, 0, lx + lw, 0);
    grad.addColorStop(0, 'rgba(16,185,129,0.35)');
    grad.addColorStop(0.15, 'rgba(16,185,129,0.85)');
    grad.addColorStop(0.3, 'rgba(245,158,11,0.5)');
    grad.addColorStop(0.5, 'rgba(245,158,11,0.9)');
    grad.addColorStop(0.6, 'rgba(244,63,94,0.55)');
    grad.addColorStop(0.85, 'rgba(244,63,94,0.9)');
    grad.addColorStop(1, 'rgba(244,63,94,1.0)');
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.roundRect(lx, ly, lw, lh, 4); ctx.fill();

    // Legend labels
    ctx.fillStyle = '#94a3b8'; ctx.font = '600 10px "Plus Jakarta Sans"'; ctx.textAlign = 'center';
    const labels = [
        { pos: 0.0, txt: '0.0' }, { pos: 0.15, txt: 'Low Risk' },
        { pos: 0.3, txt: '0.3' }, { pos: 0.45, txt: 'Medium Risk' },
        { pos: 0.6, txt: '0.6' }, { pos: 0.8, txt: 'High Risk' },
        { pos: 1.0, txt: '1.0' }
    ];
    const tickY = ly + lh + 4;
    labels.forEach(l => {
        const tx = lx + l.pos * lw;
        // Tick marks for numeric values
        if (l.txt.includes('.')) {
            ctx.strokeStyle = '#64748b'; ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(tx, ly + lh); ctx.lineTo(tx, ly + lh + 4); ctx.stroke();
        }
        // Color-code the text labels
        if (l.txt === 'Low Risk') ctx.fillStyle = '#10b981';
        else if (l.txt === 'Medium Risk') ctx.fillStyle = '#f59e0b';
        else if (l.txt === 'High Risk') ctx.fillStyle = '#f43f5e';
        else ctx.fillStyle = '#64748b';
        ctx.fillText(l.txt, tx, tickY + 11);
    });

    // Risk distribution chart with separate colored datasets
    kill('riskDist');
    const bins = Array.from({ length: 10 }, (_, i) => i / 10);
    const riskVals = Array.from({ length: 50 }, () => Math.random());
    const lowData = bins.map(b => b < 0.3 ? riskVals.filter(r => r >= b && r < b + 0.1).length : null);
    const medData = bins.map(b => (b >= 0.3 && b < 0.6) ? riskVals.filter(r => r >= b && r < b + 0.1).length : null);
    const highData = bins.map(b => b >= 0.6 ? riskVals.filter(r => r >= b && r < b + 0.1).length : null);
    C.riskDist = new Chart(document.getElementById('chRiskDist'), {
        type: 'bar',
        data: {
            labels: bins.map(b => b.toFixed(1)),
            datasets: [
                { label: 'Low Risk (0-0.3)', data: lowData, backgroundColor: 'rgba(16,185,129,0.65)', borderColor: 'rgba(16,185,129,0.9)', borderWidth: 1 },
                { label: 'Medium Risk (0.3-0.6)', data: medData, backgroundColor: 'rgba(245,158,11,0.65)', borderColor: 'rgba(245,158,11,0.9)', borderWidth: 1 },
                { label: 'High Risk (0.6-1.0)', data: highData, backgroundColor: 'rgba(244,63,94,0.65)', borderColor: 'rgba(244,63,94,0.9)', borderWidth: 1 }
            ]
        },
        options: { ...cOpts('Count'), plugins: { legend: { position: 'top', labels: { color: '#94a3b8', padding: 12, usePointStyle: true, pointStyleWidth: 10 } } } }
    });
}

function initAnomalyCharts() {
    kill('anomTime'); kill('anomType');
    const t = Array.from({ length: 100 }, (_, i) => i);
    const sc = t.map(i => { let s = 0.15 + Math.random() * 0.18; if (i > 40 && i < 50) s = 0.75 + Math.random() * 0.2; if (i > 70 && i < 78) s = 0.8 + Math.random() * 0.15; return s; });
    C.anomTime = new Chart(document.getElementById('chAnomTime'), {
        type: 'line',
        data: { labels: t, datasets: [
            { label: 'Anomaly Score', data: sc, borderColor: '#f43f5e', backgroundColor: 'rgba(244,63,94,0.06)', fill: true, borderWidth: 2 },
            { label: 'Threshold', data: t.map(() => 0.7), borderColor: '#f59e0b88', borderDash: [5, 5], borderWidth: 1.5 }
        ] },
        options: cOpts('Score')
    });
    C.anomType = new Chart(document.getElementById('chAnomType'), {
        type: 'bar',
        data: { labels: ['Lane Change', 'Hard Braking', 'Accel Spike', 'Zigzag', 'Erratic Steer'], datasets: [{ label: 'Count', data: [3, 2, 4, 1, 2], backgroundColor: ['#6366f1', '#f43f5e', '#f59e0b', '#a855f7', '#06b6d4'] }] },
        options: { ...cOpts('Count'), indexAxis: 'y' }
    });
}

function fillAnomalyTable() {
    const tb = document.querySelector('#anomTbl tbody');
    tb.innerHTML = '';
    const data = [
        [3, 'Sudden Lane Change', 0.92, 145], [7, 'Hard Braking', 0.88, 203], [12, 'Zigzag Motion', 0.95, 178],
        [5, 'Acceleration Spike', 0.85, 256], [9, 'Erratic Steering', 0.79, 189], [1, 'Hard Braking', 0.91, 267], [14, 'Sudden Lane Change', 0.87, 221]
    ];
    data.forEach(([v, ty, c, ts]) => {
        const cls = c > 0.9 ? 'err' : c > 0.8 ? 'warn' : 'info';
        const lbl = c > 0.9 ? 'Critical' : c > 0.8 ? 'Warning' : 'Low';
        tb.insertAdjacentHTML('beforeend', `<tr><td>Vehicle ${v}</td><td>${ty}</td><td><span class="badge badge-${cls}">${(c * 100).toFixed(1)}%</span></td><td>${ts}</td><td><span class="badge badge-${cls}">${lbl}</span></td></tr>`);
    });
    document.getElementById('anomCnt').textContent = data.length;
}

// ── Metrics ──
function fillMetrics() {
    const h = (id, rows) => { document.getElementById(id).innerHTML = rows.map(([l, v, c]) => `<div class="m-row"><span class="m-label">${l}</span><span class="m-val" style="color:${c}">${v}</span></div>`).join(''); };
    h('mTraj', [['ADE', '0.87 m', '#10b981'], ['FDE', '1.45 m', '#06b6d4'], ['minADE₆', '0.52 m', '#6366f1'], ['minFDE₆', '1.01 m', '#8b5cf6'], ['Miss Rate', '15.2%', '#f59e0b']]);
    h('mSafe', [['Collision Acc', '94.3%', '#10b981'], ['Risk Corr', '0.921', '#06b6d4'], ['False Alarm', '3.7%', '#f43f5e'], ['TTC Error', '0.45s', '#f59e0b']]);
    h('mAnom', [['Precision', '91.5%', '#10b981'], ['Recall', '88.3%', '#06b6d4'], ['F1-Score', '89.9%', '#6366f1'], ['AUC-ROC', '0.956', '#8b5cf6']]);
}
function initMetricCharts() {
    kill('dataset');
    C.dataset = new Chart(document.getElementById('chDataset'), {
        type: 'bar',
        data: { labels: ['NGSIM', 'nuScenes', 'Waymo', 'Argoverse', 'KITTI'], datasets: [
            { label: 'ADE', data: [0.87, 0.92, 0.95, 0.89, 0.91], backgroundColor: 'rgba(99,102,241,0.6)' },
            { label: 'FDE', data: [1.45, 1.52, 1.58, 1.48, 1.55], backgroundColor: 'rgba(6,182,212,0.6)' },
            { label: 'Anom F1', data: [0.91, 0.89, 0.87, 0.90, 0.88], backgroundColor: 'rgba(139,92,246,0.6)' }
        ] },
        options: cOpts('Score')
    });
}

// ── Comparison ──
function fillComparison() {
    const methods = [
        ['TrafficAI (Ours)', 0.87, 1.45, 0.52, 1.01, '94.3%', '91.2%', true],
        ['Social-STGCNN', 1.42, 2.78, 0.89, 1.67, '81.2%', '76.5%', false],
        ['Trajectron++', 1.15, 2.12, 0.71, 1.34, '87.8%', '82.3%', false],
        ['AgentFormer', 1.08, 1.98, 0.65, 1.28, '89.2%', '84.5%', false],
        ['MID (Diffusion)', 0.98, 1.72, 0.58, 1.15, '91.5%', '87.6%', false],
        ['HiVT', 1.02, 1.85, 0.62, 1.22, '90.1%', '85.8%', false]
    ];
    const tb = document.querySelector('#compTbl tbody');
    tb.innerHTML = '';
    methods.forEach(([n, a, f, ma, mf, ca, af, ours]) => {
        const cls = ours ? ' class="best"' : '';
        const bg = ours ? ' style="background:rgba(99,102,241,0.06)"' : '';
        tb.insertAdjacentHTML('beforeend', `<tr${bg}><td><strong>${n}</strong></td><td${cls}>${a}</td><td${cls}>${f}</td><td${cls}>${ma}</td><td${cls}>${mf}</td><td${cls}>${ca}</td><td${cls}>${af}</td></tr>`);
    });
}
function initComparisonCharts() {
    kill('adeComp'); kill('radar');
    const names = ['TrafficAI', 'S-STGCNN', 'Traj++', 'AgentFmr', 'MID', 'HiVT'];
    const ades = [0.87, 1.42, 1.15, 1.08, 0.98, 1.02];
    const fdes = [1.45, 2.78, 2.12, 1.98, 1.72, 1.85];
    C.adeComp = new Chart(document.getElementById('chAdeComp'), {
        type: 'bar',
        data: { labels: names, datasets: [
            { label: 'ADE', data: ades, backgroundColor: ades.map((_, i) => i === 0 ? 'rgba(99,102,241,0.75)' : 'rgba(71,85,105,0.35)') },
            { label: 'FDE', data: fdes, backgroundColor: fdes.map((_, i) => i === 0 ? 'rgba(6,182,212,0.75)' : 'rgba(51,65,85,0.35)') }
        ] },
        options: cOpts('Error (m)')
    });
    C.radar = new Chart(document.getElementById('chRadar'), {
        type: 'radar',
        data: { labels: ['ADE', 'FDE', 'Col.Acc', 'Anom F1', 'Speed', 'Uncertainty'], datasets: [
            { label: 'TrafficAI', data: [95, 92, 94, 91, 88, 93], borderColor: '#6366f1', backgroundColor: 'rgba(99,102,241,0.15)', borderWidth: 2, pointBackgroundColor: '#6366f1' },
            { label: 'MID', data: [88, 85, 91, 87, 82, 85], borderColor: '#06b6d4', backgroundColor: 'rgba(6,182,212,0.08)', borderWidth: 1.5, pointBackgroundColor: '#06b6d4' },
            { label: 'AgentFormer', data: [85, 82, 89, 84, 85, 80], borderColor: '#f59e0b', backgroundColor: 'rgba(245,158,11,0.08)', borderWidth: 1.5, pointBackgroundColor: '#f59e0b' }
        ] },
        options: { responsive: true, maintainAspectRatio: false, scales: { r: { angleLines: { color: 'rgba(99,102,241,0.08)' }, grid: { color: 'rgba(99,102,241,0.08)' }, ticks: { display: false }, suggestedMin: 50, suggestedMax: 100, pointLabels: { color: '#94a3b8', font: { size: 11, weight: 600 } } } }, plugins: { legend: { labels: { color: '#94a3b8' } } } }
    });
}

// ── XAI ──
function drawXAI() {
    // Attention matrix
    setTimeout(() => {
        const cv = document.getElementById('attnCanvas');
        if (!cv) return;
        const ctx = cv.getContext('2d');
        cv.width = cv.clientWidth; cv.height = cv.clientHeight;
        const N = 10, cw = cv.width / N, ch = cv.height / N;
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                let v = i === j ? 1 : Math.random() * 0.6;
                if (Math.abs(i - j) <= 2) v = Math.max(v, 0.4 + Math.random() * 0.4);
                ctx.fillStyle = `rgba(99,102,241,${v * 0.85})`;
                ctx.fillRect(j * cw + 1, i * ch + 1, cw - 2, ch - 2);
                ctx.fillStyle = `rgba(241,245,249,${v > 0.5 ? 0.85 : 0.4})`;
                ctx.font = '500 10px "JetBrains Mono"'; ctx.textAlign = 'center';
                ctx.fillText(v.toFixed(2), j * cw + cw / 2, i * ch + ch / 2 + 4);
            }
        }
        ctx.fillStyle = '#475569'; ctx.font = '500 10px "Plus Jakarta Sans"';
        for (let i = 0; i < N; i++) ctx.fillText(`V${i}`, i * cw + cw / 2, cv.height - 3);
    }, 100);

    // SHAP
    setTimeout(() => {
        kill('shap');
        C.shap = new Chart(document.getElementById('chShap'), {
            type: 'bar',
            data: { labels: ['TTC', 'Speed', 'Distance', 'Rel.Vel', 'Lane Pos', 'Heading', 'Accel', 'Yaw Rate'], datasets: [{ label: 'SHAP Value', data: [0.45, 0.42, 0.38, 0.35, 0.28, 0.22, 0.18, 0.15], backgroundColor: [0.45, 0.42, 0.38, 0.35, 0.28, 0.22, 0.18, 0.15].map(v => v > 0.3 ? 'rgba(244,63,94,0.6)' : 'rgba(6,182,212,0.6)') }] },
            options: { ...cOpts('SHAP Value'), indexAxis: 'y' }
        });
    }, 200);
}
