import json
import numpy as np

# ---------------------------------------------------------------------------
# 1. NASA C-MAPSS-Style Turbofan Run-to-Failure Sensor Simulator
# ---------------------------------------------------------------------------
SENSOR_NAMES = ["T24_LPC_Temp", "T30_HPC_Temp", "T50_EGT_Temp", "P30_HPC_Press", "Nc_Core_RPM", "BPR_Bypass"]
RUL_CAP = 125.0


def simulate_engine(rng, t_fail, truncate_at=None):
    """Simulate 6 core turbofan gas-path sensors over operating cycles."""
    n_cycles = t_fail if truncate_at is None else truncate_at
    cycles = np.arange(1, n_cycles + 1, dtype=float)

    # Exponential wear trajectory d(t) in [0, 1]
    k = rng.uniform(2.7, 3.7)
    d = (np.exp(k * (cycles / t_fail)) - 1.0) / (np.exp(k) - 1.0)

    # Engine-to-engine manufacturing baseline offsets
    b_t24 = 642.0 + rng.normal(0, 0.25)
    b_t30 = 1589.0 + rng.normal(0, 1.8)
    b_t50 = 1400.0 + rng.normal(0, 2.2)
    b_p30 = 554.0 + rng.normal(0, 0.35)
    b_nc = 9046.0 + rng.normal(0, 4.0)
    b_bpr = 8.42 + rng.normal(0, 0.015)

    # Gas-path sensor degradation + measurement noise
    t24 = b_t24 + 2.8 * d + rng.normal(0, 0.22, n_cycles)
    t30 = b_t30 + 23.0 * d + rng.normal(0, 1.4, n_cycles)
    t50 = b_t50 + 36.0 * d + rng.normal(0, 1.8, n_cycles)
    p30 = b_p30 - 5.2 * d + rng.normal(0, 0.32, n_cycles)
    nc = b_nc + 58.0 * d + rng.normal(0, 3.5, n_cycles)
    bpr = b_bpr + 0.14 * d + rng.normal(0, 0.012, n_cycles)

    sensors = np.column_stack([t24, t30, t50, p30, nc, bpr])
    true_rul = np.minimum(RUL_CAP, t_fail - cycles)
    return cycles, sensors, true_rul


def extract_features(sensors, window=10):
    """Engineer 21 temporal degradation features per cycle (pure NumPy)."""
    n, m = sensors.shape
    roll_mean = np.zeros_like(sensors)
    roll_std = np.zeros((n, 3))

    for i in range(n):
        start = max(0, i - window + 1)
        seg = sensors[start : i + 1]
        roll_mean[i] = seg.mean(axis=0)
        # Rolling volatility on T30, T50 (EGT), P30
        roll_std[i] = seg[:, [1, 2, 3]].std(axis=0)

    # Shift from engine's own initial healthy baseline (first 5 cycles)
    init_base = sensors[: min(5, n)].mean(axis=0)
    delta_from_init = sensors - init_base

    return np.hstack([sensors, roll_mean, roll_std, delta_from_init])


def build_design_matrix(X_std):
    """Nonlinear quadratic feature map + bias term for Ridge Regression."""
    return np.hstack([X_std, X_std ** 2, np.ones((X_std.shape[0], 1))])


def nasa_phm08_score(y_true, y_pred):
    """Official NASA PHM08 asymmetric scoring function (penalizes late warnings more)."""
    diff = y_pred - y_true
    scores = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def classify_engine(pred_rul):
    if pred_rul <= 25:
        return (
            "CRITICAL",
            "Ground aircraft (AOG); schedule immediate HPT borescope & shop overhaul.",
        )
    if pred_rul <= 60:
        return (
            "WARNING",
            "Queue compressor water-wash & EGT margin inspection within next 10 flights.",
        )
    return (
        "HEALTHY",
        "Cleared for normal line service; continue routine ACARS trend monitoring.",
    )


# ---------------------------------------------------------------------------
# 2. Train Fleet Model & Evaluate Active 15-Engine Fleet
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(42)

    # Generate 60 run-to-failure training engines
    X_train_list, y_train_list = [], []
    for _ in range(60):
        t_fail = int(rng.integers(165, 285))
        _, sensors, rul = simulate_engine(rng, t_fail)
        X_train_list.append(extract_features(sensors))
        y_train_list.append(rul)

    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)

    # Standardize features using training statistics
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-8
    Phi_train = build_design_matrix((X_train - mu) / sigma)

    # Closed-form Ridge Regression: (Phi^T Phi + lambda I) w = Phi^T y
    reg = 80.0 * np.eye(Phi_train.shape[1])
    reg[-1, -1] = 0.0  # Do not regularize bias
    weights = np.linalg.solve(Phi_train.T @ Phi_train + reg, Phi_train.T @ y_train)

    # Evaluate on 15 active in-service fleet engines at varied wear stages
    fleet_true_ruls = [9, 16, 23, 32, 41, 49, 57, 67, 76, 84, 93, 102, 110, 118, 123]
    rng.shuffle(fleet_true_ruls)

    fleet_records = []
    y_true_end, y_pred_end = [], []

    for idx, target_rul in enumerate(fleet_true_ruls, start=1):
        t_fail = int(rng.integers(180, 275))
        curr_cycle = max(35, t_fail - target_rul)
        cycles, sensors, true_rul_series = simulate_engine(rng, t_fail, truncate_at=curr_cycle)

        feats = extract_features(sensors)
        Phi_test = build_design_matrix((feats - mu) / sigma)
        pred_series = np.clip(Phi_test @ weights, 0.0, RUL_CAP)

        actual_now = float(true_rul_series[-1])
        pred_now = float(pred_series[-1])
        y_true_end.append(actual_now)
        y_pred_end.append(pred_now)

        # Compute EGT Margin proxy (deg C) and Health Index (%)
        t50_base = float(sensors[:5, 2].mean())
        egt_rise = float(sensors[-1, 2] - t50_base)
        egt_margin_c = round(max(4.0, 68.0 - 1.65 * egt_rise), 1)
        health_idx_series = np.clip((pred_series / RUL_CAP) * 100.0, 0.0, 100.0)
        egt_norm_series = np.clip(((sensors[:, 2] - t50_base) / 36.0) * 100.0, 0.0, 110.0)

        status, action = classify_engine(pred_now)
        fleet_records.append(
            {
                "engine_id": f"CFM56-{idx:02d}",
                "cycles_logged": int(curr_cycle),
                "true_rul": round(actual_now, 1),
                "pred_rul": round(pred_now, 1),
                "error_cyc": round(pred_now - actual_now, 1),
                "health_pct": round(float(health_idx_series[-1]), 1),
                "egt_margin_c": egt_margin_c,
                "hpc_press_psia": round(float(sensors[-1, 3]), 1),
                "status": status,
                "action": action,
                "series": {
                    "cycles": [int(c) for c in cycles],
                    "health_pct": [round(float(v), 1) for v in health_idx_series],
                    "egt_wear_pct": [round(float(v), 1) for v in egt_norm_series],
                },
            }
        )

    # Sort fleet by predicted RUL ascending (most urgent engines at top)
    fleet_records.sort(key=lambda r: r["pred_rul"])

    y_true_arr = np.array(y_true_end)
    y_pred_arr = np.array(y_pred_end)
    rmse = float(np.sqrt(np.mean((y_pred_arr - y_true_arr) ** 2)))
    mae = float(np.mean(np.abs(y_pred_arr - y_true_arr)))
    ss_res = float(np.sum((y_true_arr - y_pred_arr) ** 2))
    ss_tot = float(np.sum((y_true_arr - np.mean(y_true_arr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    phm_score = nasa_phm08_score(y_true_arr, y_pred_arr)

    summary = {
        "model": "Nonlinear Ridge Regression (21 rolling gas-path features + quadratic basis)",
        "training_engines": 60,
        "fleet_engines_monitored": len(fleet_records),
        "test_rmse_cycles": round(rmse, 2),
        "test_mae_cycles": round(mae, 2),
        "test_r2": round(r2, 4),
        "nasa_phm08_score": round(phm_score, 1),
        "critical_count": sum(1 for r in fleet_records if r["status"] == "CRITICAL"),
        "warning_count": sum(1 for r in fleet_records if r["status"] == "WARNING"),
        "healthy_count": sum(1 for r in fleet_records if r["status"] == "HEALTHY"),
        "mean_fleet_health_pct": round(float(np.mean([r["health_pct"] for r in fleet_records])), 1),
    }

    report = {
        "summary": summary,
        "fleet": [{k: v for k, v in r.items() if k != "series"} for r in fleet_records],
    }
    with open("fleet_rul_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    dashboard_payload = {"summary": summary, "fleet": fleet_records}
    write_dashboard_html("engine_mro_dashboard.html", dashboard_payload)

    print(json.dumps(summary, indent=2))
    print("\nTop 5 Urgent Fleet Engines:")
    for r in fleet_records[:5]:
        print(
            f"  {r['engine_id']} | Pred RUL: {r['pred_rul']:5.1f} cyc "
            f"(Actual: {r['true_rul']:5.1f}) | EGT Margin: {r['egt_margin_c']:4.1f} C | {r['status']}"
        )
    print("\nGenerated fleet_rul_report.json and engine_mro_dashboard.html!")


# ---------------------------------------------------------------------------
# 3. Zero-CDN Interactive Aviation MRO Dashboard Generator
# ---------------------------------------------------------------------------
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Turbofan MRO Predictive Maintenance & RUL Dashboard</title>
<style>
  :root {
    --bg: #090e17;
    --panel: #111827;
    --panel-alt: #161f33;
    --border: #233047;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --cyan: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    padding: 20px 24px 32px;
    line-height: 1.45;
  }
  .header {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 12px; margin-bottom: 18px;
    border-bottom: 1px solid var(--border); padding-bottom: 14px;
  }
  .title h1 { font-size: 20px; letter-spacing: 0.5px; font-weight: 700; }
  .title p { font-size: 12.5px; color: var(--muted); margin-top: 3px; }
  .badge-live {
    background: rgba(16, 185, 129, 0.14); color: var(--green);
    border: 1px solid rgba(16, 185, 129, 0.4);
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.7px; }
  .kpi-val { font-size: 24px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .grid {
    display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; align-items: start;
  }
  @media (max-width: 1040px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
  }
  .card-head {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 12px; gap: 8px;
  }
  .card-head h2 { font-size: 14.5px; font-weight: 600; }
  .card-head span { font-size: 12px; color: var(--cyan); font-family: ui-monospace, Consolas, monospace; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th {
    text-align: left; color: var(--muted); font-weight: 600; font-size: 11px;
    text-transform: uppercase; letter-spacing: 0.5px;
    padding: 8px 8px; border-bottom: 1px solid var(--border);
  }
  td {
    padding: 8px 8px; border-bottom: 1px solid rgba(35, 48, 71, 0.55);
    font-family: ui-monospace, Consolas, monospace;
  }
  tbody tr { cursor: pointer; transition: background 0.12s; }
  tbody tr:hover { background: var(--panel-alt); }
  tbody tr.selected { background: rgba(56, 189, 248, 0.13); }
  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 10.5px; font-weight: 700; font-family: -apple-system, sans-serif;
  }
  .CRITICAL { background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
  .WARNING { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
  .HEALTHY { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
  .stack { display: flex; flex-direction: column; gap: 16px; }
  canvas { width: 100%; height: 245px; display: block; border-radius: 6px; background: #0c1322; }
  .work-order {
    margin-top: 12px; background: var(--panel-alt); border-left: 3px solid var(--cyan);
    padding: 10px 12px; border-radius: 6px; font-size: 12.5px;
  }
  .work-order strong { color: var(--cyan); }
  .legend { display: flex; gap: 14px; font-size: 11.5px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }
</style>
</head>
<body>
  <div class="header">
    <div class="title">
      <h1>TURBOFAN PREDICTIVE MAINTENANCE &amp; RUL MONITOR</h1>
      <p>NASA C-MAPSS Gas-Path Degradation Pipeline &middot; Nonlinear Ridge ML Model &middot; 15-Engine Active Fleet</p>
    </div>
    <div class="badge-live" id="fleetBadge">MRO FLEET DIAGNOSTICS ACTIVE</div>
  </div>

  <div class="kpis" id="kpiStrip"></div>

  <div class="grid">
    <div class="card">
      <div class="card-head">
        <h2>Fleet Maintenance Queue (Sorted by Urgency)</h2>
        <span>Click any engine to inspect</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Engine ID</th>
            <th>Cycles</th>
            <th>Pred RUL</th>
            <th>Actual</th>
            <th>EGT Margin</th>
            <th>Health</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="fleetTable"></tbody>
      </table>
      <div class="work-order" id="workOrderBox"></div>
    </div>

    <div class="stack">
      <div class="card">
        <div class="card-head">
          <h2>Gas-Path Degradation &amp; Health Index</h2>
          <span id="trendSubtitle"></span>
        </div>
        <canvas id="trendCanvas"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#38bdf8"></i>Predicted Health Index (%)</span>
          <span><i class="dot" style="background:#f59e0b"></i>EGT Wear Index (T50 %)</span>
          <span><i class="dot" style="background:#ef4444"></i>AOG Threshold (20% HI)</span>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Fleet Model Calibration (Predicted vs. Actual RUL)</h2>
          <span id="calibSubtitle"></span>
        </div>
        <canvas id="parityCanvas"></canvas>
        <div class="legend">
          <span><i class="dot" style="background:#ef4444"></i>Critical (&le;25 cyc)</span>
          <span><i class="dot" style="background:#f59e0b"></i>Warning (26-60 cyc)</span>
          <span><i class="dot" style="background:#10b981"></i>Healthy (&gt;60 cyc)</span>
          <span><i class="dot" style="background:#ffffff"></i>Selected Engine</span>
        </div>
      </div>
    </div>
  </div>

<script>
const DATA = __DATA_JSON__;
let selectedIdx = 0;

function renderKPIs() {
  const s = DATA.summary;
  const items = [
    { label: "Active Fleet", val: s.fleet_engines_monitored + " Engines", sub: "60 run-to-failure train units", col: "#38bdf8" },
    { label: "Test RMSE", val: s.test_rmse_cycles + " cyc", sub: "MAE: " + s.test_mae_cycles + " cycles", col: "#10b981" },
    { label: "Model R² Score", val: s.test_r2.toFixed(3), sub: "NASA PHM08 Score: " + s.nasa_phm08_score, col: "#38bdf8" },
    { label: "AOG / Critical", val: s.critical_count, sub: s.warning_count + " Warning · " + s.healthy_count + " Healthy", col: "#ef4444" },
    { label: "Mean Fleet Health", val: s.mean_fleet_health_pct + "%", sub: "Piecewise cap: 125 cycles", col: "#f59e0b" }
  ];
  document.getElementById("kpiStrip").innerHTML = items.map(k =>
    `<div class="kpi"><div class="kpi-label">${k.label}</div>` +
    `<div class="kpi-val" style="color:${k.col}">${k.val}</div>` +
    `<div class="kpi-sub">${k.sub}</div></div>`
  ).join("");
  document.getElementById("fleetBadge").textContent =
    `${s.critical_count} AOG CRITICAL · ${s.warning_count} WARNING · ${s.healthy_count} HEALTHY`;
  document.getElementById("calibSubtitle").textContent =
    `RMSE ${s.test_rmse_cycles} cyc · R² ${s.test_r2.toFixed(3)}`;
}

function renderTable() {
  const tbody = document.getElementById("fleetTable");
  tbody.innerHTML = DATA.fleet.map((e, i) => `
    <tr class="${i === selectedIdx ? 'selected' : ''}" onclick="selectEngine(${i})">
      <td><strong>${e.engine_id}</strong></td>
      <td>${e.cycles_logged}</td>
      <td>${e.pred_rul} cyc</td>
      <td>${e.true_rul} cyc</td>
      <td>${e.egt_margin_c} °C</td>
      <td>${e.health_pct}%</td>
      <td><span class="pill ${e.status}">${e.status}</span></td>
    </tr>
  `).join("");
  const eng = DATA.fleet[selectedIdx];
  document.getElementById("workOrderBox").innerHTML =
    `<strong>MRO Action (${eng.engine_id} · HPC P30: ${eng.hpc_press_psia} psia):</strong> ${eng.action}`;
}

function setupCanvas(id) {
  const canvas = document.getElementById(id);
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return { ctx, w: rect.width, h: rect.height };
}

function drawTrend() {
  const eng = DATA.fleet[selectedIdx];
  document.getElementById("trendSubtitle").textContent =
    `${eng.engine_id} · Cycle ${eng.cycles_logged} · Pred RUL ${eng.pred_rul} cyc`;
  const { ctx, w, h } = setupCanvas("trendCanvas");
  const pad = { l: 44, r: 16, t: 16, b: 30 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(139,155,180,0.16)";
  ctx.lineWidth = 1;
  ctx.font = "11px ui-monospace, Consolas, monospace";
  ctx.fillStyle = "#8b9bb4";

  for (let v = 0; v <= 100; v += 25) {
    const y = pad.t + ph * (1 - v / 100);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(v + "%", 6, y + 4);
  }

  // AOG 20% threshold line
  const yAog = pad.t + ph * (1 - 20 / 100);
  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = "rgba(239,68,68,0.75)";
  ctx.beginPath(); ctx.moveTo(pad.l, yAog); ctx.lineTo(w - pad.r, yAog); ctx.stroke();
  ctx.restore();

  const cyc = eng.series.cycles;
  const maxC = Math.max(...cyc, 1);
  const xOf = c => pad.l + (c / maxC) * pw;
  const yOf = v => pad.t + ph * (1 - Math.min(100, Math.max(0, v)) / 100);

  // X ticks
  for (let k = 0; k <= 4; k++) {
    const cVal = Math.round((maxC * k) / 4);
    ctx.fillText(cVal + "c", xOf(cVal) - 10, h - 9);
  }

  // EGT wear line
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  eng.series.egt_wear_pct.forEach((v, i) => {
    const x = xOf(cyc[i]), y = yOf(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Health Index line
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  eng.series.health_pct.forEach((v, i) => {
    const x = xOf(cyc[i]), y = yOf(v);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawParity() {
  const { ctx, w, h } = setupCanvas("parityCanvas");
  const pad = { l: 44, r: 16, t: 16, b: 30 };
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxR = 130;
  const xOf = v => pad.l + (v / maxR) * pw;
  const yOf = v => pad.t + ph * (1 - v / maxR);

  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(139,155,180,0.16)";
  ctx.font = "11px ui-monospace, Consolas, monospace";
  ctx.fillStyle = "#8b9bb4";

  for (let v = 0; v <= 125; v += 25) {
    const y = yOf(v), x = xOf(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
    ctx.fillText(v, 10, y + 4);
    ctx.fillText(v, x - 8, h - 9);
  }

  // +-15 cycle tolerance band
  ctx.fillStyle = "rgba(56,189,248,0.08)";
  ctx.beginPath();
  ctx.moveTo(xOf(0), yOf(15));
  ctx.lineTo(xOf(115), yOf(130));
  ctx.lineTo(xOf(130), yOf(130));
  ctx.lineTo(xOf(130), yOf(115));
  ctx.lineTo(xOf(15), yOf(0));
  ctx.lineTo(xOf(0), yOf(0));
  ctx.closePath();
  ctx.fill();

  // Ideal y=x line
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(230,237,247,0.45)";
  ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(130), yOf(130)); ctx.stroke();
  ctx.restore();

  const colors = { CRITICAL: "#ef4444", WARNING: "#f59e0b", HEALTHY: "#10b981" };
  DATA.fleet.forEach((e, i) => {
    const x = xOf(e.true_rul), y = yOf(e.pred_rul);
    ctx.beginPath();
    ctx.arc(x, y, i === selectedIdx ? 6.5 : 4.8, 0, Math.PI * 2);
    ctx.fillStyle = colors[e.status];
    ctx.fill();
    if (i === selectedIdx) {
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.fillText(e.engine_id, Math.min(x + 9, w - 75), Math.max(y - 7, 22));
    }
  });
}

function selectEngine(i) {
  selectedIdx = i;
  renderTable();
  drawTrend();
  drawParity();
}

renderKPIs();
selectEngine(0);
window.addEventListener("resize", () => { drawTrend(); drawParity(); });
</script>
</body>
</html>
"""


def write_dashboard_html(filename, payload):
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload))
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()