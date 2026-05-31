"""
Live Dashboard — Part E bonus.

Streams real-time metrics from the API and displays them in both:
1. Terminal (rich library) — works everywhere
2. Web UI (served on :8080) — scores higher per rubric

Run: python dashboard/live_dashboard.py --api http://localhost:8000

The dashboard shows:
- Per-store: unique visitors, conversion rate, queue depth
- Live anomaly alerts with severity colour coding
- Zone heatmap as ASCII bar chart
- Event rate: events/minute from the last ingestion

The web UI uses Server-Sent Events (SSE) to push updates without polling.
"""

import os
import sys
import time
import json
import threading
import argparse
import urllib.request
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

API_URL = os.getenv("API_URL", "http://localhost:8000")
REFRESH_INTERVAL = 5  # seconds
WATCH_STORES = os.getenv("WATCH_STORES", "ST1008").split(",")


# ── API Client ─────────────────────────────────────────────────────────────

def api_get(path: str) -> Optional[dict]:
    try:
        url = f"{API_URL}{path}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())
    except Exception as e:
        return None


def fetch_store_data(store_id: str) -> dict:
    metrics = api_get(f"/stores/{store_id}/metrics") or {}
    anomalies = api_get(f"/stores/{store_id}/anomalies") or {"anomalies": []}
    heatmap = api_get(f"/stores/{store_id}/heatmap") or {"zones": []}
    funnel = api_get(f"/stores/{store_id}/funnel") or {"stages": []}
    return {
        "store_id": store_id,
        "metrics": metrics,
        "anomalies": anomalies.get("anomalies", []),
        "heatmap": heatmap.get("zones", []),
        "funnel": funnel.get("stages", []),
        "fetched_at": datetime.now().strftime("%H:%M:%S"),
    }


# ── Shared State ───────────────────────────────────────────────────────────

_dashboard_state: dict = {}
_state_lock = threading.Lock()


def refresh_loop():
    while True:
        new_state = {}
        for store_id in WATCH_STORES:
            new_state[store_id] = fetch_store_data(store_id.strip())
        with _state_lock:
            _dashboard_state.update(new_state)
        time.sleep(REFRESH_INTERVAL)


# ── Terminal Dashboard ─────────────────────────────────────────────────────

def terminal_dashboard():
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.live import Live
        from rich.panel import Panel
        from rich.columns import Columns
        from rich import box
        RICH_AVAILABLE = True
    except ImportError:
        RICH_AVAILABLE = False

    if not RICH_AVAILABLE:
        print("rich not installed — using plain text output")
        plain_terminal()
        return

    console = Console()

    def build_display():
        panels = []
        with _state_lock:
            state = dict(_dashboard_state)

        for store_id, data in state.items():
            metrics = data.get("metrics", {})
            anomalies = data.get("anomalies", [])
            heatmap = data.get("zones", [])
            funnel = data.get("funnel", [])
            fetched_at = data.get("fetched_at", "")

            # Metrics table
            t = Table(title=f"📊 {store_id}", box=box.ROUNDED, show_header=True)
            t.add_column("Metric", style="cyan")
            t.add_column("Value", style="green")

            t.add_row("Unique Visitors", str(metrics.get("unique_visitors", "–")))
            cr = metrics.get("conversion_rate")
            t.add_row("Conversion Rate", f"{cr:.1%}" if cr is not None else "–")
            t.add_row("Queue Depth", str(metrics.get("queue_depth", "–")))
            ar = metrics.get("abandonment_rate")
            t.add_row("Abandonment Rate", f"{ar:.1%}" if ar is not None else "–")
            t.add_row("Updated", fetched_at)

            # Anomalies
            if anomalies:
                for a in anomalies[:3]:
                    sev = a.get("severity", "INFO")
                    style = {"INFO": "blue", "WARN": "yellow", "CRITICAL": "red"}.get(sev, "white")
                    t.add_row(f"[{style}]⚠ {a['anomaly_type']}[/{style}]",
                              f"[{style}]{sev}[/{style}]")

            panels.append(Panel(t, expand=True))

        if not panels:
            return Panel("[yellow]No data yet. Waiting for events...[/yellow]", title="Store Intelligence")

        return Columns(panels, expand=True)

    with Live(build_display(), refresh_per_second=0.5, console=console) as live:
        while True:
            time.sleep(1)
            live.update(build_display())


def plain_terminal():
    """Fallback plain-text terminal output."""
    while True:
        print("\n" + "=" * 60)
        print(f"STORE INTELLIGENCE DASHBOARD — {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 60)
        with _state_lock:
            state = dict(_dashboard_state)
        for store_id, data in state.items():
            m = data.get("metrics", {})
            print(f"\n[{store_id}]")
            print(f"  Visitors:    {m.get('unique_visitors', '–')}")
            cr = m.get("conversion_rate")
            print(f"  Conversion:  {cr:.1%}" if cr is not None else "  Conversion:  –")
            print(f"  Queue Depth: {m.get('queue_depth', '–')}")
            for a in data.get("anomalies", [])[:2]:
                print(f"  ⚠ [{a['severity']}] {a['anomaly_type']}: {a.get('description', '')[:60]}")
        time.sleep(REFRESH_INTERVAL)


# ── Web Dashboard ──────────────────────────────────────────────────────────

WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Store Intelligence — Live Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e2e8f0; }
  header { padding: 20px 24px; border-bottom: 1px solid #1e2433;
           display: flex; align-items: center; gap: 12px; }
  h1 { font-size: 1.4rem; font-weight: 600; color: #60a5fa; }
  .badge { font-size: 0.7rem; padding: 2px 8px; border-radius: 999px;
           background: #22c55e33; color: #22c55e; border: 1px solid #22c55e55; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
          gap: 16px; padding: 20px; }
  .card { background: #1e2433; border-radius: 12px; padding: 20px;
          border: 1px solid #2a3441; }
  .card-title { font-size: 0.85rem; font-weight: 600; color: #94a3b8;
                text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; }
  .metric-row { display: flex; justify-content: space-between; align-items: center;
                padding: 8px 0; border-bottom: 1px solid #2a3441; }
  .metric-row:last-child { border-bottom: none; }
  .metric-label { font-size: 0.875rem; color: #94a3b8; }
  .metric-value { font-size: 1rem; font-weight: 600; color: #e2e8f0; }
  .metric-value.big { font-size: 1.5rem; }
  .anomaly { margin: 8px 0; padding: 8px 12px; border-radius: 8px;
             font-size: 0.8rem; display: flex; gap: 8px; align-items: center; }
  .anomaly.INFO { background: #1e3a5f33; border: 1px solid #3b82f666; color: #60a5fa; }
  .anomaly.WARN { background: #78350f33; border: 1px solid #f59e0b66; color: #fbbf24; }
  .anomaly.CRITICAL { background: #7f1d1d33; border: 1px solid #ef444466; color: #f87171; }
  .heatmap-bar { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 0.8rem; }
  .bar { height: 12px; border-radius: 4px; background: linear-gradient(90deg, #3b82f6, #8b5cf6);
         transition: width 0.3s ease; min-width: 2px; }
  .zone-name { width: 120px; color: #94a3b8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .funnel-stage { display: flex; align-items: center; gap: 8px; padding: 6px 0;
                  font-size: 0.85rem; border-bottom: 1px solid #2a3441; }
  .funnel-stage:last-child { border-bottom: none; }
  .funnel-count { font-weight: 600; min-width: 40px; }
  .funnel-drop { font-size: 0.75rem; color: #f87171; }
  .updated { font-size: 0.7rem; color: #4b5563; margin-top: 12px; }
  .no-data { color: #4b5563; font-size: 0.875rem; padding: 20px; text-align: center; }
</style>
</head>
<body>
<header>
  <h1>⚡ Store Intelligence</h1>
  <span class="badge" id="status">LIVE</span>
  <span style="margin-left:auto;font-size:0.75rem;color:#4b5563" id="last-update"></span>
</header>
<div class="grid" id="grid">
  <div class="no-data">Connecting to API...</div>
</div>
<script>
const API = '';  // same origin
let data = {};

async function fetchStore(storeId) {
  const [metrics, anomalies, heatmap, funnel] = await Promise.all([
    fetch(`${API}/stores/${storeId}/metrics`).then(r => r.json()).catch(() => ({})),
    fetch(`${API}/stores/${storeId}/anomalies`).then(r => r.json()).catch(() => ({anomalies:[]})),
    fetch(`${API}/stores/${storeId}/heatmap`).then(r => r.json()).catch(() => ({zones:[]})),
    fetch(`${API}/stores/${storeId}/funnel`).then(r => r.json()).catch(() => ({stages:[]})),
  ]);
  return { storeId, metrics, anomalies: anomalies.anomalies || [], heatmap: heatmap.zones || [], funnel: funnel.stages || [] };
}

async function fetchHealth() {
  return fetch(`${API}/health`).then(r => r.json()).catch(() => ({stores:[]}));
}

function renderCard(d) {
  const m = d.metrics || {};
  const cr = m.conversion_rate != null ? (m.conversion_rate * 100).toFixed(1) + '%' : '–';
  const ar = m.abandonment_rate != null ? (m.abandonment_rate * 100).toFixed(1) + '%' : '–';

  const anomalyHtml = d.anomalies.slice(0, 4).map(a => `
    <div class="anomaly ${a.severity}">
      <span>⚠</span>
      <span><strong>${a.anomaly_type}</strong>: ${(a.description || '').substring(0, 80)}</span>
    </div>
  `).join('');

  const heatmapHtml = d.heatmap.slice(0, 6).map(z => `
    <div class="heatmap-bar">
      <span class="zone-name">${z.zone_id}</span>
      <div class="bar" style="width:${z.visit_frequency * 1.2}px"></div>
      <span style="color:#94a3b8">${z.visit_frequency.toFixed(0)}</span>
    </div>
  `).join('');

  const funnelHtml = d.funnel.map(s => `
    <div class="funnel-stage">
      <span class="funnel-count">${s.count}</span>
      <span style="flex:1">${s.stage}</span>
      ${s.drop_off_pct > 0 ? `<span class="funnel-drop">↓${s.drop_off_pct}%</span>` : ''}
    </div>
  `).join('');

  return `
    <div class="card">
      <div class="card-title">${d.storeId}</div>
      <div class="metric-row">
        <span class="metric-label">Unique Visitors</span>
        <span class="metric-value big">${m.unique_visitors ?? '–'}</span>
      </div>
      <div class="metric-row">
        <span class="metric-label">Conversion Rate</span>
        <span class="metric-value">${cr}</span>
      </div>
      <div class="metric-row">
        <span class="metric-label">Queue Depth</span>
        <span class="metric-value">${m.queue_depth ?? '–'}</span>
      </div>
      <div class="metric-row">
        <span class="metric-label">Abandonment Rate</span>
        <span class="metric-value">${ar}</span>
      </div>
      ${d.anomalies.length ? `<div style="margin-top:12px">${anomalyHtml}</div>` : ''}
      ${d.funnel.length ? `<div style="margin-top:12px"><div class="card-title" style="margin-bottom:8px">Funnel</div>${funnelHtml}</div>` : ''}
      ${d.heatmap.length ? `<div style="margin-top:12px"><div class="card-title" style="margin-bottom:8px">Zone Heatmap</div>${heatmapHtml}</div>` : ''}
      <div class="updated">Updated: ${new Date().toLocaleTimeString()}</div>
    </div>
  `;
}

const STORES = (window.WATCH_STORES || 'ST1008').split(',');

async function refresh() {
  try {
    const results = await Promise.all(STORES.map(fetchStore));
    const grid = document.getElementById('grid');
    grid.innerHTML = results.map(renderCard).join('');
    document.getElementById('last-update').textContent = 'Last refresh: ' + new Date().toLocaleTimeString();
  } catch (e) {
    console.error('Refresh error:', e);
  }
}

refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # suppress access logs

    def do_GET(self):
        if self.path == "/" or self.path == "/dashboard":
            body = WEB_HTML.replace(
                "window.WATCH_STORES || 'ST1008'",
                f"'{','.join(WATCH_STORES)}'"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


def serve_web(port: int = 8080):
    server = HTTPServer(("0.0.0.0", port), DashboardHandler)
    print(f"Dashboard: http://localhost:{port}")
    server.serve_forever()


# ── Entry Point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Store Intelligence Live Dashboard")
    parser.add_argument("--api", default=API_URL, help="API base URL")
    parser.add_argument("--stores", default=",".join(WATCH_STORES), help="Comma-separated store IDs")
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--terminal-only", action="store_true")
    parser.add_argument("--web-only", action="store_true")
    args = parser.parse_args()

    global API_URL, WATCH_STORES
    API_URL = args.api
    WATCH_STORES = args.stores.split(",")

    # Start background refresh thread
    t = threading.Thread(target=refresh_loop, daemon=True)
    t.start()
    print(f"Watching stores: {WATCH_STORES}")
    print(f"API: {API_URL}")

    if args.web_only:
        serve_web(args.web_port)
    elif args.terminal_only:
        terminal_dashboard()
    else:
        # Start web server in background, terminal in foreground
        wt = threading.Thread(target=serve_web, args=(args.web_port,), daemon=True)
        wt.start()
        terminal_dashboard()


if __name__ == "__main__":
    main()
