#!/usr/bin/env python3
"""W&B-style standalone & live HTML experiment monitor for RG-TPO and baselines.

Features:
  - Zero external CDN dependencies (100% self-contained single HTML file).
  - W&B-inspired Obsidian Dark / Studio Light themes with signature method colors.
  - Synchronized hover crosshairs, EMA smoothing slider (raw ghost + smooth line),
    drag-to-zoom, Step/Epoch X-axis switch, Log-Y toggle, fullscreen chart modal,
    checkpoint vertical markers, and per-chart PNG export.
  - Automatic Likelihood Displacement (`pbar_w`) & Entropy Collapse watchdogs.
  - Works in two modes:
      1) Standalone HTML export:
         python scripts/build_monitor_html.py --out outputs/monitor.html
      2) Live auto-refreshing local web server (local directory OR remote SSH host):
         python scripts/build_monitor_html.py --serve --port 8765
         python scripts/build_monitor_html.py --ssh-host dsw3 --serve --port 8765
"""

from __future__ import annotations

import argparse
import base64
import datetime
import gzip
import json
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_DIR = Path(__file__).resolve().parents[1]


def _extract_ckpt_step(name: str) -> Optional[int]:
    if "step-" in name:
        tail = name.split("step-")[-1]
        digits = "".join(ch for ch in tail if ch.isdigit())
        if digits:
            return int(digits)
    return None


def _load_local_payload(outputs_dir: Path, dlc_runs_dir: Path) -> Dict[str, Any]:
    dlc_by_name: Dict[str, Dict[str, Any]] = {}
    if dlc_runs_dir.is_dir():
        for p in sorted(dlc_runs_dir.glob("*/submitted.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                status_file = p.parent / "last_status.json"
                if status_file.is_file():
                    st = json.loads(status_file.read_text(encoding="utf-8"))
                    rec["dlc_status"] = st.get("Status")
                    rec["dlc_reason"] = st.get("ReasonCode")
                    rec["gmt_running"] = st.get("GmtRunningTime")
                dlc_by_name[rec.get("name", p.parent.name)] = rec
            except Exception:
                continue

    runs: List[Dict[str, Any]] = []
    if outputs_dir.is_dir():
        for run_dir in sorted(outputs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            telem_path = run_dir / "telemetry.jsonl"
            cfg_path = run_dir / "run_config.json"
            if not telem_path.is_file() and not cfg_path.is_file():
                continue

            cfg: Dict[str, Any] = {}
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    cfg = {}

            train_points: List[Dict[str, Any]] = []
            val_points: List[Dict[str, Any]] = []
            last_mtime = 0.0
            if telem_path.is_file():
                last_mtime = telem_path.stat().st_mtime
                prev_train_step = 0
                for raw in telem_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rec = json.loads(raw)
                    except Exception:
                        continue
                    is_val = any(k.startswith("val/") for k in rec.keys())
                    if is_val:
                        val_points.append(rec)
                    else:
                        step = int(rec.get("step", 0))
                        sec_log = rec.get("sec_per_log")
                        if isinstance(sec_log, (int, float)) and step > prev_train_step:
                            rec["derived/sec_per_step"] = round(sec_log / (step - prev_train_step), 3)
                        prev_train_step = step
                        # Unified method margin alias so all methods plot together cleanly
                        for mk in ("simpo/margin", "alphapo/margin", "dpo/margin", "telemetry/m_tilde"):
                            if mk in rec:
                                rec["derived/method_margin"] = rec[mk]
                                break
                        train_points.append(rec)

            ckpts: List[Dict[str, Any]] = []
            for child in sorted(run_dir.iterdir()):
                if child.is_dir() and (child.name.startswith("checkpoint-") or child.name == "final"):
                    ckpts.append(
                        {
                            "name": child.name,
                            "step": _extract_ckpt_step(child.name),
                            "path": str(child),
                        }
                    )
            ckpts.sort(key=lambda c: (c["step"] is None, c["step"] or 0, c["name"]))

            dlc_meta = dlc_by_name.get(run_dir.name, {})
            now = time.time()
            # Heuristic liveness from telemetry freshness when live DLC API isn't queried
            inferred_status = dlc_meta.get("dlc_status") or "Unknown"
            if last_mtime > 0 and (now - last_mtime) < 180:
                inferred_status = "Running"
            elif (run_dir / "final").is_dir():
                inferred_status = "Succeeded"
            elif inferred_status == "Unknown" and train_points:
                inferred_status = "Idle/Stopped"

            eval_points: List[Dict[str, Any]] = []
            eval_path = run_dir / "eval_curve.jsonl"
            if eval_path.is_file():
                for raw in eval_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        eval_points.append(json.loads(raw))
                    except Exception:
                        continue
                eval_points.sort(key=lambda r: int(r.get("step", 0)))

            runs.append(
                {
                    "name": run_dir.name,
                    "method": (cfg.get("loss_type") or _infer_method(run_dir.name)).lower(),
                    "config": cfg,
                    "dlc": dlc_meta,
                    "status": inferred_status,
                    "output_dir": str(run_dir),
                    "last_update_utc": (
                        datetime.datetime.fromtimestamp(last_mtime, datetime.timezone.utc).isoformat()
                        if last_mtime > 0
                        else None
                    ),
                    "checkpoints": ckpts,
                    "train": train_points,
                    "val": val_points,
                    "eval": eval_points,
                }
            )

    # Sort newest activity first
    runs.sort(key=lambda r: r.get("last_update_utc") or "", reverse=True)
    return {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": str(outputs_dir),
        "runs": runs,
    }


def _infer_method(run_name: str) -> str:
    low = run_name.lower()
    for m in ("rg_tpo", "alphapo", "simpo", "dpo"):
        if m in low:
            return m
    return "unknown"


REMOTE_COLLECTOR_PY = r'''
import datetime, gzip, json, math, sys, time
from pathlib import Path

repo = Path(sys.argv[1])
outputs_dir = repo / "outputs"
dlc_runs_dir = repo / "dlc_runs"

def _compact_rec(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, float) and math.isfinite(v):
            if v == 0.0:
                out[k] = 0.0
            elif abs(v) >= 1e-3:
                out[k] = round(v, 5)
            else:
                out[k] = float(f"{v:.4g}")
        else:
            out[k] = v
    return out

dlc_by_name = {}
if dlc_runs_dir.is_dir():
    for p in sorted(dlc_runs_dir.glob("*/submitted.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            st_p = p.parent / "last_status.json"
            if st_p.is_file():
                st = json.loads(st_p.read_text(encoding="utf-8"))
                rec["dlc_status"] = st.get("Status")
                rec["dlc_reason"] = st.get("ReasonCode")
                rec["gmt_running"] = st.get("GmtRunningTime")
            dlc_by_name[rec.get("name", p.parent.name)] = rec
        except Exception:
            pass

# Optional live PAI-DLC status refresh (only when argv[2] == "1")
if len(sys.argv) > 2 and sys.argv[2] == "1":
    try:
        sys.path.insert(0, str(repo))
        from scripts.dlc_submit import dlc_api_call
        for name, rec in dlc_by_name.items():
            jid = rec.get("job_id")
            if not jid or rec.get("dlc_status") in ("Succeeded", "Failed", "Stopped"):
                continue
            try:
                det = dlc_api_call("GET", f"/api/v1/jobs/{jid}")
                rec["dlc_status"] = det.get("Status")
                rec["dlc_reason"] = det.get("ReasonCode")
                rec["gmt_running"] = det.get("GmtRunningTime")
            except Exception:
                pass
    except Exception:
        pass

def infer_method(n):
    low = n.lower()
    for m in ("rg_tpo", "alphapo", "simpo", "dpo"):
        if m in low:
            return m
    return "unknown"

def extract_step(n):
    if "step-" in n:
        d = "".join(c for c in n.split("step-")[-1] if c.isdigit())
        if d:
            return int(d)
    return None

runs = []
if outputs_dir.is_dir():
    for run_dir in sorted(outputs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        tp = run_dir / "telemetry.jsonl"
        cp = run_dir / "run_config.json"
        if not tp.is_file() and not cp.is_file():
            continue
        cfg = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
        train_pts, val_pts = [], []
        last_mtime = 0.0
        if tp.is_file():
            last_mtime = tp.stat().st_mtime
            prev_step = 0
            for ln in tp.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if any(k.startswith("val/") for k in rec):
                    val_pts.append(_compact_rec(rec))
                else:
                    step = int(rec.get("step", 0))
                    sec = rec.get("sec_per_log")
                    if isinstance(sec, (int, float)) and step > prev_step:
                        rec["derived/sec_per_step"] = round(sec / (step - prev_step), 3)
                    prev_step = step
                    for mk in ("simpo/margin", "alphapo/margin", "dpo/margin", "telemetry/m_tilde"):
                        if mk in rec:
                            rec["derived/method_margin"] = rec[mk]
                            break
                    train_pts.append(_compact_rec(rec))
        ckpts = []
        for ch in sorted(run_dir.iterdir()):
            if ch.is_dir() and (ch.name.startswith("checkpoint-") or ch.name == "final"):
                ckpts.append({"name": ch.name, "step": extract_step(ch.name), "path": str(ch)})
        ckpts.sort(key=lambda c: (c["step"] is None, c["step"] or 0, c["name"]))
        dlc = dlc_by_name.get(run_dir.name, {})
        now = time.time()
        status = dlc.get("dlc_status") or "Unknown"
        if last_mtime > 0 and (now - last_mtime) < 180:
            status = "Running"
        elif (run_dir / "final").is_dir():
            status = "Succeeded"
        elif status in ("Unknown", "Creating", "EnvPreparing") and train_pts:
            status = "Idle/Stopped"
        eval_pts = []
        ep_file = run_dir / "eval_curve.jsonl"
        if ep_file.is_file():
            for ln in ep_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    eval_pts.append(json.loads(ln))
                except Exception:
                    continue
            eval_pts.sort(key=lambda r: int(r.get("step", 0)))
        runs.append({
            "name": run_dir.name,
            "method": (cfg.get("loss_type") or infer_method(run_dir.name)).lower(),
            "config": cfg,
            "dlc": dlc,
            "status": status,
            "output_dir": str(run_dir),
            "last_update_utc": datetime.datetime.fromtimestamp(last_mtime, datetime.timezone.utc).isoformat() if last_mtime > 0 else None,
            "checkpoints": ckpts,
            "train": train_pts,
            "val": val_pts,
            "eval": eval_pts,
        })

runs.sort(key=lambda r: r.get("last_update_utc") or "", reverse=True)
raw_bytes = json.dumps({
    "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "source": f"ssh:{repo}/outputs",
    "runs": runs,
}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
sys.stdout.buffer.write(b"RGTPOGZ:" + gzip.compress(raw_bytes, compresslevel=6))
sys.stdout.buffer.flush()
'''


def _load_ssh_payload(
    ssh_host: str,
    remote_repo: str,
    remote_python: str,
    query_dlc_api: bool = False,
) -> Dict[str, Any]:
    script_b64 = base64.b64encode(REMOTE_COLLECTOR_PY.encode("utf-8")).decode("ascii")
    qflag = "1" if query_dlc_api else "0"
    remote_cmd = (
        f"{remote_python} -c "
        f"\"import base64,sys; sys.argv=['collector','{remote_repo}','{qflag}']; "
        f"exec(base64.b64decode('{script_b64}'))\""
    )
    cmd = [
        "ssh",
        "-n",
        "-o", "ConnectTimeout=8",
        "-o", "BatchMode=yes",
        ssh_host,
        remote_cmd,
    ]
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=45,
        check=False,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"SSH collection failed ({res.returncode}): {err}")
    raw = res.stdout
    marker = b"RGTPOGZ:"
    idx = raw.find(marker)
    if idx >= 0:
        data = gzip.decompress(raw[idx + len(marker):]).decode("utf-8")
        return json.loads(data)
    out = raw.decode("utf-8", errors="ignore").strip()
    start = out.find("{")
    if start < 0:
        raise RuntimeError(f"No JSON found in remote output: {out[:200]}")
    return json.loads(out[start:])


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RG-TPO · Experiment Monitor</title>
<style>
:root {
  --bg: #0b0e14;
  --bg-elev: #111622;
  --card: #151b28;
  --card-hover: #1b2334;
  --border: rgba(148, 163, 184, 0.14);
  --border-strong: rgba(148, 163, 184, 0.28);
  --text: #e6edf7;
  --text-2: #9fb0c7;
  --text-3: #64748b;
  --grid-line: rgba(148, 163, 184, 0.11);
  --accent: #f59e0b;
  --accent-soft: rgba(245, 158, 11, 0.14);
  --ok: #22c55e;
  --ok-soft: rgba(34, 197, 94, 0.14);
  --warn: #f59e0b;
  --warn-soft: rgba(245, 158, 11, 0.14);
  --danger: #f43f5e;
  --danger-soft: rgba(244, 63, 94, 0.16);
  --tooltip-bg: rgba(11, 14, 20, 0.94);
  --shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
  --font-sans: Inter, -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Segoe UI", Roboto, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}
[data-theme="light"] {
  --bg: #f5f7fb;
  --bg-elev: #ffffff;
  --card: #ffffff;
  --card-hover: #f8fafc;
  --border: rgba(15, 23, 42, 0.10);
  --border-strong: rgba(15, 23, 42, 0.22);
  --text: #0f172a;
  --text-2: #475569;
  --text-3: #94a3b8;
  --grid-line: rgba(15, 23, 42, 0.08);
  --accent: #d97706;
  --accent-soft: rgba(217, 119, 6, 0.12);
  --ok: #16a34a;
  --ok-soft: rgba(22, 163, 74, 0.12);
  --warn: #d97706;
  --warn-soft: rgba(217, 119, 6, 0.12);
  --danger: #e11d48;
  --danger-soft: rgba(225, 29, 72, 0.12);
  --tooltip-bg: rgba(255, 255, 255, 0.97);
  --shadow: 0 6px 24px rgba(15, 23, 42, 0.08);
}

* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: var(--bg); color: var(--text);
  font-family: var(--font-sans);
  font-size: 13px; line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

/* Top Navbar */
.topbar {
  position: sticky; top: 0; z-index: 40;
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 16px;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
  backdrop-filter: blur(10px);
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 10px; }
.brand-mark {
  width: 28px; height: 28px; border-radius: 8px;
  background: linear-gradient(135deg, #f59e0b 0%, #fb7185 100%);
  display: grid; place-items: center;
  font-weight: 800; font-size: 13px; color: #0b0e14;
  letter-spacing: -0.04em;
  box-shadow: 0 0 18px rgba(245, 158, 11, 0.28);
}
.brand-title { font-weight: 700; font-size: 14px; letter-spacing: -0.01em; }
.brand-sub { font-size: 11px; color: var(--text-2); }

.controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.ctrl-group {
  display: inline-flex; align-items: center; gap: 6px;
  background: var(--card); border: 1px solid var(--border);
  border-radius: 8px; padding: 4px 8px;
}
.ctrl-label { font-size: 11px; color: var(--text-2); white-space: nowrap; }
.seg { display: inline-flex; background: var(--bg); border-radius: 6px; padding: 2px; gap: 2px; }
.seg button {
  border: none; background: transparent; color: var(--text-2);
  padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 600;
  cursor: pointer; transition: all 0.14s ease;
}
.seg button.active { background: var(--card-hover); color: var(--text); box-shadow: inset 0 0 0 1px var(--border-strong); }
.btn {
  display: inline-flex; align-items: center; gap: 5px;
  background: var(--card); color: var(--text);
  border: 1px solid var(--border); border-radius: 7px;
  padding: 5px 10px; font-size: 12px; font-weight: 500;
  cursor: pointer; transition: all 0.14s ease;
}
.btn:hover { background: var(--card-hover); border-color: var(--border-strong); }
.btn.active { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
.btn-sm { padding: 3px 7px; font-size: 11px; border-radius: 6px; }

input[type="range"] {
  width: 82px; accent-color: var(--accent); cursor: pointer;
}

.status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
  background: var(--ok-soft); color: var(--ok); border: 1px solid rgba(34, 197, 94, 0.25);
}
.status-pill.idle { background: var(--card); color: var(--text-2); border-color: var(--border); }
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.dot.pulse { animation: pulse 1.8s infinite; }
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.8); }
}

/* Workspace Layout */
.workspace {
  display: grid; grid-template-columns: 270px minmax(0, 1fr);
  align-items: start;
  min-height: calc(100vh - 53px);
}
.workspace.sidebar-collapsed { grid-template-columns: 0 minmax(0, 1fr); }
.workspace.sidebar-collapsed .sidebar { display: none; }

/* Left Sidebar: W&B Runs Table */
.sidebar {
  background: var(--bg-elev);
  border-right: 1px solid var(--border);
  padding: 12px;
  display: flex; flex-direction: column; gap: 10px;
  overflow-y: auto; max-height: calc(100vh - 53px);
  position: sticky; top: 53px; z-index: 10;
  min-width: 0;
}
@media (max-width: 1100px) {
  .topbar { position: static; }
  .workspace { grid-template-columns: 236px minmax(0, 1fr); }
  .workspace.sidebar-collapsed { grid-template-columns: 0 minmax(0, 1fr); }
  .sidebar {
    position: sticky; top: 0;
    max-height: 100vh; overflow-y: auto;
    padding: 9px; gap: 8px;
    border-right: 1px solid var(--border);
  }
  .run-card { padding: 8px; }
  .run-name { font-size: 11px; }
  .mini-stat-v { font-size: 11px; }
  .main { padding: 12px 12px 32px; gap: 14px; }
}
@media (max-width: 560px) {
  .workspace { grid-template-columns: 1fr; }
  .sidebar {
    position: static; top: auto;
    border-right: none; border-bottom: 1px solid var(--border);
    max-height: none; overflow-y: visible;
  }
}
.sidebar-head { display: flex; align-items: center; justify-content: space-between; }
.sidebar-title { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-2); }
.search-input {
  width: 100%; background: var(--bg); color: var(--text);
  border: 1px solid var(--border); border-radius: 7px;
  padding: 6px 9px; font-size: 12px; outline: none;
}
.search-input:focus { border-color: var(--accent); }
.filter-pills { display: flex; gap: 4px; flex-wrap: wrap; }
.fpill {
  border: 1px solid var(--border); background: transparent; color: var(--text-2);
  padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; cursor: pointer;
}
.fpill.active { background: var(--accent-soft); color: var(--accent); border-color: rgba(245, 158, 11, 0.35); }

.run-list { display: flex; flex-direction: column; gap: 8px; }
.run-card {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px; cursor: pointer;
  transition: all 0.14s ease; position: relative;
}
.run-card:hover { background: var(--card-hover); border-color: var(--border-strong); }
.run-card.focused {
  border-color: var(--accent);
  box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.25);
}
.run-card.hidden-run { opacity: 0.45; }
.run-top { display: flex; align-items: flex-start; gap: 8px; }
.run-vis {
  width: 15px; height: 15px; border-radius: 4px; flex-shrink: 0; margin-top: 2px;
  display: grid; place-items: center; border: 1.5px solid currentColor;
  font-size: 10px; font-weight: 800; color: #fff; cursor: pointer;
}
.run-vis.off { background: transparent !important; color: transparent; }
.run-name-wrap { flex: 1; min-width: 0; }
.run-name {
  font-weight: 600; font-size: 12px; color: var(--text);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.run-badges { display: flex; align-items: center; gap: 5px; margin-top: 4px; flex-wrap: wrap; }
.badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 6px; border-radius: 5px; font-size: 10px; font-weight: 700;
  letter-spacing: 0.02em;
}
.badge-running { background: var(--ok-soft); color: var(--ok); }
.badge-stopped { background: rgba(148, 163, 184, 0.14); color: var(--text-2); }
.badge-failed { background: var(--danger-soft); color: var(--danger); }
.badge-done { background: rgba(56, 189, 248, 0.14); color: #38bdf8; }
.badge-hp { background: var(--bg); color: var(--text-2); border: 1px solid var(--border); font-weight: 500; }

.run-mini-grid {
  display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px;
  margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border);
}
.mini-stat-k { font-size: 10px; color: var(--text-3); }
.mini-stat-v { font-size: 12px; font-weight: 600; color: var(--text); }

/* Main Content */
.main { padding: 16px 18px 36px; display: flex; flex-direction: column; gap: 18px; min-width: 0; }

/* KPI Highlight Strip */
.kpi-strip {
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px;
}
@media (max-width: 1480px) { .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 1100px) { .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 680px) { .kpi-strip { grid-template-columns: 1fr; } }
.kpi-card {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 12px 14px; display: flex; flex-direction: column; gap: 6px;
  position: relative; overflow: hidden;
}
.kpi-card::before {
  content: ""; position: absolute; left: 0; top: 0; right: 0; height: 2px;
  background: var(--kpi-accent, var(--accent)); opacity: 0.75;
}
.kpi-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.kpi-label { font-size: 11px; font-weight: 600; color: var(--text-2); }
.kpi-val { font-size: 21px; font-weight: 700; letter-spacing: -0.02em; }
.kpi-sub { font-size: 11px; color: var(--text-2); display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
.delta-up { color: var(--ok); font-weight: 600; }
.delta-warn { color: var(--warn); font-weight: 600; }
.delta-bad { color: var(--danger); font-weight: 600; }
.vram-bar { width: 100%; height: 5px; background: var(--bg); border-radius: 999px; overflow: hidden; margin-top: 2px; }
.vram-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #a78bfa); border-radius: 999px; }

/* Section Panels */
.section { display: flex; flex-direction: column; gap: 10px; }
.section-head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 6px 2px; cursor: pointer; user-select: none;
  border-bottom: 1px solid var(--border);
}
.section-title-wrap { display: flex; align-items: center; gap: 8px; }
.section-chev { color: var(--text-3); font-size: 11px; transition: transform 0.15s; }
.section.collapsed .section-chev { transform: rotate(-90deg); }
.section.collapsed .chart-grid { display: none; }
.section-title { font-size: 13px; font-weight: 700; letter-spacing: 0.01em; }
.section-desc { font-size: 11px; color: var(--text-3); }

.chart-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px;
}
.chart-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
@media (max-width: 1150px) { .chart-grid, .chart-grid.cols-3 { grid-template-columns: 1fr; } }

.chart-card {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 11px 12px 10px; display: flex; flex-direction: column; gap: 6px;
  transition: border-color 0.14s ease;
}
.chart-card:hover { border-color: var(--border-strong); }
.chart-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.chart-title-wrap { min-width: 0; }
.chart-title { font-size: 12.5px; font-weight: 700; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.chart-key { font-size: 10.5px; color: var(--text-3); }
.chart-actions { display: flex; align-items: center; gap: 4px; flex-shrink: 0; }
.icon-btn {
  border: 1px solid var(--border); background: transparent; color: var(--text-2);
  border-radius: 5px; padding: 2px 6px; font-size: 10.5px; font-weight: 600; cursor: pointer;
}
.icon-btn:hover { background: var(--card-hover); color: var(--text); }
.icon-btn.active { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }

.chart-svg-wrap { position: relative; width: 100%; height: 225px; user-select: none; }
.chart-svg { width: 100%; height: 100%; display: block; cursor: crosshair; }
.chart-empty {
  height: 100%; display: grid; place-items: center;
  color: var(--text-3); font-size: 11.5px; border: 1px dashed var(--border); border-radius: 8px;
}

.chart-legend {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  font-size: 11px; color: var(--text-2); padding-top: 2px;
}
.leg-item {
  display: inline-flex; align-items: center; gap: 5px;
  cursor: pointer; padding: 2px 6px; border-radius: 5px;
  border: 1px solid transparent; transition: all 0.12s ease; user-select: none;
}
.leg-item:hover { background: var(--card-hover); border-color: var(--border); }
.leg-item.off { opacity: 0.42; text-decoration: line-through; }
.leg-item.off .leg-dot { opacity: 0.35; }
.leg-dot { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
.leg-val { color: var(--text); font-weight: 600; }

/* Floating Tooltip */
#tooltip {
  position: fixed; z-index: 90; pointer-events: none; display: none;
  min-width: 220px; max-width: 340px;
  background: var(--tooltip-bg); border: 1px solid var(--border-strong);
  border-radius: 9px; padding: 9px 11px; box-shadow: var(--shadow);
  backdrop-filter: blur(8px);
}
.tt-head {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 11px; font-weight: 700; color: var(--text-2);
  padding-bottom: 5px; margin-bottom: 6px; border-bottom: 1px solid var(--border);
}
.tt-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 3px 0; font-size: 11.5px; }
.tt-left { display: flex; align-items: center; gap: 6px; min-width: 0; }
.tt-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 155px; }
.tt-val { font-weight: 700; }
.tt-raw { color: var(--text-3); font-size: 10.5px; margin-left: 4px; }

/* Comparison Table */
.table-wrap {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  overflow-x: auto;
}
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
th { font-size: 11px; color: var(--text-2); font-weight: 700; background: var(--bg-elev); position: sticky; top: 0; }
tr:last-child td { border-bottom: none; }
tr:hover td { background: var(--card-hover); }
.ckpt-chip {
  display: inline-block; padding: 1px 6px; margin: 1px 3px 1px 0;
  border-radius: 5px; background: var(--bg); border: 1px solid var(--border);
  font-size: 10.5px; color: var(--text-2); cursor: pointer;
}
.ckpt-chip:hover { border-color: var(--accent); color: var(--accent); }

/* Fullscreen Modal */
.modal {
  position: fixed; inset: 0; z-index: 80; display: none;
  background: rgba(5, 8, 14, 0.72); backdrop-filter: blur(4px);
  align-items: center; justify-content: center; padding: 24px;
}
.modal.open { display: flex; }
.modal-box {
  width: min(1120px, 95vw); background: var(--card);
  border: 1px solid var(--border-strong); border-radius: 14px;
  padding: 16px 18px; box-shadow: var(--shadow);
  display: flex; flex-direction: column; gap: 10px;
}
.modal-svg-wrap { height: 64vh; position: relative; }

/* Toast */
#toast {
  position: fixed; bottom: 18px; right: 18px; z-index: 95;
  background: var(--card-hover); border: 1px solid var(--accent);
  color: var(--text); padding: 8px 13px; border-radius: 8px;
  font-size: 12px; box-shadow: var(--shadow); display: none;
}
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <button class="btn btn-sm" id="btnSidebar" title="Toggle Runs Sidebar">☰</button>
    <div class="brand-mark">RG</div>
    <div>
      <div class="brand-title">RG-TPO · Experiment Monitor</div>
      <div class="brand-sub" id="subHeader">W&amp;B-Style Telemetry &amp; Anti-Collapse X-Ray</div>
    </div>
    <span class="status-pill" id="liveBadge"><span class="dot pulse"></span><span id="liveText">Loading...</span></span>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <span class="ctrl-label">X-Axis</span>
      <div class="seg" id="segX">
        <button data-val="step" class="active">Step</button>
        <button data-val="epoch">Epoch</button>
      </div>
    </div>

    <div class="ctrl-group" title="W&B Exponential Moving Average Smoothing">
      <span class="ctrl-label">Smooth</span>
      <input type="range" id="smoothSlider" min="0" max="0.95" step="0.05" value="0.35">
      <span class="mono" id="smoothVal" style="font-size:11px;min-width:28px;text-align:right">0.35</span>
    </div>

    <div class="ctrl-group">
      <span class="ctrl-label">Grid</span>
      <div class="seg" id="segCols">
        <button data-val="2" class="active">2 Col</button>
        <button data-val="3">3 Col</button>
      </div>
    </div>

    <button class="btn active" id="btnCkpt" title="Show saved checkpoint vertical lines">Ckpt Markers</button>
    <button class="btn" id="btnResetZoom" style="display:none">Reset Zoom</button>
    <button class="btn" id="btnRestoreCharts" style="display:none"></button>
    <button class="btn" id="btnAutoRefresh" style="display:none">Auto 15s</button>
    <button class="btn" id="btnRefresh" style="display:none">↻ Refresh</button>
    <label class="btn" style="cursor:pointer" title="Overlay any local telemetry.jsonl">+ JSONL<input type="file" id="fileImport" accept=".jsonl,.json" style="display:none"></label>
    <button class="btn" id="btnTheme" title="Switch Dark/Light theme">☀ / ☾</button>
  </div>
</header>

<div class="workspace" id="workspace">
  <aside class="sidebar">
    <div class="sidebar-head">
      <span class="sidebar-title">Runs (<span id="runCount">0</span>)</span>
      <div style="display:flex;gap:4px">
        <button class="btn btn-sm" id="btnShowAll">All</button>
        <button class="btn btn-sm" id="btnHideAll">None</button>
      </div>
    </div>
    <input class="search-input" id="searchInput" placeholder="Search run name / job id...">
    <div class="filter-pills" id="methodFilters">
      <button class="fpill active" data-method="all">All</button>
      <button class="fpill" data-method="rg_tpo">RG-TPO</button>
      <button class="fpill" data-method="simpo">SimPO</button>
      <button class="fpill" data-method="alphapo">AlphaPO</button>
      <button class="fpill" data-method="dpo">DPO</button>
    </div>
    <div class="filter-pills" id="regimeFilters" style="margin-top:4px">
      <button class="fpill active" data-regime="all">All LR</button>
      <button class="fpill" data-regime="orig">原配置 Cosine</button>
      <button class="fpill" data-regime="const">Constant LR</button>
    </div>
    <div class="run-list" id="runList"></div>
  </aside>

  <main class="main">
    <section class="kpi-strip" id="kpiStrip"></section>
    <div id="sectionsHost"></div>
    <section class="section">
      <div class="section-head" onclick="this.parentElement.classList.toggle('collapsed')">
        <div class="section-title-wrap">
          <span class="section-chev">▼</span>
          <span class="section-title">Run Comparison &amp; Checkpoints</span>
          <span class="section-desc">点击 checkpoint 复制路径；点击行切换顶部高亮焦点</span>
        </div>
      </div>
      <div class="table-wrap">
        <table id="compareTable"></table>
      </div>
    </section>
  </main>
</div>

<div id="tooltip"></div>

<div class="modal" id="chartModal">
  <div class="modal-box">
    <div class="chart-head">
      <div>
        <div class="chart-title" id="modalTitle" style="font-size:15px"></div>
        <div class="chart-key mono" id="modalKey"></div>
      </div>
      <div class="chart-actions">
        <button class="btn btn-sm" id="modalLogBtn">Log Y</button>
        <button class="btn btn-sm" id="modalPngBtn">PNG</button>
        <button class="btn btn-sm" id="modalCloseBtn">✕ Close</button>
      </div>
    </div>
    <div class="modal-svg-wrap" id="modalSvgWrap"></div>
    <div class="chart-legend" id="modalLegend"></div>
  </div>
</div>

<div id="toast"></div>

<script>
const EMBEDDED_DATA = __EMBEDDED_DATA__;
const LIVE_API = __LIVE_API__;

const METHOD_PALETTE = {
  rg_tpo:  ['#f59e0b', '#fbbf24', '#ea580c', '#fde047'],
  simpo:   ['#38bdf8', '#0ea5e9', '#06b6d4', '#7dd3fc'],
  alphapo: ['#a78bfa', '#c084fc', '#818cf8', '#e879f9'],
  dpo:     ['#fb7185', '#f43f5e', '#ec4899', '#fda4af'],
  unknown: ['#94a3b8', '#2dd4bf', '#a3e635', '#fb923c'],
};

const METHOD_LABEL = {
  rg_tpo: 'RG-TPO',
  simpo: 'SimPO',
  alphapo: 'AlphaPO',
  dpo: 'DPO',
  unknown: 'Custom',
};

const CHART_SECTIONS = [
  {
    id: 'eval_orig',
    title: 'Real Eval · 原配置公平对比 (1 Epoch + Cosine, 0 → 468)',
    desc: '各方法官方 1 epoch + cosine 配置的 AlpacaEval 2 × Skywork-Reward-V2 真实生成评测',
    charts: [
      { id: 'eval_orig_wr', title: 'Win Rate vs Base (%) · 原配置 Cosine', key: 'eval/win_rate_vs_base_pct', source: 'eval', regime: 'orig', fmt: 2, suffix: '%', refLine: 50.0, refLabel: 'Base 50%' },
      { id: 'eval_orig_rm', title: 'Mean Skywork-RM · 原配置 Cosine', key: 'eval/mean_rm_score', source: 'eval', regime: 'orig', fmt: 4, baselineEval: 'eval/mean_rm_score' },
      { id: 'eval_orig_len', title: 'Avg Tokens · 原配置 Cosine', key: 'eval/avg_tokens', source: 'eval', regime: 'orig', fmt: 1, baselineEval: 'eval/avg_tokens' },
      { id: 'eval_orig_rep3', title: '3-Gram Rep3 · 原配置 Cosine', key: 'eval/avg_rep3_rate', source: 'eval', regime: 'orig', fmt: 3, pct: true },
    ],
  },
  {
    id: 'eval_const',
    title: 'Real Eval · 长程防衰退压力测试 (Constant LR, 0 → 1600)',
    desc: '恒定学习率长程多 epoch 压力测试（观察 Likelihood Displacement 与后期坍塌）',
    charts: [
      { id: 'eval_const_wr', title: 'Win Rate vs Base (%) · Constant LR', key: 'eval/win_rate_vs_base_pct', source: 'eval', regime: 'const', fmt: 2, suffix: '%', refLine: 50.0, refLabel: 'Base 50%' },
      { id: 'eval_const_rm', title: 'Mean Skywork-RM · Constant LR', key: 'eval/mean_rm_score', source: 'eval', regime: 'const', fmt: 4, baselineEval: 'eval/mean_rm_score' },
      { id: 'eval_const_len', title: 'Avg Tokens · Constant LR', key: 'eval/avg_tokens', source: 'eval', regime: 'const', fmt: 1, baselineEval: 'eval/avg_tokens' },
      { id: 'eval_const_rep3', title: '3-Gram Rep3 · Constant LR', key: 'eval/avg_rep3_rate', source: 'eval', regime: 'const', fmt: 3, pct: true },
    ],
  },
  {
    id: 'core',
    title: 'Core Alignment & Validation · 核心对齐与验证',
    desc: '损失收敛、偏好 Margin 与 500 条 Prompt-Disjoint 验证集准确率',
    charts: [
      { id: 'train_loss', title: 'Train Loss', key: 'loss/total', source: 'train', fmt: 4 },
      { id: 'val_loss', title: 'Val Loss (500 pairs)', key: 'val/loss/total', source: 'val', fmt: 4 },
      { id: 'method_margin', title: 'Preference Margin (Method)', key: 'derived/method_margin', source: 'train', fmt: 4 },
      { id: 'val_acc', title: 'Val Log-Prob Accuracy', key: 'val/telemetry/logp_acc', source: 'val', fmt: 4, pct: true },
      { id: 'train_acc', title: 'Train Log-Prob Accuracy', key: 'telemetry/logp_acc', source: 'train', fmt: 4, pct: true },
      { id: 'm_tilde', title: 'Unified Self-Gauged Margin (m_tilde)', key: 'telemetry/m_tilde', source: 'train', fmt: 4 },
    ],
  },
  {
    id: 'xray',
    title: 'Anti-Collapse & Dynamics X-Ray · 防衰退与坍塌诊断',
    desc: '核心监控：Winner 概率下跌 (Likelihood Displacement) 与熵坍塌 (重复/僵化)',
    charts: [
      { id: 'pbar_w', title: 'Winner Avg Prob (pbar_w) · LD 探针', key: 'telemetry/pbar_w', source: 'train', fmt: 4, baselineVal: 'val/telemetry/pbar_w' },
      { id: 'pbar_l', title: 'Loser Avg Prob (pbar_l)', key: 'telemetry/pbar_l', source: 'train', fmt: 4 },
      { id: 'val_pbar_w', title: 'Val Winner Avg Prob (val/pbar_w)', key: 'val/telemetry/pbar_w', source: 'val', fmt: 4 },
      { id: 'avg_logp_w', title: 'Winner Avg Log-Prob', key: 'telemetry/avg_logp_w', source: 'train', fmt: 4 },
      { id: 'avg_logp_l', title: 'Loser Avg Log-Prob', key: 'telemetry/avg_logp_l', source: 'train', fmt: 4 },
      { id: 'tsallis_w', title: 'Tsallis-2 Entropy (Winner)', key: 'telemetry/tsallis_ent_w', source: 'train', fmt: 4 },
      { id: 'tsallis_l', title: 'Tsallis-2 Entropy (Loser)', key: 'telemetry/tsallis_ent_l', source: 'train', fmt: 4 },
      { id: 'shannon_w', title: 'Shannon Entropy (Winner)', key: 'telemetry/shannon_ent_w', source: 'train', fmt: 4 },
      { id: 'shannon_l', title: 'Shannon Entropy (Loser)', key: 'telemetry/shannon_ent_l', source: 'train', fmt: 4 },
    ],
  },
  {
    id: 'rgtpo',
    title: 'RG-TPO Redescending Gate & Manifold · 红降门控诊断',
    desc: '仅当存在 RG-TPO 实验时自动展开',
    onlyIfMethod: 'rg_tpo',
    charts: [
      { id: 'rg_wp', title: 'Redescending Bell Weight (w_p)', key: 'rgtpo/w_p_mean', source: 'train', fmt: 4 },
      { id: 'rg_active', title: 'Active Bell Fraction', key: 'rgtpo/active_bell_frac', source: 'train', fmt: 4, pct: true },
      { id: 'rg_sat', title: 'Saturated Pair Fraction', key: 'rgtpo/sat_frac', source: 'train', fmt: 4, pct: true },
      { id: 'rg_rej', title: 'Rejected Noisy Pair Fraction', key: 'rgtpo/rej_frac', source: 'train', fmt: 4, pct: true },
    ],
  },
  {
    id: 'sys',
    title: 'Optimization & Hardware · 优化稳定性与系统资源',
    desc: '梯度范数、学习率轨迹、单步耗时与显存峰值',
    charts: [
      { id: 'grad_norm', title: 'Gradient Norm', key: 'grad_norm', source: 'train', fmt: 2, allowLog: true },
      { id: 'lr', title: 'Learning Rate', key: 'lr', source: 'train', sci: true },
      { id: 'sec_step', title: 'Step Latency (sec / step)', key: 'derived/sec_per_step', source: 'train', fmt: 2 },
      { id: 'vram', title: 'Peak GPU VRAM (GB)', key: 'peak_vram_gb', source: 'train', fmt: 1 },
    ],
  },
];

const state = {
  payload: EMBEDDED_DATA,
  hiddenRuns: new Set(JSON.parse(localStorage.getItem('rgtpo_hidden_runs') || '[]')),
  hiddenCharts: new Set(JSON.parse(localStorage.getItem('rgtpo_hidden_charts') || '[]')),
  focusedRun: null,
  hoveredRun: null,
  xAxis: 'step',
  smooth: 0.35,
  cols: 2,
  showCkpt: true,
  search: '',
  methodFilter: 'all',
  regimeFilter: 'all',
  zoomRange: null, // [xMin, xMax]
  logCharts: new Set(),
  syncHoverX: null,
  modalChart: null,
  autoRefresh: !!LIVE_API,
  refreshTimer: null,
};

function assignColors(runs) {
  const counts = {};
  runs.forEach((r) => {
    const m = METHOD_PALETTE[r.method] ? r.method : 'unknown';
    const idx = counts[m] || 0;
    counts[m] = idx + 1;
    const pal = METHOD_PALETTE[m];
    r._color = pal[idx % pal.length];
  });
}

function emaSmooth(points, alpha) {
  if (!alpha || alpha <= 0 || points.length <= 1) return points.map((p) => p.y);
  let last = points[0].y;
  return points.map((p, i) => {
    if (i === 0) return last;
    last = alpha * last + (1 - alpha) * p.y;
    return last;
  });
}

function fmtNum(v, chart = {}) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  if (chart.sci) return Number(v).toExponential(2);
  if (chart.pct) return (Number(v) * 100).toFixed(2) + '%';
  const d = chart.fmt !== undefined ? chart.fmt : 4;
  return Number(v).toFixed(d) + (chart.suffix || '');
}

function fmtTimeLocal(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString([], { hour12: false }) + ' (' + d.toLocaleDateString() + ')';
}

function toast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = 'none'; }, 2200);
}

function copyText(txt, label) {
  if (navigator.clipboard) {
    navigator.clipboard.writeText(txt).then(() => toast('已复制: ' + (label || txt)));
  } else {
    toast(txt);
  }
}

function runRegime(r) {
  const cfg = r.config || {};
  const sched = String(cfg.lr_scheduler_type || '').toLowerCase();
  if (sched === 'constant' || cfg.run_forever) return 'const';
  if (sched === 'cosine') return 'orig';
  const low = (r.name || '').toLowerCase();
  if (low.includes('1ep_cos') || low.includes('_cos_')) return 'orig';
  if (low.includes('_inf_') || low.includes('1600s') || low.includes('const')) return 'const';
  return 'orig';
}

function visibleRuns(chartRegime = null) {
  return state.payload.runs.filter((r) => {
    if (state.hiddenRuns.has(r.name)) return false;
    if (state.methodFilter !== 'all' && r.method !== state.methodFilter) return false;
    const reg = runRegime(r);
    if (chartRegime && reg !== chartRegime) return false;
    if (!chartRegime && state.regimeFilter !== 'all' && reg !== state.regimeFilter) return false;
    if (state.search) {
      const q = state.search.toLowerCase();
      const jid = (r.dlc && r.dlc.job_id) || '';
      if (!r.name.toLowerCase().includes(q) && !jid.toLowerCase().includes(q)) return false;
    }
    return true;
  });
}

function sidebarRuns(chartRegime = null) {
  return state.payload.runs.filter((r) => {
    if (state.methodFilter !== 'all' && r.method !== state.methodFilter) return false;
    const reg = runRegime(r);
    if (chartRegime && reg !== chartRegime) return false;
    if (!chartRegime && state.regimeFilter !== 'all' && reg !== state.regimeFilter) return false;
    if (state.search) {
      const q = state.search.toLowerCase();
      const jid = (r.dlc && r.dlc.job_id) || '';
      if (!r.name.toLowerCase().includes(q) && !jid.toLowerCase().includes(q)) return false;
    }
    return true;
  });
}

function getSeries(run, chart) {
  const arr = chart.source === 'val' ? (run.val || []) : (chart.source === 'eval' ? (run.eval || []) : (run.train || []));
  const pts = [];
  for (const rec of arr) {
    const y = rec[chart.key];
    if (typeof y !== 'number' || !Number.isFinite(y)) continue;
    const x = state.xAxis === 'epoch' ? Number(rec.epoch ?? 0) : Number(rec.step ?? 0);
    pts.push({ x, y, step: Number(rec.step ?? 0), epoch: Number(rec.epoch ?? 0) });
  }
  return pts;
}

function statusBadgeClass(st) {
  const s = (st || '').toLowerCase();
  if (s.includes('run')) return 'badge-running';
  if (s.includes('fail') || s.includes('err')) return 'badge-failed';
  if (s.includes('succ') || s.includes('done')) return 'badge-done';
  return 'badge-stopped';
}

function saveHiddenPrefs() {
  try {
    localStorage.setItem('rgtpo_hidden_runs', JSON.stringify([...state.hiddenRuns]));
    localStorage.setItem('rgtpo_hidden_charts', JSON.stringify([...state.hiddenCharts]));
  } catch (_) {}
}

function toggleRunVisibility(name) {
  if (state.hiddenRuns.has(name)) state.hiddenRuns.delete(name);
  else state.hiddenRuns.add(name);
  saveHiddenPrefs();
  renderAll();
}

function renderTopStatus() {
  const runs = state.payload.runs || [];
  const running = runs.filter((r) => (r.status || '').toLowerCase().includes('run'));
  const badge = document.getElementById('liveBadge');
  const txt = document.getElementById('liveText');
  if (running.length > 0) {
    badge.className = 'status-pill';
    const jid = running[0].dlc && running[0].dlc.job_id ? ' · ' + running[0].dlc.job_id : '';
    txt.textContent = `${running.length} Running${jid}`;
  } else {
    badge.className = 'status-pill idle';
    txt.textContent = `${runs.length} Run${runs.length === 1 ? '' : 's'} (Snapshot)`;
  }
  const sub = document.getElementById('subHeader');
  const modeTag = LIVE_API ? 'Live Mode' : 'Standalone Snapshot';
  sub.textContent = `${modeTag} · Updated ${fmtTimeLocal(state.payload.generated_utc)}`;
  document.getElementById('btnResetZoom').style.display = state.zoomRange ? '' : 'none';
  const btnRC = document.getElementById('btnRestoreCharts');
  if (btnRC) {
    if (state.hiddenCharts.size > 0) {
      btnRC.style.display = '';
      btnRC.textContent = `恢复隐藏图表 (${state.hiddenCharts.size})`;
    } else {
      btnRC.style.display = 'none';
    }
  }
}

function renderSidebar() {
  const runs = sidebarRuns();
  document.getElementById('runCount').textContent = runs.length;
  const host = document.getElementById('runList');
  if (!runs.length) {
    host.innerHTML = '<div style="color:var(--text-3);padding:16px 4px;text-align:center">No matching runs</div>';
    return;
  }
  host.innerHTML = runs.map((r) => {
    const isHidden = state.hiddenRuns.has(r.name);
    const isFocused = state.focusedRun === r.name;
    const lastT = r.train.length ? r.train[r.train.length - 1] : null;
    const cfg = r.config || {};
    const hps = [];
    if (r.method === 'rg_tpo' && cfg.tau !== undefined) hps.push(`τ=${cfg.tau}`);
    if (r.method !== 'rg_tpo' && cfg.beta !== undefined) hps.push(`β=${cfg.beta}`);
    if ((r.method === 'simpo' || r.method === 'alphapo') && cfg.gamma_beta_ratio !== undefined) hps.push(`γ/β=${cfg.gamma_beta_ratio}`);
    if (r.method === 'alphapo' && cfg.alpha !== undefined) hps.push(`α=${cfg.alpha}`);
    if (cfg.learning_rate !== undefined) hps.push(`lr=${Number(cfg.learning_rate).toExponential(1)}`);
    hps.push(runRegime(r) === 'const' ? 'const LR' : '1ep cos');
    const jid = r.dlc && r.dlc.job_id ? `<span class="badge badge-hp mono">${r.dlc.job_id}</span>` : '';
    return `
      <div class="run-card ${isFocused ? 'focused' : ''} ${isHidden ? 'hidden-run' : ''}" data-run="${r.name}">
        <div class="run-top">
          <div class="run-vis ${isHidden ? 'off' : ''}" data-toggle="${r.name}" style="background:${r._color};border-color:${r._color}">✓</div>
          <div class="run-name-wrap">
            <div class="run-name" title="${r.name}">${r.name}</div>
            <div class="run-badges">
              <span class="badge" style="background:${r._color}24;color:${r._color}">${METHOD_LABEL[r.method] || r.method}</span>
              <span class="badge ${statusBadgeClass(r.status)}">${r.status}</span>
              ${jid}
            </div>
            <div class="run-badges" style="margin-top:4px">
              ${hps.map((h) => `<span class="badge badge-hp mono">${h}</span>`).join('')}
            </div>
          </div>
        </div>
        <div class="run-mini-grid mono">
          <div><div class="mini-stat-k">Step / Ep</div><div class="mini-stat-v">${lastT ? `${lastT.step} (${Number(lastT.epoch).toFixed(2)})` : '—'}</div></div>
          <div><div class="mini-stat-k">Train Loss</div><div class="mini-stat-v">${lastT ? fmtNum(lastT['loss/total'], {fmt: 4}) : '—'}</div></div>
          <div><div class="mini-stat-k">pbar_w</div><div class="mini-stat-v">${lastT ? fmtNum(lastT['telemetry/pbar_w'], {fmt: 3}) : '—'}</div></div>
          <div><div class="mini-stat-k">VRAM</div><div class="mini-stat-v">${lastT && lastT.peak_vram_gb ? lastT.peak_vram_gb.toFixed(1) + ' GB' : '—'}</div></div>
        </div>
      </div>`;
  }).join('');

  host.querySelectorAll('.run-card').forEach((card) => {
    const name = card.dataset.run;
    card.addEventListener('click', (e) => {
      if (e.target.dataset.toggle) {
        e.stopPropagation();
        toggleRunVisibility(name);
        return;
      }
      state.focusedRun = name;
      renderSidebar();
      renderKPIs();
      renderTable();
    });
    card.addEventListener('mouseenter', () => {
      state.hoveredRun = name;
      updateHoverDimming();
    });
    card.addEventListener('mouseleave', () => {
      state.hoveredRun = null;
      updateHoverDimming();
    });
  });
}

function renderKPIs() {
  const host = document.getElementById('kpiStrip');
  const runs = state.payload.runs || [];
  const run = runs.find((r) => r.name === state.focusedRun) || runs[0];
  if (!run) {
    host.innerHTML = '<div class="kpi-card"><div class="kpi-label">No runs found</div><div class="kpi-val">—</div></div>';
    return;
  }
  const cfg = run.config || {};
  const lastT = run.train.length ? run.train[run.train.length - 1] : {};
  const val0 = run.val.length ? run.val[0] : {};
  const lastV = run.val.length ? run.val[run.val.length - 1] : {};
  const step = Number(lastT.step || 0);
  const ep = Number(lastT.epoch || 0);
  const saveSteps = Number(cfg.save_steps || 200);
  const toNextCkpt = saveSteps - (step % saveSteps || 0);

  // Average step latency over last 10 points
  const latPts = run.train.map((p) => p['derived/sec_per_step']).filter((v) => typeof v === 'number');
  const avgLat = latPts.length ? latPts.slice(-10).reduce((a, b) => a + b, 0) / Math.min(latPts.length, 10) : null;
  const minPerEp = avgLat ? ((avgLat * 467) / 60).toFixed(0) : null;

  // Likelihood Displacement watchdog
  const pw0 = val0['val/telemetry/pbar_w'] ?? (run.train[0] && run.train[0]['telemetry/pbar_w']);
  const pwCur = lastT['telemetry/pbar_w'];
  const pwDelta = (pw0 !== undefined && pwCur !== undefined) ? (pwCur - pw0) : null;
  let ldBadge = '<span class="badge badge-running">Healthy</span>';
  let ldClass = 'delta-up';
  if (pwDelta !== null && pwDelta < -0.08) {
    ldBadge = '<span class="badge badge-failed">⚠ LD Alert</span>';
    ldClass = 'delta-bad';
  } else if (pwDelta !== null && pwDelta < -0.03) {
    ldBadge = '<span class="badge" style="background:var(--warn-soft);color:var(--warn)">Drifting</span>';
    ldClass = 'delta-warn';
  }

  // Entropy watchdog
  const ent0 = val0['val/telemetry/tsallis_ent_w'] ?? (run.train[0] && run.train[0]['telemetry/tsallis_ent_w']);
  const entCur = lastT['telemetry/tsallis_ent_w'];
  const entDelta = (ent0 !== undefined && entCur !== undefined) ? (entCur - ent0) : null;
  let entBadge = '<span class="badge badge-running">Healthy</span>';
  if (entCur !== undefined && entCur < 0.03) {
    entBadge = '<span class="badge badge-failed">⚠ Collapse</span>';
  } else if (entCur !== undefined && entCur < 0.06) {
    entBadge = '<span class="badge" style="background:var(--warn-soft);color:var(--warn)">Sharpening</span>';
  }

  // Grad norm & LR
  const gns = run.train.map((p) => p.grad_norm).filter((v) => typeof v === 'number');
  const maxGn = gns.length ? Math.max(...gns) : null;
  const vram = Number(lastT.peak_vram_gb || 0);
  const vramPct = Math.min(100, (vram / 140) * 100);
  const warmSteps = Number(cfg.warmup_steps > 0 ? cfg.warmup_steps : 47);
  const phaseTag = step < warmSteps ? `Warmup ${step}/${warmSteps}` : (cfg.run_forever ? 'Constant ∞' : cfg.lr_scheduler_type || 'const');

  const valAccCur = lastV['val/telemetry/logp_acc'];
  const valAcc0 = val0['val/telemetry/logp_acc'];
  const valAccDelta = (valAccCur !== undefined && valAcc0 !== undefined && run.val.length > 1) ? (valAccCur - valAcc0) : null;

  host.innerHTML = `
    <div class="kpi-card" style="--kpi-accent:${run._color}">
      <div class="kpi-head">
        <span class="kpi-label">进度与吞吐 · ${METHOD_LABEL[run.method] || run.method}</span>
        <span class="badge ${statusBadgeClass(run.status)}">${run.status}</span>
      </div>
      <div class="kpi-val mono">Step ${step} <span style="font-size:13px;color:var(--text-2);font-weight:500">ep ${ep.toFixed(3)}</span></div>
      <div class="kpi-sub mono">
        <span>${avgLat ? avgLat.toFixed(1) + ' s/step' : '—'}${minPerEp ? ` (~${minPerEp}m/ep)` : ''}</span>
        <span>下个 ckpt: +${toNextCkpt}</span>
      </div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#38bdf8">
      <div class="kpi-head">
        <span class="kpi-label">对齐表现 · Loss &amp; Val Acc</span>
        <span class="mono" style="font-size:11px;color:var(--text-2)">m=${fmtNum(lastT['derived/method_margin'], {fmt: 3})}</span>
      </div>
      <div class="kpi-val mono">${fmtNum(lastT['loss/total'], {fmt: 4})}</div>
      <div class="kpi-sub mono">
        <span>Val Acc: <b>${fmtNum(valAccCur, {pct: true})}</b>${valAccDelta !== null ? ` <span class="${valAccDelta >= 0 ? 'delta-up' : 'delta-bad'}">(${valAccDelta >= 0 ? '+' : ''}${(valAccDelta*100).toFixed(1)}%)</span>` : ''}</span>
        <span>Tr Acc: ${fmtNum(lastT['telemetry/logp_acc'], {pct: true})}</span>
      </div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#22c55e">
      <div class="kpi-head">
        <span class="kpi-label">Likelihood Displacement 探针</span>
        ${ldBadge}
      </div>
      <div class="kpi-val mono">${fmtNum(pwCur, {fmt: 4})} <span style="font-size:12px" class="${ldClass}">${pwDelta !== null ? (pwDelta >= 0 ? '+' : '') + pwDelta.toFixed(4) : ''}</span></div>
      <div class="kpi-sub mono">
        <span>Step0: ${fmtNum(pw0, {fmt: 4})}</span>
        <span>logp_w: ${fmtNum(lastT['telemetry/avg_logp_w'], {fmt: 3})}</span>
      </div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#a78bfa">
      <div class="kpi-head">
        <span class="kpi-label">熵与复读坍塌监控 (Tsallis)</span>
        ${entBadge}
      </div>
      <div class="kpi-val mono">${fmtNum(entCur, {fmt: 4})} <span style="font-size:12px;color:var(--text-2)">${entDelta !== null ? (entDelta >= 0 ? '+' : '') + entDelta.toFixed(4) : ''}</span></div>
      <div class="kpi-sub mono">
        <span>Ent_l: ${fmtNum(lastT['telemetry/tsallis_ent_l'], {fmt: 4})}</span>
        <span>Shannon_w: ${fmtNum(lastT['telemetry/shannon_ent_w'], {fmt: 3})}</span>
      </div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#f59e0b">
      <div class="kpi-head">
        <span class="kpi-label">梯度 / LR / 显存</span>
        <span class="badge badge-hp mono">${phaseTag}</span>
      </div>
      <div class="kpi-val mono">${vram > 0 ? vram.toFixed(1) + ' GB' : '—'} <span style="font-size:12px;color:var(--text-2)">/ 140G</span></div>
      <div class="vram-bar"><div class="vram-fill" style="width:${vramPct}%"></div></div>
      <div class="kpi-sub mono">
        <span>gn: ${fmtNum(lastT.grad_norm, {fmt: 1})} (max ${fmtNum(maxGn, {fmt: 0})})</span>
        <span>ckpts: ${run.checkpoints.length}</span>
      </div>
    </div>
  `;
}

function niceTicks(minV, maxV, count = 5) {
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0, 1];
  if (Math.abs(maxV - minV) < 1e-12) {
    const pad = Math.abs(minV) * 0.1 || 0.1;
    minV -= pad; maxV += pad;
  }
  const span = maxV - minV;
  const rawStep = span / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const start = Math.floor(minV / step) * step;
  const ticks = [];
  for (let v = start; v <= maxV + step * 0.5; v += step) {
    ticks.push(Number(v.toPrecision(10)));
    if (ticks.length > 12) break;
  }
  return ticks;
}

const chartRegistry = new Map();

function drawChart(container, legendEl, chart, isModal = false) {
  const runs = visibleRuns(chart.regime || null);
  const isLog = state.logCharts.has(chart.id);
  const seriesList = [];
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;

  for (const r of runs) {
    let pts = getSeries(r, chart);
    if (isLog) pts = pts.filter((p) => p.y > 0);
    if (!pts.length) continue;
    const smoothYs = chart.source === 'eval' ? pts.map((p) => p.y) : emaSmooth(pts, state.smooth);
    const fullPts = pts.map((p, i) => ({ ...p, sy: smoothYs[i] }));
    const filtered = state.zoomRange
      ? fullPts.filter((p) => p.x >= state.zoomRange[0] && p.x <= state.zoomRange[1])
      : fullPts;
    if (!filtered.length) continue;
    for (const p of filtered) {
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      const yCheck = isLog ? Math.log10(p.y) : p.y;
      const syCheck = isLog ? Math.log10(p.sy) : p.sy;
      if (yCheck < yMin) yMin = yCheck;
      if (yCheck > yMax) yMax = yCheck;
      if (syCheck < yMin) yMin = syCheck;
      if (syCheck > yMax) yMax = syCheck;
    }
    seriesList.push({ run: r, pts: filtered });
  }

  if (!seriesList.length) {
    container.innerHTML = '<div class="chart-empty">当前已隐藏所有曲线或暂无数据点（点击下方图例可重新开启）</div>';
    if (legendEl) {
      const allLegRuns = sidebarRuns(chart.regime || null).map((r) => {
        const pts = getSeries(r, chart);
        return pts.length ? { run: r, lastY: pts[pts.length - 1].y } : null;
      }).filter(Boolean);
      legendEl.innerHTML = allLegRuns.map((item) => {
        const isOff = state.hiddenRuns.has(item.run.name);
        return `<span class="leg-item ${isOff ? 'off' : ''}" data-leg-toggle="${item.run.name}" title="点击隐藏/显示该曲线"><span class="leg-dot" style="background:${item.run._color}"></span><span>${item.run.name}</span><span class="leg-val mono">${fmtNum(item.lastY, chart)}</span></span>`;
      }).join('');
      legendEl.querySelectorAll('[data-leg-toggle]').forEach((el) => {
        el.addEventListener('click', () => toggleRunVisibility(el.dataset.legToggle));
      });
    }
    return;
  }

  if (xMin === xMax) { xMin = Math.max(0, xMin - 1); xMax = xMax + 1; }
  const yPad = (yMax - yMin) * 0.12 || (Math.abs(yMax) * 0.08 || 0.05);
  yMin -= yPad; yMax += yPad;

  const W = Math.max(320, container.clientWidth || 480);
  const H = Math.max(190, container.clientHeight || (isModal ? 460 : 225));
  const pad = { l: 54, r: 14, t: 10, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = (val) => {
    const t = isLog ? Math.log10(val) : val;
    return pad.t + ph - ((t - yMin) / (yMax - yMin)) * ph;
  };

  const xTicks = niceTicks(xMin, xMax, isModal ? 8 : 5);
  const yTicks = niceTicks(yMin, yMax, isModal ? 7 : 5);

  let svg = `<svg class="chart-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;

  // Grid & axes
  for (const yt of yTicks) {
    const py = pad.t + ph - ((yt - yMin) / (yMax - yMin)) * ph;
    if (py < pad.t - 2 || py > pad.t + ph + 2) continue;
    const rawTick = isLog ? Math.pow(10, yt) : yt;
    const label = chart.sci || isLog
      ? rawTick.toExponential(1)
      : (chart.pct ? (rawTick * 100).toFixed(1) + '%' : Number(rawTick.toPrecision(4)) + (chart.suffix || ''));
    svg += `<line x1="${pad.l}" y1="${py.toFixed(1)}" x2="${W - pad.r}" y2="${py.toFixed(1)}" stroke="var(--grid-line)" stroke-width="1"/>`;
    svg += `<text x="${pad.l - 7}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="var(--text-3)" font-size="10" font-family="var(--font-mono)">${label}</text>`;
  }
  for (const xt of xTicks) {
    const px = sx(xt);
    if (px < pad.l - 2 || px > W - pad.r + 2) continue;
    const label = state.xAxis === 'epoch' ? xt.toFixed(2) : Math.round(xt);
    svg += `<line x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${H - pad.b}" stroke="var(--grid-line)" stroke-width="1"/>`;
    svg += `<text x="${px.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-3)" font-size="10" font-family="var(--font-mono)">${label}</text>`;
  }

  // Optional reference lines (Step-0 val/eval baseline or fixed tie line)
  if (typeof chart.refLine === 'number' && Number.isFinite(chart.refLine)) {
    const ry = sy(chart.refLine);
    if (ry >= pad.t && ry <= pad.t + ph) {
      svg += `<line x1="${pad.l}" y1="${ry.toFixed(1)}" x2="${W - pad.r}" y2="${ry.toFixed(1)}" stroke="var(--text-3)" stroke-dasharray="4 4" stroke-width="1"/>`;
      svg += `<text x="${W - pad.r - 4}" y="${(ry - 4).toFixed(1)}" text-anchor="end" fill="var(--text-3)" font-size="9.5" font-family="var(--font-mono)">${chart.refLabel || chart.refLine}</text>`;
    }
  }
  if (chart.baselineVal && seriesList.length) {
    const focusRun = seriesList.find((s) => s.run.name === state.focusedRun)?.run || seriesList[0].run;
    const v0 = focusRun.val && focusRun.val[0] && focusRun.val[0][chart.baselineVal];
    if (typeof v0 === 'number' && Number.isFinite(v0)) {
      const by = sy(v0);
      if (by >= pad.t && by <= pad.t + ph) {
        svg += `<line x1="${pad.l}" y1="${by.toFixed(1)}" x2="${W - pad.r}" y2="${by.toFixed(1)}" stroke="var(--text-3)" stroke-dasharray="4 4" stroke-width="1"/>`;
        svg += `<text x="${W - pad.r - 4}" y="${(by - 4).toFixed(1)}" text-anchor="end" fill="var(--text-3)" font-size="9.5" font-family="var(--font-mono)">Step-0 ${v0.toFixed(3)}</text>`;
      }
    }
  }
  if (chart.baselineEval && seriesList.length) {
    const focusRun = seriesList.find((s) => s.run.name === state.focusedRun)?.run || seriesList[0].run;
    const e0 = (focusRun.eval || []).find((e) => Number(e.step) === 0);
    const v0 = e0 && e0[chart.baselineEval];
    if (typeof v0 === 'number' && Number.isFinite(v0)) {
      const by = sy(v0);
      if (by >= pad.t && by <= pad.t + ph) {
        svg += `<line x1="${pad.l}" y1="${by.toFixed(1)}" x2="${W - pad.r}" y2="${by.toFixed(1)}" stroke="var(--text-3)" stroke-dasharray="4 4" stroke-width="1"/>`;
        svg += `<text x="${W - pad.r - 4}" y="${(by - 4).toFixed(1)}" text-anchor="end" fill="var(--text-3)" font-size="9.5" font-family="var(--font-mono)">Base ${Number(v0).toFixed(chart.fmt || 2)}</text>`;
      }
    }
  }

  // Checkpoint markers (short labels + collision suppression)
  if (state.showCkpt) {
    const drawn = new Set();
    const labelXs = [];
    for (const s of seriesList) {
      for (const ck of s.run.checkpoints || []) {
        if (!ck.step) continue;
        const cxVal = state.xAxis === 'epoch' ? (ck.step / 467) : ck.step;
        if (cxVal < xMin || cxVal > xMax) continue;
        const key = `${s.run.name}:${ck.step}`;
        if (drawn.has(key)) continue;
        drawn.add(key);
        const cx = sx(cxVal);
        svg += `<line x1="${cx.toFixed(1)}" y1="${pad.t}" x2="${cx.toFixed(1)}" y2="${H - pad.b}" stroke="${s.run._color}" stroke-opacity="0.35" stroke-dasharray="3 3" stroke-width="1"/>`;
        if (!labelXs.some((prevX) => Math.abs(prevX - cx) < 48)) {
          labelXs.push(cx);
          const epMatch = ck.name.match(/epoch-(\d+)/);
          const shortLbl = epMatch ? `ep${epMatch[1]}` : `s${ck.step}`;
          const anchor = cx > W - pad.r - 34 ? 'end' : 'start';
          const lx = anchor === 'end' ? cx - 3 : cx + 3;
          svg += `<text x="${lx.toFixed(1)}" y="${pad.t + 10}" text-anchor="${anchor}" fill="${s.run._color}" fill-opacity="0.85" font-size="9" font-family="var(--font-mono)">${shortLbl}</text>`;
        }
      }
    }
  }

  // Curves (raw faint ghost + smooth primary)
  for (const s of seriesList) {
    const dim = state.hoveredRun && state.hoveredRun !== s.run.name ? 0.16 : 1;
    const rawPath = s.pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    const smPath = s.pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.sy).toFixed(1)}`).join(' ');
    svg += `<g class="series-group" data-run="${s.run.name}" style="opacity:${dim}">`;
    if (state.smooth > 0 && s.pts.length > 1) {
      svg += `<path d="${rawPath}" fill="none" stroke="${s.run._color}" stroke-width="1.2" stroke-opacity="0.24"/>`;
    }
    svg += `<path d="${smPath}" fill="none" stroke="${s.run._color}" stroke-width="${isModal ? 2.6 : 2.1}" stroke-linejoin="round" stroke-linecap="round"/>`;
    // Always draw crisp dot on latest point (and all points if <= 8)
    const dotPts = s.pts.length <= 8 ? s.pts : [s.pts[s.pts.length - 1]];
    for (const dp of dotPts) {
      svg += `<circle cx="${sx(dp.x).toFixed(1)}" cy="${sy(dp.sy).toFixed(1)}" r="${isModal ? 4 : 3}" fill="${s.run._color}" stroke="var(--card)" stroke-width="1.3"/>`;
    }
    svg += `</g>`;
  }

  // Synced crosshair & drag selection rect
  svg += `<line class="crosshair-line" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="var(--text-2)" stroke-width="1" stroke-dasharray="3 3" style="display:none"/>`;
  svg += `<g class="hover-dots"></g>`;
  svg += `<rect class="brush-rect" x="0" y="${pad.t}" width="0" height="${ph}" fill="var(--accent)" fill-opacity="0.16" stroke="var(--accent)" stroke-width="1" style="display:none"/>`;
  svg += `<rect class="hit-area" x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="transparent"/>`;
  svg += `</svg>`;

  container.innerHTML = svg;

  if (legendEl) {
    // Include both visible and hidden runs that have data for this chart so hidden curves can be toggled back on!
    const allLegRuns = sidebarRuns(chart.regime || null).map((r) => {
      const pts = getSeries(r, chart);
      return pts.length ? { run: r, lastY: pts[pts.length - 1].y } : null;
    }).filter(Boolean);
    legendEl.innerHTML = allLegRuns.map((item) => {
      const isOff = state.hiddenRuns.has(item.run.name);
      return `<span class="leg-item ${isOff ? 'off' : ''}" data-leg-toggle="${item.run.name}" title="点击隐藏/显示该曲线"><span class="leg-dot" style="background:${item.run._color}"></span><span>${item.run.name}</span><span class="leg-val mono">${fmtNum(item.lastY, chart)}</span></span>`;
    }).join('');
    legendEl.querySelectorAll('[data-leg-toggle]').forEach((el) => {
      const rname = el.dataset.legToggle;
      el.addEventListener('click', () => toggleRunVisibility(rname));
      el.addEventListener('mouseenter', () => { state.hoveredRun = rname; updateHoverDimming(); });
      el.addEventListener('mouseleave', () => { state.hoveredRun = null; updateHoverDimming(); });
    });
  }

  const svgEl = container.querySelector('svg');
  const meta = { svgEl, chart, seriesList, xMin, xMax, pad, pw, ph, sx, sy, isModal };
  chartRegistry.set(container, meta);
  bindChartInteraction(container, meta);
}

function bindChartInteraction(container, meta) {
  const { svgEl, pad, pw, xMin, xMax } = meta;
  const hit = svgEl.querySelector('.hit-area');
  const brush = svgEl.querySelector('.brush-rect');
  let dragStartPx = null;

  function pxToX(clientX) {
    const rect = svgEl.getBoundingClientRect();
    const scaleX = svgEl.viewBox.baseVal.width / rect.width;
    const localX = (clientX - rect.left) * scaleX;
    const clamped = Math.max(pad.l, Math.min(pad.l + pw, localX));
    return { localX: clamped, dataX: xMin + ((clamped - pad.l) / pw) * (xMax - xMin) };
  }

  hit.addEventListener('mousedown', (e) => {
    if (e.button !== 0) return;
    dragStartPx = pxToX(e.clientX);
    brush.setAttribute('x', dragStartPx.localX);
    brush.setAttribute('width', 0);
    brush.style.display = 'block';
  });

  hit.addEventListener('mousemove', (e) => {
    const pos = pxToX(e.clientX);
    if (dragStartPx) {
      const x0 = Math.min(dragStartPx.localX, pos.localX);
      const w = Math.abs(pos.localX - dragStartPx.localX);
      brush.setAttribute('x', x0);
      brush.setAttribute('width', w);
      return;
    }
    state.syncHoverX = pos.dataX;
    updateAllCrosshairs(pos.dataX, meta, e.clientX, e.clientY);
  });

  hit.addEventListener('mouseup', (e) => {
    if (!dragStartPx) return;
    const end = pxToX(e.clientX);
    brush.style.display = 'none';
    const dist = Math.abs(end.localX - dragStartPx.localX);
    const a = Math.min(dragStartPx.dataX, end.dataX);
    const b = Math.max(dragStartPx.dataX, end.dataX);
    dragStartPx = null;
    if (dist > 14 && b > a) {
      state.zoomRange = [a, b];
      renderTopStatus();
      renderCharts();
    }
  });

  hit.addEventListener('dblclick', () => {
    if (state.zoomRange) {
      state.zoomRange = null;
      renderTopStatus();
      renderCharts();
    }
  });

  hit.addEventListener('mouseleave', () => {
    if (dragStartPx) { dragStartPx = null; brush.style.display = 'none'; }
    clearAllCrosshairs();
  });
}

function nearestPoint(pts, targetX) {
  let best = pts[0], bestD = Math.abs(pts[0].x - targetX);
  for (let i = 1; i < pts.length; i++) {
    const d = Math.abs(pts[i].x - targetX);
    if (d < bestD) { best = pts[i]; bestD = d; }
  }
  return best;
}

function updateAllCrosshairs(targetX, activeMeta, clientX, clientY) {
  chartRegistry.forEach((meta) => {
    const line = meta.svgEl.querySelector('.crosshair-line');
    const dots = meta.svgEl.querySelector('.hover-dots');
    if (!line || !dots) return;
    if (targetX < meta.xMin || targetX > meta.xMax) {
      line.style.display = 'none';
      dots.innerHTML = '';
      return;
    }
    const px = meta.sx(targetX);
    line.setAttribute('x1', px.toFixed(1));
    line.setAttribute('x2', px.toFixed(1));
    line.style.display = 'block';
    dots.innerHTML = meta.seriesList.map((s) => {
      const p = nearestPoint(s.pts, targetX);
      return `<circle cx="${meta.sx(p.x).toFixed(1)}" cy="${meta.sy(p.sy).toFixed(1)}" r="4" fill="${s.run._color}" stroke="#fff" stroke-width="1.5"/>`;
    }).join('');
  });

  const tt = document.getElementById('tooltip');
  const rows = activeMeta.seriesList.map((s) => {
    const p = nearestPoint(s.pts, targetX);
    const rawStr = state.smooth > 0 ? `<span class="tt-raw">(raw ${fmtNum(p.y, activeMeta.chart)})</span>` : '';
    return `<div class="tt-row">
      <div class="tt-left"><span class="leg-dot" style="background:${s.run._color}"></span><span class="tt-name">${s.run.name}</span></div>
      <div class="mono"><span class="tt-val">${fmtNum(p.sy, activeMeta.chart)}</span>${rawStr}</div>
    </div>`;
  }).join('');
  const refPt = nearestPoint(activeMeta.seriesList[0].pts, targetX);
  tt.innerHTML = `
    <div class="tt-head">
      <span>${activeMeta.chart.title}</span>
      <span class="mono">Step ${refPt.step} · ep ${refPt.epoch.toFixed(3)}</span>
    </div>
    ${rows}`;
  tt.style.display = 'block';
  const tw = tt.offsetWidth || 260;
  const th = tt.offsetHeight || 110;
  const left = clientX + 16 + tw > window.innerWidth ? clientX - tw - 16 : clientX + 16;
  const top = clientY + 14 + th > window.innerHeight ? clientY - th - 14 : clientY + 14;
  tt.style.left = Math.max(8, left) + 'px';
  tt.style.top = Math.max(8, top) + 'px';
}

function clearAllCrosshairs() {
  chartRegistry.forEach((meta) => {
    const line = meta.svgEl.querySelector('.crosshair-line');
    const dots = meta.svgEl.querySelector('.hover-dots');
    if (line) line.style.display = 'none';
    if (dots) dots.innerHTML = '';
  });
  document.getElementById('tooltip').style.display = 'none';
}

function updateHoverDimming() {
  document.querySelectorAll('.series-group').forEach((g) => {
    g.style.opacity = (!state.hoveredRun || g.dataset.run === state.hoveredRun) ? '1' : '0.16';
  });
}

function exportChartPng(container, filename) {
  const svgEl = container.querySelector('svg');
  if (!svgEl) return;
  const clone = svgEl.cloneNode(true);
  const bg = getComputedStyle(document.documentElement).getPropertyValue('--card').trim() || '#151b28';
  // Inline computed CSS vars for standalone SVG->PNG export
  const vars = ['--grid-line', '--text-3', '--text-2', '--card', '--accent'];
  const rootStyle = getComputedStyle(document.documentElement);
  let xml = new XMLSerializer().serializeToString(clone);
  vars.forEach((v) => { xml = xml.replaceAll(`var(${v})`, rootStyle.getPropertyValue(v).trim()); });
  const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement('canvas');
    canvas.width = svgEl.viewBox.baseVal.width * 2;
    canvas.height = svgEl.viewBox.baseVal.height * 2;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    URL.revokeObjectURL(url);
    const a = document.createElement('a');
    a.download = filename + '.png';
    a.href = canvas.toDataURL('image/png');
    a.click();
    toast('已导出 ' + filename + '.png');
  };
  img.src = url;
}

function buildSectionsDOM() {
  const host = document.getElementById('sectionsHost');
  const hasRgtpo = (state.payload.runs || []).some((r) => r.method === 'rg_tpo');
  host.innerHTML = CHART_SECTIONS.map((sec) => {
    const startCollapsed = sec.onlyIfMethod && !hasRgtpo;
    return `
      <section class="section ${startCollapsed ? 'collapsed' : ''}" data-sec="${sec.id}">
        <div class="section-head" onclick="this.parentElement.classList.toggle('collapsed'); setTimeout(renderCharts, 30)">
          <div class="section-title-wrap">
            <span class="section-chev">▼</span>
            <span class="section-title">${sec.title}</span>
            <span class="section-desc">${sec.desc}</span>
          </div>
        </div>
        <div class="chart-grid ${state.cols === 3 ? 'cols-3' : ''}">
          ${sec.charts.map((c) => `
            <div class="chart-card" data-chart-card="${c.id}" style="${state.hiddenCharts.has(c.id) ? 'display:none' : ''}">
              <div class="chart-head">
                <div class="chart-title-wrap">
                  <div class="chart-title">${c.title}</div>
                  <div class="chart-key mono">${c.key}</div>
                </div>
                <div class="chart-actions">
                  <button class="icon-btn ${state.logCharts.has(c.id) ? 'active' : ''}" data-log="${c.id}">Log</button>
                  <button class="icon-btn" data-png="${c.id}">PNG</button>
                  <button class="icon-btn" data-expand="${c.id}" title="Fullscreen">⤢</button>
                  <button class="icon-btn" data-hide-chart="${c.id}" title="隐藏此图表">✕</button>
                </div>
              </div>
              <div class="chart-svg-wrap" id="chart_${c.id}"></div>
              <div class="chart-legend" id="leg_${c.id}"></div>
            </div>
          `).join('')}
        </div>
      </section>`;
  }).join('');

  host.querySelectorAll('[data-log]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.log;
      if (state.logCharts.has(id)) state.logCharts.delete(id);
      else state.logCharts.add(id);
      btn.classList.toggle('active');
      renderCharts();
    });
  });
  host.querySelectorAll('[data-png]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.png;
      exportChartPng(document.getElementById('chart_' + id), id);
    });
  });
  host.querySelectorAll('[data-expand]').forEach((btn) => {
    btn.addEventListener('click', () => openModal(btn.dataset.expand));
  });
  host.querySelectorAll('[data-hide-chart]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.hideChart;
      state.hiddenCharts.add(id);
      saveHiddenPrefs();
      const card = host.querySelector(`[data-chart-card="${id}"]`);
      if (card) card.style.display = 'none';
      renderTopStatus();
      toast('已隐藏图表（顶部栏可一键恢复）');
    });
  });
}

function findChartDef(id) {
  for (const s of CHART_SECTIONS) {
    for (const c of s.charts) if (c.id === id) return c;
  }
  return null;
}

function renderCharts() {
  chartRegistry.clear();
  for (const sec of CHART_SECTIONS) {
    for (const c of sec.charts) {
      const box = document.getElementById('chart_' + c.id);
      const leg = document.getElementById('leg_' + c.id);
      if (box && box.offsetParent !== null) {
        drawChart(box, leg, c, false);
      }
    }
  }
  if (state.modalChart) {
    drawChart(
      document.getElementById('modalSvgWrap'),
      document.getElementById('modalLegend'),
      state.modalChart,
      true
    );
  }
}

function openModal(chartId) {
  const c = findChartDef(chartId);
  if (!c) return;
  state.modalChart = c;
  document.getElementById('modalTitle').textContent = c.title;
  document.getElementById('modalKey').textContent = c.key;
  document.getElementById('modalLogBtn').classList.toggle('active', state.logCharts.has(c.id));
  document.getElementById('chartModal').classList.add('open');
  setTimeout(renderCharts, 20);
}

function closeModal() {
  state.modalChart = null;
  document.getElementById('chartModal').classList.remove('open');
}

function renderTable() {
  const runs = state.payload.runs || [];
  const tbl = document.getElementById('compareTable');
  if (!runs.length) { tbl.innerHTML = ''; return; }
  const rows = runs.map((r) => {
    const lastT = r.train.length ? r.train[r.train.length - 1] : {};
    const val0 = r.val.length ? r.val[0] : {};
    const lastV = r.val.length ? r.val[r.val.length - 1] : {};
    const evalNonZero = (r.eval || []).filter((e) => Number(e.step) > 0);
    const lastE = evalNonZero.length ? evalNonZero[evalNonZero.length - 1] : null;
    const pw0 = val0['val/telemetry/pbar_w'] ?? (r.train[0] && r.train[0]['telemetry/pbar_w']);
    const pwDelta = (pw0 !== undefined && lastT['telemetry/pbar_w'] !== undefined) ? (lastT['telemetry/pbar_w'] - pw0) : null;
    const ckHtml = (r.checkpoints || []).length
      ? r.checkpoints.map((c) => `<span class="ckpt-chip mono" data-copy="${c.path}" title="Click to copy path">${c.name.replace('checkpoint-', '')}</span>`).join('')
      : '<span style="color:var(--text-3)">—</span>';
    const stopCmd = r.dlc && r.dlc.job_id
      ? `<button class="icon-btn mono" data-copy="python scripts/dlc_submit.py stop --name ${r.name}">copy stop</button>`
      : '—';
    const wrHtml = lastE
      ? `<span class="${lastE['eval/win_rate_vs_base_pct'] >= 50 ? 'delta-up' : 'delta-bad'}">${lastE['eval/win_rate_vs_base_pct'].toFixed(1)}%</span> <span style="color:var(--text-3)">(@${lastE.step})</span>`
      : '—';
    const rmHtml = lastE
      ? `${lastE['eval/mean_rm_score'].toFixed(3)} <span class="${lastE['eval/delta_vs_base'] >= 0 ? 'delta-up' : 'delta-bad'}">(${lastE['eval/delta_vs_base'] >= 0 ? '+' : ''}${lastE['eval/delta_vs_base'].toFixed(2)})</span>`
      : '—';
    return `<tr data-focus="${r.name}" style="${state.focusedRun === r.name ? 'background:var(--accent-soft)' : ''}">
      <td><span class="leg-dot" style="background:${r._color};display:inline-block;margin-right:6px"></span><b>${r.name}</b></td>
      <td><span class="badge" style="background:${r._color}24;color:${r._color}">${METHOD_LABEL[r.method] || r.method}</span></td>
      <td><span class="badge ${statusBadgeClass(r.status)}">${r.status}</span></td>
      <td class="mono">${lastT.step ?? '—'} <span style="color:var(--text-3)">(${lastT.epoch !== undefined ? Number(lastT.epoch).toFixed(2) : '—'})</span></td>
      <td class="mono">${wrHtml}</td>
      <td class="mono">${rmHtml}</td>
      <td class="mono">${fmtNum(lastT['loss/total'], {fmt: 4})}</td>
      <td class="mono">${fmtNum(lastV['val/telemetry/logp_acc'], {pct: true})}</td>
      <td class="mono">${fmtNum(lastT['telemetry/pbar_w'], {fmt: 4})} ${pwDelta !== null ? `<span class="${pwDelta >= -0.03 ? 'delta-up' : 'delta-bad'}">(${pwDelta >= 0 ? '+' : ''}${pwDelta.toFixed(3)})</span>` : ''}</td>
      <td class="mono">${fmtNum(lastT['telemetry/tsallis_ent_w'], {fmt: 4})}</td>
      <td class="mono">${fmtNum(lastT.grad_norm, {fmt: 1})}</td>
      <td class="mono">${lastT.peak_vram_gb ? lastT.peak_vram_gb.toFixed(1) + 'G' : '—'}</td>
      <td>${ckHtml}</td>
      <td>${stopCmd}</td>
    </tr>`;
  }).join('');

  tbl.innerHTML = `
    <thead><tr>
      <th>Run</th><th>Method</th><th>Status</th><th>Step (Ep)</th>
      <th>RM WR vs Base</th><th>Skywork RM (Δ)</th>
      <th>Loss</th><th>Val Acc</th><th>pbar_w (Δ)</th>
      <th>Tsallis Ent</th><th>GradNorm</th><th>VRAM</th><th>Checkpoints</th><th>DLC</th>
    </tr></thead>
    <tbody>${rows}</tbody>`;

  tbl.querySelectorAll('[data-copy]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.stopPropagation();
      copyText(el.dataset.copy);
    });
  });
  tbl.querySelectorAll('tr[data-focus]').forEach((tr) => {
    tr.addEventListener('click', () => {
      state.focusedRun = tr.dataset.focus;
      renderSidebar();
      renderKPIs();
      renderTable();
    });
  });
}

function renderAll() {
  assignColors(state.payload.runs || []);
  if (!state.focusedRun && state.payload.runs && state.payload.runs.length) {
    state.focusedRun = state.payload.runs[0].name;
  }
  renderTopStatus();
  renderSidebar();
  renderKPIs();
  renderCharts();
  renderTable();
}

async function fetchLiveUpdate() {
  if (!LIVE_API) return;
  try {
    const resp = await fetch(LIVE_API + '?t=' + Date.now());
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    state.payload = await resp.json();
    renderAll();
  } catch (err) {
    toast('刷新失败: ' + err.message);
  }
}

function bindUI() {
  document.getElementById('btnSidebar').addEventListener('click', () => {
    document.getElementById('workspace').classList.toggle('sidebar-collapsed');
    setTimeout(renderCharts, 40);
  });

  document.getElementById('segX').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      document.getElementById('segX').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.xAxis = b.dataset.val;
      state.zoomRange = null;
      renderTopStatus();
      renderCharts();
    });
  });

  document.getElementById('segCols').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      document.getElementById('segCols').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.cols = Number(b.dataset.val);
      document.querySelectorAll('.chart-grid').forEach((g) => g.classList.toggle('cols-3', state.cols === 3));
      setTimeout(renderCharts, 30);
    });
  });

  const slider = document.getElementById('smoothSlider');
  slider.addEventListener('input', () => {
    state.smooth = Number(slider.value);
    document.getElementById('smoothVal').textContent = state.smooth.toFixed(2);
    renderCharts();
  });

  document.getElementById('btnCkpt').addEventListener('click', (e) => {
    state.showCkpt = !state.showCkpt;
    e.currentTarget.classList.toggle('active', state.showCkpt);
    renderCharts();
  });

  document.getElementById('btnResetZoom').addEventListener('click', () => {
    state.zoomRange = null;
    renderTopStatus();
    renderCharts();
  });

  document.getElementById('btnRestoreCharts').addEventListener('click', () => {
    state.hiddenCharts.clear();
    saveHiddenPrefs();
    document.querySelectorAll('[data-chart-card]').forEach((el) => { el.style.display = ''; });
    renderTopStatus();
    setTimeout(renderCharts, 20);
  });

  document.getElementById('btnTheme').addEventListener('click', () => {
    const html = document.documentElement;
    const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-theme', next);
    localStorage.setItem('rgtpo_theme', next);
    renderCharts();
  });
  const savedTheme = localStorage.getItem('rgtpo_theme');
  if (savedTheme) document.documentElement.setAttribute('data-theme', savedTheme);

  document.getElementById('searchInput').addEventListener('input', (e) => {
    state.search = e.target.value.trim();
    renderSidebar();
    renderCharts();
  });

  document.getElementById('methodFilters').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      document.getElementById('methodFilters').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.methodFilter = b.dataset.method;
      renderSidebar();
      renderCharts();
    });
  });

  document.getElementById('regimeFilters').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      document.getElementById('regimeFilters').querySelectorAll('button').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.regimeFilter = b.dataset.regime;
      renderSidebar();
      renderCharts();
    });
  });

  document.getElementById('btnShowAll').addEventListener('click', () => {
    state.hiddenRuns.clear();
    saveHiddenPrefs();
    renderAll();
  });
  document.getElementById('btnHideAll').addEventListener('click', () => {
    (state.payload.runs || []).forEach((r) => state.hiddenRuns.add(r.name));
    saveHiddenPrefs();
    renderAll();
  });

  // Import local telemetry.jsonl right inside browser
  document.getElementById('fileImport').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const text = await file.text();
    const train = [], val = [];
    let prevStep = 0;
    for (const ln of text.split(/\r?\n/)) {
      const s = ln.trim();
      if (!s) continue;
      try {
        const rec = JSON.parse(s);
        if (Object.keys(rec).some((k) => k.startsWith('val/'))) val.push(rec);
        else {
          const st = Number(rec.step || 0);
          if (typeof rec.sec_per_log === 'number' && st > prevStep) {
            rec['derived/sec_per_step'] = +(rec.sec_per_log / (st - prevStep)).toFixed(3);
          }
          prevStep = st;
          rec['derived/method_margin'] = rec['simpo/margin'] ?? rec['alphapo/margin'] ?? rec['dpo/margin'] ?? rec['telemetry/m_tilde'];
          train.push(rec);
        }
      } catch (_) {}
    }
    const baseName = file.name.replace(/\.(jsonl|json)$/i, '') + '_imported';
    const low = baseName.toLowerCase();
    const method = ['rg_tpo', 'alphapo', 'simpo', 'dpo'].find((m) => low.includes(m)) || 'unknown';
    state.payload.runs.push({
      name: baseName, method, config: {}, dlc: {}, status: 'Imported',
      checkpoints: [], train, val, last_update_utc: new Date().toISOString(),
    });
    state.focusedRun = baseName;
    buildSectionsDOM();
    renderAll();
    toast('已导入 ' + file.name + ` (${train.length} steps)`);
    e.target.value = '';
  });

  // Live API controls
  if (LIVE_API) {
    const btnRef = document.getElementById('btnRefresh');
    const btnAuto = document.getElementById('btnAutoRefresh');
    btnRef.style.display = '';
    btnAuto.style.display = '';
    btnAuto.classList.add('active');
    btnRef.addEventListener('click', () => { fetchLiveUpdate(); toast('已刷新最新数据'); });
    const startAuto = () => {
      clearInterval(state.refreshTimer);
      if (state.autoRefresh) state.refreshTimer = setInterval(fetchLiveUpdate, 15000);
    };
    btnAuto.addEventListener('click', () => {
      state.autoRefresh = !state.autoRefresh;
      btnAuto.classList.toggle('active', state.autoRefresh);
      startAuto();
    });
    startAuto();
  }

  // Modal controls
  document.getElementById('modalCloseBtn').addEventListener('click', closeModal);
  document.getElementById('chartModal').addEventListener('click', (e) => {
    if (e.target.id === 'chartModal') closeModal();
  });
  document.getElementById('modalLogBtn').addEventListener('click', (e) => {
    if (!state.modalChart) return;
    const id = state.modalChart.id;
    if (state.logCharts.has(id)) state.logCharts.delete(id);
    else state.logCharts.add(id);
    e.currentTarget.classList.toggle('active');
    renderCharts();
  });
  document.getElementById('modalPngBtn').addEventListener('click', () => {
    if (!state.modalChart) return;
    exportChartPng(document.getElementById('modalSvgWrap'), state.modalChart.id);
  });
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
  let resizeT = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeT);
    resizeT = setTimeout(renderCharts, 90);
  });
}

buildSectionsDOM();
bindUI();
renderAll();
</script>
</body>
</html>
"""


def render_html(payload: Dict[str, Any], live_api: Optional[str] = None) -> str:
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    api_json = json.dumps(live_api)
    return HTML_TEMPLATE.replace("__EMBEDDED_DATA__", data_json).replace("__LIVE_API__", api_json)


def serve_dashboard(
    loader_fn,
    *,
    host: str,
    port: int,
    cache_ttl: float = 12.0,
) -> None:
    cache: Dict[str, Any] = {
        "payload": {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": "initializing",
            "runs": [],
        }
    }
    lock = threading.Lock()
    stop_evt = threading.Event()

    def refresh_once() -> None:
        try:
            fresh = loader_fn()
            with lock:
                cache["payload"] = fresh
        except Exception as exc:
            print(f"[monitor] refresh warning: {exc}", file=sys.stderr, flush=True)

    def bg_loop() -> None:
        while not stop_evt.wait(cache_ttl):
            refresh_once()

    refresh_once()
    threading.Thread(target=bg_loop, daemon=True).start()

    def get_payload() -> Dict[str, Any]:
        with lock:
            return cache["payload"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/monitor.html"):
                html = render_html(get_payload(), live_api="/api/data").encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/data":
                body = json.dumps(get_payload(), ensure_ascii=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    class ReuseThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = ReuseThreadingHTTPServer((host, port), Handler)
    print(f"[RG-TPO Monitor] Live W&B-style dashboard listening at http://{host}:{srv.server_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        stop_evt.set()
        print("\n[RG-TPO Monitor] Shutting down.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build or serve W&B-style HTML experiment monitor.")
    p.add_argument("--outputs", type=Path, default=REPO_DIR / "outputs", help="Local outputs/ directory")
    p.add_argument("--dlc-runs", type=Path, default=REPO_DIR / "dlc_runs", help="Local dlc_runs/ directory")
    p.add_argument("--out", type=Path, default=REPO_DIR / "monitor.html", help="Output standalone HTML path")
    p.add_argument("--ssh-host", type=str, default="", help="Optional SSH host (e.g. dsw3) to pull live telemetry from")
    p.add_argument(
        "--remote-repo",
        type=str,
        default="/mnt/workspace/yangxiaomeng/Code/LLM-DPO/RG-TPO",
        help="Remote repo path when --ssh-host is set",
    )
    p.add_argument(
        "--remote-python",
        type=str,
        default="python3",
        help="Remote python executable when --ssh-host is set (fast local stdlib python3 by default)",
    )
    p.add_argument(
        "--query-dlc-api",
        action="store_true",
        default=False,
        help="Also query PAI-DLC API on each refresh (slower; requires remote python with aliyunsdkcore)",
    )
    p.add_argument("--serve", action="store_true", help="Serve live auto-refreshing dashboard over HTTP")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8899)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    def load_data() -> Dict[str, Any]:
        if args.ssh_host:
            return _load_ssh_payload(
                args.ssh_host,
                args.remote_repo,
                args.remote_python,
                query_dlc_api=args.query_dlc_api,
            )
        return _load_local_payload(args.outputs, args.dlc_runs)

    if args.serve:
        serve_dashboard(load_data, host=args.host, port=args.port)
        return

    payload = load_data()
    html = render_html(payload, live_api=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    n_runs = len(payload.get("runs", []))
    total_pts = sum(len(r.get("train", [])) for r in payload.get("runs", []))
    print(f"[RG-TPO Monitor] Wrote {args.out} ({len(html):,} bytes | {n_runs} run(s) | {total_pts} train points)")


if __name__ == "__main__":
    main()
