"""Atomic CU budget & stage ledger for Phase 7 (60.0 CU strict cap)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary

LEDGER_PATH = Path("results/phase7_ledger.json")
MAX_P7_CU = 60.0


def _parse_balance(usage_txt: str) -> float:
    m = re.search(r"Current balance:\s*([\d.]+)\s*compute units", usage_txt)
    return float(m.group(1)) if m else -1.0


def init_or_load_p7_ledger() -> dict:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    usage_txt = colab_usage_summary()
    bal = _parse_balance(usage_txt)
    data = {
        "phase": "Phase 7",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_cu": bal,
        "max_p7_cu": MAX_P7_CU,
        "hard_floor_cu": round(bal - MAX_P7_CU, 2) if bal > 0 else 0.0,
        "stages": [],
    }
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    return data


def assert_p7_budget_and_clean() -> dict:
    data = init_or_load_p7_ledger()
    sess = colab_sessions_summary()
    if "No active sessions" not in sess:
        raise RuntimeError(f"Refusing to launch Phase-7 Colab session while active session exists:\n{sess}")
    usage = colab_usage_summary()
    bal = _parse_balance(usage)
    spent = round(data["baseline_cu"] - bal, 2) if (bal > 0 and data["baseline_cu"] > 0) else 0.0
    if spent > MAX_P7_CU - 3.0:
        raise RuntimeError(f"Phase-7 CU guardrail tripped! spent={spent:.2f}/{MAX_P7_CU:.1f} CU (bal={bal:.2f})")
    print(f"[p7-guard] OK: 0 active sessions | balance={bal:.2f} CU | p7_spent={spent:.2f}/{MAX_P7_CU:.1f} CU", flush=True)
    return data


def record_p7_stage(stage: str, status: str, summary: dict) -> None:
    data = init_or_load_p7_ledger()
    usage = colab_usage_summary()
    bal = _parse_balance(usage)
    spent = round(data["baseline_cu"] - bal, 2) if (bal > 0 and data["baseline_cu"] > 0) else 0.0
    data["stages"].append({
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        "balance_cu": bal,
        "p7_spent_cu": spent,
        "summary": summary,
    })
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    print(f"[p7-ledger] {stage}: {status} | balance={bal:.2f} CU | p7_spent={spent:.2f} CU", flush=True)
