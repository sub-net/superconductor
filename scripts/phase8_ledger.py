"""Atomic Phase-8 CU ledger & pre-flight safety guard (strict <= 15.0 CU cap)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary

LEDGER_PATH = Path("results/phase8_ledger.json")
MAX_P8_CU = 15.0
RESERVE_BUFFER_CU = 1.5


def parse_balance_cu(usage_text: str) -> float:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_text)
    if not m:
        raise RuntimeError(f"Could not parse CU balance from:\n{usage_text}")
    return float(m.group(1))


def init_or_load_p8_ledger() -> dict:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    usage = colab_usage_summary()
    bal = parse_balance_cu(usage)
    doc = {
        "phase": "Phase 8 — Unconventional Ambient-Pressure Superconductors (Bilayer Oxyhalides, Oxynitrides & Cr-Nitrides)",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_cu": round(bal, 2),
        "max_p8_cu": MAX_P8_CU,
        "hard_floor_cu": round(bal - MAX_P8_CU, 2),
        "stages": [],
    }
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(doc, indent=2))
    return doc


def assert_p8_budget_and_clean() -> dict:
    sess = colab_sessions_summary()
    if "No active sessions" not in sess:
        raise RuntimeError(f"Refusing to launch: active Colab session exists!\n{sess}")
    doc = init_or_load_p8_ledger()
    bal = parse_balance_cu(colab_usage_summary())
    spent = round(doc["baseline_cu"] - bal, 2)
    remaining = round(MAX_P8_CU - spent, 2)
    print(f"[p8-guard] OK: 0 active sessions | balance={bal:.2f} CU | p8_spent={spent:.2f}/{MAX_P8_CU:.1f} CU", flush=True)
    if remaining < RESERVE_BUFFER_CU:
        raise RuntimeError(f"Phase-8 CU cap reached: spent={spent:.2f}/{MAX_P8_CU:.1f} CU")
    return doc


def record_p8_stage(stage: str, status: str, summary: dict) -> dict:
    doc = init_or_load_p8_ledger()
    bal = parse_balance_cu(colab_usage_summary())
    spent = round(doc["baseline_cu"] - bal, 2)
    doc["stages"].append({
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        "balance_cu": round(bal, 2),
        "p8_spent_cu": spent,
        "summary": summary,
    })
    LEDGER_PATH.write_text(json.dumps(doc, indent=2))
    print(f"[p8-ledger] {stage}: {status} | balance={bal:.2f} CU | p8_spent={spent:.2f} CU", flush=True)
    return doc
