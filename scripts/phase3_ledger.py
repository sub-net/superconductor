"""Atomic Phase-3 CU ledger & hard 40-CU budget guardrail."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary

LEDGER_PATH = Path("results/phase3_ledger.json")
P3_BASELINE_CU = 4314.68
P3_MAX_SPEND_CU = 40.0
P3_HARD_FLOOR_CU = round(P3_BASELINE_CU - P3_MAX_SPEND_CU, 2)


def _parse_balance(usage_text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", usage_text)
    return float(m.group(1)) if m else None


def _load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    return {
        "phase": "Phase3_Beyond_170K_Ambient_Pressure",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "start_balance_cu": P3_BASELINE_CU,
        "max_spend_cu": P3_MAX_SPEND_CU,
        "hard_floor_cu": P3_HARD_FLOOR_CU,
        "stages": [],
    }


def assert_p3_budget_and_clean() -> float:
    sess = colab_sessions_summary()
    if "No active sessions" not in sess:
        raise RuntimeError(f"Refusing to start Colab run while active session exists:\n{sess}")
    usage = colab_usage_summary()
    bal = _parse_balance(usage)
    if bal is None:
        raise RuntimeError(f"Could not parse Colab balance from:\n{usage}")
    spent = round(P3_BASELINE_CU - bal, 2)
    if bal < P3_HARD_FLOOR_CU or spent >= P3_MAX_SPEND_CU:
        raise RuntimeError(
            f"Phase-3 40.0 CU cap reached! balance={bal:.2f} CU (floor={P3_HARD_FLOOR_CU:.2f} CU, spent={spent:.2f} CU)"
        )
    print(f"[p3-guard] OK: 0 active sessions | balance={bal:.2f} CU | p3_spent={spent:.2f}/{P3_MAX_SPEND_CU:.1f} CU", flush=True)
    return bal


def record_p3_stage(objective: str, status: str, summary: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = _load_ledger()
    usage = colab_usage_summary()
    bal = _parse_balance(usage)
    spent = round(P3_BASELINE_CU - bal, 2) if bal is not None else None
    data["stages"].append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "objective": objective,
            "status": status,
            "balance_cu": bal,
            "total_spent_cu": spent,
            "summary": summary,
        }
    )
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    print(f"[p3-ledger] {objective}: {status} | balance={bal} CU | p3_spent={spent} CU", flush=True)
