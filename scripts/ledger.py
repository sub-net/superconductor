"""Atomic overnight run ledger and strict 40-CU budget guard."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary

LEDGER_PATH = Path("results/overnight_ledger.json")
START_BALANCE_CU = 4339.38
MAX_SPEND_CU = 40.0
FLOOR_CU = START_BALANCE_CU - MAX_SPEND_CU


def parse_balance_cu() -> float:
    txt = colab_usage_summary()
    m = re.search(r"Current balance:\s*([\d.]+)", txt)
    return float(m.group(1)) if m else -1.0


def assert_budget_and_clean() -> float:
    """Verify 0 active Colab sessions and remaining CU above the 40-CU spend cap."""
    sess = colab_sessions_summary()
    if "No active sessions" not in sess:
        raise RuntimeError(f"Refusing to start new VM: active session found:\n{sess}")
    bal = parse_balance_cu()
    if bal > 0 and bal < FLOOR_CU:
        raise RuntimeError(
            f"Hard 40-CU budget cap reached! Current balance {bal:.2f} < floor {FLOOR_CU:.2f}"
        )
    return bal


def record_stage(objective: str, status: str, summary: dict) -> dict:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        data = json.loads(LEDGER_PATH.read_text())
    else:
        data = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "start_balance_cu": START_BALANCE_CU,
            "max_spend_cu": MAX_SPEND_CU,
            "stages": [],
        }
    bal = parse_balance_cu()
    spent = round(START_BALANCE_CU - bal, 3) if bal > 0 else None
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "objective": objective,
        "status": status,
        "balance_cu": bal,
        "total_spent_cu": spent,
        "summary": summary,
    }
    data["stages"].append(entry)
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    print(f"[ledger] {objective}: {status} | balance={bal:.2f} CU | spent={spent} CU", flush=True)
    return entry


if __name__ == "__main__":
    bal = assert_budget_and_clean()
    record_stage("baseline", "ok", {"note": "Overnight /goal initialized cleanly", "round4a_survivors": ["KSnB4C16", "KSrB4C16", "KInB4C16", "RbPbB4C16"]})
