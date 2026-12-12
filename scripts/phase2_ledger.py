"""Atomic Phase-2 run ledger & strict 40-CU budget guard (independent of Phase 1)."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from sc_discover.colab_runner import COLAB_BIN

LEDGER_PATH = Path("results/phase2_ledger.json")
MAX_PHASE2_SPEND_CU = 40.0


def read_colab_balance_and_active() -> tuple[float | None, int]:
    u = subprocess.run([COLAB_BIN, "usage"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    m = re.search(r"Current balance:\s*([\d.]+)\s*compute units", u.stdout)
    bal = float(m.group(1)) if m else None
    a = re.search(r"Active assignments:\s*(\d+)", u.stdout)
    active = int(a.group(1)) if a else 0
    return bal, active


def load_ledger() -> dict:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    bal, _ = read_colab_balance_and_active()
    data = {
        "phase": "Phase2_Beyond_120K_NearRoomTemp",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "start_balance_cu": bal,
        "max_spend_cu": MAX_PHASE2_SPEND_CU,
        "stages": [],
    }
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    return data


def assert_p2_budget_and_clean() -> float:
    led = load_ledger()
    bal, active = read_colab_balance_and_active()
    if active != 0:
        raise RuntimeError(f"Refusing to start Phase-2 stage: {active} active Colab assignments detected!")
    if bal is not None and led["start_balance_cu"] is not None:
        spent = round(led["start_balance_cu"] - bal, 3)
        if spent >= MAX_PHASE2_SPEND_CU:
            raise RuntimeError(f"Phase-2 40 CU cap reached ({spent:.2f} / {MAX_PHASE2_SPEND_CU:.1f} CU)!")
        return spent
    return 0.0


def record_p2_stage(objective: str, status: str, summary: dict) -> dict:
    led = load_ledger()
    bal, _ = read_colab_balance_and_active()
    spent = round((led["start_balance_cu"] - bal), 3) if (bal is not None and led["start_balance_cu"] is not None) else None
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "objective": objective,
        "status": status,
        "balance_cu": bal,
        "total_spent_cu": spent,
        "summary": summary,
    }
    led["stages"].append(entry)
    LEDGER_PATH.write_text(json.dumps(led, indent=2))
    print(f"[p2-ledger] {objective}: {status} | balance={bal} CU | p2_spent={spent} CU", flush=True)
    return entry
