"""Atomic Phase-10 CU ledger helper (strict <= 15.0 CU cap from 4269.76 CU baseline)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LEDGER_PATH = Path("results/phase10_ledger.json")
BASELINE_CU = 4269.76
MAX_P10_CU = 15.0


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text())
    return {
        "phase": "Phase 10 — Self-Consistent 4-Orbital FLEX, Anion-Order & 24-Atom Tilt Proof, Topotactic Synthesis & Next-Gen Oxyfluoride Frontier",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_cu": BASELINE_CU,
        "max_p10_cu": MAX_P10_CU,
        "hard_floor_cu": round(BASELINE_CU - MAX_P10_CU, 2),
        "stages": [],
    }


def record_stage(stage: str, status: str, balance_cu: float | None, summary: dict[str, Any]) -> dict[str, Any]:
    data = load_ledger()
    spent = round(BASELINE_CU - balance_cu, 2) if balance_cu is not None else None
    entry = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "status": status,
        "balance_cu": balance_cu,
        "p10_spent_cu": spent,
        "summary": summary,
    }
    data["stages"].append(entry)
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    return entry
