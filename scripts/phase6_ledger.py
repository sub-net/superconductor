"""Atomic CU ledger & hard 40-CU guardrail for Phase 6 (Rigor Upgrade & True Near-Hull Discovery)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary

LEDGER_PATH = Path("results/phase6_ledger.json")
PHASE6_START_BALANCE_CU = 4287.86
PHASE6_BUDGET_CAP_CU = 40.0
PHASE6_HARD_FLOOR_CU = PHASE6_START_BALANCE_CU - PHASE6_BUDGET_CAP_CU


def parse_balance_cu(usage_text: str) -> float:
    m = re.search(r"Current balance:\s*([\d.]+)\s*compute units", usage_text)
    if not m:
        raise RuntimeError(f"Could not parse Colab balance from:\n{usage_text}")
    return float(m.group(1))


def assert_p6_budget_and_clean() -> float:
    sess = colab_sessions_summary()
    if "No active sessions" not in sess:
        raise RuntimeError(f"Refusing to launch while an active Colab session exists:\n{sess}")
    usage = colab_usage_summary()
    bal = parse_balance_cu(usage)
    spent = round(PHASE6_START_BALANCE_CU - bal, 2)
    if bal <= PHASE6_HARD_FLOOR_CU:
        raise RuntimeError(
            f"Phase-6 budget cap reached: spent {spent:.2f}/{PHASE6_BUDGET_CAP_CU:.1f} CU (balance={bal:.2f} CU)"
        )
    print(f"[p6-guard] OK: 0 active sessions | balance={bal:.2f} CU | p6_spent={spent:.2f}/{PHASE6_BUDGET_CAP_CU:.1f} CU", flush=True)
    return bal


def record_p6_stage(stage: str, status: str, summary: dict) -> None:
    usage = colab_usage_summary()
    bal = parse_balance_cu(usage)
    spent = round(PHASE6_START_BALANCE_CU - bal, 2)
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        data = json.loads(LEDGER_PATH.read_text())
    else:
        data = {
            "phase": "Phase 6: High-Convergence Rigor Upgrade & True Near-Hull Discovery",
            "start_balance_cu": PHASE6_START_BALANCE_CU,
            "budget_cap_cu": PHASE6_BUDGET_CAP_CU,
            "stages": [],
        }
    data["latest_balance_cu"] = bal
    data["total_spent_cu"] = spent
    data["stages"].append({
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "status": status,
        "balance_cu": bal,
        "cumulative_spent_cu": spent,
        "summary": summary,
    })
    LEDGER_PATH.write_text(json.dumps(data, indent=2))
    print(f"[p6-ledger] {stage}: {status} | balance={bal:.2f} CU | p6_spent={spent:.2f} CU", flush=True)
