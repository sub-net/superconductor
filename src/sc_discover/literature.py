"""Live novelty and citation lookup against local `scribe-archive` (arXiv mirror)."""

from __future__ import annotations

import shutil
import subprocess

SCRIBE_BIN = shutil.which("scribe-archive") or "/usr/bin/scribe-archive"


def check_formula_novelty(formula: str, limit: int = 5) -> tuple[int, list[str], str]:
    """Query `scribe-archive` across arxiv-updates and arxiv-complete for a formula.

    Returns (hit_count, top_arxiv_ids, novelty_status).
    """
    if not shutil.which(SCRIBE_BIN):
        return -1, [], "scribe-archive unavailable"

    found_ids: list[str] = []
    for col in ("arxiv-updates", "arxiv-complete"):
        try:
            res = subprocess.run(
                [SCRIBE_BIN, "search", "--collection", col, "--limit", str(limit), formula],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if res.returncode != 0:
                continue
            for line in res.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1].startswith("arxiv:"):
                    aid = parts[1]
                    if aid not in found_ids:
                        found_ids.append(aid)
        except subprocess.TimeoutExpired:
            continue

    n = len(found_ids)
    if n == 0:
        status = "NOVEL (0 arXiv hits)"
    elif n <= 2:
        status = f"EMERGING ({n} arXiv hits)"
    else:
        status = f"KNOWN ({n}+ arXiv hits)"
    return n, found_ids[:limit], status
