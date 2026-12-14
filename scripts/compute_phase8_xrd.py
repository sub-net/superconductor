"""Compute Cu-Kalpha powder XRD signature peaks for Phase-8 unconventional ambient-pressure leads."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sc_discover.descriptors import compute_xrd_peaks


def main() -> None:
    s1 = json.loads(Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json").read_text())
    by_n = {r["name"]: r for r in s1["results"]}

    targets = [
        "La3Ni2O7_0GPa_bench",
        "La2BaNi2O6F_bench",
        "LaBa2Ni2O5F2",
        "LaSr2Ni2O5Cl2",
        "LaBa2Ni2O5Cl2",
        "LaBa2Co2O5F2",
        "NaCrN2_2H",
    ]
    xrd = {}
    for nm in targets:
        r = by_n[nm]
        cell = np.asarray(r["cell_sym"], dtype=float)
        frac = np.asarray(r["scaled_pos_sym"], dtype=float)
        peaks = compute_xrd_peaks(cell, r["symbols_sym"], frac, top_n=6)
        xrd[nm] = peaks
        top3 = ", ".join(f"{p['two_theta_deg']}° ({p['rel_intensity']:.0f}%)" for p in sorted(peaks, key=lambda x: -x["rel_intensity"])[:3])
        print(f"  XRD {nm:20s}: {top3}")

    out = Path("results/phase8_xrd_peaks.json")
    out.write_text(json.dumps({"wavelength_a": 1.5406, "xrd_cu_kalpha_deg": xrd}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
