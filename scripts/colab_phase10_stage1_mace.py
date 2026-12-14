"""Phase-10 Stage P10-1 GPU MACE-MP-0 Pre-Relaxation + 300 K NVT MD (Colab T4, ~4 min, ~0.05 CU):
1. Relaxes all 17 Phase-10 crystals (< 0.015 eV/A) in ~20s GPU time:
   - LaBa2Ni2O5F2 anion polymorphs: outer_F2, inner_F_swap (Wu-2024 bridge), eq_F_swap
   - Next-gen ambient oxyfluorides: LaSr2Ni2O5F2, LaBaSrNi2O5F2, YBa2Ni2O5F2, trilayer La2Ba2Ni3O8F2
   - Strict 5-element competing phases & topotactic reagents:
     LaOF, LaF3, NiF2, La2NiO4, CuF2, CuO, LaBa2Ni2O6 precursor, SrF2, YOF, Y2O3
2. Runs 300 K (10 ps, 48-68 atom supercell) NVT GPU MD on the 4 brand-new oxyfluorides
   (LaSr2Ni2O5F2, LaBaSrNi2O5F2, YBa2Ni2O5F2, trilayer La2Ba2Ni3O8F2)!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_stage1_mace_out")
SEED_JSON = """__SEED_JSON__"""


def ensure_deps() -> None:
    try:
        import ase, mace  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"])


def relax_struct(atoms, calc, relax_cell: bool = True, fmax: float = 0.015, steps: int = 120):
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    a = atoms.copy()
    a.calc = calc
    if relax_cell:
        opt = BFGS(FrechetCellFilter(a), logfile=None)
    else:
        opt = BFGS(a, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    e = float(a.get_potential_energy())
    return a, e


def run_nvt_md(atoms, calc, temp_k: float = 300.0, n_steps: int = 4000, dt_fs: float = 2.5) -> dict:
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    t0 = time.time()
    sc = atoms.copy()
    sc.calc = calc
    MaxwellBoltzmannDistribution(sc, temperature_K=temp_k, rng=np.random.default_rng(42))
    Stationary(sc)
    pos0 = sc.get_positions().copy()
    dyn = Langevin(sc, timestep=dt_fs * units.fs, temperature_K=temp_k, friction=0.01 / units.fs, rng=np.random.default_rng(42))
    rmsds, temps = [], []

    def _log():
        disp = sc.get_positions() - pos0
        disp -= np.mean(disp, axis=0, keepdims=True)
        rmsds.append(float(np.sqrt(np.mean(np.sum(disp**2, axis=1)))))
        temps.append(float(sc.get_temperature()))
        if len(rmsds) % 25 == 0:
            print(f"      step {len(rmsds)*40}/{n_steps} rmsd={rmsds[-1]:.3f} A T={temps[-1]:.0f} K ({time.time()-t0:.0f}s)", flush=True)

    dyn.attach(_log, interval=max(1, n_steps // 100))
    dyn.run(n_steps)
    half = len(rmsds) // 2
    mean_rmsd = float(np.mean(rmsds[half:]))
    max_rmsd = float(np.max(rmsds))
    return {
        "temp_k": temp_k,
        "duration_ps": round(n_steps * dt_fs / 1000.0, 1),
        "nat_supercell": len(sc),
        "mean_rmsd_a": round(mean_rmsd, 4),
        "max_rmsd_a": round(max_rmsd, 4),
        "mean_temp_k": round(float(np.mean(temps[half:])), 1),
        "passed_strict_gate": bool(mean_rmsd < 0.25 and max_rmsd < 0.35),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    import torch
    from ase import Atoms
    from mace.calculators import mace_mp

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p10-mace] Loading MACE-MP-0 medium on {dev}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=dev)

    rec = json.loads(SEED_JSON)
    cell12 = np.asarray(rec["cell_sym"], dtype=float)
    spos12 = np.asarray(rec["scaled_pos_sym"], dtype=float)
    syms12 = list(rec["symbols_sym"])  # ['La','Ba','Ba','Ni','Ni','O'(in),'F','F','O','O','O','O']

    def make_atoms(syms, cell, spos):
        return Atoms(symbols=syms, cell=cell, scaled_positions=spos, pbc=True)

    def pack(a, e):
        return {
            "symbols": list(a.get_chemical_symbols()),
            "cell": a.get_cell().tolist(),
            "spos": a.get_scaled_positions().tolist(),
            "nat": len(a),
            "mace_e_ev_at": round(e / len(a), 6),
        }

    # Build all structures to relax
    structs: dict[str, tuple[Atoms, bool]] = {}

    # 1. Anion site-preference polymorphs of LaBa2Ni2O5F2 (fixed cell12 so identical basis comparison, positions relaxed!)
    structs["LaBa2Ni2O5F2_outer_F2"] = (make_atoms(syms12, cell12, spos12), False)
    s_in = list(syms12); s_in[5], s_in[6] = s_in[6], s_in[5]
    structs["LaBa2Ni2O5F2_inner_F_swap"] = (make_atoms(s_in, cell12, spos12), False)
    s_eq = list(syms12); s_eq[8], s_eq[6] = s_eq[6], s_eq[8]
    structs["LaBa2Ni2O5F2_eq_F_swap"] = (make_atoms(s_eq, cell12, spos12), False)

    # 2. Next-gen ambient oxyfluorides (full vc-relax!)
    structs["LaSr2Ni2O5F2"] = (make_atoms(["Sr" if s == "Ba" else s for s in syms12], cell12 * np.array([[0.975], [0.975], [0.96]]), spos12), True)
    structs["LaBaSrNi2O5F2"] = (make_atoms(["La", "Ba", "Sr"] + syms12[3:], cell12 * np.array([[0.988], [0.988], [0.98]]), spos12), True)
    structs["YBa2Ni2O5F2"] = (make_atoms(["Y" if s == "La" else s for s in syms12], cell12 * np.array([[0.985], [0.985], [0.97]]), spos12), True)

    # Trilayer I4/mmm La2Ba2Ni3O8F2 (17 atoms)
    a_t, c_t = 3.90, 28.20
    c_tri = np.array([[a_t, 0, 0], [0, a_t, 0], [0.5 * a_t, 0.5 * a_t, 0.5 * c_t]])
    def bct(x, y, z):
        return [(x - z) % 1.0, (y - z) % 1.0, (2.0 * z) % 1.0]
    tri_atoms = [
        ("La", bct(0.5, 0.5, 0.069)), ("La", bct(0.5, 0.5, -0.069)),
        ("Ba", bct(0.5, 0.5, 0.205)), ("Ba", bct(0.5, 0.5, -0.205)),
        ("Ni", bct(0.0, 0.0, 0.000)),
        ("Ni", bct(0.0, 0.0, 0.138)), ("Ni", bct(0.0, 0.0, -0.138)),
        ("O",  bct(0.0, 0.0, 0.069)), ("O",  bct(0.0, 0.0, -0.069)),
        ("F",  bct(0.0, 0.0, 0.228)), ("F",  bct(0.0, 0.0, -0.228)),
        ("O",  bct(0.5, 0.0, 0.000)), ("O",  bct(0.0, 0.5, 0.000)),
        ("O",  bct(0.5, 0.0, 0.138)), ("O",  bct(0.0, 0.5, 0.138)),
        ("O",  bct(0.5, 0.0, -0.138)), ("O", bct(0.0, 0.5, -0.138)),
    ]
    structs["La2Ba2Ni3O8F2"] = (make_atoms([s for s, _ in tri_atoms], c_tri, [p for _, p in tri_atoms]), True)

    # 3. Precursor LaBa2Ni2O6 (La3Ni2O6-like, 11 atoms) + 9 competing-phase & topotactic refs
    s_o6 = ["O" if s == "F" else s for i, s in enumerate(syms12) if i != 5]
    p_o6 = np.delete(spos12, 5, axis=0)
    structs["LaBa2Ni2O6_precursor"] = (make_atoms(s_o6, cell12, p_o6), True)

    structs["LaOF_P4nmm"] = (make_atoms(
        ["La", "La", "O", "O", "F", "F"], np.diag([4.091, 4.091, 5.836]),
        [[0.25, 0.25, 0.222], [0.75, 0.75, 0.778], [0.75, 0.25, 0], [0.25, 0.75, 0], [0.75, 0.25, 0.5], [0.25, 0.75, 0.5]],
    ), True)
    u_f = 0.303
    structs["NiF2_U4"] = (make_atoms(
        ["Ni", "Ni", "F", "F", "F", "F"], np.diag([4.65, 4.65, 3.08]),
        [[0, 0, 0], [0.5, 0.5, 0.5], [u_f, u_f, 0], [1 - u_f, 1 - u_f, 0], [0.5 + u_f, 0.5 - u_f, 0.5], [0.5 - u_f, 0.5 + u_f, 0.5]],
    ), True)
    a_lf, c_lf = 4.148, 7.354
    structs["LaF3_tysonite"] = (make_atoms(
        ["La", "La", "F", "F", "F", "F", "F", "F"],
        [[a_lf, 0, 0], [-0.5 * a_lf, 0.5 * math.sqrt(3) * a_lf, 0], [0, 0, c_lf]],
        [[1/3, 2/3, 0.25], [2/3, 1/3, 0.75], [0, 0, 0.25], [0, 0, 0.75], [1/3, 2/3, 0.58], [2/3, 1/3, 0.42], [1/3, 2/3, 0.92], [2/3, 1/3, 0.08]],
    ), True)
    a_214, c_214 = 3.868, 12.68
    structs["La2NiO4_U4"] = (make_atoms(
        ["La", "La", "Ni", "O", "O", "O", "O"],
        [[a_214, 0, 0], [0, a_214, 0], [0.5 * a_214, 0.5 * a_214, 0.5 * c_214]],
        [bct(0, 0, 0.362), bct(0, 0, 0.638), bct(0, 0, 0), bct(0.5, 0, 0), bct(0, 0.5, 0), bct(0, 0, 0.175), bct(0, 0, 0.825)],
    ), True)
    beta_cf = math.radians(121.1)
    structs["CuF2_U4"] = (make_atoms(
        ["Cu", "Cu", "F", "F", "F", "F"],
        [[3.30, 0, 0], [0, 4.56, 0], [5.36 * math.cos(beta_cf), 0, 5.36 * math.sin(beta_cf)]],
        [[0, 0, 0], [0, 0.5, 0.5], [0.044, 0.296, 0.298], [0.956, 0.704, 0.702], [0.956, 0.796, 0.202], [0.044, 0.204, 0.798]],
    ), True)
    beta_co = math.radians(99.54)
    a_co, b_co, c_co = 4.684, 3.423, 5.129
    c_cuo = np.array([[0.5 * a_co, 0.5 * b_co, 0], [0.5 * a_co, -0.5 * b_co, 0], [c_co * math.cos(beta_co), 0, c_co * math.sin(beta_co)]])
    conv_co = np.array([[a_co, 0, 0], [0, b_co, 0], [c_co * math.cos(beta_co), 0, c_co * math.sin(beta_co)]])
    p_cuo = (np.array([[0.25, 0.25, 0], [0.25, 0.75, 0.5], [0, 0.418, 0.25], [0, 0.582, 0.75]]) @ conv_co) @ np.linalg.inv(c_cuo)
    structs["CuO_U4"] = (make_atoms(["Cu", "Cu", "O", "O"], c_cuo, p_cuo), True)
    a_sf = 5.80
    structs["SrF2"] = (make_atoms(["Sr", "F", "F"], 0.5 * a_sf * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]), [[0, 0, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]), True)
    structs["YOF"] = (make_atoms(["Y", "Y", "O", "O", "F", "F"], np.diag([3.91, 3.91, 5.43]),
                                 [[0.25, 0.25, 0.222], [0.75, 0.75, 0.778], [0.75, 0.25, 0], [0.25, 0.75, 0], [0.75, 0.25, 0.5], [0.25, 0.75, 0.5]]), True)
    a_y, c_y = 3.81, 6.05
    structs["Y2O3"] = (make_atoms(["Y", "Y", "O", "O", "O"], [[a_y, 0, 0], [-0.5 * a_y, 0.5 * math.sqrt(3) * a_y, 0], [0, 0, c_y]],
                                  [[1/3, 2/3, 0.246], [2/3, 1/3, 0.754], [0, 0, 0], [1/3, 2/3, 0.645], [2/3, 1/3, 0.355]]), True)

    relaxed_out = {}
    relaxed_atoms = {}
    for nm, (at, rcell) in structs.items():
        t0 = time.time()
        ra, e = relax_struct(at, calc, relax_cell=rcell)
        relaxed_atoms[nm] = ra
        relaxed_out[nm] = pack(ra, e)
        print(f"  [relax] {nm:26s}: E_mace={e/len(ra):.5f} eV/at  a={np.linalg.norm(ra.get_cell()[0]):.3f} A [{time.time()-t0:.1f}s]", flush=True)

    # 4. Run 300 K (10 ps) NVT GPU MD in float32 (8x faster on T4!) on the 4 brand-new ambient oxyfluorides!
    calc_md = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=dev)
    md_out = {}
    for nm in ("LaSr2Ni2O5F2", "LaBaSrNi2O5F2", "YBa2Ni2O5F2", "La2Ba2Ni3O8F2"):
        sc = relaxed_atoms[nm].repeat((2, 2, 1))
        print(f"  [md 300K] {nm} ({len(sc)} atoms, 10 ps)...", flush=True)
        md_out[nm] = run_nvt_md(sc, calc_md, temp_k=300.0, n_steps=4000, dt_fs=2.5)
        print(f"    -> mean_rmsd={md_out[nm]['mean_rmsd_a']} A, max={md_out[nm]['max_rmsd_a']} A, PASS={md_out[nm]['passed_strict_gate']} ({md_out[nm]['elapsed_s']}s)", flush=True)

    (OUT_DIR / "phase10_stage1_mace_results.json").write_text(json.dumps({"relaxed": relaxed_out, "md_300k": md_out}, indent=2))
    print("[p10-mace] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
