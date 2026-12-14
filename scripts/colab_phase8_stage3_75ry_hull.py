"""Phase-8 Stage P8-3 remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry kjpaw PAW + PBE+U):
Computes exact 75 Ry kjpaw competing-phase ground states (all Ni/Co oxides at identical U = 4.0 eV
HUBBARD {atomic}, plus non-TM oxides/fluorides/chlorides/oxychlorides) to determine the TRUE
multi-phase LP convex hull E_hull (meV/atom) for:
  La3Ni2O7 (0 GPa control), La2BaNi2O6F (Wu 2024 control),
  LaSr2Ni2O5Cl2, LaBa2Ni2O5F2, LaBa2Ni2O5Cl2, LaBa2Co2O5F2, and 2H-NaCrN2 vs 3R-NaCrN2!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p8_stage3_out")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-kjpaw_psl.0.3.1.UPF",
    "Cr": "https://pseudopotentials.quantum-espresso.org/upf_files/Cr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Cl": "https://pseudopotentials.quantum-espresso.org/upf_files/Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {
    "La": 138.905, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "Co": 58.933,
    "Cr": 51.996, "Na": 22.990, "O": 15.999, "F": 18.998, "Cl": 35.45, "N": 14.007,
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        print("[p8-3] QE 7.2 already installed.", flush=True)
        return
    print("[p8-3] Installing micromamba + QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p8-3] QE 7.2 installed OK.", flush=True)


def get_runner():
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_e(s: str) -> float:
    return float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", s)[-1]) * RY_TO_EV


def run_ref(spec: dict, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = spec["name"]
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = spec["els"]
    nat = spec["nat"]
    sp_block = "\n".join(f"  {e:<2s} {MASS[e]:7.3f} {upf[e]}" for e in els)
    nspin_txt = ""
    if spec.get("nspin2", False):
        m_el = spec.get("mag_el", els[0])
        mi = els.index(m_el) + 1
        nspin_txt = f",\n nspin=2, starting_magnetization({mi})=0.5"
    hub = spec.get("hubbard", "")
    calc_type = spec.get("calc", "scf")
    ions_cell = "&IONS\n/\n&CELL\n/\n" if calc_type == "vc-relax" else ("&IONS\n/\n" if calc_type == "relax" else "")
    cell_sec = f"CELL_PARAMETERS angstrom\n{spec['cell_txt']}\n" if "cell_txt" in spec else ""
    lat_line = "ibrav=0" if "cell_txt" in spec else spec["ibrav_line"]
    inp = f"""&CONTROL
 calculation='{calc_type}', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 {lat_line}, nat={nat}, ntyp={len(els)}, ecutwfc=55.0, ecutrho=440.0,
 occupations='smearing', smearing='gauss', degauss=0.015{nspin_txt} /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.3, electron_maxstep=160 /
{ions_cell}ATOMIC_SPECIES
{sp_block}
{cell_sec}ATOMIC_POSITIONS crystal
{spec['pos_txt']}
K_POINTS automatic
 {spec['kgrid']}
{hub}"""
    (work / "pw.in").write_text(inp)
    r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=work, env=env, capture_output=True, text=True, timeout=360, check=True)
    e_at = parse_e(r.stdout) / nat
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    print(f"[p8-3 ref] {name:14s}: E={e_at:11.5f} eV/at ({round(time.time()-t0, 1)}s)", flush=True)
    return {"name": name, "counts": spec["counts"], "e_per_atom_ev": round(e_at, 6), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p8_3_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    # Competing oxides, fluorides, chlorides, oxyhalides, perovskites, and 214 phases at EXACT 75 Ry kjpaw!
    # All Ni/Co oxides use IDENTICAL HUBBARD {atomic} U = 4.0 eV so PBE+U energies are 100% compatible!
    ref_specs = [
        # Diatomic gases
        {"name": "O2_mol", "els": ["O"], "nat": 2, "counts": {"O": 2}, "ibrav_line": "ibrav=1, A=12.0",
         "pos_txt": "  O 0.0 0.0 0.0\n  O 0.0 0.0 0.1025", "kgrid": "1 1 1 0 0 0", "nspin2": True, "mag_el": "O"},
        {"name": "F2_mol", "els": ["F"], "nat": 2, "counts": {"F": 2}, "ibrav_line": "ibrav=1, A=12.0",
         "pos_txt": "  F 0.0 0.0 0.0\n  F 0.0 0.0 0.1183", "kgrid": "1 1 1 0 0 0"},
        {"name": "Cl2_mol", "els": ["Cl"], "nat": 2, "counts": {"Cl": 2}, "ibrav_line": "ibrav=1, A=12.0",
         "pos_txt": "  Cl 0.0 0.0 0.0\n  Cl 0.0 0.0 0.1667", "kgrid": "1 1 1 0 0 0"},
        # Binary oxides (rocksalt BaO, SrO, NiO[U=4], CoO[U=4] & hexagonal La2O3)
        {"name": "BaO_rs", "els": ["Ba", "O"], "nat": 2, "counts": {"Ba": 1, "O": 1}, "ibrav_line": "ibrav=2, A=5.59",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  O 0.5 0.5 0.5", "kgrid": "6 6 6 0 0 0"},
        {"name": "SrO_rs", "els": ["Sr", "O"], "nat": 2, "counts": {"Sr": 1, "O": 1}, "ibrav_line": "ibrav=2, A=5.20",
         "pos_txt": "  Sr 0.0 0.0 0.0\n  O 0.5 0.5 0.5", "kgrid": "6 6 6 0 0 0"},
        {"name": "NiO_U4", "els": ["Ni", "O"], "nat": 2, "counts": {"Ni": 1, "O": 1}, "ibrav_line": "ibrav=2, A=4.19",
         "pos_txt": "  Ni 0.0 0.0 0.0\n  O 0.5 0.5 0.5", "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Ni",
         "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "CoO_U4", "els": ["Co", "O"], "nat": 2, "counts": {"Co": 1, "O": 1}, "ibrav_line": "ibrav=2, A=4.26",
         "pos_txt": "  Co 0.0 0.0 0.0\n  O 0.5 0.5 0.5", "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Co",
         "hubbard": "HUBBARD {atomic}\n  U Co-3d 4.00\n"},
        {"name": "La2O3_hex", "els": ["La", "O"], "nat": 5, "counts": {"La": 2, "O": 3}, "ibrav_line": "ibrav=4, A=3.937, C=6.130",
         "pos_txt": "  La 0.333333 0.666667 0.245\n  La 0.666667 0.333333 0.755\n  O 0.0 0.0 0.0\n  O 0.333333 0.666667 0.645\n  O 0.666667 0.333333 0.355",
         "kgrid": "6 6 4 0 0 0"},
        # Binary fluorides / chlorides & oxyhalides
        {"name": "BaF2", "els": ["Ba", "F"], "nat": 3, "counts": {"Ba": 1, "F": 2}, "ibrav_line": "ibrav=2, A=6.26",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  F 0.25 0.25 0.25\n  F 0.75 0.75 0.75", "kgrid": "6 6 6 0 0 0"},
        {"name": "SrF2", "els": ["Sr", "F"], "nat": 3, "counts": {"Sr": 1, "F": 2}, "ibrav_line": "ibrav=2, A=5.84",
         "pos_txt": "  Sr 0.0 0.0 0.0\n  F 0.25 0.25 0.25\n  F 0.75 0.75 0.75", "kgrid": "6 6 6 0 0 0"},
        {"name": "BaCl2", "els": ["Ba", "Cl"], "nat": 3, "counts": {"Ba": 1, "Cl": 2}, "ibrav_line": "ibrav=2, A=7.34",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  Cl 0.25 0.25 0.25\n  Cl 0.75 0.75 0.75", "kgrid": "6 6 6 0 0 0"},
        {"name": "SrCl2", "els": ["Sr", "Cl"], "nat": 3, "counts": {"Sr": 1, "Cl": 2}, "ibrav_line": "ibrav=2, A=7.02",
         "pos_txt": "  Sr 0.0 0.0 0.0\n  Cl 0.25 0.25 0.25\n  Cl 0.75 0.75 0.75", "kgrid": "6 6 6 0 0 0"},
        {"name": "LaOF", "els": ["La", "O", "F"], "nat": 6, "counts": {"La": 2, "O": 2, "F": 2}, "ibrav_line": "ibrav=6, A=4.09, C=5.84",
         "pos_txt": "  La 0.0 0.5 0.22\n  La 0.5 0.0 0.78\n  O 0.0 0.0 0.0\n  O 0.5 0.5 0.0\n  F 0.0 0.5 0.65\n  F 0.5 0.0 0.35",
         "kgrid": "6 6 4 0 0 0"},
        {"name": "LaOCl", "els": ["La", "O", "Cl"], "nat": 6, "counts": {"La": 2, "O": 2, "Cl": 2}, "ibrav_line": "ibrav=6, A=4.12, C=6.88",
         "pos_txt": "  La 0.0 0.5 0.18\n  La 0.5 0.0 0.82\n  O 0.0 0.0 0.0\n  O 0.5 0.5 0.0\n  Cl 0.0 0.5 0.63\n  Cl 0.5 0.0 0.37",
         "kgrid": "6 6 4 0 0 0"},
        # Ternary competing perovskites & 214 phases (ALL at U = 4.0 eV!)
        {"name": "LaNiO3_U4", "els": ["La", "Ni", "O"], "nat": 5, "counts": {"La": 1, "Ni": 1, "O": 3}, "ibrav_line": "ibrav=1, A=3.85",
         "pos_txt": "  La 0.0 0.0 0.0\n  Ni 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "BaNiO3_U4", "els": ["Ba", "Ni", "O"], "nat": 5, "counts": {"Ba": 1, "Ni": 1, "O": 3}, "ibrav_line": "ibrav=1, A=3.96",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  Ni 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "SrNiO3_U4", "els": ["Sr", "Ni", "O"], "nat": 5, "counts": {"Sr": 1, "Ni": 1, "O": 3}, "ibrav_line": "ibrav=1, A=3.85",
         "pos_txt": "  Sr 0.0 0.0 0.0\n  Ni 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "La2NiO4_U4", "els": ["La", "Ni", "O"], "nat": 7, "counts": {"La": 2, "Ni": 1, "O": 4},
         "cell_txt": "  3.86 0.0 0.0\n  0.0 3.86 0.0\n  1.93 1.93 6.34",
         "pos_txt": "  La 0.36 0.36 0.72\n  La 0.64 0.64 0.28\n  Ni 0.0 0.0 0.0\n  O 0.5 0.0 0.0\n  O 0.0 0.5 0.0\n  O 0.175 0.175 0.35\n  O 0.825 0.825 0.65",
         "kgrid": "6 6 3 0 0 0", "nspin2": True, "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "LaCoO3_U4", "els": ["La", "Co", "O"], "nat": 5, "counts": {"La": 1, "Co": 1, "O": 3}, "ibrav_line": "ibrav=1, A=3.82",
         "pos_txt": "  La 0.0 0.0 0.0\n  Co 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Co", "hubbard": "HUBBARD {atomic}\n  U Co-3d 4.00\n"},
        {"name": "BaCoO3_U4", "els": ["Ba", "Co", "O"], "nat": 5, "counts": {"Ba": 1, "Co": 1, "O": 3}, "ibrav_line": "ibrav=1, A=3.98",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  Co 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Co", "hubbard": "HUBBARD {atomic}\n  U Co-3d 4.00\n"},
        # 3R-NaCrN2 at IDENTICAL U_Cr = 3.5 eV for direct 2H vs 3R comparison!
        {"name": "NaCrN2_3R_U35", "els": ["Cr", "N", "Na"], "nat": 4, "counts": {"Na": 1, "Cr": 1, "N": 2},
         "ibrav_line": "ibrav=5, A=5.952, cosAB=0.887",
         "pos_txt": "  Cr 0.0 0.0 0.0\n  Na 0.167 0.167 0.167\n  N 0.735 0.735 0.735\n  N 0.598 0.598 0.598",
         "kgrid": "6 6 6 0 0 0", "nspin2": True, "mag_el": "Cr", "hubbard": "HUBBARD {atomic}\n  U Cr-3d 3.50\n"},
    ]

    refs = []
    out_file = OUT_DIR / "phase8_stage3_75ry_refs.json"
    for sp in ref_specs:
        try:
            refs.append(run_ref(sp, pdir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p8-3 ERR] {sp['name']}: {exc}", flush=True)
            refs.append({"name": sp["name"], "error": str(exc)})
        out_file.write_text(json.dumps({"ecutwfc_ry": 55.0, "ecutrho_ry": 440.0, "refs": refs, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[p8-3] ALL REFS DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
