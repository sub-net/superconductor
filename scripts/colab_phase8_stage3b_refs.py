"""Phase-8 Stage P8-3b remote script (CPU_HIGHMEM, 55 Ry / 440 Ry kjpaw PBE+U):
Computes the 5 remaining perovskite/214/3R competing references cleanly with fast symmetrized k-grids:
  BaNiO3_U4 (4x4x4), La2NiO4_U4 (4x4x2), LaCoO3_U4 (4x4x4), BaCoO3_U4 (4x4x4), NaCrN2_3R_U35 (6x6x6).
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p8_stage3b_out")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-kjpaw_psl.0.3.1.UPF",
    "Cr": "https://pseudopotentials.quantum-espresso.org/upf_files/Cr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "Co": 58.933, "Cr": 51.996, "Na": 22.990, "O": 15.999, "N": 14.007}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p8-3b] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p8-3b] QE 7.2 OK.", flush=True)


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
    mi = els.index(spec["mag_el"]) + 1
    cell_sec = f"CELL_PARAMETERS angstrom\n{spec['cell_txt']}\n" if "cell_txt" in spec else ""
    lat_line = "ibrav=0" if "cell_txt" in spec else spec["ibrav_line"]
    inp = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 {lat_line}, nat={nat}, ntyp={len(els)}, ecutwfc=55.0, ecutrho=440.0,
 occupations='smearing', smearing='gauss', degauss=0.015,
 nspin=2, starting_magnetization({mi})=0.5 /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.25, electron_maxstep=160 /
ATOMIC_SPECIES
{sp_block}
{cell_sec}ATOMIC_POSITIONS crystal
{spec['pos_txt']}
K_POINTS automatic
 {spec['kgrid']}
{spec['hubbard']}"""
    (work / "pw.in").write_text(inp)
    r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=work, env=env, capture_output=True, text=True, timeout=360, check=True)
    e_at = parse_e(r.stdout) / nat
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    print(f"[p8-3b ref] {name:14s}: E={e_at:11.5f} eV/at ({round(time.time()-t0, 1)}s)", flush=True)
    return {"name": name, "counts": spec["counts"], "e_per_atom_ev": round(e_at, 6), "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p8_3b_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    specs = [
        {"name": "BaNiO3_U4", "els": ["Ba", "Ni", "O"], "nat": 5, "counts": {"Ba": 1, "Ni": 1, "O": 3},
         "ibrav_line": "ibrav=1, A=3.96",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  Ni 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "4 4 4 0 0 0", "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "La2NiO4_U4", "els": ["La", "Ni", "O"], "nat": 7, "counts": {"La": 2, "Ni": 1, "O": 4},
         "ibrav_line": "ibrav=7, A=3.86, C=12.68",
         "pos_txt": "  La 0.36 0.36 0.72\n  La 0.64 0.64 0.28\n  Ni 0.0 0.0 0.0\n  O 0.5 0.0 0.0\n  O 0.0 0.5 0.0\n  O 0.175 0.175 0.35\n  O 0.825 0.825 0.65",
         "kgrid": "4 4 2 0 0 0", "mag_el": "Ni", "hubbard": "HUBBARD {atomic}\n  U Ni-3d 4.00\n"},
        {"name": "LaCoO3_U4", "els": ["La", "Co", "O"], "nat": 5, "counts": {"La": 1, "Co": 1, "O": 3},
         "ibrav_line": "ibrav=1, A=3.82",
         "pos_txt": "  La 0.0 0.0 0.0\n  Co 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "4 4 4 0 0 0", "mag_el": "Co", "hubbard": "HUBBARD {atomic}\n  U Co-3d 4.00\n"},
        {"name": "BaCoO3_U4", "els": ["Ba", "Co", "O"], "nat": 5, "counts": {"Ba": 1, "Co": 1, "O": 3},
         "ibrav_line": "ibrav=1, A=3.98",
         "pos_txt": "  Ba 0.0 0.0 0.0\n  Co 0.5 0.5 0.5\n  O 0.5 0.5 0.0\n  O 0.5 0.0 0.5\n  O 0.0 0.5 0.5",
         "kgrid": "4 4 4 0 0 0", "mag_el": "Co", "hubbard": "HUBBARD {atomic}\n  U Co-3d 4.00\n"},
        {"name": "NaCrN2_3R_U35", "els": ["Cr", "N", "Na"], "nat": 4, "counts": {"Na": 1, "Cr": 1, "N": 2},
         "ibrav_line": "ibrav=5, A=5.952, cosAB=0.887",
         "pos_txt": "  Cr 0.0 0.0 0.0\n  Na 0.167 0.167 0.167\n  N 0.735 0.735 0.735\n  N 0.598 0.598 0.598",
         "kgrid": "6 6 6 0 0 0", "mag_el": "Cr", "hubbard": "HUBBARD {atomic}\n  U Cr-3d 3.50\n"},
    ]
    refs = []
    out_file = OUT_DIR / "phase8_stage3b_refs.json"
    for sp in specs:
        try:
            refs.append(run_ref(sp, pdir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p8-3b ERR] {sp['name']}: {exc}", flush=True)
            refs.append({"name": sp["name"], "error": str(exc)})
        out_file.write_text(json.dumps({"refs": refs, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[p8-3b] ALL 5 REFS DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
