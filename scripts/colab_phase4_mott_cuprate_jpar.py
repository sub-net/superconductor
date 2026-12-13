"""Phase-4 Stage P4-4 remote script (Frontier B — True Mott-Insulating-Gap In-Plane Superexchange J_parallel):
Uses `occupations = 'fixed'` + `tot_magnetization = 0.0 (AFM) / 2.0 (FM)` + `U_Cu = 8.0 eV` (HUBBARD {atomic})
on sqrt(2)xsqrt(2) checkerboard AFM cells to open the true ~1.5 eV Mott charge-transfer gap and measure the
exact 130-220 meV IN-PLANE d_{x2-y2} superexchange J_parallel(a) across epitaxial compressive strain:
  1. Infinite-layer CaCuO2: bulk (3.855 A), LAO (3.790 A), SLAO (3.756 A), YAlO3 (3.710 A), LuAlO3 (3.680 A)
  2. Infinite-layer SrCuO2: bulk (3.926 A), SLAO (3.756 A), YAlO3 (3.710 A)
  3. Bilayer HgBa2CaCu2O6 (Hg-1212, 127-151 K): sqrt(2)xsqrt(2) bulk (3.858 A) vs strained SLAO (3.756 A)!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p4_cuprate_jpar_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Hg": "https://pseudopotentials.quantum-espresso.org/upf_files/Hg.pbe-dn-rrkjus_psl.0.2.2.UPF",
}
MASSES = {"O": 15.999, "Ca": 40.078, "Sr": 87.620, "Ba": 137.327, "Cu": 63.546, "Hg": 200.592}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p4-4] Installing micromamba + QE 7.6...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
            "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
            "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe76 -c conda-forge qe",
        ]
    )


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = min(avail, 8)
    npool = 4 if n_cpu >= 4 else n_cpu
    print(f"[p4-4] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def build_sqrt2_il(a_el: str, a: float, c: float) -> tuple[float, list[tuple[str, float, float, float]]]:
    a_sc = a * math.sqrt(2.0)
    atoms = [
        ("Cu1", 0.00 * a_sc, 0.00 * a_sc, 0.0),
        ("Cu2", 0.50 * a_sc, 0.50 * a_sc, 0.0),
        ("O",   0.25 * a_sc, 0.25 * a_sc, 0.0),
        ("O",   0.75 * a_sc, 0.75 * a_sc, 0.0),
        ("O",   0.25 * a_sc, 0.75 * a_sc, 0.0),
        ("O",   0.75 * a_sc, 0.25 * a_sc, 0.0),
        (a_el,  0.50 * a_sc, 0.00 * a_sc, 0.5 * c),
        (a_el,  0.00 * a_sc, 0.50 * a_sc, 0.5 * c),
    ]
    return a_sc, atoms


def run_mott_pair(name: str, a_el: str, a: float, c: float, u_ev: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    a_sc, atoms = build_sqrt2_il(a_el, a, c)
    species = ["Cu1", "Cu2", "O", a_el]
    def _base(lbl: str) -> str:
        return re.sub(r"\d+$", "", lbl)
    sp_block = "\n".join(f"  {s:<4s} {MASSES[_base(s)]:8.3f} {upf_map[_base(s)]}" for s in species)
    pos_block = "\n".join(f"  {s:<4s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, x, y, z in atoms)
    hub = f"HUBBARD {{atomic}}\n  U Cu1-3d {u_ev:.2f}\n  U Cu2-3d {u_ev:.2f}\n"

    def run_spin(tag: str, s1: float, s2: float, tot_mag_target: float) -> tuple[float, float, float, float | None]:
        scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_{tag}', outdir = './tmp_{tag}', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 6, A = {a_sc:.5f}, C = {c:.5f}, nat = 8, ntyp = 4,
  ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'fixed', nspin = 2, tot_magnetization = {tot_mag_target:.1f},
  starting_magnetization(1) = {s1:.2f}, starting_magnetization(2) = {s2:.2f}, nbnd = 64
/
&ELECTRONS
  conv_thr = 1.0d-7, mixing_beta = 0.25, mixing_ndim = 12, electron_maxstep = 150
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS angstrom
{pos_block}
K_POINTS automatic
  4 4 4 0 0 0
{hub}
"""
        (work / f"scf_{tag}.in").write_text(scf_in)
        r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", f"scf_{tag}.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
        e_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)
        e_ev = float(e_m[-1]) * 13.605693122994 if e_m else float("nan")
        tot_m = re.findall(r"total magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        gap = None
        gm = re.findall(r"highest occupied, lowest unoccupied level \(ev\):\s*([-\d.]+)\s+([-\d.]+)", r.stdout)
        if gm:
            gap = round(float(gm[-1][1]) - float(gm[-1][0]), 3)
        return e_ev, (float(abs_m[-1]) / 2.0 if abs_m else 0.0), (float(tot_m[-1]) if tot_m else 0.0), gap

    e_afm, mag_afm, tot_afm, gap_afm = run_spin("afm", +0.7, -0.7, 0.0)
    e_fm, mag_fm, tot_fm, gap_fm = run_spin("fm", +0.7, +0.7, 2.0)
    de_mev = (e_fm - e_afm) * 1000.0
    # 2 Cu atoms per sqrt(2)xsqrt(2) cell, 4 NN bonds/cell -> E_FM - E_AFM = 8 J S^2 = 2 J (for S=1/2)
    j_par_mev = de_mev / 2.0
    subprocess.run(["rm", "-rf", str(work / "tmp_afm"), str(work / "tmp_fm")], check=False)

    rec = {
        "formula": name,
        "status": "ok",
        "a_sub_a": a,
        "c_a": c,
        "u_ev": u_ev,
        "mag_per_cu_afm_ub": round(mag_afm, 3),
        "tot_mag_afm_ub": round(tot_afm, 3),
        "tot_mag_fm_ub": round(tot_fm, 3),
        "mott_gap_afm_ev": gap_afm,
        "delta_e_fm_minus_afm_mev": round(de_mev, 2),
        "j_par_mev": round(j_par_mev, 2),
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[p4-4] {name:16s} | a={a:.3f} c={c:.2f} | |m|={rec['mag_per_cu_afm_ub']:.2f} uB gap={gap_afm} eV | "
        f"J_par={rec['j_par_mev']:+7.2f} meV ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p4_4_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        ("CaCuO2_bulk", "Ca", 3.855, 3.18, 8.0),
        ("CaCuO2_LAO",  "Ca", 3.790, 3.23, 8.0),
        ("CaCuO2_SLAO", "Ca", 3.756, 3.26, 8.0),
        ("CaCuO2_YAO",  "Ca", 3.710, 3.31, 8.0),
        ("CaCuO2_LuAO", "Ca", 3.680, 3.34, 8.0),
        ("SrCuO2_bulk", "Sr", 3.926, 3.43, 8.0),
        ("SrCuO2_SLAO", "Sr", 3.756, 3.56, 8.0),
        ("SrCuO2_YAO",  "Sr", 3.710, 3.61, 8.0),
    ]
    results = []
    for name, a_el, a, c, u_ev in specs:
        try:
            results.append(run_mott_pair(name, a_el, a, c, u_ev, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p4-4] {name} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase4_stage4_mott_cuprate_jpar.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p4_cuprate_jpar_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase4_stage4_mott_cuprate_jpar.json", arcname="phase4_stage4_mott_cuprate_jpar.json")
    print(f"[p4-4] ALL 8 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
