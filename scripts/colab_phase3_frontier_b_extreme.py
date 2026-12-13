"""Phase-3 Stage P3-4 remote script (Frontier B Next Level — Unconventional Extreme Strain & Cuprate J_parallel):
1. Bilayer Nickelate extreme epitaxial strain + rare-earth chemical pressure sweep (I4/mmm, PBE+U, U_Ni=4 eV):
   - La3Ni2O7 on LaAlO3 (a=3.790 A), YAlO3 (a=3.710 A, -3.2%), LuAlO3 (a=3.680 A, -4.0%)
   - Pr3Ni2O7 on SLAO (3.756 A) and YAlO3 (3.710 A) [4f frozen in core via Pr.pbe-spdn!]
   - Nd3Ni2O7 on YAlO3 (3.710 A) and Y3Ni2O7 on YAlO3 (3.710 A)
2. True sqrt(2)xsqrt(2) checkerboard AFM IN-PLANE superexchange J_parallel (PBE+U, U_Cu=7 eV):
   - Infinite-layer CaCuO2 (bulk 3.855 A vs SLAO 3.756 A vs YAlO3 3.710 A)
   - Infinite-layer SrCuO2 (bulk 3.926 A vs SLAO 3.756 A)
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

OUT_DIR = Path("/content/p3_frontier_b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Y":  "https://pseudopotentials.quantum-espresso.org/upf_files/Y.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-rrkjus_psl.0.1.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-rrkjus_psl.1.0.0.UPF",
    "Pr": "https://pseudopotentials.quantum-espresso.org/upf_files/Pr.pbe-spdn-rrkjus_psl.1.0.0.UPF",
    "Nd": "https://pseudopotentials.quantum-espresso.org/upf_files/Nd.pbe-spdn-rrkjus_psl.1.0.0.UPF",
}
MASSES = {
    "O": 15.999, "Ca": 40.078, "Sr": 87.620, "Y": 88.906, "Ni": 58.693,
    "Cu": 63.546, "La": 138.905, "Pr": 140.908, "Nd": 144.242,
}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-4] Installing micromamba + QE 7.6...", flush=True)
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
    npool = 2 if n_cpu >= 2 else 1
    print(f"[p3-4] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def build_nickelate(re_el: str, a: float, c: float) -> list[tuple[str, float, float, float]]:
    return [
        ("O",     0.0,     0.0,     0.0),
        ("Ni1",   0.0,     0.0,     +0.096 * c),
        ("Ni2",   0.0,     0.0,     -0.096 * c),
        ("O",     0.0,     0.0,     +0.205 * c),
        ("O",     0.0,     0.0,     -0.205 * c),
        ("O",     0.5 * a, 0.0,     +0.096 * c),
        ("O",     0.0,     0.5 * a, +0.096 * c),
        ("O",     0.5 * a, 0.0,     -0.096 * c),
        ("O",     0.0,     0.5 * a, -0.096 * c),
        (re_el,   0.5 * a, 0.5 * a, 0.0),
        (re_el,   0.5 * a, 0.5 * a, +0.181 * c),
        (re_el,   0.5 * a, 0.5 * a, -0.181 * c),
    ]


def build_sqrt2_cuprate(a_el: str, a: float, c: float) -> tuple[float, list[tuple[str, float, float, float]]]:
    """Exact 8-atom sqrt(2)xsqrt(2) P4/mmm (ibrav=6) checkerboard AFM cell for infinite-layer ACuO2."""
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


def run_pbeu_pair(
    name: str, family: str, ibrav: int, a_cell: float, a_sub: float, c: float,
    atoms: list[tuple[str, float, float, float]], mag_el: str, u_ev: float, kgrid: str,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species_labels = []
    for sym, *_ in atoms:
        if sym not in species_labels:
            species_labels.append(sym)
    m1_idx = species_labels.index(f"{mag_el}1") + 1
    m2_idx = species_labels.index(f"{mag_el}2") + 1

    def base_el(lbl: str) -> str:
        return re.sub(r"\d+$", "", lbl)

    sp_block = "\n".join(f"  {s:<4s} {MASSES[base_el(s)]:8.3f} {upf_map[base_el(s)]}" for s in species_labels)
    final_pos = "\n".join(f"  {s:<4s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, x, y, z in atoms)
    hubbard_block = f"HUBBARD {{atomic}}\n  U {mag_el}1-3d {u_ev:.2f}\n  U {mag_el}2-3d {u_ev:.2f}\n"

    def run_spin(tag: str, s1: float, s2: float) -> tuple[float, float, float, str]:
        scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_{tag}', outdir = './tmp_{tag}', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = {ibrav}, A = {a_cell:.5f}, C = {c:.5f}, nat = {len(atoms)}, ntyp = {len(species_labels)},
  ecutwfc = 30.0, ecutrho = 240.0, occupations = 'smearing', smearing = 'mv', degauss = 0.03,
  nspin = 2, starting_magnetization({m1_idx}) = {s1:.2f}, starting_magnetization({m2_idx}) = {s2:.2f}
/
&ELECTRONS
  conv_thr = 1.0d-5, mixing_mode = 'local-TF', mixing_beta = 0.35, mixing_ndim = 10, electron_maxstep = 120
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS angstrom
{final_pos}
K_POINTS automatic
  {kgrid}
{hubbard_block}
"""
        (work / f"scf_{tag}.in").write_text(scf_in)
        r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", f"scf_{tag}.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
        e_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)
        e_ev = float(e_m[-1]) * 13.605693122994 if e_m else float("nan")
        tot_m = re.findall(r"total magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        return e_ev, (float(abs_m[-1]) / 2.0 if abs_m else 0.0), (float(tot_m[-1]) if tot_m else 0.0), r.stdout

    e_afm, mag_afm, tot_afm, out_afm = run_spin("afm", +0.5, -0.5)
    e_fm, mag_fm, tot_fm, _ = run_spin("fm", +0.5, +0.5)
    de_mev = (e_fm - e_afm) * 1000.0
    j_mev = de_mev / 2.0

    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", out_afm)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}_afm', outdir='./tmp_afm', fildos='{name}.dos', DeltaE=0.02\n/\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    n_ef_cell = 0.0
    if (work / f"{name}.dos").exists():
        best_de = 1e9
        for ln in (work / f"{name}.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                n_ef_cell = 0.5 * (float(ps[1]) + float(ps[2]))

    subprocess.run(["rm", "-rf", str(work / "tmp_afm"), str(work / "tmp_fm")], check=False)
    rec = {
        "formula": name,
        "family": family,
        "status": "ok",
        "a_sub_a": a_sub,
        "c_a": c,
        "mag_per_m_afm_ub": round(mag_afm, 3),
        "tot_mag_afm_ub": round(tot_afm, 3),
        "delta_e_fm_minus_afm_mev": round(de_mev, 2),
        "j_est_mev": round(j_mev, 2),
        "n_ef_cell_per_spin": round(n_ef_cell, 4),
        "elapsed_s": round(time.time() - t1, 1),
    }
    lbl = "J_perp" if family == "nickelate" else "J_par "
    print(
        f"[p3-4] {name:18s} | a={a_sub:.3f}, c={c:.2f} | |m|={rec['mag_per_m_afm_ub']:.2f} uB (tot={rec['tot_mag_afm_ub']:+.2f}) | "
        f"{lbl}={rec['j_est_mev']:+7.2f} meV | N(EF)={rec['n_ef_cell_per_spin']:.2f} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_4_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    results = []
    # 1. Bilayer Nickelates: extreme compressive strain + rare-earth chemical pressure
    ni_specs = [
        ("La3Ni2O7_LAO",  "La", 3.790, 20.45),
        ("La3Ni2O7_YAO",  "La", 3.710, 20.65),
        ("La3Ni2O7_LuAO", "La", 3.680, 20.75),
        ("Pr3Ni2O7_SLAO", "Pr", 3.756, 20.25),
        ("Pr3Ni2O7_YAO",  "Pr", 3.710, 20.40),
        ("Nd3Ni2O7_YAO",  "Nd", 3.710, 20.25),
        ("Y3Ni2O7_YAO",   "Y",  3.710, 19.80),
    ]
    for name, re_el, a, c in ni_specs:
        try:
            results.append(
                run_pbeu_pair(name, "nickelate", 7, a, a, c, build_nickelate(re_el, a, c), "Ni", 4.0, "2 2 1 1 1 0", pseudo_dir, upf_map, mpi, npool, env)
            )
        except Exception as exc:
            print(f"[p3-4] {name} ERR: {exc}", flush=True)
            results.append({"formula": name, "family": "nickelate", "status": f"err:{exc}"})

    # 2. Infinite-Layer Cuprates: true sqrt(2)xsqrt(2) checkerboard AFM IN-PLANE J_parallel!
    cu_specs = [
        ("CaCuO2_bulk", "Ca", 3.855, 3.18),
        ("CaCuO2_SLAO", "Ca", 3.756, 3.25),
        ("CaCuO2_YAO",  "Ca", 3.710, 3.30),
        ("SrCuO2_bulk", "Sr", 3.926, 3.43),
        ("SrCuO2_SLAO", "Sr", 3.756, 3.55),
    ]
    for name, a_el, a, c in cu_specs:
        try:
            a_sc, atoms = build_sqrt2_cuprate(a_el, a, c)
            results.append(
                run_pbeu_pair(name, "cuprate", 6, a_sc, a, c, atoms, "Cu", 7.0, "3 3 3 0 0 0", pseudo_dir, upf_map, mpi, npool, env)
            )
        except Exception as exc:
            print(f"[p3-4] {name} ERR: {exc}", flush=True)
            results.append({"formula": name, "family": "cuprate", "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase3_stage4_frontier_b.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_frontier_b_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage4_frontier_b.json", arcname="phase3_stage4_frontier_b.json")
    print(f"[p3-4] ALL 12 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
