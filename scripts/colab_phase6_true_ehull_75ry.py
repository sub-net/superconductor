"""Phase-6 Stage P6-1 remote script (CPU_HIGHMEM, 75 Ry / 600 Ry converged cutoff!):
Computes exact 75 Ry QE 7.2 energies for ALL real competing binaries & ternaries + pure elements:
- Elements: Li_bcc, Mg_hcp, alpha_B12, C_graphite, C_diamond, H2_mol
- Real competing phases: LiBC (P63/mmc), B4C (B12C3 R-3m), LiB (1D B-chain P63/mmc), LiH (Fm-3m),
  LiBH4 (P63mc, relaxed), MgB2 (P6/mmm)
- Phase 4-5 candidates at the EXACT SAME 75 Ry cutoff: LiB2C2 (=Li0.5BC), LiB2, MgLiB4 (=Mg0.5Li0.5B2), Li2BH6_0GPa
Outputs exact eV/atom for every phase so our local LP solver (src/sc_discover/hull.py) computes TRUE multi-phase E_hull!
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

OUT_DIR = Path("/content/p6_stage1_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Li": 6.941, "B": 10.811, "C": 12.011, "Mg": 24.305}
RY_TO_EV = 13.605693122994
ECUT = 75.0
ERHO = 600.0


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p6-1] Installing micromamba + verified QE 7.2...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
            "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
            "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
        ]
    )


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 16 if avail >= 20 else min(avail, 8)
    npool = 4 if n_cpu >= 8 else (2 if n_cpu >= 2 else 1)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_pw(name: str, inp: str, nat: int, comp: dict[str, int], mpi: list[str], npool: int, env: dict[str, str], timeout_s: int = 240) -> dict:
    t0 = time.time()
    d = OUT_DIR / name
    d.mkdir(exist_ok=True)
    (d / "pw.in").write_text(inp)
    cmd = mpi + (["pw.x", "-npool", str(npool), "-in", "pw.in"] if npool > 1 else ["pw.x", "-in", "pw.in"])
    r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout_s, check=True)
    es = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)
    e_ev = float(es[-1]) * RY_TO_EV
    e_at = e_ev / nat
    subprocess.run(["rm", "-rf", str(d / "tmp")], check=False)
    print(f"[p6-1] {name:14s} (75 Ry, {nat:2d} at): E/at = {e_at:11.5f} eV ({round(time.time()-t0,1)}s)", flush=True)
    return {"name": name, "nat": nat, "comp": comp, "etot_ev": round(e_ev, 5), "e_per_atom_ev": round(e_at, 6)}


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p6_1_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    def g6h(x: float, z: float):
        return [
            (x % 1, x % 1, z % 1), (x % 1, z % 1, x % 1), (z % 1, x % 1, x % 1),
            ((-x) % 1, (-x) % 1, (-z) % 1), ((-x) % 1, (-z) % 1, (-x) % 1), ((-z) % 1, (-x) % 1, (-x) % 1),
        ]

    phases = []

    # --- 1. Pure Elements (75 Ry / 600 Ry) ---
    phases.append(run_pw("Li_bcc", f"""&CONTROL\n calculation='scf', prefix='li', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=3, A=3.44, nat=1, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n Li 0.0 0.0 0.0\nK_POINTS automatic\n 12 12 12 0 0 0\n""", 1, {"Li": 1}, mpi, npool, env))
    phases.append(run_pw("Mg_hcp", f"""&CONTROL\n calculation='scf', prefix='mg', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=3.19, C=5.18, nat=2, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n Mg 24.305 {upf['Mg']}\nATOMIC_POSITIONS crystal\n Mg 0.3333333333 0.6666666667 0.25\n Mg 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 10 10 8 0 0 0\n""", 2, {"Mg": 2}, mpi, npool, env))
    b12_pos = "\n".join(f"  B {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for p in (g6h(0.0104, -0.3427) + g6h(0.2206, -0.3677)))
    phases.append(run_pw("alpha_B12", f"""&CONTROL\n calculation='scf', prefix='b12', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=5, A=5.057, cosAB=0.52903, nat=12, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\nATOMIC_POSITIONS crystal\n{b12_pos}\nK_POINTS automatic\n 4 4 4 0 0 0\n""", 12, {"B": 12}, mpi, 1, env))
    phases.append(run_pw("C_graphite", f"""&CONTROL\n calculation='scf', prefix='cg', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=2.462, C=6.710, nat=4, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.01 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n C 12.011 {upf['C']}\nATOMIC_POSITIONS crystal\n C 0.0 0.0 0.25\n C 0.0 0.0 0.75\n C 0.3333333333 0.6666666667 0.25\n C 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 12 12 4 0 0 0\n""", 4, {"C": 4}, mpi, npool, env))
    phases.append(run_pw("C_diamond", f"""&CONTROL\n calculation='scf', prefix='cd', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A=3.567, nat=2, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n C 12.011 {upf['C']}\nATOMIC_POSITIONS crystal\n C 0.0 0.0 0.0\n C 0.25 0.25 0.25\nK_POINTS automatic\n 10 10 10 0 0 0\n""", 2, {"C": 2}, mpi, npool, env))
    phases.append(run_pw("H2_mol", f"""&CONTROL\n calculation='scf', prefix='h2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=1, A=10.0, nat=2, ntyp=1, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n H 1.008 {upf['H']}\nATOMIC_POSITIONS angstrom\n H 0.0 0.0 0.0\n H 0.0 0.0 0.750\nK_POINTS gamma\n""", 2, {"H": 2}, mpi, 1, env))

    # --- 2. Real Competing Binaries & Ternaries (75 Ry / 600 Ry) ---
    # LiBC (P63/mmc, real ground state!)
    phases.append(run_pw("LiBC", f"""&CONTROL\n calculation='relax', prefix='libc', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=5.0d-4 /\n&SYSTEM\n ibrav=4, A=2.752, C=7.058, nat=6, ntyp=3, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.01 /\n&ELECTRONS\n conv_thr=1.0d-9 /\n&IONS\n/\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n C 12.011 {upf['C']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n Li 0.0 0.0 0.0\n Li 0.0 0.0 0.5\n B 0.3333333333 0.6666666667 0.25\n C 0.6666666667 0.3333333333 0.25\n C 0.3333333333 0.6666666667 0.75\n B 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 10 10 4 0 0 0\n""", 6, {"Li": 2, "B": 2, "C": 2}, mpi, npool, env))
    # B4C (B12 + CCC chain R-3m, 15 atoms, relaxed!)
    b4c_lines = [f"  B {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for p in (g6h(0.010, -0.340) + g6h(0.220, -0.365))]
    b4c_lines += ["  C 0.382000 0.382000 0.382000", "  C 0.618000 0.618000 0.618000", "  C 0.500000 0.500000 0.500000"]
    phases.append(run_pw("B4C", f"""&CONTROL\n calculation='relax', prefix='b4c', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-3 /\n&SYSTEM\n ibrav=5, A=5.16, cosAB=0.41310, nat=15, ntyp=2, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\n&IONS\n/\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n C 12.011 {upf['C']}\nATOMIC_POSITIONS crystal\n""" + "\n".join(b4c_lines) + "\nK_POINTS automatic\n 4 4 4 0 0 0\n", 15, {"B": 12, "C": 3}, mpi, 1, env, timeout_s=300))
    # LiB (1D boron chains, P63/mmc, real ground state! vc-relax)
    phases.append(run_pw("LiB_chain", f"""&CONTROL\n calculation='vc-relax', prefix='lib', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=5.0d-4 /\n&SYSTEM\n ibrav=4, A=4.02, C=3.15, nat=4, ntyp=2, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\n&IONS\n/\n&CELL\n press=0.0, press_conv_thr=1.0, cell_dofree='ibrav' /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n B 0.0 0.0 0.0\n B 0.0 0.0 0.5\n Li 0.3333333333 0.6666666667 0.75\n Li 0.6666666667 0.3333333333 0.25\nK_POINTS automatic\n 8 8 10 0 0 0\n""", 4, {"Li": 2, "B": 2}, mpi, npool, env))
    # LiH (Fm-3m rocksalt)
    phases.append(run_pw("LiH", f"""&CONTROL\n calculation='scf', prefix='lih', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A=4.01, nat=2, ntyp=2, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n H 1.008 {upf['H']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS alat\n Li 0.0 0.0 0.0\n H 0.5 0.5 0.5\nK_POINTS automatic\n 10 10 10 0 0 0\n""", 2, {"Li": 1, "H": 1}, mpi, npool, env))
    # LiBH4 (P63mc, 12 atoms, relaxed!)
    a_l, c_l = 4.276, 6.948
    dza, dzb, dr = 1.22 / c_l, -1.22 / (3.0 * c_l), (1.22 * math.sqrt(8.0 / 9.0)) / a_l
    lbh_lines = [
        "  Li 0.33333333 0.66666667 0.00000000", "  Li 0.66666667 0.33333333 0.50000000",
        "  B  0.33333333 0.66666667 0.56000000", "  B  0.66666667 0.33333333 0.06000000",
    ]
    for bx, by, bz in ((1/3, 2/3, 0.56), (2/3, 1/3, 0.06)):
        lbh_lines.append(f"  H  {bx:10.8f} {by:10.8f} {(bz+dza)%1:10.8f}")
        for fx, fy in ((dr, 0.0), (-dr, -dr), (0.0, dr)):
            lbh_lines.append(f"  H  {(bx+fx)%1:10.8f} {(by+fy)%1:10.8f} {(bz+dzb)%1:10.8f}")
    phases.append(run_pw("LiBH4", f"""&CONTROL\n calculation='relax', prefix='lbh4', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-3 /\n&SYSTEM\n ibrav=4, A={a_l}, C={c_l}, nat=12, ntyp=3, ecutwfc={ECUT}, ecutrho={ERHO} /\n&ELECTRONS\n conv_thr=1.0d-9 /\n&IONS\n/\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n H 1.008 {upf['H']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n""" + "\n".join(lbh_lines) + "\nK_POINTS automatic\n 6 6 4 0 0 0\n", 12, {"Li": 2, "B": 2, "H": 8}, mpi, npool, env, timeout_s=300))
    # MgB2 (P6/mmm, real ground state!)
    phases.append(run_pw("MgB2", f"""&CONTROL\n calculation='scf', prefix='mgb2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=3.0830, C=3.4639, nat=3, ntyp=2, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n Mg 24.305 {upf['Mg']}\nATOMIC_POSITIONS crystal\n Mg 0.0 0.0 0.0\n B 0.3333333333 0.6666666667 0.5\n B 0.6666666667 0.3333333333 0.5\nK_POINTS automatic\n 12 12 8 0 0 0\n""", 3, {"Mg": 1, "B": 2}, mpi, npool, env))

    # --- 3. Phase 4-5 Candidates at EXACT SAME 75 Ry / 600 Ry Cutoff ---
    phases.append(run_pw("LiB2C2", f"""&CONTROL\n calculation='scf', prefix='lb2c2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=2.7121, C=6.5653, nat=5, ntyp=3, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n C 12.011 {upf['C']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n Li 0.0 0.0 0.0\n B 0.3333333333 0.6666666667 0.25\n C 0.6666666667 0.3333333333 0.25\n C 0.3333333333 0.6666666667 0.75\n B 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 12 12 4 0 0 0\n""", 5, {"Li": 1, "B": 2, "C": 2}, mpi, npool, env))
    phases.append(run_pw("LiB2", f"""&CONTROL\n calculation='scf', prefix='lib2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=2.9775, C=3.3473, nat=3, ntyp=2, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS crystal\n Li 0.0 0.0 0.0\n B 0.3333333333 0.6666666667 0.5\n B 0.6666666667 0.3333333333 0.5\nK_POINTS automatic\n 12 12 8 0 0 0\n""", 3, {"Li": 1, "B": 2}, mpi, npool, env))
    phases.append(run_pw("MgLiB4", f"""&CONTROL\n calculation='scf', prefix='mglib4', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=3.0045, C=6.7760, nat=6, ntyp=3, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n Li 6.941 {upf['Li']}\n Mg 24.305 {upf['Mg']}\nATOMIC_POSITIONS crystal\n Mg 0.0 0.0 0.0\n Li 0.0 0.0 0.5\n B 0.3333333333 0.6666666667 0.25\n B 0.6666666667 0.3333333333 0.25\n B 0.3333333333 0.6666666667 0.75\n B 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 12 12 4 0 0 0\n""", 6, {"Mg": 1, "Li": 1, "B": 4}, mpi, npool, env))
    phases.append(run_pw("Li2BH6_0GPa", f"""&CONTROL\n calculation='scf', prefix='l2bh6', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A=5.6911, nat=9, ntyp=3, ecutwfc={ECUT}, ecutrho={ERHO}, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf['B']}\n H 1.008 {upf['H']}\n Li 6.941 {upf['Li']}\nATOMIC_POSITIONS alat\n B 0.0 0.0 0.0\n Li 0.25 0.25 0.25\n Li 0.75 0.75 0.75\n H 0.2462 0.0 0.0\n H -0.2462 0.0 0.0\n H 0.0 0.2462 0.0\n H 0.0 -0.2462 0.0\n H 0.0 0.0 0.2462\n H 0.0 0.0 -0.2462\nK_POINTS automatic\n 12 12 12 0 0 0\n""", 9, {"Li": 2, "B": 1, "H": 6}, mpi, npool, env))

    out = {"ecutwfc_ry": ECUT, "ecutrho_ry": ERHO, "total_elapsed_s": round(time.time() - t0, 1), "phases": phases}
    Path("/content/phase6_stage1_75ry_ehull.json").write_text(json.dumps(out, indent=2))
    print(f"[p6-1] ALL 16 PHASES DONE @ 75 Ry in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
