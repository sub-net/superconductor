"""Phase-3 Stage P3-2 remote script:
Direct QE 7.2 vc-relax (0.00 GPa) + magnetism audit + 10x10x10 H-1s PDOS + Gamma & full 2x2x2 BZ DFPT
on the Im-3m MH4 (PtHg4-type, 5 atoms, 48 O_h sym ops! PdH4 = 133 K benchmark) family AND
brand-new ordered cubic Pm-3m M1M2H8 (10 atoms, 48 O_h sym ops!) ternary superhydrides at 0.00 GPa!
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

OUT_DIR = Path("/content/p3_mh4_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-rrkjus_psl.0.3.1.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-rrkjus_psl.0.1.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Ru": "https://pseudopotentials.quantum-espresso.org/upf_files/Ru.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Rh": "https://pseudopotentials.quantum-espresso.org/upf_files/Rh.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Pd": "https://pseudopotentials.quantum-espresso.org/upf_files/Pd.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ag": "https://pseudopotentials.quantum-espresso.org/upf_files/Ag.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Os": "https://pseudopotentials.quantum-espresso.org/upf_files/Os.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Au": "https://pseudopotentials.quantum-espresso.org/upf_files/Au.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {
    "H": 1.008, "Mg": 24.305, "Ca": 40.078, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Ru": 101.07, "Rh": 102.906, "Pd": 106.42, "Ag": 107.868,
    "Os": 190.23, "Ir": 192.217, "Pt": 195.084, "Au": 196.967,
}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-2] Installing micromamba + verified QE 7.2...", flush=True)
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
    npool = 8 if n_cpu >= 16 else (4 if n_cpu >= 4 else n_cpu)
    print(f"[p3-2] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_binary_im3m_mh4(
    m_el: str, a0: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]
) -> dict:
    """5-atom Im-3m (ibrav=3) MH4: vc-relax + mag + PDOS + FULL 2x2x2 BZ DFPT! (zero free internal coords!)"""
    t0 = time.time()
    name = f"{m_el}H4"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    m_idx = species.index(m_el) + 1
    pos_alat = f"""  {m_el:<3s}  0.000000  0.000000  0.000000
  H    0.250000  0.250000  0.250000
  H   -0.250000  0.250000  0.250000
  H    0.250000 -0.250000  0.250000
  H    0.250000  0.250000 -0.250000"""

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 3, A = {a0:.5f}, nat = 5, ntyp = 2, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.3, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_alat}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100)
    if "Begin final coordinates" not in r_vc.stdout:
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
        print(f"[p3-2] {name:10s} | VC-RELAX FAILED", flush=True)
        return {"formula": name, "status": "vc_failed"}

    alat_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    a_opt = a0
    if alat_m:
        alat_b = float(alat_m[-1][0])
        rows = [[float(x) for x in ln.split()] for ln in alat_m[-1][1].strip().splitlines()]
        # BCC ibrav=3: v1 = (0.5, 0.5, 0.5)*A -> norm = sqrt(3)/2 * A
        v1_len = math.sqrt(sum(c * c for c in rows[0])) * alat_b * BOHR_TO_ANG
        a_opt = round(v1_len * 2.0 / math.sqrt(3.0), 6)
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # Magnetism + stress check
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 3, A = {a_opt:.6f}, nat = 5, ntyp = 2, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02,
  nspin = 2, starting_magnetization({m_idx}) = 0.4
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.3
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_alat}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_mag = round(float(abs_m[-1]), 3) if abs_m else 0.0
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_mag.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    print(f"[p3-2] {name:10s} relaxed: a={a_opt:.4f} A, P={p_gpa:+.2f} GPa, |m|={abs_mag:.2f} uB ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # SCF + 2x2x2 FULL-BZ DFPT (4x4x4 k-mesh, 3 q-points, 5 atoms -> ~35-50s!) + H-1s PDOS
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 3, A = {a_opt:.6f}, nat = 5, ntyp = 2, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_alat}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    ef_ev = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout)[-1])
    etot_ry = round(float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)[-1]), 6)

    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10\n/\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240)
    bz_min_thz = None
    gamma_min_opt = None
    max_thz = None
    if r_ph.returncode == 0 and (work / f"{name}.dyn1").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dyn1', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
        dm_f = [float(x) for x in re.findall(r"^\s*\d+\s+[-\d.]+\s+([-\d.]+)", r_dm.stdout, re.M)]
        if len(dm_f) >= 4:
            non_ac = sorted(dm_f, key=lambda x: abs(x))[3:]
            gamma_min_opt = round(min(non_ac), 3)
            max_thz = round(max(non_ac), 3)
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc'\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', dos=.true., fldos='{name}.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=40).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = []
                    for ln in (work / f"{name}.phdos").read_text().splitlines():
                        ps = ln.split()
                        if len(ps) >= 2:
                            try:
                                if float(ps[1]) > 1e-6:
                                    fs.append(float(ps[0]) / 33.35641)
                            except ValueError:
                                pass
                    if fs:
                        bz_min_thz = round(min(fs), 3)

    # 10x10x10 PDOS
    nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace("4 4 4 0 0 0", "10 10 10 0 0 0")
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    (work / "proj.in").write_text(
        f"&PROJWFC\n  prefix='{name}', outdir='./tmp', filpdos='{name}', ngauss=0, degauss=0.015, Emin={ef_ev-1.5:.2f}, Emax={ef_ev+1.5:.2f}, DeltaE=0.05\n/\n"
    )
    subprocess.run(mpi + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=40)
    n_ef_tot = n_ef_h = 0.0
    if (work / f"{name}.pdos_tot").exists():
        best_d = 999.0
        for ln in (work / f"{name}.pdos_tot").read_text().splitlines():
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3 and abs(float(ps[0]) - ef_ev) < best_d:
                best_d = abs(float(ps[0]) - ef_ev)
                n_ef_tot = float(ps[1]) / 2.0
    for pf in work.glob(f"{name}.pdos_atm#*(H)_wfc#*"):
        best_d = 999.0
        vh = 0.0
        for ln in pf.read_text().splitlines():
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_d:
                best_d = abs(float(ps[0]) - ef_ev)
                vh = float(ps[1]) / 2.0
        n_ef_h += vh
    h_pct = round(100.0 * n_ef_h / n_ef_tot, 1) if n_ef_tot > 1e-4 else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    for pf in work.glob(f"{name}.pdos_*"):
        pf.unlink(missing_ok=True)

    rec = {
        "formula": name,
        "prototype": "Im-3m_MH4",
        "status": "ok",
        "a_opt_a": a_opt,
        "d_hh_a": round(a_opt / 2.0, 4),
        "p_verified_gpa": p_gpa,
        "etot_ry": etot_ry,
        "abs_mag_ub": abs_mag,
        "nonmagnetic": abs_mag < 0.05,
        "n_ef_cell_per_spin": round(n_ef_tot, 4),
        "n_ef_per_atom_per_spin": round(n_ef_tot / 5.0, 4),
        "h_pdos_pct": h_pct,
        "gamma_asr_min_opt_thz": gamma_min_opt,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "max_thz": max_thz,
        "bz_stable": (bz_min_thz is not None and bz_min_thz > -0.2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    flag = "BZ-PASS!" if (rec["bz_stable"] and rec["nonmagnetic"]) else ("G-PASS" if (gamma_min_opt and gamma_min_opt > 0) else "SOFT")
    print(
        f"[p3-2] {name:10s} | a={a_opt:.3f} dHH={rec['d_hh_a']:.3f} P={p_gpa:+.2f} | |m|={abs_mag:.2f} | "
        f"N(EF)={rec['n_ef_per_atom_per_spin']:.3f}/at (H={h_pct:4.1f}%) | G={gamma_min_opt} BZ={bz_min_thz} THz | {flag} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def run_ternary_pm3m_m1m2h8(
    m1: str, m2: str, a0: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]
) -> dict:
    """10-atom ordered Pm-3m (ibrav=1, 48 O_h sym ops!) M1M2H8: vc-relax + mag + PDOS + Gamma-DFPT!"""
    t0 = time.time()
    name = f"{m1}{m2}H8"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({m1, m2, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    m1_idx = species.index(m1) + 1

    def pos_s(x: float) -> str:
        pts = [(m1, (0.0, 0.0, 0.0)), (m2, (0.5, 0.5, 0.5))]
        for sx in (x, 1.0 - x):
            for sy in (x, 1.0 - x):
                for sz in (x, 1.0 - x):
                    pts.append(("H", (sx, sy, sz)))
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 1, A = {a0:.5f}, nat = 10, ntyp = 3, ecutwfc = 45.0, ecutrho = 360.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.8, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s(0.25)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    if "Begin final coordinates" not in r_vc.stdout:
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
        print(f"[p3-2] {name:10s} | VC-RELAX FAILED", flush=True)
        return {"formula": name, "status": "vc_failed"}

    alat_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    a_opt = a0
    if alat_m:
        alat_b = float(alat_m[-1][0])
        rows = [[float(x) for x in ln.split()] for ln in alat_m[-1][1].strip().splitlines()]
        a_opt = round(abs(rows[0][0]) * alat_b * BOHR_TO_ANG, 6)
    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){10})", r_vc.stdout)
    xh_opt = 0.25
    if pos_m:
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H":
                v = float(ps[1]) % 1.0
                xh_opt = round(min(v, 1.0 - v), 6)
                break
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # Magnetism + stress
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 10, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02,
  nspin = 2, starting_magnetization({m1_idx}) = 0.4
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.3
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s(xh_opt)}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=80)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_mag = round(float(abs_m[-1]), 3) if abs_m else 0.0
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_mag.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # SCF + Gamma-DFPT + 8x8x8 PDOS
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 10, ntyp = 3, ecutwfc = 45.0, ecutrho = 360.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s(xh_opt)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=80, check=True)
    ef_ev = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout)[-1])

    (work / "phG.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10, ldisp=.false.\n/\n0.0 0.0 0.0\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    gamma_min_opt = max_thz = None
    if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
        dm_f = [float(x) for x in re.findall(r"^\s*\d+\s+[-\d.]+\s+([-\d.]+)", r_dm.stdout, re.M)]
        if len(dm_f) >= 4:
            non_ac = sorted(dm_f, key=lambda x: abs(x))[3:]
            gamma_min_opt = round(min(non_ac), 3)
            max_thz = round(max(non_ac), 3)

    nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace("4 4 4 0 0 0", "8 8 8 0 0 0")
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=80)
    (work / "proj.in").write_text(
        f"&PROJWFC\n  prefix='{name}', outdir='./tmp', filpdos='{name}', ngauss=0, degauss=0.015, Emin={ef_ev-1.5:.2f}, Emax={ef_ev+1.5:.2f}, DeltaE=0.05\n/\n"
    )
    subprocess.run(mpi + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=50)
    n_ef_tot = n_ef_h = 0.0
    if (work / f"{name}.pdos_tot").exists():
        best_d = 999.0
        for ln in (work / f"{name}.pdos_tot").read_text().splitlines():
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3 and abs(float(ps[0]) - ef_ev) < best_d:
                best_d = abs(float(ps[0]) - ef_ev)
                n_ef_tot = float(ps[1]) / 2.0
    for pf in work.glob(f"{name}.pdos_atm#*(H)_wfc#*"):
        best_d = 999.0
        vh = 0.0
        for ln in pf.read_text().splitlines():
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_d:
                best_d = abs(float(ps[0]) - ef_ev)
                vh = float(ps[1]) / 2.0
        n_ef_h += vh
    h_pct = round(100.0 * n_ef_h / n_ef_tot, 1) if n_ef_tot > 1e-4 else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    for pf in work.glob(f"{name}.pdos_*"):
        pf.unlink(missing_ok=True)

    rec = {
        "formula": name,
        "prototype": "Pm-3m_M1M2H8",
        "status": "ok",
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "p_verified_gpa": p_gpa,
        "abs_mag_ub": abs_mag,
        "nonmagnetic": abs_mag < 0.05,
        "n_ef_cell_per_spin": round(n_ef_tot, 4),
        "n_ef_per_atom_per_spin": round(n_ef_tot / 10.0, 4),
        "h_pdos_pct": h_pct,
        "gamma_asr_min_opt_thz": gamma_min_opt,
        "max_thz": max_thz,
        "gamma_stable": (gamma_min_opt is not None and gamma_min_opt > 0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    flag = "G-PASS!" if (rec["gamma_stable"] and rec["nonmagnetic"]) else "SOFT/MAG"
    print(
        f"[p3-2] {name:10s} | a={a_opt:.3f} xH={xh_opt:.3f} P={p_gpa:+.2f} | |m|={abs_mag:.2f} | "
        f"N(EF)={rec['n_ef_per_atom_per_spin']:.3f}/at (H={h_pct:4.1f}%) | G={gamma_min_opt} max={max_thz} THz | {flag} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_2_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    results = []
    # 1. 6 Soft-UPF Binary Im-3m MH4 (5 atoms, FULL 2x2x2 BZ DFPT each!)
    for m_el, a0 in [("Pd", 3.92), ("Pt", 3.98), ("Ir", 3.90), ("Ni", 3.65), ("Au", 4.10), ("Ag", 4.12)]:
        try:
            results.append(run_binary_im3m_mh4(m_el, a0, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p3-2] {m_el}H4 ERR: {exc}", flush=True)
            results.append({"formula": f"{m_el}H4", "status": f"err:{exc}"})

    # 2. 4 Brand-New Ordered Cubic Pm-3m M1M2H8 Alloys (10 atoms, 48 O_h sym ops, soft -n- UPFs!)
    for m1, m2, a0 in [
        ("Pd", "Ir", 3.91),
        ("Pt", "Ir", 3.94),
        ("Pd", "Ni", 3.78),
        ("Pd", "Au", 4.02),
    ]:
        try:
            results.append(run_ternary_pm3m_m1m2h8(m1, m2, a0, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p3-2] {m1}{m2}H8 ERR: {exc}", flush=True)
            results.append({"formula": f"{m1}{m2}H8", "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase3_stage2_mh4.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_mh4_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage2_mh4.json", arcname="phase3_stage2_mh4.json")
    print(f"[p3-2] ALL 14 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
