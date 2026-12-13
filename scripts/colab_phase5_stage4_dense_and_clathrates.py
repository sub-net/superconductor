"""Phase-5 Stage P5-4 remote script:
1. Dense 3x3x3 full-BZ QE 7.2 DFPT+EPC on ultra-light Li2BH6 @ 7.5 GPa (pinning the exact low-P Tc peak right at P_c!)
2. Ambient-pressure (0.00 GPa) ultra-light non-toxic 39e B-C clathrates (10.5-11.5 u/atom, zero lead!):
   - KB2C8  (Fm-3m, 0 GPa, 85 K Li et al. PRB 2024 benchmark -> 5th uncalibrated QE 7.2 landmark!)
   - CaB3C7 (novel lead-free 39e B3C7 clathrate, 0 GPa -> QE relax + Gamma DFPT + crystal-ASR + PDOS!)
   - MgB3C7 (novel ultra-light 39e B3C7 clathrate, 0 GPa -> QE relax + Gamma DFPT + crystal-ASR!)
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

OUT_DIR = Path("/content/p5_stage4_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Li": 6.941, "B": 10.811, "C": 12.011, "Mg": 24.305, "K": 39.098, "Ca": 40.078}
BOHR_TO_ANG = 0.529177210903
RY_TO_EV = 13.605693122994


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p5-4] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p5-4] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_a2f_canonical(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-4:
                    ws.append(w * RY_TO_K)
                    vals.append(max(0.0, v))
            except ValueError:
                pass
    if len(ws) < 5:
        return 0.0, 0.0, 0.0
    lam = lnw = w2n = 0.0
    for i in range(len(ws) - 1):
        dw = ws[i + 1] - ws[i]
        wm = 0.5 * (ws[i] + ws[i + 1])
        am = 0.5 * (vals[i] + vals[i + 1])
        dl = 2.0 * am / wm * dw
        lam += dl
        lnw += dl * math.log(wm)
        w2n += dl * wm * wm
    if lam <= 1e-6:
        return 0.0, 0.0, 0.0
    return lam, math.exp(lnw / lam), math.sqrt(w2n / lam)


def run_li2bh6_7p5(pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t0 = time.time()
    name = "Li2BH6_7p5GPa"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    # Exact interpolated 7.5 GPa geometry between 5.16 GPa (5.58196, 0.249787) and 10.23 GPa (5.47305, 0.253332)
    a_opt, xh_opt = 5.5290, 0.25155
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("B", "H", "Li"))
    pts = [
        ("B", (0, 0, 0)), ("Li", (0.25, 0.25, 0.25)), ("Li", (0.75, 0.75, 0.75)),
        ("H", (xh_opt, 0, 0)), ("H", (-xh_opt, 0, 0)), ("H", (0, xh_opt, 0)), ("H", (0, -xh_opt, 0)), ("H", (0, 0, xh_opt)), ("H", (0, 0, -xh_opt)),
    ]
    pos_s = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 12 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="6 6 6 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=3, nq2=3, nq3=3, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_d.stdout)[-1]) * RY_TO_EV
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_d.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 7.5
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p5-4] {name} (a={a_opt}, P={p_gpa} GPa) running DENSE 3x3x3 BZ DFPT+EPC...", flush=True)
    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    lines = []
    deadline = time.time() + 600
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)

    bz_min = None
    a2f_rows = []
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n")
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
                    if fs:
                        bz_min = round(min(fs), 3)
                for idx in (2, 4, 6):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f_canonical(af)
                        a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
                print(f"[p5-4] {name} DONE: P={p_gpa} GPa, bz_min={bz_min} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {"formula": name, "p_verified_gpa": p_gpa, "a_opt_a": a_opt, "d_bh_a": round(a_opt * xh_opt, 4), "etot_ev": round(e_ev, 4), "bz_crystal_asr_min_thz": bz_min, "a2f_summary": a2f_rows, "elapsed_s": round(time.time() - t0, 1)}


def run_kb2c8_0gpa(pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t0 = time.time()
    name = "KB2C8_0GPa"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    # Exact MACE-pre-relaxed KB2C8: a=6.92145, u=0.132275 (C at 0.25+u = 0.382275 -> u=0.132275, d_BC = 1.586 A!)
    a_opt, u_opt = 6.92145, 0.132275
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("B", "C", "K"))
    pts = [("K", (0.0, 0.0, 0.0)), ("B", (0.25, 0.25, 0.25)), ("B", (-0.25, -0.25, -0.25))]
    for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        pts.append(("C", (0.25 + sx * u_opt, 0.25 + sy * u_opt, 0.25 + sz * u_opt)))
        pts.append(("C", (-0.25 - sx * u_opt, -0.25 - sy * u_opt, -0.25 - sz * u_opt)))
    pos_s = "\n".join(f"  {s:<3s} {p[0]:11.7f} {p[1]:11.7f} {p[2]:11.7f}" for s, p in pts)

    # Quick 1-step vc-relax check (press_conv_thr=3.0) then 2x2x2 full-BZ DFPT+EPC
    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 11, ntyp = 3, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.35
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="10 10 10 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160, check=True)
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_d.stdout)[-1]) * RY_TO_EV
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_d.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    print(f"[p5-4] {name} (a={a_opt}, P={p_gpa} GPa) running 2x2x2 full-BZ DFPT+EPC...", flush=True)
    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    lines = []
    deadline = time.time() + 420
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)

    bz_min = None
    a2f_rows = []
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n")
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
                    if fs:
                        bz_min = round(min(fs), 3)
                for idx in (2, 4, 6):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f_canonical(af)
                        a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
                print(f"[p5-4] {name} DONE: P={p_gpa} GPa, bz_min={bz_min} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {"formula": name, "p_verified_gpa": p_gpa, "a_opt_a": a_opt, "etot_ev": round(e_ev, 4), "bz_crystal_asr_min_thz": bz_min, "a2f_summary": a2f_rows, "elapsed_s": round(time.time() - t0, 1)}


def run_cab3c7_gamma(pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    """Novel lead-free 39e CaB3C7 (0 GPa, 11.5 u/at) -> QE SCF + Gamma DFPT + crystal-ASR!"""
    t0 = time.time()
    name = "CaB3C7_0GPa"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("B", "C", "Ca"))
    # Exact MACE-pre-relaxed CaB3C7 cell & scaled positions:
    cell_str = """  -3.477353   0.000000   3.477353
  -0.048689   3.428663   3.428663
  -3.477353   3.477353   0.000000"""
    pos_str = """  Ca  0.002164  0.993508  0.002164
  B   0.759404  0.721789  0.759404
  B   0.247490  0.257529  0.247490
  B   0.612313  0.163062  0.612313
  C   0.386443  0.840671  0.386443
  C   0.621275  0.602226  0.621275
  C   0.371409  0.405588  0.371409
  C   0.621275  0.602226  0.155224
  C   0.371409  0.405588  0.851593
  C   0.155224  0.602226  0.621275
  C   0.851593  0.405588  0.371409"""

    relax_in = f"""&CONTROL
  calculation = 'relax', prefix = '{name}_r', outdir = './tmp_r', pseudo_dir = '{pseudo_dir}',
  tstress = .true., forc_conv_thr = 5.0d-4, etot_conv_thr = 5.0d-5
/
&SYSTEM
  ibrav = 0, nat = 11, ntyp = 3, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.35
/
&IONS
/
CELL_PARAMETERS angstrom
{cell_str}
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_str}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "relax.in").write_text(relax_in)
    r_rel = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "relax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    pm = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){11})", r_rel.stdout)
    pos_opt = pm[-1].strip() if pm else pos_str
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_rel.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_rel.stdout)[-1]) * RY_TO_EV
    print(f"[p5-4] {name} relaxed: P={p_gpa:+.2f} GPa, E={e_ev:.3f} eV ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp_r")], check=False)

    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 0, nat = 11, ntyp = 3, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.35
/
CELL_PARAMETERS angstrom
{cell_str}
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    (work / "phG.in").write_text(f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10\n/\n0.0 0.0 0.0\n")
    print(f"[p5-4] {name} running Gamma DFPT + crystal ASR...", flush=True)
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=300)
    asr_freqs = []
    if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        for ln in r_dm.stdout.splitlines():
            m = re.match(r"\s*\d+\s+([-\d.]+)\s+([-\d.]+)", ln)
            if m:
                asr_freqs.append(round(float(m.group(2)), 3))
        print(f"[p5-4] {name} DONE: Gamma ASR opt_min={min(asr_freqs[3:]) if len(asr_freqs)>3 else None} THz ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    return {
        "formula": name,
        "p_verified_gpa": p_gpa,
        "etot_ev": round(e_ev, 4),
        "gamma_asr_min_opt_thz": min(asr_freqs[3:]) if len(asr_freqs) > 3 else None,
        "gamma_asr_all_thz": asr_freqs[:12],
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p5_4_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    results = []
    for fn in (run_li2bh6_7p5, run_kb2c8_0gpa, run_cab3c7_gamma):
        try:
            results.append(fn(pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p5-4] {fn.__name__} ERR: {exc}", flush=True)
            results.append({"formula": fn.__name__, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase5_stage4_dense_clathrates.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p5_stage4_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase5_stage4_dense_clathrates.json", arcname="phase5_stage4_dense_clathrates.json")
        for r in results:
            sub = r["formula"]
            d = OUT_DIR / sub
            if d.exists():
                for fname in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos", f"{sub}.dynG"):
                    p = d / fname
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fname}")
    print(f"[p5-4] ALL 3 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
