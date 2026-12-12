"""Phase-2 Stage 6e remote script:
1. Pressure stabilization & full 2x2x2 BZ QE 7.2 EPC on earth-abundant Fm-3m Mg2CoH6 at 15 GPa and 25 GPa
   (pinpointing the exact industrial multi-anvil pressure where L/X zone-boundary imaginary modes vanish).
2. QE 7.2 vc-relax + 8x8x8 DOS/PDOS + Gamma-DFPT (crystal ASR) on two novel R3m (ibrav=5) Be-doped
   10-atom clathrates at 0 GPa: PbBeB2C7 (Batch-A MACE survivor) and LaBeB2C7 (exact 39-electron sweet spot).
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

OUT_DIR = Path("/content/p2_press_beclath_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-rrkjus_psl.0.3.1.UPF",
    "Be": "https://pseudopotentials.quantum-espresso.org/upf_files/Be.pbe-n-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-rrkjus_psl.1.0.0.UPF",
}
MASSES = {
    "H": 1.008, "Mg": 24.305, "Co": 58.933,
    "Be": 9.012, "B": 10.811, "C": 12.011, "Pb": 207.200, "La": 138.905,
}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-6e] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p2-6e] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


def parse_a2f(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-5 and v >= 0.0:
                    ws.append(w * RY_TO_K)
                    vals.append(v)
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


def parse_final_vcrelax_cubic(out_txt: str, a_init: float, xh_init: float) -> tuple[float, float]:
    """Extract final cubic lattice parameter A (angstrom) and H x-coord (alat) from vc-relax."""
    # Look for final CELL_PARAMETERS (alat=...) and ATOMIC_POSITIONS (alat)
    alat_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", out_txt)
    a_opt = a_init
    if alat_m:
        alat_bohr, mat_s = alat_m[-1]
        rows = [[float(x) for x in ln.split()] for ln in mat_s.strip().splitlines()]
        # For fcc ibrav=2, v1 = (-0.5, 0, 0.5)*A -> norm(v1) = A / sqrt(2)
        v1_len = math.sqrt(sum(c * c for c in rows[0])) * float(alat_bohr) * BOHR_TO_ANG
        a_opt = v1_len * math.sqrt(2.0)

    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(alat\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){9})", out_txt)
    xh_opt = xh_init
    if pos_m:
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H" and abs(float(ps[1])) > 0.1 and abs(float(ps[2])) < 1e-3:
                # rescale x_h from initial alat to new a_opt
                scale = (float(alat_m[-1][0]) * BOHR_TO_ANG / a_opt) if alat_m else 1.0
                xh_opt = abs(float(ps[1])) * scale
                break
    return round(a_opt, 6), round(xh_opt, 6)


def run_mg2coh6_pressure(press_gpa: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t0 = time.time()
    name = f"Mg2CoH6_{int(press_gpa)}GPa"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("Co", "H", "Mg"))
    a0 = 5.677 * (1.0 - 0.0022 * press_gpa)
    xh0 = 0.2454

    def pos_block(xh: float) -> str:
        coords = [
            ("Co", (0.0, 0.0, 0.0)),
            ("Mg", (0.25, 0.25, 0.25)),
            ("Mg", (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in coords)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 2, A = {a0:.6f}, nat = 9, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = {press_gpa * 10.0:.2f}, press_conv_thr = 0.3, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_block(xh0)}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    (work / "vcrelax.out").write_text(r_vc.stdout)
    a_opt, xh_opt = parse_final_vcrelax_cubic(r_vc.stdout, a0, xh0)
    d_coh = round(a_opt * xh_opt, 4)
    p_m = re.findall(r"P=\s*([-\d.]+)", r_vc.stdout)
    p_final_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else None
    print(f"[p2-6e] {name} vc-relax done: a={a_opt:.4f} A, xH={xh_opt:.5f} (d_CoH={d_coh} A), P={p_final_gpa} GPa ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # Full 2x2x2 BZ DFPT + interpolated EPC at target pressure geometry
    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 36.0, ecutrho = 288.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_block(xh_opt)}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p2-6e] {name}: Running 2x2x2 BZ DFPT + interpolated EPC...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 450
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
    (work / "ph.out").write_text(ph_out)

    bz_min_thz = None
    a2f_rows = []
    q_mins = []
    for q in (1, 2, 3):
        df = work / f"{name}.dyn{q}"
        if df.exists():
            fs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", df.read_text())]
            if fs:
                q_mins.append({"q": q, "first6_thz": [round(x, 2) for x in fs[:6]], "max_thz": round(max(fs), 2)})

    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true.,\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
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
                for idx in (2, 4, 6):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f(af)
                        a2f_rows.append({
                            "sigma_ry": round(0.005 * idx, 4),
                            "lambda": round(lam, 4),
                            "omega_log_k": round(wlog, 1),
                            "omega_2_k": round(w2, 1),
                            "tc_ad_010_k": round(allen_dynes_tc(lam, wlog, 0.10), 1),
                        })
                print(f"[p2-6e] {name} DONE: bz_min={bz_min_thz} THz, q_mins={q_mins}, a2f={a2f_rows}", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "pressure_gpa": press_gpa,
        "p_final_gpa": p_final_gpa,
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "d_coh_a": d_coh,
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "q_points": q_mins,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_be_clathrate(name: str, guest: str, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    """Exact R3m (ibrav=5) vc-relax + DOS/PDOS + Gamma-DFPT + crystal ASR for XBeB2C7."""
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({guest, "Be", "B", "C"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    a0 = 4.95
    cos0 = 0.49
    # Exact R3m Wyckoff positions: guest, Be, B1, B2, C4 on (x,x,x); two C triplets (u,v,v)
    init_coords = [
        (guest, (0.000, 0.000, 0.000)),
        ("Be",  (0.245, 0.245, 0.245)),
        ("B",   (0.755, 0.755, 0.755)),
        ("B",   (0.385, 0.385, 0.385)),
        ("C",   (0.845, 0.382, 0.382)),
        ("C",   (0.382, 0.845, 0.382)),
        ("C",   (0.382, 0.382, 0.845)),
        ("C",   (0.612, 0.612, 0.612)),
        ("C",   (0.148, 0.624, 0.624)),
        ("C",   (0.624, 0.148, 0.624)),
        ("C",   (0.624, 0.624, 0.148)),
    ]
    pos_s = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in init_coords)
    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 5, A = {a0:.6f}, cosAB = {cos0:.6f}, nat = 11, ntyp = 4, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.4, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
    (work / "vcrelax.out").write_text(r_vc.stdout)
    if "Begin final coordinates" not in r_vc.stdout:
        print(f"[p2-6e] {name} vc-relax did not converge!", flush=True)
        subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
        return {"formula": name, "status": "vc_failed", "elapsed_s": round(time.time() - t0, 1)}

    # Parse final cell and positions from vc-relax
    final_blk = r_vc.stdout.split("Begin final coordinates")[-1].split("End final coordinates")[0]
    cm = re.search(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", final_blk)
    pm = re.search(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){11})", final_blk)
    alat_b = float(cm.group(1))
    rows = [[float(x) * alat_b * BOHR_TO_ANG for x in ln.split()] for ln in cm.group(2).strip().splitlines()]
    lens = [math.sqrt(sum(c * c for c in row)) for row in rows]
    a_opt = sum(lens) / 3.0
    cos_ab = sum(rows[0][i] * rows[1][i] for i in range(3)) / (lens[0] * lens[1])
    pos_opt = pm.group(1).strip()
    print(f"[p2-6e] {name} relaxed R3m: A={a_opt:.4f} A, cosAB={cos_ab:.5f} ({round(time.time()-t0,1)}s)", flush=True)

    # SCF + 8x8x8 NSCF + DOS + PDOS
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 5, A = {a_opt:.6f}, cosAB = {cos_ab:.6f}, nat = 11, ntyp = 4, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    ef_m = re.findall(r"the Fermi energy is\s*([-\d.]+)\s*ev", r_scf.stdout)
    ef = float(ef_m[-1]) if ef_m else 0.0
    etot_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)
    etot_ry = float(etot_m[-1]) if etot_m else 0.0

    # Gamma DFPT + crystal ASR
    (work / "phG.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-11, ldisp=.false.\n/\n0.0 0.0 0.0\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
    (work / "phG.out").write_text(r_ph.stdout)

    min_opt_thz = None
    max_opt_thz = None
    if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
        (work / "dynmat.out").write_text(r_dm.stdout)
        # Parse THz modes from dynmat.out (skip 3 acoustic modes nearest 0)
        dm_freqs = [float(x) for x in re.findall(r"^\s*\d+\s+[-\d.]+\s+([-\d.]+)", r_dm.stdout, re.M)]
        if len(dm_freqs) >= 4:
            non_ac = sorted(dm_freqs, key=lambda x: abs(x))[3:]
            min_opt_thz = round(min(non_ac), 3)
            max_opt_thz = round(max(non_ac), 3)

    # NSCF + DOS for N(EF)
    nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace("6 6 6 0 0 0", "8 8 8 0 0 0")
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120)
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}', outdir='./tmp', fildos='{name}.dos', degauss=0.015, Emin={ef-2:.2f}, Emax={ef+2:.2f}, DeltaE=0.05\n/\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
    n_ef = None
    if (work / f"{name}.dos").exists():
        best_d = 999.0
        for ln in (work / f"{name}.dos").read_text().splitlines():
            if ln.strip().startswith("#") or not ln.strip():
                continue
            ps = ln.split()
            if len(ps) >= 2:
                d = abs(float(ps[0]) - ef)
                if d < best_d:
                    best_d = d
                    n_ef = round(float(ps[1]) / 2.0, 3)  # states/eV/spin

    print(f"[p2-6e] {name} DONE: A={a_opt:.4f}, cosAB={cos_ab:.5f}, N(EF)={n_ef} st/eV/sp, Gamma_min_opt={min_opt_thz} THz, max={max_opt_thz} THz ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    return {
        "formula": name,
        "status": "ok",
        "a_opt_a": round(a_opt, 5),
        "cos_ab": round(cos_ab, 5),
        "etot_ry": round(etot_ry, 6),
        "ef_ev": round(ef, 3),
        "n_ef_per_spin": n_ef,
        "gamma_asr_min_opt_thz": min_opt_thz,
        "gamma_asr_max_opt_thz": max_opt_thz,
        "gamma_stable": (min_opt_thz is not None and min_opt_thz > 0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_6e_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.split("/")[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    out = {"mg2coh6_pressure": [], "be_clathrates": []}
    for p_gpa in (15.0, 25.0):
        out["mg2coh6_pressure"].append(run_mg2coh6_pressure(p_gpa, pseudo_dir, upf_map, mpi, npool, env))

    for name, guest in (("PbBeB2C7", "Pb"), ("LaBeB2C7", "La")):
        out["be_clathrates"].append(run_be_clathrate(name, guest, pseudo_dir, upf_map, mpi, npool, env))

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    (OUT_DIR / "phase2_stage6e_results.json").write_text(json.dumps(out, indent=2))
    tar_path = Path("/content/p2_press_beclath_out.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT_DIR, arcname=".")
    print(f"[p2-6e] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
