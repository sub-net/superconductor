"""First-principles QE 7.2 test of untested Pm-3 icosahedral superatomic InB12 (arXiv:2508.17422 prototype)
vs Fm-3m UB12-type InB12 and exact real alpha-B12 + In elemental DFT references:
1. True PBE formation enthalpy E_f(InB12) vs real alpha-B12 (R-3m, 12 atoms) + In metal.
2. Exact Pm-3 (ibrav=1, 24 sym ops) vc-relax + DOS + PDOS (check In+ vs In3+ valence & N(EF)).
3. Real QE 7.2 DFPT Gamma + crystal ASR + 2x2x2 full-BZ ab-initio EPC (if dynamically stable!).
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

OUT_DIR = Path("/content/inb12_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "In": "https://pseudopotentials.quantum-espresso.org/upf_files/In.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[inb12] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[inb12] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_total_energy_ev(out_txt: str) -> float:
    RY_TO_EV = 13.605693122994
    m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", out_txt)
    return float(m[-1]) * RY_TO_EV if m else float("nan")


def pm3_icosahedron_pos(y: float, z: float, include_in: bool = True) -> str:
    rows = []
    if include_in:
        rows.append(f"  In  0.50000000  0.50000000  0.50000000")
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            rows.append(f"  B   {0.0:10.8f}  {(s1*y)%1.0:10.8f}  {(s2*z)%1.0:10.8f}")
            rows.append(f"  B   {(s2*z)%1.0:10.8f}  {0.0:10.8f}  {(s1*y)%1.0:10.8f}")
            rows.append(f"  B   {(s1*y)%1.0:10.8f}  {(s2*z)%1.0:10.8f}  {0.0:10.8f}")
    return "\n".join(rows)


def run_ref_alpha_b12_and_in(pseudo_dir: Path, mpi: list[str], npool: int, env: dict[str, str]) -> tuple[float, float]:
    """Compute exact PBE energies/atom for real rhombohedral alpha-B12 (R-3m) and FCC/bct In metal."""
    # 1. Exact rhombohedral alpha-B12 (ibrav=5, a=5.057 A, alpha=58.06 deg -> cosab=0.52903, 12 B atoms)
    # Wyckoff 6h1 (x1,x1,z1)=(0.0104,0.0104,-0.3427) & 6h2 (x2,x2,z2)=(0.2206,0.2206,-0.3677) in rhombohedral prim
    b12_work = OUT_DIR / "ref_alphaB12"
    b12_work.mkdir(exist_ok=True)
    x1, z1 = 0.0104, -0.3427
    x2, z2 = 0.2206, -0.3677
    b12_coords = []
    for x, z in [(x1, z1), (x2, z2)]:
        for p in [(x, x, z), (x, z, x), (z, x, x), (-x, -x, -z), (-x, -z, -x), (-z, -x, -x)]:
            b12_coords.append(f"  B  {p[0]%1.0:10.6f}  {p[1]%1.0:10.6f}  {p[2]%1.0:10.6f}")
    b12_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = 'aB12', outdir = './tmp', pseudo_dir = '{pseudo_dir}', forc_conv_thr = 1.0d-3
/
&SYSTEM
  ibrav = 5, A = 5.057, cosAB = 0.52903, nat = 12, ntyp = 1, ecutwfc = 36.0, ecutrho = 288.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.5
/
ATOMIC_SPECIES
  B  10.811 B.pbe-n-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
{chr(10).join(b12_coords)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (b12_work / "vc.in").write_text(b12_in)
    r_b = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=b12_work, env=env, capture_output=True, text=True, timeout=180, check=True)
    e_b_at = parse_total_energy_ev(r_b.stdout) / 12.0
    subprocess.run(["rm", "-rf", str(b12_work / "tmp")], check=False)

    # 2. Elemental In (tetragonal bct I4/mmm, a=3.252, c=4.947 -> ibrav=7, 1 atom/prim cell!)
    in_work = OUT_DIR / "ref_In"
    in_work.mkdir(exist_ok=True)
    in_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = 'In', outdir = './tmp', pseudo_dir = '{pseudo_dir}', forc_conv_thr = 1.0d-4
/
&SYSTEM
  ibrav = 7, A = 3.252, C = 4.947, nat = 1, ntyp = 1, ecutwfc = 36.0, ecutrho = 288.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.5
/
ATOMIC_SPECIES
  In 114.818 In.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
  In 0.0 0.0 0.0
K_POINTS automatic
  8 8 6 0 0 0
"""
    (in_work / "vc.in").write_text(in_in)
    r_in = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=in_work, env=env, capture_output=True, text=True, timeout=120, check=True)
    e_in_at = parse_total_energy_ev(r_in.stdout)
    subprocess.run(["rm", "-rf", str(in_work / "tmp")], check=False)
    print(f"[inb12] Exact PBE refs: E(alpha-B12)={e_b_at:.4f} eV/at, E(bct-In)={e_in_at:.4f} eV/at", flush=True)
    return e_b_at, e_in_at


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/inb12_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    e_b_ref, e_in_ref = run_ref_alpha_b12_and_in(pseudo_dir, mpi, npool, env)

    # 1. Pm-3 icosahedral superatomic InB12 (ibrav=1, exact 24 Th symmetry ops!)
    work = OUT_DIR / "InB12_Pm3"
    work.mkdir(exist_ok=True)
    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = 'InB12_Pm3', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  tprnfor = .true., tstress = .true., forc_conv_thr = 1.0d-4
/
&SYSTEM
  ibrav = 1, A = 4.70, nat = 13, ntyp = 2, ecutwfc = 36.0, ecutrho = 288.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.2, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
  B   10.811 B.pbe-n-rrkjus_psl.1.0.0.UPF
  In 114.818 In.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
{pm3_icosahedron_pos(0.188, 0.305, include_in=True)}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "vc.in").write_text(vc_in)
    print("[inb12] Step 1: Pm-3 icosahedral InB12 vc-relax to 0.00 GPa...", flush=True)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    (work / "vc.out").write_text(r_vc.stdout)
    e_pm3_tot = parse_total_energy_ev(r_vc.stdout)
    ef_pm3_mev = ((e_pm3_tot - (e_in_ref + 12.0 * e_b_ref)) / 13.0) * 1000.0
    sym_m = re.search(r"(\d+)\s+Sym\. Ops\.", r_vc.stdout)
    n_sym = int(sym_m.group(1)) if sym_m else 0
    alat_m = re.findall(r"CELL_PARAMETERS \(alat=\s*([\d.]+)\)\s*\n\s*([-\d.]+)", r_vc.stdout)
    a_opt = float(alat_m[-1][0]) * abs(float(alat_m[-1][1])) * 0.529177210903 if alat_m else 4.70
    pos_m = re.findall(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*[A-Za-z]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", r_vc.stdout)
    y_opt, z_opt = 0.188, 0.305
    if pos_m:
        for ln in pos_m[-1].splitlines():
            ps = ln.split()
            if len(ps) >= 4 and ps[0] == "B" and abs(float(ps[1])) < 1e-4:
                c1, c2 = abs(float(ps[2])), abs(float(ps[3]))
                c1 = min(c1, 1.0 - c1)
                c2 = min(c2, 1.0 - c2)
                y_opt, z_opt = min(c1, c2), max(c1, c2)
                break
    print(f"[inb12] Pm-3 vc-relax DONE: a={a_opt:.4f} A, y={y_opt:.5f}, z={z_opt:.5f}, n_sym={n_sym}, Ef(vs alpha-B12+In)={ef_pm3_mev:+.1f} meV/at!", flush=True)

    # Also compute exact Fm-3m UB12-type InB12 energy vs alpha-B12 + In for apples-to-apples polymorph comparison!
    fm_work = OUT_DIR / "InB12_Fm3m"
    fm_work.mkdir(exist_ok=True)
    u = 0.1667
    fm_rows = ["  In  0.000000  0.000000  0.000000"]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            fm_rows.append(f"  B   0.500000  {s1*u:9.6f}  {s2*u:9.6f}")
            fm_rows.append(f"  B   {s1*u:9.6f}  0.500000  {s2*u:9.6f}")
            fm_rows.append(f"  B   {s1*u:9.6f}  {s2*u:9.6f}  0.500000")
    fm_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = 'InB12_Fm3m', outdir = './tmp', pseudo_dir = '{pseudo_dir}', forc_conv_thr = 1.0d-3
/
&SYSTEM
  ibrav = 2, A = 7.52, nat = 13, ntyp = 2, ecutwfc = 36.0, ecutrho = 288.0,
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
  B   10.811 B.pbe-n-rrkjus_psl.1.0.0.UPF
  In 114.818 In.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
{chr(10).join(fm_rows)}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (fm_work / "vc.in").write_text(fm_in)
    r_fm = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=fm_work, env=env, capture_output=True, text=True, timeout=200, check=True)
    e_fm_tot = parse_total_energy_ev(r_fm.stdout)
    ef_fm_mev = ((e_fm_tot - (e_in_ref + 12.0 * e_b_ref)) / 13.0) * 1000.0
    subprocess.run(["rm", "-rf", str(fm_work / "tmp")], check=False)
    print(f"[inb12] Fm-3m UB12-type Ef(vs alpha-B12+In)={ef_fm_mev:+.1f} meV/at (Pm-3 minus Fm-3m = {ef_pm3_mev - ef_fm_mev:+.1f} meV/at)", flush=True)

    # Step 2: Electronic DOS + PDOS + 2x2x2 DFPT + interpolated EPC on Pm-3 icosahedral InB12!
    sym_pos = pm3_icosahedron_pos(y_opt, z_opt, include_in=True)
    pm3_base = f"""&CONTROL
  calculation = 'scf', prefix = 'InB12_Pm3', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 13, ntyp = 2, ecutwfc = 34.0, ecutrho = 272.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
  B   10.811 B.pbe-n-rrkjus_psl.1.0.0.UPF
  In 114.818 In.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
{sym_pos}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(pm3_base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(pm3_base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "dos.in").write_text("&DOS\n  prefix='InB12_Pm3', outdir='./tmp', fildos='InB12_Pm3.dos', DeltaE=0.02\n/\n")
    (work / "proj.in").write_text("&PROJWFC\n  prefix='InB12_Pm3', outdir='./tmp', filpdos='InB12_Pm3.pdos', DeltaE=0.02\n/\n")
    (work / "phG.in").write_text(
        "&INPUTPH\n  prefix='InB12_Pm3', outdir='./tmp', fildyn='InB12_Pm3.dyn', fildvscf='dvscf',\n"
        "  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
        "  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )

    print("[inb12] Step 2: Dense 8x8x8 SCF (la2F=.true.) + DOS + PDOS...", flush=True)
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_d.stdout)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    try:
        subprocess.run(["projwfc.x", "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
    except Exception:
        pass

    n_ef_cell = 0.0
    if (work / "InB12_Pm3.dos").exists():
        best_de = 1e9
        for ln in (work / "InB12_Pm3.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                n_ef_cell = float(ps[1]) / 2.0

    pdos_el: dict[str, float] = {}
    for pf in work.glob("InB12_Pm3.pdos.pdos_atm#*"):
        m_el = re.search(r"atm#\d+\(([A-Za-z]+)\)", pf.name)
        if not m_el:
            continue
        el = m_el.group(1)
        best_de, lv = 1e9, 0.0
        for ln in pf.read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                lv = float(ps[1])
        pdos_el[el] = pdos_el.get(el, 0.0) + lv
    tot_p = sum(pdos_el.values()) or 1.0
    pdos_frac = {k: round(v / tot_p, 3) for k, v in sorted(pdos_el.items(), key=lambda kv: -kv[1])}
    print(f"[inb12] Pm-3 Electronic DOS: N(EF)={n_ef_cell:.3f} st/eV/cell/sp ({n_ef_cell/13.0:.4f}/at), pdos={pdos_frac}", flush=True)

    # Coarse SCF + 2x2x2 DFPT + interpolated EPC (4 q-points in Pm-3: Gamma, X, M, R!)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    print("[inb12] Step 3: Running QE 7.2 2x2x2 DFPT + interpolated EPC on Pm-3 InB12 (cap=720s)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 720
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Representation #", "freq (    1)", "freq (    4)", "JOB DONE", "Error in routine")):
            print(f"  [InB12_Pm3] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print("  [InB12_Pm3] hit 720s cap", flush=True)
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)

    # Crystal ASR at Gamma via dynmat.x
    gamma_asr = []
    if (work / "InB12_Pm3.dyn1").exists():
        (work / "dynmat.in").write_text("&INPUT\n  fildyn='InB12_Pm3.dyn1', asr='crystal', filout='dynmat.out'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        (work / "dynmat_stdout.txt").write_text(r_dm.stdout)
        for ln in r_dm.stdout.splitlines():
            m = re.match(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s+", ln)
            if m:
                gamma_asr.append(float(m.group(2)))
        print(f"[inb12] Gamma crystal-ASR first 8 modes (THz): {[round(x, 3) for x in gamma_asr[:8]]}", flush=True)

    matdyn_lambda = ""
    bz_min_thz = None
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text("&INPUT\n  fildyn='InB12_Pm3.dyn', zasr='crystal', flfrc='InB12_Pm3.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text("&INPUT\n  asr='crystal', flfrc='InB12_Pm3.fc', flfrq='InB12_Pm3.freq', la2F=.true., dos=.true., fldos='InB12_Pm3.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n")
        r_q = subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        if r_q.returncode == 0:
            subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
            if (work / "lambda").exists():
                matdyn_lambda = (work / "lambda").read_text()
                print("[inb12] Full-BZ matdyn lambda:\n" + matdyn_lambda[:1500], flush=True)
            if (work / "InB12_Pm3.phdos").exists():
                fs = [float(ln.split()[0]) / 33.35641 for ln in (work / "InB12_Pm3.phdos").read_text().splitlines() if len(ln.split()) >= 2 and float(ln.split()[1]) > 1e-6]
                if fs:
                    bz_min_thz = round(min(fs), 3)
                    print(f"[inb12] Full-BZ crystal-ASR phonon min = {bz_min_thz} THz", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "tmp_vc"), str(work / "_ph0")], check=False)
    for pf in work.glob("InB12_Pm3.pdos*"):
        pf.unlink(missing_ok=True)

    q_mins = [float(x) for x in re.findall(r"freq\s*\(\s*1\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)]
    out = {
        "e_ref_alpha_b12_ev_at": round(e_b_ref, 5),
        "e_ref_bct_in_ev_at": round(e_in_ref, 5),
        "pm3_a_opt_a": round(a_opt, 5),
        "pm3_y_opt": round(y_opt, 6),
        "pm3_z_opt": round(z_opt, 6),
        "pm3_n_sym_ops": n_sym,
        "pm3_ef_vs_alphaB12_In_mev_at": round(ef_pm3_mev, 1),
        "fm3m_ef_vs_alphaB12_In_mev_at": round(ef_fm_mev, 1),
        "pm3_n_ef_cell_per_spin": round(n_ef_cell, 4),
        "pm3_n_ef_atom_per_spin": round(n_ef_cell / 13.0, 5),
        "pm3_pdos_frac": pdos_frac,
        "ph_rc": rc,
        "ph_done": "JOB DONE" in ph_out,
        "q_point_min_raw_thz": [round(x, 3) for x in q_mins],
        "gamma_asr_first_8_thz": [round(x, 3) for x in gamma_asr[:8]],
        "bz_crystal_asr_min_thz": bz_min_thz,
        "matdyn_lambda_raw": matdyn_lambda[:2000],
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "inb12_pm3_results.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/inb12_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 10_000_000 and "dvscf" not in p.name:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[inb12] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
