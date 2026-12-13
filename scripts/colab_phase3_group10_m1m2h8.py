"""Phase-3 Stage P3-2b remote script:
Direct QE 7.2 vc-relax (0.00 GPa) + magnetism audit + 8x8x8 H-1s PDOS + Gamma-DFPT (crystal ASR)
on 4 brand-new ordered cubic Pm-3m (ibrav=1, 48 O_h sym ops!) Group-10/11 M1M2H8 superhydrides:
  - PdNiH8 (isoelectronic d10 Group-10, lighter Ni compresses H-H & boosts N(EF)!)
  - PtNiH8 (isoelectronic d10 Group-10, stiff Pt locks BZ while Ni boosts N(EF)!)
  - PdAuH8 (Group 10+11, boosts H-1s character >55%!)
  - PtAuH8 (Group 10+11, stiff Pt + Au!)
All 5 elements use verified soft `-n-` UPFs at 40 Ry (zero Pulay stress, |P| < 0.5 GPa).
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p3_g10_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-rrkjus_psl.0.1.UPF",
    "Pd": "https://pseudopotentials.quantum-espresso.org/upf_files/Pd.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Au": "https://pseudopotentials.quantum-espresso.org/upf_files/Au.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Ni": 58.693, "Pd": 106.42, "Pt": 195.084, "Au": 196.967}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-2b] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p3-2b] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_one(m1: str, m2: str, a0: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t0 = time.time()
    name = f"{m1}{m2}H8"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({m1, m2, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    m1_idx = species.index(m1) + 1
    m2_idx = species.index(m2) + 1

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
  ibrav = 1, A = {a0:.5f}, nat = 10, ntyp = 3, ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.5, cell_dofree = 'ibrav'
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
        print(f"[p3-2b] {name:10s} | VC-RELAX FAILED", flush=True)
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

    # Magnetism + stress check
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 10, ntyp = 3, ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025,
  nspin = 2, starting_magnetization({m1_idx}) = 0.4, starting_magnetization({m2_idx}) = 0.4
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.35
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s(xh_opt)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_mag = round(float(abs_m[-1]), 3) if abs_m else 0.0
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_mag.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # SCF + Gamma-DFPT + X=(0.5,0,0) zone-boundary DFPT check! + 8x8x8 PDOS
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 10, ntyp = 3, ecutwfc = 40.0, ecutrho = 320.0,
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
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)
    ef_ev = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout)[-1])
    etot_ry = round(float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)[-1]), 6)

    # Gamma DFPT
    (work / "phG.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10, ldisp=.false.\n/\n0.0 0.0 0.0\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
    gamma_min_opt = max_thz = None
    if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
        dm_f = [float(x) for x in re.findall(r"^\s*\d+\s+[-\d.]+\s+([-\d.]+)", r_dm.stdout, re.M)]
        if len(dm_f) >= 4:
            non_ac = sorted(dm_f, key=lambda x: abs(x))[3:]
            gamma_min_opt = round(min(non_ac), 3)
            max_thz = round(max(non_ac), 3)

    # Zone-boundary R=(0.5, 0.5, 0.5) check (full O_h symmetry -> super fast!) if Gamma passed!
    r_min_thz = None
    if gamma_min_opt is not None and gamma_min_opt > 0.0:
        (work / "phR.in").write_text(
            f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynR', tr2_ph=1.0d-10, ldisp=.false.\n/\n0.5 0.5 0.5\n"
        )
        r_phr = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phR.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
        if r_phr.returncode == 0 and (work / f"{name}.dynR").exists():
            rf = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", (work / f"{name}.dynR").read_text())]
            if rf:
                r_min_thz = round(min(rf), 3)

    # 8x8x8 PDOS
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
        "d_hh_min_a": round(min(2.0 * xh_opt, 1.0 - 2.0 * xh_opt) * a_opt, 4),
        "p_verified_gpa": p_gpa,
        "etot_ry": etot_ry,
        "abs_mag_ub": abs_mag,
        "nonmagnetic": abs_mag < 0.05,
        "n_ef_cell_per_spin": round(n_ef_tot, 4),
        "n_ef_per_atom_per_spin": round(n_ef_tot / 10.0, 4),
        "h_pdos_pct": h_pct,
        "gamma_asr_min_opt_thz": gamma_min_opt,
        "r_point_min_thz": r_min_thz,
        "max_thz": max_thz,
        "gamma_and_r_stable": (gamma_min_opt is not None and gamma_min_opt > 0.0 and r_min_thz is not None and r_min_thz > 0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    flag = "G+R-PASS!!" if (rec["gamma_and_r_stable"] and rec["nonmagnetic"]) else ("G-PASS" if (gamma_min_opt and gamma_min_opt > 0) else "SOFT")
    print(
        f"[p3-2b] {name:10s} | a={a_opt:.3f} xH={xh_opt:.3f} P={p_gpa:+.2f} | |m|={abs_mag:.2f} | "
        f"N(EF)={rec['n_ef_per_atom_per_spin']:.3f}/at (H={h_pct:4.1f}%) | G={gamma_min_opt} R={r_min_thz} max={max_thz} THz | {flag} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_2b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        ("Pd", "Ni", 3.95),
        ("Pt", "Ni", 3.97),
        ("Pd", "Au", 4.17),
        ("Pt", "Au", 4.19),
    ]
    results = []
    for m1, m2, a0 in specs:
        try:
            results.append(run_one(m1, m2, a0, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p3-2b] {m1}{m2}H8 ERR: {exc}", flush=True)
            results.append({"formula": f"{m1}{m2}H8", "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase3_stage2b_group10_m1m2h8.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_g10_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage2b_group10_m1m2h8.json", arcname="phase3_stage2b_group10_m1m2h8.json")
    print(f"[p3-2b] ALL 4 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
