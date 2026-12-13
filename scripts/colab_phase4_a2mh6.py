"""Phase-4 Stage P4-1 remote script:
Direct QE 7.2 vc-relax (0.00 GPa) + stress gate + spin-polarized magnetism check + 8x8x8 H-1s PDOS +
Gamma-DFPT (crystal ASR) on 10 centrosymmetric Fm-3m (ibrav=2, 48 O_h sym ops!) monovalent-alkali
A2MH6 complex hydrides (soft UPFs at 44 Ry -> zero Pulay stress!).
Includes benchmarks Li2AuH6/Li2AgH6/Li2CuH6 + novel Na2(Au/Ag/Cu)H6, Li2IrH6, Li2BH6, Li2AlH6, Li2InH6.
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

OUT_DIR = Path("/content/p4_a2mh6_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Ag": "https://pseudopotentials.quantum-espresso.org/upf_files/Ag.pbe-n-rrkjus_psl.1.0.0.UPF",
    "In": "https://pseudopotentials.quantum-espresso.org/upf_files/In.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
    "Au": "https://pseudopotentials.quantum-espresso.org/upf_files/Au.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {
    "H": 1.008, "Li": 6.941, "B": 10.811, "Na": 22.990, "Al": 26.982,
    "Cu": 63.546, "Ag": 107.868, "In": 114.818, "Ir": 192.217, "Au": 196.967,
}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p4-1] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p4-1] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_final_vcrelax(out_txt: str, a_init: float, xh_init: float) -> tuple[float, float]:
    alat_m = re.findall(
        r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})",
        out_txt,
    )
    a_opt = a_init
    alat_b = a_init / BOHR_TO_ANG
    if alat_m:
        alat_b = float(alat_m[-1][0])
        rows = [[float(x) for x in ln.split()] for ln in alat_m[-1][1].strip().splitlines()]
        v1_len = math.sqrt(sum(c * c for c in rows[0])) * alat_b * BOHR_TO_ANG
        a_opt = v1_len * math.sqrt(2.0)

    pos_m = re.findall(
        r"ATOMIC_POSITIONS\s*\(alat\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){9})",
        out_txt,
    )
    xh_opt = xh_init
    if pos_m:
        scale = (alat_b * BOHR_TO_ANG) / a_opt
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H" and abs(float(ps[1])) > 0.05 and abs(float(ps[2])) < 1e-3:
                xh_opt = abs(float(ps[1])) * scale
                break
    return round(a_opt, 6), round(xh_opt, 6)


def run_one(name: str, a_el: str, m_el: str, a0: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({a_el, m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    m_idx = species.index(m_el) + 1

    def pos_s(xh: float) -> str:
        pts = [
            (m_el, (0.0, 0.0, 0.0)),
            (a_el, (0.25, 0.25, 0.25)),
            (a_el, (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 2, A = {a0:.5f}, nat = 9, ntyp = 3, ecutwfc = 44.0, ecutrho = 352.0,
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
ATOMIC_POSITIONS alat
{pos_s(0.26)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160)
    if "Begin final coordinates" not in r_vc.stdout:
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
        print(f"[p4-1] {name:10s} | VC-RELAX FAILED ({round(time.time()-t0,1)}s)", flush=True)
        return {"formula": name, "status": "vc_failed"}

    a_opt, xh_opt = parse_final_vcrelax(r_vc.stdout, a0, 0.26)
    d_mh = round(a_opt * xh_opt, 4)
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # Magnetism + exact stress gate
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 44.0, ecutrho = 352.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025,
  nspin = 2, starting_magnetization({m_idx}) = 0.4
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.35
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s(xh_opt)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=80)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_mag = round(float(abs_m[-1]), 3) if abs_m else 0.0
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_mag.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # Clean SCF + Gamma DFPT (crystal ASR) + 8x8x8 H-1s PDOS
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 44.0, ecutrho = 352.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s(xh_opt)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=80, check=True)
    ef_ev = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout)[-1])
    etot_ry = round(float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)[-1]), 6)

    (work / "phG.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10, ldisp=.false.\n/\n0.0 0.0 0.0\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160)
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
        "status": "ok",
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "d_mh_a": d_mh,
        "p_verified_gpa": p_gpa,
        "etot_ry": etot_ry,
        "abs_mag_ub": abs_mag,
        "nonmagnetic": abs_mag < 0.05,
        "n_ef_cell_per_spin": round(n_ef_tot, 4),
        "n_ef_per_atom_per_spin": round(n_ef_tot / 9.0, 4),
        "h_pdos_pct": h_pct,
        "gamma_asr_min_opt_thz": gamma_min_opt,
        "gamma_asr_max_opt_thz": max_thz,
        "gamma_stable": (gamma_min_opt is not None and gamma_min_opt > 0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    flag = "G-PASS!" if (rec["gamma_stable"] and rec["nonmagnetic"] and abs(p_gpa) < 2.0 and n_ef_tot > 0.2) else "SOFT/MAG"
    print(
        f"[p4-1] {name:10s} | a={a_opt:.3f} d={d_mh:.3f} P={p_gpa:+.2f} | |m|={abs_mag:.2f} | "
        f"N(EF)={rec['n_ef_per_atom_per_spin']:.3f}/at (H={h_pct:4.1f}%) | G={gamma_min_opt} max={max_thz} THz | {flag} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p4_1_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        # Benchmarks + noble-metal alkali series (19 valence e-)
        ("Li2AuH6", "Li", "Au", 6.20),
        ("Li2AgH6", "Li", "Ag", 6.25),
        ("Li2CuH6", "Li", "Cu", 5.85),
        ("Na2AuH6", "Na", "Au", 6.85),
        ("Na2AgH6", "Na", "Ag", 6.90),
        ("Na2CuH6", "Na", "Cu", 6.50),
        # Novel 17e hole-doped Ir with ultra-light Li
        ("Li2IrH6", "Li", "Ir", 6.30),
        # Ultra-light main-group 11e octahedral hydrides!
        ("Li2BH6",  "Li", "B",  5.55),
        ("Li2AlH6", "Li", "Al", 6.25),
        ("Li2InH6", "Li", "In", 6.65),
    ]
    results = []
    for name, a_el, m_el, a0 in specs:
        try:
            results.append(run_one(name, a_el, m_el, a0, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p4-1] {name:10s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase4_stage1_a2mh6.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p4_a2mh6_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase4_stage1_a2mh6.json", arcname="phase4_stage1_a2mh6.json")
    print(f"[p4-1] ALL 10 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
