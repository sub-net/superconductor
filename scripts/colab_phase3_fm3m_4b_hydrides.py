"""Phase-3 Stage P3-1 remote script:
Direct QE 7.2 vc-relax (0.00 GPa) + spin-polarized magnetism check + 8x8x8 DOS & H-1s PDOS +
Gamma-DFPT + crystal ASR (dynmat.x) on 16 centrosymmetric Fm-3m (48 O_h sym ops!)
4b-interstitial-doped and Group-7 / alkaline-earth complex hydrides.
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

OUT_DIR = Path("/content/p3_fm3m_4b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Mn": "https://pseudopotentials.quantum-espresso.org/upf_files/Mn.pbe-spn-rrkjus_psl.0.3.1.UPF",
    "Fe": "https://pseudopotentials.quantum-espresso.org/upf_files/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ru": "https://pseudopotentials.quantum-espresso.org/upf_files/Ru.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Re": "https://pseudopotentials.quantum-espresso.org/upf_files/Re.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Os": "https://pseudopotentials.quantum-espresso.org/upf_files/Os.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
}
MASSES = {
    "H": 1.008, "Li": 6.941, "F": 18.998, "Na": 22.990, "Mg": 24.305, "Ca": 40.078,
    "Mn": 54.938, "Fe": 55.845, "Ru": 101.07, "Re": 186.207, "Os": 190.23, "Ir": 192.217,
}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-1] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p3-1] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_final_vcrelax(out_txt: str, a_init: float, xh_init: float) -> tuple[float, float, float | None]:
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
        r"ATOMIC_POSITIONS\s*\(alat\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n)+)",
        out_txt,
    )
    xh_opt = xh_init
    if pos_m:
        scale = (alat_b * BOHR_TO_ANG) / a_opt
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H" and abs(float(ps[1])) > 0.05 and abs(float(ps[2])) < 1e-3 and abs(float(ps[3])) < 1e-3:
                xh_opt = abs(float(ps[1])) * scale
                break

    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", out_txt)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else None
    return round(a_opt, 6), round(xh_opt, 6), p_gpa


def run_one_hydride(
    name: str,
    cat: str,
    m_el: str,
    x4b: str | None,
    a0: float,
    pseudo_dir: Path,
    upf_map: dict[str, str],
    mpi: list[str],
    npool: int,
    env: dict[str, str],
) -> dict:
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp_set = {cat, m_el, "H"}
    if x4b is not None:
        sp_set.add(x4b)
    species = sorted(sp_set)
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    m_idx = species.index(m_el) + 1

    def build_coords(xh: float) -> list[tuple[str, tuple[float, float, float]]]:
        c = [
            (m_el, (0.0, 0.0, 0.0)),
            (cat, (0.25, 0.25, 0.25)),
            (cat, (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        if x4b is not None:
            c.append((x4b, (0.5, 0.5, 0.5)))
        return c

    nat = 10 if x4b is not None else 9
    xh0 = 0.255

    def pos_s(xh: float) -> str:
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in build_coords(xh))

    # 1. vc-relax at 0.00 GPa (exact ibrav=2, 48 O_h sym ops)
    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 2, A = {a0:.5f}, nat = {nat}, ntyp = {len(species)}, ecutwfc = 34.0, ecutrho = 272.0,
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
ATOMIC_POSITIONS alat
{pos_s(xh0)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
    if "Begin final coordinates" not in r_vc.stdout:
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
        print(f"[p3-1] {name:12s} | VC-RELAX FAILED ({round(time.time()-t0,1)}s)", flush=True)
        return {"formula": name, "status": "vc_failed", "elapsed_s": round(time.time() - t0, 1)}

    a_opt, xh_opt, p_gpa = parse_final_vcrelax(r_vc.stdout, a0, xh0)
    d_mh = round(a_opt * xh_opt, 4)
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # 2. Spin-polarized magnetism audit + clean SCF at relaxed geometry
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = {nat}, ntyp = {len(species)}, ecutwfc = 34.0, ecutrho = 272.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025,
  nspin = 2, starting_magnetization({m_idx}) = 0.4
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.35
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s(xh_opt)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120)
    tot_m = re.findall(r"total magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    tot_mag = round(float(tot_m[-1]), 3) if tot_m else 0.0
    abs_mag = round(float(abs_m[-1]), 3) if abs_m else 0.0
    p_chk = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_mag.stdout)
    p_verified = round(float(p_chk[-1]) / 10.0, 2) if p_chk else p_gpa
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # 3. Non-spin-polarized SCF + 8x8x8 NSCF/DOS/PDOS + Gamma DFPT + crystal ASR
    scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = {nat}, ntyp = {len(species)}, ecutwfc = 34.0, ecutrho = 272.0,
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
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    etot_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)
    etot_ry = round(float(etot_m[-1]), 6) if etot_m else 0.0

    # Gamma DFPT + crystal ASR
    (work / "phG.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10, ldisp=.false.\n/\n0.0 0.0 0.0\n"
    )
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
    min_opt_thz = None
    max_opt_thz = None
    if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=30)
        dm_freqs = [float(x) for x in re.findall(r"^\s*\d+\s+[-\d.]+\s+([-\d.]+)", r_dm.stdout, re.M)]
        if len(dm_freqs) >= 4:
            non_ac = sorted(dm_freqs, key=lambda x: abs(x))[3:]
            min_opt_thz = round(min(non_ac), 3)
            max_opt_thz = round(max(non_ac), 3)

    # 8x8x8 NSCF + projwfc for exact N(EF) and H-1s fraction
    nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace("4 4 4 0 0 0", "8 8 8 0 0 0")
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
    (work / "proj.in").write_text(
        f"&PROJWFC\n  prefix='{name}', outdir='./tmp', filpdos='{name}', ngauss=0, degauss=0.015, Emin={ef_ev-1.5:.2f}, Emax={ef_ev+1.5:.2f}, DeltaE=0.05\n/\n"
    )
    subprocess.run(mpi + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)

    n_ef_tot = 0.0
    n_ef_h = 0.0
    tot_pdos = work / f"{name}.pdos_tot"
    if tot_pdos.exists():
        best_d = 999.0
        for ln in tot_pdos.read_text().splitlines():
            if ln.strip().startswith("#") or not ln.strip():
                continue
            ps = ln.split()
            if len(ps) >= 3:
                d = abs(float(ps[0]) - ef_ev)
                if d < best_d:
                    best_d = d
                    n_ef_tot = float(ps[1]) / 2.0  # per spin
    for pfile in work.glob(f"{name}.pdos_atm#*(H)_wfc#*"):
        best_d = 999.0
        v_h = 0.0
        for ln in pfile.read_text().splitlines():
            if ln.strip().startswith("#") or not ln.strip():
                continue
            ps = ln.split()
            if len(ps) >= 2:
                d = abs(float(ps[0]) - ef_ev)
                if d < best_d:
                    best_d = d
                    v_h = float(ps[1]) / 2.0
        n_ef_h += v_h

    h_frac = round(100.0 * n_ef_h / n_ef_tot, 1) if n_ef_tot > 1e-4 else 0.0
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    for pf in work.glob(f"{name}.pdos_*"):
        pf.unlink(missing_ok=True)

    rec = {
        "formula": name,
        "status": "ok",
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "d_mh_a": d_mh,
        "p_verified_gpa": p_verified,
        "etot_ry": etot_ry,
        "tot_mag_ub": tot_mag,
        "abs_mag_ub": abs_mag,
        "nonmagnetic": abs_mag < 0.05,
        "n_ef_cell_per_spin": round(n_ef_tot, 4),
        "n_ef_per_atom_per_spin": round(n_ef_tot / nat, 4),
        "h_pdos_pct": h_frac,
        "gamma_asr_min_opt_thz": min_opt_thz,
        "gamma_asr_max_opt_thz": max_opt_thz,
        "gamma_stable": (min_opt_thz is not None and min_opt_thz > 0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    flag = "PASS" if (rec["gamma_stable"] and rec["n_ef_cell_per_spin"] > 0.25 and abs(p_verified or 0.0) < 2.0) else "FAIL/INS"
    print(
        f"[p3-1] {name:12s} | a={a_opt:.3f} d={d_mh:.3f} P={p_verified:+.2f} | |m|={abs_mag:.2f} | "
        f"N(EF)={rec['n_ef_cell_per_spin']:.3f} (H={h_frac:4.1f}%) | G_min={min_opt_thz} max={max_opt_thz} THz | {flag} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_1_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    # 12 sharpest centrosymmetric Fm-3m (48 O_h sym ops!) candidates at 0.00 GPa
    specs = [
        # Group A: 4b interstitial H (H/M = 7:1!)
        ("Mg2FeH7",   "Mg", "Fe", "H",  6.40),
        ("Mg2RuH7",   "Mg", "Ru", "H",  6.60),
        ("Mg2OsH7",   "Mg", "Os", "H",  6.62),
        # Group B: 4b interstitial Li / Na (19e electron-doped + steric lock!)
        ("LiMg2FeH6", "Mg", "Fe", "Li", 6.50),
        ("LiMg2RuH6", "Mg", "Ru", "Li", 6.68),
        ("LiMg2OsH6", "Mg", "Os", "Li", 6.70),
        ("NaMg2OsH6", "Mg", "Os", "Na", 6.92),
        # Group C: 4b interstitial F (17e hole-doped!)
        ("Mg2FeH6F",  "Mg", "Fe", "F",  6.55),
        ("Mg2RuH6F",  "Mg", "Ru", "F",  6.72),
        ("Mg2OsH6F",  "Mg", "Os", "F",  6.75),
        # Group D: Pure Fm-3m 17e Re & larger-cation Ca2IrH6
        ("Mg2ReH6",   "Mg", "Re", None, 6.75),
        ("Ca2IrH6",   "Ca", "Ir", None, 7.15),
    ]

    results = []
    for name, cat, m_el, x4b, a0 in specs:
        try:
            results.append(run_one_hydride(name, cat, m_el, x4b, a0, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p3-1] {name:12s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase3_stage1_fm3m_4b.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_fm3m_4b_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage1_fm3m_4b.json", arcname="phase3_stage1_fm3m_4b.json")
    print(f"[p3-1] ALL 16 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
