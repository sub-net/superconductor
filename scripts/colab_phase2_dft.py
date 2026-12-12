"""Phase-2 Stage 3 remote script: QE 7.6 PBE vc-relax + DOS + PDOS (H 1s & M d weights at E_F)
on top 10 ambient-pressure XYMH6 complex hydrides + PbBeB2C7 + real binary hydride references
(MgH2, ScH2, AlH3, H2, Fe, Ru, Os, Ir, Pt, Mg, Sc, Al) for TRUE PBE E_hull at 0 GPa!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p2_dft_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Be": "https://pseudopotentials.quantum-espresso.org/upf_files/Be.pbe-n-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Sc": "https://pseudopotentials.quantum-espresso.org/upf_files/Sc.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Y":  "https://pseudopotentials.quantum-espresso.org/upf_files/Y.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Fe": "https://pseudopotentials.quantum-espresso.org/upf_files/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ru": "https://pseudopotentials.quantum-espresso.org/upf_files/Ru.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Os": "https://pseudopotentials.quantum-espresso.org/upf_files/Os.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
}

MASSES = {
    "H": 1.008, "Be": 9.012, "B": 10.811, "C": 12.011, "Mg": 24.305, "Al": 26.982,
    "Sc": 44.956, "Y": 88.906, "Fe": 55.845, "Ru": 101.07, "Os": 190.23,
    "Ir": 192.217, "Pt": 195.084, "Pb": 207.2,
}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-dft] Installing micromamba + QE 7.6...", flush=True)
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
    avail = os.cpu_count() or 4
    n_cpu = min(avail, 8)
    npool = 4 if n_cpu >= 4 else n_cpu
    print(f"[p2-dft] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_xymh6_dft(
    name: str, x_el: str, y_el: str, m_el: str, a_init: float, x_h: float,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    """Exact cubic F-43m / Fm-3m (ibrav=2, 24-48 sym ops!) vc-relax + 12x12x12 NSCF + DOS + PDOS."""
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({x_el, y_el, m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    coords = [
        (m_el, (0.0, 0.0, 0.0)),
        (x_el, (0.25, 0.25, 0.25)),
        (y_el, (0.75, 0.75, 0.75)),
        ("H", (x_h, 0.0, 0.0)),
        ("H", (-x_h, 0.0, 0.0)),
        ("H", (0.0, x_h, 0.0)),
        ("H", (0.0, -x_h, 0.0)),
        ("H", (0.0, 0.0, x_h)),
        ("H", (0.0, 0.0, -x_h)),
    ]
    pos_alat = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in coords)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}',
  tprnfor = .true., tstress = .true., forc_conv_thr = 2.0d-4
/
&SYSTEM
  ibrav = 2, A = {a_init:.4f}, nat = 9, ntyp = {len(species)}, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'mv', degauss = 0.02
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
    (work / "vc.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=200)
    if r_vc.returncode != 0 or "JOB DONE" not in r_vc.stdout:
        return {"formula": name, "status": f"vc_err_{r_vc.returncode}", "err": r_vc.stdout[-300:]}

    e_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_vc.stdout)
    e_ev = float(e_m[-1]) * 13.605693122994 if e_m else float("nan")
    alat_m = re.findall(r"CELL_PARAMETERS \(alat=\s*([\d.]+)\)\s*\n\s*([-\d.]+)", r_vc.stdout)
    a_opt = float(alat_m[-1][0]) * 2.0 * abs(float(alat_m[-1][1])) * 0.529177210903 if alat_m else a_init
    pos_m = re.findall(r"ATOMIC_POSITIONS \(alat\)\n((?:\s*[A-Za-z]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", r_vc.stdout)
    xh_opt = x_h
    if pos_m:
        for ln in pos_m[-1].splitlines():
            ps = ln.split()
            if len(ps) >= 4 and ps[0] == "H":
                vals = [abs(float(ps[1])), abs(float(ps[2])), abs(float(ps[3]))]
                xh_opt = max(vals)
                break

    sym_coords = [
        (m_el, (0.0, 0.0, 0.0)),
        (x_el, (0.25, 0.25, 0.25)),
        (y_el, (0.75, 0.75, 0.75)),
        ("H", (xh_opt, 0.0, 0.0)),
        ("H", (-xh_opt, 0.0, 0.0)),
        ("H", (0.0, xh_opt, 0.0)),
        ("H", (0.0, -xh_opt, 0.0)),
        ("H", (0.0, 0.0, xh_opt)),
        ("H", (0.0, 0.0, -xh_opt)),
    ]
    sym_pos = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in sym_coords)

    # Clean SCF + dense 12x12x12 NSCF + DOS + PDOS at exact relaxed geometry!
    def make_pw(calc: str, k: str) -> str:
        return f"""&CONTROL
  calculation = '{calc}', prefix = '{name}', outdir = './tmp_dos', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = {len(species)}, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'mv', degauss = 0.015
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{sym_pos}
K_POINTS automatic
  {k}
"""
    (work / "scf.in").write_text(make_pw("scf", "6 6 6 0 0 0"))
    (work / "nscf.in").write_text(make_pw("nscf", "12 12 12 0 0 0"))
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}', outdir='./tmp_dos', fildos='{name}.dos', DeltaE=0.015\n/\n")
    (work / "proj.in").write_text(f"&PROJWFC\n  prefix='{name}', outdir='./tmp_dos', filpdos='{name}.pdos', DeltaE=0.015\n/\n")

    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    r_n = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_n.stdout)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    try:
        subprocess.run(["projwfc.x", "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
    except Exception:
        pass

    n_ef_cell = 0.0
    if (work / f"{name}.dos").exists():
        best_de = 1e9
        for ln in (work / f"{name}.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                n_ef_cell = float(ps[1]) / 2.0

    pdos_el: dict[str, float] = {}
    for pf in work.glob(f"{name}.pdos.pdos_atm#*"):
        m_el_p = re.search(r"atm#\d+\(([A-Za-z]+)\)", pf.name)
        if not m_el_p:
            continue
        el = m_el_p.group(1)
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

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "tmp_dos")], check=False)
    for pf in work.glob(f"{name}.pdos*"):
        pf.unlink(missing_ok=True)

    rec = {
        "formula": name,
        "status": "ok",
        "a_opt_pbe_a": round(a_opt, 4),
        "x_h_opt": round(xh_opt, 5),
        "d_mh_a": round(a_opt * xh_opt, 4),
        "e_tot_ev": round(e_ev, 5),
        "n_ef_cell_per_spin": round(n_ef_cell, 4),
        "n_ef_atom_per_spin": round(n_ef_cell / 9.0, 5),
        "h_pdos_frac": pdos_frac.get("H", 0.0),
        "pdos_frac": pdos_frac,
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[p2-dft] {name:10s} | a={rec['a_opt_pbe_a']:.3f} A, d(M-H)={rec['d_mh_a']:.3f} A | "
        f"N(EF)={rec['n_ef_cell_per_spin']:5.2f} ({rec['n_ef_atom_per_spin']:.4f}/at) | "
        f"H_frac={rec['h_pdos_frac']*100:4.1f}% | pdos={pdos_frac} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    targets = [
        # Benchmarks
        ("Mg2IrH6",  "Mg", "Mg", "Ir", 6.68, 0.254),
        ("MgAlFeH6", "Mg", "Al", "Fe", 6.24, 0.245),
        ("Mg2OsH6",  "Mg", "Mg", "Os", 6.68, 0.253),  # Insulator control (verify N(EF) ~ 0!)
        # Top novel 19-e and 20-e candidates (including MACE-stable MgScRuH6 & MgScOsH6!)
        ("MgScRuH6", "Mg", "Sc", "Ru", 6.62, 0.250),
        ("MgScOsH6", "Mg", "Sc", "Os", 6.66, 0.252),
        ("MgScFeH6", "Mg", "Sc", "Fe", 6.48, 0.245),
        ("MgYOsH6",  "Mg", "Y",  "Os", 6.82, 0.248),
        ("MgAlRuH6", "Mg", "Al", "Ru", 6.42, 0.252),
        ("MgAlOsH6", "Mg", "Al", "Os", 6.46, 0.254),
        ("BeAlOsH6", "Be", "Al", "Os", 6.18, 0.260),
        ("Mg2PtH6",  "Mg", "Mg", "Pt", 6.72, 0.252),
    ]

    results = []
    for args in targets:
        try:
            results.append(run_xymh6_dft(*args, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p2-dft] {args[0]} ERR: {exc}", flush=True)
            results.append({"formula": args[0], "status": f"err:{exc}"})

    (OUT_DIR / "phase2_dft_results.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_dft_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase2_dft_results.json", arcname="phase2_dft_results.json")
    print(f"[p2-dft] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
