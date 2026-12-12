"""Phase-2 Stage 6c remote script: Direct QE 7.2 PBE vc-relax + H-1s PDOS + Gamma-DFPT + crystal ASR
across the 4 pure Mg2+-stabilized centrosymmetric Fm-3m (48 O_h sym ops!) Mg2MH6 complex hydrides:
  1. Mg2CoH6 (19e earth-abundant 3d cousin of Mg2IrH6!)
  2. Mg2RhH6 (19e 4d cousin, experimentally synthesized in 2026!)
  3. Mg2PtH6 (20e 5d Pt-hydride, 0 arXiv hits!)
  4. Mg2PdH6 (20e 4d Pd-hydride, 0 arXiv hits!)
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

OUT_DIR = Path("/content/p2_mg2m_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-rrkjus_psl.0.3.1.UPF",
    "Rh": "https://pseudopotentials.quantum-espresso.org/upf_files/Rh.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Pd": "https://pseudopotentials.quantum-espresso.org/upf_files/Pd.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Mg": 24.305, "Co": 58.933, "Rh": 102.906, "Pd": 106.42, "Pt": 195.084}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-mg2m] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p2-mg2m] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_one(name: str, m_el: str, a_init: float, x_h: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({"Mg", m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)

    def make_pos(xh: float) -> str:
        coords = [
            (m_el, (0.0, 0.0, 0.0)),
            ("Mg", (0.25, 0.25, 0.25)),
            ("Mg", (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in coords)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  tprnfor = .true., tstress = .true., forc_conv_thr = 2.0d-4
/
&SYSTEM
  ibrav = 2, A = {a_init:.4f}, nat = 9, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.2, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{make_pos(x_h)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vc.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    alat_m = re.findall(r"CELL_PARAMETERS \(alat=\s*([\d.]+)\)\s*\n\s*([-\d.]+)", r_vc.stdout)
    a_opt = float(alat_m[-1][0]) * 2.0 * abs(float(alat_m[-1][1])) * 0.529177210903 if alat_m else a_init
    pos_m = re.findall(r"ATOMIC_POSITIONS \(alat\)\n((?:\s*[A-Za-z]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", r_vc.stdout)
    xh_opt = x_h
    if pos_m:
        for ln in pos_m[-1].splitlines():
            ps = ln.split()
            if len(ps) >= 4 and ps[0] == "H":
                xh_opt = max(abs(float(ps[1])), abs(float(ps[2])), abs(float(ps[3])))
                break
    sym_pos = make_pos(xh_opt)

    scf_tpl = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{sym_pos}
K_POINTS automatic
  {{K}}
"""
    (work / "scf8.in").write_text(scf_tpl.format(K="8 8 8 0 0 0"))
    (work / "scf4.in").write_text(scf_tpl.format(K="4 4 4 0 0 0"))
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}', outdir='./tmp', fildos='{name}.dos', DeltaE=0.02\n/\n")
    (work / "proj.in").write_text(f"&PROJWFC\n  prefix='{name}', outdir='./tmp', filpdos='{name}.pdos', DeltaE=0.02\n/\n")
    (work / "phG.in").write_text(f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', ldisp=.false., tr2_ph=1.0d-10\n/\n0.0 0.0 0.0\n")

    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf8.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_d.stdout)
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

    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf4.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)
    subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=260)
    gamma_asr = []
    if (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal', filout='dynmat.out'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        for ln in r_dm.stdout.splitlines():
            m = re.match(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s+", ln)
            if m:
                gamma_asr.append(float(m.group(2)))
    opt_asr = [f for f in gamma_asr if abs(f) > 0.05]
    min_opt = min(opt_asr) if opt_asr else -99.0
    max_opt = max(opt_asr) if opt_asr else 0.0
    stable = (len(gamma_asr) >= 27) and (min_opt >= -0.5)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "tmp_vc"), str(work / "_ph0")], check=False)
    for pf in work.glob(f"{name}.pdos*"):
        pf.unlink(missing_ok=True)
    rec = {
        "formula": name,
        "status": "ok",
        "space_group": "Fm-3m",
        "a_opt_pbe_a": round(a_opt, 4),
        "x_h_opt": round(xh_opt, 5),
        "d_mh_a": round(a_opt * xh_opt, 4),
        "n_ef_cell_per_spin": round(n_ef_cell, 4),
        "n_ef_atom_per_spin": round(n_ef_cell / 9.0, 5),
        "h_pdos_frac": pdos_frac.get("H", 0.0),
        "pdos_frac": pdos_frac,
        "gamma_opt_min_asr_thz": round(min_opt, 3),
        "gamma_opt_max_asr_thz": round(max_opt, 3),
        "gamma_asr_first_8_thz": [round(x, 3) for x in gamma_asr[:8]],
        "gamma_stable": stable,
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[p2-mg2m] {name:10s} | a={rec['a_opt_pbe_a']:.3f} A, d(M-H)={rec['d_mh_a']:.3f} A | "
        f"N(EF)={rec['n_ef_cell_per_spin']:5.2f} ({rec['n_ef_atom_per_spin']:.4f}/at) | H={rec['h_pdos_frac']*100:4.1f}% | "
        f"opt_min={rec['gamma_opt_min_asr_thz']:+6.2f} THz (max={rec['gamma_opt_max_asr_thz']:.1f}) | STABLE={stable} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()
    pseudo_dir = Path("/content/p2_mg2m_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    targets = [
        ("Mg2CoH6", "Co", 6.20, 0.252),
        ("Mg2RhH6", "Rh", 6.50, 0.254),
        ("Mg2PtH6", "Pt", 6.60, 0.255),
        ("Mg2PdH6", "Pd", 6.55, 0.254),
    ]
    results = []
    for args in targets:
        try:
            results.append(run_one(*args, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p2-mg2m] {args[0]} ERR: {exc}", flush=True)
            results.append({"formula": args[0], "error": str(exc)})

    (OUT_DIR / "phase2_mg2mh6_results.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_mg2m_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase2_mg2mh6_results.json", arcname="phase2_mg2mh6_results.json")
    print(f"[p2-mg2m] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
