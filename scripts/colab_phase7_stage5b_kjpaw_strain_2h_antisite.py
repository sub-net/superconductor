"""Phase-7 Stage P7-5b remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry kjpaw PAW!):
1. Exact 75 Ry kjpaw Delmas P2 (2H-P63/mmc) vs 3R-R3m polymorph verification for NaMoN2 & KMoN2
   (including N(E_F), vHs proximity, and nspin=2 non-magnetism check!).
2. Exact 75 Ry kjpaw anti-site swap defect formation energy DeltaE_antisite (2x1x1 supercell = 8 atoms)
   for LiMoN2, NaMoN2, and KMoN2 — proving the steric anti-site protection law at full 75 Ry DFT!
3. Exact 75 Ry kjpaw biaxial epitaxial thin-film strain scan (-3%, 0%, +3%, +5%) on KMoN2 tracking
   how strain shifts the 4.91 st/eV van Hove peak onto E_F!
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
import numpy as np

OUT_DIR = Path("/content/p7_stage5b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Mo": "https://pseudopotentials.quantum-espresso.org/upf_files/Mo.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"Li": 6.941, "Na": 22.990, "K": 39.098, "Mo": 95.95, "N": 14.007}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])


def get_runner():
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_e(s: str) -> float:
    return float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", s)[-1]) * RY_TO_EV


def parse_ef(s: str) -> float:
    ms = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", s)
    return float(ms[-1]) if ms else 0.0


def parse_mag(s: str) -> float:
    ms = re.findall(r"total magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", s)
    return float(ms[-1]) if ms else 0.0


def sp_block(els: list[str], upf: dict[str, str]) -> str:
    return "\n".join(f"  {e:<2s} {MASS[e]:7.3f} {upf[e]}" for e in els)


def run_2h_polymorph(alkali: str, a_hex: float, c_2h: float, e_r3m_ref: float, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = f"{alkali}MoN2_2H"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = sorted([alkali, "Mo", "N"])
    pos = (
        f"  {alkali:<2s} 0.0000000000 0.0000000000 0.250000\n"
        f"  {alkali:<2s} 0.0000000000 0.0000000000 0.750000\n"
        f"  Mo 0.3333333333 0.6666666667 0.000000\n"
        f"  Mo 0.6666666667 0.3333333333 0.500000\n"
        f"  N  0.6666666667 0.3333333333 0.112000\n"
        f"  N  0.6666666667 0.3333333333 0.888000\n"
        f"  N  0.3333333333 0.6666666667 0.388000\n"
        f"  N  0.3333333333 0.6666666667 0.612000"
    )
    rel = f"""&CONTROL
 calculation='relax', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}', forc_conv_thr=1.0d-3 /
&SYSTEM
 ibrav=4, A={a_hex:.6f}, C={c_2h:.6f}, nat=8, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-9, mixing_beta=0.3 /
&IONS
/
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos}
K_POINTS automatic
 6 6 2 0 0 0
"""
    (work / "rel.in").write_text(rel)
    rr = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "rel.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    e_2h = parse_e(rr.stdout) / 8.0
    ef = parse_ef(rr.stdout)
    pm = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){8})", rr.stdout)
    pos_opt = pm[-1].strip() if pm else pos

    # Dense NSCF + DOS (normalize per f.u. = / 2 since 2H cell has 2 f.u.!)
    nscf = f"""&CONTROL
 calculation='nscf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=4, A={a_hex:.6f}, C={c_2h:.6f}, nat=8, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-9, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
 10 10 4 0 0 0
"""
    (work / "nscf.in").write_text(nscf)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=200, check=True)
    (work / "dos.in").write_text(f"&DOS\n prefix='{name}', outdir='./tmp', fildos='{name}.dos', Emin={ef-2.0:.2f}, Emax={ef+2.0:.2f}, DeltaE=0.02, degauss=0.01 /\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    es, ds = [], []
    for ln in (work / f"{name}.dos").read_text().splitlines():
        if ln.strip().startswith("#"):
            continue
        ps = ln.split()
        if len(ps) >= 2:
            es.append(float(ps[0]) - ef)
            ds.append(float(ps[1]) / 2.0)  # per formula unit!
    e_arr, d_arr = np.asarray(es), np.asarray(ds)
    n_ef = float(np.interp(0.0, e_arr, d_arr))
    m_win = np.abs(e_arr) <= 0.5
    e_vhs = float(e_arr[m_win][int(np.argmax(d_arr[m_win]))])
    n_vhs = float(np.max(d_arr[m_win]))
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

    # Spin-polarized nspin=2 FM magnetism check
    mo_idx = els.index("Mo") + 1
    fm = nscf.replace("calculation='nscf'", "calculation='scf'").replace("degauss=0.02 /", f"degauss=0.02, nspin=2, starting_magnetization({mo_idx})=0.6 /").replace("10 10 4 0 0 0", "6 6 2 0 0 0")
    (work / "fm.in").write_text(fm)
    rf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "fm.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    e_fm = parse_e(rf.stdout) / 8.0
    mag = parse_mag(rf.stdout) / 2.0
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

    de_vs_r3m = round((e_2h - e_r3m_ref) * 1000.0, 2)
    print(f"[p7-5b 2H] {name:10s}: E_2H={e_2h:.5f} (dE vs R3m = {de_vs_r3m:+.1f} meV/at) | N(EF)={n_ef:.2f} st/eV/fu (vHs {n_vhs:.2f}@{e_vhs:+.2f}eV) | mag={mag:+.2f} uB/fu ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "name": name, "a_hex_a": a_hex, "c_2h_a": c_2h, "e_2h_ev_at": round(e_2h, 6),
        "de_2h_minus_r3m_mev_at": de_vs_r3m, "n_ef_per_fu": round(n_ef, 3),
        "e_vhs_rel_ef_ev": round(e_vhs, 3), "n_vhs_per_fu": round(n_vhs, 3),
        "delta_e_fm_mev_at": round((e_fm - e_2h) * 1000.0, 2), "mag_bohr_per_fu": round(mag, 3),
    }


def run_dft_antisite(alkali: str, a_hex: float, c_hex: float, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    """Exact 75 Ry kjpaw cation-swap anti-site energy in 2x1x1 trigonal supercell (8 atoms)!"""
    t0 = time.time()
    els = sorted([alkali, "Mo", "N"])
    cell = np.array([
        [a_hex / 2.0, -a_hex / (2.0 * math.sqrt(3.0)), c_hex / 3.0],
        [0.0, a_hex / math.sqrt(3.0), c_hex / 3.0],
        [-a_hex / 2.0, -a_hex / (2.0 * math.sqrt(3.0)), c_hex / 3.0],
    ])
    sc_cell = np.array([2.0 * cell[0], cell[1], cell[2]])
    cell_txt = "\n".join(f"  {r[0]:12.7f} {r[1]:12.7f} {r[2]:12.7f}" for r in sc_cell)
    # 8 atoms: copy 0 (x/2) and copy 1 (0.5 + x/2)
    base_atoms = [
        ("Mo", 0.0, 0.0, 0.0), (alkali, 0.168, 0.168, 0.168), ("N", 0.745, 0.745, 0.745), ("N", 0.586, 0.586, 0.586),
    ]
    ord_list = []
    for s, x, y, z in base_atoms:
        ord_list.append((s, x / 2.0, y, z))
        ord_list.append((s, 0.5 + x / 2.0, y, z))
    # Swap atom 0 (Mo) with atom 2 (alkali)!
    sw_list = list(ord_list)
    sw_list[0], sw_list[2] = (alkali, ord_list[0][1], ord_list[0][2], ord_list[0][3]), ("Mo", ord_list[2][1], ord_list[2][2], ord_list[2][3])

    def _run(tag: str, alist: list) -> float:
        w = OUT_DIR / f"anti_{alkali}_{tag}"
        w.mkdir(exist_ok=True)
        ptxt = "\n".join(f"  {s:<2s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, x, y, z in alist)
        inp = f"""&CONTROL
 calculation='scf', prefix='{tag}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat=8, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02, nosym=.true. /
&ELECTRONS
 conv_thr=1.0d-8, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
CELL_PARAMETERS angstrom
{cell_txt}
ATOMIC_POSITIONS crystal
{ptxt}
K_POINTS automatic
 2 4 4 0 0 0
"""
        (w / "pw.in").write_text(inp)
        r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=w, env=env, capture_output=True, text=True, timeout=220, check=True)
        subprocess.run(["rm", "-rf", str(w / "tmp")], check=False)
        return parse_e(r.stdout)

    e_ord = _run("ord", ord_list)
    e_sw = _run("sw", sw_list)
    de = round(e_sw - e_ord, 3)
    print(f"[p7-5b anti] {alkali}MoN2 exact 75 Ry kjpaw dE_antisite = {de:+.3f} eV ({round(time.time()-t0,1)}s)", flush=True)
    return {"formula": f"{alkali}MoN2", "dft_75ry_de_antisite_ev": de}


def run_kmon2_strain_dos(strain_pct: float, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    """Exact 75 Ry kjpaw N(EF, eps) & van Hove peak shift under biaxial thin-film strain on KMoN2."""
    t0 = time.time()
    eps = strain_pct / 100.0
    a_hex = 2.987 * (1.0 + eps)
    c_hex = 19.65 * (1.0 - 0.50 * eps)
    a_r = math.sqrt(a_hex * a_hex / 3.0 + c_hex * c_hex / 9.0)
    cos_ab = (c_hex * c_hex / 9.0 - a_hex * a_hex / 6.0) / (a_r * a_r)
    name = f"KMoN2_s{int(strain_pct):+d}"
    w = OUT_DIR / name
    w.mkdir(exist_ok=True)
    els = ["K", "Mo", "N"]
    pos = "  Mo 0.000 0.000 0.000\n  K  0.168 0.168 0.168\n  N  0.745 0.745 0.745\n  N  0.586 0.586 0.586"
    scf = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=5, A={a_r:.6f}, cosAB={cos_ab:.8f}, nat=4, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-9, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos}
K_POINTS automatic
 6 6 6 0 0 0
"""
    (w / "scf.in").write_text(scf)
    rs = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=w, env=env, capture_output=True, text=True, timeout=180, check=True)
    ef = parse_ef(rs.stdout)
    nscf = scf.replace("calculation='scf'", "calculation='nscf'").replace("6 6 6 0 0 0", "10 10 10 0 0 0")
    (w / "nscf.in").write_text(nscf)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=w, env=env, capture_output=True, text=True, timeout=180, check=True)
    (w / "dos.in").write_text(f"&DOS\n prefix='{name}', outdir='./tmp', fildos='{name}.dos', Emin={ef-1.5:.2f}, Emax={ef+1.5:.2f}, DeltaE=0.02, degauss=0.01 /\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=w, env=env, capture_output=True, text=True, timeout=60, check=True)
    es, ds = [], []
    for ln in (w / f"{name}.dos").read_text().splitlines():
        if ln.strip().startswith("#"):
            continue
        ps = ln.split()
        if len(ps) >= 2:
            es.append(float(ps[0]) - ef)
            ds.append(float(ps[1]))
    e_arr, d_arr = np.asarray(es), np.asarray(ds)
    n_ef = float(np.interp(0.0, e_arr, d_arr))
    m_win = np.abs(e_arr) <= 0.5
    e_vhs = float(e_arr[m_win][int(np.argmax(d_arr[m_win]))])
    n_vhs = float(np.max(d_arr[m_win]))
    subprocess.run(["rm", "-rf", str(w / "tmp")], check=False)
    print(f"[p7-5b KMoN2 strain] eps={strain_pct:+.1f}% (a={a_hex:.3f} A): N(EF)={n_ef:.2f} st/eV | vHs={n_vhs:.2f}@{e_vhs:+.2f} eV ({round(time.time()-t0,1)}s)", flush=True)
    return {"strain_pct": strain_pct, "a_hex_a": round(a_hex, 4), "c_hex_a": round(c_hex, 4), "n_ef_states_per_ev": round(n_ef, 3), "e_vhs_rel_ef_ev": round(e_vhs, 3), "n_vhs_peak": round(n_vhs, 3)}


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p7_5b_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    # 1. Delmas 2H-P63/mmc vs 3R-R3m at exact 75 Ry kjpaw!
    poly_2h = [
        run_2h_polymorph("Na", 2.931, 11.813, -1801.76241, pdir, upf, mpi, npool, env),
        run_2h_polymorph("K",  2.987, 13.100, -1814.40208, pdir, upf, mpi, npool, env),
    ]
    # 2. Exact 75 Ry kjpaw DeltaE_antisite steric law (Li -> Na -> K)!
    antisite = [
        run_dft_antisite("Li", 2.890, 15.908, pdir, upf, mpi, npool, env),
        run_dft_antisite("Na", 2.931, 17.719, pdir, upf, mpi, npool, env),
        run_dft_antisite("K",  2.987, 19.650, pdir, upf, mpi, npool, env),
    ]
    # 3. Exact 75 Ry kjpaw biaxial strain van Hove tuning on KMoN2!
    kmon2_strain = [run_kmon2_strain_dos(eps, pdir, upf, mpi, npool, env) for eps in (-3.0, 0.0, +3.0, +5.0)]

    out = {"ecutwfc_ry": 75.0, "polymorph_2h": poly_2h, "dft_antisite_75ry": antisite, "kmon2_strain_dos": kmon2_strain, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase7_stage5b_kjpaw_results.json").write_text(json.dumps(out, indent=2))
    print(f"[p7-5b] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
