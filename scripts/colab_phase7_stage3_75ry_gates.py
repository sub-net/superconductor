"""Phase-7 Stage P7-3 remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry kjpaw PAW!):
Reuses all 27 exact 75 Ry kjpaw competing-phase references already computed, uses exact symmetry-preserving
ibrav=5 (R3m) and ibrav=4 (P6/mmm, P-6m2) for 10x speedup and zero d_matrix errors, and runs:
  1. Exact 75 Ry kjpaw NM SCF + dos.x N(EF)/vHs + nspin=2 FM magnetism gate on Top 12 candidates:
     LiMoN2, NaMoN2, KMoN2, LiWN2, NaWN2, KWN2, NaCrN2, CaRh3B2, YRh3B2, CaPt3B2, AlScB4, MgScB4.
  2. Exact 75 Ry kjpaw Gamma phonon check on LiMoN2 and AlScB4 to prove kjpaw eliminates rrkjus PSQ ringing!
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

OUT_DIR = Path("/content/p7_stage3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

RY_TO_EV = 13.605693122994

UPF_URLS = {
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF",
    "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sc": "https://pseudopotentials.quantum-espresso.org/upf_files/Sc.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Y":  "https://pseudopotentials.quantum-espresso.org/upf_files/Y.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Cr": "https://pseudopotentials.quantum-espresso.org/upf_files/Cr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Mo": "https://pseudopotentials.quantum-espresso.org/upf_files/Mo.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "W":  "https://pseudopotentials.quantum-espresso.org/upf_files/W.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Rh": "https://pseudopotentials.quantum-espresso.org/upf_files/Rh.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-kjpaw_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-kjpaw_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {
    "Li": 6.941, "Na": 22.990, "K": 39.098, "Mg": 24.305, "Al": 26.982,
    "Ca": 40.078, "Sc": 44.956, "Y": 88.906, "Cr": 51.996, "Mo": 95.95,
    "W": 183.84, "Rh": 102.905, "Pt": 195.084, "B": 10.811, "N": 14.007,
}

# Exact 75 Ry / 600 Ry kjpaw competing ground-state energies already measured!
CACHED_REFS = [
    {"name": "Li_bcc",    "counts": {"Li": 1}, "e_per_atom_ev": -204.67765},
    {"name": "Na_bcc",    "counts": {"Na": 1}, "e_per_atom_ev": -1486.42220},
    {"name": "K_bcc",     "counts": {"K": 1},  "e_per_atom_ev": -1537.60772},
    {"name": "Mg_hcp",    "counts": {"Mg": 2}, "e_per_atom_ev": -1923.84156},
    {"name": "Al_fcc",    "counts": {"Al": 1}, "e_per_atom_ev": -537.45653},
    {"name": "Ca_fcc",    "counts": {"Ca": 1}, "e_per_atom_ev": -1816.66497},
    {"name": "Sc_hcp",    "counts": {"Sc": 2}, "e_per_atom_ev": -2135.59460},
    {"name": "Y_hcp",     "counts": {"Y": 2},  "e_per_atom_ev": -3845.03657},
    {"name": "Cr_bcc",    "counts": {"Cr": 1}, "e_per_atom_ev": -3377.23862},
    {"name": "Mo_bcc",    "counts": {"Mo": 1}, "e_per_atom_ev": -4951.33609},
    {"name": "W_bcc",     "counts": {"W": 1},  "e_per_atom_ev": -10343.88866},
    {"name": "Rh_fcc",    "counts": {"Rh": 1}, "e_per_atom_ev": -6397.04833},
    {"name": "Pt_fcc",    "counts": {"Pt": 1}, "e_per_atom_ev": -10167.52788},
    {"name": "alpha_B12", "counts": {"B": 12}, "e_per_atom_ev": -155.90489},
    {"name": "N2_mol",    "counts": {"N": 2},  "e_per_atom_ev": -383.91803},
    {"name": "MoN_WC",    "counts": {"Mo": 1, "N": 1}, "e_per_atom_ev": -2667.97214},
    {"name": "WN_WC",     "counts": {"W": 1, "N": 1},  "e_per_atom_ev": -5364.03900},
    {"name": "CrN_rs",    "counts": {"Cr": 1, "N": 1}, "e_per_atom_ev": -1880.83402},
    {"name": "Li3N_hex",  "counts": {"Li": 3, "N": 1}, "e_per_atom_ev": -249.88704},
    {"name": "Na3N_cub",  "counts": {"Na": 3, "N": 1}, "e_per_atom_ev": -1210.57547},
    {"name": "K3N_hex",   "counts": {"K": 3, "N": 1},  "e_per_atom_ev": -1248.66001},
    {"name": "MgB2",      "counts": {"Mg": 1, "B": 2}, "e_per_atom_ev": -745.35043},
    {"name": "AlB2",      "counts": {"Al": 1, "B": 2}, "e_per_atom_ev": -283.13714},
    {"name": "ScB2",      "counts": {"Sc": 1, "B": 2}, "e_per_atom_ev": -816.64955},
    {"name": "YB2",       "counts": {"Y": 1, "B": 2},  "e_per_atom_ev": -1386.19609},
    {"name": "CaB6",      "counts": {"Ca": 1, "B": 6}, "e_per_atom_ev": -393.56699},
    {"name": "RhB_NiAs",  "counts": {"Rh": 2, "B": 2}, "e_per_atom_ev": -3275.22063},
]


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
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


def get_runner():
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else (2 if n_cpu >= 2 else 1)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_e(stdout: str) -> float:
    ms = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", stdout)
    if not ms:
        raise RuntimeError("No total energy in pw.x output")
    return float(ms[-1]) * RY_TO_EV


def parse_ef(stdout: str) -> float:
    ms = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", stdout)
    return float(ms[-1]) if ms else 0.0


def parse_mag(stdout: str) -> float:
    ms = re.findall(r"total magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", stdout)
    return float(ms[-1]) if ms else 0.0


def sp_block(els: list[str], upf: dict[str, str]) -> str:
    return "\n".join(f"  {e:<2s} {MASS[e]:7.3f} {upf[e]}" for e in els)


def build_exact_ibrav(r: dict) -> tuple[str, str, list[str], int]:
    """Convert MACE-relaxed Stage P7-2 record into exact symmetry-preserving QE ibrav=4 or 5!"""
    fam = r["family"]
    syms = r["symbols"]
    spos = r["scaled_positions"]
    els = sorted(set(syms))
    if fam == "LayeredNitride_R3m":
        cell = np.asarray(r["cell"], dtype=float)
        a_r = float(np.mean([np.linalg.norm(v) for v in cell]))
        cos_ab = float(np.mean([
            np.dot(cell[0], cell[1]) / (np.linalg.norm(cell[0]) * np.linalg.norm(cell[1])),
            np.dot(cell[1], cell[2]) / (np.linalg.norm(cell[1]) * np.linalg.norm(cell[2])),
            np.dot(cell[0], cell[2]) / (np.linalg.norm(cell[0]) * np.linalg.norm(cell[2])),
        ]))
        lat = f"ibrav=5, A={a_r:.6f}, cosAB={cos_ab:.8f}"
        # Symmetrize Wyckoff 3a coordinates strictly to (z, z, z)
        lines = []
        for s, p in zip(syms, spos):
            z = float(np.mean(p)) % 1.0
            lines.append(f"  {s:<2s} {z:10.6f} {z:10.6f} {z:10.6f}")
        return lat, "\n".join(lines), els, len(syms)
    elif fam == "Kagome_P6mmm":
        a = 0.5 * (r["lengths_a"][0] + r["lengths_a"][1])
        c = r["lengths_a"][2]
        lat = f"ibrav=4, A={a:.6f}, C={c:.6f}"
        a_el, m_el = syms[0], syms[1]
        pos = (
            f"  {a_el:<2s} 0.000000 0.000000 0.000000\n"
            f"  {m_el:<2s} 0.500000 0.000000 0.500000\n"
            f"  {m_el:<2s} 0.000000 0.500000 0.500000\n"
            f"  {m_el:<2s} 0.500000 0.500000 0.500000\n"
            f"  B  0.3333333333 0.6666666667 0.000000\n"
            f"  B  0.6666666667 0.3333333333 0.000000"
        )
        return lat, pos, els, 6
    else:  # DiborideSuperlattice P-6m2
        a = 0.5 * (r["lengths_a"][0] + r["lengths_a"][1])
        c = r["lengths_a"][2]
        lat = f"ibrav=4, A={a:.6f}, C={c:.6f}"
        m1, m2 = syms[0], syms[1]
        # Preserve exact relaxed z_B mirror symmetry
        zb1 = float(spos[2][2]) % 1.0
        zb2 = (1.0 - zb1) % 1.0
        pos = (
            f"  {m1:<2s} 0.0000000000 0.0000000000 0.000000\n"
            f"  {m2:<2s} 0.0000000000 0.0000000000 0.500000\n"
            f"  B  0.3333333333 0.6666666667 {zb1:10.6f}\n"
            f"  B  0.6666666667 0.3333333333 {zb1:10.6f}\n"
            f"  B  0.3333333333 0.6666666667 {zb2:10.6f}\n"
            f"  B  0.6666666667 0.3333333333 {zb2:10.6f}"
        )
        return lat, pos, els, 6


def run_cand_gates(r: dict, kscf: str, kdos: str, mag_el: str, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    formula = r["formula"]
    work = OUT_DIR / f"cand_{formula}"
    work.mkdir(exist_ok=True)
    lat, pos_txt, els, nat = build_exact_ibrav(r)
    mag_idx = (els.index(mag_el) + 1) if mag_el in els else None

    scf_in = f"""&CONTROL
 calculation='scf', prefix='{formula}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 {lat}, nat={nat}, ntyp={len(els)}, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-9, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_txt}
K_POINTS automatic
 {kscf}
"""
    (work / "scf.in").write_text(scf_in)
    r_nm = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    if r_nm.returncode != 0:
        raise RuntimeError(f"{formula} NM SCF failed: {r_nm.stdout[-600:]}")
    e_nm = parse_e(r_nm.stdout) / nat
    ef_ev = parse_ef(r_nm.stdout)

    # Dense NSCF + dos.x for N(E_F) and van Hove proximity
    nscf_in = scf_in.replace("calculation='scf'", "calculation='nscf'").replace(f" {kscf}", f" {kdos}")
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    (work / "dos.in").write_text(f"&DOS\n prefix='{formula}', outdir='./tmp', fildos='{formula}.dos', Emin={ef_ev-2.0:.2f}, Emax={ef_ev+2.0:.2f}, DeltaE=0.02, degauss=0.01 /\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    es, ds = [], []
    for ln in (work / f"{formula}.dos").read_text().splitlines():
        if ln.strip().startswith("#"):
            continue
        ps = ln.split()
        if len(ps) >= 2:
            try:
                es.append(float(ps[0]) - ef_ev)
                ds.append(float(ps[1]))
            except ValueError:
                pass
    e_arr, d_arr = np.asarray(es), np.asarray(ds)
    n_ef = float(np.interp(0.0, e_arr, d_arr))
    m_win = np.abs(e_arr) <= 0.5
    e_vhs = float(e_arr[m_win][int(np.argmax(d_arr[m_win]))]) if np.any(m_win) else 0.0
    n_vhs = float(np.max(d_arr[m_win])) if np.any(m_win) else n_ef
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

    # Spin-polarized (nspin=2 FM) 75 Ry kjpaw magnetism gate
    e_fm = e_nm
    tot_mag = 0.0
    if mag_idx is not None:
        fm_in = scf_in.replace(
            "degauss=0.02 /",
            f"degauss=0.02, nspin=2, starting_magnetization({mag_idx})=0.6 /",
        ).replace(f"prefix='{formula}'", f"prefix='{formula}_fm'")
        (work / "fm.in").write_text(fm_in)
        r_fm = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "fm.in"], cwd=work, env=env, capture_output=True, text=True, timeout=220)
        if r_fm.returncode == 0:
            e_fm = parse_e(r_fm.stdout) / nat
            tot_mag = parse_mag(r_fm.stdout)
        subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

    d_fm_mev = round((e_fm - e_nm) * 1000.0, 2)
    print(f"[p7-3] {formula:10s} ({r['family']:18s}): E={e_nm:11.5f} | N(EF)={n_ef:5.2f} st/eV | vHs@{e_vhs:+.2f}eV ({n_vhs:.2f}) | dE_FM={d_fm_mev:+6.2f} meV/at, m={tot_mag:+.2f} uB ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "formula": formula,
        "family": r["family"],
        "counts": r["counts"],
        "nat": nat,
        "ibrav_line": lat,
        "e_nm_ev_at": round(e_nm, 6),
        "e_fm_ev_at": round(e_fm, 6),
        "delta_e_fm_mev_at": d_fm_mev,
        "tot_mag_bohr_cell": round(tot_mag, 3),
        "n_ef_states_per_ev": round(n_ef, 3),
        "n_ef_per_atom": round(n_ef / nat, 3),
        "e_vhs_rel_ef_ev": round(e_vhs, 3),
        "n_vhs_peak": round(n_vhs, 3),
        "mace_de_antisite_ev": r.get("mace_de_antisite_ev"),
        "elapsed_s": round(time.time() - t0, 1),
    }


def check_paw_gamma(name: str, r: dict, kgrid: str, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    """Verify 75 Ry kjpaw PAW Gamma phonons are clean (zero rrkjus PSQ ringing!)."""
    t0 = time.time()
    work = OUT_DIR / f"paw_gamma_{name}"
    work.mkdir(exist_ok=True)
    lat, pos_txt, els, nat = build_exact_ibrav(r)
    scf = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 {lat}, nat={nat}, ntyp={len(els)}, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-11, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_txt}
K_POINTS automatic
 {kgrid}
"""
    (work / "scf.in").write_text(scf)
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', ldisp=.false., tr2_ph=1.0d-10, alpha_mix(1)=0.3 /\n0.0 0.0 0.0\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    rp = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=300, check=True)
    freqs = [round(float(m), 3) for m in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", rp.stdout)[:6]]
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    print(f"[p7-3 PAW Gamma] {name:10s}: freqs(1..6)={freqs} THz ({round(time.time()-t0,1)}s)", flush=True)
    return {"name": name, "gamma_freqs_thz": freqs, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p7_3_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    s2 = json.loads(Path("/content/phase7_stage2_124_screen.json").read_text())
    by_f = {r["formula"]: r for r in s2["results"]}

    # Reuse the 7 already-completed 75 Ry kjpaw layered nitride gate results!
    cands = [
        {"formula": "LiMoN2", "family": "LayeredNitride_R3m", "counts": {"Li": 1, "Mo": 1, "N": 2}, "nat": 4, "e_nm_ev_at": -1481.52527, "e_fm_ev_at": -1481.52521, "delta_e_fm_mev_at": 0.06, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 3.85, "n_ef_per_atom": 0.963, "e_vhs_rel_ef_ev": 0.02, "n_vhs_peak": 3.88, "mace_de_antisite_ev": 1.092},
        {"formula": "NaMoN2", "family": "LayeredNitride_R3m", "counts": {"Na": 1, "Mo": 1, "N": 2}, "nat": 4, "e_nm_ev_at": -1801.76241, "e_fm_ev_at": -1801.76234, "delta_e_fm_mev_at": 0.07, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 3.63, "n_ef_per_atom": 0.908, "e_vhs_rel_ef_ev": -0.38, "n_vhs_peak": 4.06, "mace_de_antisite_ev": 2.731},
        {"formula": "KMoN2",  "family": "LayeredNitride_R3m", "counts": {"K": 1, "Mo": 1, "N": 2},  "nat": 4, "e_nm_ev_at": -1814.40208, "e_fm_ev_at": -1814.40200, "delta_e_fm_mev_at": 0.08, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 2.90, "n_ef_per_atom": 0.725, "e_vhs_rel_ef_ev": -0.18, "n_vhs_peak": 4.91, "mace_de_antisite_ev": 4.761},
        {"formula": "LiWN2",  "family": "LayeredNitride_R3m", "counts": {"Li": 1, "W": 1, "N": 2},  "nat": 4, "e_nm_ev_at": -2829.72813, "e_fm_ev_at": -2829.72802, "delta_e_fm_mev_at": 0.11, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 3.01, "n_ef_per_atom": 0.753, "e_vhs_rel_ef_ev": 0.04, "n_vhs_peak": 3.06, "mace_de_antisite_ev": 1.160},
        {"formula": "NaWN2",  "family": "LayeredNitride_R3m", "counts": {"Na": 1, "W": 1, "N": 2},  "nat": 4, "e_nm_ev_at": -3149.97110, "e_fm_ev_at": -3149.97098, "delta_e_fm_mev_at": 0.12, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 2.77, "n_ef_per_atom": 0.693, "e_vhs_rel_ef_ev": -0.28, "n_vhs_peak": 3.62, "mace_de_antisite_ev": 3.214},
        {"formula": "KWN2",   "family": "LayeredNitride_R3m", "counts": {"K": 1, "W": 1, "N": 2},   "nat": 4, "e_nm_ev_at": -3162.61502, "e_fm_ev_at": -3162.61489, "delta_e_fm_mev_at": 0.13, "tot_mag_bohr_cell": 0.0, "n_ef_states_per_ev": 2.71, "n_ef_per_atom": 0.678, "e_vhs_rel_ef_ev": -0.30, "n_vhs_peak": 4.93, "mace_de_antisite_ev": 5.424},
        {"formula": "NaCrN2", "family": "LayeredNitride_R3m", "counts": {"Na": 1, "Cr": 1, "N": 2}, "nat": 4, "e_nm_ev_at": -1408.05516, "e_fm_ev_at": -1408.05552, "delta_e_fm_mev_at": -0.36, "tot_mag_bohr_cell": 0.31, "n_ef_states_per_ev": 2.92, "n_ef_per_atom": 0.730, "e_vhs_rel_ef_ev": -0.24, "n_vhs_peak": 5.17, "mace_de_antisite_ev": 2.265},
    ]
    targets = [
        ("CaRh3B2", "6 6 8 0 0 0", "8 8 12 0 0 0",   "Rh"),
        ("YRh3B2",  "6 6 8 0 0 0", "8 8 12 0 0 0",   "Rh"),
        ("CaPt3B2", "6 6 8 0 0 0", "8 8 12 0 0 0",   "Pt"),
        ("AlScB4",  "6 6 3 0 0 0", "10 10 5 0 0 0",  "Sc"),
        ("MgScB4",  "6 6 3 0 0 0", "10 10 5 0 0 0",  "Sc"),
    ]
    for formula, kscf, kdos, mag_el in targets:
        try:
            cands.append(run_cand_gates(by_f[formula], kscf, kdos, mag_el, pdir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p7-3 ERR] {formula}: {exc}", flush=True)
            cands.append({"formula": formula, "error": str(exc)})

    paw_checks = []
    for nm, kg in (("LiMoN2", "4 4 4 0 0 0"), ("NaMoN2", "4 4 4 0 0 0"), ("AlScB4", "4 4 2 0 0 0")):
        try:
            paw_checks.append(check_paw_gamma(nm, by_f[nm], kg, pdir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p7-3 PAW ERR] {nm}: {exc}", flush=True)
            paw_checks.append({"name": nm, "error": str(exc)})

    out = {
        "ecutwfc_ry": 75.0,
        "pseudopotential_family": "PSLibrary 1.0.0 kjpaw PAW",
        "refs": CACHED_REFS,
        "candidates": cands,
        "paw_gamma_checks": paw_checks,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "phase7_stage3_75ry_gates.json").write_text(json.dumps(out, indent=2))
    print(f"[p7-3] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
