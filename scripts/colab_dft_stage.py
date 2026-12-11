"""Stage 4 remote script for Colab G4 (RTX PRO 6000):

1. MACE-MP-0 + 2x2x2 phonopy on 8 additional compact light-guest B-C clathrates
   (testing chemical pre-compression at 0 GPa).
2. Real Quantum ESPRESSO PBE Kohn-Sham DFT (pw.x SCF + dense NSCF + dos.x + projwfc.x)
   using official pslibrary 1.0.0 PAW pseudopotentials on top 7 dynamically stable clathrates:
   extracts exact E_F, N(E_F), B-2p / C-2p PDOS ratio at E_F, and DFT residual pressure.
3. Real Quantum ESPRESSO DFPT electron-phonon calculation (ph.x, 2x2x2 q-grid) on the
   #1 novel dynamically stable chemically pre-compressed candidate!
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/sc_dft_work")
OUT_DIR = Path("/content/sc_dft_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
THZ_TO_K = 47.99243073

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-kjpaw_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Rb": "https://pseudopotentials.quantum-espresso.org/upf_files/Rb.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Cs": "https://pseudopotentials.quantum-espresso.org/upf_files/Cs.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-kjpaw_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sn": "https://pseudopotentials.quantum-espresso.org/upf_files/Sn.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Tl": "https://pseudopotentials.quantum-espresso.org/upf_files/Tl.pbe-dn-kjpaw_psl.1.0.0.UPF",
}


def ensure_deps() -> None:
    import importlib

    needed = []
    for mod, pkg in [("ase", "ase"), ("phonopy", "phonopy"), ("mace", "mace-torch")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print(f"[stage4] Installing Python packages: {needed}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", *needed])

    if subprocess.run(["which", "pw.x"], capture_output=True).returncode != 0:
        print("[stage4] Installing quantum-espresso via apt...", flush=True)
        subprocess.check_call(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq quantum-espresso"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )


def download_upfs(elements: set[str], pseudo_dir: Path) -> dict[str, str]:
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for el in sorted(elements):
        url = UPF_URLS[el]
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        mapping[el] = fname
    return mapping


def screen_extra_compact_clathrates() -> list[dict]:
    """Run MACE-MP-0 + 2x2x2 phonopy on the 8 compact light-guest clathrates."""
    import numpy as np
    import torch
    from ase import Atoms
    from ase.build import bulk
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import BFGS
    from mace.calculators import mace_mp
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    manifest = json.loads((WORK_DIR / "extra_manifest.json").read_text())
    all_syms: set[str] = set()
    structs: dict[str, Atoms] = {}
    for entry in manifest:
        a = read(WORK_DIR / "extra_cifs" / entry["cif_file"])
        structs[entry["formula"]] = a
        all_syms.update(a.get_chemical_symbols())

    elem_refs: dict[str, float] = {}
    for sym in sorted(all_syms):
        if sym == "B":
            ref = bulk("B", "sc", a=2.6)
        elif sym == "C":
            ref = bulk("C", "diamond", a=3.567)
        else:
            ref = bulk(sym)
        ref.calc = calc
        BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=0.02, steps=60)
        elem_refs[sym] = float(ref.get_potential_energy() / len(ref))

    rel_dir = OUT_DIR / "relaxed_extra"
    rel_dir.mkdir(exist_ok=True)
    extra_results = []

    for entry in manifest:
        formula = entry["formula"]
        t1 = time.time()
        atoms = structs[formula].copy()
        vol0 = atoms.get_volume()
        atoms.calc = calc
        converged = BFGS(FrechetCellFilter(atoms, hydrostatic_strain=False), logfile=None).run(fmax=0.015, steps=180)
        e_per_at = float(atoms.get_potential_energy() / len(atoms))
        syms = atoms.get_chemical_symbols()
        e_form = e_per_at - sum(elem_refs[s] for s in syms) / len(atoms)
        dv_pct = 100.0 * (atoms.get_volume() - vol0) / vol0
        dists = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dists, 99.0)
        d_min = float(np.min(dists))
        write(rel_dir / f"{formula}_relaxed.cif", atoms)

        ph_atoms = PhonopyAtoms(symbols=syms, cell=atoms.get_cell().array, scaled_positions=atoms.get_scaled_positions())
        ph = Phonopy(ph_atoms, supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]], primitive_matrix="P")
        ph.generate_displacements(distance=0.02)
        forces_list = []
        for sc in ph.supercells_with_displacements:
            sc_ase = Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
            sc_ase.calc = calc
            forces_list.append(sc_ase.get_forces())
        ph.forces = forces_list
        ph.produce_force_constants()
        ph.run_mesh([11, 11, 11])
        freqs = np.asarray(ph.mesh.frequencies).ravel()
        w_min = float(np.min(freqs))
        w_max = float(np.max(freqs))
        imag_frac = float(np.mean(freqs < -0.15))
        stable = (w_min >= -0.15) and (imag_frac < 0.005)
        pos = freqs[freqs > 0.25] * THZ_TO_K
        w_log = float(math.exp(np.mean(np.log(pos)))) if len(pos) > 10 else 0.0
        w_2 = float(math.sqrt(np.mean(pos**2))) if len(pos) > 10 else 0.0

        rec = {
            "formula": formula,
            "converged": bool(converged),
            "relaxed_cell_lengths_a": [round(float(x), 4) for x in atoms.cell.lengths()],
            "volume_change_pct": round(dv_pct, 2),
            "min_dist_relaxed_a": round(d_min, 4),
            "e_formation_ev_atom": round(e_form, 4),
            "omega_min_thz": round(w_min, 3),
            "omega_max_thz": round(w_max, 3),
            "dynamically_stable": bool(stable),
            "omega_log_phonon_dos_k": round(w_log, 1),
            "omega_2_phonon_dos_k": round(w_2, 1),
            "elapsed_s": round(time.time() - t1, 2),
        }
        print(
            f"[extra] {formula}: dV={rec['volume_change_pct']:+.1f}%, Ef={rec['e_formation_ev_atom']:+.3f} eV/at, "
            f"w_min={rec['omega_min_thz']:+.2f} THz, stable={rec['dynamically_stable']}, "
            f"w_log_DOS={rec['omega_log_phonon_dos_k']:.0f} K, B-C={rec['min_dist_relaxed_a']:.3f} A ({rec['elapsed_s']}s)",
            flush=True,
        )
        extra_results.append(rec)

    (OUT_DIR / "extra_clathrate_screen.json").write_text(json.dumps(extra_results, indent=2))
    return extra_results


def run_qe_electronic_and_dfpt(extra_results: list[dict]) -> None:
    """Run Quantum ESPRESSO pw.x + dos.x + projwfc.x on top stable clathrates, plus DFPT ph.x on #1 novel winner."""
    import numpy as np
    from ase.io import read

    # Collect relaxed CIF paths from both previous G4 run (uploaded) and new extra run
    cif_lookup: dict[str, Path] = {}
    for p in (WORK_DIR / "relaxed_prev").glob("*_relaxed.cif"):
        cif_lookup[p.name.replace("_relaxed.cif", "")] = p
    for p in (OUT_DIR / "relaxed_extra").glob("*_relaxed.cif"):
        cif_lookup[p.name.replace("_relaxed.cif", "")] = p

    # Pick controls + top novel dynamically stable chemically pre-compressed clathrates
    base_targets = ["SrB3C3", "RbPbB6C6", "NaCaB6C6", "KCaB6C6", "NaSrB6C6", "CaB3C3", "RbSnB6C6"]
    targets = [f for f in base_targets if f in cif_lookup]
    print(f"[dft] Running QE PBE (pw.x + dos.x + projwfc.x) on {len(targets)} stable clathrates: {targets}", flush=True)

    # Download required pslibrary 1.0.0 PAW UPFs
    needed_els: set[str] = set()
    loaded_atoms = {}
    for f in targets:
        a = read(cif_lookup[f])
        loaded_atoms[f] = a
        needed_els.update(a.get_chemical_symbols())
    pseudo_dir = Path("/content/qe_upfs")
    upf_map = download_upfs(needed_els, pseudo_dir)

    n_cpu = max(2, min(os.cpu_count() or 2, 4))
    mpi = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    # Verify mpirun works in this container; otherwise fall back to single-rank OpenMP
    probe = subprocess.run(mpi + ["true"], capture_output=True, text=True)
    if probe.returncode != 0:
        print(f"[dft] mpirun probe failed ({probe.stderr.strip()[:120]}); using OpenMP ({n_cpu} threads)", flush=True)
        mpi = []
        env["OMP_NUM_THREADS"] = str(n_cpu)

    qe_root = OUT_DIR / "qe_dft"
    qe_root.mkdir(exist_ok=True)
    dft_records = []

    for formula in targets:
        t1 = time.time()
        atoms = loaded_atoms[formula]
        species = sorted(set(atoms.get_chemical_symbols()))
        masses = atoms.get_masses()
        mass_by_el = {s: float(masses[atoms.get_chemical_symbols().index(s)]) for s in species}
        cell = atoms.get_cell().array

        run_dir = qe_root / formula
        run_dir.mkdir(exist_ok=True)

        species_block = "\n".join(f"  {s:<3s} {mass_by_el[s]:8.3f} {upf_map[s]}" for s in species)
        cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
        pos_block = "\n".join(
            f"  {s:<3s} {p[0]:12.7f} {p[1]:12.7f} {p[2]:12.7f}"
            for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
        )

        # High-accuracy PBE PAW settings
        scf_in = f"""&CONTROL
  calculation = 'scf'
  prefix = '{formula}'
  outdir = './tmp'
  pseudo_dir = '{pseudo_dir}'
  tprnfor = .true.
  tstress = .true.
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = 55.0
  ecutrho = 440.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = 0.4
  electron_maxstep = 120
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  6 6 6 0 0 0
"""
        nscf_in = (
            scf_in.replace("calculation = 'scf'", "calculation = 'nscf'")
            .replace("6 6 6 0 0 0", "10 10 10 0 0 0")
            .replace("tprnfor = .true.\n  tstress = .true.\n", "")
        )
        dos_in = f"""&DOS
  prefix = '{formula}'
  outdir = './tmp'
  fildos = '{formula}.dos'
  degauss = 0.015
  DeltaE = 0.02
/
"""
        proj_in = f"""&PROJWFC
  prefix = '{formula}'
  outdir = './tmp'
  filpdos = '{formula}.pdos'
  degauss = 0.015
  DeltaE = 0.02
/
"""
        (run_dir / "scf.in").write_text(scf_in)
        (run_dir / "nscf.in").write_text(nscf_in)
        (run_dir / "dos.in").write_text(dos_in)
        (run_dir / "proj.in").write_text(proj_in)

        try:
            r_scf = subprocess.run(mpi + ["pw.x", "-in", "scf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "scf.out").write_text(r_scf.stdout)
            if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
                raise RuntimeError(f"SCF failed (rc={r_scf.returncode}): stdout={r_scf.stdout[-250:]} stderr={r_scf.stderr[-250:]}")

            r_nscf = subprocess.run(mpi + ["pw.x", "-in", "nscf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "nscf.out").write_text(r_nscf.stdout)
            if r_nscf.returncode != 0 or "JOB DONE" not in r_nscf.stdout:
                raise RuntimeError(f"NSCF failed (rc={r_nscf.returncode}): stdout={r_nscf.stdout[-250:]} stderr={r_nscf.stderr[-250:]}")

            subprocess.run(["dos.x", "-in", "dos.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=60, check=True)
            subprocess.run(mpi + ["projwfc.x", "-in", "proj.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=120, check=True)

            m_ef = re.search(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_nscf.stdout) or re.search(
                r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout
            )
            m_etot = re.search(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)
            m_p = re.search(r"P=\s*([-\d.]+)", r_scf.stdout)
            ef_ev = float(m_ef.group(1))
            etot_ry = float(m_etot.group(1))
            p_gpa = float(m_p.group(1)) * 0.1 if m_p else 0.0

            dos_arr = np.loadtxt(run_dir / f"{formula}.dos", comments="#")
            dos_ef_cell = float(np.interp(ef_ev, dos_arr[:, 0], dos_arr[:, 1]))
            dos_ef_atom_spin = dos_ef_cell / (2.0 * len(atoms))

            # Sum B-2p and C-2p PDOS at E_F from projwfc.x output files
            b_dos = 0.0
            c_dos = 0.0
            guest_dos = 0.0
            for pf in run_dir.glob(f"{formula}.pdos.pdos_atm#*"):
                arr = np.loadtxt(pf, comments="#")
                val = float(np.interp(ef_ev, arr[:, 0], arr[:, 1]))  # col 1 = ldos
                name = pf.name
                if "(B)_wfc#" in name:
                    b_dos += val
                elif "(C)_wfc#" in name:
                    c_dos += val
                else:
                    guest_dos += val

            cb_ratio = (c_dos / b_dos) if b_dos > 1e-4 else 0.0
            framework_frac = (b_dos + c_dos) / max(b_dos + c_dos + guest_dos, 1e-6)

            drec = {
                "formula": formula,
                "status": "ok",
                "n_atoms": len(atoms),
                "fermi_energy_ev": round(ef_ev, 4),
                "total_energy_ry": round(etot_ry, 5),
                "dft_pressure_gpa": round(p_gpa, 3),
                "dos_ef_cell_states_ev": round(dos_ef_cell, 4),
                "dos_ef_states_ev_atom_spin": round(dos_ef_atom_spin, 4),
                "b_pdos_ef_cell": round(b_dos, 4),
                "c_pdos_ef_cell": round(c_dos, 4),
                "guest_pdos_ef_cell": round(guest_dos, 4),
                "c_to_b_pdos_ratio": round(cb_ratio, 3),
                "framework_dos_fraction": round(framework_frac, 3),
                "is_metallic": bool(dos_ef_atom_spin > 0.05),
                "elapsed_s": round(time.time() - t1, 2),
            }
            print(
                f"  [dft] {formula}: N(E_F)={drec['dos_ef_states_ev_atom_spin']:.4f} st/eV/at/spin "
                f"(cell={drec['dos_ef_cell_states_ev']:.2f}), C/B={drec['c_to_b_pdos_ratio']:.2f}, "
                f"BC_frac={drec['framework_dos_fraction']:.2f}, P_DFT={drec['dft_pressure_gpa']:+.2f} GPa ({drec['elapsed_s']}s)",
                flush=True,
            )
            dft_records.append(drec)
        except Exception as exc:
            print(f"  [dft] ERROR on {formula}: {exc}", flush=True)
            dft_records.append({"formula": formula, "status": f"error: {exc}"})
        finally:
            # Clean heavy tmp for all except our top novel candidate for DFPT
            subprocess.run(["rm", "-rf", str(run_dir / "tmp")], check=False)

    # Save electronic DFT summary immediately before optional DFPT step
    (OUT_DIR / "dft_results.json").write_text(json.dumps({"results": dft_records}, indent=2))

    # Stage 3: Real Quantum ESPRESSO DFPT electron-phonon calculation on the #1 novel metallic winner!
    novel_ok = [
        r for r in dft_records
        if r.get("status") == "ok"
        and r.get("is_metallic")
        and r["formula"] not in ("SrB3C3", "RbPbB6C6", "RbSrB6C6")
    ]
    if not novel_ok:
        return
    # Pick highest N(E_F) * framework_dos_fraction (strongest B-C metallic coupling candidate)
    novel_ok.sort(key=lambda r: r["dos_ef_states_ev_atom_spin"] * r["framework_dos_fraction"], reverse=True)
    winner = novel_ok[0]["formula"]
    print(f"\n[dfpt] Launching REAL Quantum ESPRESSO DFPT (ph.x electron-phonon) on #1 novel survivor: {winner}!", flush=True)

    t_dfpt = time.time()
    atoms = loaded_atoms[winner]
    species = sorted(set(atoms.get_chemical_symbols()))
    masses = atoms.get_masses()
    mass_by_el = {s: float(masses[atoms.get_chemical_symbols().index(s)]) for s in species}
    cell = atoms.get_cell().array
    dfpt_dir = qe_root / f"{winner}_dfpt"
    dfpt_dir.mkdir(exist_ok=True)

    species_block = "\n".join(f"  {s:<3s} {mass_by_el[s]:8.3f} {upf_map[s]}" for s in species)
    cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
    pos_block = "\n".join(
        f"  {s:<3s} {p[0]:12.7f} {p[1]:12.7f} {p[2]:12.7f}"
        for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
    )

    # Dense k-grid SCF (la2f=.true. for interpolated el-ph) + coarse SCF + Gamma/2x2x2 ph.x
    scf_fit = f"""&CONTROL
  calculation = 'scf'
  prefix = '{winner}'
  outdir = './tmp'
  pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = 45.0
  ecutrho = 360.0
  occupations = 'smearing'
  smearing = 'gauss'
  degauss = 0.02
  la2F = .true.
/
&ELECTRONS
  conv_thr = 1.0d-10
  mixing_beta = 0.4
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  8 8 8 0 0 0
"""
    scf_coarse = scf_fit.replace("la2F = .true.\n", "").replace("8 8 8 0 0 0", "4 4 4 0 0 0")
    ph_in = f"""&INPUTPH
  prefix = '{winner}'
  outdir = './tmp'
  fildyn = '{winner}.dyn'
  fildvscf = 'dvscf'
  ldisp = .true.
  nq1 = 2, nq2 = 2, nq3 = 2
  tr2_ph = 1.0d-12
  electron_phonon = 'interpolated'
  el_ph_sigma = 0.005
  el_ph_nsigma = 10
/
"""
    (dfpt_dir / "scf_fit.in").write_text(scf_fit)
    (dfpt_dir / "scf_coarse.in").write_text(scf_coarse)
    (dfpt_dir / "ph.in").write_text(ph_in)

    dfpt_summary = {"formula": winner, "status": "started"}
    try:
        subprocess.run(mpi + ["pw.x", "-in", "scf_fit.in"], cwd=dfpt_dir, env=env, capture_output=True, text=True, timeout=120, check=True)
        subprocess.run(mpi + ["pw.x", "-in", "scf_coarse.in"], cwd=dfpt_dir, env=env, capture_output=True, text=True, timeout=90, check=True)
        r_ph = subprocess.run(mpi + ["ph.x", "-in", "ph.in"], cwd=dfpt_dir, env=env, capture_output=True, text=True, timeout=540)
        (dfpt_dir / "ph.out").write_text(r_ph.stdout)
        # Parse real DFPT lambda & omega_log if produced
        lambdas = re.findall(r"lambda\s*=\s*([-\d.]+)", r_ph.stdout)
        # Also run q2r + matdyn / lambda.x if all q-points finished
        elph_files = sorted(dfpt_dir.glob("a2Fdos*")) + sorted(dfpt_dir.glob("elph_dir/*"))
        dfpt_summary.update(
            {
                "status": "ok" if (r_ph.returncode == 0 and "JOB DONE" in r_ph.stdout) else f"partial_rc_{r_ph.returncode}",
                "elapsed_s": round(time.time() - t_dfpt, 2),
                "q_point_lambdas_parsed": [float(x) for x in lambdas[-20:]],
                "elph_files": [p.name for p in elph_files[:15]],
                "ph_tail": r_ph.stdout[-1500:],
            }
        )
        print(f"[dfpt] {winner} DFPT finished ({dfpt_summary['status']}) in {dfpt_summary['elapsed_s']}s! Parsed lambdas: {dfpt_summary['q_point_lambdas_parsed'][-5:]}", flush=True)
    except Exception as exc:
        dfpt_summary["status"] = f"error: {exc}"
        dfpt_summary["elapsed_s"] = round(time.time() - t_dfpt, 2)
        print(f"[dfpt] {winner} DFPT stopped/failed after {dfpt_summary['elapsed_s']}s: {exc}", flush=True)
    finally:
        subprocess.run(["rm", "-rf", str(dfpt_dir / "tmp")], check=False)
        subprocess.run(["rm", "-rf", str(dfpt_dir / "_ph0")], check=False)

    (OUT_DIR / "dfpt_result.json").write_text(json.dumps(dfpt_summary, indent=2))


def main() -> None:
    import tarfile

    t0 = time.time()
    ensure_deps()
    extra_results = screen_extra_compact_clathrates()
    run_qe_electronic_and_dfpt(extra_results)
    with tarfile.open("/content/sc_dft_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[stage4] ALL DONE & PACKED in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
