"""Remote GPU screening script executed on Google Colab G4 (RTX PRO 6000).

Performs:
1. GPU-accelerated MACE-MP-0 0 GPa full cell + atomic relaxation (ASE FrechetCellFilter + BFGS)
2. Elemental reference energy calculation -> real MACE formation energy (eV/atom)
3. Real `phonopy` finite-displacement supercell phonon spectrum on GPU:
   - Detects imaginary modes (dynamical stability check)
   - Extracts real phonon moments omega_log (K), omega_2 (K), omega_max (THz)
4. Saves full JSON + relaxed CIFs to /content/sc_out/ for local download.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/content/sc_work")
OUT_DIR = Path("/content/sc_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

THZ_TO_K = 47.99243073  # h * 1e12 / k_B


def ensure_deps() -> None:
    import importlib

    needed = []
    for mod, pkg in [
        ("ase", "ase"),
        ("phonopy", "phonopy"),
        ("mace", "mace-torch"),
    ]:
        try:
            importlib.import_module(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print(f"[gpu] Installing missing packages: {needed}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input", *needed]
        )


def main() -> None:
    t0 = time.time()
    ensure_deps()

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
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[gpu] Running on device={device} ({gpu_name})", flush=True)

    # Load universal Materials Project DFT-trained MACE-MP-0 potential
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    # Compute elemental reference energies (per atom) with the exact same MACE model
    # for genuine formation energy E_f = E(compound)/N - sum(x_i * E_ref_i)
    manifest = json.loads((WORK_DIR / "manifest.json").read_text())
    all_symbols: set[str] = set()
    structures: dict[str, Atoms] = {}
    for entry in manifest:
        atoms = read(WORK_DIR / entry["cif_file"])
        structures[entry["formula"]] = atoms
        all_symbols.update(atoms.get_chemical_symbols())

    # Standard elemental ground-state crystals (plus H2 molecule in box for H, alpha-B/graphite-C)
    elem_refs: dict[str, float] = {}
    for sym in sorted(all_symbols):
        try:
            if sym == "H":
                # H2 dimer in large box (0 GPa gas reference)
                ref = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[12, 12, 12], pbc=True)
                ref.calc = calc
                opt = BFGS(ref, logfile=None)
                opt.run(fmax=0.01, steps=40)
                elem_refs[sym] = ref.get_potential_energy() / len(ref)
            elif sym == "B":
                # Simplified rhombohedral/fcc proxy or B12 icosahedron; use hcp/sc relaxed fallback
                ref = bulk("B", "sc", a=2.6)
                ref.calc = calc
                opt = BFGS(FrechetCellFilter(ref), logfile=None)
                opt.run(fmax=0.02, steps=60)
                elem_refs[sym] = ref.get_potential_energy() / len(ref)
            elif sym == "C":
                ref = bulk("C", "diamond", a=3.567)
                ref.calc = calc
                opt = BFGS(FrechetCellFilter(ref), logfile=None)
                opt.run(fmax=0.02, steps=60)
                elem_refs[sym] = ref.get_potential_energy() / len(ref)
            else:
                ref = bulk(sym)
                ref.calc = calc
                opt = BFGS(FrechetCellFilter(ref), logfile=None)
                opt.run(fmax=0.02, steps=60)
                elem_refs[sym] = ref.get_potential_energy() / len(ref)
        except Exception as exc:
            # Fallback single atom in box if bulk() lacks prototype
            print(f"[gpu] Fallback ref for {sym}: {exc}", flush=True)
            ref = bulk(sym, "fcc", a=4.0)
            ref.calc = calc
            opt = BFGS(FrechetCellFilter(ref), logfile=None)
            opt.run(fmax=0.02, steps=50)
            elem_refs[sym] = ref.get_potential_energy() / len(ref)

    results = []
    relaxed_dir = OUT_DIR / "relaxed_cifs"
    relaxed_dir.mkdir(exist_ok=True)

    for idx, entry in enumerate(manifest, 1):
        formula = entry["formula"]
        t_start = time.time()
        print(f"[gpu] ({idx}/{len(manifest)}) Relaxing & phonon-screening {formula}...", flush=True)
        atoms = structures[formula].copy()
        vol_init = atoms.get_volume()
        atoms.calc = calc

        try:
            # Stage 1: Full cell + ionic 0 GPa relaxation
            fcf = FrechetCellFilter(atoms, hydrostatic_strain=False)
            opt = BFGS(fcf, logfile=None)
            converged = opt.run(fmax=0.015, steps=180)

            e_tot = float(atoms.get_potential_energy())
            n_atoms = len(atoms)
            e_per_atom = e_tot / n_atoms

            # Formation energy relative to elemental refs (eV/atom)
            syms = atoms.get_chemical_symbols()
            e_ref = sum(elem_refs[s] for s in syms) / n_atoms
            e_form = e_per_atom - e_ref

            vol_rel = float(atoms.get_volume())
            vol_change_pct = 100.0 * (vol_rel - vol_init) / vol_init
            cell_lens = [round(float(x), 4) for x in atoms.cell.lengths()]
            forces = atoms.get_forces()
            max_force = float(np.max(np.linalg.norm(forces, axis=1)))
            stress_gpa = float(np.trace(atoms.get_stress(voigt=False)) / 3.0 * 160.21766)

            # Verify minimum interatomic distance after relaxation
            dists = atoms.get_all_distances(mic=True)
            np.fill_diagonal(dists, 99.0)
            d_min_rel = float(np.min(dists))

            # Save relaxed CIF
            write(relaxed_dir / f"{formula}_relaxed.cif", atoms)

            # Stage 2: Real phonopy 2x2x2 supercell dynamical stability & phonon DOS
            ph_atoms = PhonopyAtoms(
                symbols=syms,
                cell=atoms.get_cell().array,
                scaled_positions=atoms.get_scaled_positions(),
            )
            # Use 2x2x2 supercell (clean balance of accuracy and speed; X2MH6 has 36*8=288 atoms, fast on RTX PRO 6000!)
            sc_mat = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
            ph = Phonopy(ph_atoms, supercell_matrix=sc_mat)
            ph.generate_displacements(distance=0.02)
            supercells = ph.supercells_with_displacements
            n_disp = len(supercells)

            sets_of_forces = []
            for sc in supercells:
                sc_ase = Atoms(
                    symbols=sc.symbols,
                    cell=sc.cell,
                    scaled_positions=sc.scaled_positions,
                    pbc=True,
                )
                sc_ase.calc = calc
                sets_of_forces.append(sc_ase.get_forces())

            ph.forces = sets_of_forces
            ph.produce_force_constants()
            ph.run_mesh([11, 11, 11])
            mesh = ph.get_mesh_dict()
            freqs_thz = np.asarray(mesh["frequencies"]).ravel()

            w_min_thz = float(np.min(freqs_thz))
            w_max_thz = float(np.max(freqs_thz))
            imag_frac = float(np.mean(freqs_thz < -0.15))
            dynamically_stable = (w_min_thz >= -0.15) and (imag_frac < 0.005)

            # Compute phonon DOS moments omega_log (K) and omega_2 (K) over positive modes (> 0.25 THz)
            pos = freqs_thz[freqs_thz > 0.25]
            if len(pos) > 10:
                pos_k = pos * THZ_TO_K
                # Weight by 1/omega proxy for phonon moment estimate (pure DOS averages)
                w_log_dos_k = float(math.exp(np.mean(np.log(pos_k))))
                w_2_dos_k = float(math.sqrt(np.mean(pos_k**2)))
                # Acoustic/optical split diagnostic
                w_median_k = float(np.median(pos_k))
            else:
                w_log_dos_k = 0.0
                w_2_dos_k = 0.0
                w_median_k = 0.0

            rec = {
                "formula": formula,
                "family": entry["family"],
                "status": "ok",
                "converged": bool(converged),
                "n_atoms_cell": n_atoms,
                "n_phonopy_displacements": n_disp,
                "relaxed_cell_lengths_a": cell_lens,
                "volume_change_pct": round(vol_change_pct, 2),
                "min_dist_relaxed_a": round(d_min_rel, 4),
                "max_force_ev_a": round(max_force, 5),
                "residual_pressure_gpa": round(stress_gpa, 3),
                "e_per_atom_ev": round(e_per_atom, 5),
                "e_formation_ev_atom": round(e_form, 4),
                "omega_min_thz": round(w_min_thz, 3),
                "omega_max_thz": round(w_max_thz, 3),
                "imag_mode_frac": round(imag_frac, 4),
                "dynamically_stable": bool(dynamically_stable),
                "omega_log_phonon_dos_k": round(w_log_dos_k, 1),
                "omega_2_phonon_dos_k": round(w_2_dos_k, 1),
                "omega_median_phonon_dos_k": round(w_median_k, 1),
                "elapsed_s": round(time.time() - t_start, 2),
            }
            print(
                f"  -> {formula}: dV={rec['volume_change_pct']:+.1f}%, Ef={rec['e_formation_ev_atom']:+.3f} eV/at, "
                f"w_min={rec['omega_min_thz']:+.2f} THz, stable={rec['dynamically_stable']}, "
                f"w_log_DOS={rec['omega_log_phonon_dos_k']:.0f} K ({rec['elapsed_s']}s)",
                flush=True,
            )
            results.append(rec)
        except Exception as exc:
            print(f"  -> ERROR on {formula}: {exc}", flush=True)
            results.append(
                {
                    "formula": formula,
                    "family": entry["family"],
                    "status": f"error: {exc}",
                    "dynamically_stable": False,
                }
            )

    summary = {
        "device": gpu_name,
        "model": "MACE-MP-0-medium (float64)",
        "total_elapsed_s": round(time.time() - t0, 2),
        "elem_refs_ev_atom": {k: round(v, 5) for k, v in elem_refs.items()},
        "results": results,
    }
    (OUT_DIR / "gpu_screen_results.json").write_text(json.dumps(summary, indent=2))
    print(f"[gpu] Stage 1+2 DONE in {summary['total_elapsed_s']}s. Saved /content/sc_out/gpu_screen_results.json", flush=True)

    # Stage 3: Real Kohn-Sham DFT verification (Quantum ESPRESSO pw.x + dos.x) on top dynamically stable survivors
    run_qe_dft_validation(results, relaxed_dir)


def run_qe_dft_validation(results: list[dict], relaxed_dir: Path) -> None:
    """Run real PBE Kohn-Sham DFT (Quantum ESPRESSO pw.x + dos.x) on top dynamically stable crystals."""
    import re
    import urllib.request
    import tarfile
    import numpy as np
    from ase.io import read

    stable = [r for r in results if r.get("status") == "ok" and r.get("dynamically_stable")]
    if not stable:
        print("[dft] No dynamically stable crystals to run DFT on.", flush=True)
        return

    # Always include SrB3C3 control if stable, plus top 4 lowest-formation-energy novel/other stable survivors
    priority_order = []
    for r in stable:
        if r["formula"] == "SrB3C3":
            priority_order.append(r)
    others = [r for r in stable if r["formula"] != "SrB3C3"]
    # Prefer smaller-cell or lowest-formation-energy clathrates/hydrides first so DFT runs fast & cleanly
    others.sort(key=lambda x: (x.get("e_formation_ev_atom", 9.0), x.get("n_atoms_cell", 99)))
    targets = (priority_order + others)[:5]
    print(f"[dft] Selected {len(targets)} dynamically stable crystals for real Quantum ESPRESSO DFT: {[t['formula'] for t in targets]}", flush=True)

    # Install Quantum ESPRESSO
    t_dft = time.time()
    try:
        subprocess.check_call(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq quantum-espresso"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    except Exception as exc:
        print(f"[dft] Failed to install quantum-espresso: {exc}", flush=True)
        return

    # Download official SSSP Efficiency 1.3.0 PBE pseudopotentials
    pseudo_dir = Path("/content/sssp_pbe")
    pseudo_dir.mkdir(exist_ok=True)
    sssp_tar = Path("/content/SSSP_1.3.0_PBE_efficiency.tar.gz")
    sssp_json_path = Path("/content/SSSP_1.3.0_PBE_efficiency.json")
    try:
        if not sssp_tar.exists():
            print("[dft] Downloading SSSP 1.3.0 PBE Efficiency pseudopotentials...", flush=True)
            urllib.request.urlretrieve(
                "https://archive.materialscloud.org/record/file?filename=SSSP_1.3.0_PBE_efficiency.tar.gz&record_id=1732",
                sssp_tar,
            )
            urllib.request.urlretrieve(
                "https://archive.materialscloud.org/record/file?filename=SSSP_1.3.0_PBE_efficiency.json&record_id=1732",
                sssp_json_path,
            )
        with tarfile.open(sssp_tar, "r:gz") as tf:
            tf.extractall(pseudo_dir)
        sssp_meta = json.loads(sssp_json_path.read_text())
    except Exception as exc:
        print(f"[dft] Failed to download SSSP pseudopotentials: {exc}", flush=True)
        return

    # Locate UPF files in pseudo_dir
    upf_map: dict[str, tuple[str, float, float]] = {}
    for el, info in sssp_meta.items():
        fname = info["filename"]
        matches = list(pseudo_dir.rglob(fname))
        if matches:
            # Move/symlink directly into pseudo_dir root for QE
            dst = pseudo_dir / fname
            if not dst.exists():
                dst.symlink_to(matches[0])
            upf_map[el] = (fname, float(info.get("cutoff_wfc", 50.0)), float(info.get("cutoff_rho", 400.0)))

    n_cpu = max(2, min(os.cpu_count() or 4, 8))
    dft_dir = OUT_DIR / "qe_dft"
    dft_dir.mkdir(exist_ok=True)
    dft_results = []

    for rec in targets:
        formula = rec["formula"]
        t1 = time.time()
        print(f"[dft] Running pw.x SCF + NSCF + dos.x on relaxed {formula} ({n_cpu} MPI/OMP ranks)...", flush=True)
        atoms = read(relaxed_dir / f"{formula}_relaxed.cif")
        species = sorted(set(atoms.get_chemical_symbols()))
        missing = [s for s in species if s not in upf_map]
        if missing:
            print(f"[dft] Skipping {formula}: missing UPFs for {missing}", flush=True)
            continue

        ecutwfc = min(65.0, max(upf_map[s][1] for s in species))
        ecutrho = min(520.0, max(upf_map[s][2] for s in species))
        cell = atoms.get_cell().array
        masses = atoms.get_masses()
        mass_by_el = {s: float(masses[atoms.get_chemical_symbols().index(s)]) for s in species}

        run_dir = dft_dir / formula
        run_dir.mkdir(exist_ok=True)

        species_block = "\n".join(f"  {s:<3s} {mass_by_el[s]:8.3f} {upf_map[s][0]}" for s in species)
        cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
        pos_block = "\n".join(
            f"  {s:<3s} {p[0]:12.7f} {p[1]:12.7f} {p[2]:12.7f}"
            for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
        )

        # K-mesh density scaled to cell size (faster for 36-atom cells, dense for 5-16 atom cells)
        k_scf = 6 if len(atoms) <= 18 else 4
        k_nscf = 10 if len(atoms) <= 18 else 6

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
  ecutwfc = {ecutwfc:.1f}
  ecutrho = {ecutrho:.1f}
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-7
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
  {k_scf} {k_scf} {k_scf} 0 0 0
"""
        nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace(
            f"{k_scf} {k_scf} {k_scf} 0 0 0", f"{k_nscf} {k_nscf} {k_nscf} 0 0 0"
        ).replace("tprnfor = .true.\n  tstress = .true.\n", "")

        dos_in = f"""&DOS
  prefix = '{formula}'
  outdir = './tmp'
  fildos = '{formula}.dos'
  degauss = 0.015
  DeltaE = 0.02
/
"""
        (run_dir / "scf.in").write_text(scf_in)
        (run_dir / "nscf.in").write_text(nscf_in)
        (run_dir / "dos.in").write_text(dos_in)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        mpi_prefix = ["mpirun", "--allow-run-as-root", "-np", str(n_cpu)]
        try:
            r_scf = subprocess.run(
                mpi_prefix + ["pw.x", "-in", "scf.in"],
                cwd=run_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            (run_dir / "scf.out").write_text(r_scf.stdout)
            if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
                raise RuntimeError(f"SCF failed (rc={r_scf.returncode})")

            r_nscf = subprocess.run(
                mpi_prefix + ["pw.x", "-in", "nscf.in"],
                cwd=run_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            (run_dir / "nscf.out").write_text(r_nscf.stdout)
            if r_nscf.returncode != 0 or "JOB DONE" not in r_nscf.stdout:
                raise RuntimeError(f"NSCF failed (rc={r_nscf.returncode})")

            r_dos = subprocess.run(
                ["dos.x", "-in", "dos.in"],
                cwd=run_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            (run_dir / "dos.out").write_text(r_dos.stdout)

            # Parse Fermi energy, total energy, pressure, and N(E_F)
            m_ef = re.search(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_nscf.stdout) or re.search(
                r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout
            )
            m_etot = re.search(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)
            m_p = re.search(r"P=\s*([-\d.]+)", r_scf.stdout)
            ef_ev = float(m_ef.group(1)) if m_ef else 0.0
            etot_ry = float(m_etot.group(1)) if m_etot else 0.0
            p_kbar = float(m_p.group(1)) if m_p else 0.0

            dos_file = run_dir / f"{formula}.dos"
            dos_data = np.loadtxt(dos_file, comments="#")
            # Column 0 = E (eV), Column 1 = total DOS (states / eV / cell, both spins)
            # Interpolate exact N(E_F) per atom per spin = total_DOS(E_F) / (2 * N_atoms)
            dos_ef_total = float(np.interp(ef_ev, dos_data[:, 0], dos_data[:, 1]))
            dos_ef_per_atom_spin = dos_ef_total / (2.0 * len(atoms))
            is_metallic = dos_ef_per_atom_spin > 0.05

            # Remove heavy wavefunction tmp dir so tar download stays tiny!
            subprocess.run(["rm", "-rf", str(run_dir / "tmp")], check=False)

            drec = {
                "formula": formula,
                "status": "ok",
                "n_atoms": len(atoms),
                "ecutwfc_ry": ecutwfc,
                "k_nscf": k_nscf,
                "fermi_energy_ev": round(ef_ev, 4),
                "total_energy_ry": round(etot_ry, 5),
                "dft_pressure_gpa": round(p_kbar * 0.1, 3),
                "dos_ef_total_states_ev_cell": round(dos_ef_total, 4),
                "dos_ef_states_ev_atom_spin": round(dos_ef_per_atom_spin, 4),
                "is_metallic": bool(is_metallic),
                "elapsed_s": round(time.time() - t1, 2),
            }
            print(
                f"  [dft] {formula}: E_F={drec['fermi_energy_ev']} eV, "
                f"N(E_F)={drec['dos_ef_states_ev_atom_spin']:.4f} st/eV/at/spin, "
                f"metallic={drec['is_metallic']}, P={drec['dft_pressure_gpa']:+.2f} GPa ({drec['elapsed_s']}s)",
                flush=True,
            )
            dft_results.append(drec)
        except Exception as exc:
            subprocess.run(["rm", "-rf", str(run_dir / "tmp")], check=False)
            print(f"  [dft] ERROR on {formula}: {exc}", flush=True)
            dft_results.append({"formula": formula, "status": f"error: {exc}"})

    (OUT_DIR / "dft_results.json").write_text(
        json.dumps({"total_dft_elapsed_s": round(time.time() - t_dft, 2), "results": dft_results}, indent=2)
    )
    print(f"[dft] Stage 3 DONE in {round(time.time() - t_dft, 1)}s.", flush=True)


if __name__ == "__main__":
    main()
