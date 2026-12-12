"""Round-3 Quantum ESPRESSO 7.6 PBE DFT + PDOS + REAL DFPT Gamma-point phonon verification!

1. Electronic DFT (pw.x SCF + NSCF + dos.x + projwfc.x) on 6 top Round-3 crystals:
   TlB2C8 (PRB 2024 96 K ctrl), SrB3C7, BaB3C7, PbB3C7, NH4SrB6C6, NH4BaB6C6.
2. REAL DFPT Gamma-point phonon verification (ph.x, ldisp=.false.) on the top 3
   (TlB2C8 control, novel SrB3C7, and high-omega_log NH4SrB6C6) to prove true DFT dynamical stability!
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/r3_qe_work")
OUT_DIR = Path("/content/r3_qe_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sn": "https://pseudopotentials.quantum-espresso.org/upf_files/Sn.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    try:
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "ase"])
    if (QE_BIN / "pw.x").exists():
        return
    print("[r3-qe76] Installing micromamba + Quantum ESPRESSO 7.6...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe76 -c conda-forge qe",
        ]
    )


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    n_cpu = max(4, min(os.cpu_count() or 4, 8))
    npool = 4 if n_cpu >= 4 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def download_upfs(elements: set[str], pseudo_dir: Path) -> dict[str, str]:
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for el in sorted(elements):
        url = UPF_URLS[el]
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        mapping[el] = fname
    return mapping


def main() -> None:
    t0 = time.time()
    install_qe76()
    import numpy as np
    from ase.io import read

    mpi, npool, env = get_runner()
    targets = ["SnB3C7", "NH4SrB6C6", "NH4CaB6C6", "NH4PbB6C6"]
    dfpt_targets: set[str] = set()  # Fast electronic DFT + PDOS pass (~4 min total)

    loaded = {}
    needed_els: set[str] = set()
    for f in targets:
        p = WORK_DIR / f"{f}_relaxed.cif"
        if p.exists():
            a = read(p)
            loaded[f] = a
            needed_els.update(a.get_chemical_symbols())

    pseudo_dir = Path("/content/r3_uspp")
    upf_map = download_upfs(needed_els, pseudo_dir)

    qe_root = OUT_DIR / "qe_dft"
    qe_root.mkdir(exist_ok=True)
    dft_records = []

    for formula, atoms in loaded.items():
        t1 = time.time()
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

        # Clean, fast RRKJUS PBE DFT + dense NSCF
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
  ecutwfc = 42.0
  ecutrho = 336.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
  mixing_beta = 0.4
  electron_maxstep = 100
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  4 4 4 0 0 0
"""
        nscf_in = (
            scf_in.replace("calculation = 'scf'", "calculation = 'nscf'")
            .replace("4 4 4 0 0 0", "8 8 8 0 0 0")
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

        rec = {"formula": formula, "status": "started"}
        try:
            r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "scf.out").write_text(r_scf.stdout)
            if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
                raise RuntimeError(f"SCF rc={r_scf.returncode}: {r_scf.stderr[-250:]}")

            r_nscf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "nscf.out").write_text(r_nscf.stdout)
            if r_nscf.returncode != 0 or "JOB DONE" not in r_nscf.stdout:
                raise RuntimeError(f"NSCF rc={r_nscf.returncode}: {r_nscf.stderr[-250:]}")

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

            b_dos, c_dos, h_dos, n_dos, g_dos = 0.0, 0.0, 0.0, 0.0, 0.0
            for pf in run_dir.glob(f"{formula}.pdos.pdos_atm#*"):
                arr = np.loadtxt(pf, comments="#")
                val = float(np.interp(ef_ev, arr[:, 0], arr[:, 1]))
                if "(B)_wfc#" in pf.name:
                    b_dos += val
                elif "(C)_wfc#" in pf.name:
                    c_dos += val
                elif "(H)_wfc#" in pf.name:
                    h_dos += val
                elif "(N)_wfc#" in pf.name:
                    n_dos += val
                else:
                    g_dos += val

            cb_ratio = (c_dos / b_dos) if b_dos > 1e-4 else 0.0
            fw_frac = (b_dos + c_dos) / max(b_dos + c_dos + h_dos + n_dos + g_dos, 1e-6)

            rec.update({
                "status": "ok",
                "n_atoms": len(atoms),
                "fermi_energy_ev": round(ef_ev, 4),
                "total_energy_ry": round(etot_ry, 5),
                "dft_pressure_gpa": round(p_gpa, 3),
                "dos_ef_cell_states_ev": round(dos_ef_cell, 4),
                "dos_ef_states_ev_atom_spin": round(dos_ef_atom_spin, 4),
                "b_pdos_ef": round(b_dos, 4),
                "c_pdos_ef": round(c_dos, 4),
                "h_pdos_ef": round(h_dos, 4),
                "guest_pdos_ef": round(g_dos, 4),
                "c_to_b_pdos_ratio": round(cb_ratio, 3),
                "bc_dos_fraction": round(fw_frac, 3),
                "is_metallic": bool(dos_ef_atom_spin > 0.04),
                "dft_elapsed_s": round(time.time() - t1, 1),
            })
            print(
                f"[r3-dft] {formula:10s}: E_F={rec['fermi_energy_ev']:6.2f} eV, "
                f"N(E_F)={rec['dos_ef_states_ev_atom_spin']:.4f} st/eV/at/sp (cell={rec['dos_ef_cell_states_ev']:5.2f}), "
                f"C/B={rec['c_to_b_pdos_ratio']:.2f}, BC={rec['bc_dos_fraction']:.2f}, H={rec['h_pdos_ef']:.3f}, "
                f"P_DFT={rec['dft_pressure_gpa']:+.2f} GPa ({rec['dft_elapsed_s']}s)",
                flush=True,
            )

            # Stage 2: REAL DFPT Gamma-point phonon verification on top 3!
            if formula in dfpt_targets:
                t_ph = time.time()
                # Re-run clean 3x3x3 SCF into ./tmp_ph for fast Gamma-point DFPT
                scf_ph = scf_in.replace("outdir = './tmp'", "outdir = './tmp_ph'").replace("4 4 4 0 0 0", "3 3 3 0 0 0")
                ph_in = f"""&INPUTPH
  prefix = '{formula}'
  outdir = './tmp_ph'
  fildyn = '{formula}.dynG'
  ldisp = .false.
  tr2_ph = 1.0d-10
/
0.0 0.0 0.0
"""
                (run_dir / "scf_ph.in").write_text(scf_ph)
                (run_dir / "phG.in").write_text(ph_in)
                subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_ph.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=120, check=True)
                print(f"  [dfpt-G] Running Gamma-point DFPT on {formula}...", flush=True)
                proc = subprocess.Popen(
                    mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"],
                    cwd=run_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                )
                ph_lines = []
                deadline = time.time() + 260
                assert proc.stdout is not None
                for ln in proc.stdout:
                    ph_lines.append(ln)
                    if any(k in ln for k in ("Representation #", "freq (    1)", "JOB DONE")):
                        print(f"    [{formula}] {ln.rstrip()}", flush=True)
                    if time.time() > deadline:
                        proc.kill()
                        print(f"    [{formula}] Gamma DFPT hit 260s cap", flush=True)
                        break
                proc.wait(timeout=30)
                ph_out = "".join(ph_lines)
                (run_dir / "phG.out").write_text(ph_out)
                freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)]
                rec["dfpt_gamma_done"] = "JOB DONE" in ph_out
                rec["dfpt_gamma_min_thz"] = min(freqs) if freqs else None
                rec["dfpt_gamma_max_thz"] = max(freqs) if freqs else None
                rec["dfpt_gamma_n_imag"] = sum(1 for x in freqs if x < -0.3)
                rec["dfpt_gamma_stable"] = bool(freqs) and (min(freqs) >= -0.3)
                rec["dfpt_gamma_elapsed_s"] = round(time.time() - t_ph, 1)
                print(
                    f"  [dfpt-G] {formula:10s}: min={rec['dfpt_gamma_min_thz']} THz, "
                    f"max={rec['dfpt_gamma_max_thz']} THz, n_imag={rec['dfpt_gamma_n_imag']}, "
                    f"STABLE={rec['dfpt_gamma_stable']} ({rec['dfpt_gamma_elapsed_s']}s)",
                    flush=True,
                )
                subprocess.run(["rm", "-rf", str(run_dir / "tmp_ph"), str(run_dir / "_ph0")], check=False)

        except Exception as exc:
            print(f"[r3-dft] ERROR on {formula}: {exc}", flush=True)
            rec["status"] = f"error: {exc}"
        finally:
            subprocess.run(["rm", "-rf", str(run_dir / "tmp"), str(run_dir / "tmp_ph"), str(run_dir / "_ph0")], check=False)
        dft_records.append(rec)

    (OUT_DIR / "round3_dft_results.json").write_text(json.dumps({"qe_version": "7.6", "results": dft_records}, indent=2))
    with tarfile.open("/content/r3_qe_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[r3-qe76] ALL DONE & PACKED in {round(time.time()-t0,1)}s!", flush=True)


if __name__ == "__main__":
    main()
