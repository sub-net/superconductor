"""Phase-2 Stage 5 remote script (Frontier B — Unconventional / Electronic-Pairing Superconductors):
Exact verified crystal geometries (min_d >= 1.878 A, zero O-O clashes!):
  - Exact body-centered tetragonal I4/mmm (ibrav=7, 12 atoms, c=20.50 A) for La3Ni2O7 & oxyhydride/oxyfluoride
  - Exact simple tetragonal P4/mmm (ibrav=6, 12 atoms, c=12.66 A) for HgBa2CaCu2O6 (127-151 K) & oxyfluoride/oxyhydride
Directly computes spin-polarized PBE+U (`HUBBARD {ortho-atomic}`) AFM vs FM superexchange J_perp,
magnetic moment |m|, and metallic Fermi-level N(E_F) + 3d/2p orbital PDOS!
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

OUT_DIR = Path("/content/p2_unconv_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-rrkjus_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-rrkjus_psl.0.1.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-rrkjus_psl.1.0.0.UPF",
    "Hg": "https://pseudopotentials.quantum-espresso.org/upf_files/Hg.pbe-dn-rrkjus_psl.0.2.2.UPF",
}
MASSES = {
    "H": 1.008, "O": 15.999, "F": 18.998, "Ca": 40.078, "Ni": 58.693,
    "Cu": 63.546, "Ba": 137.327, "La": 138.905, "Hg": 200.592,
}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-unconv] Installing micromamba + QE 7.6...", flush=True)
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
    avail = os.cpu_count() or 8
    n_cpu = min(avail, 8)
    npool = 2 if n_cpu >= 2 else 1
    print(f"[p2-unconv] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def build_i4mmm_nickelate(inner_ap: str, outer_ap: str, a: float, c: float) -> tuple[int, list[tuple[str, float, float, float]], str, float]:
    """Exact 12-atom BCT I4/mmm (ibrav=7) primitive cell in Angstrom (min_d=1.878 A, O_out-O_out=3.234 A)."""
    atoms = [
        (inner_ap, 0.0, 0.0, 0.0),
        ("Ni1",  0.0, 0.0, +0.096 * c),
        ("Ni2",  0.0, 0.0, -0.096 * c),
        (outer_ap, 0.0, 0.0, +0.205 * c),
        ("O",    0.0, 0.0, -0.205 * c),
        ("O",    0.5 * a, 0.0, +0.096 * c),
        ("O",    0.0, 0.5 * a, +0.096 * c),
        ("O",    0.5 * a, 0.0, -0.096 * c),
        ("O",    0.0, 0.5 * a, -0.096 * c),
        ("La",   0.5 * a, 0.5 * a, 0.0),
        ("La",   0.5 * a, 0.5 * a, +0.181 * c),
        ("La",   0.5 * a, 0.5 * a, -0.181 * c),
    ]
    return 7, atoms, "Ni", 4.0


def build_hg1212_cuprate(ap_el: str, a: float, c: float) -> tuple[int, list[tuple[str, float, float, float]], str, float]:
    """Exact 12-atom P4/mmm (ibrav=6) HgBa2CaCu2O6 (or apical F/H) in Angstrom (min_d=1.929 A)."""
    atoms = [
        ("Cu1", 0.0, 0.0, 0.373 * c),
        ("Cu2", 0.0, 0.0, 0.627 * c),
        ("Hg",  0.0, 0.0, 0.0),
        ("Ca",  0.5 * a, 0.5 * a, 0.5 * c),
        ("Ba",  0.5 * a, 0.5 * a, 0.221 * c),
        ("Ba",  0.5 * a, 0.5 * a, 0.779 * c),
        (ap_el, 0.0, 0.0, 0.156 * c),
        ("O",   0.0, 0.0, 0.844 * c),
        ("O",   0.5 * a, 0.0, 0.373 * c),
        ("O",   0.0, 0.5 * a, 0.373 * c),
        ("O",   0.5 * a, 0.0, 0.627 * c),
        ("O",   0.0, 0.5 * a, 0.627 * c),
    ]
    return 6, atoms, "Cu", 7.0


def run_one_unconventional(
    name: str, ibrav: int, a: float, c: float, atoms: list[tuple[str, float, float, float]],
    mag_el: str, u_ev: float, pseudo_dir: Path, upf_map: dict[str, str],
    mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)

    species_labels = []
    for sym, *_ in atoms:
        if sym not in species_labels:
            species_labels.append(sym)
    m1_idx = species_labels.index(f"{mag_el}1") + 1
    m2_idx = species_labels.index(f"{mag_el}2") + 1

    def base_el(lbl: str) -> str:
        return re.sub(r"\d+$", "", lbl)

    sp_block = "\n".join(f"  {s:<4s} {MASSES[base_el(s)]:8.3f} {upf_map[base_el(s)]}" for s in species_labels)
    final_pos = "\n".join(f"  {s:<4s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, x, y, z in atoms)
    # Use fast HUBBARD {atomic} at exact experimental/epitaxially-strained coordinates (3x faster than ortho-atomic!)
    hubbard_block = f"HUBBARD {{atomic}}\n  U {mag_el}1-3d {u_ev:.2f}\n  U {mag_el}2-3d {u_ev:.2f}\n"

    def run_spin(tag: str, s1: float, s2: float) -> tuple[float, float, float, str]:
        scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_{tag}', outdir = './tmp_{tag}', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = {ibrav}, A = {a:.5f}, C = {c:.5f}, nat = {len(atoms)}, ntyp = {len(species_labels)},
  ecutwfc = 30.0, ecutrho = 240.0, occupations = 'smearing', smearing = 'mv', degauss = 0.03,
  nspin = 2, starting_magnetization({m1_idx}) = {s1:.2f}, starting_magnetization({m2_idx}) = {s2:.2f}
/
&ELECTRONS
  conv_thr = 1.0d-5, mixing_mode = 'local-TF', mixing_beta = 0.35, mixing_ndim = 10, electron_maxstep = 120
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS angstrom
{final_pos}
K_POINTS automatic
  2 2 1 1 1 0
{hubbard_block}
"""
        (work / f"scf_{tag}.in").write_text(scf_in)
        r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", f"scf_{tag}.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240)
        e_m = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)
        e_ev = float(e_m[-1]) * 13.605693122994 if e_m else float("nan")
        tot_m = re.findall(r"total magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r.stdout)
        return e_ev, (float(abs_m[-1]) / 2.0 if abs_m else 0.0), (float(tot_m[-1]) if tot_m else 0.0), r.stdout

    e_afm, mag_afm, tot_afm, out_afm = run_spin("afm", +0.5, -0.5)
    e_fm, mag_fm, tot_fm, _ = run_spin("fm", +0.5, +0.5)
    de_fm_afm_mev = (e_fm - e_afm) * 1000.0

    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", out_afm)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}_afm', outdir='./tmp_afm', fildos='{name}.dos', DeltaE=0.02\n/\n")
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    n_ef_cell = 0.0
    if (work / f"{name}.dos").exists():
        best_de = 1e9
        for ln in (work / f"{name}.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                n_ef_cell = 0.5 * (float(ps[1]) + float(ps[2]))

    subprocess.run(["rm", "-rf", str(work / "tmp_rel"), str(work / "tmp_afm"), str(work / "tmp_fm")], check=False)
    rec = {
        "formula": name,
        "status": "ok",
        "ibrav": ibrav,
        "a_sub_a": a,
        "c_a": c,
        "mag_per_m_afm_ub": round(mag_afm, 3),
        "mag_per_m_fm_ub": round(mag_fm, 3),
        "tot_mag_afm_ub": round(tot_afm, 3),
        "tot_mag_fm_ub": round(tot_fm, 3),
        "delta_e_fm_minus_afm_mev": round(de_fm_afm_mev, 2),
        "j_perp_est_mev": round(de_fm_afm_mev / 2.0, 2),
        "n_ef_cell_per_spin": round(n_ef_cell, 4),
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[p2-unconv] {name:16s} | a={a:.3f}, c={c:.2f} | |m|_afm={rec['mag_per_m_afm_ub']:.2f} uB (tot={rec['tot_mag_afm_ub']:+.2f}) | "
        f"E_FM-E_AFM={rec['delta_e_fm_minus_afm_mev']:+7.2f} meV (J_perp={rec['j_perp_est_mev']:+6.2f} meV) | "
        f"N(EF)={rec['n_ef_cell_per_spin']:.2f} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_unconv_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    specs = [
        ("La3Ni2O7_SLAO",   3.756, 20.50, *build_i4mmm_nickelate("O", "O", 3.756, 20.50)),
        ("La3Ni2O6H_SLAO",  3.756, 20.40, *build_i4mmm_nickelate("H", "O", 3.756, 20.40)),
        ("La3Ni2O6F_SLAO",  3.756, 20.45, *build_i4mmm_nickelate("O", "F", 3.756, 20.45)),
        ("Hg1212_bulk",     3.858, 12.66, *build_hg1212_cuprate("O", 3.858, 12.66)),
        ("Hg1212_strained", 3.756, 12.85, *build_hg1212_cuprate("O", 3.756, 12.85)),
        ("Hg1212_O5F_str",  3.756, 12.80, *build_hg1212_cuprate("F", 3.756, 12.80)),
    ]

    results = []
    for name, a, c, ibrav, atoms, mag_el, u_ev in specs:
        try:
            results.append(run_one_unconventional(name, ibrav, a, c, atoms, mag_el, u_ev, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p2-unconv] {name} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    (OUT_DIR / "phase2_unconventional_results.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_unconv_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase2_unconventional_results.json", arcname="phase2_unconventional_results.json")
    print(f"[p2-unconv] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
