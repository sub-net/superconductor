"""Phase-2 Stage 5b remote script (Frontier B — Hypothesis Test: Hole-Doped Strained Bilayer Nickelates):
Tests the exact design hypothesis discovered in Stage 5a:
  - Stage 5a showed electron-doping La3Ni2O7_SLAO (O->H, O->F) collapses J_perp from +137.2 to +16-29 meV.
  - Here we keep the inner 180-deg Ni-O-Ni superexchange bridge 100% intact and compare:
    1. La3Ni2O7_bulk      (unstrained a=3.833 A, c=20.40 A — exact A/B control vs SLAO a=3.756 A!)
    2. La2SrNi2O7_SLAO    (inner La -> Sr2+, +1 hole/bilayer on SLAO a=3.756 A)
    3. La2CaNi2O7_SLAO    (inner La -> Ca2+, +1 hole/bilayer + inner chemical compression on SLAO)
    4. La2BaNi2O7_SLAO    (inner La -> Ba2+, +1 hole/bilayer + inner spacer expansion on SLAO)
  Also checks ionic z-relaxation (fixed epitaxial a_sub) or fixed-cell PBE+U AFM vs FM J_perp and N(E_F).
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

OUT_DIR = Path("/content/p2_holedope_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-rrkjus_psl.0.1.UPF",
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-rrkjus_psl.1.0.0.UPF",
}
MASSES = {
    "O": 15.999, "Ca": 40.078, "Sr": 87.620, "Ba": 137.327, "Ni": 58.693, "La": 138.905,
}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-5b] Installing micromamba + QE 7.6...", flush=True)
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
    print(f"[p2-5b] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def build_i4mmm_holedoped(inner_a: str, a: float, c: float) -> list[tuple[str, float, float, float]]:
    """Exact 12-atom BCT I4/mmm (ibrav=7) La2(inner_a)Ni2O7 with intact inner Ni-O-Ni 180-deg bridge."""
    return [
        ("O",       0.0,     0.0,     0.0),
        ("Ni1",     0.0,     0.0,     +0.096 * c),
        ("Ni2",     0.0,     0.0,     -0.096 * c),
        ("O",       0.0,     0.0,     +0.205 * c),
        ("O",       0.0,     0.0,     -0.205 * c),
        ("O",       0.5 * a, 0.0,     +0.096 * c),
        ("O",       0.0,     0.5 * a, +0.096 * c),
        ("O",       0.5 * a, 0.0,     -0.096 * c),
        ("O",       0.0,     0.5 * a, -0.096 * c),
        (inner_a,   0.5 * a, 0.5 * a, 0.0),
        ("La",      0.5 * a, 0.5 * a, +0.181 * c),
        ("La",      0.5 * a, 0.5 * a, -0.181 * c),
    ]


def run_one(name: str, a: float, c: float, atoms: list[tuple[str, float, float, float]], pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species_labels = []
    for sym, *_ in atoms:
        if sym not in species_labels:
            species_labels.append(sym)
    m1_idx = species_labels.index("Ni1") + 1
    m2_idx = species_labels.index("Ni2") + 1

    def base_el(lbl: str) -> str:
        return re.sub(r"\d+$", "", lbl)

    sp_block = "\n".join(f"  {s:<4s} {MASSES[base_el(s)]:8.3f} {upf_map[base_el(s)]}" for s in species_labels)
    final_pos = "\n".join(f"  {s:<4s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, x, y, z in atoms)
    hubbard_block = "HUBBARD {atomic}\n  U Ni1-3d 4.00\n  U Ni2-3d 4.00\n"

    def run_spin(tag: str, s1: float, s2: float) -> tuple[float, float, float, str]:
        scf_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_{tag}', outdir = './tmp_{tag}', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 7, A = {a:.5f}, C = {c:.5f}, nat = 12, ntyp = {len(species_labels)},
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

    subprocess.run(["rm", "-rf", str(work / "tmp_afm"), str(work / "tmp_fm")], check=False)
    rec = {
        "formula": name,
        "status": "ok",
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
        f"[p2-5b] {name:18s} | a={a:.3f}, c={c:.2f} | |m|_afm={rec['mag_per_m_afm_ub']:.2f} uB (tot={rec['tot_mag_afm_ub']:+.2f}) | "
        f"E_FM-E_AFM={rec['delta_e_fm_minus_afm_mev']:+7.2f} meV (J_perp={rec['j_perp_est_mev']:+6.2f} meV) | "
        f"N(EF)={rec['n_ef_cell_per_spin']:.2f} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_5b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        ("La3Ni2O7_bulk",    3.833, 20.40, build_i4mmm_holedoped("La", 3.833, 20.40)),
        ("La2SrNi2O7_SLAO",  3.756, 20.55, build_i4mmm_holedoped("Sr", 3.756, 20.55)),
        ("La2CaNi2O7_SLAO",  3.756, 20.30, build_i4mmm_holedoped("Ca", 3.756, 20.30)),
        ("La2BaNi2O7_SLAO",  3.756, 20.80, build_i4mmm_holedoped("Ba", 3.756, 20.80)),
    ]

    results = []
    for name, a, c, atoms in specs:
        try:
            results.append(run_one(name, a, c, atoms, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p2-5b] {name} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    (OUT_DIR / "phase2_holedope_results.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_holedope_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase2_holedope_results.json", arcname="phase2_holedope_results.json")
    print(f"[p2-5b] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
