"""Phase-10 Stage P10-2b remote script (CPU_HIGHMEM, pure single-point 55 Ry PBE+U SCF on 10 small refs — ~10 min!):
Computes exact 55 Ry PBE+U energies for strict 5-element competing phases & topotactic fluorination reagents:
  LaOF, LaF3, NiF2, La2NiO4, CuF2, CuO, LaBa2Ni2O6 precursor, SrF2, YOF, Y2O3!
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_stage2b_out")
INPUT_JSON = """__INPUT_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Y":  "https://pseudopotentials.quantum-espresso.org/upf_files/Y.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Y": 88.906, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "Cu": 63.546, "O": 15.999, "F": 18.998}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p10-2b] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p10-2b] QE 7.2 OK.", flush=True)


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


def download_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    files = {}
    for el, url in UPF_URLS.items():
        fn = url.split("/")[-1]
        dst = pdir / fn
        if not dst.exists() or dst.stat().st_size < 1000:
            urllib.request.urlretrieve(url, dst)
        files[el] = fn
    return files


def run_scf(work: Path, tag: str, cell: np.ndarray, syms: list[str], spos: np.ndarray,
            upfs: dict[str, str], pdir: Path, mpi_cmd: list[str], npool: int, env: dict[str, str],
            kgrid: tuple[int, int, int], u_map: dict[str, float] | None = None, afm_el: str | None = None) -> dict:
    wdir = work / tag
    wdir.mkdir(parents=True, exist_ok=True)
    sp_labels = []
    if afm_el:
        c = 0
        for s in syms:
            if s == afm_el:
                c += 1
                sp_labels.append(f"{s}1" if (c % 2 == 1) else f"{s}2")
            else:
                sp_labels.append(s)
    else:
        sp_labels = list(syms)

    uniq_sp = []
    for sp in sp_labels:
        if sp not in uniq_sp:
            uniq_sp.append(sp)

    use_spin = afm_el is not None
    mag_lines = []
    if use_spin:
        for i, sp in enumerate(uniq_sp, 1):
            if sp == f"{afm_el}1":
                mag_lines.append(f"  starting_magnetization({i}) = 0.45")
            elif sp == f"{afm_el}2":
                mag_lines.append(f"  starting_magnetization({i}) = -0.45")

    hub_blk = ""
    if u_map:
        hl = ["HUBBARD (ortho-atomic)"]
        for sp in uniq_sp:
            el = re.sub(r"[0-9]+$", "", sp)
            if el in u_map:
                hl.append(f"  U {sp}-3d {u_map[el]:.2f}")
        if len(hl) > 1:
            hub_blk = "\n".join(hl) + "\n"

    sp_lines = [f"{sp} {MASS[re.sub(r'[0-9]+$', '', sp)]:.4f} {upfs[re.sub(r'[0-9]+$', '', sp)]}" for sp in uniq_sp]
    cell_lines = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell]
    pos_lines = [f"  {sp} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for sp, p in zip(sp_labels, spos)]

    inp = f"""&CONTROL
  calculation = 'scf'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  tprnfor = .false.
  tstress = .false.
  disk_io = 'none'
/
&SYSTEM
  ibrav = 0
  nat = {len(sp_labels)}
  ntyp = {len(uniq_sp)}
  ecutwfc = 55.0
  ecutrho = 440.0
  occupations = 'smearing'
  smearing = 'mp'
  degauss = 0.015
  nspin = {2 if use_spin else 1}
{chr(10).join(mag_lines)}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.25
  electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(cell_lines)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(pos_lines)}
K_POINTS (automatic)
  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0
{hub_blk}"""
    (wdir / "pw.in").write_text(inp)
    t0 = time.time()
    stop_hb = threading.Event()
    def _hb():
        while not stop_hb.wait(45.0):
            print(f"    [hb] {tag} running {time.time() - t0:.0f}s...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    try:
        p = subprocess.run(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "pw.in"],
                           cwd=wdir, env=env, capture_output=True, text=True, timeout=900)
    finally:
        stop_hb.set()
    dt = time.time() - t0
    if p.returncode != 0 or "JOB DONE" not in p.stdout:
        raise RuntimeError(f"{tag} failed ({dt:.1f}s): {p.stdout[-800:]}")
    et = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", p.stdout)[-1]) * RY_TO_EV
    counts = {}
    for s in syms:
        counts[s] = counts.get(s, 0) + 1
    return {"tag": tag, "nat": len(syms), "counts": counts, "e_tot_ev": round(et, 6), "e_ev_per_atom": round(et / len(syms), 6), "elapsed_s": round(dt, 1)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi_cmd, npool, env = get_runner()
    pdir = OUT_DIR / "pseudo"
    upfs = download_upfs(pdir)
    work = OUT_DIR / "work"
    work.mkdir(parents=True, exist_ok=True)

    inp = json.loads(INPUT_JSON)
    specs = [
        ("LaOF_P4nmm", (6, 6, 4), None, None),
        ("LaF3_tysonite", (6, 6, 4), None, None),
        ("SrF2", (8, 8, 8), None, None),
        ("YOF", (6, 6, 4), None, None),
        ("Y2O3", (6, 6, 4), None, None),
        ("NiF2_U4", (6, 6, 8), {"Ni": 4.0}, "Ni"),
        ("La2NiO4_U4", (6, 6, 3), {"Ni": 4.0}, "Ni"),
        ("CuF2_U4", (6, 5, 5), {"Cu": 4.0}, "Cu"),
        ("CuO_U4", (6, 6, 5), {"Cu": 4.0}, "Cu"),
        ("LaBa2Ni2O6_precursor", (6, 6, 2), {"Ni": 4.0}, "Ni"),
    ]
    out = {}
    for nm, kg, umap, afm_el in specs:
        st = inp[nm]
        r = run_scf(work, nm, np.asarray(st["cell"]), st["symbols"], np.asarray(st["spos"]),
                    upfs, pdir, mpi_cmd, npool, env, kgrid=kg, u_map=umap, afm_el=afm_el)
        out[nm] = r
        print(f"  {nm:22s}: E={r['e_ev_per_atom']:.6f} eV/at ({r['elapsed_s']}s)", flush=True)

    (OUT_DIR / "phase10_stage2b_refs_results.json").write_text(json.dumps({"ecutwfc_ry": 55.0, "refs": out}, indent=2))
    print("[p10-2b] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
