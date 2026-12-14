"""Phase-10 Stage P10-2a remote script (CPU_HIGHMEM, pure single-point 55 Ry PBE+U SCF — ~18 min!):
1. Exact 55 Ry PBE+U (U_Ni=4.0 eV) anion site-preference on MACE-relaxed LaBa2Ni2O5F2:
     outer_F2 (I4/mmm) vs inner_F_swap (Wu-2024 Ni-F-Ni bridge) vs eq_F_swap (NiO2 plane disorder)
2. Exact 50 Ry PBE+U (U_Ni=4.0 eV) 24-atom sqrt(2)xsqrt(2)x1 octahedral tilt PES at 0 GPa:
     theta = 180 deg (flat, Phase-9 ref) vs theta ~ 172 deg (4 deg tilt) vs theta ~ 164 deg (8 deg Amam tilt)!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_stage2a_out")
INPUT_JSON = """__INPUT_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p10-2a] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p10-2a] QE 7.2 OK.", flush=True)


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


def run_scf(work: Path, tag: str, cell: np.ndarray, sp_labels: list[str], spos: np.ndarray,
            upfs: dict[str, str], pdir: Path, mpi_cmd: list[str], npool: int, env: dict[str, str],
            ecutwfc: float = 55.0, kgrid: tuple[int, int, int] = (6, 6, 2), u_ni: float = 4.0) -> dict:
    wdir = work / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq_sp = []
    for sp in sp_labels:
        if sp not in uniq_sp:
            uniq_sp.append(sp)
    mag_lines = []
    for i, sp in enumerate(uniq_sp, 1):
        if sp == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif sp == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{sp} {MASS[re.sub(r'\\d+$', '', sp) if False else re.sub(r'[0-9]+$', '', sp)]:.4f} {upfs[re.sub(r'[0-9]+$', '', sp)]}" for sp in uniq_sp]
    cell_lines = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell]
    pos_lines = [f"  {sp} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for sp, p in zip(sp_labels, spos)]
    hl = ["HUBBARD (ortho-atomic)"] + [f"  U {sp}-3d {u_ni:.2f}" for sp in uniq_sp if sp.startswith("Ni")]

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
  ecutwfc = {ecutwfc:.1f}
  ecutrho = {ecutwfc * 8.0:.1f}
  occupations = 'smearing'
  smearing = 'mp'
  degauss = 0.015
  nspin = 2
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
{chr(10).join(hl)}
"""
    (wdir / "pw.in").write_text(inp)
    t0 = time.time()
    stop_hb = threading.Event()
    def _hb():
        while not stop_hb.wait(45.0):
            print(f"    [hb] {tag} running {time.time() - t0:.0f}s...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    try:
        p = subprocess.run(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "pw.in"],
                           cwd=wdir, env=env, capture_output=True, text=True, timeout=1100)
    finally:
        stop_hb.set()
    dt = time.time() - t0
    if p.returncode != 0 or "JOB DONE" not in p.stdout:
        raise RuntimeError(f"{tag} failed ({dt:.1f}s): {p.stdout[-800:]}")
    et = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", p.stdout)[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", p.stdout)
    return {
        "tag": tag, "nat": len(sp_labels), "e_tot_ev": round(et, 6),
        "e_ev_per_atom": round(et / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / sum(1 for s in sp_labels if s.startswith("Ni")), 3) if am else 0.0,
        "elapsed_s": round(dt, 1),
    }


def make_afm_labels(syms: list[str]) -> list[str]:
    out, c = [], 0
    for s in syms:
        if s == "Ni":
            c += 1
            out.append("Ni1" if c == 1 else "Ni2")
        else:
            out.append(s)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi_cmd, npool, env = get_runner()
    pdir = OUT_DIR / "pseudo"
    upfs = download_upfs(pdir)
    work = OUT_DIR / "work"
    work.mkdir(parents=True, exist_ok=True)

    inp = json.loads(INPUT_JSON)
    res: dict = {"ecutwfc_ry": 55.0, "u_ni_ev": 4.0}

    # 1. Exact 55 Ry PBE+U anion site-preference (outer_F2 vs inner_F_swap vs eq_F_swap)
    print("[p10-2a] PART 1: Exact 55 Ry PBE+U Anion Site-Preference...", flush=True)
    an_res = {}
    for key in ("LaBa2Ni2O5F2_outer_F2", "LaBa2Ni2O5F2_inner_F_swap", "LaBa2Ni2O5F2_eq_F_swap"):
        st = inp[key]
        r = run_scf(work, key, np.asarray(st["cell"]), make_afm_labels(st["symbols"]), np.asarray(st["spos"]),
                    upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0, kgrid=(6, 6, 2))
        an_res[key] = r
        print(f"  {key:28s}: E={r['e_ev_per_atom']:.6f} eV/at  |m|={r['abs_mag_per_ni']:.2f} ({r['elapsed_s']}s)", flush=True)

    e0 = an_res["LaBa2Ni2O5F2_outer_F2"]["e_tot_ev"]
    de_in = an_res["LaBa2Ni2O5F2_inner_F_swap"]["e_tot_ev"] - e0
    de_eq = an_res["LaBa2Ni2O5F2_eq_F_swap"]["e_tot_ev"] - e0
    print(f"  => dE(inner_F - outer_F2) = {de_in:+.4f} eV/fu ({de_in*1000/12:+.1f} meV/at)", flush=True)
    print(f"  => dE(eq_F    - outer_F2) = {de_eq:+.4f} eV/fu ({de_eq*1000/12:+.1f} meV/at)", flush=True)
    res["anion_site_preference"] = {
        "runs": an_res,
        "de_inner_minus_outer_ev_per_fu": round(de_in, 4),
        "de_inner_minus_outer_mev_at": round(de_in * 1000.0 / 12.0, 2),
        "de_eq_minus_outer_ev_per_fu": round(de_eq, 4),
        "de_eq_minus_outer_mev_at": round(de_eq * 1000.0 / 12.0, 2),
        "outer_F2_is_ground_state": bool(de_in > 0.0 and de_eq > 0.0),
    }

    # 2. Exact 50 Ry PBE+U 24-atom octahedral tilt PES: theta = 180 deg (flat) vs 173 deg vs 166 deg!
    print("[p10-2a] PART 2: Exact 50 Ry PBE+U 24-atom Octahedral Tilt PES (180 vs 173 vs 166 deg)...", flush=True)
    st0 = inp["LaBa2Ni2O5F2_outer_F2"]
    cell12 = np.asarray(st0["cell"], dtype=float)
    spos12 = np.asarray(st0["spos"], dtype=float)
    syms12 = list(st0["symbols"])
    a = 0.5 * (float(np.linalg.norm(cell12[0])) + float(np.linalg.norm(cell12[1])))
    c = 2.0 * abs(float(cell12[2][2]))
    cell24 = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=float)
    inv24 = np.linalg.inv(cell24)
    cart0 = spos12 @ cell12

    tilt_pes = []
    for label, amp_a in [("flat_180deg", 0.0), ("tilt_173deg", 0.09), ("tilt_166deg", 0.18)]:
        sp24, cart24 = [], []
        for sh, sgn in (([0.0, 0.0, 0.0], +1.0), ([a, 0.0, 0.0], -1.0)):
            sx, sy, _ = sh
            ni_l = 0
            for idx, (el, p) in enumerate(zip(syms12, cart0)):
                x_c, y_c, z_c = sx + p[0], sy + p[1], p[2]
                if amp_a > 1e-6:
                    if idx == 5:
                        x_c += sgn * amp_a; y_c += sgn * amp_a
                    elif idx in (6, 7):
                        x_c -= sgn * amp_a; y_c -= sgn * amp_a
                    elif idx in (8, 11):
                        z_c += sgn * (0.65 * amp_a)
                    elif idx in (9, 10):
                        z_c -= sgn * (0.65 * amp_a)
                if el == "Ni":
                    ni_l += 1
                    sp24.append("Ni1" if ni_l == 1 else "Ni2")
                else:
                    sp24.append(el)
                cart24.append([x_c, y_c, z_c])
        spos24 = np.asarray(cart24, dtype=float) @ inv24
        # Exact Ni-O-Ni bond angle for this displacement amplitude (d_NiOap ~ 1.96 A)
        half_ang = math.degrees(math.atan2(amp_a * math.sqrt(2.0), 1.958))
        ang_deg = round(180.0 - 2.0 * half_ang, 2)
        rt = run_scf(work, f"tilt24_{label}", cell24, sp24, spos24, upfs, pdir, mpi_cmd, npool, env,
                     ecutwfc=50.0, kgrid=(4, 4, 2))
        rt["amp_a"] = amp_a
        rt["ni_o_ni_angle_deg"] = ang_deg
        tilt_pes.append(rt)
        print(f"  {label:12s} ({ang_deg:6.2f} deg): E={rt['e_ev_per_atom']:.6f} eV/at ({rt['elapsed_s']}s)", flush=True)

    e_flat = tilt_pes[0]["e_ev_per_atom"]
    for rt in tilt_pes:
        rt["de_vs_flat_mev_at"] = round((rt["e_ev_per_atom"] - e_flat) * 1000.0, 2)
    res["tilt_pes_24atom_50ry"] = tilt_pes

    (OUT_DIR / "phase10_stage2a_anion_tilt_results.json").write_text(json.dumps(res, indent=2))
    print("[p10-2a] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
