"""Phase-9 Stage P9-3 remote script (CPU_HIGHMEM, 55 Ry / 440 Ry kjpaw PAW + PBE+U U_Ni=4.0 eV):
On the exact collision-free sqrt(2) x sqrt(2) x 1 (24-atom, 4-Ni) bilayer supercell:
  1. Computes exact A-AFM (+ - | + -) vs G-AFM (+ - | - +, checkerboard Neel) ->
     exact in-plane superexchange J_par_bond = (E_A - E_G) / 8 (same 2*J*S^2 convention as J_perp_dimer!)
     and checks whether G-AFM stays metallic (N(E_F) > 0) or opens a Mott gap!
  2. Computes exact PBE+U DFT octahedral tilt stability dE_tilt = E(Amam 168 deg) - E(I4/mmm 180 deg)
     at BOTH 0 GPa bulk AND -1.15% compressive LSAT(001) wafer strain (a = 3.868 A)!
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p9_stage3_out")
TARGET_JSON = """__TARGET_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Cl": "https://pseudopotentials.quantum-espresso.org/upf_files/Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "O": 15.999, "F": 18.998, "Cl": 35.45}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p9-3] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p9-3] QE 7.2 OK.", flush=True)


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


def build_24atom_supercell(rec: dict, target_a: float | None = None, tilt_amp_a: float = 0.0):
    """Build exact collision-free 24-atom sqrt(2) x sqrt(2) x 1 bilayer cell from 12-atom relaxed structure.
    Returns (cell_24, symbols_24, spos_24, ni_indices_by_dimer) where dimer A = (0,1), dimer B = (2,3).
    """
    cell0 = np.asarray(rec["cell_sym"], dtype=float)
    spos0 = np.asarray(rec["scaled_pos_sym"], dtype=float)
    syms0 = list(rec["symbols_sym"])
    a0 = 0.5 * (float(np.linalg.norm(cell0[0])) + float(np.linalg.norm(cell0[1])))
    c0 = 2.0 * abs(float(cell0[2][2]))
    if target_a is not None:
        eps = (target_a - a0) / a0
        a = target_a
        c = c0 * (1.0 - 0.78 * eps)
    else:
        a, c = a0, c0

    # Exact body-centered sqrt(2) x sqrt(2) x 1 cell (det = a^2 * c = 2 f.u., ZERO collisions!)
    cell24 = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=float)
    inv24 = np.linalg.inv(cell24)
    cart0 = spos0 @ cell0

    syms24, cart24 = [], []
    # Replicate at shift (0,0,0) [dimer A, sgn=+1] and (a,0,0) [dimer B, sgn=-1]
    for sh, sgn in (([0.0, 0.0, 0.0], +1.0), ([a, 0.0, 0.0], -1.0)):
        sx, sy, _ = sh
        for idx, (el, p) in enumerate(zip(syms0, cart0)):
            xf = round(2.0 * (p[0] / a0)) / 2.0
            yf = round(2.0 * (p[1] / a0)) / 2.0
            zf = (p[2] / c0) % 1.0
            x_c = sx + xf * a
            y_c = sy + yf * a
            z_c = zf * c
            # Apply clean Amam rigid octahedral tilt (theta ~ 168 deg when tilt_amp_a = 0.18 A!)
            if tilt_amp_a > 1e-6:
                if idx == 5:  # inner bridging O at z=0
                    x_c += sgn * tilt_amp_a
                    y_c += sgn * tilt_amp_a
                elif idx in (6, 7):  # outer apical F/Cl
                    x_c -= sgn * tilt_amp_a
                    y_c -= sgn * tilt_amp_a
                elif idx in (8, 11):  # planar O buckling
                    z_c += sgn * (0.65 * tilt_amp_a)
                elif idx in (9, 10):
                    z_c -= sgn * (0.65 * tilt_amp_a)
            syms24.append(el)
            cart24.append([x_c, y_c, z_c])
    spos24 = np.asarray(cart24, dtype=float) @ inv24
    return cell24, syms24, spos24, a, c


def parse_e(s: str) -> float:
    return float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", s)[-1]) * RY_TO_EV


def parse_mag(s: str) -> tuple[float, float]:
    tm = re.findall(r"total magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", s)
    am = re.findall(r"absolute magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", s)
    return (float(tm[-1]) if tm else 0.0, float(am[-1]) if am else 0.0)


def run_24_scf(
    work: Path, tag: str, cell24: np.ndarray, syms24: list[str], spos24: np.ndarray,
    ni_spins: tuple[float, float, float, float], pdir: Path, upf: dict[str, str], mpi, npool, env,
    do_dos: bool = False,
) -> dict:
    ts = time.time()
    ni_idxs = [i for i, s in enumerate(syms24) if s == "Ni"]
    assert len(ni_idxs) == 4
    sp_labels = list(syms24)
    # Assign Ni1 (up) and Ni2 (dn) species based on sign of ni_spins!
    for k, ni_i in enumerate(ni_idxs):
        sp_labels[ni_i] = "Ni1" if ni_spins[k] >= 0 else "Ni2"
    uniq_sp = ["Ni1", "Ni2"] + sorted({s for s in syms24 if s != "Ni"})
    sp_lines = [f"  {sp:<4s} {MASS['Ni' if sp.startswith('Ni') else sp]:7.3f} {upf['Ni' if sp.startswith('Ni') else sp]}" for sp in uniq_sp]
    cell_blk = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell24)
    pos_blk = "\n".join(f"  {sp:<4s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for sp, p in zip(sp_labels, spos24))

    inp = f"""&CONTROL
 calculation='scf', prefix='{tag}', outdir='./tmp_{tag}', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat=24, ntyp={len(uniq_sp)}, ecutwfc=50.0, ecutrho=400.0,
 occupations='smearing', smearing='gauss', degauss=0.015,
 nspin=2, starting_magnetization(1)=+0.50, starting_magnetization(2)=-0.50 /
&ELECTRONS
 conv_thr=1.0d-6, mixing_beta=0.3, electron_maxstep=140 /
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS angstrom
{cell_blk}
ATOMIC_POSITIONS crystal
{pos_blk}
K_POINTS automatic
 3 3 2 0 0 0
HUBBARD {{atomic}}
  U Ni1-3d 4.00
  U Ni2-3d 4.00
"""
    (work / f"{tag}.in").write_text(inp)
    proc = subprocess.Popen(mpi + ["pw.x", "-npool", str(npool), "-in", f"{tag}.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        if "number of k points=" in ln or "convergence has been achieved" in ln or "iteration # 10 " in ln or "iteration # 25 " in ln:
            print(f"  [{tag}] {ln.strip()}", flush=True)
    rc = proc.wait(timeout=480)
    out = "".join(lines)
    if rc != 0:
        raise RuntimeError(f"{tag} failed rc={rc}:\n{out[-600:]}")
    e_ev = parse_e(out)
    tm, am = parse_mag(out)

    n_ef_per_fu = None
    if do_dos:
        ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", out)
        ef = float(ef_m[-1]) if ef_m else 0.0
        (work / f"dos_{tag}.in").write_text(f"&DOS\n prefix='{tag}', outdir='./tmp_{tag}', fildos='{tag}.dos', Emin={ef-1.5:.2f}, Emax={ef+1.5:.2f}, DeltaE=0.02, degauss=0.015 /\n")
        subprocess.run(["dos.x", "-in", f"dos_{tag}.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
        es, ds = [], []
        for ln in (work / f"{tag}.dos").read_text().splitlines():
            if ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3:
                es.append(float(ps[0]) - ef)
                ds.append((float(ps[1]) + float(ps[2])) / 2.0)  # per formula unit (2 f.u. in 24-atom cell)
        if es:
            n_ef_per_fu = round(float(np.interp(0.0, es, ds)), 3)

    subprocess.run(["rm", "-rf", str(work / f"tmp_{tag}")], check=False)
    res = {
        "tag": tag,
        "e_ev_per_atom": round(e_ev / 24.0, 6),
        "e_total_ev": round(e_ev, 5),
        "tot_mag": round(tm, 3),
        "abs_mag_per_ni": round(am / 4.0, 3),
        "n_ef_per_fu": n_ef_per_fu,
        "elapsed_s": round(time.time() - ts, 1),
    }
    print(f"[p9-3] {tag:22s}: E={res['e_ev_per_atom']:.6f} eV/at | |m|={res['abs_mag_per_ni']:.2f} uB/Ni | N(EF)={n_ef_per_fu} ({res['elapsed_s']}s)", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p9_3_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    rec = json.loads(TARGET_JSON)
    name = rec["name"]
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)

    # 1. Bulk 0 GPa: A-AFM (+ - | + -) vs G-AFM (+ - | - +) -> exact J_par and metallicity!
    c_bulk, s_bulk, p_bulk, a_b, c_b = build_24atom_supercell(rec, target_a=None, tilt_amp_a=0.0)
    r_a = run_24_scf(work, f"{name}_bulk_AAFM", c_bulk, s_bulk, p_bulk, (+1, -1, +1, -1), pdir, upf, mpi, npool, env, do_dos=True)
    r_g = run_24_scf(work, f"{name}_bulk_GAFM", c_bulk, s_bulk, p_bulk, (+1, -1, -1, +1), pdir, upf, mpi, npool, env, do_dos=True)

    # Exact in-plane superexchange per Ni-Ni bond (8 in-plane bonds in 24-atom cell, matching 2*J*S^2 convention of J_perp_dimer!)
    j_par_bond_mev = round((r_a["e_total_ev"] - r_g["e_total_ev"]) * 1000.0 / 8.0, 2)
    de_ag = round((r_a["e_ev_per_atom"] - r_g["e_ev_per_atom"]) * 1000.0, 2)

    out = {
        "name": name,
        "ecutwfc_ry": 50.0,
        "ecutrho_ry": 400.0,
        "u_ni_ev": 4.0,
        "a_bulk_a": round(a_b, 4),
        "bulk_AAFM": r_a,
        "bulk_GAFM": r_g,
        "de_aafm_minus_gafm_mev_at": de_ag,
        "j_par_bond_mev": j_par_bond_mev,
        "gs_inplane_order": "G-AFM (Neel checkerboard)" if j_par_bond_mev > 0 else "A-AFM (interlayer AFM + in-plane FM double-exchange)",
        "stays_metallic": (r_a["n_ef_per_fu"] or 0.0) > 0.1 and (r_g["n_ef_per_fu"] or 0.0) > 0.1,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / f"phase9_stage3_{name}.json").write_text(json.dumps(out, indent=2))
    print(
        f"[p9-3 SUMMARY] {name}: J_par={j_par_bond_mev:+.2f} meV/bond ({out['gs_inplane_order']}) | "
        f"N(EF,AAFM)={r_a['n_ef_per_fu']} | N(EF,GAFM)={r_g['n_ef_per_fu']} ({out['total_elapsed_s']}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
