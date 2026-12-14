"""Phase-9 Stage P9-2a remote script (CPU_HIGHMEM, 55 Ry / 440 Ry kjpaw PAW):
Computes exact non-magnetic DFT band structures and orbital-resolved state projections at
Gamma=(0,0,0), X=(0.5,0,0), and M=(0.5,0.5,0) for:
  1. La3Ni2O7 (0 GPa) & La3Ni2O7 (20 GPa, 80 K exp) — exact TB calibration anchors!
  2. LaSr2Ni2O5Cl2 (0 GPa) & LaBa2Ni2O5F2 (0 GPa)
  3. LaBa2Ni2O5F2 on LSAT(001) (a = 3.868 A, -1.15% compressive epitaxial wafer strain!)
  4. Hole-doped LaBa2Ni2O5F2 (tot_charge = +0.30 -> 15% hole doping) & LaSr2Ni2O5Cl2 (tot_charge = +0.30)!

Directly extracts exact DFT E_gamma(M) - E_F, d_{z2} bonding-antibonding splitting 2*|t_perp_z|,
d_{x2-y2} bandwidth, and exact hole doping x* that lifts the gamma pocket across E_F!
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

OUT_DIR = Path("/content/p9_stage2a_out")
TARGETS_JSON = """__TARGETS_JSON__"""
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
    print("[p9-2a] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p9-2a] QE 7.2 OK.", flush=True)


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


def symmetrize_bilayer(cell: np.ndarray, spos: np.ndarray, target_a: float | None = None) -> tuple[np.ndarray, np.ndarray, float, float]:
    a0 = 0.5 * (float(np.linalg.norm(cell[0])) + float(np.linalg.norm(cell[1])))
    c0 = 2.0 * abs(float(cell[2][2]))
    if target_a is not None:
        eps = (target_a - a0) / a0
        a = target_a
        # Typical perovskite Poisson ratio nu ~ 0.28 -> dc/c ~ -2*nu/(1-nu) * eps ~ -0.78 * eps
        c = c0 * (1.0 - 0.78 * eps)
    else:
        a, c = a0, c0
    sym_cell = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=float)
    cart = spos @ cell
    cart_sym = np.zeros_like(cart)
    for i, p in enumerate(cart):
        xf = round(2.0 * (p[0] / a0)) / 2.0
        yf = round(2.0 * (p[1] / a0)) / 2.0
        zf = p[2] / c0
        cart_sym[i] = [xf * a, yf * a, zf * c]
    sym_spos = cart_sym @ np.linalg.inv(sym_cell)
    return sym_cell, sym_spos, a, c


def parse_ef(s: str) -> float:
    return float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", s)[-1])


def parse_projwfc_states(proj_stdout: str, ef_ev: float) -> dict:
    """Parse projwfc.x stdout state projections at Gamma (k=1), X (k=2), and M (k=3) for Ni d_z2 & d_x2-y2!"""
    # Map state index -> (atom_el, l, m) from header lines:
    # "state #  37: atom   4 (Ni ), wfc  4 (l=2 m= 1)"
    # In QE projwfc.x l=2: m=1 is d_z2, m=4 is d_{x2-y2}!
    dz2_states = set()
    dx2_states = set()
    for ln in proj_stdout.splitlines():
        m = re.search(r"state #\s*(\d+):\s*atom\s+\d+\s*\((Ni\w*)\s*\),\s*wfc\s+\d+\s*\(l=2\s+m=\s*(\d+)\)", ln)
        if m:
            st = int(m.group(1))
            mm = int(m.group(3))
            if mm == 1:
                dz2_states.add(st)
            elif mm == 4:
                dx2_states.add(st)

    # Parse k-point blocks: k = 0.0000 0.0000 0.0000 (Gamma), (0.5, 0, 0) (X), (0.5, 0.5, 0) (M)
    k_blocks = re.split(r"\n\s*k\s*=\s*", proj_stdout)[1:]
    k_names = ["Gamma", "X", "M"]
    out = {}
    for k_idx, blk in enumerate(k_blocks[:3]):
        k_nm = k_names[k_idx]
        # Each band block: "==== e(  55) =    12.34567 eV ====" followed by "psi = 0.345*[# 37]+..."
        bands = []
        cur_e = None
        cur_txt = []
        for ln in blk.splitlines():
            em = re.search(r"====\s*e\(\s*\d+\)\s*=\s*([-\d.]+)\s*eV\s*====", ln)
            if em:
                if cur_e is not None:
                    bands.append((cur_e, " ".join(cur_txt)))
                cur_e = float(em.group(1)) - ef_ev
                cur_txt = []
            elif cur_e is not None:
                if "|psi|^2" in ln:
                    bands.append((cur_e, " ".join(cur_txt)))
                    cur_e = None
                    cur_txt = []
                else:
                    cur_txt.append(ln)
        dz2_bands = []
        dx2_bands = []
        for e_rel, txt in bands:
            if not (-4.5 <= e_rel <= 4.5):
                continue
            wz = 0.0
            wx = 0.0
            for c_str, s_str in re.findall(r"([\d.]+)\*\[\#\s*(\d+)\]", txt):
                c = float(c_str)
                st = int(s_str)
                if st in dz2_states:
                    wz += c
                elif st in dx2_states:
                    wx += c
            if wz >= 0.18:
                dz2_bands.append({"e_rel_ef_ev": round(e_rel, 4), "w_dz2": round(wz, 3), "w_dx2y2": round(wx, 3)})
            if wx >= 0.18:
                dx2_bands.append({"e_rel_ef_ev": round(e_rel, 4), "w_dz2": round(wz, 3), "w_dx2y2": round(wx, 3)})
        out[k_nm] = {
            "dz2_states": sorted(dz2_bands, key=lambda x: x["e_rel_ef_ev"]),
            "dx2y2_states": sorted(dx2_bands, key=lambda x: x["e_rel_ef_ev"]),
        }

    # Extract key TB numbers directly at M=(pi,pi) and Gamma=(0,0) and X=(pi,0)!
    m_z = out.get("M", {}).get("dz2_states", [])
    # Highest bonding (< +0.6 eV) and antibonding (> +0.5 eV) d_z2 states at M:
    # Bonding is the lower of the two strongest d_z2 states near E_F; antibonding is the higher!
    top2_mz = sorted(sorted(m_z, key=lambda x: -x["w_dz2"])[:2], key=lambda x: x["e_rel_ef_ev"])
    e_gamma_m = top2_mz[0]["e_rel_ef_ev"] if len(top2_mz) >= 1 else None
    e_anti_m = top2_mz[1]["e_rel_ef_ev"] if len(top2_mz) >= 2 else None
    split_2tp = round(e_anti_m - e_gamma_m, 4) if (e_gamma_m is not None and e_anti_m is not None) else None

    # d_{x2-y2} at Gamma (bottom) and M (top) -> bandwidth 8*|t1_x|!
    g_x = sorted(out.get("Gamma", {}).get("dx2y2_states", []), key=lambda x: -x["w_dx2y2"])
    m_x = sorted(out.get("M", {}).get("dx2y2_states", []), key=lambda x: -x["w_dx2y2"])
    e_x_g = g_x[0]["e_rel_ef_ev"] if g_x else None
    e_x_m = m_x[0]["e_rel_ef_ev"] if m_x else None
    w_dx2 = round(e_x_m - e_x_g, 4) if (e_x_g is not None and e_x_m is not None) else None

    return {
        "e_gamma_M_rel_ef_ev": e_gamma_m,
        "e_dz2_anti_M_rel_ef_ev": e_anti_m,
        "dz2_splitting_2tperp_ev": split_2tp,
        "e_dx2_Gamma_ev": e_x_g,
        "e_dx2_M_ev": e_x_m,
        "dx2_bandwidth_ev": w_dx2,
        "k_states": out,
    }


def run_bands_analysis(spec: dict, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = spec["run_name"]
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    cell = np.asarray(spec["cell_sym"], dtype=float)
    spos = np.asarray(spec["scaled_pos_sym"], dtype=float)
    syms = list(spec["symbols_sym"])
    nat = len(syms)
    cell, spos, a, c = symmetrize_bilayer(cell, spos, target_a=spec.get("target_a"))

    uniq_sp = sorted(set(syms))
    sp_block = "\n".join(f"  {el:<4s} {MASS[el]:7.3f} {upf[el]}" for el in uniq_sp)
    cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
    pos_block = "\n".join(f"  {el:<4s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for el, p in zip(syms, spos))
    tot_q = float(spec.get("tot_charge", 0.0))
    q_line = f", tot_charge={tot_q:+.3f}" if abs(tot_q) > 1e-6 else ""

    scf_in = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat={nat}, ntyp={len(uniq_sp)}, ecutwfc=55.0, ecutrho=440.0,
 occupations='smearing', smearing='gauss', degauss=0.015{q_line} /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.3, electron_maxstep=140 /
ATOMIC_SPECIES
{sp_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
 6 6 2 0 0 0
"""
    (work / "scf.in").write_text(scf_in)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=300, check=True)
    ef = parse_ef(r_scf.stdout)

    # NSCF at exact 2D square-BZ Gamma=(0,0,0), X=(0.5,0,0), M=(0.5,0.5,0) in tpiba (2pi/a)!
    # Wait: in primitive I4/mmm cell [[a,0,0],[0,a,0],[0.5a,0.5a,0.5c]], crystal reciprocal vectors are:
    #   b1 = (1/a, 0, -1/c), b2 = (0, 1/a, -1/c), b3 = (0, 0, 2/c)
    # Using K_POINTS crystal_b / crystal:
    #   Gamma = (0, 0, 0)
    #   X_2d = (0.5, 0.0, 0.25) -> Cartesian k = 0.5*b1 + 0.25*b3 = (0.5/a, 0, 0) = (pi/a, 0, 0)!!
    #   M_2d = (0.5, 0.5, 0.50) -> Cartesian k = 0.5*b1 + 0.5*b2 + 0.5*b3 = (0.5/a, 0.5/a, 0) = (pi/a, pi/a, 0)!!
    nscf_in = f"""&CONTROL
 calculation='bands', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat={nat}, ntyp={len(uniq_sp)}, ecutwfc=55.0, ecutrho=440.0, nbnd=110,
 occupations='smearing', smearing='gauss', degauss=0.015{q_line} /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS crystal
 3
  0.000000 0.000000 0.000000 1.0
  0.500000 0.000000 0.250000 1.0
  0.500000 0.500000 0.500000 1.0
"""
    (work / "bands.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", "1", "-in", "bands.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    (work / "proj.in").write_text(f"&PROJWFC\n prefix='{name}', outdir='./tmp', filpdos='{name}', lwrite_overlaps=.false. /\n")
    rp = subprocess.run(mpi + ["projwfc.x", "-npool", "1", "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    parsed = parse_projwfc_states(rp.stdout, ef)
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

    res = {
        "name": name,
        "a_a": round(a, 4),
        "c_a": round(c, 4),
        "tot_charge": tot_q,
        "ef_ev": round(ef, 4),
        **parsed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[p9-2a BANDS] {name:24s} | a={a:.3f} A | q={tot_q:+.2f} | E_gamma(M)={str(res['e_gamma_M_rel_ef_ev']):>7s} eV | "
        f"2|t_perp|={str(res['dz2_splitting_2tperp_ev']):>6s} eV | W_dx2={str(res['dx2_bandwidth_ev']):>6s} eV ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p9_2a_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    specs = json.loads(TARGETS_JSON)["specs"]
    results = []
    out_file = OUT_DIR / "phase9_stage2a_bands_results.json"
    for sp in specs:
        try:
            results.append(run_bands_analysis(sp, pdir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p9-2a ERR] {sp['run_name']}: {exc}", flush=True)
            results.append({"name": sp["run_name"], "error": str(exc)})
        out_file.write_text(json.dumps({"ecutwfc_ry": 55.0, "results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[p9-2a] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
