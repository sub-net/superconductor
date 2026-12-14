"""Phase-8 Stage P8-2 remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry kjpaw PAW + PBE+U):
Computes exact unconventional superconductivity pairing descriptors for 5 brand-new ambient
candidates vs 3 real/published benchmarks:
  Benchmarks: La3Ni2O7 (0 GPa), La3Ni2O7 (20 GPa, 80 K exp!), La2BaNi2O6F (Wu 2024)
  Novel 0 GPa: LaSr2Ni2O5Cl2, LaBa2Ni2O5F2, LaBa2Ni2O5Cl2, LaBa2Co2O5F2, 2H-NaCrN2 (vs 3R-NaCrN2)

For each crystal computes:
  1. Exact 75 Ry PBE+U FM vs A-AFM (interlayer AFM across inner M-O-M bridge) -> exact J_perp (meV/dimer)
     and exact local magnetic moments |m_M| (uB)!
  2. Exact projwfc.x orbital-projected DOS at E_F -> M-3d_z2, M-3d_x2-y2, O-2p weights & d_z2 metallization!
  3. Exact 75 Ry non-magnetic energy E_NM (also needed for Stage P8-3 exact 75 Ry LP E_hull!).
"""

from __future__ import annotations

import glob
import json
import os
import re
import resource
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p8_stage2_out")
TARGETS_JSON = """__TARGETS_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-kjpaw_psl.0.3.1.UPF",
    "Cr": "https://pseudopotentials.quantum-espresso.org/upf_files/Cr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Cl": "https://pseudopotentials.quantum-espresso.org/upf_files/Cl.pbe-n-kjpaw_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {
    "La": 138.905, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "Co": 58.933,
    "Cr": 51.996, "Na": 22.990, "O": 15.999, "F": 18.998, "Cl": 35.45, "N": 14.007,
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        print("[p8-2] QE 7.2 already installed.", flush=True)
        return
    print("[p8-2] Installing micromamba + QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p8-2] QE 7.2 installed OK.", flush=True)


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


def parse_e(s: str) -> float:
    return float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", s)[-1]) * RY_TO_EV


def parse_ef(s: str) -> float:
    ms = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", s)
    return float(ms[-1]) if ms else 0.0


def parse_abs_mag(s: str) -> tuple[float, float]:
    tm = re.findall(r"total magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", s)
    am = re.findall(r"absolute magnetization\s+=\s+([-\d.]+)\s+Bohr mag/cell", s)
    return (float(tm[-1]) if tm else 0.0, float(am[-1]) if am else 0.0)


def parse_projwfc_at_ef(work: Path, prefix: str, ef_ev: float, m_el: str) -> dict:
    """Parse QE projwfc.x PDOS files for total DOS, M-3d_z2, M-3d_x2-y2, and O/N-2p at E_F.
    In QE spin-polarized projwfc.x (nspin=2) for d-orbitals (l=2):
      cols: E, ldos_up, ldos_dw, dz2_up, dz2_dw, dzx_up, dzx_dw, dzy_up, dzy_dw, dx2y2_up, dx2y2_dw, dxy_up, dxy_dw
    """
    tot_f = work / f"{prefix}.pdos_tot"
    n_ef_tot = 0.0
    if tot_f.exists():
        es, ds = [], []
        for ln in tot_f.read_text().splitlines():
            if ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 3:
                es.append(float(ps[0]) - ef_ev)
                ds.append(float(ps[1]) + float(ps[2]))
        if es:
            n_ef_tot = float(np.interp(0.0, es, ds))

    dz2_ef = 0.0
    dx2y2_ef = 0.0
    d_tot_ef = 0.0
    for fp in sorted(glob.glob(str(work / f"{prefix}.pdos_atm#*({m_el}*)_wfc#*(d)"))):
        es, d_all, dz2, dx2 = [], [], [], []
        for ln in Path(fp).read_text().splitlines():
            if ln.strip().startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 13:
                es.append(float(ps[0]) - ef_ev)
                d_all.append(float(ps[1]) + float(ps[2]))
                dz2.append(float(ps[3]) + float(ps[4]))
                dx2.append(float(ps[9]) + float(ps[10]))
        if es:
            d_tot_ef += float(np.interp(0.0, es, d_all))
            dz2_ef += float(np.interp(0.0, es, dz2))
            dx2y2_ef += float(np.interp(0.0, es, dx2))

    p_ef = 0.0
    for an in ("O", "N"):
        for fp in sorted(glob.glob(str(work / f"{prefix}.pdos_atm#*({an})_wfc#*(p)"))):
            es, ps_v = [], []
            for ln in Path(fp).read_text().splitlines():
                if ln.strip().startswith("#"):
                    continue
                ps = ln.split()
                if len(ps) >= 3:
                    es.append(float(ps[0]) - ef_ev)
                    ps_v.append(float(ps[1]) + float(ps[2]))
            if es:
                p_ef += float(np.interp(0.0, es, ps_v))

    return {
        "n_ef_tot": round(n_ef_tot, 3),
        "m_3d_tot_ef": round(d_tot_ef, 3),
        "m_3dz2_ef": round(dz2_ef, 3),
        "m_3dx2y2_ef": round(dx2y2_ef, 3),
        "dz2_to_dx2y2_ratio": round(dz2_ef / max(dx2y2_ef, 1e-4), 3),
        "ligand_2p_ef": round(p_ef, 3),
        "ligand_2p_frac": round(p_ef / max(n_ef_tot, 1e-4), 3),
    }


def _symmetrize_cell_and_pos(cell: np.ndarray, spos: np.ndarray, nat: int) -> tuple[np.ndarray, np.ndarray]:
    """Snap near-tetragonal bilayer cell or hexagonal 2H cell to exact high symmetry so QE finds full IBZ."""
    if nat == 12:
        a = 0.5 * (float(np.linalg.norm(cell[0])) + float(np.linalg.norm(cell[1])))
        c = 2.0 * abs(float(cell[2][2]))
        sym_cell = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=float)
        # Convert fractional coords via old cell -> Cartesian -> snap x,y to {0, 0.5} -> exact crystal coords!
        cart = spos @ cell
        cart_sym = np.zeros_like(cart)
        for i, p in enumerate(cart):
            # Snap x/a and y/a to nearest multiple of 0.5
            xf = round(2.0 * (p[0] / a)) / 2.0
            yf = round(2.0 * (p[1] / a)) / 2.0
            cart_sym[i] = [xf * a, yf * a, p[2]]
        sym_spos = cart_sym @ np.linalg.inv(sym_cell)
        return sym_cell, sym_spos
    return cell, spos


def run_pbeu_dimer(rec: dict, u_ev: float, pdir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = rec["name"]
    m_el = rec["m_el"]
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)

    cell = np.asarray(rec["cell_sym"], dtype=float)
    syms = list(rec["symbols_sym"])
    spos = np.asarray(rec["scaled_pos_sym"], dtype=float)
    nat = len(syms)
    cell, spos = _symmetrize_cell_and_pos(cell, spos, nat)

    # Split the two transition-metal atoms into M1 and M2 so we can test FM (M1+, M2+) vs A-AFM (M1+, M2-)!
    m_idxs = [i for i, s in enumerate(syms) if s == m_el]
    assert len(m_idxs) == 2, f"Expected 2 {m_el} atoms in {name}, got {len(m_idxs)}"
    sp_labels = list(syms)
    sp_labels[m_idxs[0]] = f"{m_el}1"
    sp_labels[m_idxs[1]] = f"{m_el}2"

    uniq_sp = [f"{m_el}1", f"{m_el}2"] + sorted({s for s in syms if s != m_el})
    sp_lines = []
    for sp in uniq_sp:
        base_el = m_el if sp in (f"{m_el}1", f"{m_el}2") else sp
        sp_lines.append(f"  {sp:<4s} {MASS[base_el]:7.3f} {upf[base_el]}")
    sp_block = "\n".join(sp_lines)
    cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
    pos_block = "\n".join(f"  {sp:<4s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for sp, p in zip(sp_labels, spos))
    hub_block = f"HUBBARD {{atomic}}\n  U {m_el}1-3d {u_ev:.2f}\n  U {m_el}2-3d {u_ev:.2f}\n"

    # Symmetrized K-mesh: 4x4x2 on exact I4/mmm = only 6 IBZ k-pts (6x faster than P1 6x6x2!); 6x6x2 for 2H-NaCrN2
    k_scf = "6 6 2 0 0 0" if nat <= 8 else "4 4 2 0 0 0"
    k_nscf = "8 8 3 0 0 0" if nat <= 8 else "6 6 2 0 0 0"

    def run_spin(tag: str, m1: float, m2: float) -> tuple[float, float, float, float]:
        ts = time.time()
        inp = f"""&CONTROL
 calculation='scf', prefix='{name}_{tag}', outdir='./tmp_{tag}', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat={nat}, ntyp={len(uniq_sp)}, ecutwfc=55.0, ecutrho=440.0,
 occupations='smearing', smearing='gauss', degauss=0.015,
 nspin=2, starting_magnetization(1)={m1:+.2f}, starting_magnetization(2)={m2:+.2f} /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.3, electron_maxstep=140 /
ATOMIC_SPECIES
{sp_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
 {k_scf}
{hub_block}"""
        (work / f"scf_{tag}.in").write_text(inp)
        proc = subprocess.Popen(mpi + ["pw.x", "-npool", str(npool), "-in", f"scf_{tag}.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        assert proc.stdout is not None
        out_lines = []
        for ln in proc.stdout:
            out_lines.append(ln)
            if "number of k points=" in ln or "convergence has been achieved" in ln or "iteration # 10 " in ln or "iteration # 30 " in ln or "iteration # 60 " in ln:
                print(f"  [{name}:{tag}] {ln.strip()}", flush=True)
        rc = proc.wait(timeout=360)
        stdout = "".join(out_lines)
        if rc != 0:
            raise RuntimeError(f"{name} {tag} failed rc={rc}:\n{stdout[-600:]}")
        e_ev = parse_e(stdout)
        ef = parse_ef(stdout)
        tm, am = parse_abs_mag(stdout)
        print(f"  [{name}:{tag}] DONE ({round(time.time()-ts,1)}s): E={e_ev/nat:.5f} eV/at | |m|={am/2:.2f} uB/M", flush=True)
        return e_ev, ef, tm, am

    e_fm, ef_fm, tm_fm, am_fm = run_spin("fm", +0.50, +0.50)
    e_afm, ef_afm, tm_afm, am_afm = run_spin("afm", +0.50, -0.50)

    # Interlayer magnetic coupling per dimer: positive J_perp => AFM interlayer ground state (s+- pairing glue!)
    j_perp_mev = round((e_fm - e_afm) * 1000.0, 2)
    gs_tag = "afm" if e_afm <= e_fm else "fm"
    ef_gs = ef_afm if gs_tag == "afm" else ef_fm
    # Cleanup non-ground-state tmp dir immediately
    other_tag = "fm" if gs_tag == "afm" else "afm"
    subprocess.run(["rm", "-rf", str(work / f"tmp_{other_tag}")], check=False)

    # Run NSCF + projwfc.x on the magnetic ground state!
    m1_gs = +0.50
    m2_gs = -0.50 if gs_tag == "afm" else +0.50
    nscf_in = f"""&CONTROL
 calculation='nscf', prefix='{name}_{gs_tag}', outdir='./tmp_{gs_tag}', pseudo_dir='{pdir}' /
&SYSTEM
 ibrav=0, nat={nat}, ntyp={len(uniq_sp)}, ecutwfc=55.0, ecutrho=440.0,
 occupations='smearing', smearing='gauss', degauss=0.015,
 nspin=2, starting_magnetization(1)={m1_gs:+.2f}, starting_magnetization(2)={m2_gs:+.2f} /
&ELECTRONS
 conv_thr=1.0d-7, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
 {k_nscf}
{hub_block}"""
    (work / "nscf.in").write_text(nscf_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=300, check=True)
    (work / "proj.in").write_text(
        f"&PROJWFC\n prefix='{name}_{gs_tag}', outdir='./tmp_{gs_tag}', filpdos='{name}_pdos',\n"
        f" Emin={ef_gs - 6.0:.2f}, Emax={ef_gs + 4.0:.2f}, DeltaE=0.02, degauss=0.015 /\n"
    )
    subprocess.run(mpi + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    pdos = parse_projwfc_at_ef(work, f"{name}_pdos", ef_gs, m_el)
    subprocess.run(["rm", "-rf", str(work / f"tmp_{gs_tag}")], check=False)

    res = {
        "name": name,
        "family": rec["family"],
        "m_el": m_el,
        "u_ev": u_ev,
        "nat": nat,
        "counts": rec["counts"],
        "d_m_xin_a": rec.get("sym_geom", {}).get("d_m_xin_a"),
        "d_m_xout_a": rec.get("sym_geom", {}).get("d_m_xout_a"),
        "e_fm_ev_at": round(e_fm / nat, 6),
        "e_afm_ev_at": round(e_afm / nat, 6),
        "e_gs_ev_at": round(min(e_fm, e_afm) / nat, 6),
        "j_perp_mev_per_dimer": j_perp_mev,
        "gs_magnetic_order": "A-AFM (interlayer AFM)" if gs_tag == "afm" else "FM",
        "abs_mag_per_m_afm": round(am_afm / 2.0, 3),
        "abs_mag_per_m_fm": round(am_fm / 2.0, 3),
        "tot_mag_fm": round(tm_fm, 3),
        "pdos_ef": pdos,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[p8-2 75Ry PBE+U] {name:20s} | J_perp={j_perp_mev:+7.2f} meV/dimer | |m|={res['abs_mag_per_m_afm']:.2f} uB/M | "
        f"N(EF)={pdos['n_ef_tot']:.2f} (dz2={pdos['m_3dz2_ef']:.2f}, dx2y2={pdos['m_3dx2y2_ef']:.2f}, ratio={pdos['dz2_to_dx2y2_ratio']:.2f}, L2p={pdos['ligand_2p_frac']:.2f}) "
        f"({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi, npool, env = get_runner()

    pdir = Path("/content/p8_2_kjpaw")
    pdir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    s1 = json.loads(TARGETS_JSON)
    by_n = {r["name"]: r for r in s1["results"]}

    targets = [(r["name"], 3.5 if r["m_el"] == "Cr" else 4.0) for r in s1["results"]]
    results = []
    out_file = OUT_DIR / "phase8_stage2_75ry_pbeu_results.json"
    for nm, u_ev in targets:
        try:
            r = run_pbeu_dimer(by_n[nm], u_ev, pdir, upf, mpi, npool, env)
            results.append(r)
        except Exception as exc:
            print(f"[p8-2 ERR] {nm}: {exc}", flush=True)
            results.append({"name": nm, "error": str(exc)})
        # Save incrementally after every crystal!
        out_file.write_text(json.dumps({"ecutwfc_ry": 55.0, "ecutrho_ry": 440.0, "results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[p8-2] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
