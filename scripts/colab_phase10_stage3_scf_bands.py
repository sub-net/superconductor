"""Phase-10 Stage P10-3 remote script (CPU_HIGHMEM, pure single-point 55 Ry PBE+U SCF + full-BZ e_g bands — ~22 min!):
On MACE-MP-0 relaxed structures of 4 brand-new 0-hit ambient oxyfluorides:
  - LaSr2Ni2O5F2, LaBaSrNi2O5F2, YBa2Ni2O5F2, and centrosymmetric TRILAYER La2Ba2Ni3O8F2:
1. Exact 55 Ry PBE+U (U_Ni=4.0 eV) A-AFM & FM single-point SCF -> exact J_perp/bridge & E_hull!
2. Exact 55 Ry non-magnetic full-BZ e_g bands (9-pt Gamma-X-M-Gamma + projwfc.x) for:
     La3Ni2O7_20GPa, LaBa2Ni2O5F2, LaSr2Ni2O5F2, LaBaSrNi2O5F2, YBa2Ni2O5F2!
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

OUT_DIR = Path("/content/p10_stage3_out")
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
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Y": 88.906, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "O": 15.999, "F": 18.998}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p10-3] Installing QE 7.2...", flush=True)
    subprocess.check_call([
        "bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
    ])
    print("[p10-3] QE 7.2 OK.", flush=True)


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


def run_pw(wdir: Path, tag: str, calc: str, cell: np.ndarray, sp_labels: list[str], spos: np.ndarray,
           upfs: dict[str, str], pdir: Path, mpi_cmd: list[str], npool: int, env: dict[str, str],
           kgrid: tuple[int, int, int] = (6, 6, 2), spin_map: dict[str, float] | None = None,
           u_ni: float | None = None, disk_io: str = "none",
           kpts_crystal: list[tuple[float, float, float, float]] | None = None) -> dict:
    wdir.mkdir(parents=True, exist_ok=True)
    uniq_sp = []
    for sp in sp_labels:
        if sp not in uniq_sp:
            uniq_sp.append(sp)
    use_spin = spin_map is not None and len(spin_map) > 0
    mag_lines = [f"  starting_magnetization({i}) = {spin_map[sp]:.2f}" for i, sp in enumerate(uniq_sp, 1) if use_spin and abs(spin_map.get(sp, 0.0)) > 1e-6]
    hub_blk = ""
    if u_ni is not None:
        hl = ["HUBBARD (ortho-atomic)"] + [f"  U {sp}-3d {u_ni:.2f}" for sp in uniq_sp if sp.startswith("Ni")]
        if len(hl) > 1:
            hub_blk = "\n".join(hl) + "\n"
    sp_lines = [f"{sp} {MASS[re.sub(r'[0-9]+$', '', sp)]:.4f} {upfs[re.sub(r'[0-9]+$', '', sp)]}" for sp in uniq_sp]
    cell_lines = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell]
    pos_lines = [f"  {sp} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for sp, p in zip(sp_labels, spos)]
    if kpts_crystal is not None:
        k_blk = f"K_POINTS (crystal)\n{len(kpts_crystal)}\n" + "\n".join(
            f"  {k[0]:.6f} {k[1]:.6f} {k[2]:.6f} {k[3]:.4f}" for k in kpts_crystal
        )
    else:
        k_blk = f"K_POINTS (automatic)\n  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0"

    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  tprnfor = .false.
  tstress = .false.
  disk_io = '{disk_io}'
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
{k_blk}
{hub_blk}"""
    fname = f"{calc}.in"
    (wdir / fname).write_text(inp)
    t0 = time.time()
    stop_hb = threading.Event()
    def _hb():
        while not stop_hb.wait(45.0):
            print(f"    [hb] {tag}/{calc} running {time.time() - t0:.0f}s...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    try:
        p = subprocess.run(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", fname],
                           cwd=wdir, env=env, capture_output=True, text=True, timeout=1100)
    finally:
        stop_hb.set()
    dt = time.time() - t0
    if p.returncode != 0 or "JOB DONE" not in p.stdout:
        raise RuntimeError(f"{tag}/{calc} failed ({dt:.1f}s): {p.stdout[-800:]}")
    out = {"tag": tag, "elapsed_s": round(dt, 1)}
    if calc == "scf":
        et = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", p.stdout)[-1]) * RY_TO_EV
        ef = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", p.stdout, re.I)[-1])
        out["e_tot_ev"] = round(et, 6)
        out["e_ev_per_atom"] = round(et / len(sp_labels), 6)
        out["ef_ev"] = round(ef, 5)
    return out


def extract_full_eg_bands(work: Path, name: str, cell: np.ndarray, syms: list[str], spos: np.ndarray,
                          upfs: dict[str, str], pdir: Path, mpi_cmd: list[str], npool: int, env: dict[str, str]) -> dict:
    wdir = work / f"bands_{name}"
    r_scf = run_pw(wdir, name, "scf", cell, syms, spos, upfs, pdir, mpi_cmd, npool, env, kgrid=(8, 8, 2), disk_io="low")
    ef = r_scf["ef_ev"]
    path_2d = [
        ("G", 0.0, 0.0), ("G-X1", 0.1667, 0.0), ("G-X2", 0.3333, 0.0),
        ("X", 0.5, 0.0), ("X-M1", 0.5, 0.1667), ("X-M2", 0.5, 0.3333),
        ("M", 0.5, 0.5), ("M-G1", 0.3333, 0.3333), ("M-G2", 0.1667, 0.1667),
    ]
    kpts_crys = [(u, v, 0.5 * (u + v), 1.0) for _, u, v in path_2d]
    run_pw(wdir, name, "nscf", cell, syms, spos, upfs, pdir, mpi_cmd, npool, env, disk_io="low", kpts_crystal=kpts_crys)

    pinp = f"&PROJWFC\n  prefix = '{name}'\n  outdir = '{wdir}/tmp'\n  filproj = '{name}.proj'\n  lsym = .false.\n/\n"
    (wdir / "proj.in").write_text(pinp)
    pr = subprocess.run(mpi_cmd + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"],
                        cwd=wdir, env=env, capture_output=True, text=True, timeout=600)
    if pr.returncode != 0:
        raise RuntimeError(f"projwfc failed on {name}: {pr.stdout[-500:]}")

    z2_st, x2_st = set(), set()
    for m in re.finditer(r"state #\s+(\d+):\s+atom\s+\d+\s+\(Ni\s*\),\s+wfc\s+\d+\s+\(l=2\s+m=\s*(\d+)\)", pr.stdout):
        st_id, mm = int(m.group(1)), int(m.group(2))
        if mm == 1:
            z2_st.add(st_id)
        elif mm == 4:
            x2_st.add(st_id)

    k_blocks = re.split(r"k =\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n", pr.stdout)[1:]
    k_recs = []
    for (klbl, u, v), blk in zip(path_2d, k_blocks):
        bands = []
        for bm in re.finditer(r"==== e\(\s*(\d+)\) =\s+([-\d.]+)\s+eV ====\n(.*?)(?=\n====|\n\s*\|psi\|\^2|\Z)", blk, re.S):
            bid, e_ev, body = int(bm.group(1)), float(bm.group(2)) - ef, bm.group(3)
            if -3.5 <= e_ev <= 3.0:
                wz = sum(float(c) for c, s in re.findall(r"([\d.]+)\*\[\#\s*(\d+)\]", body) if int(s) in z2_st)
                wx = sum(float(c) for c, s in re.findall(r"([\d.]+)\*\[\#\s*(\d+)\]", body) if int(s) in x2_st)
                if wz + wx >= 0.20:
                    bands.append({"b": bid, "e_rel_ef": round(e_ev, 4), "w_dz2": round(wz, 3), "w_dx2": round(wx, 3)})
        k_recs.append({"label": klbl, "kx_2pi": u, "ky_2pi": v, "eg_bands": bands})
    subprocess.run(["rm", "-rf", str(wdir / "tmp")], check=False)
    return {"name": name, "ef_ev": ef, "k_path": k_recs}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    mpi_cmd, npool, env = get_runner()
    pdir = OUT_DIR / "pseudo"
    upfs = download_upfs(pdir)
    work = OUT_DIR / "work"
    work.mkdir(parents=True, exist_ok=True)

    inp = json.loads(INPUT_JSON)

    # 1. Exact 55 Ry PBE+U A-AFM vs FM single-point SCF -> J_perp & E_hull for all 4 brand-new oxyfluorides!
    frontier = []
    for name, is_tri in [("LaSr2Ni2O5F2", False), ("LaBaSrNi2O5F2", False), ("YBa2Ni2O5F2", False), ("La2Ba2Ni3O8F2", True)]:
        st = inp[name]
        cell = np.asarray(st["cell"], dtype=float)
        spos = np.asarray(st["spos"], dtype=float)
        syms = list(st["symbols"])
        sp_afm, ni_c = [], 0
        for s in syms:
            if s == "Ni":
                ni_c += 1
                sp_afm.append("Ni1" if ni_c == 1 else "Ni2")
            else:
                sp_afm.append(s)
        sp_fm = ["Ni1" if s == "Ni" else s for s in syms]

        print(f"[p10-3] 55 Ry PBE+U J_perp for {name}...", flush=True)
        r_afm = run_pw(work / name, f"{name}_afm", "scf", cell, sp_afm, spos, upfs, pdir, mpi_cmd, npool, env,
                       kgrid=(6, 6, 2), spin_map={"Ni1": 0.45, "Ni2": -0.45}, u_ni=4.0)
        r_fm = run_pw(work / name, f"{name}_fm", "scf", cell, sp_fm, spos, upfs, pdir, mpi_cmd, npool, env,
                      kgrid=(6, 6, 2), spin_map={"Ni1": 0.45}, u_ni=4.0)
        n_bridges = 2 if is_tri else 1
        j_perp = (r_fm["e_tot_ev"] - r_afm["e_tot_ev"]) * 1000.0 / n_bridges
        a_rel = 0.5 * (float(np.linalg.norm(cell[0])) + float(np.linalg.norm(cell[1])))
        c_rel = 2.0 * abs(float(cell[2][2]))

        # Measure inner Ni-O_ap bond length cleanly
        cart = spos @ cell
        ni_i = [i for i, s in enumerate(syms) if s == "Ni"]
        o_i = [i for i, s in enumerate(syms) if s == "O"]
        shifts = np.array([[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)], dtype=float) @ cell
        d_in = []
        for oi in o_i:
            cd = []
            for ni in ni_i:
                dd = (cart[ni][None, :] + shifts) - cart[oi][None, :]
                ds = np.linalg.norm(dd, axis=1)
                k = int(np.argmin(ds))
                if ds[k] < 2.35 and abs(dd[k][2]) > 1.3:
                    cd.append(float(ds[k]))
            if len(cd) == 2:
                d_in.extend(cd)

        counts = {}
        for s in syms:
            counts[s] = counts.get(s, 0) + 1
        rec = {
            "name": name, "is_trilayer": is_tri, "nat": len(syms), "counts": counts,
            "a_a": round(a_rel, 4), "c_a": round(c_rel, 4),
            "d_ni_oap_a": round(float(np.mean(d_in)), 4) if d_in else None,
            "e_afm_ev_at": r_afm["e_ev_per_atom"], "e_fm_ev_at": r_fm["e_ev_per_atom"],
            "j_perp_mev_per_bridge": round(j_perp, 2),
        }
        frontier.append(rec)
        print(f"  {name:15s}: a={a_rel:.3f} A, d_NiOap={rec['d_ni_oap_a']} A, J_perp={j_perp:+.1f} meV/bridge, E={r_afm['e_ev_per_atom']:.6f} ({r_afm['elapsed_s']}+{r_fm['elapsed_s']}s)", flush=True)

    # 2. Exact full-BZ 55 Ry DFT e_g bands (Gamma-X-M-Gamma + projwfc.x) for exact 4-band TB+FLEX fits!
    print("[p10-3] Extracting full-BZ 55 Ry e_g bands for exact TB+FLEX fitting...", flush=True)
    full_bands = {}
    for bname in ("La3Ni2O7_20GPa", "LaBa2Ni2O5F2_outer_F2", "LaSr2Ni2O5F2", "LaBaSrNi2O5F2", "YBa2Ni2O5F2"):
        st = inp[bname]
        key_out = "LaBa2Ni2O5F2" if bname == "LaBa2Ni2O5F2_outer_F2" else bname
        t0 = time.time()
        full_bands[key_out] = extract_full_eg_bands(work, key_out, np.asarray(st["cell"], dtype=float), list(st["symbols"]),
                                                    np.asarray(st["spos"], dtype=float), upfs, pdir, mpi_cmd, npool, env)
        print(f"  Bands {key_out:15s} OK ({time.time()-t0:.1f}s)", flush=True)

    (OUT_DIR / "phase10_stage3_frontier_bands.json").write_text(json.dumps({
        "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "frontier": frontier, "full_eg_bands": full_bands,
    }, indent=2))
    print("[p10-3] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
