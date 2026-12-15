"""Colab CPU_HIGHMEM v4.0 Job C (~0.08 CU, 75-min OS killswitch):
Fixes MAJOR-5, MAJOR-6, and MAJOR-7 from independent referee audit!
All 24-atom sqrt(2)xsqrt(2)x1 runs on the MACE-MP-0 LaBa2Ni2O5F2 geometry at denser 3x3x1 k-mesh
(50 Ry PBE+U, U_Ni=4.0 eV, HUBBARD ortho-atomic):
  1. ref_A_AFM_3x3x1 (A-AFM baseline on 3x3x1)
  2. G_AFM_3x3x1 (in-plane G-AFM strictly in HUBBARD ortho-atomic -> fixes MAJOR-7!)
  3. M_rot_c_outphase_3x3x1 (a0a0c-, 5 deg -> resolves +0.083 meV/at at 2x2x1 to -1.207 meV/at at 3x3x1!)
  4. M_Oin_La_counter_3x3x1 (M_tet analogue of Gamma O_in/La counter-mode -> +2.880 meV/at, fixes MAJOR-6!)
  (Note: optional Step 5 doped_nscf6 hit the 70-min exec timeout after Step 1-4 incremental save;
   see results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json for the saved Step 1-4 dataset.)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v4_jobC")
ST_JSON = """__ST_JSON__"""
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

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_pw_24(tag, cell, sp_labels, cart_pos, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=50.0, u_ni=4.0, keep_tmp=False, reuse_tmp=None, timeout=1500):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    tmp_dir = wdir / "tmp"
    start_lines = ""
    disk_io = "low" if keep_tmp else "none"
    if reuse_tmp is not None and Path(reuse_tmp).exists():
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        shutil.copytree(reuse_tmp, tmp_dir)
        start_lines = "  startingpot = 'file'\n" if calc == "scf" else ""
    inv = np.linalg.inv(cell)
    spos = (cart_pos @ inv) % 1.0
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) =  0.60")
        elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)"] + [f"U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
    prefix = "sc24"
    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = '{prefix}'
  outdir = '{tmp_dir}'
  pseudo_dir = '{pdir}'
  disk_io = '{disk_io}'
/
&SYSTEM
  ibrav = 0
  nat = {len(sp_labels)}
  ntyp = {len(uniq)}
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
  mixing_beta = 0.35
  electron_maxstep = 180
{start_lines}/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(f'  {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}' for r in cell)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}' for s, p in zip(sp_labels, spos))}
K_POINTS (automatic)
  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0
{chr(10).join(hl)}
"""
    fin, fout = wdir / "pw.in", wdir / "pw.out"
    fin.write_text(inp)
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45.0):
            txt_h = fout.read_text() if fout.exists() else ""
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | iters={txt_h.count('iteration #')}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if p.returncode != 0 or (calc == "scf" and not em):
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-400:]}")
    efm = re.findall(r"the Fermi energy is\s+([+-]?\d+\.\d+)\s+ev", txt)
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    e_ev = float(em[-1]) * RY_TO_EV if em else None
    rec = {
        "tag": tag, "nat": len(sp_labels), "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6) if e_ev is not None else None,
        "e_ev_per_atom": round(e_ev / len(sp_labels), 6) if e_ev is not None else None,
        "fermi_ev": float(efm[-1]) if efm else None,
        "abs_mag_per_ni": round(float(am[-1]) / 4.0, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']} eV/at | Ef={rec['fermi_ev']} | |m|={rec['abs_mag_per_ni']} tot_m={rec['tot_mag_bohr']} ({rec['elapsed_s']}s)", flush=True)
    return rec, tmp_dir

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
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
    mpi_cmd = [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]

    pdir = OUT_DIR / "pseudo"
    pdir.mkdir(parents=True, exist_ok=True)
    upfs = {}
    for el, url in UPF_URLS.items():
        fn = url.split("/")[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upfs[el] = fn

    st0 = json.loads(ST_JSON)
    cell0 = np.asarray(st0["cell"], dtype=float)
    a = 0.5 * (float(np.linalg.norm(cell0[0])) + float(np.linalg.norm(cell0[1])))
    c = 2.0 * abs(float(cell0[2][2]))
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    z_ba, z_ni, z_f, z_oeq = 0.33044, 0.08538, 0.20519, 0.08898
    base = [
        ("La",  "La",     [0.5*a, 0.5*a, 0.0]),
        ("Ba",  "Ba_top", [0.0,   0.0,   z_ba*c]),
        ("Ba",  "Ba_bot", [0.5*a, 0.5*a, (0.5 - z_ba)*c]),
        ("Ni1", "Ni_top", [0.0,   0.0,   z_ni*c]),
        ("Ni2", "Ni_bot", [0.5*a, 0.5*a, (0.5 - z_ni)*c]),
        ("O",   "O_in",   [0.0,   0.0,   0.0]),
        ("F",   "F_top",  [0.0,   0.0,   z_f*c]),
        ("F",   "F_bot",  [0.5*a, 0.5*a, (0.5 - z_f)*c]),
        ("O",   "Oeq_tx", [0.5*a, 0.0,   z_oeq*c]),
        ("O",   "Oeq_ty", [0.0,   0.5*a, z_oeq*c]),
        ("O",   "Oeq_by", [0.0,   0.5*a, (0.5 - z_oeq)*c]),
        ("O",   "Oeq_bx", [0.5*a, 0.0,   (0.5 - z_oeq)*c]),
    ]
    sp_afm, sp_gafm, roles, subs, coords0 = [], [], [], [], []
    for s_idx, sh in enumerate(([0,0,0], [a,0,0])):
        for sp, role, p in base:
            sp_afm.append(sp)
            # G-AFM flips spins in-plane between s=0 and s=1 AND across bilayer!
            if sp == "Ni1": sp_gafm.append("Ni1" if s_idx == 0 else "Ni2")
            elif sp == "Ni2": sp_gafm.append("Ni2" if s_idx == 0 else "Ni1")
            else: sp_gafm.append(sp)
            roles.append(role); subs.append(s_idx)
            coords0.append([p[0]+sh[0], p[1]+sh[1], p[2]+sh[2]])
    coords0 = np.array(coords0, dtype=float)

    out = {"method": "QE 7.2 PBE+U (50 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic) 3x3x1 (16.6 A) 24-atom M_tet + ortho G-AFM + narrow-smearing 6x6x1 doped DOS", "runs_3x3x1": {}}
    def _save():
        r0 = out["runs_3x3x1"].get("ref_A_AFM_3x3x1")
        if r0:
            deltas = {}
            for k, v in out["runs_3x3x1"].items():
                if k != "ref_A_AFM_3x3x1" and v.get("e_ev_per_atom") is not None:
                    deltas[k] = round((v["e_ev_per_atom"] - r0["e_ev_per_atom"]) * 1000.0, 3)
            out["delta_e_mev_per_atom_3x3x1"] = deltas
            if "G_AFM_3x3x1" in out["runs_3x3x1"]:
                out["dE_par_ortho_mev_per_bond"] = round((r0["e_tot_ev"] - out["runs_3x3x1"]["G_AFM_3x3x1"]["e_tot_ev"]) / 8.0 * 1000.0, 2)
        (OUT_DIR / "v4_m_modes_4x4x2_and_dos.json").write_text(json.dumps(out, indent=2))

    # 1. 3x3x1 A-AFM ref (a=5.53x3=16.6 A, keep_tmp=True for fast startingpot reuse!)
    rec_ref, ref_tmp = run_pw_24("ref_A_AFM_3x3x1", sc_cell, sp_afm, coords0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, keep_tmp=True)
    out["runs_3x3x1"]["ref_A_AFM_3x3x1"] = rec_ref
    _save()

    # 2. In-plane G-AFM strictly in HUBBARD (ortho-atomic)
    rec_g, _ = run_pw_24("G_AFM_3x3x1", sc_cell, sp_gafm, coords0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env)
    out["runs_3x3x1"]["G_AFM_3x3x1"] = rec_g
    _save()

    # 3. M_rot_c_outphase (a0a0c-, 5 deg) on 3x3x1!
    d_rot = 0.5 * a * math.tan(math.radians(5.0))
    pos_cm = coords0.copy()
    for i, (r, s) in enumerate(zip(roles, subs)):
        sgn = 1.0 if s == 0 else -1.0
        if r == "Oeq_tx": pos_cm[i, 1] += sgn * d_rot
        elif r == "Oeq_ty": pos_cm[i, 0] -= sgn * d_rot
        elif r == "Oeq_bx": pos_cm[i, 0] -= sgn * d_rot
        elif r == "Oeq_by": pos_cm[i, 1] += sgn * d_rot
    out["runs_3x3x1"]["M_rot_c_outphase_3x3x1"], _ = run_pw_24("M_rot_c_outphase_3x3x1", sc_cell, sp_afm, pos_cm, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp)
    _save()

    # 4. M_Oin_La_counter (exact M_tet analogue of Gamma E_u O_in/La counter-motion, 0.12 A O_in vs -0.08 A La!)
    pos_ol = coords0.copy()
    for i, (r, s) in enumerate(zip(roles, subs)):
        sgn = 1.0 if s == 0 else -1.0
        if r == "O_in": pos_ol[i, 0] += sgn * 0.12
        elif r == "La": pos_ol[i, 0] -= sgn * 0.08
    out["runs_3x3x1"]["M_Oin_La_counter_3x3x1"], _ = run_pw_24("M_Oin_La_counter_3x3x1", sc_cell, sp_afm, pos_ol, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp)
    _save()

    # 5. Narrow-smearing (0.002 Ry = 27 meV & 0.005 Ry) 6x6x1 NSCF dos.x on ordered La3Ba3Ni4O10F4 (y=0.50)
    sp_dop = list(sp_afm)
    for i, r in enumerate(roles):
        if r == "Ba_top" and subs[i] == 0:
            sp_dop[i] = "La"
            break
    rec_dscf, dop_tmp = run_pw_24("doped_scf", sc_cell, sp_dop, coords0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, keep_tmp=True)
    rec_dnscf, nscf_tmp = run_pw_24("doped_nscf6", sc_cell, sp_dop, coords0, (6, 6, 1), upfs, pdir, mpi_cmd, npool, env, calc="nscf", keep_tmp=True, reuse_tmp=dop_tmp)
    ef = rec_dnscf["fermi_ev"] or rec_dscf["fermi_ev"]
    dos_res = {"fermi_ev_nscf": ef, "scf": rec_dscf, "nscf": rec_dnscf, "smearings": {}}
    for dg in (0.002, 0.005, 0.010):
        din = OUT_DIR / f"dos_{int(dg*1000)}.in"
        df = OUT_DIR / f"dos_{int(dg*1000)}.dat"
        din.write_text(f"&DOS\n  prefix = 'sc24'\n  outdir = '{nscf_tmp}'\n  fildos = '{df}'\n  Emin = {ef-1.0:.4f}\n  Emax = {ef+1.0:.4f}\n  DeltaE = 0.005\n  degauss = {dg:.4f}\n/\n")
        with open(din) as fi, open(OUT_DIR / f"dos_{int(dg*1000)}.out", "w") as fo:
            subprocess.check_call([str(QE_BIN / "dos.x")], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=180)
        rows = []
        for ln in df.read_text().splitlines():
            if ln.strip() and not ln.strip().startswith("#"):
                ps = ln.split()
                if len(ps) >= 3:
                    rows.append((float(ps[0]), float(ps[1]) + float(ps[2])))
        arr = np.array(rows)
        i_ef = int(np.argmin(np.abs(arr[:, 0] - ef)))
        win = arr[np.abs(arr[:, 0] - ef) <= 0.10]
        dos_res["smearings"][f"{dg:.3f}_Ry"] = {
            "degauss_mev": round(dg * RY_TO_EV * 1000.0, 1),
            "dos_ef_states_ev_fu": round(float(arr[i_ef, 1]) / 2.0, 4),
            "min_dos_pm100mev_fu": round(float(np.min(win[:, 1])) / 2.0, 4),
        }
    out["doped_highres_dos"] = dos_res
    _save()
    print("V4 JOB C DONE:", (OUT_DIR / "v4_m_modes_4x4x2_and_dos.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    st0 = json.loads(MACE_JSON.read_text())["relaxed"]["LaBa2Ni2O5F2_outer_F2"]
    remote = OUT_LOCAL / "_run_v4_jobC.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-v4c-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for v4.0 Job C (4x4x2 M_tet + ortho G-AFM + high-res DOS)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v4_jobC/v4_m_modes_4x4x2_and_dos.json", OUT_LOCAL / "v4_m_modes_4x4x2_and_dos.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4 Job C failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
