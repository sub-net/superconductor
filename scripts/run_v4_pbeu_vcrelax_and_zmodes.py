"""Colab CPU_HIGHMEM v4.0 Job A (~0.05 CU, 75-min OS killswitch):
1. Full PBE+U (55 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM) vc-relax of I4/mmm LaBa2Ni2O5F2
   (verifying a, c, d(Ni-O_ap), d(Ni-F), residual stress/forces, and 6x6x2 A-AFM vs FM dE_perp).
2. On the PBE+U-relaxed geometry:
   - Gamma z-polarized mode checks: B1g O_eq out-of-plane buckling, A2u O_in/La z-shift, F_out z-breathing (4x4x2).
   - Gamma E_u O_in/La soft-mode re-check (0.12 A, 0.24 A) at converged 6x6x2 k-mesh!
   - Inner-F swap re-check on the PBE+U-relaxed cell (6x6x2).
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

OUT_DIR = Path("/content/p10_v4_jobA")
ST_JSON = """__ST_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
BOHR_TO_A = 0.529177210903
RY_BOHR_TO_EV_A = RY_TO_EV / BOHR_TO_A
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

def run_pw(tag, cell, sp_labels, spos, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, timeout=1200, keep_tmp=False, reuse_tmp=None):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    tmp_dir = wdir / "tmp"
    start_lines = ""
    disk_io = "low" if keep_tmp else "none"
    if reuse_tmp is not None and Path(reuse_tmp).exists():
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        shutil.copytree(reuse_tmp, tmp_dir)
        start_lines = "  startingpot = 'file'\n"
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) =  0.60")
        elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)"] + [f"U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
    extra = "  forc_conv_thr = 1.5d-3\n  etot_conv_thr = 3.0d-5\n  nstep = 10\n" if calc != "scf" else ""
    ions = "&IONS\n/\n" if calc in ("relax", "vc-relax") else ""
    if calc == "vc-relax":
        ions += "&CELL\n  press = 0.0\n  press_conv_thr = 1.0\n/\n"
    tstress_flag = ".true." if (calc == "vc-relax" or tag == "scf6_afm") else ".false."
    conv_thr = "1.0d-7" if calc != "scf" else "1.0d-8"
    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = 'lbnof_v4'
  outdir = '{tmp_dir}'
  pseudo_dir = '{pdir}'
  tprnfor = .true.
  tstress = {tstress_flag}
  disk_io = '{disk_io}'
{extra}/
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
  conv_thr = {conv_thr}
  mixing_beta = 0.30
  electron_maxstep = 180
{start_lines}/
{ions}ATOMIC_SPECIES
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
            ps = re.findall(r"P=\s*([+-]?\d+\.\d+)", txt_h)
            fs = re.findall(r"Total force\s*=\s*([+-]?\d+\.\d+)", txt_h)
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | steps={txt_h.count('!    total energy')} iters={txt_h.count('iteration #')} P={ps[-1] if ps else '?'} F={fs[-1] if fs else '?'}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    timed_out = False
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if (not timed_out and p.returncode != 0) or not em:
        raise RuntimeError(f"{tag} failed: {txt[-500:]}")
    e_ev = float(em[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    pm_p = re.findall(r"P=\s*([+-]?\d+\.\d+)", txt)
    fm_f = re.findall(r"Total force\s*=\s*([+-]?\d+\.\d+)", txt)
    cell_out = np.array(cell, dtype=float)
    spos_out = np.array(spos, dtype=float)
    if calc == "vc-relax":
        cm = re.findall(r"CELL_PARAMETERS \(angstrom\)\s*\n((?:\s*[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){3})", txt)
        if cm:
            cell_out = np.array([[float(x) for x in ln.split()[:3]] for ln in cm[-1].strip().splitlines()], dtype=float)
    if calc in ("relax", "vc-relax"):
        apm = re.findall(r"ATOMIC_POSITIONS \(crystal\)\s*\n((?:\s*\S+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){" + str(len(sp_labels)) + r"})", txt)
        if apm:
            spos_out = np.array([[float(x) for x in ln.split()[1:4]] for ln in apm[-1].strip().splitlines()], dtype=float)
    rec = {
        "tag": tag, "nat": len(sp_labels), "ecutwfc_ry": ecutwfc, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / 2.0, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "pressure_kbar": float(pm_p[-1]) if pm_p else None,
        "total_force_ev_a": round(float(fm_f[-1]) * RY_BOHR_TO_EV_A, 5) if fm_f else None,
        "converged_bfgs": ("End of BFGS Geometry Optimization" in txt) if calc != "scf" else True,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} P={rec['pressure_kbar']} kbar F={rec['total_force_ev_a']} eV/A ({rec['elapsed_s']}s)", flush=True)
    return rec, cell_out, spos_out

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
    a0 = 0.5 * (float(np.linalg.norm(cell0[0])) + float(np.linalg.norm(cell0[1])))
    c0 = 2.0 * abs(float(cell0[2][2]))
    cell_init = np.array([[a0, 0.0, 0.0], [0.0, a0, 0.0], [0.5*a0, 0.5*a0, 0.5*c0]], dtype=float)
    inv0 = np.linalg.inv(cell_init)
    cart0 = [
        ("La",  [0.5*a0, 0.5*a0, 0.0]),
        ("Ba",  [0.0,    0.0,    0.33044*c0]),
        ("Ba",  [0.5*a0, 0.5*a0, 0.16956*c0]),
        ("Ni1", [0.0,    0.0,    0.08538*c0]),
        ("Ni2", [0.5*a0, 0.5*a0, 0.41462*c0]),
        ("O",   [0.0,    0.0,    0.0]),
        ("F",   [0.0,    0.0,    0.20519*c0]),
        ("F",   [0.5*a0, 0.5*a0, 0.29481*c0]),
        ("O",   [0.5*a0, 0.0,    0.08898*c0]),
        ("O",   [0.0,    0.5*a0, 0.08898*c0]),
        ("O",   [0.0,    0.5*a0, 0.41102*c0]),
        ("O",   [0.5*a0, 0.0,    0.41102*c0]),
    ]
    sp_afm = [s for s, _ in cart0]
    sp_fm = ["Ni1" if s == "Ni2" else s for s in sp_afm]
    spos0 = np.array([np.array(p) @ inv0 for _, p in cart0], dtype=float) % 1.0

    out = {"method": "QE 7.2 PBE+U (55 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM) full vc-relax + Gamma z-modes + 6x6x2 E_u check"}
    def _save():
        (OUT_DIR / "v4_lbnof_pbeu_vcrelax_zmodes.json").write_text(json.dumps(out, indent=2))

    # 1. Full PBE+U vc-relax (3x3x1 k-mesh, 50 Ry for fast ortho-atomic Hubbard stress -> verified at 55 Ry 6x6x2!)
    print("[v4-A] Step 1: Full PBE+U A-AFM vc-relax of I4/mmm LaBa2Ni2O5F2 (50 Ry 3x3x1 -> 55 Ry 6x6x2)...", flush=True)
    rec_vc, cell_r, spos_r = run_pw("vcrelax_lbnof", cell_init, sp_afm, spos0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", ecutwfc=50.0, timeout=2800)
    a_r = 0.5 * (float(np.linalg.norm(cell_r[0])) + float(np.linalg.norm(cell_r[1])))
    c_r = 2.0 * abs(float(cell_r[2][2]))
    cart_r = (spos_r % 1.0) @ cell_r
    # Extract exact symmetrized I4/mmm z-coordinates
    def wrap_z(z):
        z = (z / c_r) % 0.5
        return z
    z_ba = 0.5 * (wrap_z(cart_r[1, 2]) + (0.5 - wrap_z(cart_r[2, 2])))
    z_ni = 0.5 * (wrap_z(cart_r[3, 2]) + (0.5 - wrap_z(cart_r[4, 2])))
    z_f  = 0.5 * (wrap_z(cart_r[6, 2]) + (0.5 - wrap_z(cart_r[7, 2])))
    z_oeq = 0.25 * (wrap_z(cart_r[8, 2]) + wrap_z(cart_r[9, 2]) + (0.5 - wrap_z(cart_r[10, 2])) + (0.5 - wrap_z(cart_r[11, 2])))
    d_ni_oap = z_ni * c_r
    d_ni_f = abs(z_f - z_ni) * c_r
    d_ni_oeq = math.hypot(0.5 * a_r, (z_oeq - z_ni) * c_r)
    cell_clean = np.array([[a_r, 0.0, 0.0], [0.0, a_r, 0.0], [0.5*a_r, 0.5*a_r, 0.5*c_r]], dtype=float)
    inv_c = np.linalg.inv(cell_clean)
    cart_clean = np.array([
        [0.5*a_r, 0.5*a_r, 0.0],
        [0.0,     0.0,     z_ba*c_r],
        [0.5*a_r, 0.5*a_r, (0.5 - z_ba)*c_r],
        [0.0,     0.0,     z_ni*c_r],
        [0.5*a_r, 0.5*a_r, (0.5 - z_ni)*c_r],
        [0.0,     0.0,     0.0],
        [0.0,     0.0,     z_f*c_r],
        [0.5*a_r, 0.5*a_r, (0.5 - z_f)*c_r],
        [0.5*a_r, 0.0,     z_oeq*c_r],
        [0.0,     0.5*a_r, z_oeq*c_r],
        [0.0,     0.5*a_r, (0.5 - z_oeq)*c_r],
        [0.5*a_r, 0.0,     (0.5 - z_oeq)*c_r],
    ], dtype=float)
    spos_clean = (cart_clean @ inv_c) % 1.0
    out["vcrelax"] = {
        "run": rec_vc,
        "a_a": round(a_r, 5), "c_a": round(c_r, 5),
        "z_wyckoff": {"Ba_4e": round(0.5 - z_ba, 5), "Ni_4e": round(z_ni, 5), "F_4e": round(z_f, 5), "Oeq_8g": round(z_oeq, 5)},
        "bonds_a": {"d_Ni_Oap": round(d_ni_oap, 4), "d_Ni_F": round(d_ni_f, 4), "d_Ni_Oeq": round(d_ni_oeq, 4)},
        "cell_ang": cell_clean.tolist(),
        "spos_clean": spos_clean.tolist(),
    }
    _save()
    print(f"[v4-A] PBE+U relaxed: a={a_r:.4f} A, c={c_r:.4f} A, d(Ni-Oap)={d_ni_oap:.4f} A, d(Ni-F)={d_ni_f:.4f} A, d(Ni-Oeq)={d_ni_oeq:.4f} A", flush=True)

    # 2. Tight 6x6x2 55 Ry A-AFM & FM + inner-F swap on PBE+U-relaxed geometry (reuse startingpot for 2x speedup!)
    rec_afm6, _, _ = run_pw("scf6_afm", cell_clean, sp_afm, spos_clean, (6, 6, 2), upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0, keep_tmp=True)
    ref6_tmp = OUT_DIR / "scf6_afm" / "tmp"
    rec_fm6, _, _  = run_pw("scf6_fm",  cell_clean, sp_fm,  spos_clean, (6, 6, 2), upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0)
    sp_in = list(sp_afm); sp_in[5], sp_in[6] = "F", "O"
    rec_in6, _, _  = run_pw("scf6_innerF", cell_clean, sp_in, spos_clean, (6, 6, 2), upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0)
    out["scf_6x6x2_on_pbeu_geom"] = {
        "A_AFM": rec_afm6, "FM": rec_fm6, "inner_F_swap": rec_in6,
        "dE_perp_mev_per_bridge": round((rec_fm6["e_tot_ev"] - rec_afm6["e_tot_ev"]) * 1000.0, 2),
        "dE_inner_minus_outer_ev_fu": round(rec_in6["e_tot_ev"] - rec_afm6["e_tot_ev"], 4),
    }
    _save()

    # 3. Gamma z-polarized modes (B1g O_eq buckling, A2u O_in/La z-polar) + 6x6x2 E_u soft mode on PBE+U geometry
    z_modes = {}
    def test_disp(name, delta_cart):
        c_d = cart_clean + delta_cart
        rec_d, _, _ = run_pw(name, cell_clean, sp_afm, (c_d @ inv_c) % 1.0, (6, 6, 2), upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0, reuse_tmp=ref6_tmp)
        de = round((rec_d["e_ev_per_atom"] - rec_afm6["e_ev_per_atom"]) * 1000.0, 3)
        z_modes[name] = {"run": rec_d, "de_mev_at": de, "de_mev_fu": round(de * 12.0, 2)}
        out["gamma_6x6x2_modes_on_pbeu_geom"] = z_modes
        _save()

    # B1g out-of-plane O_eq buckling: Oeq_x (+0.08 A z), Oeq_y (-0.08 A z)
    d_b1g = np.zeros_like(cart_clean)
    d_b1g[8, 2] += 0.08; d_b1g[9, 2] -= 0.08; d_b1g[10, 2] -= 0.08; d_b1g[11, 2] += 0.08
    test_disp("Gamma_B1g_Oeq_z_0p08A", d_b1g)

    # A2u polar z-buckling: O_in (+0.08 A z), La (-0.04 A z)
    d_a2u = np.zeros_like(cart_clean)
    d_a2u[5, 2] += 0.08; d_a2u[0, 2] -= 0.04
    test_disp("Gamma_A2u_Oin_La_z_0p08A", d_a2u)

    # E_u soft mode re-check on PBE+U geometry at converged 6x6x2 k-mesh (exact eigenvector from v3: O_in +1.0, La -0.664, Oeq +0.20)
    eu_vec = np.array([-0.6644, 0.0, 0.0, 0.0, 0.0, 1.0000, 0.0, 0.0, 0.1816, 0.2157, 0.1816, 0.2164])
    for amp in (0.12, 0.24):
        d_eu = np.zeros_like(cart_clean)
        d_eu[:, 0] = amp * eu_vec
        test_disp(f"Gamma_Eu_6x6x2_{int(amp*100):02d}A", d_eu)

    print("V4 JOB A DONE:", json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    st0 = json.loads(MACE_JSON.read_text())["relaxed"]["LaBa2Ni2O5F2_outer_F2"]
    remote = OUT_LOCAL / "_run_v4_jobA.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-v4a-{int(time.time()) % 10000}"
    print("Arming OS-level 85-min systemd killswitch for v4.0 Job A (PBE+U vc-relax + z-modes + 6x6x2 E_u)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=85) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4800, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v4_jobA/v4_lbnof_pbeu_vcrelax_zmodes.json", OUT_LOCAL / "v4_lbnof_pbeu_vcrelax_zmodes.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4 Job A failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
