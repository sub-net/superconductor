"""Colab CPU_HIGHMEM Audit Job 1 (~0.015 CU, 40-min OS killswitch):
Exact IN-PLANE (E_u + E_g, all 24 in-plane modes!) Gamma-point ab-initio PBE+U
(50 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM, 3x3x2 k-mesh) phonons of
I4/mmm LaBa2Ni2O5F2 (0 GPa) via exact inversion-symmetry-reduced finite displacements.

Directly resolves whether MACE-MP-0's doubly-degenerate -2.308 THz Gamma mode
is a real DFT+U instability or a force-field artifact, using exact PBE+U forces
plus direct finite-amplitude (0.12 A) energy verification of the softest mode.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_audit_ph_gamma")
ST_JSON = """__ST_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
BOHR_TO_A = 0.529177210903
RY_BOHR_TO_EV_A = RY_TO_EV / BOHR_TO_A
# 1 eV / (amu * A^2) -> angular freq^2 in (rad/s)^2 -> freq in THz:
# sqrt(eV_J / (amu_kg * 1e-20)) / (2*pi*1e12) = 15.6333023 THz
EV_AMU_A2_TO_THZ = 15.6333023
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

def run_pw_forces(tag, cell, syms, cart_pos, kgrid, upfs, pdir, mpi_cmd, npool, env, ecutwfc=50.0, u_ni=4.0, reuse_tmp=None):
    import shutil
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    tmp_dir = wdir / "tmp"
    start_lines = ""
    disk_io = "none"
    if tag == "ref0":
        disk_io = "low"
    elif reuse_tmp is not None and Path(reuse_tmp).exists():
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        shutil.copytree(reuse_tmp, tmp_dir)
        start_lines = "  startingpot = 'file'\n"
    inv = np.linalg.inv(cell)
    spos = (cart_pos @ inv) % 1.0
    sp_labels = []
    ni_i = 0
    for s in syms:
        if s == "Ni":
            ni_i += 1
            sp_labels.append("Ni1" if ni_i == 1 else "Ni2")
        else:
            sp_labels.append(s)
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) =  0.60")
        elif s == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)", f"U Ni1-3d {u_ni:.2f}", f"U Ni2-3d {u_ni:.2f}"]
    inp = f"""&CONTROL
  calculation = 'scf'
  prefix = 'lbnof_g'
  outdir = '{tmp_dir}'
  pseudo_dir = '{pdir}'
  tprnfor = .true.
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
  conv_thr = 1.0d-8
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
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=500)
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if p.returncode != 0 or not em:
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-400:]}")
    fblocks = re.findall(r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){" + str(len(syms)) + r"})", txt)
    if not fblocks:
        raise RuntimeError(f"{tag}: no force block found")
    forces = np.array([[float(x) * RY_BOHR_TO_EV_A for x in ln.split("=")[1].split()[:3]] for ln in fblocks[-1].strip().splitlines()], dtype=float)
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    e_ev = float(em[-1]) * RY_TO_EV
    abs_m = round(float(am[-1]) / 2.0, 3) if am else None
    tot_m = round(float(tm[-1]), 3) if tm else None
    print(f"  [OK] {tag}: E={e_ev/len(syms):.6f} eV/at | |m|={abs_m} tot_m={tot_m} | max|Fx|={np.max(np.abs(forces[:,0])):.5f} ({time.time()-t0:.1f}s)", flush=True)
    return {"e_ev": e_ev, "abs_m": abs_m, "tot_m": tot_m, "forces_ev_a": forces, "elapsed_s": round(time.time() - t0, 1)}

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
    cell = np.asarray(st0["cell"], dtype=float)
    a = 0.5 * (float(np.linalg.norm(cell[0])) + float(np.linalg.norm(cell[1])))
    c = 2.0 * abs(float(cell[2][2]))
    cell_sym = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    inv_sym = np.linalg.inv(cell_sym)
    cart_sym = [
        ("La", [0.5*a, 0.5*a, 0.0]),
        ("Ba", [0.0,   0.0,   0.33044*c]),
        ("Ba", [0.5*a, 0.5*a, 0.16956*c]),
        ("Ni", [0.0,   0.0,   0.08538*c]),
        ("Ni", [0.5*a, 0.5*a, 0.41462*c]),
        ("O",  [0.0,   0.0,   0.0]),
        ("F",  [0.0,   0.0,   0.20519*c]),
        ("F",  [0.5*a, 0.5*a, 0.29481*c]),
        ("O",  [0.5*a, 0.0,   0.08898*c]),
        ("O",  [0.0,   0.5*a, 0.08898*c]),
        ("O",  [0.0,   0.5*a, 0.41102*c]),
        ("O",  [0.5*a, 0.0,   0.41102*c]),
    ]
    syms = [s for s, _ in cart_sym]
    pos0 = np.array([p for _, p in cart_sym], dtype=float)
    fpos0 = (pos0 @ inv_sym) % 1.0
    # Verify exact inversion map I: r -> -r (mod lattice) on all 12 atoms!
    inv_map = [0, 2, 1, 4, 3, 5, 7, 6, 10, 11, 8, 9]
    for i, j in enumerate(inv_map):
        diff = ((-fpos0[i]) - fpos0[j])
        diff -= np.round(diff)
        assert np.linalg.norm(diff) < 1e-6 and syms[i] == syms[j], f"Inversion map mismatch {i}->{j}"
    print(f"[gamma-xy] Exact I4/mmm inversion map verified! Running 7 symmetry-reduced x-displacements (dx=0.02 A)...", flush=True)

    kgrid = (3, 3, 2)
    ref0 = run_pw_forces("ref0", cell_sym, syms, pos0, kgrid, upfs, pdir, mpi_cmd, npool, env)
    ref_tmp = OUT_DIR / "ref0" / "tmp"
    fx0 = ref0["forces_ev_a"][:, 0]
    assert np.max(np.abs(fx0)) < 1e-4, f"Non-zero in-plane force in I4/mmm: {np.max(np.abs(fx0))}"

    # 7 irreducible orbits for in-plane x-motion: indices [0, 1, 3, 5, 6, 8, 9]
    # Note: 8 (Oeq_tx) and 9 (Oeq_ty) are inequivalent along x (bond-stretch vs bond-bend!)
    dx = 0.02
    irred = [0, 1, 3, 5, 6, 8, 9]
    K = np.zeros((12, 12), dtype=float)
    disp_audit = []
    for j in irred:
        pos_d = pos0.copy()
        pos_d[j, 0] += dx
        res = run_pw_forces(f"dx_{j:02d}_{syms[j]}", cell_sym, syms, pos_d, kgrid, upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp)
        col = -(res["forces_ev_a"][:, 0] - fx0) / dx
        K[:, j] = col
        # Exact inversion image: K[I(i), I(j)] = K[i, j]
        if inv_map[j] != j:
            for i in range(12):
                K[inv_map[i], inv_map[j]] = col[i]
        disp_audit.append({"atom_idx": j, "symbol": syms[j], "abs_m": res["abs_m"], "tot_m": res["tot_m"], "elapsed_s": res["elapsed_s"]})

    # Check raw symmetry asymmetry before symmetrizing (measures numerical noise!)
    asym = float(np.max(np.abs(K - K.T)))
    K_sym = 0.5 * (K + K.T)
    # Enforce exact translational Acoustic Sum Rule (sum_j K_ij = 0)
    for i in range(12):
        K_sym[i, i] -= np.sum(K_sym[i, :])
    K_sym = 0.5 * (K_sym + K_sym.T)

    masses = np.array([MASS[s] for s in syms], dtype=float)
    D = K_sym / np.sqrt(np.outer(masses, masses))
    eigvals, eigvecs = np.linalg.eigh(D)
    freqs_thz = [math.copysign(math.sqrt(abs(ev)) * EV_AMU_A2_TO_THZ, ev) for ev in eigvals]

    modes_info = []
    for m in range(12):
        vec = eigvecs[:, m]
        # Convert mass-weighted eigenvector to physical displacement amplitudes
        disp_vec = vec / np.sqrt(masses)
        disp_vec /= np.linalg.norm(disp_vec)
        by_atom = [{"atom": f"{syms[i]}{i+1}", "dx": round(float(disp_vec[i]), 4)} for i in range(12)]
        by_atom.sort(key=lambda d: -abs(d["dx"]))
        modes_info.append({"mode": m + 1, "freq_thz": round(freqs_thz[m], 4), "degeneracy": 2, "top_atoms": by_atom[:5]})

    # Direct finite-amplitude curve (0.12, 0.24, 0.36 A) along the softest non-acoustic optical mode!
    opt_candidates = [m for m in range(12) if abs(np.dot(eigvecs[:, m], np.sqrt(masses) / np.linalg.norm(np.sqrt(masses)))) < 0.8]
    soft_m = min(opt_candidates, key=lambda m: freqs_thz[m])
    soft_disp = eigvecs[:, soft_m] / np.sqrt(masses)
    soft_disp /= np.max(np.abs(soft_disp))  # normalized so max atomic shift = 1.0 A

    out = {
        "method": "QE 7.2 PBE+U (50 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM, 3x3x2 k-mesh) exact Gamma in-plane (E_u + E_g, 24 modes)",
        "a_a": round(a, 5), "c_a": round(c, 5), "dx_a": dx,
        "force_constant_max_asym_ev_a2": round(asym, 4),
        "disp_audit": disp_audit,
        "gamma_xy_12_doubly_degenerate_thz": [round(f, 4) for f in freqs_thz],
        "n_imag_optical_lt_m0p3": sum(1 for m in opt_candidates if freqs_thz[m] < -0.3),
        "softest_optical_mode_idx": soft_m + 1,
        "softest_optical_freq_thz": round(freqs_thz[soft_m], 4),
        "modes": modes_info,
        "soft_mode_curve": {},
    }
    (OUT_DIR / "audit_phonons_gamma_pbeu.json").write_text(json.dumps(out, indent=2))
    print("GAMMA EIGENMODES READY:", json.dumps({k: out[k] for k in ("gamma_xy_12_doubly_degenerate_thz", "n_imag_optical_lt_m0p3", "softest_optical_freq_thz")}, indent=2), flush=True)
    print("SOFTEST MODE EIGENVECTOR:", json.dumps(modes_info[soft_m], indent=2), flush=True)

    def bridge_angle_deg(pos_in):
        # Ni1 (idx 3) - O_in (idx 5) - Ni2 (idx 4, wrapped near O_in via -c/2 shift)
        o_in = pos_in[5]
        v1 = pos_in[3] - o_in
        # Ni2 at (0.5a, 0.5a, (0.5-z_ni)c) -> subtract BCT vector (0.5a, 0.5a, 0.5c) -> (0, 0, -z_ni*c)
        ni2_near = pos_in[4] - np.array([0.5*a, 0.5*a, 0.5*c])
        v2 = ni2_near - o_in
        cos_t = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
        return round(float(math.degrees(math.acos(cos_t))), 2)

    for amp_a in (0.12, 0.24, 0.36):
        tag_a = f"soft_{int(round(amp_a*100)):02d}"
        pos_s = pos0.copy()
        pos_s[:, 0] += amp_a * soft_disp
        res_s = run_pw_forces(tag_a, cell_sym, syms, pos_s, kgrid, upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp)
        de_s = round((res_s["e_ev"] - ref0["e_ev"]) / 12.0 * 1000.0, 3)
        ang_s = bridge_angle_deg(pos_s)
        out["soft_mode_curve"][f"{amp_a:.2f}A"] = {
            "de_mev_at": de_s,
            "de_mev_fu": round(de_s * 12.0, 2),
            "ni_o_ni_angle_deg": ang_s,
            "abs_m": res_s["abs_m"],
            "tot_m": res_s["tot_m"],
        }
        (OUT_DIR / "audit_phonons_gamma_pbeu.json").write_text(json.dumps(out, indent=2))
        print(f"  [SOFT CURVE] amp={amp_a:.2f} A -> dE={de_s:+.3f} meV/at ({de_s*12:+.2f} meV/fu), Ni-O-Ni={ang_s} deg", flush=True)

    # Also test pure polar F- lateral sliding (0.15 A)
    pos_fpol = pos0.copy()
    pos_fpol[6, 0] += 0.15
    pos_fpol[7, 0] += 0.15
    res_fpol = run_pw_forces("F_polar_0p15A", cell_sym, syms, pos_fpol, kgrid, upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp)
    out["F_polar_0p15A_de_mev_at"] = round((res_fpol["e_ev"] - ref0["e_ev"]) / 12.0 * 1000.0, 3)
    (OUT_DIR / "audit_phonons_gamma_pbeu.json").write_text(json.dumps(out, indent=2))
    print("GAMMA IN-PLANE PBE+U RESULT:", json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    st0 = json.loads(MACE_JSON.read_text())["relaxed"]["LaBa2Ni2O5F2_outer_F2"]
    remote = OUT_LOCAL / "_run_audit_ph_gamma.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-aud-phg-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for Exact Gamma In-Plane PBE+U A-AFM Phonons...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_audit_ph_gamma/audit_phonons_gamma_pbeu.json", OUT_LOCAL / "audit_phonons_gamma_pbeu.json")
            except Exception as dl_err:
                print(f"[WARN] download failed: {dl_err}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Gamma PBE+U phonon job failed (rc={rc})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
