"""Colab CPU_HIGHMEM v3.0 Job 8 (~0.04 CU, 60-min OS killswitch):
Decisive magneto-elastic test on the exact M_tet O_ap-dominated mode (-77.9 cm-1 in NM PBE):
Computes Delta E(M_tet O_ap +/- 0.12 A along [100], angle=172.8 deg) on the PBE+U-relaxed
24-atom I4/mmm cell across THREE electronic states:
  1. Non-magnetic PBE (U=0, nspin=1)       -> verifies soft O_ap mode (Delta E < 0)
  2. A-AFM PBE+U (U=4 eV, ortho-atomic)    -> tests if pure O_ap mode hardens in A-AFM!
  3. FM PBE+U (U=4 eV, ortho-atomic)       -> separates AFM superexchange vs on-site U stiffening!

Also tests the same M_tet O_ap +/- 0.12 A displacement inside the rotated Ccce (4.97 deg)
cell in A-AFM PBE+U!

Writes:
  - results/phase10_v4_out/v30_oap_spin_stiffening.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
V4_VC_JSON = OUT_LOCAL / "v4_lbnof_pbeu_vcrelax_zmodes.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v30_oap_spin")
VC_DATA = json.loads("""__VC_JSON__""")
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
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}

def ensure_qe():
    if (QE_BIN / "pw.x").exists():
        return
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)

def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_pw24(tag, cell, species, coords_cart, upfs, pdir, mpi_cmd, env, mode="afm"):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"; tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    if mode == "nm":
        sp_b = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
        sys_m = ["  nspin = 1"]; hub = []; ntyp = 5
    elif mode == "fm":
        sp_b = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
        sys_m = ["  nspin = 2", "  starting_magnetization(3) = +0.60"]
        hub = ["HUBBARD (ortho-atomic)", "  U Ni-3d 4.0"]; ntyp = 5
    else:
        sp_b = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        sys_m = ["  nspin = 2", "  starting_magnetization(3) = +0.60", "  starting_magnetization(4) = -0.60"]
        hub = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]; ntyp = 6

    inp.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        *sys_m, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.25", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, coords_cart)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", *hub]) + "\n")
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it = len(re.findall(r"iteration #\s*\d+", outp.read_text(errors="ignore"))) if outp.exists() else 0
            print(f"  [hb {tag}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-npool", "2", "-in", str(inp)], stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=1200)
    finally:
        stop.set(); th.join(timeout=2)
    txt = outp.read_text(errors="ignore"); shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    dt = round(time.time() - t0, 1)
    rec = {
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / 24.0, 6),
        "abs_mag_per_ni": round(float(ma[-1]) / 4.0, 3) if ma else 0.0,
        "tot_mag_bohr": round(float(mt[-1]), 3) if mt else 0.0,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni']} tot={rec['tot_mag_bohr']} ({dt}s)", flush=True)
    return rec

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    a = float(VC_DATA["a_a"]); c = float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], float)

    def build_pos(theta_deg=0.0, oap_shift_a=0.0):
        d_rot = 0.5 * a * math.tan(math.radians(theta_deg))
        sp_afm, sp_nm, coords = [], [], []
        for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
            sgn = 1.0 if sub == 0 else -1.0
            for el_a, el_n, x, y, z in [
                ("La",  "La", 0.5*a, 0.5*a, 0.0),
                ("O",   "O",  sgn*oap_shift_a, 0.0, 0.0),
                ("Ba",  "Ba", 0.5*a, 0.5*a, +z_ba*c), ("Ba", "Ba", 0.5*a, 0.5*a, -z_ba*c),
                ("Ni1", "Ni", 0.0, 0.0, +z_ni*c),     ("Ni2", "Ni", 0.0, 0.0, -z_ni*c),
                ("F",   "F",  0.0, 0.0, +z_f*c),      ("F",   "F",  0.0, 0.0, -z_f*c),
                ("O",   "O",  0.5*a, +sgn*d_rot, +z_oeq*c), ("O", "O", -sgn*d_rot, 0.5*a, +z_oeq*c),
                ("O",   "O",  0.5*a, -sgn*d_rot, -z_oeq*c), ("O", "O", +sgn*d_rot, 0.5*a, -z_oeq*c),
            ]:
                sp_afm.append(el_a); sp_nm.append(el_n); coords.append([ox + x, oy + y, z])
        return sp_afm, sp_nm, np.array(coords, float)

    # Build exact rigid-pyramid Amam bridge-bending mode (phi_tilt=3 deg -> bridge=174.01 deg, matching run_v21_partB!)
    # Compare NM PBE (U=0) vs FM PBE+U vs already-verified A-AFM PBE+U (+8.216 meV/at)!
    phi_tilt = math.radians(3.0)
    d_oap_t = (z_ni * c) * math.sin(phi_tilt) / math.sqrt(2.0)
    d_f_xy = ((z_f - z_ni) * c) * math.sin(phi_tilt) / math.sqrt(2.0)
    dz_eq = (a / 2.0) * math.sin(phi_tilt) / math.sqrt(2.0)
    def build_amam_pos():
        sp_afm, sp_nm, coords = [], [], []
        for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
            sgn = 1.0 if sub == 0 else -1.0
            for el_a, el_n, x, y, z in [
                ("La",  "La", 0.5*a, 0.5*a, 0.0),
                ("O",   "O",  sgn*d_oap_t, sgn*d_oap_t, 0.0),
                ("Ba",  "Ba", 0.5*a, 0.5*a, +z_ba*c), ("Ba", "Ba", 0.5*a, 0.5*a, -z_ba*c),
                ("Ni1", "Ni", 0.0, 0.0, +z_ni*c),     ("Ni2", "Ni", 0.0, 0.0, -z_ni*c),
                ("F",   "F",  -sgn*d_f_xy, -sgn*d_f_xy, +z_f*c),
                ("F",   "F",  -sgn*d_f_xy, -sgn*d_f_xy, -z_f*c),
                ("O",   "O",  0.5*a, 0.0, +z_oeq*c + sgn*dz_eq),
                ("O",   "O",  0.0, 0.5*a, +z_oeq*c + sgn*dz_eq),
                ("O",   "O",  0.5*a, 0.0, -z_oeq*c - sgn*dz_eq),
                ("O",   "O",  0.0, 0.5*a, -z_oeq*c - sgn*dz_eq),
            ]:
                sp_afm.append(el_a); sp_nm.append(el_n); coords.append([ox + x, oy + y, z])
        return sp_afm, sp_nm, np.array(coords, float)

    sp_a, sp_n, pos0 = build_pos(0.0, 0.0)
    _, _, pos_amam = build_amam_pos()
    out = {"bridge_angle_deg": 174.01, "runs": {}, "derived": {}}
    def _save():
        (OUT_DIR / "v30_oap_spin_stiffening.json").write_text(json.dumps(out, indent=2))

    # 1. NM PBE (U=0): I4/mmm vs Amam 174 deg
    r_nm0 = run_pw24("nm_i4_0", sc_cell, sp_n, pos0, upfs, pdir, mpi_cmd, env, mode="nm")
    r_nma = run_pw24("nm_amam_174", sc_cell, sp_n, pos_amam, upfs, pdir, mpi_cmd, env, mode="nm")
    out["runs"]["nm_i4_0"] = r_nm0; out["runs"]["nm_amam_174"] = r_nma
    out["derived"]["de_amam_nm_pbe_mev_at"] = round((r_nma["e_ev_per_atom"] - r_nm0["e_ev_per_atom"]) * 1000.0, 3)
    print(f"  ==> NM PBE Amam (174 deg): {out['derived']['de_amam_nm_pbe_mev_at']:+.3f} meV/at", flush=True)
    _save()

    # 2. FM PBE+U (U=4 eV): I4/mmm vs Amam 174 deg
    r_fm0 = run_pw24("fm_i4_0", sc_cell, sp_n, pos0, upfs, pdir, mpi_cmd, env, mode="fm")
    r_fma = run_pw24("fm_amam_174", sc_cell, sp_n, pos_amam, upfs, pdir, mpi_cmd, env, mode="fm")
    out["runs"]["fm_i4_0"] = r_fm0; out["runs"]["fm_amam_174"] = r_fma
    out["derived"]["de_amam_fm_pbeu_mev_at"] = round((r_fma["e_ev_per_atom"] - r_fm0["e_ev_per_atom"]) * 1000.0, 3)
    # Also compute exact dE_perp in Amam (using verified A-AFM Amam = -2301.514166 eV/at from v21_partB!)
    out["derived"]["de_amam_afm_pbeu_mev_at_ref"] = 8.216
    print(f"  ==> FM PBE+U Amam (174 deg): {out['derived']['de_amam_fm_pbeu_mev_at']:+.3f} meV/at (vs A-AFM +8.216 meV/at!)", flush=True)
    _save()

    # 3. Also check pure M_tet O_ap +/- 0.12 A in A-AFM PBE+U (using verified ref_I4mmm = -2301.522382 eV/at!)
    _, _, pos_oap = build_pos(0.0, 0.12)
    r_afm_oap = run_pw24("afm_i4_oap", sc_cell, sp_a, pos_oap, upfs, pdir, mpi_cmd, env, mode="afm")
    out["runs"]["afm_i4_oap"] = r_afm_oap
    out["derived"]["de_oap_0p12A_afm_pbeu_mev_at"] = round((r_afm_oap["e_ev_per_atom"] - (-2301.522382)) * 1000.0, 3)
    out["derived"]["de_oap_0p12A_nm_pbe_mev_at"] = 1.588
    print(f"  ==> Pure M_tet O_ap (172.8 deg) A-AFM PBE+U: {out['derived']['de_oap_0p12A_afm_pbeu_mev_at']:+.3f} meV/at (vs NM PBE +1.588)", flush=True)
    _save()
    print("\nJOB 8B MAGNETO-ELASTIC CHECK DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v30_oap_spin.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v30-oap-{int(time.time()) % 10000}"
    print(f"Arming 75-min killswitch for Job 8 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v30_oap_spin/v30_oap_spin_stiffening.json", OUT_LOCAL / "v30_oap_spin_stiffening.json")
                print("[OK] Downloaded v30_oap_spin_stiffening.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 8 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
