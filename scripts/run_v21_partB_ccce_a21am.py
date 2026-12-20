"""Colab CPU_HIGHMEM v2.1 Part B (~0.08 CU, 80-min OS killswitch):
Runs ONLY the 3 new 24-atom 50 Ry 3x3x1 PBE+U SCFs directly on the PBE+U-relaxed cell
(using the already doubly-verified ref_I4mmm = -2301.522382 eV/at and Ccce_rot5 = -2301.523130 eV/at):
  1. pbeu24_Ccce_FM_fresh      (fresh FM magnetic seed -> real dE_perp inside Ccce!)
  2. pbeu24_Amam_174deg        (A-AFM pure Amam bridge tilt directly on PBE+U cell)
  3. pbeu24_A21am_5rot_174deg  (A-AFM coupled Ccce 5 deg rot + 174 deg bridge tilt on PBE+U cell)

Writes:
  - results/phase10_v4_out/v21_partB_ccce_a21am.json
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

OUT_DIR = Path("/content/p10_v21_partB")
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
    if (QE_BIN / "pw.x").exists(): return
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
        if not fn.exists(): urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=1800):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it = len(re.findall(r"iteration #\s*\d+", out_p.read_text(errors="ignore"))) if out_p.exists() else 0
            print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(stdin_p) as fi, open(out_p, "w") as fo:
            proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def run_pw_24(tag, cell, species, coords_cart, upfs, pdir, mpi_cmd, npool, env, is_fm=False):
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"
    ntyp = 5 if is_fm else 6
    mag_lines = ["  starting_magnetization(3) =  0.60"] if is_fm else [
        "  starting_magnetization(3) =  0.60",
        "  starting_magnetization(4) = -0.60",
    ]
    sp_block = [
        f"  La  {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}",
    ] + ([] if is_fm else [f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}"]) + [
        f"  O   {MASSES['O']:.3f} {upfs['O']}",
        f"  F   {MASSES['F']:.3f} {upfs['F']}",
    ]
    hub_block = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0"] + ([] if is_fm else ["  U Ni2-3d 4.0"])
    lines = [
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.30", "  electron_maxstep = 120", "/",
        "ATOMIC_SPECIES", *sp_block,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, coords_cart)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", *hub_block]
    inp.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=1800)
    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    m_f = re.findall(r"Total force =\s+([0-9.]+)", txt)
    rec = {
        "tag": tag, "nat": len(species), "kgrid": [3, 3, 1], "ecutwfc_ry": 50.0,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni": round(float(am[-1]) / 4.0, 3) if am else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 2) if tm else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.5291772109, 5) if m_f else None,
        "elapsed_s": dt,
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} tot={rec['tot_mag_bohr']} F={rec['total_force_ev_a']} ({dt}s)", flush=True)
    return rec

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "pseudo"
    upfs = ensure_upfs(pdir)
    n_cpu = max(1, os.cpu_count() or 8)
    npool = min(4, n_cpu)
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMPI_MCA_btl_vader_single_copy_mechanism="none")

    a, c = VC_DATA["a_a"], VC_DATA["c_a"]
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [a / 2.0, a / 2.0, c / 2.0]], dtype=float)
    sp_afm, sp_fm, roles, subs, coords0 = [], [], [], [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
        def add(el_afm, el_fm, role, x, y, z):
            sp_afm.append(el_afm); sp_fm.append(el_fm); roles.append(role); subs.append(sub)
            coords0.append([ox + x, oy + y, z])
        add("La",  "La",  "La",     a / 2.0, a / 2.0, 0.0)
        add("O",   "O",   "O_in",   0.0,     0.0,     0.0)
        add("Ba",  "Ba",  "Ba_top", a / 2.0, a / 2.0, +z_ba * c)
        add("Ba",  "Ba",  "Ba_bot", a / 2.0, a / 2.0, -z_ba * c)
        add("Ni1", "Ni1", "Ni_top", 0.0,     0.0,     +z_ni * c)
        add("Ni2", "Ni1", "Ni_bot", 0.0,     0.0,     -z_ni * c)
        add("F",   "F",   "F_top",  0.0,     0.0,     +z_f * c)
        add("F",   "F",   "F_bot",  0.0,     0.0,     -z_f * c)
        add("O",   "O",   "Oeq_tx", a / 2.0, 0.0,     +z_oeq * c)
        add("O",   "O",   "Oeq_ty", 0.0,     a / 2.0, +z_oeq * c)
        add("O",   "O",   "Oeq_bx", a / 2.0, 0.0,     -z_oeq * c)
        add("O",   "O",   "Oeq_by", 0.0,     a / 2.0, -z_oeq * c)
    coords0 = np.array(coords0, dtype=float)

    d_rot = 0.5 * a * math.tan(math.radians(5.0))
    pos_ccce = coords0.copy()
    for i, (r, s) in enumerate(zip(roles, subs)):
        sgn = 1.0 if s == 0 else -1.0
        if r == "Oeq_tx": pos_ccce[i, 1] += sgn * d_rot
        elif r == "Oeq_ty": pos_ccce[i, 0] -= sgn * d_rot
        elif r == "Oeq_bx": pos_ccce[i, 1] -= sgn * d_rot
        elif r == "Oeq_by": pos_ccce[i, 0] += sgn * d_rot

    phi_tilt = math.radians(3.0)
    d_oap = (z_ni * c) * math.sin(phi_tilt) / math.sqrt(2.0)
    d_f_xy = ((z_f - z_ni) * c) * math.sin(phi_tilt) / math.sqrt(2.0)
    dz_eq = (a / 2.0) * math.sin(phi_tilt) / math.sqrt(2.0)
    def apply_amam_tilt(base_pos):
        p = base_pos.copy()
        for i, (r, s) in enumerate(zip(roles, subs)):
            sgn = 1.0 if s == 0 else -1.0
            if r == "O_in": p[i, 0] += sgn * d_oap; p[i, 1] += sgn * d_oap
            elif r in ("F_top", "F_bot"): p[i, 0] -= sgn * d_f_xy; p[i, 1] -= sgn * d_f_xy
            elif r in ("Oeq_tx", "Oeq_ty"): p[i, 2] -= sgn * dz_eq
            elif r in ("Oeq_bx", "Oeq_by"): p[i, 2] += sgn * dz_eq
        return p

    pos_amam = apply_amam_tilt(coords0)
    pos_a21am = apply_amam_tilt(pos_ccce)

    # Known doubly-verified 24-atom 50 Ry 3x3x1 references on identical PBE+U cell:
    e_ref_i4mmm_at = -2301.522382
    e_ccce_rot5_at = -2301.523130
    e_ccce_rot5_tot = -55236.555129
    out = {
        "method": "v2.1 Part B: 24-atom 50 Ry 3x3x1 PBE+U Ccce fresh FM + direct PBE+U Amam/A2_1am tilts",
        "references": {"ref_I4mmm_e_ev_per_atom": e_ref_i4mmm_at, "Ccce_rot5_e_ev_per_atom": e_ccce_rot5_at},
        "runs": {},
    }
    def _save():
        (OUT_DIR / "v21_partB_ccce_a21am.json").write_text(json.dumps(out, indent=2) + "\n")

    # 1. Fresh Ccce FM SCF
    r_fm = run_pw_24("pbeu24_Ccce_FM_fresh", sc_cell, sp_fm, pos_ccce, upfs, pdir, mpi_cmd, npool, env, is_fm=True)
    out["runs"]["Ccce_5deg_FM_fresh"] = r_fm
    de_perp = (r_fm["e_tot_ev"] - e_ccce_rot5_tot) / 2.0 * 1000.0
    out["ccce_exchange"] = {
        "dE_perp_ccce_5deg_mev_per_bridge": round(de_perp, 2) if r_fm["abs_mag_per_ni"] > 0.5 else None,
        "fm_valid": bool(r_fm["abs_mag_per_ni"] > 0.5),
        "fm_abs_mag_per_ni": r_fm["abs_mag_per_ni"],
    }
    print(f"  ==> Ccce (5 deg) ΔE_⊥ = {out['ccce_exchange']['dE_perp_ccce_5deg_mev_per_bridge']} meV/bridge (|m|={r_fm['abs_mag_per_ni']})", flush=True)
    _save()

    # 2. Pure Amam 174 deg on PBE+U cell
    r_amam = run_pw_24("pbeu24_Amam_174deg", sc_cell, sp_afm, pos_amam, upfs, pdir, mpi_cmd, npool, env, is_fm=False)
    out["runs"]["Amam_174deg_pbeu"] = r_amam
    de_amam = (r_amam["e_ev_per_atom"] - e_ref_i4mmm_at) * 1000.0
    out["pbeu_tilts"] = {"bridge_angle_deg": 174.01, "de_amam_vs_i4mmm_mev_at": round(de_amam, 3)}
    print(f"  ==> PBE+U Amam (174 deg): {de_amam:+.3f} meV/at", flush=True)
    _save()

    # 3. Coupled A2_1am (Ccce 5 deg + Amam 174 deg) on PBE+U cell
    r_a21 = run_pw_24("pbeu24_A21am_5rot_174deg", sc_cell, sp_afm, pos_a21am, upfs, pdir, mpi_cmd, npool, env, is_fm=False)
    out["runs"]["A21am_5rot_174deg_pbeu"] = r_a21
    de_a21_ccce = (r_a21["e_ev_per_atom"] - e_ccce_rot5_at) * 1000.0
    de_a21_i4 = (r_a21["e_ev_per_atom"] - e_ref_i4mmm_at) * 1000.0
    out["pbeu_tilts"]["de_a21am_vs_ccce_mev_at"] = round(de_a21_ccce, 3)
    out["pbeu_tilts"]["de_a21am_vs_i4mmm_mev_at"] = round(de_a21_i4, 3)
    print(f"  ==> PBE+U coupled A2_1am vs Ccce: {de_a21_ccce:+.3f} meV/at (vs I4/mmm: {de_a21_i4:+.3f})", flush=True)
    _save()
    print("\nPART B DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v21_partB.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v21b-{int(time.time()) % 10000}"
    print(f"Arming 80-min killswitch for Part B ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=80) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4500, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v21_partB/v21_partB_ccce_a21am.json", OUT_LOCAL / "v21_partB_ccce_a21am.json")
                print("[OK] Downloaded v21_partB_ccce_a21am.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Part B failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
