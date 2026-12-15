"""Colab CPU_HIGHMEM v4.1 Ccce Relaxation Job (~0.04 CU, 75-min OS killswitch):
Resolves MAJOR-B directly on the TRUE PBE+U vc-relaxed I4/mmm LaBa2Ni2O5F2 cell (a=3.9142, c=22.6520 A):
  24-atom sqrt(2)xsqrt(2)x1 PBE+U (50 Ry, U_Ni=4.0 eV, HUBBARD ortho-atomic, 3x3x1 k-mesh):
    1. ref_I4mmm_pbeu    (A-AFM reference on PBE+U-relaxed cell)
    2. Ccce_rot5_pbeu    (exact 5 deg rigid Ccce No. 68 a0a0c- rotation; asserts all 8 Ni-Oeq bonds equal!)
    3. Ccce_relax_A_AFM  (BFGS ionic relax of Ccce -> equilibrium rotation angle, relaxed Ni-Oeq, depth in meV/f.u.)
    4. Ccce_relax_FM     (FM SCF on relaxed Ccce geometry -> exact interlayer exchange dE_perp in Ccce!)

Writes: results/phase10_v4_out/v41_ccce_relax_pbeu.json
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

OUT_DIR = Path("/content/p10_v41_ccce_only")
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
        subprocess.check_call("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba", shell=True)
    subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)

def ensure_upfs(pdir):
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=2100):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it, st = 0, 0
            if out_p.exists():
                txt = out_p.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt))
                st = len(re.findall(r"number of bfgs steps\s*=", txt))
            print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it} bfgs={st}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(stdin_p) as fi, open(out_p, "w") as fo:
            proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def run_pw_24(tag, cell, species, coords_cart, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="scf", reuse_tmp=None, keep_tmp=False, nstep=12):
    tmp = OUT_DIR / f"tmp_{tag}"
    if reuse_tmp is not None and reuse_tmp.exists():
        if tmp.exists(): shutil.rmtree(tmp)
        shutil.copytree(reuse_tmp, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"
    start_pot = "  startingpot = 'file'\n  startingwfc = 'file'\n" if reuse_tmp is not None else ""
    ions_blk = "&IONS\n  ion_dynamics = 'bfgs'\n/\n" if calc == "relax" else ""
    extra_ctrl = f"  nstep = {nstep}\n  forc_conv_thr = 1.5d-3\n  etot_conv_thr = 1.0d-4\n" if calc == "relax" else ""
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'sc24'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", extra_ctrl.rstrip(), "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2",
        "  starting_magnetization(3) =  0.60",
        "  starting_magnetization(4) = -0.60", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.35", "  electron_maxstep = 120",
        start_pot.rstrip(), "/",
        ions_blk.rstrip(),
        "ATOMIC_SPECIES",
        f"  La  {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O   {MASSES['O']:.3f} {upfs['O']}",
        f"  F   {MASSES['F']:.3f} {upfs['F']}",
        "CELL_PARAMETERS angstrom",
    ]
    for v in cell:
        lines.append(f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for s, p in zip(species, coords_cart):
        lines.append(f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    lines += [
        "K_POINTS automatic",
        f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
        "HUBBARD (ortho-atomic)",
        "  U Ni1-3d 4.0",
        "  U Ni2-3d 4.0",
    ]
    inp.write_text("\n".join([ln for ln in lines if ln != ""]) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=2100)
    txt = outp.read_text(errors="ignore")
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed rc={rc}:\n" + txt[-1200:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    m_f = re.findall(r"Total force =\s+([0-9.]+)", txt)
    final_coords = None
    if calc == "relax":
        blks = re.findall(r"ATOMIC_POSITIONS \(angstrom\)\s*\n((?:\s*[A-Za-z0-9]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n)+)", txt)
        if blks:
            final_coords = np.array([[float(ps[1]), float(ps[2]), float(ps[3])] for ps in (ln.split() for ln in blks[-1].strip().splitlines())], dtype=float)
    rec = {
        "tag": tag, "nat": len(species), "calc": calc, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni": round(float(am[-1]) / 4.0, 3) if am else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 2) if tm else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.5291772109, 5) if m_f else None,
        "converged_bfgs": ("bfgs converged" in txt.lower()) if calc == "relax" else True,
        "elapsed_s": dt,
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} tot={rec['tot_mag_bohr']} F={rec['total_force_ev_a']} bfgs={rec['converged_bfgs']} ({dt}s)", flush=True)
    if not keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
        return rec, None, final_coords
    return rec, tmp, final_coords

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
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [a / 2.0, a / 2.0, c / 2.0]], dtype=float)
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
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

    # Exact Ccce (No. 68) a0a0c- 5 deg rigid rotation:
    # Top square rotates +sgn*5 deg (Oeq_tx +y, Oeq_ty -x), Bottom square rotates -sgn*5 deg (Oeq_bx -y, Oeq_by +x)!
    d_rot = 0.5 * a * math.tan(math.radians(5.0))
    pos_ccce0 = coords0.copy()
    for i, (r, s) in enumerate(zip(roles, subs)):
        sgn = 1.0 if s == 0 else -1.0
        if r == "Oeq_tx": pos_ccce0[i, 1] += sgn * d_rot
        elif r == "Oeq_ty": pos_ccce0[i, 0] -= sgn * d_rot
        elif r == "Oeq_bx": pos_ccce0[i, 1] -= sgn * d_rot
        elif r == "Oeq_by": pos_ccce0[i, 0] += sgn * d_rot

    # Verify ALL 8 Ni-Oeq bonds equal BEFORE running QE!
    bonds = []
    for s in (0, 1):
        nt = [i for i, (r, sb) in enumerate(zip(roles, subs)) if r == "Ni_top" and sb == s][0]
        nb = [i for i, (r, sb) in enumerate(zip(roles, subs)) if r == "Ni_bot" and sb == s][0]
        for r in ("Oeq_tx", "Oeq_ty"):
            oi = [i for i, (rl, sb) in enumerate(zip(roles, subs)) if rl == r and sb == s][0]
            bonds.append(float(np.linalg.norm(pos_ccce0[oi] - pos_ccce0[nt])))
        for r in ("Oeq_bx", "Oeq_by"):
            oi = [i for i, (rl, sb) in enumerate(zip(roles, subs)) if rl == r and sb == s][0]
            bonds.append(float(np.linalg.norm(pos_ccce0[oi] - pos_ccce0[nb])))
    assert max(bonds) - min(bonds) < 1e-5, f"Unequal Ni-Oeq bonds: {bonds}"
    print(f"Verified exact Ccce 5 deg rotation: all 8 Ni-Oeq bonds = {bonds[0]:.5f} A", flush=True)

    out = {"method": "v4.1: 24-atom 3x3x1 PBE+U (50 Ry, U=4 eV, ortho-atomic) Ccce (No. 68) a0a0c- check, ionic relax, and dE_perp strictly on PBE+U vc-relaxed LaBa2Ni2O5F2 cell", "runs": {}}
    def _save():
        (OUT_DIR / "v41_ccce_relax_pbeu.json").write_text(json.dumps(out, indent=2))

    # 1. I4/mmm A-AFM reference on PBE+U-relaxed cell
    rec_ref, ref_tmp, _ = run_pw_24("ref_I4mmm_pbeu", sc_cell, sp_afm, coords0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, keep_tmp=True)
    out["runs"]["ref_I4mmm_pbeu"] = rec_ref
    _save()

    # 2. Exact 5 deg rigid Ccce single-point on PBE+U-relaxed cell
    rec_rot5, rot5_tmp, _ = run_pw_24("Ccce_rot5_pbeu", sc_cell, sp_afm, pos_ccce0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp, keep_tmp=True)
    out["runs"]["Ccce_rot5_pbeu"] = rec_rot5
    de5_at = (rec_rot5["e_ev_per_atom"] - rec_ref["e_ev_per_atom"]) * 1000.0
    out["ccce_rot5_derived"] = {
        "space_group": "Ccce (No. 68)",
        "de_rot5_minus_i4mmm_mev_at": round(de5_at, 3),
        "de_rot5_minus_i4mmm_mev_fu": round(de5_at * 12.0, 2),
        "de_rot5_minus_i4mmm_mev_per_ni": round(de5_at * 6.0, 2),
    }
    _save()

    # 3. BFGS ionic relaxation of Ccce (No. 68) on PBE+U-relaxed cell
    rec_rel, rel_tmp, coords_rel = run_pw_24("Ccce_relax_A_AFM", sc_cell, sp_afm, pos_ccce0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, calc="relax", reuse_tmp=rot5_tmp, keep_tmp=True, nstep=12)
    shutil.rmtree(rot5_tmp, ignore_errors=True)
    out["runs"]["Ccce_relax_A_AFM"] = rec_rel
    if coords_rel is not None:
        idx_tx0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Oeq_tx" and s == 0][0]
        idx_ni0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Ni_top" and s == 0][0]
        idx_oin0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "O_in" and s == 0][0]
        idx_nib0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Ni_bot" and s == 0][0]
        v_eq = coords_rel[idx_tx0] - coords_rel[idx_ni0]
        theta_rot = math.degrees(math.atan2(abs(v_eq[1]), abs(v_eq[0])))
        d_ni_oeq_rel = float(np.linalg.norm(v_eq))
        v1 = coords_rel[idx_ni0] - coords_rel[idx_oin0]
        v2 = coords_rel[idx_nib0] - coords_rel[idx_oin0]
        cos_ang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        bridge_ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        d_ni_oap_rel = 0.5 * (float(np.linalg.norm(v1)) + float(np.linalg.norm(v2)))
        de_at = (rec_rel["e_ev_per_atom"] - rec_ref["e_ev_per_atom"]) * 1000.0
        out["ccce_relax_derived"] = {
            "space_group": "Ccce (No. 68)",
            "de_ccce_minus_i4mmm_mev_at": round(de_at, 3),
            "de_ccce_minus_i4mmm_mev_fu": round(de_at * 12.0, 2),
            "de_ccce_minus_i4mmm_mev_per_ni": round(de_at * 6.0, 2),
            "theta_rot_deg": round(theta_rot, 2),
            "d_ni_oeq_rel_a": round(d_ni_oeq_rel, 4),
            "d_ni_oap_rel_a": round(d_ni_oap_rel, 4),
            "ni_oap_ni_bridge_angle_deg": round(bridge_ang, 3),
        }
        _save()

        # 4. FM single-point on relaxed Ccce geometry (must converge to magnetic state |m|>0.5 to derive dE_perp;
        # note: the committed v41_ccce_relax_pbeu.json FM record was produced before changing reuse_tmp=rel_tmp -> None
        # and is flagged invalid: true because it collapsed to |m|=0.0)
        rec_fm, _, _ = run_pw_24("Ccce_relax_FM", sc_cell, sp_fm, coords_rel, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=None)
        out["runs"]["Ccce_relax_FM"] = rec_fm
        if rec_fm["abs_mag_per_ni"] > 0.5:
            de_perp_ccce = (rec_fm["e_tot_ev"] - rec_rel["e_tot_ev"]) / 2.0 * 1000.0
            out["ccce_relax_derived"]["dE_perp_ccce_mev_per_bridge"] = round(de_perp_ccce, 2)
        else:
            out["ccce_relax_derived"]["dE_perp_ccce_status"] = "not_evaluated_fm_collapsed_to_nm"
        _save()

    shutil.rmtree(ref_tmp, ignore_errors=True)
    if rel_tmp: shutil.rmtree(rel_tmp, ignore_errors=True)
    print("V4.1 CCCE JOB DONE:", (OUT_DIR / "v41_ccce_relax_pbeu.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v41_ccce_only.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess_name = f"sc-v41c-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for v4.1 Ccce relax + dE_perp on PBE+U cell...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v41_ccce_only/v41_ccce_relax_pbeu.json", OUT_LOCAL / "v41_ccce_relax_pbeu.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.1 Ccce job failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
