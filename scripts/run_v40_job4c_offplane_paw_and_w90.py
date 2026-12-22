"""Colab CPU_HIGHMEM v4.0 Job 4C (~0.04 CU, 55-min OS killswitch):
Astra xhigh Section 5.1 verification on BFGS-relaxed 24-atom Ccce LaBa2Ni2O5F2
(original v3.1/Wannier primitive basis!):
  1. Six explicit off-plane 55 Ry PAW projected k-points (including kz=0.5, kz=0.25,
     and the glide-symmetry test pair (1/3, +1/8, 1/4) vs (1/3, -1/8, 1/4)) via
     bands + projwfc.x (lsym=.false.) to directly verify 3D gamma-pocket absence in
     full PAW DFT and test the 10.9 meV W90 glide residual!
  2. Locally-rotated 8-orbital Ccce Wannier90 downfolding using site-specific Ni-O_eq
     bond azimuths (+4.9405, -4.9410, -4.9411, +4.9405 deg) with use_ws_distance=.true.,
     archiving .win, .wout, _hr.dat, and _wsvec.dat!

Writes:
  - results/phase10_v4_out/v40_job4c_offplane_paw_w90.json
  - results/phase10_v4_out/ccce_eg_rot.win
  - results/phase10_v4_out/ccce_eg_rot.wout
  - results/phase10_v4_out/ccce_eg_rot_hr.dat
  - results/phase10_v4_out/ccce_eg_rot_wsvec.dat
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
CCCE_JSON = OUT_LOCAL / "v31_ccce_relaxed_bands.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_4c")
SEED = json.loads("""__SEED_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}


def ensure_qe_and_w90():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 wannier90 openmpi", shell=True)
    elif not (QE_BIN / "wannier90.x").exists():
        subprocess.check_call(f"micromamba install -y -p {QE_PREFIX} -c conda-forge wannier90", shell=True)


def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res


def run_cmd(cmd, stdin_p, out_p, env, label, timeout_s=1800, cwd=None):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if out_p.exists():
                txt_ = out_p.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        if stdin_p is not None:
            with open(stdin_p) as fi, open(out_p, "w") as fo:
                proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, cwd=cwd)
                proc.wait(timeout=timeout_s)
        else:
            with open(out_p, "w") as fo:
                proc = subprocess.Popen(cmd, stdout=fo, stderr=subprocess.STDOUT, env=env, cwd=cwd)
                proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)


def parse_projwfc_bands(txt: str, ef: float, kpts_cryst: list[list[float]], klabels: list[str]):
    # Map atomic wavefunction indices for Ni 3d: m=1 -> dz2, m=4 -> dx2-y2 (QE standard order: dz2, dzx, dzy, dx2-y2, dxy)
    z2_ids, x2_ids, d3_ids = set(), set(), set()
    for m in re.finditer(r"state #\s*(\d+):\s*atom\s+\d+\s+\(Ni\s*\),\s*wfc\s+\d+\s*\(l=2\s+m=\s*(\d+)\)", txt):
        sid, mm = int(m.group(1)), int(m.group(2))
        d3_ids.add(sid)
        if mm == 1: z2_ids.add(sid)
        elif mm == 4: x2_ids.add(sid)

    # Split by " k = " blocks
    kblocks = re.split(r"(?m)^\s*k\s*=\s*", txt)[1:]
    parsed = []
    for ki, blk in enumerate(kblocks[:len(kpts_cryst)]):
        states = []
        # Each band: "==== e(  95) =    10.12345 eV ====" followed by psi = ... until |psi|^2
        bm = list(re.finditer(r"====\s*e\(\s*(\d+)\)\s*=\s*([-0-9.]+)\s*eV\s*====", blk))
        for bi, m in enumerate(bm):
            bnd = int(m.group(1))
            e_ev = float(m.group(2))
            e_rel = e_ev - ef
            if not (-2.0 <= e_rel <= 3.0):
                continue
            seg = blk[m.end(): bm[bi + 1].start() if bi + 1 < len(bm) else len(blk)]
            wz2 = wx2 = wd3 = 0.0
            for cm in re.finditer(r"([0-9.]+)\*\[\#\s*(\d+)\]", seg):
                w, sid = float(cm.group(1)), int(cm.group(2))
                if sid in d3_ids: wd3 += w
                if sid in z2_ids: wz2 += w
                if sid in x2_ids: wx2 += w
            if wd3 >= 0.08 or (wz2 + wx2) >= 0.08:
                states.append({
                    "band": bnd, "e_minus_ef_ev": round(e_rel, 5),
                    "w_dz2": round(wz2, 4), "w_dx2": round(wx2, 4), "w_3d": round(wd3, 4),
                })
        parsed.append({"k_idx": ki, "label": klabels[ki], "k_cryst": kpts_cryst[ki], "eg_bands": states})
    return parsed


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe_and_w90()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    sc_cell = np.array(SEED["cell_ang"], float)  # original v3.1/Wannier basis!
    cart24 = np.array(SEED["cart24"], float)
    sp_nm24 = ["La", "O", "Ba", "Ba", "Ni", "Ni", "F", "F", "O", "O", "O", "O"] * 2
    sp_b_nm = [
        f"  La {MASSES['La']:.3f} {upfs['La']}", f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}",
    ]
    tmp = OUT_DIR / "tmp"; tmp.mkdir(parents=True, exist_ok=True)

    # 1. 55 Ry 4x4x2 NM SCF
    print("\n=== Step 1: 55 Ry 4x4x2 NM SCF on Ccce (original v3.1/Wannier basis) ===", flush=True)
    scf_in = OUT_DIR / "scf.in"
    scf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'ccce_4c'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.35", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS automatic", "  4 4 2 0 0 0"]) + "\n")
    rc, dt_scf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], scf_in, OUT_DIR / "scf.out", env, "scf", timeout_s=1500)
    assert rc == 0, "SCF failed"
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", (OUT_DIR / "scf.out").read_text())[-1])
    print(f"  [OK] SCF E_F={ef:.5f} eV ({dt_scf}s)", flush=True)

    # 2. Six explicit off-plane PAW projected k-points (Astra xhigh Section 5.1!)
    print("\n=== Step 2: Six off-plane PAW projected k-points ===", flush=True)
    kpts_6 = [
        [0.0,     0.0,     0.5],
        [0.0,     0.0,     0.25],
        [0.0,     0.44,    0.5],
        [0.5,     1.0/3.0, 0.5],
        [1.0/3.0, 0.125,   0.25],
        [1.0/3.0, -0.125,  0.25],
    ]
    klabels_6 = ["(0,0,0.5)", "(0,0,0.25)", "(0,0.44,0.5)", "(0.5,1/3,0.5)", "(1/3,1/8,1/4)", "(1/3,-1/8,1/4)"]
    tmp_b = OUT_DIR / "tmp_bands"
    shutil.copytree(tmp, tmp_b)
    b_in = OUT_DIR / "bands6.in"
    b_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'ccce_4c'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_b}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 128", "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  diago_david_ndim = 4", "  diago_full_acc = .false.", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS crystal", "  6"] + [f"  {k[0]:.10f} {k[1]:.10f} {k[2]:.10f} 1.0" for k in kpts_6]) + "\n")
    rc_b, dt_b = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], b_in, OUT_DIR / "bands6.out", env, "bands6", timeout_s=900)
    assert rc_b == 0, "bands6 failed"

    pr_in = OUT_DIR / "proj6.in"
    pr_in.write_text(f"&PROJWFC\n  prefix = 'ccce_4c'\n  outdir = '{tmp_b}'\n  lsym = .false.\n  filproj = '{OUT_DIR}/proj6'\n/\n")
    rc_pr, dt_pr = run_cmd(["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "4", str(QE_BIN / "projwfc.x")], pr_in, OUT_DIR / "proj6.out", env, "proj6", timeout_s=600)
    assert rc_pr == 0, "projwfc6 failed"
    paw6 = parse_projwfc_bands((OUT_DIR / "proj6.out").read_text(errors="ignore"), ef, kpts_6, klabels_6)
    shutil.rmtree(tmp_b, ignore_errors=True)
    for pt in paw6:
        z2_occ = [b["e_minus_ef_ev"] for b in pt["eg_bands"] if b["w_dz2"] >= 0.40 and b["w_dz2"] > b["w_dx2"] and b["e_minus_ef_ev"] < 0.1]
        near_ef = [(b["band"], b["e_minus_ef_ev"], b["w_dz2"], b["w_dx2"]) for b in pt["eg_bands"] if abs(b["e_minus_ef_ev"]) < 0.25]
        print(f"  PAW {pt['label']:15s}: max_dz2_occ={max(z2_occ) if z2_occ else None} | near_EF={near_ef}", flush=True)

    # 3. Locally-rotated 8-orbital Ccce Wannier90 downfolding (site-specific +-4.941 deg local x axes!)
    print("\n=== Step 3: Locally-rotated 8-orbital Ccce Wannier90 (use_ws_distance=.true.) ===", flush=True)
    wdir = OUT_DIR / "w90_rot"; wdir.mkdir(parents=True, exist_ok=True)
    mp_grid = (4, 4, 2)
    kpts_32 = [(ix / 4.0, iy / 4.0, iz / 2.0) for ix in range(4) for iy in range(4) for iz in range(2)]
    nscf_in = wdir / "nscf.in"
    nscf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'ccce_4c'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 128", "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  diago_david_ndim = 4", "  diago_full_acc = .false.", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS crystal", "  32"] + [f"  {kx:.10f} {ky:.10f} {kz:.10f} {1.0/32.0:.10f}" for kx, ky, kz in kpts_32]) + "\n")
    rc_n, dt_n = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], nscf_in, wdir / "nscf.out", env, "w90_nscf", timeout_s=1500)
    assert rc_n == 0, "W90 NSCF failed"

    # Site-specific rotated local x-axes along equatorial Ni-O bonds (+4.9405, -4.9410, -4.9411, +4.9405 deg)
    ni_sites = [(4, +4.9405), (5, -4.9410), (16, -4.9411), (17, +4.9405)]
    proj_lines = []
    for idx0, ang_deg in ni_sites:
        px, py, pz = cart24[idx0]
        cx, sx = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
        proj_lines.append(f"  c={px:.8f},{py:.8f},{pz:.8f}: dz2; dx2-y2 : z=0,0,1 : x={cx:.8f},{sx:.8f},0")

    win_lines = [
        "num_wann = 8", "num_bands = 128",
        f"dis_win_min = {ef - 1.15:.4f}", f"dis_win_max = {ef + 2.85:.4f}",
        f"dis_froz_min = {ef - 0.15:.4f}", f"dis_froz_max = {ef + 1.15:.4f}",
        "dis_num_iter = 2000", "dis_mix_ratio = 0.5", "num_iter = 1000",
        "conv_tol = 1.0e-10", "conv_window = 5",
        "write_hr = .true.", "use_ws_distance = .true.",
        "mp_grid = 4 4 2",
        "begin projections", *proj_lines, "end projections",
        "begin unit_cell_cart", "  ang",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + [
        "end unit_cell_cart", "begin atoms_cart", "  ang",
    ] + [f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)] + [
        "end atoms_cart", "begin kpoints",
    ] + [f"  {kx:.10f} {ky:.10f} {kz:.10f}" for kx, ky, kz in kpts_32] + ["end kpoints"]
    (wdir / "ccce_eg_rot.win").write_text("\n".join(win_lines) + "\n")

    rc_pp, _ = run_cmd([str(QE_BIN / "wannier90.x"), "-pp", "ccce_eg_rot"], None, wdir / "w90_pp.out", env, "w90_pp", cwd=wdir)
    assert rc_pp == 0, "w90 -pp failed"
    (wdir / "pw2wan.in").write_text(f"&inputpp\n  outdir = '{tmp}'\n  prefix = 'ccce_4c'\n  seedname = 'ccce_eg_rot'\n  write_mmn = .true.\n  write_amn = .true.\n/\n")
    rc_p2w, dt_p2w = run_cmd(["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "4", str(QE_BIN / "pw2wannier90.x")], wdir / "pw2wan.in", wdir / "pw2wan.out", env, "pw2wan", timeout_s=900, cwd=wdir)
    assert rc_p2w == 0, "pw2wan failed"
    rc_w90, dt_w90 = run_cmd([str(QE_BIN / "wannier90.x"), "ccce_eg_rot"], None, wdir / "w90_run.out", env, "w90_run", cwd=wdir)
    assert rc_w90 == 0, "wannier90 failed"
    shutil.rmtree(tmp, ignore_errors=True)

    wout = (wdir / "ccce_eg_rot.wout").read_text()
    spreads = [float(x) for x in re.findall(r"WF centre and spread\s+\d+\s+\([^)]+\)\s+([0-9.]+)", wout)[-8:]]
    for fn in ("ccce_eg_rot.win", "ccce_eg_rot.wout", "ccce_eg_rot_hr.dat", "ccce_eg_rot_wsvec.dat"):
        p_src = wdir / fn
        if p_src.exists():
            shutil.copy2(p_src, OUT_DIR / fn)

    out = {
        "method": "v4.0 Job 4C: 6 off-plane 55 Ry PAW projected k-points + locally-rotated 8-orbital Ccce Wannier90 (use_ws_distance=.true.)",
        "ef_scf_ev": round(ef, 6),
        "offplane_paw_6kpts": paw6,
        "ccce_w90_rotated": {
            "spreads_a2": [round(s, 4) for s in spreads],
            "local_azimuths_deg": {str(i): a for i, a in ni_sites},
            "wsvec_generated": (OUT_DIR / "ccce_eg_rot_wsvec.dat").exists(),
        },
        "elapsed_s": {"scf": dt_scf, "bands6": dt_b, "proj6": dt_pr, "nscf": dt_n, "pw2wan": dt_p2w, "w90": dt_w90},
    }
    (OUT_DIR / "v40_job4c_offplane_paw_w90.json").write_text(json.dumps(out, indent=2) + "\n")
    print("  Rotated Ccce W90 spreads:", spreads, flush=True)
    print("\nALL JOB 4C CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    cc = json.loads(CCCE_JSON.read_text())
    seed = {"cell_ang": cc["cell_ang"], "cart24": cc["ccce_relaxed_afm"]["coords_cart_ang"]}
    remote = OUT_LOCAL / "_run_v40_job4c.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4c-{int(time.time()) % 10000}"
    print(f"Arming 55-min killswitch for v4.0 Job 4C ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=55) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=3000, stream=True)
            rc = res.returncode
        finally:
            for fn in ("v40_job4c_offplane_paw_w90.json", "ccce_eg_rot.win", "ccce_eg_rot.wout", "ccce_eg_rot_hr.dat", "ccce_eg_rot_wsvec.dat"):
                try:
                    cb.download(f"/content/p10_v40_4c/{fn}", OUT_LOCAL / fn)
                    print(f"[OK] Downloaded {fn}", flush=True)
                except Exception as e:
                    print(f"[WARN] download {fn} failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4C failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
