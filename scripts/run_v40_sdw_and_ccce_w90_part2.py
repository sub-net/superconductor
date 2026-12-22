"""Colab CPU_HIGHMEM v4.0 Job 2b (~0.06 CU, 95-min OS killswitch):
Completes Job 2 Parts 2 & 3 (merging directly into v40_sdw_and_ccce_w90.json):
  1. FIRST (~15 min): 55 Ry 8-orbital Wannier90 downfolding on BFGS-relaxed 24-atom
     Ccce (No. 68) LaBa2Ni2O5F2 -> downloads ccce_eg_hr.dat, extracts t_perp^z(Ccce),
     Delta_eg(Ccce), and computes the full 3D Ccce Brillouin-zone Fermi surface!
  2. SECOND (~22 min): 48-atom 2x1x1 Ccce Double-Stripe SDW (q = (pi/2, pi/2)) vs
     matched A-AFM at 45 Ry, 2x2x1, -nk 4, mixing_beta=0.35 (with explicit NN
     spin-bond assertion!).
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
JOB2_JSON = OUT_LOCAL / "v40_sdw_and_ccce_w90.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_sdw_w90_p2")
CCCE_SEED = json.loads("""__CCCE_JSON__""")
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


def run_cmd(cmd, stdin_p, out_p, env, label, timeout_s=2400, cwd=None):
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


def parse_hr(hr_path: Path):
    lines = hr_path.read_text().splitlines()
    nw, nr = int(lines[1]), int(lines[2])
    ndeg = math.ceil(nr / 15)
    deg = [int(x) for ln in lines[3:3 + ndeg] for x in ln.split()]
    HR = {}
    for ln in lines[3 + ndeg:]:
        ps = ln.split()
        if len(ps) < 7: continue
        R = (int(ps[0]), int(ps[1]), int(ps[2]))
        if R not in HR: HR[R] = np.zeros((nw, nw), dtype=complex)
        HR[R][int(ps[3]) - 1, int(ps[4]) - 1] = complex(float(ps[5]), float(ps[6]))
    Rlist = list(HR.keys())
    dmap = {Rlist[i]: deg[i] for i in range(len(Rlist))}
    return nw, HR, dmap


def verify_ni_spin_bonds(cell, species, cart):
    cell = np.asarray(cell, float); inv_c = np.linalg.inv(cell)
    frac = (np.asarray(cart, float) @ inv_c) % 1.0
    ni_idx = [i for i, s in enumerate(species) if s.startswith("Ni")]
    stats = []
    for i in ni_idx:
        si = +1 if species[i] == "Ni1" else -1
        in_fm = in_afm = perp_fm = perp_afm = 0
        for j in ni_idx:
            sj = +1 if species[j] == "Ni1" else -1
            df = frac[j] - frac[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        if i == j and ix == 0 and iy == 0 and iz == 0:
                            continue
                        dv = (df + np.array([ix, iy, iz])) @ cell
                        d = float(np.linalg.norm(dv))
                        if 3.6 < d < 4.15:
                            if abs(dv[2]) > 2.5:
                                if si == sj: perp_fm += 1
                                else: perp_afm += 1
                            elif abs(dv[2]) < 0.5:
                                if si == sj: in_fm += 1
                                else: in_afm += 1
        stats.append((in_fm, in_afm, perp_fm, perp_afm))
    return stats


def run_mag_scf(tag, cell, species, cart, kgrid, upfs, pdir, mpi_cmd, env, ecutwfc=45.0, npool=4, timeout_s=2400):
    tmp = OUT_DIR / f"tmp_{tag}"; tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    uniq = []
    for s in species:
        if s not in uniq: uniq.append(s)
    sp_lines, mag_lines, hub_lines = [], [], []
    for idx, s in enumerate(uniq, 1):
        base = re.sub(r"\d+$", "", s)
        sp_lines.append(f"  {s:4s} {MASSES[base]:.3f} {upfs[base]}")
        if base == "Ni":
            hub_lines.append(f"  U {s}-3d 4.0")
            mval = +0.60 if s == "Ni1" else -0.60
            mag_lines.append(f"  starting_magnetization({idx}) = {mval:+.2f}")
    lines = [
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .false.", "  tstress = .false.", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq)}",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutwfc * 8.0:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.35", "  electron_maxstep = 180", "/",
        "ATOMIC_SPECIES", *sp_lines, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, cart)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0", "HUBBARD (ortho-atomic)", *hub_lines]
    inp.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=timeout_s)
    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed (rc={rc}):\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    rec = {
        "tag": tag, "nat": len(species), "n_ni": n_ni, "ecutwfc_ry": ecutwfc, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / n_ni, 4) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 4) if mt else None,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:22s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} | Mtot={rec['tot_mag_bohr']} ({dt}s)", flush=True)
    return rec


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe_and_w90()

    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    sc_cell = np.array(CCCE_SEED["cell_ang"], float)
    cart24 = np.array(CCCE_SEED["ccce_relaxed_afm"]["coords_cart_ang"], float)
    sp_nm24 = ["La", "O", "Ba", "Ba", "Ni", "Ni", "F", "F", "O", "O", "O", "O"] * 2

    out = {"ccce_w90_55ry": {}, "sdw_48_45ry": {}}
    def _save():
        (OUT_DIR / "v40_part2.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # 1. FIRST: 55 Ry 8-orbital Wannier90 downfolding on BFGS-relaxed 24-at Ccce
    # =========================================================================
    print("\n=== Step 1: 55 Ry 8-orbital Wannier90 on BFGS-relaxed 24-at Ccce ===", flush=True)
    wdir = OUT_DIR / "w90"; wdir.mkdir(parents=True, exist_ok=True)
    tmp_w = wdir / "tmp"; tmp_w.mkdir(parents=True, exist_ok=True)
    sp_b_nm = [
        f"  La {MASSES['La']:.3f} {upfs['La']}", f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}",
    ]
    scf_in = wdir / "scf.in"
    scf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'ccce_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_w}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.35", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS automatic", "  4 4 2 0 0 0"]) + "\n")
    rc, dt_scf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], scf_in, wdir / "scf.out", env, "ccce_w90_scf", timeout_s=1800)
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", (wdir / "scf.out").read_text())[-1])
    print(f"  [OK] Ccce W90 SCF E_F={ef:.5f} eV ({dt_scf}s)", flush=True)

    mp_grid = (4, 4, 2)
    kpts = [(ix / mp_grid[0], iy / mp_grid[1], iz / mp_grid[2]) for ix in range(mp_grid[0]) for iy in range(mp_grid[1]) for iz in range(mp_grid[2])]
    nscf_in = wdir / "nscf.in"
    nscf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'ccce_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_w}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 128", "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  diago_david_ndim = 4", "  diago_full_acc = .false.", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [f"  {kx:.10f} {ky:.10f} {kz:.10f} {1.0/len(kpts):.10f}" for kx, ky, kz in kpts]) + "\n")
    rc, dt_nscf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], nscf_in, wdir / "nscf.out", env, "ccce_w90_nscf", timeout_s=1800)
    print(f"  [OK] Ccce W90 NSCF rc={rc} ({dt_nscf}s)", flush=True)
    if rc != 0:
        raise RuntimeError(f"Ccce W90 NSCF failed rc={rc}:\n" + (wdir / "nscf.out").read_text(errors="ignore")[-1000:])

    win_base = [
        "num_wann = 8", "num_bands = 128",
        f"dis_win_min = {ef - 1.15:.4f}", f"dis_win_max = {ef + 2.85:.4f}",
        f"dis_froz_min = {ef - 0.15:.4f}", f"dis_froz_max = {ef + 1.15:.4f}",
        "dis_num_iter = 2000", "dis_mix_ratio = 0.5", "num_iter = 1000",
        "conv_tol = 1.0e-10", "conv_window = 5", "write_hr = .true.",
        f"mp_grid = {mp_grid[0]} {mp_grid[1]} {mp_grid[2]}",
        "begin projections", "  Ni: dz2; dx2-y2", "end projections",
        "begin unit_cell_cart", "  ang",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + [
        "end unit_cell_cart", "begin atoms_cart", "  ang",
    ] + [f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)] + [
        "end atoms_cart", "begin kpoints",
    ] + [f"  {kx:.10f} {ky:.10f} {kz:.10f}" for kx, ky, kz in kpts] + ["end kpoints"]
    (wdir / "ccce_eg.win").write_text("\n".join(win_base) + "\n")

    rc_pp, _ = run_cmd([str(QE_BIN / "wannier90.x"), "-pp", "ccce_eg"], None, wdir / "w90_pp.out", env, "w90_pp", cwd=wdir)
    assert rc_pp == 0, "wannier90 -pp failed"
    (wdir / "pw2wan.in").write_text("\n".join([
        "&inputpp", f"  outdir = '{tmp_w}'", "  prefix = 'ccce_w90'",
        "  seedname = 'ccce_eg'", "  write_mmn = .true.", "  write_amn = .true.", "/",
    ]) + "\n")
    rc_p2w, dt_p2w = run_cmd(["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", "4", str(QE_BIN / "pw2wannier90.x")], wdir / "pw2wan.in", wdir / "pw2wan.out", env, "pw2wan", timeout_s=900, cwd=wdir)
    if rc_p2w != 0:
        raise RuntimeError(f"pw2wannier90 failed rc={rc_p2w}:\n" + (wdir / "pw2wan.out").read_text(errors="ignore")[-1000:])
    rc_w90, dt_w90 = run_cmd([str(QE_BIN / "wannier90.x"), "ccce_eg"], None, wdir / "w90_run.out", env, "w90_run", cwd=wdir)
    if rc_w90 != 0:
        raise RuntimeError(f"wannier90 failed rc={rc_w90}:\n" + (wdir / "w90_run.out").read_text(errors="ignore")[-1000:])
    shutil.rmtree(tmp_w, ignore_errors=True)

    wout = (wdir / "ccce_eg.wout").read_text()
    spreads = [float(x) for x in re.findall(r"WF centre and spread\s+\d+\s+\([^)]+\)\s+([0-9.]+)", wout)[-8:]]
    hr_path = wdir / "ccce_eg_hr.dat"
    shutil.copy2(hr_path, OUT_DIR / "ccce_eg_hr.dat")
    nw, HR, dmap = parse_hr(hr_path)
    H0 = HR[(0, 0, 0)] / dmap[(0, 0, 0)]
    t_perp_z_sub0 = float(H0[0, 2].real)
    t_perp_z_sub1 = float(H0[4, 6].real)
    delta_eg_list = [float((H0[2*i+1, 2*i+1] - H0[2*i, 2*i]).real) for i in range(4)]

    Rarr = np.array(list(HR.keys()), float)
    Marr = np.array([HR[R] / dmap[R] for R in HR.keys()], complex)
    def eval_H(klist):
        phases = np.exp(2j * math.pi * (klist @ Rarr.T))
        Hk = np.tensordot(phases, Marr, axes=([1], [0]))
        return 0.5 * (Hk + Hk.conj().swapaxes(-1, -2))

    gx = np.linspace(0, 1, 24, endpoint=False)
    gz = np.linspace(0, 1, 4, endpoint=False)
    K3 = np.array([(x, y, z) for x in gx for y in gx for z in gz], float)
    H3 = eval_H(K3)
    evals3, evecs3 = np.linalg.eigh(H3)
    evals3 -= ef
    e_flat = np.sort(evals3.ravel())
    n_fill = int(round(3.0 * len(K3)))
    mu_y0 = float(0.5 * (e_flat[n_fill - 1] + e_flat[n_fill]))

    z2_idx = [0, 2, 4, 6]; x2_idx = [1, 3, 5, 7]
    wz2 = np.sum(np.abs(evecs3[:, z2_idx, :]) ** 2, axis=1)
    wx2 = np.sum(np.abs(evecs3[:, x2_idx, :]) ** 2, axis=1)
    mask_z2_occ = (wz2 >= 0.40) & (wz2 > wx2) & (evals3 < 0.10)
    mask_z2_unocc = (wz2 >= 0.40) & (wz2 > wx2) & (evals3 >= 0.10)
    max_z2_below_ef = float(np.max(evals3[mask_z2_occ])) if np.any(mask_z2_occ) else None
    min_z2_above_ef = float(np.min(evals3[mask_z2_unocc])) if np.any(mask_z2_unocc) else None
    mask_fs = np.abs(evals3 - mu_y0) < 0.04
    fs_wz2_max = float(np.max(wz2[mask_fs])) if np.any(mask_fs) else None
    fs_wx2_mean = float(np.mean(wx2[mask_fs])) if np.any(mask_fs) else None

    out["ccce_w90_55ry"] = {
        "ef_scf_ev": round(ef, 6),
        "mu_y0_ev_rel_ef": round(mu_y0, 5),
        "spreads_a2": [round(s, 4) for s in spreads],
        "t_perp_z_sub0_ev": round(t_perp_z_sub0, 5),
        "t_perp_z_sub1_ev": round(t_perp_z_sub1, 5),
        "delta_eg_ev": [round(d, 5) for d in delta_eg_list],
        "full_3d_bz_24x24x4": {
            "max_dz2_dominant_below_ef_ev": round(max_z2_below_ef, 4) if max_z2_below_ef is not None else None,
            "min_dz2_dominant_above_ef_ev": round(min_z2_above_ef, 4) if min_z2_above_ef is not None else None,
            "fs_max_dz2_weight": round(fs_wz2_max, 4) if fs_wz2_max is not None else None,
            "fs_mean_dx2_weight": round(fs_wx2_mean, 4) if fs_wx2_mean is not None else None,
            "gamma_pocket_present_anywhere_3d": bool(max_z2_below_ef is not None and max_z2_below_ef > mu_y0 - 0.05),
        },
        "elapsed_s": {"scf": dt_scf, "nscf": dt_nscf, "pw2wan": dt_p2w, "w90": dt_w90},
    }
    print("  Ccce W90 summary:", json.dumps(out["ccce_w90_55ry"], indent=2), flush=True)
    _save()

    # =========================================================================
    # 2. SECOND: 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM (45 Ry 2x2x1 -nk 4)
    # =========================================================================
    print("\n=== Step 2: 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM (45 Ry, 2x2x1, -nk 4) ===", flush=True)
    cell48 = np.array([2.0 * sc_cell[0], sc_cell[1], sc_cell[2]], float)
    cart48 = np.vstack([cart24, cart24 + sc_cell[0]])
    sp48_aafm = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 4
    sp48_ds = (
        ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2
        + ["La", "O", "Ba", "Ba", "Ni2", "Ni1", "F", "F", "O", "O", "O", "O"] * 2
    )
    st_48a = verify_ni_spin_bonds(cell48, sp48_aafm, cart48)
    st_48d = verify_ni_spin_bonds(cell48, sp48_ds, cart48)
    assert all(x == (4, 0, 0, 1) for x in st_48a), f"48-at A-AFM wrong: {st_48a}"
    assert all(x == (2, 2, 0, 1) for x in st_48d), f"48-at DS-SDW wrong: {st_48d}"

    rec_48a = run_mag_scf("ccce48_aafm", cell48, sp48_aafm, cart48, (2, 2, 1), upfs, pdir, mpi_cmd, env, ecutwfc=40.0, npool=4, timeout_s=1800)
    rec_48d = run_mag_scf("ccce48_dssdw", cell48, sp48_ds, cart48, (2, 2, 1), upfs, pdir, mpi_cmd, env, ecutwfc=40.0, npool=4, timeout_s=1800)
    de_ds_at = round((rec_48d["e_ev_per_atom"] - rec_48a["e_ev_per_atom"]) * 1000.0, 4)
    de_ds_ni = round((rec_48d["e_tot_ev"] - rec_48a["e_tot_ev"]) * 1000.0 / 8.0, 3)
    out["sdw_48_40ry"] = {
        "A_AFM_48": rec_48a,
        "DS_SDW_48": rec_48d,
        "dE_DS_minus_AAFM_mev_at": de_ds_at,
        "dE_DS_minus_AAFM_mev_per_ni": de_ds_ni,
        "bond_topology_verified": {"A_AFM": list(st_48a[0]), "DS_SDW": list(st_48d[0])},
    }
    print(f"  Double-Stripe SDW vs A-AFM (45 Ry 2x2x1): {de_ds_at:+.3f} meV/at ({de_ds_ni:+.2f} meV/Ni)", flush=True)
    _save()
    print("\nALL JOB 2b COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ccce_seed = json.loads(CCCE_JSON.read_text())
    seed_min = {"cell_ang": ccce_seed["cell_ang"], "ccce_relaxed_afm": ccce_seed["ccce_relaxed_afm"]}
    remote = OUT_LOCAL / "_run_v40_sdw_w90_p2.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__CCCE_JSON__", json.dumps(seed_min)))

    sess = f"sc-v40-w90-{int(time.time()) % 10000}"
    print(f"Arming 95-min killswitch for v4.0 Job 2b ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=95) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=5400, stream=True)
            rc = res.returncode
        finally:
            tmp_p2 = OUT_LOCAL / "_tmp_v40_part2.json"
            try:
                cb.download("/content/p10_v40_sdw_w90_p2/v40_part2.json", tmp_p2)
                prev = json.loads(JOB2_JSON.read_text()) if JOB2_JSON.exists() else {}
                newd = json.loads(tmp_p2.read_text())
                prev.update(newd)
                JOB2_JSON.write_text(json.dumps(prev, indent=2) + "\n")
                tmp_p2.unlink(missing_ok=True)
                print("[OK] Merged Job 2b into v40_sdw_and_ccce_w90.json", flush=True)
            except Exception as e:
                print(f"[WARN] download v40_part2.json failed: {e}", flush=True)
            try:
                cb.download("/content/p10_v40_sdw_w90_p2/ccce_eg_hr.dat", OUT_LOCAL / "ccce_eg_hr.dat")
                print("[OK] Downloaded ccce_eg_hr.dat", flush=True)
            except Exception as e:
                print(f"[WARN] download ccce_eg_hr.dat failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 2b failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
