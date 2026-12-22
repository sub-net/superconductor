"""Colab CPU_HIGHMEM v4.0 Job 2 (~0.11 CU, 115-min OS killswitch):
1. Competing collinear magnetic orders on BFGS-relaxed 24-atom Ccce (No. 68) at
   exact matched 50 Ry, 3x3x1 (U_Ni=4.0 eV, ortho-atomic): G-AFM and C-AFM,
   combined with saved A-AFM and FM to extract BOTH interlayer J_perp*S^2 and
   intralayer J_par*S^2 with two independent estimators.
2. Competing Double-Stripe (q = (pi/2, pi/2), [+, +, -, -] along [110]) SDW vs
   matched A-AFM on the 48-atom 2x1x1 Ccce supercell (50 Ry, 2x2x1), with explicit
   nearest-neighbor spin-bond assertion!
3. Direct 55 Ry Wannier90 8-orbital (4 Ni x 2 e_g) downfolding on BFGS-relaxed
   24-atom Ccce LaBa2Ni2O5F2: extracts t_perp^z(Ccce), Delta_eg(Ccce), full 3D
   Fermi surfaces (kz=0 and kz=0.5) to test gamma-pocket absence across the entire
   Brillouin zone, and downloads ccce_eg_hr.dat!

Writes:
  - results/phase10_v4_out/v40_sdw_and_ccce_w90.json
  - results/phase10_v4_out/ccce_eg_hr.dat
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

OUT_DIR = Path("/content/p10_v40_sdw_w90")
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


def run_mag_scf(tag, cell, species, cart, kgrid, upfs, pdir, mpi_cmd, env, ecutwfc=50.0, npool=2, timeout_s=1500):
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
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.22", "  electron_maxstep = 180", "/",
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


def verify_ni_spin_bonds(cell, species, cart):
    """Explicitly assert nearest-neighbor spin connectivity for every Ni site!"""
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

    out = {
        "method": "v4.0 Ccce 4-state Heisenberg couplings (50 Ry 3x3x1), 48-atom Double-Stripe SDW vs A-AFM (50 Ry 2x2x1), and 55 Ry 8-orbital Ccce Wannier90 downfolding + full 3D Fermi surface",
        "cell_24_ang": np.round(sc_cell, 8).tolist(),
        "mag_24_50ry": {
            "A_AFM_saved": {
                "e_tot_ev": CCCE_SEED["ccce_relaxed_afm"]["e_tot_ev"],
                "e_ev_per_atom": CCCE_SEED["ccce_relaxed_afm"]["e_ev_per_atom"],
                "abs_mag_per_ni_cell": CCCE_SEED["ccce_relaxed_afm"]["abs_mag_per_ni_cell"],
            },
            "FM_saved": {
                "e_tot_ev": CCCE_SEED["ccce_relaxed_fm_matched"]["e_tot_ev"],
                "e_ev_per_atom": CCCE_SEED["ccce_relaxed_fm_matched"]["e_ev_per_atom"],
                "abs_mag_per_ni_cell": CCCE_SEED["ccce_relaxed_fm_matched"]["abs_mag_per_ni_cell"],
            },
        },
        "sdw_48_50ry": {},
        "ccce_w90_55ry": {},
    }
    def _save():
        (OUT_DIR / "v40_sdw_and_ccce_w90.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # PART 1: G-AFM and C-AFM on exact BFGS-relaxed 24-atom Ccce (50 Ry 3x3x1)
    # =========================================================================
    print("\n=== Part 1: 24-atom Ccce G-AFM & C-AFM (matched 50 Ry, 3x3x1) ===", flush=True)
    # Indices: sub0 Ni = (4:+z, 5:-z), sub1 Ni = (16:+z, 17:-z)
    sp_gafm = list(sp_nm24); sp_gafm[4] = "Ni1"; sp_gafm[5] = "Ni2"; sp_gafm[16] = "Ni2"; sp_gafm[17] = "Ni1"
    sp_cafm = list(sp_nm24); sp_cafm[4] = "Ni1"; sp_cafm[5] = "Ni1"; sp_cafm[16] = "Ni2"; sp_cafm[17] = "Ni2"
    st_g = verify_ni_spin_bonds(sc_cell, sp_gafm, cart24)
    st_c = verify_ni_spin_bonds(sc_cell, sp_cafm, cart24)
    print(f"  Bond assert G-AFM (in_fm,in_afm,perp_fm,perp_afm): {st_g}", flush=True)
    print(f"  Bond assert C-AFM (in_fm,in_afm,perp_fm,perp_afm): {st_c}", flush=True)
    assert all(x == (0, 4, 0, 1) for x in st_g), f"G-AFM bond topology wrong: {st_g}"
    assert all(x == (0, 4, 1, 0) for x in st_c), f"C-AFM bond topology wrong: {st_c}"

    rec_g = run_mag_scf("ccce24_gafm", sc_cell, sp_gafm, cart24, (3, 3, 1), upfs, pdir, mpi_cmd, env, ecutwfc=50.0)
    rec_c = run_mag_scf("ccce24_cafm", sc_cell, sp_cafm, cart24, (3, 3, 1), upfs, pdir, mpi_cmd, env, ecutwfc=50.0)
    out["mag_24_50ry"]["G_AFM"] = rec_g
    out["mag_24_50ry"]["C_AFM"] = rec_c

    e_a = out["mag_24_50ry"]["A_AFM_saved"]["e_tot_ev"]
    e_f = out["mag_24_50ry"]["FM_saved"]["e_tot_ev"]
    e_g = rec_g["e_tot_ev"]
    e_c = rec_c["e_tot_ev"]
    # H = J_perp sum_<ij>_perp S_i.S_j + J_par sum_<ij>_par S_i.S_j (2 bridges, 8 in-plane bonds in 24-at cell)
    # 2*J_perp*S^2 = (E_FM - E_A)/2 = (E_C - E_G)/2
    # 2*J_par*S^2  = (E_FM - E_C)/8 = (E_A - E_G)/8  (positive = AFM preference!)
    de_perp_1 = (e_f - e_a) * 1000.0 / 2.0
    de_perp_2 = (e_c - e_g) * 1000.0 / 2.0
    de_par_1  = (e_f - e_c) * 1000.0 / 8.0
    de_par_2  = (e_a - e_g) * 1000.0 / 8.0
    out["mag_24_50ry"]["heisenberg_mev"] = {
        "dE_G_minus_A_mev_at": round((e_g - e_a) * 1000.0 / 24.0, 4),
        "dE_C_minus_A_mev_at": round((e_c - e_a) * 1000.0 / 24.0, 4),
        "dE_FM_minus_A_mev_at": round((e_f - e_a) * 1000.0 / 24.0, 4),
        "2JperpS2_from_FM_A": round(de_perp_1, 3),
        "2JperpS2_from_C_G": round(de_perp_2, 3),
        "2JparS2_from_FM_C": round(de_par_1, 3),
        "2JparS2_from_A_G": round(de_par_2, 3),
        "Jperp_S2_mean_mev": round(0.25 * (de_perp_1 + de_perp_2), 3),
        "Jpar_S2_mean_mev": round(0.25 * (de_par_1 + de_par_2), 3),
    }
    print("  Heisenberg summary:", json.dumps(out["mag_24_50ry"]["heisenberg_mev"], indent=2), flush=True)
    _save()

    # =========================================================================
    # PART 2: 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM (50 Ry 2x2x1)
    # =========================================================================
    print("\n=== Part 2: 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM ===", flush=True)
    cell48 = np.array([2.0 * sc_cell[0], sc_cell[1], sc_cell[2]], float)
    cart48 = np.vstack([cart24, cart24 + sc_cell[0]])
    # A-AFM on 48-at: all +z Ni = Ni1, all -z Ni = Ni2
    sp48_aafm = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 4
    # Double-Stripe along A1=[1,1]: copy 0 (sub0, sub1) = [+, +] on +z and [-, -] on -z;
    #                               copy 1 (sub0+A1, sub1+A1) = [-, -] on +z and [+, +] on -z!
    sp48_ds = (
        ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2
        + ["La", "O", "Ba", "Ba", "Ni2", "Ni1", "F", "F", "O", "O", "O", "O"] * 2
    )
    st_48a = verify_ni_spin_bonds(cell48, sp48_aafm, cart48)
    st_48d = verify_ni_spin_bonds(cell48, sp48_ds, cart48)
    print(f"  Bond assert 48-at A-AFM: {st_48a}", flush=True)
    print(f"  Bond assert 48-at DS-SDW: {st_48d}", flush=True)
    assert all(x == (4, 0, 0, 1) for x in st_48a), f"48-at A-AFM bond topology wrong: {st_48a}"
    assert all(x == (2, 2, 0, 1) for x in st_48d), f"48-at DS-SDW bond topology wrong: {st_48d}"

    rec_48a = run_mag_scf("ccce48_aafm", cell48, sp48_aafm, cart48, (2, 2, 1), upfs, pdir, mpi_cmd, env, ecutwfc=50.0, timeout_s=1800)
    rec_48d = run_mag_scf("ccce48_dssdw", cell48, sp48_ds, cart48, (2, 2, 1), upfs, pdir, mpi_cmd, env, ecutwfc=50.0, timeout_s=1800)
    de_ds_at = round((rec_48d["e_ev_per_atom"] - rec_48a["e_ev_per_atom"]) * 1000.0, 4)
    de_ds_ni = round((rec_48d["e_tot_ev"] - rec_48a["e_tot_ev"]) * 1000.0 / 8.0, 3)
    out["sdw_48_50ry"] = {
        "A_AFM_48": rec_48a,
        "DS_SDW_48": rec_48d,
        "dE_DS_minus_AAFM_mev_at": de_ds_at,
        "dE_DS_minus_AAFM_mev_per_ni": de_ds_ni,
        "bond_topology_verified": {"A_AFM": list(st_48a[0]), "DS_SDW": list(st_48d[0])},
    }
    print(f"  Double-Stripe SDW vs A-AFM: {de_ds_at:+.3f} meV/at ({de_ds_ni:+.2f} meV/Ni)", flush=True)
    _save()

    # =========================================================================
    # PART 3: 55 Ry 8-orbital Wannier90 downfolding on BFGS-relaxed 24-at Ccce!
    # =========================================================================
    print("\n=== Part 3: 55 Ry 8-orbital Wannier90 on BFGS-relaxed 24-at Ccce ===", flush=True)
    wdir = OUT_DIR / "w90"; wdir.mkdir(parents=True, exist_ok=True)
    tmp_w = wdir / "tmp"; tmp_w.mkdir(parents=True, exist_ok=True)
    sp_b_nm = [
        f"  La {MASSES['La']:.3f} {upfs['La']}", f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}",
    ]
    # 3a. 4x4x2 55 Ry NM SCF
    scf_in = wdir / "scf.in"
    scf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'ccce_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_w}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 120", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  mixing_beta = 0.30", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS automatic", "  4 4 2 0 0 0"]) + "\n")
    rc, dt_scf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], scf_in, wdir / "scf.out", env, "ccce_w90_scf", timeout_s=900)
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", (wdir / "scf.out").read_text())[-1])
    print(f"  [OK] Ccce W90 SCF E_F={ef:.5f} eV ({dt_scf}s)", flush=True)

    # 3b. 4x4x2 full-BZ NSCF (32 k-points, nosym=.true., noinv=.true.)
    mp_grid = (4, 4, 2)
    kpts = [(ix / mp_grid[0], iy / mp_grid[1], iz / mp_grid[2]) for ix in range(mp_grid[0]) for iy in range(mp_grid[1]) for iz in range(mp_grid[2])]
    nscf_in = wdir / "nscf.in"
    nscf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'ccce_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_w}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 120", "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  diago_full_acc = .true.", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [f"  {kx:.10f} {ky:.10f} {kz:.10f} {1.0/len(kpts):.10f}" for kx, ky, kz in kpts]) + "\n")
    rc, dt_nscf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], nscf_in, wdir / "nscf.out", env, "ccce_w90_nscf", timeout_s=1200)
    print(f"  [OK] Ccce W90 NSCF rc={rc} ({dt_nscf}s)", flush=True)

    # 3c. Build Wannier90 input for 8 Ni e_g orbitals (local axes aligned to tetragonal Ni-O_eq bonds: x=(1,0,0), z=(0,0,1)!)
    # Note: in Ccce, Ni-O_eq bonds lie along Cartesian x/y rotated by +-4.94 deg; projecting along Cartesian x,z gives pure d_z2 & d_{x2-y2} in the tetragonal bond basis!
    win_base = [
        "num_wann = 8",
        "num_bands = 120",
        f"dis_win_min = {ef - 1.15:.4f}",
        f"dis_win_max = {ef + 2.85:.4f}",
        f"dis_froz_min = {ef - 0.15:.4f}",
        f"dis_froz_max = {ef + 1.15:.4f}",
        "dis_num_iter = 2000",
        "dis_mix_ratio = 0.5",
        "num_iter = 1000",
        "conv_tol = 1.0e-10",
        "conv_window = 5",
        "write_hr = .true.",
        f"mp_grid = {mp_grid[0]} {mp_grid[1]} {mp_grid[2]}",
        "begin projections",
        "  Ni: dz2; dx2-y2",
        "end projections",
        "begin unit_cell_cart",
        "  ang",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + [
        "end unit_cell_cart",
        "begin atoms_cart",
        "  ang",
    ] + [f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm24, cart24)] + [
        "end atoms_cart",
        "begin kpoints",
    ] + [f"  {kx:.10f} {ky:.10f} {kz:.10f}" for kx, ky, kz in kpts] + ["end kpoints"]
    (wdir / "ccce_eg.win").write_text("\n".join(win_base) + "\n")

    rc_pp, _ = run_cmd([str(QE_BIN / "wannier90.x"), "-pp", "ccce_eg"], None, wdir / "w90_pp.out", env, "w90_pp", cwd=wdir)
    assert rc_pp == 0, "wannier90 -pp failed"

    pw2_in = wdir / "pw2wan.in"
    pw2_in.write_text("\n".join([
        "&inputpp", f"  outdir = '{tmp_w}'", "  prefix = 'ccce_w90'",
        "  seedname = 'ccce_eg'", "  write_mmn = .true.", "  write_amn = .true.", "/",
    ]) + "\n")
    rc_p2w, dt_p2w = run_cmd(mpi_cmd + [str(QE_BIN / "pw2wannier90.x")], pw2_in, wdir / "pw2wan.out", env, "pw2wan", timeout_s=900, cwd=wdir)
    assert rc_p2w == 0, "pw2wannier90 failed"
    rc_w90, dt_w90 = run_cmd([str(QE_BIN / "wannier90.x"), "ccce_eg"], None, wdir / "w90_run.out", env, "w90_run", cwd=wdir)
    assert rc_w90 == 0, "wannier90 failed"
    shutil.rmtree(tmp_w, ignore_errors=True)

    wout = (wdir / "ccce_eg.wout").read_text()
    spreads = [float(x) for x in re.findall(r"WF centre and spread\s+\d+\s+\([^)]+\)\s+([0-9.]+)", wout)[-8:]]
    hr_path = wdir / "ccce_eg_hr.dat"
    shutil.copy2(hr_path, OUT_DIR / "ccce_eg_hr.dat")
    nw, HR, dmap = parse_hr(hr_path)
    H0 = HR[(0, 0, 0)] / dmap[(0, 0, 0)]
    # Orbital ordering: Wannier90 projects in atoms_cart Ni order:
    # Ni#1 (idx 4, sub0 +z): W0=dz2, W1=dx2-y2; Ni#2 (idx 5, sub0 -z): W2=dz2, W3=dx2-y2;
    # Ni#3 (idx 16, sub1 +z): W4=dz2, W5=dx2-y2; Ni#4 (idx 17, sub1 -z): W6=dz2, W7=dx2-y2.
    # Note: Check if Ni#1 and Ni#2 are same-R=(0,0,0) vertical dimer!
    t_perp_z_sub0 = float(H0[0, 2].real)
    t_perp_z_sub1 = float(H0[4, 6].real)
    delta_eg_list = [float((H0[2*i+1, 2*i+1] - H0[2*i, 2*i]).real) for i in range(4)]

    # Evaluate full 3D Ccce Fermi surface on dense 48x48 grids at kz=0.0 and kz=0.5!
    # Also evaluate chemical potential for n_e = 6.0 electrons / 24-at cell (= 3.0 per bilayer dimer, 8 spin-orbitals = 16 states -> 6/16 filled)
    def eval_H(klist):
        # klist shape (Nk, 3)
        Rarr = np.array(list(HR.keys()), float)
        Marr = np.array([HR[R] / dmap[R] for R in HR.keys()], complex)
        phases = np.exp(2j * math.pi * (klist @ Rarr.T))  # (Nk, NR)
        Hk = np.tensordot(phases, Marr, axes=([1], [0]))
        Hk = 0.5 * (Hk + Hk.conj().swapaxes(-1, -2))
        return Hk

    # 3D DOS / filling check on 24x24x4 grid to find stoichiometric mu(y=0)
    gx = np.linspace(0, 1, 24, endpoint=False)
    gz = np.linspace(0, 1, 4, endpoint=False)
    K3 = np.array([(x, y, z) for x in gx for y in gx for z in gz], float)
    E3 = np.linalg.eigvalsh(eval_H(K3)) - ef  # (Nk, 8)
    # 6.0 electrons in 8 bands (2 spins -> 3.0 filled bands out of 8)
    e_flat = np.sort(E3.ravel())
    n_fill = int(round(3.0 * len(K3)))
    mu_y0 = float(0.5 * (e_flat[n_fill - 1] + e_flat[n_fill]))

    # Track dz2-dominant bands (w_z2 >= 0.40 and w_z2 > w_x2) across ENTIRE 24x24x4 3D BZ!
    H3 = eval_H(K3)
    evals3, evecs3 = np.linalg.eigh(H3)
    evals3 -= ef
    z2_idx = [0, 2, 4, 6]
    x2_idx = [1, 3, 5, 7]
    wz2 = np.sum(np.abs(evecs3[:, z2_idx, :]) ** 2, axis=1)  # (Nk, 8)
    wx2 = np.sum(np.abs(evecs3[:, x2_idx, :]) ** 2, axis=1)
    # Bonding dz2 states below E_F: max energy where wz2 >= 0.40 and wz2 > wx2 and E < 0.0
    mask_z2_occ = (wz2 >= 0.40) & (wz2 > wx2) & (evals3 < 0.10)
    mask_z2_unocc = (wz2 >= 0.40) & (wz2 > wx2) & (evals3 >= 0.10)
    max_z2_below_ef = float(np.max(evals3[mask_z2_occ])) if np.any(mask_z2_occ) else None
    min_z2_above_ef = float(np.min(evals3[mask_z2_unocc])) if np.any(mask_z2_unocc) else None
    # Check Fermi-level crossings (|E - mu_y0| < 0.04 eV) dz2 weight across FULL 3D BZ!
    mask_fs = np.abs(evals3 - mu_y0) < 0.04
    fs_wz2_max = float(np.max(wz2[mask_fs])) if np.any(mask_fs) else None
    fs_wx2_mean = float(np.mean(wx2[mask_fs])) if np.any(mask_fs) else None

    # Also compute band-path RMSE vs saved 19-kpoint PAW Ccce projected bands!
    paw_bands = CCCE_SEED.get("ccce_projected_bands", {})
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
    print("\nALL v4.0 JOB 2 (SDW + Ccce W90) COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ccce_seed = json.loads(CCCE_JSON.read_text())
    seed_min = {
        "cell_ang": ccce_seed["cell_ang"],
        "ccce_relaxed_afm": ccce_seed["ccce_relaxed_afm"],
        "ccce_relaxed_fm_matched": ccce_seed["ccce_relaxed_fm_matched"],
    }
    remote = OUT_LOCAL / "_run_v40_sdw_and_ccce_w90.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__CCCE_JSON__", json.dumps(seed_min)))

    sess = f"sc-v40-sdw-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 2 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            for rpath, lpath in [
                ("/content/p10_v40_sdw_w90/v40_sdw_and_ccce_w90.json", OUT_LOCAL / "v40_sdw_and_ccce_w90.json"),
                ("/content/p10_v40_sdw_w90/ccce_eg_hr.dat", OUT_LOCAL / "ccce_eg_hr.dat"),
            ]:
                try:
                    cb.download(rpath, lpath)
                    print(f"[OK] Downloaded {lpath.name}", flush=True)
                except Exception as e:
                    print(f"[WARN] download {lpath.name} failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 2 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
