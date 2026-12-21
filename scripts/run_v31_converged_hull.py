"""Colab CPU_HIGHMEM v3.1 Job 2 (~0.15 CU, 115-min OS killswitch):
Fixes Referee MAJOR M3 (unconverged/high-stress hull competitors & unrelaxed binaries):
Runs UNIFORM 55 Ry PAW PBE+U (ecutrho=440 Ry, mp smearing 0.015 Ry, U_Ni=4.0 eV,
HUBBARD ortho-atomic) vc-relax (press_conv_thr=0.5 kbar, forc_conv_thr=3d-4) + dense 55 Ry SCF for:
  A. ALL 7 non-Ni hull-facet binaries & oxyfluorides (tiny 2-8 at cells, ~4 min total):
     BaO, SrO, BaF2, SrF2, La2O3 (P-3m1), LaOF (P4/nmm), LaF3 (P6_3/mmc 8-at)
  B. ALL unconverged / stressed Ni-bearing competitors & Sr target (restarting from v3.0 coords!):
     1. LaSr2Ni2O5F2 (I4/mmm, 12-at A-AFM 55 Ry vc-relax -> 6x6x2 A-AFM & FM SCF)
     2. LaNiO3 (R-3c, 10-at FM 55 Ry vc-relax -> 5x5x5 SCF; fixes +50.2 kbar Pulay stress)
     3. La2NiO3F2 (Cccm Wissel 2018, 16-at AFM 55 Ry vc-relax -> 3x3x3 SCF; fixes +50.9 kbar & F=1.23)
     4. BaNiF4 (Cmc2_1, 12-at AFM 55 Ry vc-relax -> 3x3x3 SCF; fixes F=0.207)
     5. SrNiF4 (Cmc2_1, 12-at AFM 55 Ry vc-relax -> 3x3x3 SCF; fixes bfgs_converged=false)
     6. La2NiO4 (I4/mmm sqrt2 AFM, 14-at 55 Ry vc-relax -> 3x3x2 SCF; fixes F=0.514)
     7. La2BaNiO5 (Immm 1D-AFM, 18-at 55 Ry vc-relax -> 3x3x2 SCF)

Writes:
  - results/phase10_v4_out/v31_converged_hull_55ry.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v31_hull_55ry")
SEED_DATA = json.loads("""__SEED_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Sr": 87.620, "Ni": 58.693, "O": 15.999, "F": 18.998}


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


def min_dist_check(cell, spos):
    cell = np.asarray(cell, float)
    spos = np.asarray(spos, float)
    dmin = 99.0
    n = len(spos)
    for i in range(n):
        for j in range(i + 1, n):
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if d < dmin:
                            dmin = d
    return round(dmin, 4)


def parse_final_cell_and_pos(txt: str, nat: int, fallback_cell, fallback_spos):
    cblocks = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = fallback_cell
    if cblocks:
        cell = np.array([list(map(float, ln.split()[:3])) for ln in cblocks[-1].strip().splitlines()], float)
    spos = fallback_spos
    if pblocks:
        spos = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) % 1.0
    return cell, spos


def run_pw(tag, calc, cell, species, spos, kgrid, upfs, pdir, mpi_cmd, env, mag_mode="nm", timeout_s=1100, npool=2):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"

    uniq_sp = []
    for s in species:
        if s not in uniq_sp:
            uniq_sp.append(s)
    sp_lines, mag_lines, hub_lines = [], [], []
    for idx, s in enumerate(uniq_sp, 1):
        base = re.sub(r"\d+$", "", s)
        sp_lines.append(f"  {s:4s} {MASSES[base]:.3f} {upfs[base]}")
        if base == "Ni":
            hub_lines.append(f"  U {s}-3d 4.0")
            if mag_mode == "afm":
                mval = 0.65 if s == "Ni1" else -0.65
                mag_lines.append(f"  starting_magnetization({idx}) = {mval:+.2f}")
            elif mag_mode == "fm":
                mag_lines.append(f"  starting_magnetization({idx}) = +0.55")

    nspin = 1 if mag_mode == "nm" else 2
    sys_extra = [f"  nspin = {nspin}"] + mag_lines
    ctrl_extra, ions_cell = [], []
    if calc == "vc-relax":
        ctrl_extra = ["  forc_conv_thr = 4.0d-4", "  etot_conv_thr = 5.0d-5", "  nstep = 50"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.5", "/"]

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .true.", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq_sp)}",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        *sys_extra, "/",
        "&ELECTRONS", f"  conv_thr = {'1.0d-7' if calc == 'scf' else '1.0d-6'}",
        "  mixing_beta = 0.28", "  electron_maxstep = 150", "/",
        *ions_cell, "ATOMIC_SPECIES", *sp_lines, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, spos)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0"]
    if hub_lines:
        lines += ["HUBBARD (ortho-atomic)", *hub_lines]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                bfgs = len(re.findall(r"!\s+total energy\s+=", txt_))
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | steps={bfgs} iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"  [WARN {tag}] timeout at {timeout_s}s; taking latest step", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    mf = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    mp = re.findall(r"P=\s*([-0-9.]+)", txt)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    cell_f, spos_f = parse_final_cell_and_pos(txt, len(species), np.asarray(cell, float), np.asarray(spos, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s)
        counts[b] = counts.get(b, 0) + 1
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "nat": len(species), "counts": counts,
        "ecutwfc_ry": 55.0, "kgrid": list(kgrid), "mag_mode": mag_mode,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / n_ni, 3) if (ma and n_ni) else 0.0,
        "tot_mag_bohr": round(float(mt[-1]), 3) if mt else 0.0,
        "total_force_ev_a": round(float(mf[-1]) * RY_TO_EV / 0.529177, 5) if mf else None,
        "pressure_kbar": round(float(mp[-1]), 2) if mp else None,
        "vol_a3": round(abs(float(np.linalg.det(cell_f))), 3),
        "min_dist_a": min_dist_check(cell_f, spos_f),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "vc-relax" else None,
        "cell_ang": np.round(cell_f, 7).tolist(),
        "spos": np.round(spos_f, 7).tolist(),
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:26s}] E/at={rec['e_ev_per_atom']:.6f} | P={rec['pressure_kbar']} kbar | F={rec['total_force_ev_a']} | bfgs={rec['bfgs_converged']} ({dt}s)", flush=True)
    return rec, cell_f, spos_f


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"
    upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    out = {
        "method": "v3.1 uniform 55 Ry PAW PBE+U (U_Ni=4.0 eV, ortho-atomic, mp 0.015 Ry) vc-relaxed binaries & converged Ni competitors/targets",
        "binaries": {},
        "ni_phases": {},
    }
    def _save():
        (OUT_DIR / "v31_converged_hull_55ry.json").write_text(json.dumps(out, indent=2) + "\n")

    # =========================================================================
    # PART A: Relax ALL 7 non-Ni hull-facet binaries at uniform 55 Ry (~4 min!)
    # =========================================================================
    def fcc_cell(a):
        return np.array([[0.0, 0.5*a, 0.5*a], [0.5*a, 0.0, 0.5*a], [0.5*a, 0.5*a, 0.0]], float)

    def hex_cell(a, c):
        return np.array([[a, 0.0, 0.0], [-0.5*a, a*math.sqrt(3)/2.0, 0.0], [0.0, 0.0, c]], float)

    binaries = [
        ("BaO_rs", fcc_cell(5.539), ["Ba", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], (6, 6, 6)),
        ("SrO_rs", fcc_cell(5.160), ["Sr", "O"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], (6, 6, 6)),
        ("BaF2",   fcc_cell(6.200), ["Ba", "F", "F"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], (6, 6, 6)),
        ("SrF2",   fcc_cell(5.800), ["Sr", "F", "F"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], (6, 6, 6)),
        # La2O3 A-type (P-3m1, 5-at): La 2d (1/3,2/3,0.245), O1 1a (0,0,0), O2 2d (1/3,2/3,0.645)
        ("La2O3_hex", hex_cell(3.937, 6.130), ["La", "La", "O", "O", "O"], [
            [1/3, 2/3, 0.245], [2/3, 1/3, 0.755], [0.0, 0.0, 0.0], [1/3, 2/3, 0.645], [2/3, 1/3, 0.355]
        ], (6, 6, 4)),
        # LaOF (P4/nmm PbFCl-type, 6-at): La 2c (0,0.5,0.215), O 2a (0,0,0), F 2c (0,0.5,0.645)
        ("LaOF_P4nmm", np.diag([4.091, 4.091, 5.837]), ["La", "La", "O", "O", "F", "F"], [
            [0.0, 0.5, 0.215], [0.5, 0.0, 0.785], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.645], [0.5, 0.0, 0.355]
        ], (6, 6, 4)),
        # LaF3 (P6_3/mmc high-sym 8-at): La 2c (1/3,2/3,1/4), F1 2b (0,0,1/4), F2 4f (1/3,2/3,0.57)
        ("LaF3_P63mmc", hex_cell(4.148, 7.354), ["La", "La", "F", "F", "F", "F", "F", "F"], [
            [1/3, 2/3, 0.25], [2/3, 1/3, 0.75],
            [0.0, 0.0, 0.25], [0.0, 0.0, 0.75],
            [1/3, 2/3, 0.57], [2/3, 1/3, 0.07], [2/3, 1/3, 0.43], [1/3, 2/3, 0.93],
        ], (5, 5, 3)),
    ]
    print("=== PART A: 55 Ry vc-relax of ALL 7 non-Ni hull binaries ===", flush=True)
    for name, cell, sp, spos, kg in binaries:
        r_rel, c_f, s_f = run_pw(f"{name}_vc55", "vc-relax", cell, sp, spos, kg, upfs, pdir, mpi_cmd, env, mag_mode="nm", timeout_s=400)
        r_scf, _, _ = run_pw(f"{name}_scf55", "scf", c_f, sp, s_f, kg, upfs, pdir, mpi_cmd, env, mag_mode="nm", timeout_s=300)
        out["binaries"][name] = {"vcrelax_55ry": r_rel, "scf_55ry": r_scf}
        _save()

    # =========================================================================
    # PART B: Converge ALL stressed / unconverged Ni phases directly at 55 Ry!
    # =========================================================================
    def converge_ni(name, species, k_rel, k_scf, mag_mode, timeout_rel=900, do_fm=False):
        seed = SEED_DATA[name]
        print(f"\n=== {name} (nat={len(species)}, restarting from v3.0 coords) ===", flush=True)
        try:
            r_rel, c_f, s_f = run_pw(f"{name}_vc55", "vc-relax", seed["cell_ang"], species, seed["spos"], k_rel, upfs, pdir, mpi_cmd, env, mag_mode=mag_mode, timeout_s=timeout_rel)
            r_scf, _, _ = run_pw(f"{name}_scf55", "scf", c_f, species, s_f, k_scf, upfs, pdir, mpi_cmd, env, mag_mode=mag_mode, timeout_s=800)
            entry = {"vcrelax_55ry": r_rel, "scf_55ry": r_scf}
            if do_fm:
                sp_fm = [re.sub(r"\d+$", "", s) for s in species]
                r_fm, _, _ = run_pw(f"{name}_scf55_fm", "scf", c_f, sp_fm, s_f, k_scf, upfs, pdir, mpi_cmd, env, mag_mode="fm", timeout_s=600)
                entry["scf_55ry_fm"] = r_fm
                entry["dE_perp_mev_per_bridge"] = round((r_fm["e_tot_ev"] - r_scf["e_tot_ev"]) * 1000.0, 2)
            out["ni_phases"][name] = entry
            _save()
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["ni_phases"][name] = {"error": str(e)}
            _save()

    # Exact priority order: targets & highest-stress competitors first!
    converge_ni(
        "LaSr2Ni2O5F2",
        ["La", "Sr", "Sr", "Ni1", "Ni2", "O", "F", "F", "O", "O", "O", "O"],
        (3, 3, 1), (6, 6, 2), "afm", timeout_rel=900, do_fm=True,
    )
    converge_ni(
        "LaNiO3_R3c_FM",
        ["La", "La", "Ni", "Ni", "O", "O", "O", "O", "O", "O"],
        (4, 4, 4), (5, 5, 5), "fm", timeout_rel=600,
    )
    converge_ni(
        "La2NiO3F2_Cccm_AFM",
        SEED_DATA["La2NiO3F2_Cccm_AFM"]["species"],
        (2, 2, 2), (3, 3, 3), "afm", timeout_rel=1000,
    )
    converge_ni(
        "BaNiF4_Cmc21_AFM",
        SEED_DATA["BaNiF4_Cmc21_AFM"]["species"],
        (2, 2, 2), (3, 3, 3), "afm", timeout_rel=800,
    )
    converge_ni(
        "SrNiF4_Cmc21_AFM",
        SEED_DATA["SrNiF4_Cmc21_AFM"]["species"],
        (2, 2, 2), (3, 3, 3), "afm", timeout_rel=800,
    )
    converge_ni(
        "La2NiO4_I4mmm_AFM",
        SEED_DATA["La2NiO4_I4mmm_AFM"]["species"],
        (2, 2, 1), (3, 3, 2), "afm", timeout_rel=750,
    )
    converge_ni(
        "La2BaNiO5_Immm_AFM",
        SEED_DATA["La2BaNiO5_Immm_AFM"]["species"],
        (2, 2, 1), (3, 3, 2), "afm", timeout_rel=850,
    )

    print("\nALL v3.1 55 Ry HULL CONVERGENCE RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def _extract_seeds() -> dict:
    v30_ba = json.loads((OUT_LOCAL / "v30_hull_ba_relaxed.json").read_text())["runs"]
    v30_sr = json.loads((OUT_LOCAL / "v30_sr_and_ccce_bands.json").read_text())
    v30_cln = json.loads((OUT_LOCAL / "v30_cleanup_finish.json").read_text())["runs"]

    # Reconstruct exact species lists matching the stored spos order in each v3.0 script!
    seeds = {
        "LaSr2Ni2O5F2": {
            "cell_ang": v30_sr["lasr2ni2o5f2"]["scf_55ry_AAFM"]["cell_ang"],
            "spos": v30_sr["lasr2ni2o5f2"]["scf_55ry_AAFM"]["spos"],
        },
        "LaNiO3_R3c_FM": {
            "cell_ang": v30_ba["LaNiO3_R3c_FM"]["scf_55ry"]["cell_ang"],
            "spos": v30_ba["LaNiO3_R3c_FM"]["scf_55ry"]["spos"],
        },
        "La2NiO3F2_Cccm_AFM": {
            "cell_ang": v30_ba["La2NiO3F2_Cccm_AFM"]["scf_55ry"]["cell_ang"],
            "spos": v30_ba["La2NiO3F2_Cccm_AFM"]["scf_55ry"]["spos"],
            "species": ["La"] * 4 + ["Ni1", "Ni2"] + ["O"] * 4 + ["F"] * 4 + ["O"] * 2,
        },
        "BaNiF4_Cmc21_AFM": {
            "cell_ang": v30_cln["BaNiF4_Cmc21_AFM"]["scf_55ry"]["cell_ang"],
            "spos": v30_cln["BaNiF4_Cmc21_AFM"]["scf_55ry"]["spos"],
            "species": ["Ba"] * 2 + ["Ni1", "Ni2"] + ["F"] * 8,
        },
        "SrNiF4_Cmc21_AFM": {
            "cell_ang": v30_sr["sr_competitors"]["SrNiF4_Cmc21_AFM"]["scf_55ry"]["cell_ang"],
            "spos": v30_sr["sr_competitors"]["SrNiF4_Cmc21_AFM"]["scf_55ry"]["spos"],
            "species": ["Sr"] * 2 + ["Ni1", "Ni2"] + ["F"] * 8,
        },
        "La2NiO4_I4mmm_AFM": {
            "cell_ang": v30_cln["La2NiO4_I4mmm_AFM"]["scf_55ry"]["cell_ang"],
            "spos": v30_cln["La2NiO4_I4mmm_AFM"]["scf_55ry"]["spos"],
            "species": ["Ni1", "La", "La", "O", "O", "O", "O", "Ni2", "La", "La", "O", "O", "O", "O"],
        },
    }
    a5, b5, c5 = 3.822, 5.915, 11.716
    c_lbn5 = np.array([[2.0 * a5, 0.0, 0.0], [0.0, b5, 0.0], [0.5 * a5, 0.5 * b5, 0.5 * c5]], float)
    inv_lbn5 = np.linalg.inv(c_lbn5)
    cart_lbn5 = []
    for k_ni, ox in enumerate([0.0, a5]):
        ni_tag = "Ni1" if k_ni == 0 else "Ni2"
        cart_lbn5 += [
            (ni_tag, [ox, 0.0, 0.0]),
            ("Ba", [ox + 0.5 * a5, 0.5 * b5, 0.0]),
            ("O",  [ox + 0.5 * a5, 0.0, 0.0]),
            ("La", [ox + 0.5 * a5, 0.0, 0.202 * c5]), ("La", [ox + 0.5 * a5, 0.0, -0.202 * c5]),
            ("O",  [ox, 0.241 * b5, 0.148 * c5]),     ("O",  [ox, -0.241 * b5, 0.148 * c5]),
            ("O",  [ox, 0.241 * b5, -0.148 * c5]),    ("O",  [ox, -0.241 * b5, -0.148 * c5]),
        ]
    seeds["La2BaNiO5_Immm_AFM"] = {
        "cell_ang": np.round(c_lbn5, 7).tolist(),
        "spos": np.round([(np.array(p) @ inv_lbn5) % 1.0 for _, p in cart_lbn5], 7).tolist(),
        "species": [s for s, _ in cart_lbn5],
    }
    # Sanity-check species counts match nat in every seed!
    for k, v in seeds.items():
        if "species" in v:
            assert len(v["species"]) == len(v["spos"]), f"Mismatch in {k}: {len(v['species'])} vs {len(v['spos'])}"
    return seeds


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    seeds = _extract_seeds()
    remote = OUT_LOCAL / "_run_v31_hull_55ry.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seeds)))

    sess = f"sc-v31-hull-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v3.1 Job 2 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v31_hull_55ry/v31_converged_hull_55ry.json", OUT_LOCAL / "v31_converged_hull_55ry.json")
                print("[OK] Downloaded v31_converged_hull_55ry.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v3.1 Job 2 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
