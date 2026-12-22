"""Colab CPU_HIGHMEM v4.0 Job 3 (~0.12 CU, 115-min OS killswitch):
Completes the 55 Ry PAW PBE+U (U_Ni=4.0 eV, ortho-atomic) convex hull by:
  1. Finishing BFGS convergence on all 6 walltime-stopped v3.1 Ni phases
     (LaSr2Ni2O5F2, LaNiO3_R3c_FM, BaNiF4_Cmc21_AFM, SrNiF4_Cmc21_AFM,
      La2NiO4_I4mmm_AFM, La2NiO3F2_Cccm_AFM) starting from their low-stress v3.1 coords!
  2. Direct 55 Ry A-AFM ionic relax + SCF of Ccce LaBa2Ni2O5F2 directly on the hull
     (eliminating the 50 Ry -1.09 meV/at offset estimate!).
  3. Adding the missing oxide competitors cited in v3.1:
     - Ba2NiO3 (Immm 1D-chain AFM, 12-at supercell)
     - Sr2NiO3 (Immm 1D-chain AFM, 12-at supercell)
     - La4Ni3O10 (I4/mmm 17-at primitive trilayer, A-AFM)

Writes:
  - results/phase10_v4_out/v40_hull_complete_55ry.json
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

OUT_DIR = Path("/content/p10_v40_hull")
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
    cell = np.asarray(cell, float); spos = np.asarray(spos, float)
    dmin = 99.0; n = len(spos)
    for i in range(n):
        for j in range(i + 1, n):
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if d < dmin: dmin = d
    return round(dmin, 4)


def parse_final_cell_and_pos(txt: str, nat: int, fallback_cell, fallback_spos):
    cblocks = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = np.array([list(map(float, ln.split()[:3])) for ln in cblocks[-1].strip().splitlines()], float) if cblocks else fallback_cell
    spos = (np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) % 1.0) if pblocks else fallback_spos
    return cell, spos


def run_pw(tag, calc, cell, species, spos, kgrid, upfs, pdir, mpi_cmd, env, mag_mode="afm", timeout_s=900, npool=2):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"; tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"

    uniq_sp = []
    for s in species:
        if s not in uniq_sp: uniq_sp.append(s)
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
        ctrl_extra = ["  forc_conv_thr = 8.0d-4", "  etot_conv_thr = 1.0d-4", "  nstep = 60"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.8", "/"]
    elif calc == "relax":
        ctrl_extra = ["  forc_conv_thr = 8.0d-4", "  etot_conv_thr = 1.0d-4", "  nstep = 40"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/"]

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .true.", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq_sp)}",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        *sys_extra, "/",
        "&ELECTRONS", f"  conv_thr = {'1.0d-7' if calc == 'scf' else '1.0d-6'}",
        "  mixing_beta = 0.25", "  electron_maxstep = 160", "/",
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
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"  [WARN {tag}] timeout at {timeout_s}s; taking latest step", flush=True)
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    mf = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    mp = re.findall(r"P=\s*([-0-9.]+)", txt)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    cell_f, spos_f = parse_final_cell_and_pos(txt, len(species), np.asarray(cell, float), np.asarray(spos, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s); counts[b] = counts.get(b, 0) + 1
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
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc in ("vc-relax", "relax") else None,
        "cell_ang": np.round(cell_f, 7).tolist(), "spos": np.round(spos_f, 7).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:28s}] E/at={rec['e_ev_per_atom']:.6f} | P={rec['pressure_kbar']} kbar | F={rec['total_force_ev_a']} | bfgs={rec['bfgs_converged']} ({dt}s)", flush=True)
    return rec, cell_f, spos_f


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    out = {"method": "v4.0 completed 55 Ry PAW PBE+U (U_Ni=4.0 eV, ortho-atomic) BFGS hull phases + direct 55 Ry Ccce + new oxide competitors (Ba2NiO3, Sr2NiO3, La4Ni3O10)", "phases": {}}
    def _save():
        (OUT_DIR / "v40_hull_complete_55ry.json").write_text(json.dumps(out, indent=2) + "\n")

    # Priority order: new missing oxides + direct 55 Ry Ccce + finish BFGS on walltime-stopped v3.1 Ni phases!
    jobs = [
        ("Ba2NiO3_Immm_AFM",     "vc-relax", (3, 4, 2), (4, 6, 2), "afm", 450),
        ("Sr2NiO3_Immm_AFM",     "vc-relax", (3, 4, 2), (4, 6, 2), "afm", 450),
        ("La4Ni3O10_I4mmm_AFM",  "vc-relax", (4, 4, 1), (6, 6, 2), "afm", 900),
        ("LaBa2Ni2O5F2_Ccce_55", "relax",    (3, 3, 1), (4, 4, 2), "afm", 700),
        ("LaSr2Ni2O5F2_v4",      "vc-relax", (4, 4, 1), (6, 6, 2), "afm", 450),
        ("LaNiO3_R3c_FM_v4",     "vc-relax", (4, 4, 4), (6, 6, 6), "fm",  450),
        ("BaNiF4_Cmc21_AFM_v4",  "vc-relax", (2, 2, 2), (3, 3, 3), "afm", 550),
        ("SrNiF4_Cmc21_AFM_v4",  "vc-relax", (2, 2, 2), (3, 3, 3), "afm", 550),
        ("La2NiO4_Fmmm_AFM_v4",  "vc-relax", (2, 2, 1), (3, 3, 2), "afm", 650),
        ("La2NiO3F2_Cccm_AFM_v4","vc-relax", (2, 2, 2), (3, 3, 3), "afm", 950),
    ]
    for name, calc, k_rel, k_scf, mag_mode, t_rel in jobs:
        sd = SEED_DATA[name]
        print(f"\n=== {name} (nat={len(sd['species'])}, calc={calc}) ===", flush=True)
        try:
            r_rel, c_f, s_f = run_pw(f"{name}_rel", calc, sd["cell_ang"], sd["species"], sd["spos"], k_rel, upfs, pdir, mpi_cmd, env, mag_mode=mag_mode, timeout_s=t_rel)
            r_scf, _, _ = run_pw(f"{name}_scf", "scf", c_f, sd["species"], s_f, k_scf, upfs, pdir, mpi_cmd, env, mag_mode=mag_mode, timeout_s=600)
            out["phases"][name] = {"relax_55ry": r_rel, "scf_55ry": r_scf}
            _save()
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["phases"][name] = {"error": str(e)}
            _save()

    print("\nALL v4.0 JOB 3 (COMPLETE 55 Ry HULL) FINISHED!", flush=True)


if __name__ == "__main__":
    main()
'''


def _build_seeds() -> dict:
    v31 = json.loads((OUT_LOCAL / "v31_converged_hull_55ry.json").read_text())["ni_phases"]
    cc = json.loads((OUT_LOCAL / "v31_ccce_relaxed_bands.json").read_text())
    sc_cell = np.array(cc["cell_ang"], float)
    inv_sc = np.linalg.inv(sc_cell)
    cart_cc = np.array(cc["ccce_relaxed_afm"]["coords_cart_ang"], float)
    spos_cc = ((cart_cc @ inv_sc) % 1.0).tolist()
    sp_cc = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2

    def _immm_a2nio3(a: float, b: float, c: float) -> dict:
        # Immm (No. 71) Sr2CuO3-type 1D corner-sharing NiO4 chains along a; 2x1x1 AFM supercell (12 atoms = 2 f.u.)
        # Primitive Immm vectors with doubled a: [2a, 0, 0], [0, b, 0], [0.5a, 0.5b, 0.5c]
        cell = np.array([[2.0 * a, 0.0, 0.0], [0.0, b, 0.0], [0.5 * a, 0.5 * b, 0.5 * c]], float)
        inv_c = np.linalg.inv(cell)
        # In conventional Immm: Ni at (0,0,0), O1 (chain-bridge along a) at (0.5,0,0),
        # O2 (apical along c) at (0,0,+-0.160), A at (0,0,+-0.352)
        sp, cart = [], []
        for idx, ox in enumerate([0.0, a]):
            ni = "Ni1" if idx == 0 else "Ni2"
            for el, p in [
                (ni, [ox, 0.0, 0.0]),
                ("O", [ox + 0.5 * a, 0.0, 0.0]),
                ("O", [ox, 0.0, +0.160 * c]),
                ("O", [ox, 0.0, -0.160 * c]),
                ("A", [ox, 0.0, +0.352 * c]),
                ("A", [ox, 0.0, -0.352 * c]),
            ]:
                sp.append(el); cart.append(p)
        spos = [((np.array(p) @ inv_c) % 1.0).tolist() for p in cart]
        return {"cell_ang": np.round(cell, 7).tolist(), "spos": np.round(spos, 7).tolist(), "species": sp}

    ba2 = _immm_a2nio3(3.78, 4.19, 11.40)
    ba2["species"] = ["Ba" if s == "A" else s for s in ba2["species"]]
    sr2 = _immm_a2nio3(3.60, 3.94, 11.10)
    sr2["species"] = ["Sr" if s == "A" else s for s in sr2["species"]]

    # I4/mmm La4Ni3O10 (17-at primitive BCT cell): a=3.84, c=28.0 A, trilayer AFM [Ni1(outer+), Ni2(center), Ni1(outer-)]
    a3, c3 = 3.84, 28.00
    cell3 = np.array([[a3, 0.0, 0.0], [0.0, a3, 0.0], [0.5 * a3, 0.5 * a3, 0.5 * c3]], float)
    inv3 = np.linalg.inv(cell3)
    cart3_spec = [
        ("Ni2", [0.0, 0.0, 0.0]),
        ("Ni1", [0.0, 0.0, +0.138 * c3]), ("Ni1", [0.0, 0.0, -0.138 * c3]),
        ("O", [0.5 * a3, 0.0, 0.0]), ("O", [0.0, 0.5 * a3, 0.0]),
        ("O", [0.5 * a3, 0.0, +0.138 * c3]), ("O", [0.0, 0.5 * a3, +0.138 * c3]),
        ("O", [0.5 * a3, 0.0, -0.138 * c3]), ("O", [0.0, 0.5 * a3, -0.138 * c3]),
        ("O", [0.0, 0.0, +0.069 * c3]), ("O", [0.0, 0.0, -0.069 * c3]),
        ("O", [0.0, 0.0, +0.214 * c3]), ("O", [0.0, 0.0, -0.214 * c3]),
        ("La", [0.5 * a3, 0.5 * a3, +0.069 * c3]), ("La", [0.5 * a3, 0.5 * a3, -0.069 * c3]),
        ("La", [0.5 * a3, 0.5 * a3, +0.200 * c3]), ("La", [0.5 * a3, 0.5 * a3, -0.200 * c3]),
    ]
    la4 = {
        "cell_ang": np.round(cell3, 7).tolist(),
        "spos": np.round([((np.array(p) @ inv3) % 1.0) for _, p in cart3_spec], 7).tolist(),
        "species": [s for s, _ in cart3_spec],
    }

    def _from_v31(key: str, species: list[str]) -> dict:
        rec = v31[key]["scf_55ry"]
        return {"cell_ang": rec["cell_ang"], "spos": rec["spos"], "species": species}

    return {
        "Ba2NiO3_Immm_AFM": ba2,
        "Sr2NiO3_Immm_AFM": sr2,
        "La4Ni3O10_I4mmm_AFM": la4,
        "LaBa2Ni2O5F2_Ccce_55": {"cell_ang": np.round(sc_cell, 7).tolist(), "spos": np.round(spos_cc, 7).tolist(), "species": sp_cc},
        "LaSr2Ni2O5F2_v4": _from_v31("LaSr2Ni2O5F2", ["La", "Sr", "Sr", "Ni1", "Ni2", "O", "F", "F", "O", "O", "O", "O"]),
        "LaNiO3_R3c_FM_v4": _from_v31("LaNiO3_R3c_FM", ["La", "La", "Ni1", "Ni1", "O", "O", "O", "O", "O", "O"]),
        "BaNiF4_Cmc21_AFM_v4": _from_v31("BaNiF4_Cmc21_AFM", ["Ba"] * 2 + ["Ni1", "Ni2"] + ["F"] * 8),
        "SrNiF4_Cmc21_AFM_v4": _from_v31("SrNiF4_Cmc21_AFM", ["Sr"] * 2 + ["Ni1", "Ni2"] + ["F"] * 8),
        "La2NiO4_Fmmm_AFM_v4": _from_v31("La2NiO4_I4mmm_AFM", ["Ni1", "La", "La", "O", "O", "O", "O", "Ni2", "La", "La", "O", "O", "O", "O"]),
        "La2NiO3F2_Cccm_AFM_v4": _from_v31("La2NiO3F2_Cccm_AFM", ["La"] * 4 + ["Ni1", "Ni2"] + ["O"] * 4 + ["F"] * 4 + ["O"] * 2),
    }


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    seeds = _build_seeds()
    remote = OUT_LOCAL / "_run_v40_hull_complete.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seeds)))

    sess = f"sc-v40-hull-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 3 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_hull/v40_hull_complete_55ry.json", OUT_LOCAL / "v40_hull_complete_55ry.json")
                print("[OK] Downloaded v40_hull_complete_55ry.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 3 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
