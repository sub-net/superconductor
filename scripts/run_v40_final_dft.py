"""Colab CPU_HIGHMEM v4.0 Job 3b (~0.10 CU, 110-min OS killswitch):
Finishes the remaining high-value v4.0 DFT entries cleanly with mixing_beta=0.25:
  1. Direct 55 Ry A-AFM 4x4x2 SCF of BFGS-relaxed 24-atom Ccce LaBa2Ni2O5F2 (puts Ccce directly on the 55 Ry hull!)
  2. Converged 55 Ry La4Ni3O10 (I4/mmm AFM, resuming from Job 3 cell) + experimental-c Ba2NiO3 (c=13.45 A) and Sr2NiO3 (c=12.70 A)
  3. 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM at 40/400 Ry, 2x2x1, mixing_beta=0.25!

Writes:
  - results/phase10_v4_out/v40_final_dft.json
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
CCCE_JSON = OUT_LOCAL / "v31_ccce_relaxed_bands.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_final_dft")
SEED = json.loads("""__SEED_JSON__""")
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


def parse_final_cell_and_pos(txt: str, nat: int, fallback_cell, fallback_spos):
    cblocks = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = np.array([list(map(float, ln.split()[:3])) for ln in cblocks[-1].strip().splitlines()], float) if cblocks else fallback_cell
    spos = (np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) % 1.0) if pblocks else fallback_spos
    return cell, spos


def run_pw(tag, calc, cell, species, coords, kgrid, upfs, pdir, mpi_cmd, env, *,
           coord_mode="crystal", ecutwfc=55.0, ecutrho=440.0, npool=2, timeout_s=1500, tstress=True):
    t0 = time.time()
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
            mval = +0.55 if s == "Ni1" else -0.55
            mag_lines.append(f"  starting_magnetization({idx}) = {mval:+.2f}")
    ctrl_extra, ions_cell = [], []
    if calc == "vc-relax":
        ctrl_extra = ["  forc_conv_thr = 8.0d-4", "  etot_conv_thr = 1.0d-4", "  nstep = 40"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.8", "/"]
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", f"  tstress = {'.true.' if tstress else '.false.'}", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq)}",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutrho:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", f"  conv_thr = {'1.0d-7' if calc == 'scf' else '1.0d-6'}",
        "  mixing_beta = 0.25", "  electron_maxstep = 160", "/",
        *ions_cell, "ATOMIC_SPECIES", *sp_lines, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + [f"ATOMIC_POSITIONS {coord_mode}"] + [
        f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, coords)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0", "HUBBARD (ortho-atomic)", *hub_lines]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                st = len(re.findall(r"!\s+total energy\s+=", txt_))
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | steps={st} iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"  [WARN {tag}] timeout at {timeout_s}s", flush=True)
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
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
    cell_f, spos_f = parse_final_cell_and_pos(txt, len(species), np.asarray(cell, float), np.asarray(coords, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s); counts[b] = counts.get(b, 0) + 1
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "nat": len(species), "counts": counts,
        "ecutwfc_ry": ecutwfc, "ecutrho_ry": ecutrho, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / n_ni, 4) if (ma and n_ni) else 0.0,
        "tot_mag_bohr": round(float(mt[-1]), 4) if mt else 0.0,
        "total_force_ev_a": round(float(mf[-1]) * RY_TO_EV / 0.529177, 5) if mf else None,
        "pressure_kbar": round(float(mp[-1]), 2) if mp else None,
        "vol_a3": round(abs(float(np.linalg.det(cell_f))), 3),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "vc-relax" else None,
        "cell_ang": np.round(cell_f, 7).tolist(), "spos": np.round(spos_f, 7).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:24s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} | P={rec['pressure_kbar']} | F={rec['total_force_ev_a']} | bfgs={rec['bfgs_converged']} ({dt}s)", flush=True)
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

    out = {"method": "v4.0 final DFT: direct 55 Ry Ccce SCF, 55 Ry La4Ni3O10/Ba2NiO3/Sr2NiO3 hull competitors, and 48-at 40/400 Ry Double-Stripe SDW vs A-AFM", "results": {}}
    def _save():
        (OUT_DIR / "v40_final_dft.json").write_text(json.dumps(out, indent=2) + "\n")

    # 1. FIRST: 55 Ry hull competitors Ba2NiO3, Sr2NiO3 (corrected c), La4Ni3O10
    for name, k_rel, k_scf, t_rel in [
        ("Ba2NiO3_Immm_AFM",    (3, 3, 2), (4, 4, 2), 650),
        ("Sr2NiO3_Immm_AFM",    (3, 3, 2), (4, 4, 2), 650),
        ("La4Ni3O10_I4mmm_AFM", (4, 4, 1), (6, 6, 2), 700),
    ]:
        print(f"\n=== 1. 55 Ry hull competitor: {name} ===", flush=True)
        sd = SEED[name]
        try:
            r_rel, c_f, s_f = run_pw(f"{name}_vc", "vc-relax", sd["cell_ang"], sd["species"], sd["spos"], k_rel,
                                     upfs, pdir, mpi_cmd, env, ecutwfc=55.0, ecutrho=440.0, npool=2, timeout_s=t_rel)
            r_scf, _, _ = run_pw(f"{name}_scf", "scf", c_f, sd["species"], s_f, k_scf,
                                 upfs, pdir, mpi_cmd, env, ecutwfc=55.0, ecutrho=440.0, npool=2, timeout_s=900)
            out["results"][name] = {"vcrelax_55ry": r_rel, "scf_55ry": r_scf}
            _save()
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["results"][name] = {"error": str(e)}
            _save()

    # 2. Direct 55 Ry 3x3x2 A-AFM SCF of BFGS-relaxed 24-at Ccce LaBa2Ni2O5F2 (and matched 3x3x2 I4/mmm ref!)
    print("\n=== 2. Direct 55 Ry 3x3x2 SCF of Ccce LaBa2Ni2O5F2 ===", flush=True)
    cc = SEED["ccce_24"]
    try:
        r_cc, _, _ = run_pw("LaBa2Ni2O5F2_Ccce_55", "scf", cc["cell_ang"], cc["species"], cc["cart"], (3, 3, 2),
                            upfs, pdir, mpi_cmd, env, coord_mode="angstrom", ecutwfc=55.0, ecutrho=440.0, npool=2, timeout_s=1600)
        out["results"]["LaBa2Ni2O5F2_Ccce_55ry"] = r_cc
        _save()
    except Exception as e:
        print(f"  [ERROR Ccce_55] {e}", flush=True)
        out["results"]["LaBa2Ni2O5F2_Ccce_55ry"] = {"error": str(e)}
        _save()

    # 3. 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM (40/400 Ry, 2x2x1, mixing_beta=0.25)
    print("\n=== 3. 48-atom 2x1x1 Ccce Double-Stripe SDW vs matched A-AFM (40/400 Ry, 2x2x1) ===", flush=True)
    try:
        sc_cell = np.array(cc["cell_ang"], float); cart24 = np.array(cc["cart"], float)
        cell48 = np.array([2.0 * sc_cell[0], sc_cell[1], sc_cell[2]], float)
        cart48 = np.vstack([cart24, cart24 + sc_cell[0]])
        sp48_a = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 4
        sp48_d = (["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2
                  + ["La", "O", "Ba", "Ba", "Ni2", "Ni1", "F", "F", "O", "O", "O", "O"] * 2)
        r48a, _, _ = run_pw("ccce48_aafm", "scf", cell48, sp48_a, cart48, (2, 2, 1),
                            upfs, pdir, mpi_cmd, env, coord_mode="angstrom", ecutwfc=40.0, ecutrho=400.0, npool=2, timeout_s=1500, tstress=False)
        r48d, _, _ = run_pw("ccce48_dssdw", "scf", cell48, sp48_d, cart48, (2, 2, 1),
                            upfs, pdir, mpi_cmd, env, coord_mode="angstrom", ecutwfc=40.0, ecutrho=400.0, npool=2, timeout_s=1500, tstress=False)
        out["results"]["sdw_48_40ry"] = {
            "A_AFM_48": r48a, "DS_SDW_48": r48d,
            "dE_DS_minus_AAFM_mev_at": round((r48d["e_ev_per_atom"] - r48a["e_ev_per_atom"]) * 1000.0, 4),
            "dE_DS_minus_AAFM_mev_per_ni": round((r48d["e_tot_ev"] - r48a["e_tot_ev"]) * 1000.0 / 8.0, 3),
        }
        print("  SDW 48-at result:", json.dumps(out["results"]["sdw_48_40ry"], indent=2), flush=True)
        _save()
    except Exception as e:
        print(f"  [ERROR sdw_48] {e}", flush=True)
        out["results"]["sdw_48_40ry"] = {"error": str(e)}
        _save()
    print("\nALL JOB 3b COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def _build_seed() -> dict:
    cc = json.loads(CCCE_JSON.read_text())
    sp_cc = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2

    def _immm_a2nio3(a: float, b: float, c: float, el_a: str) -> dict:
        cell = np.array([[2.0 * a, 0.0, 0.0], [0.0, b, 0.0], [0.5 * a, 0.5 * b, 0.5 * c]], float)
        inv_c = np.linalg.inv(cell)
        sp, cart = [], []
        for idx, ox in enumerate([0.0, a]):
            ni = "Ni1" if idx == 0 else "Ni2"
            for el, p in [
                (ni, [ox, 0.0, 0.0]),
                ("O", [ox + 0.5 * a, 0.0, 0.0]),
                ("O", [ox, 0.0, +0.155 * c]),
                ("O", [ox, 0.0, -0.155 * c]),
                (el_a, [ox, 0.0, +0.352 * c]),
                (el_a, [ox, 0.0, -0.352 * c]),
            ]:
                sp.append(el); cart.append(p)
        return {"cell_ang": np.round(cell, 7).tolist(), "spos": np.round([(np.array(p) @ inv_c) % 1.0 for p in cart], 7).tolist(), "species": sp}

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
    return {
        "ccce_24": {"cell_ang": cc["cell_ang"], "cart": cc["ccce_relaxed_afm"]["coords_cart_ang"], "species": sp_cc},
        "Ba2NiO3_Immm_AFM": _immm_a2nio3(3.93, 4.18, 13.45, "Ba"),
        "Sr2NiO3_Immm_AFM": _immm_a2nio3(3.85, 3.55, 12.70, "Sr"),
        "La4Ni3O10_I4mmm_AFM": {
            "cell_ang": np.round(cell3, 7).tolist(),
            "spos": np.round([(np.array(p) @ inv3) % 1.0 for _, p in cart3_spec], 7).tolist(),
            "species": [s for s, _ in cart3_spec],
        },
    }


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    seed = _build_seed()
    remote = OUT_LOCAL / "_run_v40_final_dft.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-fin-{int(time.time()) % 10000}"
    print(f"Arming 110-min killswitch for v4.0 Job 3b ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=110) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_final_dft/v40_final_dft.json", OUT_LOCAL / "v40_final_dft.json")
                print("[OK] Downloaded v40_final_dft.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 3b failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
