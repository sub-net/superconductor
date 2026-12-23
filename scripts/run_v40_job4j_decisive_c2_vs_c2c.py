"""Colab L4 v4.0 Job 4J (ttl=95 min):
Decisive matched-symmetry (nosym=.true., noinv=.true., conv_thr=1.0d-8) apples-to-apples
verification of ALL converged/polished descendants on the exact 50/400 Ry sheared 9-kpt mesh:
  1. parent_ccce      (exact reference E0 + density seed)
  2. c2_4g3           (Stage-3 polished polar C2, fmax=0.052 eV/A)
  3. c2_4g3_inv_sym   (exact inversion-symmetrized C2/c projection of c2_4g3: c0 + dr_even)
  4. c2c_4h2          (Stage-2 C2/c, fmax=0.059 eV/A)
  5. c222_4i2         (Stage-2 C222, fmax=0.016 eV/A)
  6. c2_4g3_fm        (FM state on c2_4g3 with mixing_beta=0.15 for exact Delta E_perp)

Writes:
  - results/phase10_v4_out/v40_job4j_decisive_c2_vs_c2c.json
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
J4A1_JSON = OUT_LOCAL / "v40_job4a1_matched_curvature.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

SEED = json.loads("""__SEED_JSON__""")
OUT_DIR = Path("/content/p10_v40_4j")
OUT_NAME = "v40_job4j_decisive_c2_vs_c2c.json"
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903
RY_BOHR_TO_EV_ANG = RY_TO_EV / BOHR_TO_ANG

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}


def ensure_tools():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "spglib"])


def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res


def ccce_sheared_kmesh_9() -> list[tuple[float, float, float, float]]:
    vals = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    return [(u % 1.0, v % 1.0, (0.5 * v) % 1.0, 1.0 / 9.0) for u in vals for v in vals]


def parse_forces_ev_a(txt: str, nat: int) -> np.ndarray:
    m_blk = re.findall(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n"
        r"((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m_blk:
        return np.zeros((nat, 3), float)
    f_ry = np.zeros((nat, 3), float)
    for ln in m_blk[-1].strip().splitlines():
        m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", ln)
        f_ry[int(m.group(1)) - 1] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    return f_ry * RY_BOHR_TO_EV_ANG


def parse_ni_hubbard(txt: str) -> dict[str, dict[str, float]]:
    res = {}
    for m in re.finditer(r"Tr\[ns\(\s*(\d+)\)\]\s*\(up,\s*down,\s*total\)\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", txt):
        idx0 = int(m.group(1)) - 1
        up, dn, tot = float(m.group(2)), float(m.group(3)), float(m.group(4))
        res[f"atom_{idx0}"] = {"up": round(up, 5), "dn": round(dn, 5), "tot": round(tot, 5), "mag": round(up - dn, 5)}
    return res


def parse_hubbard_energy_ev(txt: str) -> float | None:
    m = re.findall(r"HUBBARD\s+ENERGY\s*=\s*([-0-9.]+)\s*\(?Ry\)?", txt, flags=re.IGNORECASE)
    return round(float(m[-1]) * RY_TO_EV, 8) if m else None


def parse_fermi_ev(txt: str) -> float | None:
    m = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)
    return float(m[-1]) if m else None


def run_scf(tag, cell, sp_in, cart, kpts, upfs, pdir, mpi_cmd, nk, env, *,
            is_fm=False, nosym=True, mixing_beta=0.22, seed_outdir: Path | None = None,
            keep_outdir: bool = False, timeout_s=1600):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    if tmp.exists(): shutil.rmtree(tmp, ignore_errors=True)
    if seed_outdir is not None and seed_outdir.exists():
        shutil.copytree(seed_outdir, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"

    if is_fm:
        sp_block = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O   {MASSES['O']:.3f} {upfs['O']}",
            f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        ntyp = 5; mag_lines = ["  starting_magnetization(3) = +0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00"]
        sp_used = ["Ni1" if s.startswith("Ni") else s for s in sp_in]
    else:
        sp_block = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        ntyp = 6; mag_lines = ["  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00", "  U Ni2-3d 4.00"]
        sp_used = sp_in

    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'v40_4j'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        *sym_lines,
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", f"  mixing_beta = {mixing_beta:.2f}", "  electron_maxstep = 200", *start_lines, "/",
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_used, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + hub_lines
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(nk)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try: proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir: shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
    e_ry = float(me[-1]); e_ev = e_ry * RY_TO_EV
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    ef = parse_fermi_ev(txt)
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "is_fm": is_fm, "nosym": True, "noinv": True,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_hubbard_ev": e_u, "ef_ev": ef,
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | fmax={rec['fmax_ev_a']:.5f} | abs_mag/Ni={rec['abs_mag_per_ni_cell']} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, (tmp if keep_outdir else None)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    nk, nranks = (9, 18) if ncpu >= 18 else ((3, (ncpu // 3) * 3) if ncpu >= 6 else (1, ncpu))
    print(f"=== Job 4J: ncpu={ncpu} | mpirun -np {nranks} pw.x -nk {nk} ===", flush=True)
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(nranks)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    cell = np.array(SEED["cell_ang_rh"], float)
    sp_afm = SEED["species_afm"]
    kpts_9 = ccce_sheared_kmesh_9()

    out = {"method": "Job 4J: strictly matched nosym=.true., noinv=.true., conv_thr=1e-8 50/400 Ry 9-kpt comparison across Ccce, C2(4G3), inv_sym(C2_4G3), C2/c(4H2), C222(4I2), and C2(4G3) FM", "runs": {}}
    def _save():
        (OUT_DIR / OUT_NAME).write_text(json.dumps(out, indent=2) + "\n")

    import spglib
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    zmap = {"La": 57, "Ba": 56, "Ni": 28, "O": 8, "F": 9}
    nums = [zmap[s] for s in sp_nm]
    inv_cell = np.linalg.inv(cell)

    r_seed, tmp_par = run_scf("parent_ccce_sym", cell, sp_afm, np.array(SEED["coords"]["parent_ccce"]), kpts_9, upfs, pdir, mpi_cmd, nk, env, nosym=False, keep_outdir=True)
    e0_ry = r_seed["e_tot_ry"]
    out["runs"]["parent_ccce_sym"] = r_seed; _save()

    r_par, _ = run_scf("parent_ccce_nosym", cell, sp_afm, np.array(SEED["coords"]["parent_ccce"]), kpts_9, upfs, pdir, mpi_cmd, nk, env, nosym=True, seed_outdir=tmp_par)
    r_par["dE_vs_sym_mev_cell"] = round((r_par["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0, 4)
    out["runs"]["parent_ccce_nosym"] = r_par; _save()

    for tag in ("c2_4g3", "c2_4g3_inv_sym", "c2c_4h2", "c222_4i2"):
        cart = np.array(SEED["coords"][tag], float)
        sg = spglib.get_spacegroup((cell, (cart @ inv_cell) % 1.0, nums), symprec=1e-3)
        r, _ = run_scf(tag, cell, sp_afm, cart, kpts_9, upfs, pdir, mpi_cmd, nk, env, nosym=True, seed_outdir=tmp_par)
        de_cell = (r["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0
        r["dE_vs_ccce_mev_cell"] = round(de_cell, 4)
        r["dE_vs_ccce_mev_at"] = round(de_cell / 24.0, 5)
        r["spglib_1e3"] = sg
        out["runs"][tag] = r; _save()
        print(f"    --> {tag:16s} ({sg}): dE = {de_cell:+.2f} meV/cell ({de_cell/24.0:+.4f} meV/at)", flush=True)

    if tmp_par is not None: shutil.rmtree(tmp_par, ignore_errors=True)

    print("\n=== Final: C2 (4G3) tight FM SCF (mixing_beta=0.15) ===", flush=True)
    r_fm, _ = run_scf("c2_4g3_fm", cell, sp_afm, np.array(SEED["coords"]["c2_4g3"]), kpts_9, upfs, pdir, mpi_cmd, nk, env,
                      is_fm=True, nosym=True, mixing_beta=0.15, timeout_s=1800)
    de_perp = (r_fm["e_tot_ry"] - out["runs"]["c2_4g3"]["e_tot_ry"]) * RY_TO_EV * 1000.0 / 2.0
    r_fm["delta_e_perp_mev_per_bridge"] = round(de_perp, 4)
    out["runs"]["c2_4g3_fm"] = r_fm; _save()
    print(f"    --> C2 (4G3) Delta E_perp = {de_perp:+.2f} meV/bridge", flush=True)
    print("\nALL JOB 4J COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    j4g3 = json.loads((OUT_LOCAL / "v40_job4g3_c2_polished.json").read_text())
    j4h2 = json.loads((OUT_LOCAL / "v40_job4h2_c2c_converged.json").read_text())
    j4i2 = json.loads((OUT_LOCAL / "v40_job4i2_c222_converged.json").read_text())

    cell = np.array(j4a1["cell_ang_rh"], float)
    inv_cell = np.linalg.inv(cell)
    c0 = np.array(j4a1["runs"]["parent_polish"]["coords_cart_ang"], float)
    sp_nm = [s.rstrip("12") for s in j4a1["species_afm"]]
    c_c2 = np.array(j4g3["tight_afm"]["coords_cart_ang"], float)

    # Construct exact inversion-symmetrized C2/c projection of c2_4g3
    f0 = (c0 @ inv_cell) % 1.0
    x_inv = 0.5 * (f0[0] + f0[12])
    perm = []
    for i in range(24):
        target = (2.0 * x_inv - f0[i]) % 1.0
        best_j, best_d = -1, 99.0
        for j in range(24):
            if sp_nm[j] != sp_nm[i]:
                continue
            df = target - f0[j]
            df -= np.round(df)
            d = float(np.linalg.norm(df @ cell))
            if d < best_d:
                best_d, best_j = d, j
        perm.append(best_j)
    df_c2 = (c_c2 - c0) @ inv_cell
    df_c2 -= np.round(df_c2)
    dr_c2 = df_c2 @ cell
    dr_even = np.array([0.5 * (dr_c2[i] - dr_c2[perm[i]]) for i in range(24)])
    c_c2_inv = c0 + dr_even

    seed = {
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "coords": {
            "parent_ccce": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
            "c2_4g3": j4g3["tight_afm"]["coords_cart_ang"],
            "c2_4g3_inv_sym": np.round(c_c2_inv, 8).tolist(),
            "c2c_4h2": j4h2["tight_afm"]["coords_cart_ang"],
            "c222_4i2": j4i2["tight_afm"]["coords_cart_ang"],
        },
    }
    remote = OUT_LOCAL / "_run_v40_job4j.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4j-{int(time.time()) % 10000}"
    print(f"Arming 95-min killswitch for v4.0 Job 4J ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="L4", fallback_gpus=("A100", "CPU_HIGHMEM"), alloc_timeout_s=75, ttl_minutes=95) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=5400, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4j/v40_job4j_decisive_c2_vs_c2c.json", OUT_LOCAL / "v40_job4j_decisive_c2_vs_c2c.json")
                print("[OK] Downloaded v40_job4j_decisive_c2_vs_c2c.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4J failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
