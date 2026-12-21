"""Colab CPU_HIGHMEM v3.0 Job 7a (~0.08 CU, 90-min OS killswitch):
Exact 72-mode non-magnetic PAW PBE (40 Ry, 2x2x1 k-mesh, conv_thr=1e-8) phonopy dynamical
matrix of 24-atom I4/mmm LaBa2Ni2O5F2 (sqrt2 x sqrt2 x 1 = exact Gamma + M_tet!),
with self-asserting QE Total-force parser (fixes the core-correction tail bug).

Writes:
  - results/phase10_v4_out/v30_phon_i4mmm_gm.json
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
import json, math, os, re, resource, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v30_ph_i4")
VC_DATA = json.loads("""__VC_JSON__""")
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

def ensure_qe_and_phonopy():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)
    try:
        import phonopy  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "phonopy"])

def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def parse_total_forces_ev_a(txt: str, nat: int) -> np.ndarray:
    m_blk = re.findall(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n"
        r"((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m_blk:
        raise RuntimeError("Could not locate 'Forces acting on atoms' block in pw.x output!")
    lines = m_blk[-1].strip().splitlines()
    f_ry = np.zeros((nat, 3), float)
    for ln in lines:
        m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", ln)
        assert m, f"Bad force line: {ln}"
        f_ry[int(m.group(1)) - 1] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    # Self-assert against QE's printed Total force (Ry/au)!
    m_tf = re.findall(r"Total force\s*=\s*([0-9.]+)", txt)
    if m_tf:
        tf_qe = float(m_tf[-1])
        tf_parsed = float(np.linalg.norm(f_ry))
        assert abs(tf_parsed - tf_qe) < 1e-3, f"Force block mismatch! parsed={tf_parsed:.6f} vs QE={tf_qe:.6f}"
    return f_ry * RY_BOHR_TO_EV_ANG

def run_nm_force(tag, cell, symbols, spos, upfs, pdir, mpi_cmd, env, kgrid=(2, 2, 1), ecutwfc=40.0):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"; tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    sp_block = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
    inp.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(symbols)}", "  ntyp = 5",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutwfc*8.0:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.35", "  electron_maxstep = 100", "/",
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(symbols, spos)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0"]) + "\n")
    with open(outp, "w") as fo:
        proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-npool", "2", "-in", str(inp)], stdout=fo, stderr=subprocess.STDOUT, env=env)
        proc.wait(timeout=600)
    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    f = parse_total_forces_ev_a(txt, len(symbols))
    dt = round(time.time() - t0, 1)
    print(f"  [OK {tag}] E/at={float(me[-1])*RY_TO_EV/len(symbols):.6f} | max|F|={np.max(np.abs(f)):.5f} eV/A ({dt}s)", flush=True)
    return float(me[-1]) * RY_TO_EV, f, dt

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe_and_phonopy()
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    a = float(VC_DATA["a_a"]); c = float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_m = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], float)
    inv_m = np.linalg.inv(sc_m)

    syms, roles, coords = [], [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
        for el, rl, x, y, z in [
            ("La", "La",   0.5*a, 0.5*a, 0.0), ("O", "O_ap", 0.0, 0.0, 0.0),
            ("Ba", "Ba",   0.5*a, 0.5*a, +z_ba*c), ("Ba", "Ba", 0.5*a, 0.5*a, -z_ba*c),
            ("Ni", "Ni",   0.0, 0.0, +z_ni*c), ("Ni", "Ni", 0.0, 0.0, -z_ni*c),
            ("F",  "F",    0.0, 0.0, +z_f*c),  ("F",  "F",  0.0, 0.0, -z_f*c),
            ("O",  "O_eq", 0.5*a, 0.0, +z_oeq*c), ("O", "O_eq", 0.0, 0.5*a, +z_oeq*c),
            ("O",  "O_eq", 0.5*a, 0.0, -z_oeq*c), ("O", "O_eq", 0.0, 0.5*a, -z_oeq*c),
        ]:
            syms.append(el); roles.append(rl); coords.append([ox + x, oy + y, z])
    spos = (np.array(coords, float) @ inv_m) % 1.0

    uc = PhonopyAtoms(symbols=syms, cell=sc_m, scaled_positions=spos)
    ph = Phonopy(uc, supercell_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], primitive_matrix="P")
    ph.generate_displacements(distance=0.02, is_diagonal=True)
    scs = ph.supercells_with_displacements
    print(f"=== I4/mmm Gamma+M_tet (nat=24): {len(scs)} displacements ===", flush=True)

    out = {"method": "Exact 72-mode non-magnetic PAW PBE (40 Ry, 2x2x1 k-mesh, conv_thr=1e-8) phonopy dynamical matrix of I4/mmm LaBa2Ni2O5F2 (Gamma + M_tet)", "n_displacements": len(scs), "runs": {}}
    def _save():
        (OUT_DIR / "v30_phon_i4mmm_gm.json").write_text(json.dumps(out, indent=2))

    e_eq, f_eq, dt_eq = run_nm_force("i4_eq", sc_m, syms, spos, upfs, pdir, mpi_cmd, env)
    out["eq"] = {"e_ev_per_atom": round(e_eq / 24.0, 6), "max_force_ev_a": round(float(np.max(np.abs(f_eq))), 5), "elapsed_s": dt_eq}
    _save()

    force_sets = []
    for i, sc_d in enumerate(scs):
        e_d, f_raw, dt = run_nm_force(f"i4_d{i}", sc_m, syms, sc_d.scaled_positions, upfs, pdir, mpi_cmd, env)
        f_sub = f_raw - f_eq
        f_sub = f_sub - np.mean(f_sub, axis=0, keepdims=True)
        force_sets.append(f_sub)
        out["runs"][f"d{i}"] = {"e_ev_per_atom": round(e_d / 24.0, 6), "max_sub_force_ev_a": round(float(np.max(np.abs(f_sub))), 5), "elapsed_s": dt}
        _save()

    ph.forces = force_sets
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_eigenvectors=True)
    qres = ph.get_qpoints_dict()
    freqs = qres["frequencies"][0]
    evecs = qres["eigenvectors"][0]

    modes = []
    for m_i, f_thz in enumerate(freqs):
        vec = evecs[:, m_i].reshape(24, 3)
        w = {}
        for a_i, rl in enumerate(roles):
            w[rl] = w.get(rl, 0.0) + float(np.sum(np.abs(vec[a_i]) ** 2))
        # Also classify Gamma (in-phase between subcells 0..11 and 12..23) vs M_tet (out-of-phase)!
        v_sub0 = vec[:12]; v_sub1 = vec[12:]
        q_class = "Gamma" if float(np.real(np.vdot(v_sub0, v_sub1))) >= 0 else "M_tet"
        dom = max(w.items(), key=lambda kv: kv[1])
        modes.append({
            "mode": m_i, "q_class": q_class,
            "freq_thz": round(float(f_thz), 3), "freq_cm1": round(float(f_thz) * 33.35641, 1),
            "dominant": dom[0], "weight": round(dom[1], 3),
        })
    out["modes_summary"] = {
        "n_imag_below_m15cm1": sum(1 for m in modes if m["freq_cm1"] < -15.0),
        "n_imag_gamma": sum(1 for m in modes if m["q_class"] == "Gamma" and m["freq_cm1"] < -15.0),
        "n_imag_mtet": sum(1 for m in modes if m["q_class"] == "M_tet" and m["freq_cm1"] < -15.0),
        "min_freq_cm1": modes[0]["freq_cm1"],
        "max_freq_cm1": modes[-1]["freq_cm1"],
        "lowest_15_modes": modes[:15],
        "highest_6_modes": modes[-6:],
        "all_modes": modes,
    }
    _save()
    print(f"==> I4/mmm 72-MODE DONE! min={modes[0]['freq_cm1']} cm-1, max={modes[-1]['freq_cm1']} cm-1 | imag Gamma={out['modes_summary']['n_imag_gamma']}, imag M_tet={out['modes_summary']['n_imag_mtet']}", flush=True)
    for m in modes[:10]:
        print(f"    mode {m['mode']:2d} [{m['q_class']:5s}]: {m['freq_cm1']:+7.1f} cm-1 ({m['dominant']} {m['weight']:.2f})", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v30_ph_i4.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v30-phi4-{int(time.time()) % 10000}"
    print(f"Arming 90-min killswitch for Job 7a ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=90) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=5000, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v30_ph_i4/v30_phon_i4mmm_gm.json", OUT_LOCAL / "v30_phon_i4mmm_gm.json")
                print("[OK] Downloaded v30_phon_i4mmm_gm.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 7a failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
