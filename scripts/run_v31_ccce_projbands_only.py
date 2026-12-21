"""Colab CPU_HIGHMEM v3.1 Job 3b (~0.03 CU, 35-min OS killswitch):
Runs orbital-projected bands (55 Ry PAW, 4x4x2 SCF + 19-kpt Gamma-X-S-Gamma bands + projwfc.x)
directly on the saved BFGS-relaxed 24-atom Ccce (No. 68) coordinates from v31_ccce_relaxed_bands.json.
Merges `ccce_projected_bands` directly into results/phase10_v4_out/v31_ccce_relaxed_bands.json.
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
import json, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v31_ccce_pb")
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


def ensure_qe():
    if (QE_BIN / "pw.x").exists(): return
    if not shutil.which("micromamba"):
        subprocess.check_call("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba", shell=True)
    subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)


def ensure_upfs(pdir: Path):
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists(): urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res


def run_hb(cmd, inp, outp, env, label, timeout_s=1200):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                it = len(re.findall(r"iteration #\s*\d+", outp.read_text(errors="ignore")))
                print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(outp, "w") as fo:
            proc = subprocess.Popen(cmd + ["-in", str(inp)], stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return round(time.time() - t0, 1)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    sc_cell = np.array(SEED["cell_ang"], float)
    cart_rel = np.array(SEED["coords_cart_ang"], float)
    ef_ref = float(SEED["ef_nscf_8x8x2_ev"])
    sp_nm = ["La", "O", "Ba", "Ba", "Ni", "Ni", "F", "F", "O", "O", "O", "O"] * 2
    sp_b_nm = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
    tmp_nm = OUT_DIR / "tmp_ccce"; tmp_nm.mkdir(parents=True, exist_ok=True)

    # 1. 4x4x2 NM SCF
    inp_scf = OUT_DIR / "scf.in"; out_scf = OUT_DIR / "scf.out"
    inp_scf.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'cccenm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_nm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.30", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS automatic", "  4 4 2 0 0 0"]) + "\n")
    dt_scf = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_scf, out_scf, env, "ccce_scf", timeout_s=900)

    # 2. 19-kpt orbital-projected bands along Gamma_Ccce -> X_Ccce(M/2) -> S_Ccce(X_tet) -> Gamma_Ccce
    segs = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.25]), 6),
        (np.array([0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.25]), 6),
        (np.array([0.5, 0.5, 0.25]), np.array([0.0, 0.0, 0.0]), 6),
    ]
    kpts = [(p0 + (p1 - p0) * (i / n)).tolist() for p0, p1, n in segs for i in range(n)] + [[0.0, 0.0, 0.0]]

    inp_bnd = OUT_DIR / "bands.in"; out_bnd = OUT_DIR / "bands.out"
    inp_bnd.write_text("\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'cccenm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_nm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5", "  nbnd = 128",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [f"  {k[0]:.8f} {k[1]:.8f} {k[2]:.8f} 1.0" for k in kpts]) + "\n")
    dt_bnd = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_bnd, out_bnd, env, "ccce_bands", timeout_s=900)

    inp_pb = OUT_DIR / "proj.in"; out_pb = OUT_DIR / "proj.out"
    inp_pb.write_text("\n".join([
        "&PROJWFC", "  prefix = 'cccenm'", f"  outdir = '{tmp_nm}'",
        "  filproj = 'ccce_pb'", "  lsym = .false.", "/",
    ]) + "\n")
    dt_pb = run_hb(mpi_cmd + [str(QE_BIN / "projwfc.x")], inp_pb, out_pb, env, "ccce_proj", timeout_s=600)

    ptxt = out_pb.read_text(errors="ignore")
    dz2_ids, dx2_ids = set(), set()
    for m in re.finditer(r"state #\s*(\d+):\s*atom\s+\d+\s*\(Ni\s*\),\s*wfc\s+\d+\s*\(l=2\s+m=\s*(\d+)\)", ptxt):
        sid, mid = int(m.group(1)), int(m.group(2))
        if mid == 1: dz2_ids.add(sid)
        elif mid == 4: dx2_ids.add(sid)

    kblocks = re.split(r"\n\s*k\s*=\s*", ptxt)[1:]
    path_out = []
    dz2_pure_bond_max = -99.0
    dz2_pure_anti_min = +99.0
    for ki, blk in enumerate(kblocks[:len(kpts)]):
        b_list = []
        parts = re.split(r"====\s*e\(\s*(\d+)\)\s*=\s*([-0-9.]+)\s*eV\s*====", blk)
        for j in range(1, len(parts) - 2, 3):
            bidx = int(parts[j]); ev = float(parts[j + 1]) - ef_ref; body = parts[j + 2]
            if -2.0 <= ev <= 2.5:
                wdz = wdx = 0.0
                for mc in re.finditer(r"([0-9.]+)\*\[\#\s*(\d+)\]", body):
                    coef, sid = float(mc.group(1)), int(mc.group(2))
                    if sid in dz2_ids: wdz += coef
                    elif sid in dx2_ids: wdx += coef
                if wdz + wdx >= 0.10:
                    b_list.append({"band": bidx, "e_minus_ef_ev": round(ev, 4), "w_dz2": round(wdz, 4), "w_dx2": round(wdx, 4)})
                    if wdz >= 0.40 and wdz > wdx:
                        if ev < 0.0 and ev > dz2_pure_bond_max: dz2_pure_bond_max = ev
                        if ev > 0.0 and ev < dz2_pure_anti_min: dz2_pure_anti_min = ev
        path_out.append({"k_idx": ki, "k_cryst": kpts[ki], "eg_bands": b_list})

    shutil.rmtree(tmp_nm, ignore_errors=True)
    res = {
        "ef_ref_ev": round(ef_ref, 5),
        "dz2_dominant_bonding_max_ev": round(dz2_pure_bond_max, 4),
        "dz2_dominant_antibonding_min_ev": round(dz2_pure_anti_min, 4),
        "path": path_out,
        "elapsed_s": round(dt_scf + dt_bnd + dt_pb, 1),
    }
    (OUT_DIR / "ccce_pb.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"  [OK ccce_pb] dz2_dom_bond_max={dz2_pure_bond_max:.4f} eV | dz2_dom_anti_min={dz2_pure_anti_min:.4f} eV ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    prev = json.loads(CCCE_JSON.read_text())
    seed = {
        "cell_ang": prev["cell_ang"],
        "coords_cart_ang": prev["ccce_relaxed_afm"]["coords_cart_ang"],
        "ef_nscf_8x8x2_ev": prev["ccce_nm_pdos_matched"]["ef_nscf_8x8x2_ev"],
    }
    remote = OUT_LOCAL / "_run_v31_ccce_pb.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v31-cccepb-{int(time.time()) % 10000}"
    print(f"Arming 35-min killswitch for v3.1 Job 3b ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=35) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=1900, stream=True)
            rc = res.returncode
        finally:
            try:
                tmp_dl = OUT_LOCAL / "_tmp_ccce_pb.json"
                cb.download("/content/p10_v31_ccce_pb/ccce_pb.json", tmp_dl)
                prev["ccce_projected_bands"] = json.loads(tmp_dl.read_text())
                CCCE_JSON.write_text(json.dumps(prev, indent=2) + "\n")
                tmp_dl.unlink(missing_ok=True)
                print("[OK] Merged ccce_projected_bands into v31_ccce_relaxed_bands.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 3b failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
