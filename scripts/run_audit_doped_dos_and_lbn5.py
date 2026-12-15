"""Colab CPU_HIGHMEM Job C (~0.03 CU, 55-min OS killswitch):
1. Direct dos.x electronic DOS at E_F of ordered 24-atom La3Ba3Ni4O10F4 (y=0.50, 50 Ry PBE+U ortho-atomic)
   -> verifies directly whether N(E_F) > 0 (metallic) or gapped!
2. Real 18-atom 1D AFM chain energy of quaternary Immm La2BaNiO5 (55 Ry PBE+U ortho-atomic, 2x3x2 k-mesh).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_audit_dos_lbn5")
ST_JSON = """__ST_JSON__"""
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
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_pw(tag, calc, cell, sp_labels, spos, kgrid, ecutwfc, upfs, pdir, mpi_cmd, npool, env, disk_io="none", prefix=None, wdir_override=None):
    wdir = wdir_override or (OUT_DIR / tag)
    wdir.mkdir(parents=True, exist_ok=True)
    pref = prefix or tag
    uniq = []
    for s in sp_labels:
        if s not in uniq:
            uniq.append(s)
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif s == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d 4.00" for s in uniq if s.startswith("Ni")]
    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = '{pref}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  tprnfor = .false.
  tstress = .false.
  disk_io = '{disk_io}'
/
&SYSTEM
  ibrav = 0
  nat = {len(sp_labels)}
  ntyp = {len(uniq)}
  ecutwfc = {ecutwfc:.1f}
  ecutrho = {ecutwfc * 8.0:.1f}
  occupations = 'smearing'
  smearing = 'mp'
  degauss = 0.015
  nspin = 2
{chr(10).join(mag_lines)}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.25
  electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(f'  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}' for r in cell)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}' for s, p in zip(sp_labels, spos))}
K_POINTS (automatic)
  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0
{chr(10).join(hl)}
"""
    fin, fout = wdir / f"{tag}.in", wdir / f"{tag}.out"
    fin.write_text(inp)
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45.0):
            n_it = fout.read_text().count("iteration #") if fout.exists() else 0
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | scf_iter={n_it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)],
                               stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=1400)
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-400:]}")
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    ef = re.findall(r"the Fermi energy is\s+([+-]?\d+\.\d+)", txt)
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    n_ni = sum(1 for s in sp_labels if s.startswith("Ni"))
    rec = {
        "tag": tag, "nat": len(sp_labels), "ecutwfc_ry": ecutwfc,
        "e_tot_ev": round(float(em[-1]) * RY_TO_EV, 6) if em else None,
        "e_ev_per_atom": round(float(em[-1]) * RY_TO_EV / len(sp_labels), 6) if em else None,
        "fermi_ev": round(float(ef[-1]), 4) if ef else None,
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']} eV/at Ef={rec['fermi_ev']} ({rec['elapsed_s']}s)", flush=True)
    return rec

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    mpi_cmd = [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]

    pdir = OUT_DIR / "pseudo"
    pdir.mkdir(parents=True, exist_ok=True)
    upfs = {}
    for el, url in UPF_URLS.items():
        fn = url.split("/")[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upfs[el] = fn

    out = {}

    # 1. Real 18-atom 1D AFM chain of Immm La2BaNiO5 (55 Ry ortho-atomic, 2x3x2 k-mesh -> fast!)
    a, b, c = 3.822, 5.915, 11.716
    c9 = np.array([[a, 0, 0], [0, b, 0], [0.5*a, 0.5*b, 0.5*c]], dtype=float)
    inv9 = np.linalg.inv(c9)
    cart9 = [
        ("Ni", [0.0, 0.0, 0.0]), ("Ba", [0.5*a, 0.5*b, 0.0]), ("O", [0.5*a, 0.0, 0.0]),
        ("La", [0.5*a, 0.0, 0.202*c]), ("La", [0.5*a, 0.0, -0.202*c]),
        ("O", [0.0, 0.241*b, 0.148*c]), ("O", [0.0, -0.241*b, 0.148*c]),
        ("O", [0.0, 0.241*b, -0.148*c]), ("O", [0.0, -0.241*b, -0.148*c]),
    ]
    c18 = c9.copy(); c18[0] *= 2.0
    inv18 = np.linalg.inv(c18)
    sp18, p18_cart = [], []
    for k_sh in (0, 1):
        sh = k_sh * c9[0]
        for s, p in cart9:
            sp18.append(("Ni1" if k_sh == 0 else "Ni2") if s == "Ni" else s)
            p18_cart.append(np.array(p) + sh)
    p18 = np.asarray(p18_cart) @ inv18
    out["La2BaNiO5_AFM_55ry"] = run_pw("La2BaNiO5_AFM_55ry", "scf", c18, sp18, p18, (2, 3, 2), 55.0, upfs, pdir, mpi_cmd, npool, env)
    (OUT_DIR / "audit_dos_and_lbn5.json").write_text(json.dumps(out, indent=2))

    # 2. Direct electronic DOS (dos.x) on ordered 24-atom La3Ba3Ni4O10F4 (y=0.50, 50 Ry PBE+U ortho-atomic)
    st0 = json.loads(ST_JSON)
    cell12 = np.asarray(st0["cell"], dtype=float)
    spos12 = np.asarray(st0["spos"], dtype=float)
    syms12 = list(st0["symbols"])
    a2 = 0.5 * (float(np.linalg.norm(cell12[0])) + float(np.linalg.norm(cell12[1])))
    c2 = 2.0 * abs(float(cell12[2][2]))
    cell24 = np.array([[a2, a2, 0.0], [a2, -a2, 0.0], [0.5*a2, 0.5*a2, 0.5*c2]], dtype=float)
    inv24 = np.linalg.inv(cell24)
    cart0 = spos12 @ cell12
    sp24, cart24 = [], []
    ba_rep = False
    for sh in ([0.0, 0.0, 0.0], [a2, 0.0, 0.0]):
        sx, sy, _ = sh
        ni_l = 0
        for el, p in zip(syms12, cart0):
            el_u = "La" if (el == "Ba" and not ba_rep) else el
            if el == "Ba" and not ba_rep:
                ba_rep = True
            if el_u == "Ni":
                ni_l += 1
                sp24.append("Ni1" if ni_l == 1 else "Ni2")
            else:
                sp24.append(el_u)
            cart24.append([sx + p[0], sy + p[1], p[2]])
    spos24 = np.asarray(cart24, dtype=float) @ inv24

    ddir = OUT_DIR / "La3Ba3Ni4O10F4_dos"
    r_scf = run_pw("scf", "scf", cell24, sp24, spos24, (4, 4, 2), 50.0, upfs, pdir, mpi_cmd, npool, env, disk_io="low", prefix="doped24", wdir_override=ddir)
    ef = r_scf["fermi_ev"]
    # Run dos.x directly on the converged 4x4x2 SCF wavefunctions (degauss=0.015 Ry) + 6x6x2 nscf!
    r_nscf = run_pw("nscf", "nscf", cell24, sp24, spos24, (6, 6, 2), 50.0, upfs, pdir, mpi_cmd, npool, env, disk_io="low", prefix="doped24", wdir_override=ddir)
    (ddir / "dos.in").write_text(f"&DOS\n  prefix = 'doped24'\n  outdir = '{ddir}/tmp'\n  fildos = '{ddir}/doped24.dos'\n  Emin = {ef - 3.0:.2f}\n  Emax = {ef + 3.0:.2f}\n  DeltaE = 0.02\n  degauss = 0.010\n/\n")
    with open(ddir / "dos.in") as fi, open(ddir / "dos.out", "w") as fo:
        subprocess.run([str(QE_BIN / "dos.x")], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=180)

    # Parse N(E_F) from doped24.dos (columns: E, dosup, dosdw, intdos)
    dos_rows = []
    for ln in (ddir / "doped24.dos").read_text().splitlines():
        if ln.strip().startswith("#") or not ln.strip():
            continue
        ps = [float(x) for x in ln.split()]
        dos_rows.append((ps[0], ps[1], ps[2]))
    arr = np.asarray(dos_rows)
    idx_ef = int(np.argmin(np.abs(arr[:, 0] - ef)))
    e_near, dup, ddw = arr[idx_ef]
    # Also check minimum DOS within +/- 0.10 eV of E_F
    win = arr[np.abs(arr[:, 0] - ef) <= 0.10]
    min_tot_win = float(np.min(win[:, 1] + win[:, 2])) if len(win) else 0.0
    out["La3Ba3Ni4O10F4_DOS"] = {
        "scf": r_scf,
        "fermi_ev": ef,
        "e_grid_nearest_ev": round(float(e_near), 4),
        "dos_up_ef_states_ev_cell": round(float(dup), 3),
        "dos_dn_ef_states_ev_cell": round(float(ddw), 3),
        "dos_tot_ef_states_ev_cell": round(float(dup + ddw), 3),
        "dos_tot_ef_states_ev_fu": round(float(dup + ddw) / 2.0, 3),
        "min_dos_within_100mev_ef_fu": round(min_tot_win / 2.0, 3),
        "is_metallic_dos": bool(min_tot_win / 2.0 > 0.2),
    }
    (OUT_DIR / "audit_dos_and_lbn5.json").write_text(json.dumps(out, indent=2))
    print("FINAL DOS + LBN5 AFM:", json.dumps(out, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    st0 = mace["LaBa2Ni2O5F2_outer_F2"]

    remote = OUT_LOCAL / "_run_audit_dos_lbn5.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-aud-dos-{int(time.time()) % 10000}"
    print("Arming OS-level 55-min systemd killswitch for Ordered y=0.50 DOS & La2BaNiO5 AFM...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=55) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=3100, stream=True)
        cb.download("/content/p10_audit_dos_lbn5/audit_dos_and_lbn5.json", OUT_LOCAL / "audit_dos_and_lbn5.json")
        if res.returncode != 0:
            raise RuntimeError(f"DOS+LBN5 job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
