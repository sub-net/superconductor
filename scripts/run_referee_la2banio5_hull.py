"""Colab CPU_HIGHMEM job (~0.03 CU, 45-min OS killswitch):
1. Quaternary competitor La2BaNiO5 (Immm 1D Haldane-chain nickelate):
   vc-relax (9-atom primitive) -> 18-atom 2x1x1 AFM chain 55 Ry PBE+U (U_Ni=4.0 eV, ortho-atomic).
2. Benchmark La3Ni2O7 (0 GPa and 20 GPa, I4/mmm 12-atom):
   55 Ry PBE+U (U_Ni=4.0 eV, ortho-atomic) A-AFM & FM SCF -> apples-to-apples dE_perp & hull entry.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_ref_la2banio5_out")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def parse_final_geom(txt, nat):
    cm = re.findall(r"CELL_PARAMETERS \(angstrom\)\s*\n((?:\s*[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){3})", txt)
    pm = re.findall(r"ATOMIC_POSITIONS \(crystal\)\s*\n((?:\s*\S+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){" + str(nat) + r"})", txt)
    cell = np.array([[float(x) for x in ln.split()] for ln in cm[-1].strip().splitlines()], dtype=float)
    spos = np.array([[float(x) for x in ln.split()[1:4]] for ln in pm[-1].strip().splitlines()], dtype=float)
    return cell, spos

def run_pw(tag, calc, cell, sp_labels, spos, kgrid, ecutwfc, u_ni, upfs, pdir, mpi_cmd, npool, env, nstep=25):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = []
    for s in sp_labels:
        if s not in uniq:
            uniq.append(s)
    mag_lines = []
    use_spin = any(s in ("Ni1", "Ni2") for s in uniq)
    if use_spin:
        for i, s in enumerate(uniq, 1):
            if s == "Ni1":
                mag_lines.append(f"  starting_magnetization({i}) = 0.45")
            elif s == "Ni2":
                mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    hub_str = ""
    if u_ni is not None:
        hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
        hub_str = "\n".join(hl) + "\n"
    ctrl_extra = f"  nstep = {nstep}\n  forc_conv_thr = 2.0d-3\n" if calc != "scf" else "  tprnfor = .false.\n  tstress = .false.\n  disk_io = 'none'\n"
    ions_cell = "&IONS\n/\n&CELL\n  press = 0.0\n  press_conv_thr = 1.0\n/\n" if calc == "vc-relax" else ""
    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
{ctrl_extra}/
&SYSTEM
  ibrav = 0
  nat = {len(sp_labels)}
  ntyp = {len(uniq)}
  ecutwfc = {ecutwfc:.1f}
  ecutrho = {ecutwfc * 8.0:.1f}
  occupations = 'smearing'
  smearing = 'mp'
  degauss = 0.015
  nspin = {2 if use_spin else 1}
{chr(10).join(mag_lines)}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.25
  electron_maxstep = 180
/
{ions_cell}ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(f'  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}' for r in cell)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}' for s, p in zip(sp_labels, spos))}
K_POINTS (automatic)
  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0
{hub_str}"""
    fin, fout = wdir / "pw.in", wdir / "pw.out"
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
                               stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=1200)
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if p.returncode != 0 or not em:
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-400:]}")
    e_ev = float(em[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    n_ni = sum(1 for s in sp_labels if s.startswith("Ni"))
    rec = {
        "tag": tag, "nat": len(sp_labels), "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if calc == "vc-relax":
        fc, fp = parse_final_geom(txt, len(sp_labels))
        rec["final_cell"] = fc.tolist()
        rec["final_spos"] = fp.tolist()
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} ({rec['elapsed_s']}s)", flush=True)
    return rec

def build_la3ni2o7(a, c, z_la=0.319, z_ni=0.097, z_oeq=0.097, z_oout=0.205):
    cell = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    inv = np.linalg.inv(cell)
    cart = [
        ("La", [0.5*a, 0.5*a, 0.0]),
        ("La", [0.5*a, 0.5*a, z_la*c]),
        ("La", [0.0,   0.0,   (0.5 - z_la)*c]),
        ("Ni", [0.0,   0.0,   z_ni*c]),
        ("Ni", [0.5*a, 0.5*a, (0.5 - z_ni)*c]),
        ("O",  [0.0,   0.0,   0.0]),
        ("O",  [0.0,   0.0,   z_oout*c]),
        ("O",  [0.5*a, 0.5*a, (0.5 - z_oout)*c]),
        ("O",  [0.5*a, 0.0,   z_oeq*c]),
        ("O",  [0.0,   0.5*a, z_oeq*c]),
        ("O",  [0.0,   0.5*a, (0.5 - z_oeq)*c]),
        ("O",  [0.5*a, 0.0,   (0.5 - z_oeq)*c]),
    ]
    syms = [s for s, _ in cart]
    spos = np.array([np.array(p) @ inv for _, p in cart], dtype=float) % 1.0
    return cell, syms, spos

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

    out = {"projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": {}}

    # 1. La2BaNiO5 (Immm 1D Haldane-chain nickelate, Buttrey et al. 1990 experimental geometry)
    # Pure single-point 55 Ry PBE+U (ortho-atomic) SCF: 9-atom FM + 18-atom 2x1x1 AFM chain along a
    a, b, c = 3.822, 5.915, 11.716
    c9r = np.array([[a, 0, 0], [0, b, 0], [0.5*a, 0.5*b, 0.5*c]], dtype=float)
    inv9 = np.linalg.inv(c9r)
    cart9 = [
        ("Ni", [0.0, 0.0, 0.0]), ("Ba", [0.5*a, 0.5*b, 0.0]), ("O", [0.5*a, 0.0, 0.0]),
        ("La", [0.5*a, 0.0, 0.202*c]), ("La", [0.5*a, 0.0, -0.202*c]),
        ("O", [0.0, 0.241*b, 0.148*c]), ("O", [0.0, -0.241*b, 0.148*c]),
        ("O", [0.0, 0.241*b, -0.148*c]), ("O", [0.0, -0.241*b, -0.148*c]),
    ]
    syms9 = [s for s, _ in cart9]
    p9r = np.array([np.array(p) @ inv9 for _, p in cart9], dtype=float) % 1.0
    # 55 Ry ortho-atomic FM (9-atom)
    sp9_fm = ["Ni1" if s == "Ni" else s for s in syms9]
    out["runs"]["La2BaNiO5_FM"] = run_pw("La2BaNiO5_55ry_FM", "scf", c9r, sp9_fm, p9r, (6, 4, 3), 55.0, 4.0, upfs, pdir, mpi_cmd, npool, env)
    (OUT_DIR / "referee_la2banio5_results.json").write_text(json.dumps(out, indent=2))
    # Build 18-atom 2x1x1 AFM chain along a
    c18 = c9r.copy()
    c18[0] *= 2.0
    inv18 = np.linalg.inv(c18)
    cart9r = p9r @ c9r
    sp18, p18_cart = [], []
    for k_sh in (0, 1):
        sh = k_sh * c9r[0]
        for s, p in zip(syms9, cart9r):
            sp18.append(("Ni1" if k_sh == 0 else "Ni2") if s == "Ni" else s)
            p18_cart.append(p + sh)
    p18 = np.asarray(p18_cart) @ inv18
    out["runs"]["La2BaNiO5_AFM"] = run_pw("La2BaNiO5_55ry_AFM", "scf", c18, sp18, p18, (3, 4, 3), 55.0, 4.0, upfs, pdir, mpi_cmd, npool, env)
    (OUT_DIR / "referee_la2banio5_results.json").write_text(json.dumps(out, indent=2))

    # 2. La3Ni2O7 (0 GPa & 20 GPa I4/mmm, 55 Ry ortho-atomic A-AFM & FM)
    # 0 GPa: a=3.833 A, c=20.520 A, d_NiOap=2.018 A (z_ni=0.0983), d_NiOout=2.198 A (z_oout=0.2055)
    # 20 GPa: a=3.715 A, c=19.734 A, d_NiOap=1.952 A (z_ni=0.0989), d_NiOout=2.069 A (z_oout=0.2037)
    for label, a_l, c_l, z_ni, z_oout in [
        ("La3Ni2O7_0GPa",  3.833, 20.520, 0.0983, 0.2055),
        ("La3Ni2O7_20GPa", 3.715, 19.734, 0.0989, 0.2037),
    ]:
        cell12, syms12, spos12 = build_la3ni2o7(a_l, c_l, z_la=0.319, z_ni=z_ni, z_oeq=z_ni, z_oout=z_oout)
        for mode in ("AFM", "FM"):
            sp = []
            ni_i = 0
            for s in syms12:
                if s == "Ni":
                    ni_i += 1
                    sp.append("Ni1" if (mode == "FM" or ni_i == 1) else "Ni2")
                else:
                    sp.append(s)
            out["runs"][f"{label}_{mode}"] = run_pw(f"{label}_{mode}", "scf", cell12, sp, spos12, (6, 6, 2), 55.0, 4.0, upfs, pdir, mpi_cmd, npool, env)
            (OUT_DIR / "referee_la2banio5_results.json").write_text(json.dumps(out, indent=2))

    out["derived"] = {
        "La2BaNiO5_AFM_e_ev_per_atom": out["runs"]["La2BaNiO5_AFM"]["e_ev_per_atom"],
        "La2BaNiO5_FM_e_ev_per_atom": out["runs"]["La2BaNiO5_FM"]["e_ev_per_atom"],
        "La3Ni2O7_0GPa_dE_perp_mev_per_bridge": round((out["runs"]["La3Ni2O7_0GPa_FM"]["e_tot_ev"] - out["runs"]["La3Ni2O7_0GPa_AFM"]["e_tot_ev"]) * 1000.0, 2),
        "La3Ni2O7_20GPa_dE_perp_mev_per_bridge": round((out["runs"]["La3Ni2O7_20GPa_FM"]["e_tot_ev"] - out["runs"]["La3Ni2O7_20GPa_AFM"]["e_tot_ev"]) * 1000.0, 2),
    }
    (OUT_DIR / "referee_la2banio5_results.json").write_text(json.dumps(out, indent=2))
    print("FINAL LA2BANIO5 + LA3NI2O7:", json.dumps(out["derived"], indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_ref_la2banio5.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-ref-lbn5-{int(time.time()) % 10000}"
    print("Arming OS-level 50-min systemd killswitch for La2BaNiO5 + La3Ni2O7 (ortho-atomic)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=50) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=2800, stream=True)
        cb.download("/content/p10_ref_la2banio5_out/referee_la2banio5_results.json", OUT_LOCAL / "referee_la2banio5_results.json")
        if res.returncode != 0:
            raise RuntimeError(f"La2BaNiO5 hull check failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
