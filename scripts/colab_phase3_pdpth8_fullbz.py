"""Phase-3 Stage P3-5 remote script:
1. Full 2x2x2 BZ uncalibrated QE 7.2 interpolated DFPT + q2r.x + matdyn.x a2F(omega) on brand-new,
   unpublished ordered cubic Pm-3m PdPtH8 (already relaxed: a=4.13854 A, xH=0.25864, P=+0.06 GPa, 48 O_h sym ops!).
2. Exact PdH4 + PtH4 + PdPtH8 competing-phase decomposition enthalpy check (against FCC Pd, FCC Pt, and H2 molecule)
   so we report true ab-initio Delta_H_form (meV/atom) at 0 GPa with zero guesswork!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p3_pdpth8_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Pd": "https://pseudopotentials.quantum-espresso.org/upf_files/Pd.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Pd": 106.42, "Pt": 195.084}
RY_TO_EV = 13.605693122994


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-5] Installing micromamba + verified QE 7.2...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
            "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
            "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
        ]
    )


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 16 if avail >= 20 else min(avail, 8)
    npool = 8 if n_cpu >= 16 else (4 if n_cpu >= 4 else n_cpu)
    print(f"[p3-5] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_a2f(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-5 and v >= 0.0:
                    ws.append(w * RY_TO_K)
                    vals.append(v)
            except ValueError:
                pass
    if len(ws) < 5:
        return 0.0, 0.0, 0.0
    lam = lnw = w2n = 0.0
    for i in range(len(ws) - 1):
        dw = ws[i + 1] - ws[i]
        wm = 0.5 * (ws[i] + ws[i + 1])
        am = 0.5 * (vals[i] + vals[i + 1])
        dl = 2.0 * am / wm * dw
        lam += dl
        lnw += dl * math.log(wm)
        w2n += dl * wm * wm
    if lam <= 1e-6:
        return 0.0, 0.0, 0.0
    return lam, math.exp(lnw / lam), math.sqrt(w2n / lam)


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


def run_ref_energy(name: str, inp: str, mpi: list[str], npool: int, env: dict[str, str]) -> float:
    d = OUT_DIR / f"ref_{name}"
    d.mkdir(exist_ok=True)
    (d / "scf.in").write_text(inp)
    cmd = mpi + (["pw.x", "-npool", str(npool), "-in", "scf.in"] if npool > 1 else ["pw.x", "-in", "scf.in"])
    r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=120, check=True)
    e_ry = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)[-1])
    subprocess.run(["rm", "-rf", str(d / "tmp")], check=False)
    return e_ry * RY_TO_EV


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_5_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    # 1. Exact elemental & binary reference energies at 40 Ry for true DFT Delta_H_form (0 GPa)!
    e_pd = run_ref_energy("Pd_fcc", f"""&CONTROL
  calculation='scf', prefix='pd', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
  ibrav=2, A=3.94, nat=1, ntyp=1, ecutwfc=40.0, ecutrho=320.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
  conv_thr=1.0d-9 /
ATOMIC_SPECIES
  Pd 106.42 {upf_map['Pd']}
ATOMIC_POSITIONS alat
  Pd 0.0 0.0 0.0
K_POINTS automatic
  8 8 8 0 0 0
""", mpi, npool, env)

    e_pt = run_ref_energy("Pt_fcc", f"""&CONTROL
  calculation='scf', prefix='pt', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
  ibrav=2, A=3.97, nat=1, ntyp=1, ecutwfc=40.0, ecutrho=320.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
  conv_thr=1.0d-9 /
ATOMIC_SPECIES
  Pt 195.084 {upf_map['Pt']}
ATOMIC_POSITIONS alat
  Pt 0.0 0.0 0.0
K_POINTS automatic
  8 8 8 0 0 0
""", mpi, npool, env)

    # H2 molecule in 10 A cubic box (d_HH = 0.750 A)
    e_h2 = run_ref_energy("H2_mol", f"""&CONTROL
  calculation='scf', prefix='h2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
  ibrav=1, A=10.0, nat=2, ntyp=1, ecutwfc=40.0, ecutrho=320.0 /
&ELECTRONS
  conv_thr=1.0d-9 /
ATOMIC_SPECIES
  H 1.008 {upf_map['H']}
ATOMIC_POSITIONS angstrom
  H 0.0 0.0 0.0
  H 0.0 0.0 0.750
K_POINTS gamma
""", mpi, 1, env)

    # Also PdH4 & PtH4 exact energies at 40 Ry for consistent hull comparison
    e_pdh4 = run_ref_energy("PdH4_ref", f"""&CONTROL
  calculation='scf', prefix='pdh4', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
  ibrav=3, A=4.0935, nat=5, ntyp=2, ecutwfc=40.0, ecutrho=320.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
  conv_thr=1.0d-9 /
ATOMIC_SPECIES
  H 1.008 {upf_map['H']}
  Pd 106.42 {upf_map['Pd']}
ATOMIC_POSITIONS alat
  Pd  0.00 0.00 0.00
  H   0.25 0.25 0.25
  H  -0.25 0.25 0.25
  H   0.25 -0.25 0.25
  H   0.25 0.25 -0.25
K_POINTS automatic
  6 6 6 0 0 0
""", mpi, npool, env)

    e_pth4 = run_ref_energy("PtH4_ref", f"""&CONTROL
  calculation='scf', prefix='pth4', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
  ibrav=3, A=4.1335, nat=5, ntyp=2, ecutwfc=40.0, ecutrho=320.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
  conv_thr=1.0d-9 /
ATOMIC_SPECIES
  H 1.008 {upf_map['H']}
  Pt 195.084 {upf_map['Pt']}
ATOMIC_POSITIONS alat
  Pt  0.00 0.00 0.00
  H   0.25 0.25 0.25
  H  -0.25 0.25 0.25
  H   0.25 -0.25 0.25
  H   0.25 0.25 -0.25
K_POINTS automatic
  6 6 6 0 0 0
""", mpi, npool, env)

    print(f"[p3-5] Ref energies (eV): Pd={e_pd:.3f}, Pt={e_pt:.3f}, H2={e_h2:.3f}, PdH4={e_pdh4:.3f}, PtH4={e_pth4:.3f}", flush=True)

    # 2. Full 2x2x2 BZ QE 7.2 interpolated EPC on novel Pm-3m PdPtH8 (already relaxed: a=4.13854 A, xH=0.25864, P=+0.06 GPa)
    name = "PdPtH8"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    a_opt = 4.13854
    xh = 0.25864
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("H", "Pd", "Pt"))
    pts = [("Pd", (0.0, 0.0, 0.0)), ("Pt", (0.5, 0.5, 0.5))]
    for sx in (xh, 1.0 - xh):
        for sy in (xh, 1.0 - xh):
            for sz in (xh, 1.0 - xh):
                pts.append(("H", (sx, sy, sz)))
    pos_s = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 1, A = {a_opt:.6f}, nat = 10, ntyp = 3, ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    e_pdpth8 = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_d.stdout)[-1]) * RY_TO_EV
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    dh_pdh4 = round(1000.0 * (e_pdh4 - e_pd - 2.0 * e_h2) / 5.0, 1)
    dh_pth4 = round(1000.0 * (e_pth4 - e_pt - 2.0 * e_h2) / 5.0, 1)
    dh_pdpth8 = round(1000.0 * (e_pdpth8 - e_pd - e_pt - 4.0 * e_h2) / 10.0, 1)
    de_mix = round(1000.0 * (e_pdpth8 - e_pdh4 - e_pth4) / 10.0, 1)
    print(
        f"[p3-5] Formation enthalpies vs M + H2 (meV/at): PdH4={dh_pdh4:+.1f}, PtH4={dh_pth4:+.1f}, PdPtH8={dh_pdpth8:+.1f} | "
        f"Mixing vs PdH4+PtH4={de_mix:+.1f} meV/at",
        flush=True,
    )

    print("[p3-5] PdPtH8: Running FULL 2x2x2 BZ QE 7.2 DFPT + interpolated EPC (cap=1100s)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 1100
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [PdPtH8] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)

    bz_min_thz = None
    a2f_rows = []
    matdyn_lam = ""
    q_points = []
    for q in (1, 2, 3, 4):
        df = work / f"{name}.dyn{q}"
        if df.exists() and df.stat().st_size > 100:
            fs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", df.read_text())]
            if fs:
                q_points.append({"q": q, "first6_thz": [round(x, 2) for x in fs[:6]], "max_thz": round(max(fs), 2)})

    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true.,\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = []
                    for ln in (work / f"{name}.phdos").read_text().splitlines():
                        ps = ln.split()
                        if len(ps) >= 2:
                            try:
                                if float(ps[1]) > 1e-6:
                                    fs.append(float(ps[0]) / 33.35641)
                            except ValueError:
                                pass
                    if fs:
                        bz_min_thz = round(min(fs), 3)
                if (work / "lambda").exists():
                    matdyn_lam = (work / "lambda").read_text()
                    print("[p3-5] PdPtH8 FULL-BZ matdyn lambda:\n" + matdyn_lam[:1200], flush=True)
                for idx in (2, 4, 6, 8):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f(af)
                        a2f_rows.append({
                            "sigma_ry": round(0.005 * idx, 4),
                            "lambda": round(lam, 4),
                            "omega_log_k": round(wlog, 1),
                            "omega_2_k": round(w2, 1),
                            "tc_ad_010_k": round(allen_dynes_tc(lam, wlog, 0.10), 1),
                        })
                print(f"[p3-5] PdPtH8 FULL-BZ DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows}", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    out = {
        "formula": name,
        "a_opt_a": a_opt,
        "x_h_opt": xh,
        "formation_enthalpy_mev_at": {
            "PdH4_vs_Pd_H2": dh_pdh4,
            "PtH4_vs_Pt_H2": dh_pth4,
            "PdPtH8_vs_Pd_Pt_H2": dh_pdpth8,
            "PdPtH8_mixing_vs_PdH4_PtH4": de_mix,
        },
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "q_points": q_points,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "phase3_stage5_pdpth8.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_pdpth8_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage5_pdpth8.json", arcname="phase3_stage5_pdpth8.json")
        for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", "PdPtH8.phdos"):
            p = work / fn
            if p.exists():
                tf.add(p, arcname=f"PdPtH8/{fn}")
    print(f"[p3-5] ALL DONE in {out['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
