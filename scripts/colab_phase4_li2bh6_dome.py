"""Phase-4 Stage P4-6b remote script (fast pre-relaxed dense 3x3x3 full-BZ QE 7.2 EPC):
Uses exact QE-7.2 vc-relaxed geometries and 42 Ry formation-enthalpy refs from Stage P4-6:
- 42 Ry refs (eV): LiH=-218.662, H2=-31.737, alpha-B=-85.896/at, bcc-Li=-201.948/at, Li2BH6_0GPa=-584.022
  -> dH_elem(0 GPa) = +108.9 meV/at | dH(vs 2 LiH + alpha-B + 2 H2) = +296.8 meV/at
Runs dense 3x3x3 full-BZ (4 irred q-points, 12x12x12 dense / 6x6x6 coarse k-mesh, 620s cap each) on:
1. Li2BH6 @ 5.16 GPa  (a = 5.58196 A, x_H = 0.249787, d_BH = 1.3943 A)
2. Li2BH6 @ 10.23 GPa (a = 5.47305 A, x_H = 0.253332, d_BH = 1.3865 A)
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

OUT_DIR = Path("/content/p4_li2bh6_dome_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Li": 6.941, "B": 10.811}
RY_TO_EV = 13.605693122994


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p4-6b] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p4-6b] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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
                if w > 1e-4 and v >= 0.0:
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


def run_li2bh6_3x3x3(
    press_target: float, p_ver: float, a_opt: float, xh_opt: float,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    t0 = time.time()
    name = f"Li2BH6_{int(press_target)}GPa"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("B", "H", "Li"))
    pts = [
        ("B",  (0.0, 0.0, 0.0)),
        ("Li", (0.25, 0.25, 0.25)),
        ("Li", (0.75, 0.75, 0.75)),
        ("H", (xh_opt, 0.0, 0.0)), ("H", (-xh_opt, 0.0, 0.0)),
        ("H", (0.0, xh_opt, 0.0)), ("H", (0.0, -xh_opt, 0.0)),
        ("H", (0.0, 0.0, xh_opt)), ("H", (0.0, 0.0, -xh_opt)),
    ]
    pos_s = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 12 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="6 6 6 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=3, nq2=3, nq3=3, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_d.stdout)[-1]) * RY_TO_EV
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p4-6b] {name:14s} (a={a_opt:.5f}, P={p_ver} GPa) running DENSE 3x3x3 BZ DFPT + EPC...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 620
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)

    bz_min_thz = None
    a2f_rows = []
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true.,\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
                    if fs:
                        bz_min_thz = round(min(fs), 3)
                for idx in (2, 4, 6):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f(af)
                        a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
                print(f"[p4-6b] {name:14s} DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "pressure_gpa": press_target,
        "p_verified_gpa": p_ver,
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "d_bh_a": round(a_opt * xh_opt, 4),
        "etot_ev": round(e_ev, 4),
        "vol_a3": round(a_opt**3 / 4.0, 4),
        "qgrid": "3x3x3",
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p4_6b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    # Exact 42 Ry references measured in Stage P4-6 (same UPFs & cutoff):
    refs = {
        "LiH": -218.662,
        "H2": -31.737,
        "alpha_B_per_atom": -85.896,
        "Li_bcc_per_atom": -201.948,
        "Li2BH6_0GPa": -584.022,
        "dH_elem_0GPa_mev_per_atom": 108.9,
        "dH_vs_2LiH_B_2H2_0GPa_mev_per_atom": 296.8,
    }

    results = []
    for p_t, p_v, a_o, xh_o in (
        (5.0, 5.16, 5.58196, 0.249787),
        (10.0, 10.23, 5.47305, 0.253332),
    ):
        try:
            results.append(run_li2bh6_3x3x3(p_t, p_v, a_o, xh_o, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p4-6b] Li2BH6_{int(p_t)}GPa ERR: {exc}", flush=True)
            results.append({"formula": f"Li2BH6_{int(p_t)}GPa", "status": f"err:{exc}"})

    out = {"refs_ev": refs, "total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase4_stage6_li2bh6_dome.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p4_li2bh6_dome_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase4_stage6_li2bh6_dome.json", arcname="phase4_stage6_li2bh6_dome.json")
        for r in results:
            sub = r["formula"]
            d = OUT_DIR / sub
            if d.exists():
                for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos"):
                    p = d / fn
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p4-6b] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
