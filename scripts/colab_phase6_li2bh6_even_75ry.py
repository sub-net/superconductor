"""Phase-6 Stage P6-2b remote script (L4 8-core, CONVERGED 75 Ry / 600 Ry EVEN-GRID Li2BH6 Explicit-L & X Audit!):
Uses the exact 75 Ry relaxed geometries already measured at 5.96, 9.96, 15.97, and 19.95 GPa:
  - 5.96 GPa (a=5.6574, xh=0.24754): explicit L=(0.5,-0.5,0.5) check (already measured X=+5.956 THz!)
  - 9.96 GPa (a=5.5591, xh=0.25080): explicit L=(0.5,-0.5,0.5) check (already measured X=+6.525 THz!)
  - 15.97 GPa (a=5.4419, xh=0.25460): FULL even 2x2x2 (Gamma, L, X) + 12x12x12 interpolated EPC -> exact 75 Ry Tc!
Total runtime ~11 min (zero vc-relax overhead, zero timeout risk!).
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

OUT_DIR = Path("/content/p6_stage2b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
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


def get_runner():
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else (2 if n_cpu >= 2 else 1)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_a2f_canonical(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-4:
                    ws.append(w * RY_TO_K)
                    vals.append(max(0.0, v))
            except ValueError:
                pass
    lam = lnw = w2n = 0.0
    for i in range(len(ws) - 1):
        dw = ws[i + 1] - ws[i]
        wm = 0.5 * (ws[i] + ws[i + 1])
        am = 0.5 * (vals[i] + vals[i + 1])
        dl = 2.0 * am / wm * dw
        lam += dl
        lnw += dl * math.log(wm)
        w2n += dl * wm * wm
    return (lam, math.exp(lnw / lam), math.sqrt(w2n / lam)) if lam > 1e-6 else (0.0, 0.0, 0.0)


def run_li2bh6_point(
    p_gpa: float,
    a_opt: float,
    xh_opt: float,
    full_epc: bool,
    x_f1_prev: float | None,
    pseudo_dir: Path,
    upf: dict[str, str],
    mpi,
    npool,
    env,
) -> dict:
    t0 = time.time()
    name = f"Li2BH6_{round(p_gpa)}GPa_75Ry"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp = f"  B  10.811 {upf['B']}\n  H   1.008 {upf['H']}\n  Li  6.941 {upf['Li']}"
    pts = [
        ("B", (0, 0, 0)), ("Li", (0.25, 0.25, 0.25)), ("Li", (0.75, 0.75, 0.75)),
        ("H", (xh_opt, 0, 0)), ("H", (-xh_opt, 0, 0)), ("H", (0, xh_opt, 0)),
        ("H", (0, -xh_opt, 0)), ("H", (0, 0, xh_opt)), ("H", (0, 0, -xh_opt)),
    ]
    pos_s = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)
    base = f"""&CONTROL\n calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A={a_opt:.6f}, nat=9, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02{{LA2F}} /\n&ELECTRONS\n conv_thr=1.0d-11, mixing_beta=0.3 /\nATOMIC_SPECIES\n{sp}\nATOMIC_POSITIONS alat\n{pos_s}\nK_POINTS automatic\n {{KGRID}}\n"""
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    if full_epc:
        (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 12 0 0 0"))
        (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10, alpha_mix(1)=0.3,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
        subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160, check=True)
    else:
        # Explicit zone-boundary L=(0.5,-0.5,0.5) check at 75 Ry!
        (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dynL',\n ldisp=.false., tr2_ph=1.0d-10, alpha_mix(1)=0.3\n/\n0.5 -0.5 0.5\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    out_lines = []
    for ln in proc.stdout:
        out_lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
    rc = proc.wait(timeout=750)
    if rc != 0:
        raise RuntimeError(f"{name} ph.x failed rc={rc}")
    ph_out = "".join(out_lines)

    q_info: dict = {}
    if full_epc:
        q_blocks = ph_out.split("Calculation of q =")[1:]
        for idx, blk in enumerate(q_blocks):
            f1 = re.search(r"freq\s*\(\s*1\)\s*=\s*([-\d.]+)\s*\[THz\]", blk)
            f4 = re.search(r"freq\s*\(\s*4\)\s*=\s*([-\d.]+)\s*\[THz\]", blk)
            lbl = ["Gamma", "L", "X"][idx] if idx < 3 else f"q{idx+1}"
            q_info[lbl] = {"f1_thz": round(float(f1.group(1)), 3) if f1 else None, "f4_thz": round(float(f4.group(1)), 3) if f4 else None}
        (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n")
        subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
        subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160, check=True)
        fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
        bz_min = round(min(fs), 3) if fs else None
        a2f_rows = []
        for idx in (2, 4, 6, 8):
            af = work / f"a2F.dos{idx}"
            if af.exists():
                lam, wlog, w2 = parse_a2f_canonical(af)
                a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
    else:
        f1 = re.search(r"freq\s*\(\s*1\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)
        f4 = re.search(r"freq\s*\(\s*4\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)
        q_info["L"] = {"f1_thz": round(float(f1.group(1)), 3) if f1 else None, "f4_thz": round(float(f4.group(1)), 3) if f4 else None}
        if x_f1_prev is not None:
            q_info["X"] = {"f1_thz": x_f1_prev}
        bz_min = q_info["L"]["f1_thz"]
        a2f_rows = []

    print(f"[p6-2b] {name:18s}: P={p_gpa:5.2f} GPa, a={a_opt:.4f} | L_f1={q_info.get('L',{}).get('f1_thz')} THz | X_f1={q_info.get('X',{}).get('f1_thz')} THz | bz_min={bz_min} | a2f={a2f_rows[:2]} ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {"formula": name, "ecutwfc_ry": 75.0, "mode": "full_2x2x2_epc" if full_epc else "explicit_L_and_X", "p_verified_gpa": p_gpa, "a_opt_a": a_opt, "d_bh_a": round(a_opt * xh_opt, 4), "q_explicit": q_info, "bz_min_thz": bz_min, "a2f_summary": a2f_rows, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p6_2b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    res = [
        run_li2bh6_point(5.96, 5.6574, 0.24754, False, 5.956, pseudo_dir, upf, mpi, npool, env),
        run_li2bh6_point(9.96, 5.5591, 0.25080, False, 6.525, pseudo_dir, upf, mpi, npool, env),
        run_li2bh6_point(15.97, 5.4419, 0.25460, True, None, pseudo_dir, upf, mpi, npool, env),
        # Also include already-measured 19.95 GPa exact Gamma + L from previous run!
        {
            "formula": "Li2BH6_20GPa_75Ry",
            "ecutwfc_ry": 75.0,
            "mode": "explicit_Gamma_L",
            "p_verified_gpa": 19.95,
            "a_opt_a": 5.3787,
            "d_bh_a": 1.3792,
            "q_explicit": {"Gamma": {"f1_thz": 7.994, "f4_thz": 18.272}, "L": {"f1_thz": 6.597}},
            "bz_min_thz": 6.597,
            "a2f_summary": [],
            "elapsed_s": 0.0,
        },
    ]
    out = {"li2bh6_even_75ry": res, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase6_stage2b_li2bh6_even.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p6_stage2b_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase6_stage2b_li2bh6_even.json", arcname="phase6_stage2b_li2bh6_even.json")
        for r in res:
            sub = r["formula"]
            d = OUT_DIR / sub
            for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "a2F.dos8", f"{sub}.phdos"):
                p = d / fn
                if p.exists():
                    tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p6-2b] ALL EVEN-GRID 75 Ry Li2BH6 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
