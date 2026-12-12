"""Phase-2 Stage 6d remote script:
1. Spin-polarized magnetism audit (`nspin = 2`) on Fm-3m Mg2CoH6 (does Co stay non-magnetic or magnetize?)
2. Full 2x2x2 BZ uncalibrated QE 7.2 `interpolated` DFPT + q2r.x + matdyn.x (la2F=.true., crystal ASR)
   on earth-abundant Fm-3m Mg2CoH6 (a=5.677 A, d(Co-H)=1.393 A, 78.0 THz max H mode!)
3. Full 2x2x2 BZ uncalibrated QE 7.2 `interpolated` DFPT + q2r.x + matdyn.x on Fm-3m Mg2IrH6
   (a=6.375 A, 160 K benchmark -> measure exact uncalibrated lambda, w_log, w_2, and RPA-mu* Tc!)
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

OUT_DIR = Path("/content/p2_coh6_epc_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-rrkjus_psl.0.3.1.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
}
MASSES = {"H": 1.008, "Mg": 24.305, "Co": 58.933, "Ir": 192.217}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-coh6] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p2-coh6] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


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


def run_full_epc(name: str, m_el: str, a_opt: float, x_h: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str], cap_s: int = 580) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({"Mg", m_el, "H"})
    m_idx = species.index(m_el) + 1
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    coords = [
        (m_el, (0.0, 0.0, 0.0)),
        ("Mg", (0.25, 0.25, 0.25)),
        ("Mg", (0.75, 0.75, 0.75)),
        ("H", (x_h, 0.0, 0.0)), ("H", (-x_h, 0.0, 0.0)),
        ("H", (0.0, x_h, 0.0)), ("H", (0.0, -x_h, 0.0)),
        ("H", (0.0, 0.0, x_h)), ("H", (0.0, 0.0, -x_h)),
    ]
    pos_alat = "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in coords)

    # 1. Spin-polarized magnetism audit (`nspin = 2`) first!
    mag_in = f"""&CONTROL
  calculation = 'scf', prefix = '{name}_mag', outdir = './tmp_mag', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02,
  nspin = 2, starting_magnetization({m_idx}) = 0.5
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.3
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_alat}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "scf_mag.in").write_text(mag_in)
    r_mag = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_mag.in"], cwd=work, env=env, capture_output=True, text=True, timeout=150)
    tot_m = re.findall(r"total magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    abs_m = re.findall(r"absolute magnetization\s*=\s*([-\d.]+)\s*Bohr", r_mag.stdout)
    tot_mag = float(tot_m[-1]) if tot_m else 0.0
    abs_mag = float(abs_m[-1]) if abs_m else 0.0
    print(f"[p2-coh6] {name} magnetism check: total_mag={tot_mag:+.3f} uB, abs_mag={abs_mag:.3f} uB ({round(time.time()-t1,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp_mag")], check=False)

    # 2. Full 2x2x2 BZ uncalibrated QE 7.2 `interpolated` DFPT + EPC (8x8x8 dense / 4x4x4 coarse -> 3 q-points!)
    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = 3, ecutwfc = 36.0, ecutrho = 288.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_alat}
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
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p2-coh6] {name}: Running 2x2x2 BZ QE 7.2 DFPT + interpolated EPC (cap={cap_s}s)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + cap_s
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Representation #", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print(f"  [{name}] hit {cap_s}s cap", flush=True)
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)

    bz_min_thz = None
    a2f_rows = []
    matdyn_lam = ""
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
                    print(f"[p2-coh6] {name} FULL-BZ matdyn lambda:\n" + matdyn_lam[:1500], flush=True)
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
                            "tc_ad_013_k": round(allen_dynes_tc(lam, wlog, 0.13), 1),
                        })
                print(f"[p2-coh6] {name} FULL-BZ summary: bz_min={bz_min_thz} THz, a2f={a2f_rows}", flush=True)

    q_mins = [round(float(x), 3) for x in re.findall(r"freq\s*\(\s*1\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)]
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    return {
        "formula": name,
        "a_opt_a": a_opt,
        "x_h_opt": x_h,
        "tot_mag_ub": round(tot_mag, 3),
        "abs_mag_ub": round(abs_mag, 3),
        "nonmagnetic": abs_mag < 0.05,
        "ph_rc": rc,
        "ph_done": "JOB DONE" in ph_out,
        "q_point_raw_mins_thz": q_mins,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam[:1500],
        "elapsed_s": round(time.time() - t1, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()
    pseudo_dir = Path("/content/p2_coh6_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    results = [
        run_full_epc("Mg2CoH6", "Co", 5.677, 0.24538, pseudo_dir, upf_map, mpi, npool, env, cap_s=580),
        run_full_epc("Mg2IrH6", "Ir", 6.375, 0.26416, pseudo_dir, upf_map, mpi, npool, env, cap_s=580),
    ]
    (OUT_DIR / "phase2_coh6_irh6_epc.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_coh6_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 10_000_000 and "dvscf" not in p.name:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[p2-coh6] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
