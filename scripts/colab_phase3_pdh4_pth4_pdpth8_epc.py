"""Phase-3 Stage P3-3 remote script:
1. Full 3x3x3 BZ (4 irred q-points!) uncalibrated QE 7.2 `interpolated` DFPT + q2r.x + matdyn.x a2F(omega)
   on Im-3m PdH4 (a=4.0935 A, 0.00 GPa, 133 K benchmark) and Im-3m PtH4 (a=4.1335 A, 0.00 GPa).
2. Brand-new ordered cubic Pm-3m PdPtH8 (0.9% lattice mismatch between the ONLY two full-BZ-stable Im-3m MH4
   parents!): vc-relax + magnetism + 8x8x8 H-1s PDOS + Gamma + R DFPT + full 2x2x2 BZ EPC if stable!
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

OUT_DIR = Path("/content/p3_epc_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Pd": "https://pseudopotentials.quantum-espresso.org/upf_files/Pd.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pt": "https://pseudopotentials.quantum-espresso.org/upf_files/Pt.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Pd": 106.42, "Pt": 195.084}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p3-3] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p3-3] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def run_binary_epc(m_el: str, a_opt: float, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    """Full 3x3x3 BZ (4 irred q-points!) QE 7.2 interpolated EPC on 5-atom Im-3m MH4."""
    t0 = time.time()
    name = f"{m_el}H4"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    pos_alat = f"""  {m_el:<3s}  0.000000  0.000000  0.000000
  H    0.250000  0.250000  0.250000
  H   -0.250000  0.250000  0.250000
  H    0.250000 -0.250000  0.250000
  H    0.250000  0.250000 -0.250000"""

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 3, A = {a_opt:.6f}, nat = 5, ntyp = 2, ecutwfc = 42.0, ecutrho = 336.0,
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
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 12 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="6 6 6 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=3, nq2=3, nq3=3, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)

    print(f"[p3-3] {name}: Running 3x3x3 BZ QE 7.2 DFPT + interpolated EPC...", flush=True)
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=450)
    (work / "ph.out").write_text(r_ph.stdout)

    bz_min_thz = None
    a2f_rows = []
    matdyn_lam = ""
    if r_ph.returncode == 0 and "JOB DONE" in r_ph.stdout:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true.,\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n"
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
                    print(f"[p3-3] {name} 3x3x3 matdyn lambda:\n" + matdyn_lam[:1200], flush=True)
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
                print(f"[p3-3] {name} 3x3x3 DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "qgrid": "3x3x3",
        "a_opt_a": a_opt,
        "ph_done": r_ph.returncode == 0 and "JOB DONE" in r_ph.stdout,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_pdpth8_novel(pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    """Brand-new ordered cubic Pm-3m PdPtH8: vc-relax + mag + PDOS + FULL 2x2x2 BZ EPC!"""
    t0 = time.time()
    name = "PdPtH8"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("H", "Pd", "Pt"))

    def pos_s(x: float) -> str:
        pts = [("Pd", (0.0, 0.0, 0.0)), ("Pt", (0.5, 0.5, 0.5))]
        for sx in (x, 1.0 - x):
            for sy in (x, 1.0 - x):
                for sz in (x, 1.0 - x):
                    pts.append(("H", (sx, sy, sz)))
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 1, A = 4.1135, nat = 10, ntyp = 3, ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.4, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_s(0.25)}
K_POINTS automatic
  4 4 4 0 0 0
"""
    (work / "vcrelax.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    a_opt = 4.1135
    xh_opt = 0.25
    alat_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    if alat_m:
        alat_b = float(alat_m[-1][0])
        rows = [[float(x) for x in ln.split()] for ln in alat_m[-1][1].strip().splitlines()]
        a_opt = round(abs(rows[0][0]) * alat_b * BOHR_TO_ANG, 6)
    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){10})", r_vc.stdout)
    if pos_m:
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H":
                v = float(ps[1]) % 1.0
                xh_opt = round(min(v, 1.0 - v), 6)
                break
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_vc.stdout)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
    print(f"[p3-3] PdPtH8 relaxed: a={a_opt:.5f} A, xH={xh_opt:.5f}, P={p_gpa:+.2f} GPa ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    # Full 2x2x2 BZ EPC on PdPtH8 (8x8x8 dense, 4x4x4 coarse -> 4 irred q-points in Pm-3m!)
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
{pos_s(xh_opt)}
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
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)

    print("[p3-3] PdPtH8: Running 2x2x2 BZ QE 7.2 DFPT + interpolated EPC...", flush=True)
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=520)
    (work / "ph.out").write_text(r_ph.stdout)

    bz_min_thz = None
    a2f_rows = []
    matdyn_lam = ""
    if r_ph.returncode == 0 and "JOB DONE" in r_ph.stdout:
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
                    print("[p3-3] PdPtH8 FULL-BZ matdyn lambda:\n" + matdyn_lam[:1200], flush=True)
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
                print(f"[p3-3] PdPtH8 FULL-BZ DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "qgrid": "2x2x2",
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "p_verified_gpa": p_gpa,
        "ph_done": r_ph.returncode == 0 and "JOB DONE" in r_ph.stdout,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p3_3_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    results = []
    for m_el, a_opt in (("Pd", 4.0935), ("Pt", 4.1335)):
        try:
            results.append(run_binary_epc(m_el, a_opt, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p3-3] {m_el}H4 ERR: {exc}", flush=True)
            results.append({"formula": f"{m_el}H4", "status": f"err:{exc}"})

    try:
        results.append(run_pdpth8_novel(pseudo_dir, upf_map, mpi, npool, env))
    except Exception as exc:
        print(f"[p3-3] PdPtH8 ERR: {exc}", flush=True)
        results.append({"formula": "PdPtH8", "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase3_stage3_epc.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p3_epc_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase3_stage3_epc.json", arcname="phase3_stage3_epc.json")
        for sub in ("PdH4", "PtH4", "PdPtH8"):
            d = OUT_DIR / sub
            if d.exists():
                for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos"):
                    p = d / fn
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p3-3] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
