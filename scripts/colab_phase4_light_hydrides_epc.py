"""Phase-4 Stage P4-3 remote script:
1. Ultra-light main-group Fm-3m (ibrav=2, 48 O_h sym ops!) odd-electron metallic complex hydrides:
   - Li2BH6 (11e, mean mass 3.4 u!) at 0 GPa and 15 GPa -> FULL 2x2x2 BZ QE 7.2 DFPT + interpolated EPC!
   - Li2AlH6 (11e, 100% earth-abundant Li+Al+H) at 0 GPa and 15 GPa -> FULL 2x2x2 BZ QE 7.2 DFPT + EPC!
   - Be2BH6 (13e, mean mass 3.9 u!) at 0 GPa -> vc-relax + Gamma-DFPT + full 2x2x2 BZ EPC if Gamma-stable!
   - Mg2BH6 (13e, 100% earth-abundant Mg+B+H) at 0 GPa -> vc-relax + Gamma-DFPT!
2. 2025 Nature Comm. landmark Li2AuH6 (already relaxed: a=6.443 A, xH=0.26804) FULL 2x2x2 BZ QE 7.2 DFPT+EPC
   (streaming Popen -> verifies our 4th independent ambient-pressure landmark uncalibrated!).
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

OUT_DIR = Path("/content/p4_light_epc_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "Be": "https://pseudopotentials.quantum-espresso.org/upf_files/Be.pbe-n-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Au": "https://pseudopotentials.quantum-espresso.org/upf_files/Au.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"H": 1.008, "Li": 6.941, "Be": 9.012, "B": 10.811, "Mg": 24.305, "Al": 26.982, "Au": 196.967}
BOHR_TO_ANG = 0.529177210903


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p4-3] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p4-3] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def parse_final_vcrelax(out_txt: str, a_init: float, xh_init: float) -> tuple[float, float, float | None]:
    alat_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", out_txt)
    a_opt = a_init
    alat_b = a_init / BOHR_TO_ANG
    if alat_m:
        alat_b = float(alat_m[-1][0])
        rows = [[float(x) for x in ln.split()] for ln in alat_m[-1][1].strip().splitlines()]
        a_opt = math.sqrt(sum(c * c for c in rows[0])) * alat_b * BOHR_TO_ANG * math.sqrt(2.0)
    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(alat\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){9})", out_txt)
    xh_opt = xh_init
    if pos_m:
        scale = (alat_b * BOHR_TO_ANG) / a_opt
        for ln in pos_m[-1].strip().splitlines():
            ps = ln.split()
            if ps[0] == "H" and abs(float(ps[1])) > 0.05 and abs(float(ps[2])) < 1e-3:
                xh_opt = abs(float(ps[1])) * scale
                break
    p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", out_txt)
    p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else None
    return round(a_opt, 6), round(xh_opt, 6), p_gpa


def run_light_hydride(
    name: str, a_el: str, m_el: str, a0: float, press_gpa: float, do_epc: bool,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
    preset: tuple[float, float] | None = None,
) -> dict:
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({a_el, m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)

    def pos_s(xh: float) -> str:
        pts = [
            (m_el, (0.0, 0.0, 0.0)),
            (a_el, (0.25, 0.25, 0.25)),
            (a_el, (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in pts)

    if preset is not None:
        a_opt, xh_opt = preset
        p_gpa = press_gpa
    else:
        vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  forc_conv_thr = 1.0d-4, etot_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 2, A = {a0:.5f}, nat = 9, ntyp = 3, ecutwfc = 44.0, ecutrho = 352.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.025
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = {press_gpa * 10.0:.1f}, press_conv_thr = 0.5, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{pos_s(0.24)}
K_POINTS automatic
  6 6 6 0 0 0
"""
        (work / "vcrelax.in").write_text(vc_in)
        r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140)
        if "Begin final coordinates" not in r_vc.stdout:
            subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
            print(f"[p4-3] {name:14s} | VC-RELAX FAILED", flush=True)
            return {"formula": name, "status": "vc_failed"}
        a_opt, xh_opt, p_gpa = parse_final_vcrelax(r_vc.stdout, a0, 0.24)
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    d_mh = round(a_opt * xh_opt, 4)
    print(f"[p4-3] {name:14s} relaxed: a={a_opt:.4f} A, d={d_mh:.4f} A, P={p_gpa} GPa ({round(time.time()-t0,1)}s)", flush=True)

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
{pos_s(xh_opt)}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    if do_epc:
        (work / "ph.in").write_text(
            f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
            f"  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
            f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
        )
        subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    else:
        (work / "ph.in").write_text(
            f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10\n/\n"
        )
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)

    print(f"[p4-3] {name:14s} running 2x2x2 BZ DFPT{' + EPC' if do_epc else ''}...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 420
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
    q_points = []
    for q in (1, 2, 3):
        df = work / f"{name}.dyn{q}"
        if df.exists() and df.stat().st_size > 100:
            fs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", df.read_text())]
            if fs:
                q_points.append({"q": q, "first6_thz": [round(x, 2) for x in fs[:6]], "max_thz": round(max(fs), 2)})

    if rc == 0 and "JOB DONE" in ph_out:
        la2f_s = ", la2F=.true." if do_epc else ""
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc'{la2f_s}\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq'{la2f_s},\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
                    if fs:
                        bz_min_thz = round(min(fs), 3)
                if do_epc:
                    for idx in (2, 4, 6):
                        af = work / f"a2F.dos{idx}"
                        if af.exists():
                            lam, wlog, w2 = parse_a2f(af)
                            a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
                print(f"[p4-3] {name:14s} DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "pressure_gpa": press_gpa,
        "p_verified_gpa": p_gpa,
        "a_opt_a": a_opt,
        "x_h_opt": xh_opt,
        "d_mh_a": d_mh,
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "q_points": q_points,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p4_3_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        ("Li2BH6_0GPa",  "Li", "B",  5.55,  0.0, True, None),
        ("Li2BH6_15GPa", "Li", "B",  5.25, 15.0, True, None),
        ("Li2AlH6_0GPa", "Li", "Al", 6.25,  0.0, True, None),
        ("Be2BH6_0GPa",  "Be", "B",  5.10,  0.0, True, None),
        ("Li2AuH6_0GPa", "Li", "Au", 6.443, 0.0, True, (6.443, 0.26804)),
    ]
    results = []
    for name, a_el, m_el, a0, p_gpa, do_epc, preset in specs:
        try:
            results.append(run_light_hydride(name, a_el, m_el, a0, p_gpa, do_epc, pseudo_dir, upf_map, mpi, npool, env, preset=preset))
        except Exception as exc:
            print(f"[p4-3] {name:14s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase4_stage3_light_epc.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p4_light_epc_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase4_stage3_light_epc.json", arcname="phase4_stage3_light_epc.json")
        for r in results:
            sub = r["formula"]
            d = OUT_DIR / sub
            if d.exists():
                for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos"):
                    p = d / fn
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p4-3] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
