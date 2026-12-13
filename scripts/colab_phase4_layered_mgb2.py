"""Phase-4 Stage P4-5c remote script (fast pre-relaxed full-BZ QE 7.2 DFPT + a2F):
Uses exact QE-7.2 0-GPa vc-relaxed hexagonal (ibrav=4) parameters obtained in Stage P4-5/5b:
1. MgB2   (a=3.0830 A, c=3.4639 A, P=-0.28 GPa) -> 39 K real lab 1 atm benchmark!
2. LiB2   (a=2.9775 A, c=3.3473 A, P=+0.13 GPa) -> ultra-light hole-doped MgB2 twin (bz_min=+0.260 THz!)
3. BeB2   (a=2.9182 A, c=2.9203 A, P=+0.00 GPa) -> ultra-light isoelectronic MgB2 twin
4. LiB2C2 (a=2.7121 A, c=6.5653 A, P=-0.55 GPa) -> ordered Li_{0.5}BC (Rosner PRL 2002 ~100 K target!)
(Note: BeBC bz_min=-11.21 THz and MgB2H Gamma=-38.23 THz already proven unstable in P4-5/5b.)
"""

from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p4_layered_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "Be": "https://pseudopotentials.quantum-espresso.org/upf_files/Be.pbe-n-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"Li": 6.941, "Be": 9.012, "B": 10.811, "C": 12.011, "Mg": 24.305}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p4-5c] Installing micromamba + verified QE 7.2...", flush=True)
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
    npool = 4 if n_cpu >= 8 else (2 if n_cpu >= 2 else 1)
    print(f"[p4-5c] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


def run_hex_epc(
    name: str, a_opt: float, c_opt: float, p_ver: float,
    atoms: list[tuple[str, float, float, float]],
    k_dense: str, k_coarse: str, qgrid: tuple[int, int, int], ph_timeout_s: int,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({sym for sym, *_ in atoms})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    pos_opt = "\n".join(f"  {s:<3s} {x:14.10f} {y:14.10f} {z:14.10f}" for s, x, y, z in atoms)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 4, A = {a_opt:.6f}, C = {c_opt:.6f}, nat = {len(atoms)}, ntyp = {len(species)},
  ecutwfc = 46.0, ecutrho = 368.0, occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID=k_dense))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID=k_coarse))
    nq1, nq2, nq3 = qgrid
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1={nq1}, nq2={nq2}, nq3={nq3}, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p4-5c] {name:8s} running {nq1}x{nq2}x{nq3} full-BZ DFPT + EPC (k={k_coarse[:5]}/{k_dense[:7]})...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + ph_timeout_s
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE", "Error in routine")):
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
            f"  dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=8, ndos=200\n/\n"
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
                        a2f_rows.append({
                            "sigma_ry": round(0.005 * idx, 4),
                            "lambda": round(lam, 4),
                            "omega_log_k": round(wlog, 1),
                            "omega_2_k": round(w2, 1),
                            "tc_ad_010_k": round(allen_dynes_tc(lam, wlog, 0.10), 1),
                        })
                print(f"[p4-5c] {name:8s} DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    return {
        "formula": name,
        "a_opt_a": a_opt,
        "c_opt_a": c_opt,
        "p_verified_gpa": p_ver,
        "qgrid": f"{nq1}x{nq2}x{nq3}",
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p4_5c_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    specs = [
        # 1. Real 39 K ambient-pressure lab benchmark: MgB2
        ("MgB2", 3.0830, 3.4639, -0.28, [
            ("Mg", 0.0, 0.0, 0.0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5),
        ], "18 18 12 0 0 0", "9 9 6 0 0 0", (3, 3, 2), 460),
        # 2. Novel ultra-light hole-doped MgB2 twin: LiB2 (bz_min=+0.260 THz!)
        ("LiB2", 2.9775, 3.3473, 0.13, [
            ("Li", 0.0, 0.0, 0.0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5),
        ], "18 18 12 0 0 0", "9 9 6 0 0 0", (3, 3, 2), 300),
        # 3. Novel ultra-light isoelectronic MgB2 twin: BeB2
        ("BeB2", 2.9182, 2.9203, 0.00, [
            ("Be", 0.0, 0.0, 0.0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5),
        ], "18 18 12 0 0 0", "9 9 6 0 0 0", (3, 3, 2), 280),
        # 4. Ordered Li_{0.5}BC = LiB2C2 (5 atoms, pre-relaxed a=2.7121, c=6.5653 A, P=-0.55 GPa)
        ("LiB2C2", 2.7121, 6.5653, -0.55, [
            ("Li", 0.0, 0.0, 0.0),
            ("B", 1/3, 2/3, 0.25), ("C", 2/3, 1/3, 0.25),
            ("C", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75),
        ], "12 12 6 0 0 0", "6 6 3 0 0 0", (3, 3, 1), 320),
    ]

    results = []
    for name, a_opt, c_opt, p_ver, atoms, kd, kc, qg, to_s in specs:
        try:
            results.append(run_hex_epc(name, a_opt, c_opt, p_ver, atoms, kd, kc, qg, to_s, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p4-5c] {name:8s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase4_stage5_layered.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p4_layered_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase4_stage5_layered.json", arcname="phase4_stage5_layered.json")
        for r in results:
            sub = r["formula"]
            d = OUT_DIR / sub
            if d.exists():
                for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos"):
                    p = d / fn
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p4-5c] ALL 4 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
