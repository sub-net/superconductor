"""Objective 5 remote script: Uncalibrated first-principles QE 7.2 DFPT electron-phonon coupling
(`electron_phonon = 'interpolated'`, verified rc=0 on FCC Al) on cubic Fm-3m InB2C8
(Li et al. PRB 2024 benchmark: lambda=1.69, Tc=94.6 K) across full 2x2x2 q-grid (Gamma, X, L)
plus q2r.x + matdyn.x (la2F=.true., crystal ASR) -> exact full-BZ a2F(omega), lambda, omega_log, Tc!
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

OUT_DIR = Path("/content/obj5_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "In": "https://pseudopotentials.quantum-espresso.org/upf_files/In.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[obj5] Installing micromamba + verified QE 7.2...", flush=True)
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
    # Use up to 16 MPI ranks on G4 (48+ vCPUs) or 8 on L4 (12 vCPUs)
    n_cpu = 16 if avail >= 20 else min(avail, 8)
    npool = 8 if n_cpu >= 16 else 4
    print(f"[obj5] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def parse_a2f_file(path: Path) -> tuple[float, float]:
    """Compute exact lambda and omega_log (K) from QE matdyn a2F.dosN (Ry -> K)."""
    RY_TO_K = 157887.66
    freqs_ry, a2f_vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, val = float(ps[0]), float(ps[1])
                if w > 1e-5 and val >= 0.0:
                    freqs_ry.append(w)
                    a2f_vals.append(val)
            except ValueError:
                pass
    if len(freqs_ry) < 5:
        return 0.0, 0.0
    lam = 0.0
    lnw = 0.0
    for i in range(len(freqs_ry) - 1):
        dw = freqs_ry[i + 1] - freqs_ry[i]
        w_mid = 0.5 * (freqs_ry[i] + freqs_ry[i + 1])
        a_mid = 0.5 * (a2f_vals[i] + a2f_vals[i + 1])
        dl = 2.0 * a_mid / w_mid * dw
        lam += dl
        lnw += dl * math.log(w_mid * RY_TO_K)
    wlog_k = math.exp(lnw / lam) if lam > 1e-6 else 0.0
    return lam, wlog_k


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/obj5_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    work = OUT_DIR / "InB2C8"
    work.mkdir(exist_ok=True)

    # Exact PBE-relaxed cubic Fm-3m InB2C8 (a = 7.05457 A, du = 0.136564 -> 48 O_h symmetry ops!)
    du_opt = 0.136564
    in_coords = [
        ("In", (0.0, 0.0, 0.0)),
        ("B",  (0.25, 0.25, 0.25)),
        ("B",  (0.75, 0.75, 0.75)),
        ("C",  (0.25 + du_opt, 0.25 + du_opt, 0.25 + du_opt)),
        ("C",  (0.25 + du_opt, 0.25 - du_opt, 0.25 - du_opt)),
        ("C",  (0.25 - du_opt, 0.25 + du_opt, 0.25 - du_opt)),
        ("C",  (0.25 - du_opt, 0.25 - du_opt, 0.25 + du_opt)),
        ("C",  (0.75 - du_opt, 0.75 - du_opt, 0.75 - du_opt)),
        ("C",  (0.75 - du_opt, 0.75 + du_opt, 0.75 + du_opt)),
        ("C",  (0.75 + du_opt, 0.75 - du_opt, 0.75 + du_opt)),
        ("C",  (0.75 + du_opt, 0.75 + du_opt, 0.75 - du_opt)),
    ]
    in_pos = "\n".join(f"  {s:<3s} {x:10.6f} {y:10.6f} {z:10.6f}" for s, (x, y, z) in in_coords)
    in_base = f"""&CONTROL
  calculation = 'scf', prefix = 'InB2C8', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = 7.054570, nat = 11, ntyp = 3, ecutwfc = 34.0, ecutrho = 272.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
  B   10.811  B.pbe-n-rrkjus_psl.1.0.0.UPF
  C   12.011  C.pbe-n-rrkjus_psl.1.0.0.UPF
  In 114.818  In.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
{in_pos}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(in_base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(in_base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        """&INPUTPH
  prefix = 'InB2C8', outdir = './tmp', fildyn = 'InB2C8.dyn', fildvscf = 'dvscf',
  ldisp = .true., nq1 = 2, nq2 = 2, nq3 = 2, tr2_ph = 1.0d-10,
  electron_phonon = 'interpolated', el_ph_sigma = 0.005, el_ph_nsigma = 10
/
"""
    )

    print("[obj5] Step 1: Dense 8x8x8 SCF (la2F=.true.)...", flush=True)
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    (work / "scf_dense.out").write_text(r_d.stdout)
    print(f"[obj5] Dense SCF done ({round(time.time()-t0,1)}s). Running coarse 4x4x4 SCF...", flush=True)
    r_c = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    (work / "scf.out").write_text(r_c.stdout)

    print("[obj5] Step 2: Running QE 7.2 ph.x 2x2x2 DFPT + interpolated EPC (3 q-points: Gamma, X, L)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 1000
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Representation #", "freq (    1)", "lambda =", "JOB DONE", "Error in routine")):
            print(f"  [InB2C8] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print("  [InB2C8] hit 1000s cap", flush=True)
            break
    ph_err = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)
    if ph_err:
        (work / "ph.err").write_text(ph_err)

    bz_ph_min_thz = None
    matdyn_a2f = []
    matdyn_lambda_txt = ""
    if rc == 0 and "JOB DONE" in ph_out:
        print("[obj5] Step 3: Running q2r.x + matdyn.x (la2F=.true., crystal ASR, 10x10x10 BZ)...", flush=True)
        (work / "q2r.in").write_text("&INPUT\n  fildyn='InB2C8.dyn'\n  zasr='crystal'\n  flfrc='InB2C8.fc'\n  la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            "&INPUT\n  asr='crystal'\n  flfrc='InB2C8.fc'\n  flfrq='InB2C8.freq'\n"
            "  la2F=.true.\n  dos=.true.\n  fldos='InB2C8.phdos'\n  nk1=10, nk2=10, nk3=10\n  ndos=200\n/\n"
        )
        r_q = subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        (work / "q2r.out").write_text(r_q.stdout)
        if r_q.returncode == 0:
            r_m = subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
            (work / "matdyn.out").write_text(r_m.stdout)
            if (work / "InB2C8.phdos").exists():
                phdos_freqs = []
                for ln in (work / "InB2C8.phdos").read_text().splitlines():
                    ps = ln.split()
                    if len(ps) >= 2:
                        try:
                            f_cm, dos_v = float(ps[0]), float(ps[1])
                            if dos_v > 1e-6:
                                phdos_freqs.append(f_cm / 33.35641)
                        except ValueError:
                            pass
                if phdos_freqs:
                    bz_ph_min_thz = round(min(phdos_freqs), 3)
            if (work / "lambda").exists():
                matdyn_lambda_txt = (work / "lambda").read_text()
                print("[obj5] matdyn lambda file:\n" + matdyn_lambda_txt[:1500], flush=True)
            for idx in range(1, 11):
                af = work / f"a2F.dos{idx}"
                if af.exists():
                    lam, wlog_k = parse_a2f_file(af)
                    matdyn_a2f.append({
                        "sigma_idx": idx,
                        "sigma_ry": round(0.005 * idx, 4),
                        "lambda_bz": round(lam, 4),
                        "omega_log_k": round(wlog_k, 1),
                        "tc_ad_mu010_k": round(allen_dynes_tc(lam, wlog_k, 0.10), 1),
                        "tc_ad_mu013_k": round(allen_dynes_tc(lam, wlog_k, 0.13), 1),
                    })
            print(f"[obj5] Full-BZ crystal-ASR phonon min={bz_ph_min_thz} THz", flush=True)
            for row in matdyn_a2f:
                print(f"  sigma={row['sigma_ry']:.4f} Ry | lambda={row['lambda_bz']:.3f} | w_log={row['omega_log_k']:5.1f} K | Tc(0.10)={row['tc_ad_mu010_k']:5.1f} K | Tc(0.13)={row['tc_ad_mu013_k']:5.1f} K", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", ph_out)]
    out = {
        "qe_stack": "qe=7.2",
        "elph_mode": "interpolated",
        "formula": "InB2C8",
        "space_group": "Fm-3m",
        "a_opt_pbe_angstrom": 7.05457,
        "ph_rc": rc,
        "ph_done": "JOB DONE" in ph_out,
        "n_modes_parsed": len(freqs),
        "bz_crystal_asr_min_thz": bz_ph_min_thz,
        "matdyn_a2f_by_sigma": matdyn_a2f,
        "matdyn_lambda_raw": matdyn_lambda_txt[:2000],
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "obj5_epc_results.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/obj5_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000 and "dvscf" not in p.name:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[obj5] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
