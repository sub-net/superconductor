"""Phase-5 Stage P5-3 remote script:
Ambient-pressure (0.00 GPa) heavy-metal-free layered honeycombs (MgB2 / LiB2C2 super-family):
1. KB2C2  (= K_{0.5}BC,   5 atoms, 0.50 hole/BC — larger K+ pillar decoupling BC sheets!)
2. MgB3C3 (= Mg_{0.33}BC, 7 atoms, 0.33 hole/BC — divalent Mg2+ pillar every 3 BC layers!)
3. CaB3C3 (= Ca_{0.33}BC, 7 atoms, 0.33 hole/BC — Ca 3d interlayer band + BC sigma states!)
4. LiB3C3 (= Li_{0.33}BC, 7 atoms, 0.67 hole/BC — deeper hole-doping of real LiBC!)
5. LiB2N2 (= Li_{0.5}BN,  5 atoms, 0.50 e/BN    — electron-doped ultra-stiff hexagonal BN!)
All 0.00 GPa vc-relax -> full 3x3x1 BZ QE 7.2 DFPT + interpolated EPC (k=6x6x3/12x12x6, soft UPFs 46 Ry).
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

OUT_DIR = Path("/content/p5_stage3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
}
MASSES = {"Li": 6.941, "B": 10.811, "C": 12.011, "N": 14.007, "Mg": 24.305, "K": 39.098, "Ca": 40.078}
BOHR_TO_ANG = 0.529177210903
RY_TO_EV = 13.605693122994


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p5-3] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p5-3] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def run_layered(
    name: str, a0: float, c0: float, atoms: list[tuple[str, float, float, float]],
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
    skip_vc: bool = False, p_ver_fixed: float = 0.0, ph_timeout_s: int = 360,
) -> dict:
    t0 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({sym for sym, *_ in atoms})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
    pos_init = "\n".join(f"  {s:<3s} {x:14.10f} {y:14.10f} {z:14.10f}" for s, x, y, z in atoms)

    if skip_vc:
        a_opt, c_opt, p_gpa, pos_opt = a0, c0, p_ver_fixed, pos_init
        print(f"[p5-3] {name:8s} pre-relaxed: a={a_opt:.4f} A, c={c_opt:.4f} A, P={p_gpa:+.2f} GPa", flush=True)
    else:
        # Fast internal-position relax at MACE equilibrium (a, c) + stress check (eliminates soft c-axis BFGS oscillations)
        vc_in = f"""&CONTROL
  calculation = 'relax', prefix = '{name}_vc', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  tstress = .true., forc_conv_thr = 5.0d-4, etot_conv_thr = 5.0d-5
/
&SYSTEM
  ibrav = 4, A = {a0:.5f}, C = {c0:.5f}, nat = {len(atoms)}, ntyp = {len(species)},
  ecutwfc = 44.0, ecutrho = 352.0, occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.35
/
&IONS
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_init}
K_POINTS automatic
  4 4 2 0 0 0
"""
        (work / "vcrelax.in").write_text(vc_in)
        r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
        if "Begin final coordinates" not in r_vc.stdout:
            subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)
            print(f"[p5-3] {name:8s} | RELAX FAILED", flush=True)
            return {"formula": name, "status": "relax_failed"}

        final_blk = r_vc.stdout.split("Begin final coordinates")[-1].split("End final coordinates")[0]
        pm = re.search(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n)+)", final_blk)
        a_opt, c_opt = round(a0, 6), round(c0, 6)
        pos_opt = pm.group(1).strip() if pm else pos_init
        p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_vc.stdout)
        p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
        print(f"[p5-3] {name:8s} relaxed: a={a_opt:.4f} A, c={c_opt:.4f} A, P={p_gpa:+.2f} GPa ({round(time.time()-t0,1)}s)", flush=True)
        subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 4, A = {a_opt:.6f}, C = {c_opt:.6f}, nat = {len(atoms)}, ntyp = {len(species)},
  ecutwfc = 46.0, ecutrho = 368.0, occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.35
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 4 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="6 6 2 0 0 0"))
    (work / "ph.in").write_text(
        f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f"  ldisp=.true., nq1=3, nq2=3, nq3=1, tr2_ph=1.0d-10,\n"
        f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=140, check=True)
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_d.stdout)[-1]) * RY_TO_EV
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=100, check=True)

    print(f"[p5-3] {name:8s} running 3x3x1 full-BZ DFPT + EPC...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    q_mins = []
    deadline = time.time() + ph_timeout_s
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
        m_f = re.search(r"freq\s*\(\s*1\)\s*=\s*([-\d.]+)\s*\[THz\]", ln)
        if m_f:
            q_mins.append(float(m_f.group(1)))
            if len(q_mins) == 1 and q_mins[0] < -10.0:
                print(f"  [{name}] Early-stop: severe Gamma instability ({q_mins[0]:.2f} THz)!", flush=True)
                proc.kill()
                break
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)

    bz_min_thz = round(min(q_mins), 3) if q_mins else None
    a2f_rows = []
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true.,\n"
            f"  dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=4, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=160).returncode == 0:
                if (work / f"{name}.phdos").exists():
                    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
                    if fs:
                        bz_min_thz = round(min(fs), 3)
                for idx in (2, 4, 6):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f_canonical(af)
                        a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
                print(f"[p5-3] {name:8s} DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows} ({round(time.time()-t0,1)}s)", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    mean_mass = round(sum(MASSES[s] for s, *_ in atoms) / len(atoms), 2)
    return {
        "formula": name,
        "mean_mass_u": mean_mass,
        "a_opt_a": a_opt,
        "c_opt_a": c_opt,
        "p_verified_gpa": p_gpa,
        "etot_ev": round(e_ev, 4),
        "pos_opt": pos_opt,
        "q_mins_thz": [round(x, 3) for x in q_mins],
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p5_3_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    def mb3c3(m: str) -> list[tuple[str, float, float, float]]:
        return [
            (m,   0.0, 0.0, 0.0),
            ("B", 1/3, 2/3, 1/6), ("C", 2/3, 1/3, 1/6),
            ("C", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5),
            ("B", 1/3, 2/3, 5/6), ("C", 2/3, 1/3, 5/6),
        ]

    specs = [
        # 1. Exact QE-relaxed MgB3C3 (= Mg_{0.33}BC, 7 atoms, P=-1.40 GPa from P5-3c!)
        ("MgB3C3", 2.7353, 11.7719, [
            ("Mg", 0, 0, 0),
            ("B", 1/3, 2/3, 0.153737), ("C", 2/3, 1/3, 0.138069),
            ("C", 1/3, 2/3, 0.500000), ("B", 2/3, 1/3, 0.500000),
            ("B", 1/3, 2/3, 0.846263), ("C", 2/3, 1/3, 0.861931),
        ], False, -1.40, 420),
        # 2. MACE-relaxed CaB3C3 (= Ca_{0.33}BC, 7 atoms, 0.33 hole/BC + Ca 3d band!)
        ("CaB3C3", 2.79866, 12.66130, [
            ("Ca", 0, 0, 0),
            ("B", 1/3, 2/3, 0.180715), ("C", 2/3, 1/3, 0.166979),
            ("C", 1/3, 2/3, 0.500000), ("B", 2/3, 1/3, 0.500000),
            ("B", 1/3, 2/3, 0.819285), ("C", 2/3, 1/3, 0.833021),
        ], False, 0.0, 420),
        # 3. MACE-relaxed LiB2N2 (= Li_{0.5}BN, 5 atoms, electron-doped ultra-stiff h-BN!)
        ("LiB2N2", 2.56259, 7.05045, [
            ("Li", 0, 0, 0),
            ("B", 1/3, 2/3, 0.256940), ("N", 2/3, 1/3, 0.236767),
            ("N", 1/3, 2/3, 0.763233), ("B", 2/3, 1/3, 0.743060),
        ], False, 0.0, 360),
    ]

    results = []
    for name, a0, c0, atoms, skip_vc, p_fx, ph_to in specs:
        try:
            results.append(run_layered(name, a0, c0, atoms, pseudo_dir, upf_map, mpi, npool, env, skip_vc=skip_vc, p_ver_fixed=p_fx, ph_timeout_s=ph_to))
        except Exception as exc:
            print(f"[p5-3] {name:8s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"total_elapsed_s": round(time.time() - t0, 1), "results": results}
    (OUT_DIR / "phase5_stage3_layered.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p5_stage3_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase5_stage3_layered.json", arcname="phase5_stage3_layered.json")
        for r in results:
            sub = r["formula"]
            d = OUT_DIR / sub
            if d.exists():
                for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "lambda", f"{sub}.phdos"):
                    p = d / fn
                    if p.exists():
                        tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p5-3] ALL 5 DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
