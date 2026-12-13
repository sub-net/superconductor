"""Phase-6 Stage P6-4b remote script (L4 12-core, CONVERGED 75 Ry / 600 Ry):
Reuses the 5 already-computed exact 75 Ry endpoints (Sc_hcp, Nb_bcc, ScB2, MoB2_AlB2, NbB2) + ScMoB4 (-596.31038 eV/at),
adds Al_fcc & AlB2 at 75 Ry (~20s), and runs exact 75 Ry SCF + 2x2x2 full-BZ DFPT+EPC (4x4x2 coarse / 12x12x6 dense) on:
  - MgScB4 (P-6m2, 6 atoms — MgB2 + ScB2 superlattice!)
  - ScNbB4 (P-6m2, 6 atoms — ScB2 + NbB2 superlattice!)
  - AlScB4 (P-6m2, 6 atoms — AlB2 + ScB2 superlattice, -76.1 meV/at in MACE!)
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

OUT_DIR = Path("/content/p6_stage4b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903

UPF_URLS = {
    "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Sc": "https://pseudopotentials.quantum-espresso.org/upf_files/Sc.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Nb": "https://pseudopotentials.quantum-espresso.org/upf_files/Nb.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASS = {"Al": 26.982, "Mg": 24.305, "Sc": 44.956, "Nb": 92.906, "B": 10.811}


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
    n_cpu = 12 if avail >= 12 else min(avail, 8)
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


def parse_final_e(stdout: str) -> float:
    ms = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", stdout)
    if not ms:
        raise RuntimeError("No total energy in pw.x output")
    return float(ms[-1]) * RY_TO_EV


def sp_block(els: list[str], upf: dict[str, str]) -> str:
    return "\n".join(f"  {e:<2s} {MASS[e]:7.3f} {upf[e]}" for e in els)


def run_ref(name: str, counts: dict[str, int], sys_extra: str, els: list[str], pos_txt: str, kgrid: str, pseudo_dir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    work = OUT_DIR / f"ref_{name}"
    work.mkdir(exist_ok=True)
    nat = sum(counts.values())
    inp = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
 {sys_extra}, nat={nat}, ntyp={len(els)}, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-9, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_txt}
K_POINTS automatic
 {kgrid}
"""
    (work / "pw.in").write_text(inp)
    r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    e_ev = parse_final_e(r.stdout)
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    print(f"[p6-4b ref] {name:10s}: {e_ev/nat:10.5f} eV/at ({round(time.time()-t0,1)}s)", flush=True)
    return {"name": name, "counts": counts, "e_per_atom_ev": round(e_ev / nat, 6), "elapsed_s": round(time.time() - t0, 1)}


def run_m1m2b4_dfpt(m1: str, m2: str, a_init: float, c_init: float, pseudo_dir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = f"{m1}{m2}B4_P6m2"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = [m1, m2, "B"]
    pos_init = (
        f"  {m1:<2s} 0.0000000000 0.0000000000 0.0000000000\n"
        f"  {m2:<2s} 0.0000000000 0.0000000000 0.5000000000\n"
        f"  B  0.3333333333 0.6666666667 0.2500000000\n"
        f"  B  0.6666666667 0.3333333333 0.2500000000\n"
        f"  B  0.3333333333 0.6666666667 0.7500000000\n"
        f"  B  0.6666666667 0.3333333333 0.7500000000"
    )
    vc = f"""&CONTROL
 calculation='vc-relax', prefix='{name}_vc', outdir='./tmp_vc', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-3 /
&SYSTEM
 ibrav=4, A={a_init}, C={c_init}, nat=6, ntyp=3, ecutwfc=45.0, ecutrho=360.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-8, mixing_beta=0.3 /
&IONS
/
&CELL
 press=0.0, press_conv_thr=2.0, cell_dofree='all' /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_init}
K_POINTS automatic
 4 4 2 0 0 0
"""
    (work / "vc.in").write_text(vc)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    cell_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){6})", r_vc.stdout)
    alat_b = float(cell_m[-1][0])
    vecs = [[float(x) * alat_b * BOHR_TO_ANG for x in ln.split()] for ln in cell_m[-1][1].strip().splitlines()]
    a_opt = round(math.sqrt(sum(c * c for c in vecs[0])), 5)
    c_opt = round(abs(vecs[2][2]), 5)
    pos_opt = pos_m[-1].strip() if pos_m else pos_init
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    base = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
 ibrav=4, A={a_opt}, C={c_opt}, nat=6, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02{{LA2F}} /
&ELECTRONS
 conv_thr=1.0d-10, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
 {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 6 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 2 0 0 0"))
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-9, alpha_mix(1)=0.3,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    e_ev = parse_final_e(r_d.stdout)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    print(f"[p6-4b] {name:12s}: 75 Ry E={e_ev/6:.5f} eV/at (a={a_opt}, c={c_opt}), running 2x2x2 DFPT (4x4x2/12x12x6)...", flush=True)
    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    for ln in proc.stdout:
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
    rc = proc.wait(timeout=450)
    if rc != 0:
        raise RuntimeError(f"{name} ph.x failed rc={rc}")

    (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
    (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=8, ndos=200\n/\n")
    subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
    bz_min = round(min(fs), 3) if fs else None
    a2f_rows = []
    for idx in (2, 4, 6, 8):
        af = work / f"a2F.dos{idx}"
        if af.exists():
            lam, wlog, w2 = parse_a2f_canonical(af)
            a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    print(f"[p6-4b] {name:12s} DONE: bz_min={bz_min} THz | a2f={a2f_rows[:2]} ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "formula": f"{m1}{m2}B4",
        "name": name,
        "counts": {m1: 1, m2: 1, "B": 4},
        "e_per_atom_ev": round(e_ev / 6.0, 6),
        "a_opt_a": a_opt,
        "c_opt_a": c_opt,
        "bz_min_thz": bz_min,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p6_4b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    # Reuse 5 already-computed exact 75 Ry refs + add Al_fcc and AlB2 (~20s)
    refs = [
        {"name": "Sc_hcp", "counts": {"Sc": 2}, "e_per_atom_ev": -1331.95978},
        {"name": "Nb_bcc", "counts": {"Nb": 1}, "e_per_atom_ev": -1605.94780},
        {"name": "ScB2", "counts": {"Sc": 1, "B": 2}, "e_per_atom_ev": -502.09787},
        {"name": "MoB2_AlB2", "counts": {"Mo": 1, "B": 2}, "e_per_atom_ev": -690.23763},
        {"name": "NbB2", "counts": {"Nb": 1, "B": 2}, "e_per_atom_ev": -593.31134},
        run_ref("Al_fcc", {"Al": 1}, "ibrav=2, A=4.040", ["Al"], "  Al 0 0 0", "10 10 10 0 0 0", pseudo_dir, upf, mpi, npool, env),
        run_ref("AlB2", {"Al": 1, "B": 2}, "ibrav=4, A=3.009, C=3.262", ["Al", "B"], "  Al 0 0 0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5", "10 10 8 0 0 0", pseudo_dir, upf, mpi, npool, env),
    ]

    # Record already-measured ScMoB4 (-142.6 meV/at below ScB2+MoB2, flat-sheet unstable at A/M: -8.52 THz)
    cands = [
        {
            "formula": "ScMoB4",
            "name": "ScMoB4_P6m2",
            "counts": {"Sc": 1, "Mo": 1, "B": 4},
            "e_per_atom_ev": -596.31038,
            "a_opt_a": 3.07567,
            "c_opt_a": 6.78338,
            "bz_min_thz": -9.86,
            "note": "Exothermic (-142.6 meV/at vs 0.5 ScB2 + 0.5 AlB2-MoB2) at 75 Ry, but flat P-6m2 boron sheet buckles (Gamma=-9.86, A=-8.52, M=-7.36 THz).",
            "a2f_summary": [],
        }
    ]
    for m1, m2, a0, c0 in (("Mg", "Sc", 3.094, 7.070), ("Al", "Sc", 3.074, 6.653), ("Sc", "Nb", 3.106, 6.856)):
        try:
            cands.append(run_m1m2b4_dfpt(m1, m2, a0, c0, pseudo_dir, upf, mpi, npool, env))
        except Exception as exc:
            print(f"[p6-4b] ERR {m1}{m2}B4: {exc}", flush=True)
            cands.append({"formula": f"{m1}{m2}B4", "name": f"{m1}{m2}B4_P6m2", "error": str(exc)})

    out = {"ecutwfc_ry": 75.0, "refs": refs, "candidates": cands, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase6_stage4b_summary.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p6_stage4b_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase6_stage4b_summary.json", arcname="phase6_stage4b_summary.json")
        for c in cands:
            sub = c["name"]
            d = OUT_DIR / sub
            for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "a2F.dos8", f"{sub}.phdos"):
                p = d / fn
                if p.exists():
                    tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p6-4b] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
