"""Phase-6 Stage P6-4b remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry):
1) Exact 75 Ry competing-phase reference energies for (Sc, Mo, Nb, Mg)-B true convex hulls (Sc, Nb, ScB2, MoB2, NbB2, MoB).
2) Exact 75 Ry vc-relax + full-BZ DFPT + interpolated EPC on our Stage P6-3 MACE near-hull AlB2 superlattice winners:
   - ScMoB4 (P-6m2, 6 atoms, MACE E_hull = -59.6 meV/at below 0.5 ScB2 + 0.5 MoB2!)
   - MgScB4 (P-6m2, 6 atoms, MACE E_hull = -28.5 meV/at below 0.5 MgB2 + 0.5 ScB2!)
   - ScNbB4 (P-6m2, 6 atoms, MACE E_hull = -31.1 meV/at below 0.5 ScB2 + 0.5 NbB2!)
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
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Sc": "https://pseudopotentials.quantum-espresso.org/upf_files/Sc.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Mo": "https://pseudopotentials.quantum-espresso.org/upf_files/Mo.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Nb": "https://pseudopotentials.quantum-espresso.org/upf_files/Nb.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASS = {"Mg": 24.305, "Sc": 44.956, "Mo": 95.95, "Nb": 92.906, "B": 10.811}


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
    n_cpu = 16 if avail >= 20 else min(avail, 8)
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
 calculation='vc-relax', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 {sys_extra}, nat={nat}, ntyp={len(els)}, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-10 /
&IONS
/
&CELL
 press=0.0, press_conv_thr=0.5, cell_dofree='ibrav' /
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
 calculation='vc-relax', prefix='{name}_vc', outdir='./tmp_vc', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 ibrav=4, A={a_init}, C={c_init}, nat=6, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-10 /
&IONS
/
&CELL
 press=0.0, press_conv_thr=0.5, cell_dofree='ibrav' /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_init}
K_POINTS automatic
 8 8 4 0 0 0
"""
    (work / "vc.in").write_text(vc)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    e_ev = parse_final_e(r_vc.stdout)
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
 conv_thr=1.0d-10 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
 {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="16 16 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="8 8 4 0 0 0"))
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=420, check=True)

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
    print(f"[p6-4b] {name:12s}: E={e_ev/6:.5f} eV/at | a={a_opt}, c={c_opt} | bz_min={bz_min} THz | a2f={a2f_rows[:2]} ({round(time.time()-t0,1)}s)", flush=True)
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

    # 1. Exact 75 Ry binary boride + elemental references
    refs = [
        run_ref("Sc_hcp", {"Sc": 2}, "ibrav=4, A=3.31, C=5.27", ["Sc"], "  Sc 0.3333333333 0.6666666667 0.25\n  Sc 0.6666666667 0.3333333333 0.75", "10 10 6 0 0 0", pseudo_dir, upf, mpi, npool, env),
        run_ref("Nb_bcc", {"Nb": 1}, "ibrav=3, A=3.31", ["Nb"], "  Nb 0 0 0", "10 10 10 0 0 0", pseudo_dir, upf, mpi, npool, env),
        run_ref("ScB2", {"Sc": 1, "B": 2}, "ibrav=4, A=3.148, C=3.516", ["Sc", "B"], "  Sc 0 0 0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5", "10 10 8 0 0 0", pseudo_dir, upf, mpi, npool, env),
        run_ref("MoB2_AlB2", {"Mo": 1, "B": 2}, "ibrav=4, A=3.040, C=3.070", ["Mo", "B"], "  Mo 0 0 0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5", "10 10 8 0 0 0", pseudo_dir, upf, mpi, npool, env),
        run_ref("NbB2", {"Nb": 1, "B": 2}, "ibrav=4, A=3.112, C=3.264", ["Nb", "B"], "  Nb 0 0 0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5", "10 10 8 0 0 0", pseudo_dir, upf, mpi, npool, env),
    ]

    # 2. Full-BZ 75 Ry DFPT + EPC on ScMoB4, MgScB4, ScNbB4
    cands = [
        run_m1m2b4_dfpt("Sc", "Mo", 3.091, 6.695, pseudo_dir, upf, mpi, npool, env),
        run_m1m2b4_dfpt("Mg", "Sc", 3.094, 7.070, pseudo_dir, upf, mpi, npool, env),
        run_m1m2b4_dfpt("Sc", "Nb", 3.106, 6.856, pseudo_dir, upf, mpi, npool, env),
    ]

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
