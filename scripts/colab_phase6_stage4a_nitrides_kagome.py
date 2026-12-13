"""Phase-6 Stage P6-4a remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry):
1) Exact 75 Ry competing-phase reference energies for (Li, Na, K)-Mo-N and Ca-Rh-B true convex hulls.
2) Exact 75 Ry vc-relax + full-BZ DFPT + interpolated EPC on genuinely on/near-hull ambient-pressure targets:
   - LiMoN2 (R3m, 4 atoms — Marques 2024 #1 non-hydride benchmark, ordered Tc ~ 38 K)
   - NaMoN2 (R3m, 4 atoms — sterically larger Na+ spacer to suppress Li/Mo anti-site disorder!)
   - KMoN2  (R3m, 4 atoms — large K+ spacer to block anti-site mixing!)
   - CaRh3B2 (P6/mmm, 6 atoms — synthesized kagome Rh boride ground state, flat-band check!)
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

OUT_DIR = Path("/content/p6_stage4a_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903

UPF_URLS = {
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Mo": "https://pseudopotentials.quantum-espresso.org/upf_files/Mo.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Rh": "https://pseudopotentials.quantum-espresso.org/upf_files/Rh.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
}
MASS = {"Li": 6.941, "Na": 22.990, "K": 39.098, "Mo": 95.95, "N": 14.007, "Ca": 40.078, "Rh": 102.905, "B": 10.811}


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


def run_ref_relax(
    name: str,
    formula_counts: dict[str, int],
    sys_extra: str,
    els: list[str],
    pos_kind: str,
    pos_txt: str,
    kgrid: str,
    calc: str,
    pseudo_dir: Path,
    upf: dict[str, str],
    mpi,
    npool,
    env,
    cell_extra: str = "",
) -> dict:
    t0 = time.time()
    work = OUT_DIR / f"ref_{name}"
    work.mkdir(exist_ok=True)
    nat = sum(formula_counts.values())
    ions_cell = "&IONS\n/\n" + ("&CELL\n press=0.0, press_conv_thr=0.5, cell_dofree='ibrav' /\n" if calc == "vc-relax" else "")
    inp = f"""&CONTROL
 calculation='{calc}', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 {sys_extra}, nat={nat}, ntyp={len(els)}, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-10 /
{ions_cell}ATOMIC_SPECIES
{sp_block(els, upf)}
{cell_extra}ATOMIC_POSITIONS {pos_kind}
{pos_txt}
K_POINTS automatic
 {kgrid}
"""
    (work / "pw.in").write_text(inp)
    r = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"Ref {name} failed: {(r.stdout + r.stderr)[-500:]}")
    e_ev = parse_final_e(r.stdout)
    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    print(f"[p6-4a ref] {name:12s}: {e_ev/nat:10.5f} eV/at ({round(time.time()-t0,1)}s)", flush=True)
    return {"name": name, "counts": formula_counts, "e_per_atom_ev": round(e_ev / nat, 6), "elapsed_s": round(time.time() - t0, 1)}


def run_amon2_dfpt(alkali: str, a_hex: float, c_hex: float, pseudo_dir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = f"{alkali}MoN2_R3m"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = [alkali, "Mo", "N"]
    a_r = math.sqrt(a_hex * a_hex / 3.0 + c_hex * c_hex / 9.0)
    cos_ab = (c_hex * c_hex / 9.0 - a_hex * a_hex / 6.0) / (a_r * a_r)
    pos_init = (
        f"  Mo     0.000000 0.000000 0.000000\n"
        f"  {alkali:<2s}     0.166667 0.166667 0.166667\n"
        f"  N      0.748000 0.748000 0.748000\n"
        f"  N      0.585000 0.585000 0.585000"
    )
    vc = f"""&CONTROL
 calculation='vc-relax', prefix='{name}_vc', outdir='./tmp_vc', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 ibrav=5, A={a_r:.6f}, cosAB={cos_ab:.8f}, nat=4, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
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
 8 8 8 0 0 0
"""
    (work / "vc.in").write_text(vc)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240)
    if r_vc.returncode != 0:
        raise RuntimeError(f"{name} vc-relax failed: {(r_vc.stdout + r_vc.stderr)[-600:]}")
    e_ev = parse_final_e(r_vc.stdout)
    # Extract relaxed trigonal cell & crystal positions
    cell_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    pos_m = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){4})", r_vc.stdout)
    alat_b = float(cell_m[-1][0])
    vecs = [[float(x) * alat_b * BOHR_TO_ANG for x in ln.split()] for ln in cell_m[-1][1].strip().splitlines()]
    v1, v2 = vecs[0], vecs[1]
    a_r_opt = math.sqrt(sum(c * c for c in v1))
    cos_opt = sum(v1[i] * v2[i] for i in range(3)) / (a_r_opt * a_r_opt)
    a_hex_opt = math.sqrt(2.0 * a_r_opt * a_r_opt * (1.0 - cos_opt))
    c_hex_opt = math.sqrt(3.0 * a_r_opt * a_r_opt * (1.0 + 2.0 * cos_opt))
    pos_opt = pos_m[-1].strip()
    subprocess.run(["rm", "-rf", str(work / "tmp_vc")], check=False)

    base = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /
&SYSTEM
 ibrav=5, A={a_r_opt:.6f}, cosAB={cos_opt:.8f}, nat=4, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02{{LA2F}} /
&ELECTRONS
 conv_thr=1.0d-10 /
ATOMIC_SPECIES
{sp_block(els, upf)}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
 {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="16 16 16 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="8 8 8 0 0 0"))
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=360)
    if r_ph.returncode != 0:
        raise RuntimeError(f"{name} ph.x failed: {(r_ph.stdout + r_ph.stderr)[-500:]}")

    (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
    (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n")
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
    print(f"[p6-4a] {name:12s}: E={e_ev/4:.5f} eV/at | a={a_hex_opt:.3f}, c={c_hex_opt:.3f} | bz_min={bz_min} THz | a2f={a2f_rows[:2]} ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "formula": f"{alkali}MoN2",
        "name": name,
        "counts": {alkali: 1, "Mo": 1, "N": 2},
        "e_per_atom_ev": round(e_ev / 4.0, 6),
        "a_hex_a": round(a_hex_opt, 4),
        "c_hex_a": round(c_hex_opt, 4),
        "bz_min_thz": bz_min,
        "a2f_summary": a2f_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }


def run_carh3b2_dfpt(pseudo_dir: Path, upf: dict[str, str], mpi, npool, env) -> dict:
    t0 = time.time()
    name = "CaRh3B2_P6mmm"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = ["Ca", "Rh", "B"]
    pos_txt = (
        "  Ca 0.000000 0.000000 0.000000\n"
        "  Rh 0.500000 0.000000 0.500000\n"
        "  Rh 0.000000 0.500000 0.500000\n"
        "  Rh 0.500000 0.500000 0.500000\n"
        "  B  0.3333333333 0.6666666667 0.000000\n"
        "  B  0.6666666667 0.3333333333 0.000000"
    )
    vc = f"""&CONTROL
 calculation='vc-relax', prefix='{name}_vc', outdir='./tmp_vc', pseudo_dir='{pseudo_dir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 ibrav=4, A=5.409, C=3.109, nat=6, ntyp=3, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02 /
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
 6 6 10 0 0 0
"""
    (work / "vc.in").write_text(vc)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    e_ev = parse_final_e(r_vc.stdout)
    cell_m = re.findall(r"CELL_PARAMETERS\s*\(alat=\s*([\d.]+)\)\s*\n((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", r_vc.stdout)
    alat_b = float(cell_m[-1][0])
    vecs = [[float(x) * alat_b * BOHR_TO_ANG for x in ln.split()] for ln in cell_m[-1][1].strip().splitlines()]
    a_opt = round(math.sqrt(sum(c * c for c in vecs[0])), 5)
    c_opt = round(abs(vecs[2][2]), 5)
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
{pos_txt}
K_POINTS automatic
 {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="12 12 20 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="6 6 10 0 0 0"))
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=420, check=True)

    (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
    (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=12, nk2=12, nk3=12, ndos=200\n/\n")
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
    print(f"[p6-4a] {name:12s}: E={e_ev/6:.5f} eV/at | a={a_opt}, c={c_opt} | bz_min={bz_min} THz | a2f={a2f_rows[:2]} ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "formula": "CaRh3B2",
        "name": name,
        "counts": {"Ca": 1, "Rh": 3, "B": 2},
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

    pseudo_dir = Path("/content/p6_4a_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    # 1. Exact 75 Ry competing phase references
    refs = [
        run_ref_relax("Na_bcc", {"Na": 1}, "ibrav=3, A=4.22", ["Na"], "crystal", "  Na 0 0 0", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("K_bcc", {"K": 1}, "ibrav=3, A=5.28", ["K"], "crystal", "  K 0 0 0", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("Mo_bcc", {"Mo": 1}, "ibrav=3, A=3.15", ["Mo"], "crystal", "  Mo 0 0 0", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("N2_mol", {"N": 2}, "ibrav=1, A=10.0", ["N"], "angstrom", "  N 0 0 0\n  N 0 0 1.105", "1 1 1 0 0 0", "relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("MoN_WC", {"Mo": 1, "N": 1}, "ibrav=4, A=2.87, C=2.81", ["Mo", "N"], "crystal", "  Mo 0 0 0\n  N 0.3333333333 0.6666666667 0.5", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("Li3N_hex", {"Li": 3, "N": 1}, "ibrav=4, A=3.65, C=3.87", ["Li", "N"], "crystal", "  N 0 0 0\n  Li 0 0 0.5\n  Li 0.3333333333 0.6666666667 0\n  Li 0.6666666667 0.3333333333 0", "8 8 8 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("Na3N_cub", {"Na": 3, "N": 1}, "ibrav=1, A=4.73", ["Na", "N"], "crystal", "  N 0 0 0\n  Na 0.5 0 0\n  Na 0 0.5 0\n  Na 0 0 0.5", "6 6 6 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("Ca_fcc", {"Ca": 1}, "ibrav=2, A=5.54", ["Ca"], "crystal", "  Ca 0 0 0", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("Rh_fcc", {"Rh": 1}, "ibrav=2, A=3.83", ["Rh"], "crystal", "  Rh 0 0 0", "10 10 10 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("CaB6", {"Ca": 1, "B": 6}, "ibrav=1, A=4.15", ["Ca", "B"], "crystal", "  Ca 0 0 0\n  B 0.5 0.5 0.201\n  B 0.5 0.5 0.799\n  B 0.5 0.201 0.5\n  B 0.5 0.799 0.5\n  B 0.201 0.5 0.5\n  B 0.799 0.5 0.5", "6 6 6 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
        run_ref_relax("RhB_NiAs", {"Rh": 2, "B": 2}, "ibrav=4, A=3.31, C=4.22", ["Rh", "B"], "crystal", "  Rh 0 0 0\n  Rh 0 0 0.5\n  B 0.3333333333 0.6666666667 0.25\n  B 0.6666666667 0.3333333333 0.75", "8 8 6 0 0 0", "vc-relax", pseudo_dir, upf, mpi, npool, env),
    ]

    # 2. Full-BZ 75 Ry DFPT + EPC on LiMoN2, NaMoN2, KMoN2, CaRh3B2
    cands = [
        run_amon2_dfpt("Li", 2.867, 15.803, pseudo_dir, upf, mpi, npool, env),
        run_amon2_dfpt("Na", 2.910, 17.500, pseudo_dir, upf, mpi, npool, env),
        run_amon2_dfpt("K", 2.950, 19.800, pseudo_dir, upf, mpi, npool, env),
        run_carh3b2_dfpt(pseudo_dir, upf, mpi, npool, env),
    ]

    out = {"ecutwfc_ry": 75.0, "refs": refs, "candidates": cands, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase6_stage4a_summary.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p6_stage4a_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase6_stage4a_summary.json", arcname="phase6_stage4a_summary.json")
        for c in cands:
            sub = c["name"]
            d = OUT_DIR / sub
            for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "a2F.dos8", f"{sub}.phdos"):
                p = d / fn
                if p.exists():
                    tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p6-4a] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
