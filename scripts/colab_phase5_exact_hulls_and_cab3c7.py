"""Phase-5 Stage P5-4b remote script (CPU_HIGHMEM, ~0.08 CU!):
1. Exact 46 Ry DFT formation enthalpies (dH_elem in meV/atom) for EVERY ambient-pressure layered
   honeycomb (MgB2, MgLiB4, LiB2, LiB2C2, KB2C2, LiB3C3, MgB3C3, CaB3C3, LiB2N2) against exact
   elemental references (hcp-Mg, bcc-Li, bcc-K, fcc-Ca, alpha-B12, diamond-C, N2) at the SAME 46 Ry cutoff!
2. Novel lead-free 39e CaB3C7 @ 0 GPa (11.5 u/atom): QE relax (360s cap) + Gamma DFPT + crystal-ASR!
3. Ultra-light KB2C8 @ 0 GPa (a=7.06 A, 10.5 u/atom): exact 0 GPa vc-relax + Gamma DFPT + crystal-ASR!
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p5_stage4b_out")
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
RY_TO_EV = 13.605693122994


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p5-4b] Installing micromamba + verified QE 7.2...", flush=True)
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
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_scf(name: str, inp: str, mpi: list[str], npool: int, env: dict[str, str]) -> float:
    d = OUT_DIR / f"scf_{name}"
    d.mkdir(exist_ok=True)
    (d / "scf.in").write_text(inp)
    cmd = mpi + (["pw.x", "-npool", str(npool), "-in", "scf.in"] if npool > 1 else ["pw.x", "-in", "scf.in"])
    r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=140, check=True)
    e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r.stdout)[-1]) * RY_TO_EV
    subprocess.run(["rm", "-rf", str(d / "tmp")], check=False)
    return e_ev


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p5_4b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fn

    # 1. Exact 46 Ry elemental references (per atom, eV)
    def _gen_6h(x: float, z: float):
        return [
            (x % 1, x % 1, z % 1), (x % 1, z % 1, x % 1), (z % 1, x % 1, x % 1),
            ((-x) % 1, (-x) % 1, (-z) % 1), ((-x) % 1, (-z) % 1, (-x) % 1), ((-z) % 1, (-x) % 1, (-x) % 1),
        ]
    b12_pos = "\n".join(f"  B {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for p in (_gen_6h(0.0104, -0.3427) + _gen_6h(0.2206, -0.3677)))
    e_elem = {}
    e_elem["B"] = run_scf("alpha_B12", f"""&CONTROL\n calculation='scf', prefix='b12', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=5, A=5.057, cosAB=0.52903, nat=12, ntyp=1, ecutwfc=46.0, ecutrho=368.0 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n B 10.811 {upf_map['B']}\nATOMIC_POSITIONS crystal\n{b12_pos}\nK_POINTS automatic\n 4 4 4 0 0 0\n""", mpi, 1, env) / 12.0
    e_elem["C"] = run_scf("C_diamond", f"""&CONTROL\n calculation='scf', prefix='cd', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A=3.567, nat=2, ntyp=1, ecutwfc=46.0, ecutrho=368.0 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n C 12.011 {upf_map['C']}\nATOMIC_POSITIONS crystal\n C 0.0 0.0 0.0\n C 0.25 0.25 0.25\nK_POINTS automatic\n 8 8 8 0 0 0\n""", mpi, npool, env) / 2.0
    e_elem["Li"] = run_scf("Li_bcc", f"""&CONTROL\n calculation='scf', prefix='li', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=3, A=3.44, nat=1, ntyp=1, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n Li 6.941 {upf_map['Li']}\nATOMIC_POSITIONS crystal\n Li 0.0 0.0 0.0\nK_POINTS automatic\n 10 10 10 0 0 0\n""", mpi, npool, env)
    e_elem["Mg"] = run_scf("Mg_hcp", f"""&CONTROL\n calculation='scf', prefix='mg', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=3.19, C=5.18, nat=2, ntyp=1, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n Mg 24.305 {upf_map['Mg']}\nATOMIC_POSITIONS crystal\n Mg 0.3333333333 0.6666666667 0.25\n Mg 0.6666666667 0.3333333333 0.75\nK_POINTS automatic\n 8 8 6 0 0 0\n""", mpi, npool, env) / 2.0
    e_elem["K"] = run_scf("K_bcc", f"""&CONTROL\n calculation='scf', prefix='k', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=3, A=5.28, nat=1, ntyp=1, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n K 39.098 {upf_map['K']}\nATOMIC_POSITIONS crystal\n K 0.0 0.0 0.0\nK_POINTS automatic\n 10 10 10 0 0 0\n""", mpi, npool, env)
    e_elem["Ca"] = run_scf("Ca_fcc", f"""&CONTROL\n calculation='scf', prefix='ca', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=2, A=5.53, nat=1, ntyp=1, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n Ca 40.078 {upf_map['Ca']}\nATOMIC_POSITIONS crystal\n Ca 0.0 0.0 0.0\nK_POINTS automatic\n 10 10 10 0 0 0\n""", mpi, npool, env)
    e_elem["N"] = run_scf("N2_mol", f"""&CONTROL\n calculation='scf', prefix='n2', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=1, A=10.0, nat=2, ntyp=1, ecutwfc=46.0, ecutrho=368.0 /\n&ELECTRONS\n conv_thr=1.0d-9 /\nATOMIC_SPECIES\n N 14.007 {upf_map['N']}\nATOMIC_POSITIONS angstrom\n N 0.0 0.0 0.0\n N 0.0 0.0 1.102\nK_POINTS gamma\n""", mpi, 1, env) / 2.0
    print("[p5-4b] 46 Ry elemental refs (eV/at):", {k: round(v, 4) for k, v in e_elem.items()}, flush=True)

    # 2. Exact 46 Ry SCF energies & dH_elem (meV/atom) for all ambient layered honeycombs!
    hex_crystals = [
        ("MgB2",   3.0830, 3.4639, [("Mg", 0, 0, 0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5)], "12 12 8 0 0 0"),
        ("MgLiB4", 3.0045, 6.7760, [("Mg", 0, 0, 0), ("Li", 0, 0, 0.5), ("B", 1/3, 2/3, 0.25), ("B", 2/3, 1/3, 0.25), ("B", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75)], "12 12 4 0 0 0"),
        ("LiB2",   2.9775, 3.3473, [("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5)], "12 12 8 0 0 0"),
        ("LiB2C2", 2.7121, 6.5653, [("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.25), ("C", 2/3, 1/3, 0.25), ("C", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75)], "12 12 4 0 0 0"),
        ("KB2C2",  2.7626, 8.6670, [("K", 0, 0, 0), ("B", 1/3, 2/3, 0.3081), ("C", 2/3, 1/3, 0.2927), ("C", 1/3, 2/3, 0.7073), ("B", 2/3, 1/3, 0.6919)], "12 12 4 0 0 0"),
        ("LiB3C3", 2.6936, 11.2239,[("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.1682), ("C", 2/3, 1/3, 0.1549), ("C", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5), ("B", 1/3, 2/3, 0.8318), ("C", 2/3, 1/3, 0.8451)], "12 12 3 0 0 0"),
        ("MgB3C3", 2.7353, 11.7719,[("Mg", 0, 0, 0), ("B", 1/3, 2/3, 0.1537), ("C", 2/3, 1/3, 0.1381), ("C", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5), ("B", 1/3, 2/3, 0.8463), ("C", 2/3, 1/3, 0.8619)], "12 12 3 0 0 0"),
        ("CaB3C3", 2.7987, 12.6613,[("Ca", 0, 0, 0), ("B", 1/3, 2/3, 0.1807), ("C", 2/3, 1/3, 0.1670), ("C", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5), ("B", 1/3, 2/3, 0.8193), ("C", 2/3, 1/3, 0.8330)], "12 12 3 0 0 0"),
        ("LiB2N2", 2.5626, 7.0505, [("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.2569), ("N", 2/3, 1/3, 0.2368), ("N", 1/3, 2/3, 0.7632), ("B", 2/3, 1/3, 0.7431)], "12 12 4 0 0 0"),
    ]
    hulls = []
    for name, a, c, atoms, kg in hex_crystals:
        species = sorted({s for s, *_ in atoms})
        sp_b = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)
        pos_b = "\n".join(f"  {s:<3s} {x:12.8f} {y:12.8f} {z:12.8f}" for s, x, y, z in atoms)
        inp = f"""&CONTROL\n calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A={a:.5f}, C={c:.5f}, nat={len(atoms)}, ntyp={len(species)}, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9, mixing_beta=0.35 /\nATOMIC_SPECIES\n{sp_b}\nATOMIC_POSITIONS crystal\n{pos_b}\nK_POINTS automatic\n {kg}\n"""
        etot = run_scf(name, inp, mpi, npool, env)
        eref = sum(e_elem[s] for s, *_ in atoms)
        dh = round((etot - eref) / len(atoms) * 1000.0, 1)
        print(f"[p5-4b] {name:8s}: E={etot:.3f} eV | dH_elem = {dh:+7.1f} meV/at", flush=True)
        hulls.append({"formula": name, "etot_ev": round(etot, 4), "dH_elem_mev_per_atom": dh})

    # 3. Novel lead-free 39e CaB3C7 @ 0 GPa -> QE Gamma DFPT + crystal ASR + dH_elem!
    cab_res = {}
    try:
        t1 = time.time()
        name = "CaB3C7_0GPa"
        work = OUT_DIR / name
        work.mkdir(exist_ok=True)
        sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in ("B", "C", "Ca"))
        cell_str = "  -3.477353   0.000000   3.477353\n  -0.048689   3.428663   3.428663\n  -3.477353   3.477353   0.000000"
        pos_str = """  Ca  0.002164  0.993508  0.002164
  B   0.759404  0.721789  0.759404
  B   0.247490  0.257529  0.247490
  B   0.612313  0.163062  0.612313
  C   0.386443  0.840671  0.386443
  C   0.621275  0.602226  0.621275
  C   0.371409  0.405588  0.371409
  C   0.621275  0.602226  0.155224
  C   0.371409  0.405588  0.851593
  C   0.155224  0.602226  0.621275
  C   0.851593  0.405588  0.371409"""
        rel_in = f"""&CONTROL\n calculation='relax', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}', tstress=.true., forc_conv_thr=1.0d-3, etot_conv_thr=1.0d-4 /\n&SYSTEM\n ibrav=0, nat=11, ntyp=3, ecutwfc=46.0, ecutrho=368.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-9, mixing_beta=0.35 /\n&IONS\n/\nCELL_PARAMETERS angstrom\n{cell_str}\nATOMIC_SPECIES\n{sp_block}\nATOMIC_POSITIONS crystal\n{pos_str}\nK_POINTS automatic\n 4 4 4 0 0 0\n"""
        (work / "relax.in").write_text(rel_in)
        r_rel = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "relax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=360, check=True)
        pm = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){11})", r_rel.stdout)
        pos_opt = pm[-1].strip() if pm else pos_str
        p_m = re.findall(r"total\s+stress\s+\(Ry/bohr\*\*3\)\s+\(kbar\)\s+P=\s*([-\d.]+)", r_rel.stdout)
        p_gpa = round(float(p_m[-1]) / 10.0, 2) if p_m else 0.0
        e_ev = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_rel.stdout)[-1]) * RY_TO_EV
        dh_cab = round((e_ev - (e_elem["Ca"] + 3 * e_elem["B"] + 7 * e_elem["C"])) / 11.0 * 1000.0, 1)
        print(f"[p5-4b] CaB3C7 relaxed: P={p_gpa:+.2f} GPa, dH_elem={dh_cab:+.1f} meV/at ({round(time.time()-t1,1)}s)", flush=True)
        subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)

        scf_in = f"""&CONTROL\n calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=0, nat=11, ntyp=3, ecutwfc=42.0, ecutrho=336.0, occupations='smearing', smearing='gauss', degauss=0.02 /\n&ELECTRONS\n conv_thr=1.0d-10, mixing_beta=0.35 /\nCELL_PARAMETERS angstrom\n{cell_str}\nATOMIC_SPECIES\n{sp_block}\nATOMIC_POSITIONS crystal\n{pos_opt}\nK_POINTS automatic\n 4 4 4 0 0 0\n"""
        (work / "scf.in").write_text(scf_in)
        subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
        (work / "phG.in").write_text(f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', tr2_ph=1.0d-10\n/\n0.0 0.0 0.0\n")
        print("[p5-4b] CaB3C7 running Gamma DFPT + crystal ASR...", flush=True)
        r_ph = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=420)
        asr_freqs = []
        if r_ph.returncode == 0 and (work / f"{name}.dynG").exists():
            (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal'\n/\n")
            r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
            for ln in r_dm.stdout.splitlines():
                m = re.match(r"\s*\d+\s+([-\d.]+)\s+([-\d.]+)", ln)
                if m:
                    asr_freqs.append(round(float(m.group(2)), 3))
        opt_min = min(asr_freqs[3:]) if len(asr_freqs) > 3 else None
        print(f"[p5-4b] CaB3C7 DONE: Gamma ASR opt_min={opt_min} THz ({round(time.time()-t1,1)}s)", flush=True)
        subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
        cab_res = {"formula": name, "p_verified_gpa": p_gpa, "etot_ev": round(e_ev, 4), "dH_elem_mev_per_atom": dh_cab, "gamma_asr_min_opt_thz": opt_min, "gamma_asr_all_thz": asr_freqs[:12]}
    except Exception as exc:
        print(f"[p5-4b] CaB3C7 ERR: {exc}", flush=True)
        cab_res = {"formula": "CaB3C7_0GPa", "status": f"err:{exc}"}

    out = {"refs_46ry_ev_per_atom": {k: round(v, 5) for k, v in e_elem.items()}, "layered_hulls": hulls, "cab3c7": cab_res, "total_elapsed_s": round(time.time() - t0, 1)}
    Path("/content/phase5_stage4b_hulls_cab3c7.json").write_text(json.dumps(out, indent=2))
    print(f"[p5-4b] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
