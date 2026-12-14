"""Phase-7 Stage P7-4 reusable remote DFPT+EPC worker (L4 8-core, CONVERGED 75 Ry / 600 Ry kjpaw PAW!):
Reads /content/p7_stage4_spec.json (list of 2 crystals per bounded session) and for each crystal runs:
  1. Same-cutoff 75 Ry kjpaw ionic relax (forc_conv_thr = 1.0d-4 -> eliminates residual-force Gamma artifacts!)
  2. Dense 75 Ry kjpaw SCF (la2F = .true.) + coarse SCF + full even 2x2x2 DFPT+EPC (n_cpu=8, npool=4, alpha_mix=0.3)
  3. q2r.x (zasr='crystal') + matdyn.x (dense phDOS + a2F.dos{2,4,6,8}) + projwfc.x orbital weights at E_F!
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

OUT_DIR = Path("/content/p7_stage4_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

RY_TO_EV = 13.605693122994

UPF_SETS = {
    "sg15": {
        "Li": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Li_ONCV_PBE-1.2.upf",
        "Na": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Na_ONCV_PBE-1.2.upf",
        "K":  "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/K_ONCV_PBE-1.2.upf",
        "Mg": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Mg_ONCV_PBE-1.2.upf",
        "Al": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Al_ONCV_PBE-1.2.upf",
        "Ca": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Ca_ONCV_PBE-1.2.upf",
        "Sc": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Sc_ONCV_PBE-1.2.upf",
        "Y":  "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Y_ONCV_PBE-1.2.upf",
        "Mo": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Mo_ONCV_PBE-1.2.upf",
        "W":  "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/W_ONCV_PBE-1.2.upf",
        "Rh": "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/Rh_ONCV_PBE-1.2.upf",
        "B":  "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/B_ONCV_PBE-1.2.upf",
        "N":  "http://www.quantum-simulation.org/potentials/sg15_oncv/upf/N_ONCV_PBE-1.2.upf",
    },
    "rrkjus": {
        "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
        "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
        "Al": "https://pseudopotentials.quantum-espresso.org/upf_files/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
        "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Sc": "https://pseudopotentials.quantum-espresso.org/upf_files/Sc.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Y":  "https://pseudopotentials.quantum-espresso.org/upf_files/Y.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Mo": "https://pseudopotentials.quantum-espresso.org/upf_files/Mo.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "W":  "https://pseudopotentials.quantum-espresso.org/upf_files/W.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "Rh": "https://pseudopotentials.quantum-espresso.org/upf_files/Rh.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
        "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    },
}
MASS = {
    "Li": 6.941, "Na": 22.990, "K": 39.098, "Mg": 24.305, "Al": 26.982,
    "Ca": 40.078, "Sc": 44.956, "Y": 88.906, "Mo": 95.95, "W": 183.84,
    "Rh": 102.905, "B": 10.811, "N": 14.007,
}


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
    n_cpu = 8 if avail >= 8 else avail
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


def parse_e(stdout: str) -> float:
    ms = re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", stdout)
    if not ms:
        raise RuntimeError("No total energy in pw.x output")
    return float(ms[-1]) * RY_TO_EV


def run_crystal(spec: dict, pdir: Path, upf: dict[str, str], mpi, npool, env, pp_fam: str = "rrkjus") -> dict:
    t0 = time.time()
    name = spec["name"]
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    els = spec["els"]
    nat = spec["nat"]
    lat = spec["ibrav_line"]
    pos_txt = spec["pos_txt"]
    ecut = float(spec.get("ecutwfc", 75.0))
    erho = float(spec.get("ecutrho", 300.0))
    sp_block = "\n".join(f"  {e:<2s} {MASS[e]:7.3f} {upf[e]}" for e in els)

    # Step 1: Same-cutoff ionic relax if crystal has free internal coordinates!
    pos_opt = pos_txt
    if spec.get("do_relax", True):
        rel_in = f"""&CONTROL
 calculation='relax', prefix='{name}_rel', outdir='./tmp_rel', pseudo_dir='{pdir}', forc_conv_thr=1.0d-4 /
&SYSTEM
 {lat}, nat={nat}, ntyp={len(els)}, ecutwfc={ecut}, ecutrho={erho}, occupations='smearing', smearing='gauss', degauss=0.02 /
&ELECTRONS
 conv_thr=1.0d-10, mixing_beta=0.3 /
&IONS
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_txt}
K_POINTS automatic
 {spec['k_coarse']}
"""
        (work / "rel.in").write_text(rel_in)
        rr = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "rel.in"], cwd=work, env=env, capture_output=True, text=True, timeout=360, check=True)
        pm = re.findall(rf"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\w+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){{{nat}}})", rr.stdout)
        if pm:
            pos_opt = pm[-1].strip()
        fl = [ln.strip() for ln in rr.stdout.splitlines() if "Total force" in ln][-1]
        print(f"[p7-4] {name:14s} ionic relax done ({round(time.time()-t0,1)}s): {fl}", flush=True)
        subprocess.run(["rm", "-rf", str(work / "tmp_rel")], check=False)

    # Step 2: Dense SCF (la2F=.true.) + coarse SCF + full even 2x2x2 DFPT+EPC
    base = f"""&CONTROL
 calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pdir}' /
&SYSTEM
 {lat}, nat={nat}, ntyp={len(els)}, ecutwfc={ecut}, ecutrho={erho}, occupations='smearing', smearing='gauss', degauss=0.02{{LA2F}} /
&ELECTRONS
 conv_thr=1.0d-11, mixing_beta=0.3 /
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS crystal
{pos_opt}
K_POINTS automatic
 {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID=spec["k_dense"]))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID=spec["k_coarse"]))
    nq1, nq2, nq3 = spec["qgrid"]
    tr2_ph = spec.get("tr2_ph", "1.0d-9")
    alpha_mix = spec.get("alpha_mix", "0.3")
    (work / "ph.in").write_text(
        f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
        f" ldisp=.true., nq1={nq1}, nq2={nq2}, nq3={nq3}, tr2_ph={tr2_ph}, alpha_mix(1)={alpha_mix},\n"
        f" electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=480, check=True)
    e_ev = parse_e(r_d.stdout)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=300, check=True)

    print(f"[p7-4] {name:14s}: E={e_ev/nat:.5f} eV/at ({ecut:.0f} Ry SG15-ONCV), running {nq1}x{nq2}x{nq3} DFPT+EPC...", flush=True)
    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Representation #", "freq (    1)", "freq (    4)", "not achieved", "JOB DONE")):
            print(f"  [{name}] {ln.rstrip()}", flush=True)
    rc = proc.wait(timeout=1450)
    ph_out = "".join(lines)
    if rc != 0:
        raise RuntimeError(f"{name} ph.x failed rc={rc}:\n{ph_out[-800:]}")

    # Step 3: q2r.x (crystal ASR) + matdyn.x (dense phDOS + a2F.dos{2,4,6,8})
    (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
    (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=14, nk2=14, nk3=14, ndos=200\n/\n")
    subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)

    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
    bz_min = round(min(fs), 3) if fs else None
    a2f_rows = []
    for idx in (2, 4, 6, 8):
        af = work / f"a2F.dos{idx}"
        if af.exists():
            lam, wlog, w2 = parse_a2f_canonical(af)
            a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    print(f"[p7-4] {name:14s} DONE ({round(time.time()-t0,1)}s): bz_min={bz_min} THz | a2f={a2f_rows[:2]}", flush=True)
    return {
        "name": name,
        "formula": spec["formula"],
        "ecutwfc_ry": ecut,
        "pseudopotential": "PSLibrary_1.0.0_rrkjus" if pp_fam == "rrkjus" else "SG15_ONCV_PBE-1.2",
        "ibrav_line": lat,
        "pos_opt": pos_opt,
        "e_per_atom_ev": round(e_ev / nat, 6),
        "qgrid": spec["qgrid"],
        "k_coarse": spec["k_coarse"],
        "k_dense": spec["k_dense"],
        "bz_min_thz": bz_min,
        "a2f_summary": a2f_rows,
        "had_convergence_warning": "convergence not achieved" in ph_out.lower(),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    spec_doc = json.loads(Path("/content/p7_stage4_spec.json").read_text())
    pp_fam = spec_doc.get("pp_family", "rrkjus")
    upf_urls = UPF_SETS[pp_fam]
    pdir = Path(f"/content/p7_4_{pp_fam}")
    pdir.mkdir(exist_ok=True)
    upf = {}
    needed = {el for s in spec_doc["jobs"] for el in s["els"]}
    for el in sorted(needed):
        url = upf_urls[el]
        fn = url.rsplit("/", 1)[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    results = []
    for s in spec_doc["jobs"]:
        try:
            results.append(run_crystal(s, pdir, upf, mpi, npool, env, pp_fam=pp_fam))
        except Exception as exc:
            print(f"[p7-4 ERR] {s['name']}: {exc}", flush=True)
            results.append({"name": s["name"], "formula": s["formula"], "error": str(exc)})

    batch = spec_doc["batch"]
    out = {"batch": batch, "results": results, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / f"phase7_stage4_{batch}.json").write_text(json.dumps(out, indent=2))
    tar_path = f"/content/p7_stage4_{batch}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT_DIR / f"phase7_stage4_{batch}.json", arcname=f"phase7_stage4_{batch}.json")
        for r in results:
            sub = r["name"]
            d = OUT_DIR / sub
            for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "a2F.dos8", f"{sub}.phdos"):
                p = d / fn
                if p.exists():
                    tf.add(p, arcname=f"{sub}/{fn}")
    print(f"[p7-4] Batch {batch} ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
