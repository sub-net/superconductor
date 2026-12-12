"""Phase-2 Stage 6a remote script:
Tests the 17-electron t2g^5 hole-doped XYMH6 hypothesis (removing 1 e- from non-antibonding t2g^6
instead of stuffing e_g*!) + Mg2IrH6 (160 K benchmark) + PbBeB2C7 (MACE-stable Be-B-C clathrate):
  1. Mg2IrH6   (19e Fm-3m benchmark, PRL 2024: verify exact Gamma DFPT + ab-initio EPC)
  2. MgLiOsH6  (17e t2g^5 hole-doped OsH6, 0 arXiv hits!)
  3. MgNaOsH6  (17e t2g^5 hole-doped OsH6, 0 arXiv hits!)
  4. MgLiRuH6  (17e t2g^5 hole-doped RuH6, 0 arXiv hits!)
  5. MgNaRuH6  (17e t2g^5 hole-doped RuH6, 0 arXiv hits!)
  6. MgKOsH6   (17e t2g^5 hole-doped OsH6, 0 arXiv hits!)

For EVERY crystal:
  - QE 7.2 PBE vc-relax to 0.00 GPa -> DOS + H-1s PDOS
  - Fast Gamma-point DFPT + exact dynmat.x crystal ASR (~45-70s each!)
  - For the BEST Gamma-ASR-stable novel winner(s), IMMEDIATELY run full 2x2x2 BZ interpolated EPC!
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

OUT_DIR = Path("/content/p2_17e_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Li": "https://pseudopotentials.quantum-espresso.org/upf_files/Li.pbe-s-rrkjus_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Ru": "https://pseudopotentials.quantum-espresso.org/upf_files/Ru.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Os": "https://pseudopotentials.quantum-espresso.org/upf_files/Os.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ir": "https://pseudopotentials.quantum-espresso.org/upf_files/Ir.pbe-n-rrkjus_psl.0.2.3.UPF",
}
MASSES = {"H": 1.008, "Li": 6.941, "Na": 22.990, "K": 39.098, "Mg": 24.305, "Ru": 101.07, "Os": 190.23, "Ir": 192.217}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-17e] Installing micromamba + verified QE 7.2...", flush=True)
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
    print(f"[p2-17e] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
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


def test_one_hydride(
    name: str, x_el: str, y_el: str, m_el: str, a_init: float, x_h: float,
    pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str],
) -> dict:
    t1 = time.time()
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    species = sorted({x_el, y_el, m_el, "H"})
    sp_block = "\n".join(f"  {s:<3s} {MASSES[s]:8.3f} {upf_map[s]}" for s in species)

    def make_pos(xh: float) -> str:
        coords = [
            (m_el, (0.0, 0.0, 0.0)),
            (x_el, (0.25, 0.25, 0.25)),
            (y_el, (0.75, 0.75, 0.75)),
            ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
            ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
            ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
        ]
        return "\n".join(f"  {s:<3s} {p[0]:10.6f} {p[1]:10.6f} {p[2]:10.6f}" for s, p in coords)

    vc_in = f"""&CONTROL
  calculation = 'vc-relax', prefix = '{name}', outdir = './tmp_vc', pseudo_dir = '{pseudo_dir}',
  tprnfor = .true., tstress = .true., forc_conv_thr = 2.0d-4
/
&SYSTEM
  ibrav = 2, A = {a_init:.4f}, nat = 9, ntyp = {len(species)}, ecutwfc = 40.0, ecutrho = 320.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0, press_conv_thr = 0.2, cell_dofree = 'ibrav'
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{make_pos(x_h)}
K_POINTS automatic
  6 6 6 0 0 0
"""
    (work / "vc.in").write_text(vc_in)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vc.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    alat_m = re.findall(r"CELL_PARAMETERS \(alat=\s*([\d.]+)\)\s*\n\s*([-\d.]+)", r_vc.stdout)
    a_opt = float(alat_m[-1][0]) * 2.0 * abs(float(alat_m[-1][1])) * 0.529177210903 if alat_m else a_init
    pos_m = re.findall(r"ATOMIC_POSITIONS \(alat\)\n((?:\s*[A-Za-z]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", r_vc.stdout)
    xh_opt = x_h
    if pos_m:
        for ln in pos_m[-1].splitlines():
            ps = ln.split()
            if len(ps) >= 4 and ps[0] == "H":
                xh_opt = max(abs(float(ps[1])), abs(float(ps[2])), abs(float(ps[3])))
                break
    sym_pos = make_pos(xh_opt)

    base = f"""&CONTROL
  calculation = 'scf', prefix = '{name}', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 2, A = {a_opt:.6f}, nat = 9, ntyp = {len(species)}, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
{sp_block}
ATOMIC_POSITIONS alat
{sym_pos}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "dos.in").write_text(f"&DOS\n  prefix='{name}', outdir='./tmp', fildos='{name}.dos', DeltaE=0.02\n/\n")
    (work / "proj.in").write_text(f"&PROJWFC\n  prefix='{name}', outdir='./tmp', filpdos='{name}.pdos', DeltaE=0.02\n/\n")

    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_d.stdout)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0
    subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
    try:
        subprocess.run(["projwfc.x", "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
    except Exception:
        pass
    n_ef_cell = 0.0
    if (work / f"{name}.dos").exists():
        best_de = 1e9
        for ln in (work / f"{name}.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                n_ef_cell = float(ps[1]) / 2.0
    pdos_el: dict[str, float] = {}
    for pf in work.glob(f"{name}.pdos.pdos_atm#*"):
        m_el_p = re.search(r"atm#\d+\(([A-Za-z]+)\)", pf.name)
        if not m_el_p:
            continue
        el = m_el_p.group(1)
        best_de, lv = 1e9, 0.0
        for ln in pf.read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2 and abs(float(ps[0]) - ef_ev) < best_de:
                best_de = abs(float(ps[0]) - ef_ev)
                lv = float(ps[1])
        pdos_el[el] = pdos_el.get(el, 0.0) + lv
    tot_p = sum(pdos_el.values()) or 1.0
    pdos_frac = {k: round(v / tot_p, 3) for k, v in sorted(pdos_el.items(), key=lambda kv: -kv[1])}

    # Step 2: Gamma-only DFPT + crystal ASR (fast: ~35-50s!)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90, check=True)
    (work / "phG.in").write_text(f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dynG', ldisp=.false., tr2_ph=1.0d-10\n/\n0.0 0.0 0.0\n")
    r_g = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    gamma_asr = []
    if (work / f"{name}.dynG").exists():
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{name}.dynG', asr='crystal', filout='dynmat.out'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        for ln in r_dm.stdout.splitlines():
            m = re.match(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s+", ln)
            if m:
                gamma_asr.append(float(m.group(2)))
    # Strictly identify non-zero optical modes (skip the 3 zero acoustic modes!)
    opt_asr = [f for f in gamma_asr if abs(f) > 0.05]
    min_opt = min(opt_asr) if opt_asr else -99.0
    gamma_stable = (len(gamma_asr) >= 27) and (min_opt >= -0.5)
    print(
        f"[p2-17e] {name:10s} | a={a_opt:.3f} A, d(M-H)={a_opt*xh_opt:.3f} A | N(EF)={n_ef_cell:.2f} ({n_ef_cell/9:.4f}/at) | "
        f"pdos={pdos_frac} | Gamma_opt_min={min_opt:+.2f} THz | STABLE={gamma_stable} ({round(time.time()-t1,1)}s)",
        flush=True,
    )

    # Step 3: If Gamma-ASR STABLE, immediately run FULL 2x2x2 BZ interpolated ab-initio EPC!
    bz_min = None
    a2f_rows = []
    matdyn_lam = ""
    if gamma_stable:
        print(f"[p2-17e] >>> {name} PASSED GAMMA DFPT! Running FULL 2x2x2 BZ QE 7.2 ab-initio EPC! <<<", flush=True)
        subprocess.run(["rm", "-rf", str(work / "_ph0")], check=False)
        (work / "ph_bz.in").write_text(
            f"&INPUTPH\n  prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n"
            f"  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
            f"  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
        )
        r_bz = subprocess.run(mpi + ["ph.x", "-npool", str(npool), "-in", "ph_bz.in"], cwd=work, env=env, capture_output=True, text=True, timeout=450)
        (work / "ph_bz.out").write_text(r_bz.stdout)
        if r_bz.returncode == 0 and "JOB DONE" in r_bz.stdout:
            (work / "q2r.in").write_text(f"&INPUT\n  fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
            (work / "matdyn.in").write_text(f"&INPUT\n  asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n")
            if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
                if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120).returncode == 0:
                    if (work / f"{name}.phdos").exists():
                        fs = [float(ln.split()[0])/33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split())>=2 and float(ln.split()[1])>1e-6]
                        if fs:
                            bz_min = round(min(fs), 3)
                    if (work / "lambda").exists():
                        matdyn_lam = (work / "lambda").read_text()
                        print(f"[p2-17e] {name} FULL-BZ lambda:\n" + "\n".join(matdyn_lam.splitlines()[:14]), flush=True)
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
                                "tc_ad_013_k": round(allen_dynes_tc(lam, wlog, 0.13), 1),
                            })
                    print(f"[p2-17e] {name} FULL-BZ EPC: bz_min={bz_min} THz, a2f={a2f_rows}", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "tmp_vc"), str(work / "_ph0")], check=False)
    for pf in work.glob(f"{name}.pdos*"):
        pf.unlink(missing_ok=True)
    return {
        "formula": name,
        "a_opt_pbe_a": round(a_opt, 4),
        "x_h_opt": round(xh_opt, 5),
        "n_ef_cell_per_spin": round(n_ef_cell, 4),
        "n_ef_atom_per_spin": round(n_ef_cell / 9.0, 5),
        "pdos_frac": pdos_frac,
        "gamma_opt_min_asr_thz": round(min_opt, 3),
        "gamma_asr_first_8_thz": [round(x, 3) for x in gamma_asr[:8]],
        "gamma_stable": gamma_stable,
        "bz_min_thz": bz_min,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam[:1500],
        "elapsed_s": round(time.time() - t1, 1),
    }


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_17e_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    targets = [
        ("Mg2IrH6",  "Mg", "Mg", "Ir", 6.50, 0.258),  # 19e Fm-3m benchmark!
        ("MgLiOsH6", "Mg", "Li", "Os", 6.55, 0.254),  # 17e t2g^5 hole-doped!
        ("MgNaOsH6", "Mg", "Na", "Os", 6.72, 0.248),  # 17e t2g^5 hole-doped!
        ("MgLiRuH6", "Mg", "Li", "Ru", 6.52, 0.254),  # 17e t2g^5 hole-doped!
        ("MgNaRuH6", "Mg", "Na", "Ru", 6.70, 0.248),  # 17e t2g^5 hole-doped!
        ("MgKOsH6",  "Mg", "K",  "Os", 7.02, 0.238),  # 17e t2g^5 hole-doped!
    ]
    results = []
    for args in targets:
        try:
            results.append(test_one_hydride(*args, pseudo_dir, upf_map, mpi, npool, env))
        except Exception as exc:
            print(f"[p2-17e] {args[0]} ERR: {exc}", flush=True)
            results.append({"formula": args[0], "error": str(exc)})

    (OUT_DIR / "phase2_17e_results.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "results": results}, indent=2)
    )
    with tarfile.open("/content/p2_17e_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 10_000_000 and "dvscf" not in p.name:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[p2-17e] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
