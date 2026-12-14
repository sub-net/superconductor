"""Local failsafe runner for Phase-7 Stage P7-4 batches (4a, 4b, 4c, or strain5) on L4 8-core."""

from __future__ import annotations

import json
import math
import sys
import tarfile
from pathlib import Path
import numpy as np

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from sc_discover.eliashberg import allen_dynes_tc, parse_qe_a2f_dos, solve_eliashberg_tc_from_grid, spectral_moments
from sc_discover.descriptors import compute_zpe_mev_per_atom
from scripts.phase7_ledger import assert_p7_budget_and_clean, record_p7_stage

REMOTE_SCRIPT = Path("scripts/colab_phase7_stage4_dfpt_worker.py")
STAGE2_JSON = Path("results/phase7_stage2_screen_out/phase7_stage2_124_screen.json")


def _r3m_from_mace(rec: dict, strain_pct: float = 0.0) -> tuple[str, str, float, float]:
    cell = np.asarray(rec["cell"], dtype=float)
    a_r = float(np.mean([np.linalg.norm(v) for v in cell]))
    cos_ab = float(np.mean([
        np.dot(cell[0], cell[1]) / (np.linalg.norm(cell[0]) * np.linalg.norm(cell[1])),
        np.dot(cell[1], cell[2]) / (np.linalg.norm(cell[1]) * np.linalg.norm(cell[2])),
        np.dot(cell[0], cell[2]) / (np.linalg.norm(cell[0]) * np.linalg.norm(cell[2])),
    ]))
    a_hex = math.sqrt(2.0 * a_r * a_r * (1.0 - cos_ab))
    c_hex = math.sqrt(3.0 * a_r * a_r * (1.0 + 2.0 * cos_ab))
    if abs(strain_pct) > 1e-6:
        eps = strain_pct / 100.0
        a_hex = a_hex * (1.0 + eps)
        # Poisson c-axis response for layered nitride (nu_eff ~ 0.25 -> dc/c ~ -2*nu*eps)
        c_hex = c_hex * (1.0 - 0.50 * eps)
        a_r = math.sqrt(a_hex * a_hex / 3.0 + c_hex * c_hex / 9.0)
        cos_ab = (c_hex * c_hex / 9.0 - a_hex * a_hex / 6.0) / (a_r * a_r)
    lines = []
    for s, p in zip(rec["symbols"], rec["scaled_positions"]):
        z = float(np.mean(p)) % 1.0
        lines.append(f"  {s:<2s} {z:10.6f} {z:10.6f} {z:10.6f}")
    return f"ibrav=5, A={a_r:.6f}, cosAB={cos_ab:.8f}", "\n".join(lines), a_hex, c_hex


def build_batch_spec(batch: str) -> dict:
    s2 = json.loads(STAGE2_JSON.read_text())
    by_f = {r["formula"]: r for r in s2["results"]}

    def make_r3m(formula: str, name: str | None = None, strain_pct: float = 0.0) -> dict:
        r = by_f[formula]
        lat, pos, a_h, c_h = _r3m_from_mace(r, strain_pct=strain_pct)
        return {
            "name": name or f"{formula}_R3m",
            "formula": formula,
            "els": sorted(set(r["symbols"])),
            "nat": 4,
            "ibrav_line": lat,
            "pos_txt": pos,
            "a_hex_a": round(a_h, 4),
            "c_hex_a": round(c_h, 4),
            "strain_pct": strain_pct,
            "do_relax": True,
            "ecutwfc": 65.0,
            "ecutrho": 260.0,
            "k_coarse": "4 4 4 0 0 0",
            "k_dense": "12 12 12 0 0 0",
            "qgrid": [2, 2, 2],
        }

    def make_kagome(formula: str) -> dict:
        r = by_f[formula]
        a = 0.5 * (r["lengths_a"][0] + r["lengths_a"][1])
        c = r["lengths_a"][2]
        a_el, m_el = r["symbols"][0], r["symbols"][1]
        pos = (
            f"  {a_el:<2s} 0.000000 0.000000 0.000000\n"
            f"  {m_el:<2s} 0.500000 0.000000 0.500000\n"
            f"  {m_el:<2s} 0.000000 0.500000 0.500000\n"
            f"  {m_el:<2s} 0.500000 0.500000 0.500000\n"
            f"  B  0.3333333333 0.6666666667 0.000000\n"
            f"  B  0.6666666667 0.3333333333 0.000000"
        )
        return {
            "name": f"{formula}_P6mmm",
            "formula": formula,
            "els": sorted(set(r["symbols"])),
            "nat": 6,
            "ibrav_line": f"ibrav=4, A={a:.6f}, C={c:.6f}",
            "pos_txt": pos,
            "do_relax": False,  # Zero free internal coordinates by P6/mmm symmetry!
            "ecutwfc": 60.0,
            "ecutrho": 480.0,
            "k_coarse": "4 4 6 0 0 0",
            "k_dense": "8 8 12 0 0 0",
            "qgrid": [2, 2, 2],
        }

    def make_diboride(formula: str) -> dict:
        r = by_f[formula]
        a = 0.5 * (r["lengths_a"][0] + r["lengths_a"][1])
        c = r["lengths_a"][2]
        m1, m2 = r["symbols"][0], r["symbols"][1]
        zb1 = float(r["scaled_positions"][2][2]) % 1.0
        zb2 = (1.0 - zb1) % 1.0
        pos = (
            f"  {m1:<2s} 0.0000000000 0.0000000000 0.000000\n"
            f"  {m2:<2s} 0.0000000000 0.0000000000 0.500000\n"
            f"  B  0.3333333333 0.6666666667 {zb1:10.6f}\n"
            f"  B  0.6666666667 0.3333333333 {zb1:10.6f}\n"
            f"  B  0.3333333333 0.6666666667 {zb2:10.6f}\n"
            f"  B  0.6666666667 0.3333333333 {zb2:10.6f}"
        )
        return {
            "name": f"{formula}_P6m2",
            "formula": formula,
            "els": sorted(set(r["symbols"])),
            "nat": 6,
            "ibrav_line": f"ibrav=4, A={a:.6f}, C={c:.6f}",
            "pos_txt": pos,
            "do_relax": True,
            "ecutwfc": 65.0,
            "ecutrho": 260.0,
            "k_coarse": "4 4 2 0 0 0",
            "k_dense": "12 12 6 0 0 0",
            "qgrid": [2, 2, 2],
        }

    def make_mgb2(name: str, strain_pct: float = 0.0, commensurate: bool = False) -> dict:
        eps = strain_pct / 100.0
        a = 3.0747 * (1.0 + eps)
        # Poisson c-axis relaxation for MgB2 (nu_xz ~ 0.22 -> dc/c ~ -0.44 * eps)
        c = 3.5147 * (1.0 - 0.44 * eps)
        return {
            "name": name,
            "formula": "MgB2",
            "els": ["B", "Mg"],
            "nat": 3,
            "ibrav_line": f"ibrav=4, A={a:.6f}, C={c:.6f}",
            "pos_txt": "  Mg 0.0 0.0 0.0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5",
            "a_hex_a": round(a, 4),
            "c_hex_a": round(c, 4),
            "strain_pct": strain_pct,
            "do_relax": False,
            "ecutwfc": 75.0,
            "ecutrho": 600.0,
            "k_coarse": "8 8 4 0 0 0" if commensurate else "6 6 3 0 0 0",
            "k_dense": "24 24 12 0 0 0",
            "qgrid": [4, 4, 2],
            "tr2_ph": "1.0d-10" if commensurate else "1.0d-9",
            "alpha_mix": "0.7" if commensurate else "0.3",
        }

    def make_2h_namon2() -> dict:
        # 2H-P63/mmc (Delmas P2, 8 atoms, 24 sym ops! MACE E_hull -19.8 meV/at deeper than R3m, min_f=+1.67 THz!)
        pos = (
            "  Na 0.0000000000 0.0000000000 0.250000\n"
            "  Na 0.0000000000 0.0000000000 0.750000\n"
            "  Mo 0.3333333333 0.6666666667 0.000000\n"
            "  Mo 0.6666666667 0.3333333333 0.500000\n"
            "  N  0.6666666667 0.3333333333 0.110000\n"
            "  N  0.6666666667 0.3333333333 0.890000\n"
            "  N  0.3333333333 0.6666666667 0.390000\n"
            "  N  0.3333333333 0.6666666667 0.610000"
        )
        return {
            "name": "NaMoN2_2H",
            "formula": "NaMoN2",
            "els": ["Mo", "N", "Na"],
            "nat": 8,
            "ibrav_line": "ibrav=4, A=2.931000, C=11.813000",
            "pos_txt": pos,
            "do_relax": True,
            "ecutwfc": 65.0,
            "ecutrho": 260.0,
            "k_coarse": "4 4 2 0 0 0",
            "k_dense": "12 12 4 0 0 0",
            "qgrid": [2, 2, 1],
        }

    single_map = {
        "limon2": [make_r3m("LiMoN2")],
        "namon2": [make_r3m("NaMoN2")],
        "namon2_2h": [make_2h_namon2()],
        "kmon2":  [make_r3m("KMoN2")],
        "nawn2":  [make_r3m("NaWN2")],
        "kwn2":   [make_r3m("KWN2")],
        "yrh3b2": [make_kagome("YRh3B2")],
        "carh3b2":[make_kagome("CaRh3B2")],
        "mgscb4": [make_diboride("MgScB4")],
        "alscb4": [make_diboride("AlScB4")],
        "mgb2_strain": [
            make_mgb2("MgB2_eps_m3", -3.0),
            make_mgb2("MgB2_eps_p3", +3.0),
            make_mgb2("MgB2_eps_p5", +5.0),
        ],
        "mgb2_p2_comm": [
            make_mgb2("MgB2_eps_p2_comm", +2.0, commensurate=True),
        ],
        "limon2_m3": [make_r3m("LiMoN2", name="LiMoN2_eps_m3", strain_pct=-3.0)],
        "limon2_p3": [make_r3m("LiMoN2", name="LiMoN2_eps_p3", strain_pct=+3.0)],
        "limon2_p5": [make_r3m("LiMoN2", name="LiMoN2_eps_p5", strain_pct=+5.0)],
        "namon2_m3": [make_r3m("NaMoN2", name="NaMoN2_eps_m3", strain_pct=-3.0)],
        "namon2_p3": [make_r3m("NaMoN2", name="NaMoN2_eps_p3", strain_pct=+3.0)],
        "namon2_p5": [make_r3m("NaMoN2", name="NaMoN2_eps_p5", strain_pct=+5.0)],
        "kmon2_m3":  [make_r3m("KMoN2",  name="KMoN2_eps_m3",  strain_pct=-3.0)],
        "kmon2_p3":  [make_r3m("KMoN2",  name="KMoN2_eps_p3",  strain_pct=+3.0)],
        "kmon2_p5":  [make_r3m("KMoN2",  name="KMoN2_eps_p5",  strain_pct=+5.0)],
    }
    if batch in single_map:
        jobs = single_map[batch]
    elif batch == "4a":
        jobs = [make_r3m("LiMoN2"), make_r3m("NaMoN2")]
    elif batch == "4b":
        jobs = [make_r3m("KMoN2"), make_r3m("NaWN2")]
    elif batch == "4c":
        jobs = [make_kagome("YRh3B2"), make_diboride("MgScB4")]
    elif batch == "5a":
        # Epitaxial thin-film biaxial strain dome on KMoN2 (-3%, +3%, +5%) -> tuning 4.91 st/eV vHs onto E_F!
        jobs = [
            make_r3m("KMoN2", name="KMoN2_eps_m3", strain_pct=-3.0),
            make_r3m("KMoN2", name="KMoN2_eps_p3", strain_pct=+3.0),
            make_r3m("KMoN2", name="KMoN2_eps_p5", strain_pct=+5.0),
        ]
    elif batch == "5b":
        # Epitaxial thin-film biaxial strain dome on NaMoN2 (-3%, +3%, +5%)!
        jobs = [
            make_r3m("NaMoN2", name="NaMoN2_eps_m3", strain_pct=-3.0),
            make_r3m("NaMoN2", name="NaMoN2_eps_p3", strain_pct=+3.0),
            make_r3m("NaMoN2", name="NaMoN2_eps_p5", strain_pct=+5.0),
        ]
    else:
        raise ValueError(f"Unknown batch: {batch}")
    pp_family = "rrkjus" if batch in ("yrh3b2", "carh3b2", "mgb2_strain", "mgb2_p2_comm") else "sg15"
    return {"batch": batch, "pp_family": pp_family, "jobs": jobs}


def main() -> None:
    batch = sys.argv[1]
    assert_p7_budget_and_clean()
    spec = build_batch_spec(batch)
    out_local = Path(f"results/phase7_stage4_{batch}_out")
    out_local.mkdir(parents=True, exist_ok=True)
    spec_local = out_local / f"spec_{batch}.json"
    spec_local.write_text(json.dumps(spec, indent=2))

    print(f"Arming OS-level 32-minute systemd killswitch for Phase-7 Batch {batch} ({[j['name'] for j in spec['jobs']]})...", flush=True)
    with ColabSessionGuard(
        session=f"sc-p7-{batch[:12]}",
        gpu="L4",
        fallback_gpus=("CPU_HIGHMEM", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=32,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(spec_local, "/content/p7_stage4_spec.json")
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1800, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-7 Batch {batch} failed (rc={run_res.returncode})")
        local_tar = out_local / f"p7_stage4_{batch}.tar.gz"
        cb.download(f"/content/p7_stage4_{batch}.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(out_local, filter="data")
        local_tar.unlink(missing_ok=True)

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    # Solve exact canonical Matsubara ME + ZPE on every finished crystal right here!
    res_path = out_local / f"phase7_stage4_{batch}.json"
    res = json.loads(res_path.read_text())
    for r in res["results"]:
        if "error" in r:
            continue
        sub = out_local / r["name"]
        me_rows = []
        for idx in (2, 4, 6, 8):
            af = sub / f"a2F.dos{idx}"
            if af.exists():
                w, a2f = parse_qe_a2f_dos(af)
                lam, wlog, w2 = spectral_moments(w, a2f)
                tc10 = solve_eliashberg_tc_from_grid(w, a2f, mu_star=0.10)
                tc13 = solve_eliashberg_tc_from_grid(w, a2f, mu_star=0.13)
                ad10 = allen_dynes_tc(lam, wlog, mu_star=0.10, omega_2_k=w2)
                me_rows.append({
                    "sigma_ry": round(0.005 * idx, 4),
                    "lambda": round(lam, 4),
                    "omega_log_k": round(wlog, 1),
                    "omega_2_k": round(w2, 1),
                    "tc_me_010_k": round(tc10, 2),
                    "tc_me_013_k": round(tc13, 2),
                    "tc_ad_010_k": round(ad10, 2),
                })
        r["me_exact"] = me_rows
        phdos = sub / f"{r['name']}.phdos"
        if phdos.exists():
            nat = next(j["nat"] for j in spec["jobs"] if j["name"] == r["name"])
            r["zpe_mev_per_atom"] = compute_zpe_mev_per_atom(phdos, nat=nat)
        if me_rows:
            m0 = me_rows[0]
            print(f"[p7-{batch} ME] {r['name']:15s}: bz_min={r['bz_min_thz']} THz | ZPE={r.get('zpe_mev_per_atom')} meV/at | sigma=0.01: lam={m0['lambda']:.3f}, wlog={m0['omega_log_k']:.0f} K, Tc(0.10)={m0['tc_me_010_k']:.2f} K, Tc(0.13)={m0['tc_me_013_k']:.2f} K", flush=True)
    res_path.write_text(json.dumps(res, indent=2))
    record_p7_stage(f"Phase7_Batch_{batch}_75Ry_kjpaw_DFPT", "ok", {"jobs": [r.get("name") for r in res["results"]], "elapsed_s": res["total_elapsed_s"]})


if __name__ == "__main__":
    main()
