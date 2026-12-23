"""Archive exact rank-10 Ccce polar symmetry-sector force projection (P_pol) and
equatorial Ni-O-Ni link-angle geometry for the C2 configuration.

Reproduces Codex Astra xhigh Round 3B independent symmetry verification:
  - Constructs the 72x72 Cartesian representation D(g) of all 8 Ccce parent operations
    directly from the archived parent coordinates.
  - Builds P_pol = (1/8) sum_g chi_{[110]}(g) D(g) with rigid translation removed (rank 10).
  - Evaluates ||P_pol Delta F|| for pure Q1, pure Q2, mixed (+Q1,+Q2), and mixed (-Q1,+Q2),
    and the normalized cosine overlap between the two opposite-Q1 polar-force vectors.
  - Computes exact periodic in-plane Ni-O-Ni link angles for all 8 equatorial oxygens
    (O8-O11 vs O20-O23) in the Job 4E C2 configuration.

Writes:
  - results/phase10_v4_out/v40_polar_sector_audit.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

V4_DIR = Path("results/phase10_v4_out")
OUT_JSON = V4_DIR / "v40_polar_sector_audit.json"


def find_ccce_symops(cell: np.ndarray, cart0: np.ndarray, sp_nm: list[str]) -> list[tuple[np.ndarray, list[int]]]:
    """Directly discover all exact orthogonal + lattice-translation symmetry operations of parent Ccce."""
    inv_cell = np.linalg.inv(cell)
    frac0 = (cart0 @ inv_cell) % 1.0
    # Candidate orthorhombic point operations in Cartesian frame: diag(sx, sy, sz) and swap_xy * diag(sx, sy, sz)
    cand_r = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cand_r.append(np.diag([sx, sy, sz]))
                cand_r.append(np.array([[0.0, sx, 0.0], [sy, 0.0, 0.0], [0.0, 0.0, sz]]))
    la_idxs = [i for i, s in enumerate(sp_nm) if s == "La"]
    ops = []
    for r_cart in cand_r:
        # Check lattice preservation: (cell @ r_cart.T) @ inv_cell must be integer matrix
        r_f = cell @ r_cart.T @ inv_cell
        if np.max(np.abs(r_f - np.round(r_f))) > 1e-4:
            continue
        # Test candidate translations mapping La[0] -> each La
        for j_la in la_idxs:
            t_cart = cart0[j_la] - (r_cart @ cart0[la_idxs[0]])
            perm = []
            ok = True
            for i in range(len(sp_nm)):
                img_f = ((r_cart @ cart0[i] + t_cart) @ inv_cell) % 1.0
                diffs = frac0 - img_f[None, :]
                diffs -= np.round(diffs)
                dists = np.linalg.norm(diffs @ cell, axis=1)
                j = int(np.argmin(dists))
                if dists[j] > 1e-3 or sp_nm[j] != sp_nm[i]:
                    ok = False
                    break
                perm.append(j)
            if ok:
                ops.append((r_cart, perm))
    return ops


def main() -> None:
    j4a1 = json.loads((V4_DIR / "v40_job4a1_matched_curvature.json").read_text())
    j4d = json.loads((V4_DIR / "v40_job4d_decisive_controls.json").read_text())
    j4g3 = json.loads((V4_DIR / "v40_job4g3_c2_polished.json").read_text())

    cell = np.array(j4a1["cell_ang_rh"], float)
    inv_cell = np.linalg.inv(cell)
    sp_afm = j4a1["species_afm"]
    sp_nm = ["Ni" if s.startswith("Ni") else s for s in sp_afm]
    cart0 = np.array(j4a1["runs"]["parent_polish"]["coords_cart_ang"], float)

    ops = find_ccce_symops(cell, cart0, sp_nm)
    assert len(ops) == 8, f"Expected 8 Ccce ops, got {len(ops)}"

    # Polar [110] direction unit vector in Cartesian frame
    e_pol = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)

    # Build 72x72 Cartesian representation D(g) and polar character chi_{[110]}(g)
    nat = 24
    p_pol = np.zeros((3 * nat, 3 * nat), float)
    for r_cart, perm in ops:
        chi = float(np.dot(e_pol, r_cart @ e_pol))
        assert abs(abs(chi) - 1.0) < 1e-6, f"Unexpected character {chi}"
        chi_i = int(round(chi))
        d_mat = np.zeros((3 * nat, 3 * nat), float)
        for i, j in enumerate(perm):
            d_mat[3 * j : 3 * j + 3, 3 * i : 3 * i + 3] = r_cart
        p_pol += chi_i * d_mat / len(ops)

    # Remove uniform rigid translation along [110]
    t_vec = np.tile(e_pol, nat)
    t_vec /= np.linalg.norm(t_vec)
    p_pol_opt = p_pol - np.outer(t_vec, t_vec) @ p_pol
    p_pol_opt = 0.5 * (p_pol_opt + p_pol_opt.T)
    eigs_p = np.linalg.eigvalsh(p_pol_opt)
    rank = int(np.sum(eigs_p > 0.5))
    assert rank == 10, f"Expected rank 10 polar optical projector, got {rank}"

    # Project matched force differences onto rank-10 polar sector
    f0_a1 = np.array(j4a1["runs"]["base"]["forces_ev_a"], float).ravel()
    f0_4d = np.array(j4d["partA_sh9"]["base"]["forces_ev_a"], float).ravel()

    df_q1 = np.array(j4d["partA_sh9"]["pure_m1_p0p015"]["forces_ev_a"], float).ravel() - f0_4d
    df_q2 = np.array(j4a1["runs"]["m2_p0p040"]["forces_ev_a"], float).ravel() - f0_a1
    df_pp = np.array(j4a1["runs"]["mix_m1_m2"]["forces_ev_a"], float).ravel() - f0_a1
    df_mp = np.array(j4d["partA_sh9"]["mix_m1neg_m2pos"]["forces_ev_a"], float).ravel() - f0_4d

    v_q1 = p_pol_opt @ df_q1
    v_q2 = p_pol_opt @ df_q2
    v_pp = p_pol_opt @ df_pp
    v_mp = p_pol_opt @ df_mp

    cos_overlap = float(np.dot(v_pp, v_mp) / (np.linalg.norm(v_pp) * np.linalg.norm(v_mp)))

    # Common-reference check (using 4A1 base for all four)
    v_mp_common = p_pol_opt @ (np.array(j4d["partA_sh9"]["mix_m1neg_m2pos"]["forces_ev_a"], float).ravel() - f0_a1)
    cos_common = float(np.dot(v_pp, v_mp_common) / (np.linalg.norm(v_pp) * np.linalg.norm(v_mp_common)))

    # Exact equatorial oxygen Ni-O-Ni link angles in Stage-3 polished Job 4G3 C2 configuration
    cart_c2 = np.array(j4g3["tight_afm"]["coords_cart_ang"], float)
    ni_idxs = [4, 5, 16, 17]
    oeq_idxs = [8, 9, 10, 11, 20, 21, 22, 23]
    def pvec(a, b):
        d = (b - a) @ inv_cell; d -= np.round(d); return d @ cell

    oeq_links = {}
    for oi in oeq_idxs:
        dists = sorted([(float(np.linalg.norm(pvec(cart_c2[oi], cart_c2[ni]))), ni) for ni in ni_idxs])
        n1, n2 = dists[0][1], dists[1][1]
        v1 = pvec(cart_c2[oi], cart_c2[n1])
        v2 = pvec(cart_c2[oi], cart_c2[n2])
        ang = math.degrees(math.acos(np.clip(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0)))
        pdos_rec = j4g3["pdos"]["atom_pdos"][f"atom_{oi}_O_p"]
        oeq_links[f"O_{oi}"] = {
            "bonded_ni": [n1, n2],
            "distances_ang": [round(dists[0][0], 5), round(dists[1][0], 5)],
            "ni_o_ni_angle_deg": round(ang, 3),
            "unocc_o2p_0_to_2p5": pdos_rec["unocc_0_2p5_ev"],
        }

    out = {
        "method": "Exact 72D Ccce polar-[110] optical symmetry projector (rank 10) force-sector audit and C2 equatorial Ni-O-Ni link-angle classification",
        "n_parent_symops": len(ops),
        "polar_optical_projector_rank": rank,
        "polar_force_sector_norms_mev_per_a": {
            "pure_Q1_0p015": round(float(np.linalg.norm(v_q1)) * 1000.0, 4),
            "pure_Q2_0p040": round(float(np.linalg.norm(v_q2)) * 1000.0, 4),
            "mix_posQ1_posQ2": round(float(np.linalg.norm(v_pp)) * 1000.0, 4),
            "mix_negQ1_posQ2": round(float(np.linalg.norm(v_mp)) * 1000.0, 4),
        },
        "mixed_pair_cosine_overlap_matched_base": round(cos_overlap, 6),
        "mixed_pair_cosine_overlap_common_base": round(cos_common, 6),
        "c2_equatorial_oxygen_links": oeq_links,
        "c2_equatorial_group_means": {
            "O8_to_O11_angle_deg": round(float(np.mean([oeq_links[f"O_{i}"]["ni_o_ni_angle_deg"] for i in (8, 9, 10, 11)])), 3),
            "O8_to_O11_unocc_o2p": round(float(np.mean([oeq_links[f"O_{i}"]["unocc_o2p_0_to_2p5"] for i in (8, 9, 10, 11)])), 5),
            "O20_to_O23_angle_deg": round(float(np.mean([oeq_links[f"O_{i}"]["ni_o_ni_angle_deg"] for i in (20, 21, 22, 23)])), 3),
            "O20_to_O23_unocc_o2p": round(float(np.mean([oeq_links[f"O_{i}"]["unocc_o2p_0_to_2p5"] for i in (20, 21, 22, 23)])), 5),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
