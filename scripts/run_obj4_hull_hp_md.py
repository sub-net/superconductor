"""Local failsafe runner for Objective 4 (competing-phase convex hull, H(P) window, and 300 K MD)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_round2_batch import write_general_cif
from scripts.export_round3_batch import build_fm3m_cage
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/obj4_hull_hp_md_out")
REMOTE_SCRIPT = Path("scripts/colab_obj4_hull_hp_md.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    bundle = OUT_LOCAL / "bundle"
    bundle.mkdir(exist_ok=True)

    # Collect relaxed CIFs of all key winners + controls
    sources = {
        "SrB3C3":    Path("results/colab_gpu_out/relaxed_cifs/SrB3C3_relaxed.cif"),
        "RbPbB6C6":  Path("results/colab_gpu_out/relaxed_cifs/RbPbB6C6_relaxed.cif"),
        "KCaB6C6":   Path("results/colab_gpu_out/relaxed_cifs/KCaB6C6_relaxed.cif"),
        "NaSrB6C6":  Path("results/colab_dft_out/relaxed_extra/NaSrB6C6_relaxed.cif"),
        "NH4SrB6C6": Path("results/round3_gpu_out/relaxed_cifs/NH4SrB6C6_relaxed.cif"),
        "NH4CaB6C6": Path("results/round3_gpu_out/relaxed_cifs/NH4CaB6C6_relaxed.cif"),
        "NH4PbB6C6": Path("results/round3_gpu_out/relaxed_cifs/NH4PbB6C6_relaxed.cif"),
        "SnB3C7":    Path("results/round3_gpu_out/relaxed_cifs/SnB3C7_relaxed.cif"),
        "PbB3C7":    Path("results/round3_gpu_out/relaxed_cifs/PbB3C7_relaxed.cif"),
        "SrB3C7":    Path("results/round3_gpu_out/relaxed_cifs/SrB3C7_relaxed.cif"),
        "KInB4C16":  Path("results/round4_gpu_out/relaxed_cifs/KInB4C16_relaxed.cif"),
        "KSnB4C16":  Path("results/round4_gpu_out/relaxed_cifs/KSnB4C16_relaxed.cif"),
        "KSrB4C16":  Path("results/round4_gpu_out/relaxed_cifs/KSrB4C16_relaxed.cif"),
        "RbPbB4C16": Path("results/round4_gpu_out/relaxed_cifs/RbPbB4C16_relaxed.cif"),
    }
    for name, el, a in [("InB2C8", "In", 7.04), ("GaB2C8", "Ga", 7.00), ("TlB2C8", "Tl", 7.04)]:
        cell, atoms = build_fm3m_cage(el, a, extra_b_on_c=0)
        p = bundle / f"{name}.cif"
        write_general_cif(name, cell, atoms, p)
        sources[name] = p

    tar_path = OUT_LOCAL / "obj4_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, p in sources.items():
            if p.exists():
                tf.add(p, arcname=f"{name}.cif")

    print("Arming OS-level 20-minute systemd killswitch for Objective 4 (Hull + H(P) + 300 K MD)...", flush=True)
    with ColabSessionGuard(
        session="sc-obj4-hull",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/obj4_work.tar.gz")
        cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/obj4_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/obj4_work.tar.gz').extractall(p)"
        )
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1000, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 4 failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "obj4_out.tar.gz"
        cb.download("/content/obj4_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj4_hull_hp_md.json").read_text())
    record_stage("Objective4_Hull_HP_MD", "ok", {"n_hull": len(res["hull_and_hp"]), "n_md": len(res["md_300k"])})


if __name__ == "__main__":
    main()
