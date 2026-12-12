"""Local failsafe runner for Objective 2 (QE 7.6 DFT + PDOS on XYB4C16 survivors + InB2C8/GaB2C8 controls)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_round2_batch import write_general_cif
from scripts.export_round3_batch import build_fm3m_cage
from scripts.ledger import assert_budget_and_clean, record_stage

R4_CIFS = Path("results/round4_gpu_out/relaxed_cifs")
OUT_LOCAL = Path("results/obj2_qe76_out")
REMOTE_SCRIPT = Path("scripts/colab_obj2_xyb4c16.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    work_local = OUT_LOCAL / "bundle"
    work_local.mkdir(exist_ok=True)

    # Export InB2C8 and GaB2C8 controls at Li et al. (PRB 2024) equilibrium lattice ~7.04 A
    for name, el, a in [("InB2C8", "In", 7.04), ("GaB2C8", "Ga", 7.00)]:
        cell, atoms = build_fm3m_cage(el, a, extra_b_on_c=0)
        write_general_cif(name, cell, atoms, work_local / f"{name}.cif")

    tar_path = OUT_LOCAL / "obj2_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name in ("InB2C8", "GaB2C8"):
            tf.add(work_local / f"{name}.cif", arcname=f"{name}.cif")
        for name in ("KInB4C16", "KSnB4C16", "KSrB4C16", "RbPbB4C16"):
            tf.add(R4_CIFS / f"{name}_relaxed.cif", arcname=f"{name}.cif")

    print("Arming OS-level 20-minute systemd killswitch and starting Colab VM for Objective 2...", flush=True)
    with ColabSessionGuard(
        session="sc-obj2-qe76",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/obj2_work.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/obj2_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/obj2_work.tar.gz').extractall(p); print('Unpacked:', sorted(x.name for x in p.glob('*.cif')))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1050, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 2 QE 7.6 failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "obj2_out.tar.gz"
        cb.download("/content/obj2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj2_dft_results.json").read_text())
    record_stage("Objective2_XYB4C16_DFT", "ok", {"n_ok": sum(1 for r in res["results"] if r.get("status") == "ok"), "results": res["results"]})


if __name__ == "__main__":
    main()
