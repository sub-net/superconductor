"""Local runner to finish Objective 4 Stage-3 300 K MD on remaining 8 winners and merge results."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/obj4_hull_hp_md_out")
REMOTE_SCRIPT = Path("scripts/colab_obj4_md_only.py")


def main() -> None:
    assert_budget_and_clean()
    sources = {
        "NaCaB6C6":  Path("results/colab_gpu_out/relaxed_cifs/NaCaB6C6_relaxed.cif"),
        "NH4SrB6C6": Path("results/round3_gpu_out/relaxed_cifs/NH4SrB6C6_relaxed.cif"),
        "NH4PbB6C6": Path("results/round3_gpu_out/relaxed_cifs/NH4PbB6C6_relaxed.cif"),
        "SnB3C7":    Path("results/round3_gpu_out/relaxed_cifs/SnB3C7_relaxed.cif"),
        "PbB3C7":    Path("results/round3_gpu_out/relaxed_cifs/PbB3C7_relaxed.cif"),
        "InB2C8":    OUT_LOCAL / "bundle" / "InB2C8.cif",
    }
    tar_path = OUT_LOCAL / "obj4_md_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, p in sources.items():
            if p.exists():
                tf.add(p, arcname=f"{name}.cif")

    with ColabSessionGuard(
        session="sc-obj4-md",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=18,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/obj4_md_work.tar.gz")
        res = cb.exec_file(REMOTE_SCRIPT, timeout_s=900, stream=True)
        if res.returncode != 0:
            raise RuntimeError(f"Objective 4 MD finish failed (rc={res.returncode})")
        local_tar = OUT_LOCAL / "obj4_md_out.tar.gz"
        cb.download("/content/obj4_md_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    partial = json.loads((OUT_LOCAL / "obj4_partial_from_log.json").read_text())
    rest = json.loads((OUT_LOCAL / "obj4_md_rest.json").read_text())
    merged = {
        "hull_and_hp": partial["hull_and_hp"],
        "md_300k": partial["md_300k"] + rest["md_300k"],
    }
    (OUT_LOCAL / "obj4_hull_hp_md.json").write_text(json.dumps(merged, indent=2))
    record_stage("Objective4_Hull_HP_MD", "ok", {"n_hull": len(merged["hull_and_hp"]), "n_md": len(merged["md_300k"])})
    print(f"Merged Objective 4 complete: {len(merged['hull_and_hp'])} hull curves, {len(merged['md_300k'])} MD runs!", flush=True)


if __name__ == "__main__":
    main()
