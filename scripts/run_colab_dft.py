"""Local orchestrator for Stage 4: extra compact clathrate GPU screen + real Quantum ESPRESSO DFT & DFPT."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from sc_discover.generator import generate_all_candidates
from sc_discover.qe_export import write_cif

EXTRA_FORMULAS = [
    "CaB3C3",
    "NaCaB6C6",
    "NaSrB6C6",
    "NaBaB6C6",
    "KMgB6C6",
    "LiCaB6C6",
    "LiSrB6C6",
    "LiBaB6C6",
]

WORK_LOCAL = Path("results/colab_dft_bundle")
OUT_LOCAL = Path("results/colab_dft_out")
PREV_RELAXED = Path("results/colab_gpu_out/relaxed_cifs")
REMOTE_SCRIPT = Path("scripts/colab_dft_stage.py")


def main() -> None:
    WORK_LOCAL.mkdir(parents=True, exist_ok=True)
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    extra_dir = WORK_LOCAL / "extra_cifs"
    extra_dir.mkdir(exist_ok=True)

    by_formula = {c.formula: c for c in generate_all_candidates()}
    manifest = []
    for f in EXTRA_FORMULAS:
        cand = by_formula[f]
        d_min = write_cif(cand, extra_dir / f"{f}.cif")
        manifest.append({"formula": f, "cif_file": f"{f}.cif", "min_dist_init": round(d_min, 4)})
    (WORK_LOCAL / "extra_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Pack extra CIFs + previously relaxed CIFs into one tar.gz
    tar_path = WORK_LOCAL / "dft_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(WORK_LOCAL / "extra_manifest.json", arcname="extra_manifest.json")
        for p in sorted(extra_dir.glob("*.cif")):
            tf.add(p, arcname=f"extra_cifs/{p.name}")
        for p in sorted(PREV_RELAXED.glob("*.cif")):
            tf.add(p, arcname=f"relaxed_prev/{p.name}")

    print("Arming OS-level 25-minute systemd killswitch and starting Colab G4 for Stage 4 (Compact Clathrates + QE DFT + DFPT)...", flush=True)
    with ColabSessionGuard(
        session="sc-discover-dft",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=55,
        ttl_minutes=25,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/dft_work.tar.gz")
        unpack = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/sc_dft_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/dft_work.tar.gz').extractall(p); print('Unpacked ok')"
        )
        print(unpack.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1250)
        print(run_res.stdout, flush=True)
        if run_res.stderr:
            print("STDERR:", run_res.stderr[-1500:], flush=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Stage 4 remote script failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "sc_dft_out.tar.gz"
        cb.download("/content/sc_dft_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded Stage 4 DFT/DFPT outputs to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
