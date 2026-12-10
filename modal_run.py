"""Modal GPU Entrypoint for CaPtain Four-Morphology Zero-Shot Transfer Experiment.

Usage:
  modal run modal_run.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import modal


app = modal.App("captain-four-morphologies")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "mujoco>=3.1.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "torch>=2.2.0",
        "transformers>=4.44.0",
        "peft>=0.12.0",
        "accelerate>=0.33.0",
        "safetensors>=0.4.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, cpu=8.0, memory=8192, timeout=3600)
def run_joint_seed_remote(seed: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from src.experiment import run_joint_seed

    return run_joint_seed(seed)


@app.function(image=image, gpu="A10G", cpu=8.0, memory=16384, timeout=3600)
def run_llm_seed_remote(seed: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from src.experiment import run_llm_seed

    return run_llm_seed(seed)


@app.local_entrypoint()
def main(stage: str = "all"):
    """Run per-seed stages in parallel on Modal; each seed's raw output is saved as soon as it returns
    (results/per_seed/*.json), so finished seeds are never recomputed. Aggregation + 3D trajectory
    recording (pure MuJoCo) run locally afterwards."""
    from src.experiment import SEEDS, aggregate, record_trajectories

    out_dir = Path("results")
    seed_dir = out_dir / "per_seed"
    seed_dir.mkdir(parents=True, exist_ok=True)

    def _missing(prefix):
        return [s for s in SEEDS if not (seed_dir / f"{prefix}_seed{s}.json").exists()]

    calls = []
    if stage in ("all", "joint"):
        calls += [("joint", s, run_joint_seed_remote.spawn(s)) for s in _missing("joint")]
    if stage in ("all", "llm"):
        calls += [("llm", s, run_llm_seed_remote.spawn(s)) for s in _missing("llm")]
    for prefix, s, fc in calls:
        res = fc.get()
        (seed_dir / f"{prefix}_seed{s}.json").write_text(json.dumps(res))
        print(f"saved {prefix}_seed{s}.json", flush=True)

    if _missing("joint") or _missing("llm"):
        print("Some seeds missing; rerun to resume.")
        return

    joint = [json.loads((seed_dir / f"joint_seed{s}.json").read_text()) for s in SEEDS]
    llm = [json.loads((seed_dir / f"llm_seed{s}.json").read_text()) for s in SEEDS]
    agg = aggregate(joint, llm)
    summary = agg["summary"]
    trajectories_3d = record_trajectories(summary["winning_programs"])

    (out_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "raw_episodes.json").write_text(json.dumps(agg["raw_episodes"]))
    (out_dir / "trajectories_3d.json").write_text(json.dumps(trajectories_3d))

    # Also write clean CSV transfer table
    csv_path = out_dir / "transfer_matrix.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "method",
            "morphology",
            "success_mean",
            "success_std",
            "critic_mean",
            "critic_std",
            "force_mean_N",
        ])
        for mname, mdata in summary["methods"].items():
            for morph, stats in mdata["by_morphology"].items():
                w.writerow([
                    mname,
                    morph,
                    stats["success_mean"],
                    stats["success_std"],
                    stats["critic_mean"],
                    stats["critic_std"],
                    stats["force_mean"],
                ])
        for aname in ("binary_critic", "reduced_12_primitives"):
            for morph, stats in summary["ablations"][aname]["by_morphology"].items():
                w.writerow([
                    f"ablation_{aname}",
                    morph,
                    stats["success_mean"],
                    stats["success_std"],
                    stats["critic_mean"],
                    stats["critic_std"],
                    stats["force_mean"],
                ])

    print("\n=== HEADLINE TRANSFER MATRIX (Success Rate %) ===")
    header = f"{'Method':24s} | {'6-DoF Arm (Src)':15s} | {'4-DoF Gantry':12s} | {'2-Link Planar':13s} | {'Dual-Arm':10s} | {'ZS Mean':8s}"
    print(header)
    print("-" * len(header))
    for mname, mdata in summary["methods"].items():
        bm = mdata["by_morphology"]
        print(
            f"{mname:24s} | {bm['arm_6dof']['success_mean']*100:14.1f}% | "
            f"{bm['gantry_4dof']['success_mean']*100:11.1f}% | "
            f"{bm['planar_2link']['success_mean']*100:12.1f}% | "
            f"{bm['bimanual_dual']['success_mean']*100:9.1f}% | "
            f"{mdata['zeroshot_transfer_mean']*100:7.1f}%"
        )
    print(f"\nSaved results to {out_dir.resolve()}")
