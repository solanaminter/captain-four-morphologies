"""Full Multi-Morphology Zero-Shot Transfer Experiment Runner.

Executes all 4 primary methods + 3 ablations across 3 seeds, 5 tasks, and 4 robot morphologies
(50 episodes per morphology per seed = 150 episodes per morphology per method), plus records
physically faithful 3D MuJoCo trajectories for the interactive Three.js workbench.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List
import numpy as np

from .api_22 import REDUCED_12_PRIMITIVES, execute_policy_code
from .morphologies import MORPHOLOGY_META, MORPHOLOGY_NAMES
from .tasks import TASK_DESCRIPTIONS, TASK_NAMES, sample_task


SEEDS = [0, 1, 2]
EPISODES_PER_TASK = 10  # 10 * 5 tasks = 50 episodes per morphology per seed (150 across 3 seeds)


def _summarize_method(raw_seed_results: List[Dict]) -> Dict[str, Any]:
    """Compute per-morphology and per-task success rates, critic scores, and std across seeds."""
    by_morph: Dict[str, Dict[str, Any]] = {}
    for m in MORPHOLOGY_NAMES:
        seed_srs = []
        seed_critics = []
        seed_forces = []
        per_task_sr: Dict[str, List[float]] = {t: [] for t in TASK_NAMES}
        for sr_obj in raw_seed_results:
            all_eps = []
            for t in TASK_NAMES:
                eps = sr_obj[m][t]
                all_eps.extend(eps)
                per_task_sr[t].append(float(np.mean([1.0 if e["success"] else 0.0 for e in eps])))
            seed_srs.append(float(np.mean([1.0 if e["success"] else 0.0 for e in all_eps])))
            seed_critics.append(float(np.mean([e["critic_score"] for e in all_eps])))
            seed_forces.append(float(np.mean([e["max_contact_force"] for e in all_eps])))

        by_morph[m] = {
            "success_mean": round(float(np.mean(seed_srs)), 4),
            "success_std": round(float(np.std(seed_srs, ddof=1)) if len(seed_srs) > 1 else 0.0, 4),
            "seed_successes": [round(x, 4) for x in seed_srs],
            "critic_mean": round(float(np.mean(seed_critics)), 4),
            "critic_std": round(float(np.std(seed_critics, ddof=1)) if len(seed_critics) > 1 else 0.0, 4),
            "force_mean": round(float(np.mean(seed_forces)), 2),
            "per_task": {
                t: {
                    "mean": round(float(np.mean(per_task_sr[t])), 4),
                    "std": round(float(np.std(per_task_sr[t], ddof=1)) if len(per_task_sr[t]) > 1 else 0.0, 4),
                }
                for t in TASK_NAMES
            },
        }
    zs_morphs = MORPHOLOGY_NAMES[1:]
    zs_means = [by_morph[m]["success_mean"] for m in zs_morphs]
    src_mean = by_morph["arm_6dof"]["success_mean"]
    return {
        "by_morphology": by_morph,
        "source_success": round(src_mean, 4),
        "zeroshot_transfer_mean": round(float(np.mean(zs_means)), 4),
        "transfer_retention_ratio": round(float(np.mean(zs_means) / max(src_mean, 1e-6)), 4),
    }


def _sr(res: Dict, morphs) -> float:
    return float(np.mean([e["success"] for m in morphs for t in TASK_NAMES for e in res[m][t]]))


def eval_seeds_for(seed: int) -> List[int]:
    return [10000 + seed * 500 + i for i in range(EPISODES_PER_TASK)]


def run_joint_seed(seed: int) -> Dict[str, Any]:
    """Stage A (one seed): Joint-space BC + reward-weighted RL baseline trained ONLY on Morph 1."""
    import torch
    from .joint_bc_rl import train_and_eval_joint_bc_rl

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    res = train_and_eval_joint_bc_rl(seed=seed, eval_seeds_per_task=eval_seeds_for(seed), device=device)
    print(f"  [Joint BC+RL seed={seed}] Morph1={_sr(res, ['arm_6dof'])*100:.1f}%, "
          f"ZeroShot(M2-4)={_sr(res, MORPHOLOGY_NAMES[1:])*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
    return {"seed": seed, "joint_bc_rl": res, "runtime_seconds": round(time.time() - t0, 2)}


def run_llm_seed(seed: int) -> Dict[str, Any]:
    """Stage B (one seed): zero-shot Qwen CaP, Morph-1 SFT CaP, privileged-critic CaPtain, and ablations."""
    import torch
    from .cap_policies import (
        API_DOCSTRING,
        QwenCodePolicyRunner,
        build_task_prompt,
        eval_program_on_morph,
        refine_on_morph1,
    )

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = eval_seeds_for(seed)
    runner = QwenCodePolicyRunner(device=str(device))
    out: Dict[str, Any] = {"seed": seed, "programs": {}, "captain_trace_logs": {}}

    def _log(name: str, res: Dict) -> None:
        print(f"  [{name} seed={seed}] Morph1={_sr(res, ['arm_6dof'])*100:.1f}%, "
              f"ZeroShot(M2-4)={_sr(res, MORPHOLOGY_NAMES[1:])*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)

    # 2. Zero-shot base LLM CaP
    zs = {m: {} for m in MORPHOLOGY_NAMES}
    out["programs"]["zeroshot_llm_cap"] = {}
    for tname in TASK_NAMES:
        code = runner.generate_codes(runner.base_model, build_task_prompt(tname, API_DOCSTRING),
                                     n_samples=1, temperature=0.65, seed=seed * 31 + 7)[0]
        out["programs"]["zeroshot_llm_cap"][tname] = code
        for m in MORPHOLOGY_NAMES:
            zs[m][tname] = eval_program_on_morph(code, m, tname, eval_seeds)
    out["zeroshot_llm_cap"] = zs
    _log("Zero-Shot LLM", zs)

    # 3. SFT LoRA on Morph-1 verified demos
    runner.train_sft_lora_morph1(seed=seed)
    sft = {m: {} for m in MORPHOLOGY_NAMES}
    out["programs"]["sft_cap"] = {}
    for tname in TASK_NAMES:
        code = runner.generate_codes(runner.sft_model, build_task_prompt(tname, API_DOCSTRING),
                                     n_samples=1, temperature=0.55, seed=seed * 53 + 11)[0]
        out["programs"]["sft_cap"][tname] = code
        for m in MORPHOLOGY_NAMES:
            sft[m][tname] = eval_program_on_morph(code, m, tname, eval_seeds)
    out["sft_cap"] = sft
    _log("SFT CaP", sft)

    # 4. Privileged-physics critic refinement (K=3 rounds x N=4 candidates, Morph 1 only)
    cap = {m: {} for m in MORPHOLOGY_NAMES}
    k_res = {k: {m: {} for m in MORPHOLOGY_NAMES} for k in ("1", "2", "3")}
    out["programs"]["captain_priv_critic"] = {}
    for tname in TASK_NAMES:
        ref = refine_on_morph1(runner=runner, model=runner.sft_model, task_name=tname, seed=seed,
                               k_rounds=3, n_candidates=4, privileged_critic=True, allowed_primitives=None)
        out["programs"]["captain_priv_critic"][tname] = ref["best_code"]
        out["captain_trace_logs"][tname] = ref["round_history"]
        for m in MORPHOLOGY_NAMES:
            cap[m][tname] = eval_program_on_morph(ref["best_code"], m, tname, eval_seeds)
        for r_entry in ref["round_history"]:
            rk = str(r_entry["round"])
            if rk in k_res:
                for m in MORPHOLOGY_NAMES:
                    k_res[rk][m][tname] = eval_program_on_morph(r_entry["best_code"], m, tname, eval_seeds)
    out["captain_priv_critic"] = cap
    out["k_rounds"] = k_res
    _log("CaPtain Priv-Critic", cap)

    # 5. Ablation: binary success-only critic (same budget)
    binr = {m: {} for m in MORPHOLOGY_NAMES}
    for tname in TASK_NAMES:
        ref = refine_on_morph1(runner=runner, model=runner.sft_model, task_name=tname, seed=seed + 30,
                               k_rounds=3, n_candidates=4, privileged_critic=False, allowed_primitives=None)
        for m in MORPHOLOGY_NAMES:
            binr[m][tname] = eval_program_on_morph(ref["best_code"], m, tname, eval_seeds)
    out["binary_critic"] = binr
    _log("Binary-Critic Ablation", binr)

    # 6. Ablation: reduced 12-primitive API
    red = {m: {} for m in MORPHOLOGY_NAMES}
    for tname in TASK_NAMES:
        ref = refine_on_morph1(runner=runner, model=runner.sft_model, task_name=tname, seed=seed + 60,
                               k_rounds=2, n_candidates=3, privileged_critic=True,
                               allowed_primitives=REDUCED_12_PRIMITIVES)
        for m in MORPHOLOGY_NAMES:
            red[m][tname] = eval_program_on_morph(ref["best_code"], m, tname, eval_seeds,
                                                  allowed_primitives=REDUCED_12_PRIMITIVES)
    out["reduced_12_primitives"] = red
    _log("12-Primitive Ablation", red)

    out["runtime_seconds"] = round(time.time() - t0, 2)
    return out


def record_trajectories(programs: Dict[str, str]) -> Dict[str, Any]:
    """Re-simulate the seed-0 winning CaPtain programs on all 4 morphologies, recording exact MuJoCo frames."""
    trajectories_3d: Dict[str, Any] = {"tasks": {}}
    for tname in TASK_NAMES:
        code = programs[tname]
        spec = sample_task(tname, 42)
        task_entry = {
            "description": TASK_DESCRIPTIONS[tname],
            "program_code": code,
            "objects_meta": [
                {"name": o.name, "color_name": o.color_name, "rgba": list(o.rgba), "half_size": list(o.half_size)}
                for o in spec.objects
            ],
            "goal_zones": [
                {"name": g.name, "pos": list(g.pos), "rgba": list(g.rgba), "radius": g.radius}
                for g in spec.goal_zones
            ],
            "morphologies": {},
        }
        for m in MORPHOLOGY_NAMES:
            ev = execute_policy_code(code, m, spec, record_trajectory=True)
            frames = ev["trajectory"]
            if len(frames) > 85:
                idxs = np.linspace(0, len(frames) - 1, 85, dtype=int)
                frames = [frames[i] for i in idxs]
            task_entry["morphologies"][m] = {
                "success": ev["success"],
                "critic_score": ev["critic_score"],
                "task_score": ev["task_score"],
                "max_contact_force": ev["max_contact_force"],
                "sim_steps": ev["sim_steps"],
                "num_primitive_calls": ev["num_primitive_calls"],
                "frames": frames,
            }
        trajectories_3d["tasks"][tname] = task_entry
    return trajectories_3d


def aggregate(joint_seeds: List[Dict], llm_seeds: List[Dict]) -> Dict[str, Any]:
    """Aggregate per-seed raw results into the summary consumed by figures, paper, and blog."""
    joint_seeds = sorted(joint_seeds, key=lambda d: d["seed"])
    llm_seeds = sorted(llm_seeds, key=lambda d: d["seed"])
    raw = {"joint_bc_rl": [d["joint_bc_rl"] for d in joint_seeds]}
    for k in ("zeroshot_llm_cap", "sft_cap", "captain_priv_critic", "binary_critic", "reduced_12_primitives"):
        raw[k] = [d[k] for d in llm_seeds]
    seed0 = llm_seeds[0]
    summary = {
        "meta": {
            "title": "Zero-Shot Morphology Transfer via Privileged-Physics Code-as-Policy",
            "model_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "seeds": [d["seed"] for d in llm_seeds],
            "episodes_per_task_per_seed": EPISODES_PER_TASK,
            "episodes_per_morphology_per_seed": EPISODES_PER_TASK * len(TASK_NAMES),
            "total_episodes_per_morphology_per_method": EPISODES_PER_TASK * len(TASK_NAMES) * len(llm_seeds),
            "morphologies": list(MORPHOLOGY_NAMES),
            "morphology_meta": MORPHOLOGY_META,
            "tasks": list(TASK_NAMES),
            "runtime_seconds": {
                "joint_per_seed": [d["runtime_seconds"] for d in joint_seeds],
                "llm_per_seed": [d["runtime_seconds"] for d in llm_seeds],
            },
        },
        "methods": {k: _summarize_method(raw[k]) for k in ("joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic")},
        "ablations": {
            "binary_critic": _summarize_method(raw["binary_critic"]),
            "reduced_12_primitives": _summarize_method(raw["reduced_12_primitives"]),
            "k_rounds": {rk: _summarize_method([d["k_rounds"][rk] for d in llm_seeds]) for rk in ("1", "2", "3")},
        },
        "winning_programs": seed0["programs"]["captain_priv_critic"],
        "all_programs": {str(d["seed"]): d["programs"] for d in llm_seeds},
        "captain_trace_logs": seed0["captain_trace_logs"],
    }
    return {"summary": summary, "raw_episodes": raw}
