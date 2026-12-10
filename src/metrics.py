"""Statistical analysis, bootstrap 95% CIs, and significance tests for CaPtain Four-Morphologies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from scipy import stats

from .morphologies import MORPHOLOGY_NAMES
from .tasks import TASK_NAMES


def bootstrap_ci(values: List[float], n_boot: int = 4000, alpha: float = 0.05, seed: int = 42):
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lo, hi


def flatten_binary(raw_method: List[Dict], morphologies: List[str]) -> np.ndarray:
    vals = []
    for seed_obj in raw_method:
        for m in morphologies:
            for t in TASK_NAMES:
                for ep in seed_obj[m][t]:
                    vals.append(1.0 if ep["success"] else 0.0)
    return np.asarray(vals, dtype=float)


def compute_all_metrics(results_dir: Path = Path("results")) -> Dict[str, Any]:
    summary = json.loads((results_dir / "experiment_summary.json").read_text())
    raw = json.loads((results_dir / "raw_episodes.json").read_text())

    zs_morphs = list(MORPHOLOGY_NAMES[1:])
    all_morphs = list(MORPHOLOGY_NAMES)

    ci_table: Dict[str, Any] = {}
    for mkey in ("joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic", "binary_critic", "reduced_12_primitives"):
        src_vals = flatten_binary(raw[mkey], ["arm_6dof"])
        zs_vals = flatten_binary(raw[mkey], zs_morphs)
        all_vals = flatten_binary(raw[mkey], all_morphs)

        src_m, src_lo, src_hi = bootstrap_ci(src_vals.tolist())
        zs_m, zs_lo, zs_hi = bootstrap_ci(zs_vals.tolist())
        all_m, all_lo, all_hi = bootstrap_ci(all_vals.tolist())

        per_morph_ci = {}
        for m in all_morphs:
            mv = flatten_binary(raw[mkey], [m])
            mm, mlo, mhi = bootstrap_ci(mv.tolist())
            per_morph_ci[m] = {"mean": round(mm, 4), "ci_lo": round(mlo, 4), "ci_hi": round(mhi, 4), "n": int(len(mv))}

        ci_table[mkey] = {
            "source": {"mean": round(src_m, 4), "ci_lo": round(src_lo, 4), "ci_hi": round(src_hi, 4), "n": int(len(src_vals))},
            "zeroshot_m2_m4": {"mean": round(zs_m, 4), "ci_lo": round(zs_lo, 4), "ci_hi": round(zs_hi, 4), "n": int(len(zs_vals))},
            "overall": {"mean": round(all_m, 4), "ci_lo": round(all_lo, 4), "ci_hi": round(all_hi, 4), "n": int(len(all_vals))},
            "per_morphology": per_morph_ci,
        }

    # Exact McNemar / paired permutation / two-proportion z-tests comparing CaPtain vs each baseline on Zero-Shot M2-M4
    cap_zs = flatten_binary(raw["captain_priv_critic"], zs_morphs)
    comparisons = {}
    for baseline in ("joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "binary_critic", "reduced_12_primitives"):
        base_zs = flatten_binary(raw[baseline], zs_morphs)
        diff = float(cap_zs.mean() - base_zs.mean())
        # Paired McNemar chi2 with continuity correction
        b01 = int(np.sum((base_zs == 0) & (cap_zs == 1)))
        b10 = int(np.sum((base_zs == 1) & (cap_zs == 0)))
        if b01 + b10 > 0:
            p_mcnemar = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)
        else:
            p_mcnemar = 1.0
        # Two-sample Welch t-test across episodes
        t_stat, p_val = stats.ttest_ind(cap_zs, base_zs, equal_var=False)
        comparisons[f"captain_vs_{baseline}"] = {
            "delta_zeroshot_pp": round(diff * 100.0, 2),
            "captain_better_episodes": b01,
            "baseline_better_episodes": b10,
            "mcnemar_p": float(p_mcnemar),
            "welch_t": round(float(t_stat), 3) if np.isfinite(t_stat) else None,
            "welch_p": float(p_val) if np.isfinite(p_val) else None,
        }

    # Within-method transfer collapse: source (Morph 1) vs zero-shot (Morphs 2-4), Fisher exact test
    transfer_gap = {}
    for mkey in ("joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic", "binary_critic", "reduced_12_primitives"):
        src = flatten_binary(raw[mkey], ["arm_6dof"])
        zs = flatten_binary(raw[mkey], zs_morphs)
        table = [[int(src.sum()), int(len(src) - src.sum())], [int(zs.sum()), int(len(zs) - zs.sum())]]
        transfer_gap[mkey] = {
            "source_success": round(float(src.mean()), 4),
            "zeroshot_success": round(float(zs.mean()), 4),
            "drop_pp": round(float(src.mean() - zs.mean()) * 100.0, 2),
            "fisher_p": float(stats.fisher_exact(table).pvalue),
        }

    # Execution-error rates (programs raising exceptions inside the policy sandbox)
    error_rates = {}
    for mkey in ("zeroshot_llm_cap", "sft_cap", "captain_priv_critic", "binary_critic", "reduced_12_primitives"):
        eps = [e for sd in raw[mkey] for m in all_morphs for t in TASK_NAMES for e in sd[m][t]]
        error_rates[mkey] = round(float(np.mean([1.0 if e.get("error") else 0.0 for e in eps])), 4)

    out = {
        "bootstrap_cis": ci_table,
        "significance_tests_zeroshot_m2_m4": comparisons,
        "source_vs_zeroshot_fisher": transfer_gap,
        "execution_error_rate": error_rates,
    }
    (results_dir / "statistical_tests.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    res = compute_all_metrics()
    print(json.dumps(res["significance_tests_zeroshot_m2_m4"], indent=2))
