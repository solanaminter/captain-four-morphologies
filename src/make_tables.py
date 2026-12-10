"""Emit LaTeX tables for the paper directly from results/*.json (no hand-typed numbers)."""

from __future__ import annotations

import json
from pathlib import Path

from .morphologies import MORPHOLOGY_NAMES
from .tasks import TASK_NAMES

ROWS = [
    ("methods", "joint_bc_rl", "Joint-space BC+RL"),
    ("methods", "zeroshot_llm_cap", "Zero-shot LLM CaP"),
    ("methods", "sft_cap", "SFT CaP (Morph 1)"),
    ("methods", "captain_priv_critic", "CaPtain (priv.\\ critic)"),
    ("ablations", "binary_critic", "\\quad Abl.: binary critic"),
    ("ablations", "reduced_12_primitives", "\\quad Abl.: 12-primitive API"),
]
TASK_TEX = {
    "reach_lift": "Reach\\&Lift",
    "push_goal": "Push",
    "stack": "Stack",
    "sort_color": "Sort",
    "obstacle_clear": "Obst.\\ Clear",
}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main(results_dir: Path = Path("results"), out_path: Path = Path("paper/tables.tex")) -> None:
    s = json.loads((results_dir / "experiment_summary.json").read_text())
    st = json.loads((results_dir / "statistical_tests.json").read_text())
    cis = st["bootstrap_cis"]
    err = st["execution_error_rate"]
    lines = []

    # Table 1: transfer matrix
    lines += [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Zero-shot morphology transfer. Success rate (\\%) as mean $\\pm$ SD over 3 seeds "
        "(50 episodes per robot per seed). Zero-shot column: pooled Morphs 2--4 ($n=450$) with 95\\% bootstrap CI. "
        "Critic: mean privileged-physics critic score on Morphs 2--4.}",
        "\\label{tab:transfer}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & 6-DoF arm (src) & Gantry & 2-link planar & Dual-arm & Zero-shot M2--4 [95\\% CI] & Critic & Err.\\ rate \\\\",
        "\\midrule",
    ]
    for grp, key, label in ROWS:
        d = s[grp][key]
        bm = d["by_morphology"]
        cells = [f"{_pct(bm[m]['success_mean'])}$\\pm${_pct(bm[m]['success_std'])}" for m in MORPHOLOGY_NAMES]
        zs = cis[key]["zeroshot_m2_m4"]
        crit = sum(bm[m]["critic_mean"] for m in MORPHOLOGY_NAMES[1:]) / 3
        e = f"{_pct(err[key])}" if key in err else "--"
        if key == "binary_critic":
            lines.append("\\midrule")
        lines.append(
            f"{label} & " + " & ".join(cells)
            + f" & {_pct(zs['mean'])} [{_pct(zs['ci_lo'])}, {_pct(zs['ci_hi'])}] & {crit:.3f} & {e} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]

    # Table 2: per-task zero-shot
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Per-task zero-shot success (\\%) averaged over Morphs 2--4 and 3 seeds.}",
        "\\label{tab:pertask}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{l" + "c" * len(TASK_NAMES) + "}",
        "\\toprule",
        "Method & " + " & ".join(TASK_TEX[t] for t in TASK_NAMES) + " \\\\",
        "\\midrule",
    ]
    for grp, key, label in ROWS:
        bm = s[grp][key]["by_morphology"]
        vals = [sum(bm[m]["per_task"][t]["mean"] for m in MORPHOLOGY_NAMES[1:]) / 3 for t in TASK_NAMES]
        lines.append(f"{label} & " + " & ".join(_pct(v) for v in vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Table 3: significance tests
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Paired tests on zero-shot episodes (Morphs 2--4, $n=450$ pairs, identical scenes). "
        "$b$/$c$: episodes where only CaPtain / only the comparator succeeded.}",
        "\\label{tab:stats}",
        "\\small",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "CaPtain vs. & $\\Delta$ (pp) & $b$ & $c$ & McNemar exact $p$ \\\\",
        "\\midrule",
    ]
    names = dict((k, l.replace("\\quad ", "")) for _, k, l in ROWS)
    for k, v in st["significance_tests_zeroshot_m2_m4"].items():
        base = k.replace("captain_vs_", "")
        p = v["mcnemar_p"]
        ptxt = "1.0" if p >= 0.999 else f"${p:.1e}".replace("e-", "\\times10^{-") + "}$"
        lines.append(
            f"{names[base]} & {v['delta_zeroshot_pp']:+.1f} & {v['captain_better_episodes']} & {v['baseline_better_episodes']} & {ptxt} \\\\"
        )
    lines += ["\\midrule", "\\multicolumn{5}{l}{\\emph{Source vs.\\ zero-shot within method (Fisher exact):}} \\\\"]
    for k, v in st["source_vs_zeroshot_fisher"].items():
        p = v["fisher_p"]
        ptxt = "1.0" if p >= 0.999 else f"${p:.1e}".replace("e-", "\\times10^{-") + "}$"
        lines.append(f"{names[k]} & {(0.0 - v['drop_pp']) + 0.0:+.1f} & \\multicolumn{{2}}{{c}}{{{_pct(v['source_success'])}$\\to${_pct(v['zeroshot_success'])}}} & {ptxt} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
