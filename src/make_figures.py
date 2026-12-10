"""Generate 4 publication-quality figures (PNG 300 DPI + SVG) from real MuJoCo experiment results."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from .morphologies import MORPHOLOGY_NAMES
from .tasks import TASK_NAMES


# Publication-grade styling (colorblind-safe Okabe-Ito + crisp typography)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

METHOD_LABELS = {
    "joint_bc_rl": "Joint-Space BC+RL",
    "zeroshot_llm_cap": "Zero-Shot LLM CaP",
    "sft_cap": "SFT CaP (Morph 1)",
    "captain_priv_critic": "CaPtain (Priv-Critic)",
}

METHOD_COLORS = {
    "joint_bc_rl": "#64748b",
    "zeroshot_llm_cap": "#e69f00",
    "sft_cap": "#0072b2",
    "captain_priv_critic": "#009e73",
}

MORPH_SHORT = {
    "arm_6dof": "6-DoF Arm\n(Source)",
    "gantry_4dof": "4-DoF Gantry\n(Zero-Shot)",
    "planar_2link": "2-Link Planar\n(Zero-Shot)",
    "bimanual_dual": "Dual-Arm Rig\n(Zero-Shot)",
}

MORPH_COLORS = {
    "arm_6dof": "#0072b2",
    "gantry_4dof": "#8b5cf6",
    "planar_2link": "#009e73",
    "bimanual_dual": "#d55e00",
}

TASK_LABELS = {
    "reach_lift": "Reach & Lift",
    "push_goal": "Push to Goal",
    "stack": "Cube Stack",
    "sort_color": "Sort by Color",
    "obstacle_clear": "Obstacle Clear",
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_transfer_matrix(summary: dict, stats_data: dict, out_dir: Path) -> None:
    methods = ["joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic"]
    mat = np.zeros((len(methods), len(MORPHOLOGY_NAMES)))
    stds = np.zeros_like(mat)
    for i, mk in enumerate(methods):
        for j, m in enumerate(MORPHOLOGY_NAMES):
            mat[i, j] = summary["methods"][mk]["by_morphology"][m]["success_mean"] * 100.0
            stds[i, j] = summary["methods"][mk]["by_morphology"][m]["success_std"] * 100.0

    fig = plt.figure(figsize=(12.2, 4.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.42)

    # Panel A: Transfer Heatmap
    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax0.set_xticks(range(len(MORPHOLOGY_NAMES)))
    ax0.set_xticklabels([MORPH_SHORT[m] for m in MORPHOLOGY_NAMES])
    ax0.set_yticks(range(len(methods)))
    ax0.set_yticklabels([METHOD_LABELS[mk] for mk in methods])
    ax0.set_title("A. Zero-Shot Morphology Transfer Matrix (Success %)")
    # Vertical separator between Source (M1) and Zero-Shot (M2-M4)
    ax0.axvline(0.5, color="#f43f5e", linestyle="--", linewidth=2.0)
    for i in range(len(methods)):
        for j in range(len(MORPHOLOGY_NAMES)):
            v = mat[i, j]
            s = stds[i, j]
            txt_col = "white" if v >= 58 else "#0f172a"
            ax0.text(j, i, f"{v:.1f}%\n±{s:.1f}", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label("Task Success Rate (%)")

    # Panel B: Source vs Zero-Shot Mean with 95% Bootstrap CI
    ax1 = fig.add_subplot(gs[1])
    x = np.arange(len(methods))
    w = 0.35
    cis = stats_data["bootstrap_cis"]

    src_means = [cis[mk]["source"]["mean"] * 100 for mk in methods]
    src_lo = [src_means[i] - cis[mk]["source"]["ci_lo"] * 100 for i, mk in enumerate(methods)]
    src_hi = [cis[mk]["source"]["ci_hi"] * 100 - src_means[i] for i, mk in enumerate(methods)]

    zs_means = [cis[mk]["zeroshot_m2_m4"]["mean"] * 100 for mk in methods]
    zs_lo = [zs_means[i] - cis[mk]["zeroshot_m2_m4"]["ci_lo"] * 100 for i, mk in enumerate(methods)]
    zs_hi = [cis[mk]["zeroshot_m2_m4"]["ci_hi"] * 100 - zs_means[i] for i, mk in enumerate(methods)]

    b1 = ax1.bar(x - w / 2, src_means, w, yerr=[src_lo, src_hi], capsize=4, label="Source (6-DoF Arm)", color="#334155", alpha=0.88)
    b2 = ax1.bar(x + w / 2, zs_means, w, yerr=[zs_lo, zs_hi], capsize=4, label="Zero-Shot Mean (Morphs 2–4)", color="#009e73", alpha=0.92)

    for rect, val, up in zip(b1, src_means, src_hi):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + up + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=8.3, color="#334155")
    for rect, val, up in zip(b2, zs_means, zs_hi):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + up + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#047857")

    ax1.set_xticks(x)
    ax1.set_xticklabels([METHOD_LABELS[mk].replace(" ", "\n", 1) for mk in methods], fontsize=8.8)
    ax1.set_ylabel("Success Rate (%) ± 95% CI")
    ax1.set_ylim(0, 130)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("B. Source vs. Zero-Shot Transfer Retention")
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    _save(fig, out_dir, "fig1_transfer_matrix")


def make_fig2_per_task_breakdown(summary: dict, out_dir: Path) -> None:
    methods = ["joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic"]
    zs_morphs = MORPHOLOGY_NAMES[1:]

    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    x = np.arange(len(TASK_NAMES))
    w = 0.19

    for idx, mk in enumerate(methods):
        means = []
        stds = []
        for t in TASK_NAMES:
            vals = [summary["methods"][mk]["by_morphology"][m]["per_task"][t]["mean"] * 100 for m in zs_morphs]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        offset = (idx - 1.5) * w
        bars = ax.bar(
            x + offset,
            means,
            w,
            yerr=stds,
            capsize=3,
            label=METHOD_LABELS[mk],
            color=METHOD_COLORS[mk],
            edgecolor="white",
            linewidth=0.6,
        )
        for rect, val in zip(bars, means):
            if val > 2.0 or mk == "captain_priv_critic":
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 2.5,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if mk == "captain_priv_critic" else "normal",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_NAMES], fontsize=10)
    ax.set_ylabel("Zero-Shot Success Rate (%) on Morphs 2–4")
    ax.set_ylim(0, 115)
    ax.set_title("Per-Task Zero-Shot Morphology Transfer Across 5 Manipulation Benchmarks (Mean ± SD across Morphs 2–4)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    _save(fig, out_dir, "fig2_per_task_breakdown")


def make_fig3_ablations_refinement(summary: dict, stats_data: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(11.8, 4.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.15], wspace=0.42)

    # Panel A: Refinement rounds K=0 (SFT), 1, 2, 3 -> Zero-shot transfer per morphology
    ax0 = fig.add_subplot(gs[0])
    ks = [0, 1, 2, 3]
    for m in MORPHOLOGY_NAMES:
        ys = [summary["methods"]["sft_cap"]["by_morphology"][m]["critic_mean"]]
        for rk in ("1", "2", "3"):
            ys.append(summary["ablations"]["k_rounds"][rk]["by_morphology"][m]["critic_mean"])
        ls = "--" if m == "arm_6dof" else "-"
        mk_style = "s" if m == "arm_6dof" else "o"
        ax0.plot(ks, ys, marker=mk_style, linestyle=ls, linewidth=2.2, markersize=6.5, color=MORPH_COLORS[m], label=MORPH_SHORT[m].replace("\n", " "))
    ax0.set_xticks(ks)
    ax0.set_xticklabels(["K=0\n(SFT)", "K=1", "K=2", "K=3\n(CaPtain)"])
    ax0.set_ylabel("Mean Privileged-Physics Critic Score")
    ax0.set_ylim(0.7, 0.95)
    k_sr = [summary["methods"]["sft_cap"]["zeroshot_transfer_mean"] * 100] + [
        summary["ablations"]["k_rounds"][rk]["zeroshot_transfer_mean"] * 100 for rk in ("1", "2", "3")
    ]
    for kx, sr in zip(ks, k_sr):
        ax0.text(kx, 0.712, f"ZS succ.\n{sr:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#475569")
    ax0.set_title("A. Morph-1 Refinement Rounds (critic score)")
    ax0.set_xlim(-0.35, 3.35)
    ax0.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.85, fontsize=8.4)
    ax0.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Ablation comparison on Zero-Shot Morphs 2-4
    ax1 = fig.add_subplot(gs[1])
    ablation_keys = [
        ("captain_priv_critic", "Full CaPtain\n(22-Prim + Priv Critic)", "#009e73"),
        ("binary_critic", "Binary Critic Only\n(No Priv Physics)", "#e69f00"),
        ("reduced_12_primitives", "Reduced 12-Prim API\n(No Measure/Contact)", "#cc79a7"),
        ("sft_cap", "SFT CaP Only\n(No Test-Time Critic)", "#0072b2"),
        ("zeroshot_llm_cap", "Zero-Shot Base LLM\n(No SFT, No Critic)", "#94a3b8"),
    ]
    cis = stats_data["bootstrap_cis"]
    y_pos = np.arange(len(ablation_keys))
    means = [cis[k]["zeroshot_m2_m4"]["mean"] * 100 for k, _, _ in ablation_keys]
    lo = [means[i] - cis[k]["zeroshot_m2_m4"]["ci_lo"] * 100 for i, (k, _, _) in enumerate(ablation_keys)]
    hi = [cis[k]["zeroshot_m2_m4"]["ci_hi"] * 100 - means[i] for i, (k, _, _) in enumerate(ablation_keys)]
    cols = [c for _, _, c in ablation_keys]

    bars = ax1.barh(y_pos, means, xerr=[lo, hi], capsize=4, color=cols, alpha=0.92, height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl, _ in ablation_keys], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Zero-Shot Success Rate (%) on Morphs 2–4 (± 95% CI)")
    ax1.set_xlim(0, 118)
    ax1.set_title("B. Component Ablations (Zero-Shot Morphs 2–4)")
    for rect, val, up in zip(bars, means, hi):
        ax1.text(val + up + 2.0, rect.get_y() + rect.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontweight="bold", fontsize=9)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    _save(fig, out_dir, "fig3_ablations_refinement")


def make_fig4_physics_trajectories(summary: dict, traj_data: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(12.4, 4.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.15], wspace=0.25)

    # Panel A: Privileged-Physics Critic Score vs Success Rate across all 4 methods & 4 morphologies
    ax0 = fig.add_subplot(gs[0])
    methods = ["joint_bc_rl", "zeroshot_llm_cap", "sft_cap", "captain_priv_critic"]
    markers = {"arm_6dof": "s", "gantry_4dof": "o", "planar_2link": "^", "bimanual_dual": "D"}
    for mk in methods:
        for m in MORPHOLOGY_NAMES:
            bm = summary["methods"][mk]["by_morphology"][m]
            ax0.scatter(
                bm["critic_mean"],
                bm["success_mean"] * 100.0,
                color=METHOD_COLORS[mk],
                marker=markers[m],
                s=95,
                edgecolor="white",
                linewidth=0.8,
                alpha=0.92,
            )
    # Build clean custom legend
    for mk in methods:
        ax0.scatter([], [], color=METHOD_COLORS[mk], marker="o", s=70, label=METHOD_LABELS[mk])
    ax0.set_xlabel("Mean Privileged-Physics Critic Score (0–1)")
    ax0.set_ylabel("Task Success Rate (%)")
    ax0.set_xlim(-0.05, 1.08)
    ax0.set_ylim(-5, 108)
    ax0.set_title("A. Critic Score vs. Success (method × robot)")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, fontsize=8.5)
    ax0.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Real MuJoCo synchronized rollout critic trajectory on `stack` across all 4 morphologies
    ax1 = fig.add_subplot(gs[1])
    stack_task = traj_data["tasks"]["stack"]["morphologies"]
    for m in MORPHOLOGY_NAMES:
        frames = stack_task[m]["frames"]
        t_norm = np.linspace(0.0, 100.0, len(frames))
        scores = [f["critic_score"] for f in frames]
        ax1.plot(
            t_norm,
            scores,
            linewidth=2.3,
            color=MORPH_COLORS[m],
            linestyle="--" if m == "arm_6dof" else "-",
            label=f"{MORPH_SHORT[m].replace(chr(10), ' ')} (Fmax={stack_task[m]['max_contact_force']:.1f}N)",
        )
    ax1.set_xlabel("Normalized Execution Progress (%)")
    ax1.set_ylabel("Privileged-Physics Critic Score")
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_title("B. One CaPtain 'stack' Program, 4 Robots")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, fontsize=8.0)
    ax1.grid(True, linestyle=":", alpha=0.45)

    _save(fig, out_dir, "fig4_physics_trajectories")


def generate_all_figures(results_dir: Path = Path("results"), figures_dir: Path = Path("figures")) -> None:
    summary = json.loads((results_dir / "experiment_summary.json").read_text())
    stats_data = json.loads((results_dir / "statistical_tests.json").read_text())
    traj_data = json.loads((results_dir / "trajectories_3d.json").read_text())

    make_fig1_transfer_matrix(summary, stats_data, figures_dir)
    make_fig2_per_task_breakdown(summary, figures_dir)
    make_fig3_ablations_refinement(summary, stats_data, figures_dir)
    make_fig4_physics_trajectories(summary, traj_data, figures_dir)
    print(f"Generated 4 publication figures (PNG + SVG) in {figures_dir.resolve()}")


if __name__ == "__main__":
    generate_all_figures()
