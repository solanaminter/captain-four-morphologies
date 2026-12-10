# captain-four-morphologies

**Zero-Shot Morphology Transfer via Privileged-Physics Code-as-Policy: One 22-Primitive API Across 4 Distinct Robots**

We trained everything on one 6-DoF robot arm in MuJoCo, then ran the result unchanged on three robots it had never seen: a Cartesian gantry, a 2-link SCARA arm, and a dual-arm rig.

- A **joint-space BC+RL** policy solves **100%** of held-out episodes on the source arm and **0.2%** on the new robots.
- **Code-as-Policy** programs written against a shared 22-primitive API keep **80.0% on every robot**, so 100% of source performance carries over. They solve 4 of 5 tasks everywhere; obstacle-clear is solved nowhere.
- The **privileged-physics critic** did **not** raise success over plain SFT or a binary-success critic (all 80.0%). It did raise the mean critic score (0.800 → 0.873) and cut runtime errors from 20% to 0%.
- Dropping 10 measurement/contact/metadata primitives (**12-primitive API**) lowers zero-shot success to **7.3%**.

The transfer comes from the API abstraction (hand-written per-robot IK sits below it), not from critic refinement. See [Limitations](#limitations).

**Paper:** [`paper/main.pdf`](paper/main.pdf) · **Interactive blog + Three.js arena:** [`blog/`](blog/) · **Raw data:** [`results/`](results/)

## Headline results

Success rate (%), mean ± SD over 3 seeds, 50 episodes per robot per seed (150 per robot per method). Zero-shot = pooled Morphs 2–4 (n = 450) with a 95% bootstrap CI.

| Method | 6-DoF arm (source) | 4-DoF gantry | 2-link planar | Dual-arm rig | Zero-shot M2–4 [95% CI] |
|---|---|---|---|---|---|
| Joint-space BC+RL | **100.0 ± 0.0** | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.7 ± 1.1 | 0.2 [0.0, 0.7] |
| Zero-shot LLM CaP (Qwen2.5-Coder-3B) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 [0.0, 0.0] |
| SFT CaP (Morph 1 only) | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 [76.4, 83.6] |
| **CaPtain** (SFT + privileged critic, Morph 1 only) | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | **80.0 [76.4, 83.6]** |
| Ablation: binary critic | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 ± 0.0 | 80.0 [76.4, 83.6] |
| Ablation: 12-primitive API | 7.3 ± 11.0 | 6.7 ± 11.6 | 6.7 ± 11.6 | 8.7 ± 10.3 | 7.3 [5.1, 9.8] |

Paired exact McNemar tests on identical zero-shot scenes give CaPtain vs. joint BC+RL: 359 wins, 0 losses, p = 1.7e-108. CaPtain vs. 12-primitive API: p = 7.3e-99. CaPtain vs. SFT or binary critic: no discordant pairs, p = 1.0. Full tables are in [`results/statistical_tests.json`](results/statistical_tests.json).

![Transfer matrix](figures/fig1_transfer_matrix.png)
![Per-task breakdown](figures/fig2_per_task_breakdown.png)
![Ablations and refinement rounds](figures/fig3_ablations_refinement.png)
![Critic alignment and one program on four robots](figures/fig4_physics_trajectories.png)

## Setup

| | |
|---|---|
| **Robots** | 6-DoF articulated arm (source), 4-DoF XYZ+yaw gantry, 2-link SCARA with Z quill, two opposing 4-DoF arms. All are MuJoCo MJCF models with position actuators and a parallel gripper. |
| **API (22)** | Perception (6), measurement (5), proprioception/contact (4), IK motion (5), actuation (2). See [`src/api_22.py`](src/api_22.py). |
| **Tasks (5)** | reach_lift, push_goal, stack, sort_color, obstacle_clear, with object positions randomized per seed. |
| **Privileged critic** | Reads exact 6D poses, contact forces, and EE path from the simulator and returns a [0, 1] score plus text diagnostics. Used only for training-time selection on Morph 1. |
| **LLM** | Qwen2.5-Coder-3B-Instruct with a LoRA (r = 16) trained on one verified Morph-1 reference program per task. |
| **Refinement** | K = 3 rounds × Best-of-4, scored on 3 Morph-1 validation scenes. Feedback is the critic's score plus diagnostics. |
| **Joint baseline** | Per-task MLP, BC on 80 DART-noised scripted demos, then reward-weighted regression on Morph 1. Commands are truncated or padded to other robots. |
| **Compute** | Modal: 3 LLM seeds on A10G (539–597 s each) and 3 joint seeds on CPU (235–246 s each), all run in parallel. |

## Reproduce

```bash
pip install -r requirements.txt
modal run modal_run.py          # per-seed stages in parallel → results/per_seed/*.json, then aggregates results/*.json
python -m src.metrics           # bootstrap CIs, McNemar / Fisher tests → results/statistical_tests.json
python -m src.make_figures      # figures/*.png (300 DPI) + *.svg
python -m src.make_tables       # paper/tables.tex
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd blog && npm install && npm run build   # → blog/dist/index.html
```

`modal_run.py` saves each seed as soon as it finishes and skips seeds that already exist, so you can resume an interrupted run. The 3D arena replays frames recorded by re-simulating the seed-0 CaPtain programs in MuJoCo (`results/trajectories_3d.json`).

## Repository layout

```
modal_run.py              Modal entrypoint (parallel per-seed stages, resumable)
src/morphologies.py       4 MJCF robots
src/tasks.py              5 tasks, success checks, privileged critic
src/api_22.py             22-primitive API, per-robot IK, policy sandbox, trajectory recorder
src/joint_bc_rl.py        joint-space BC + reward-weighted RL baseline
src/cap_policies.py       Qwen CaP generation, LoRA SFT, critic-guided Best-of-N refinement
src/experiment.py         per-seed stages + aggregation
src/metrics.py            bootstrap CIs, McNemar / Fisher tests
src/make_figures.py       4 publication figures
src/make_tables.py        LaTeX tables from results
results/                  raw per-episode JSON, summaries, CSV, 3D trajectories
figures/                  PNG (300 DPI) + SVG
paper/                    main.tex, references.bib, main.pdf
blog/                     Vite + React + Tailwind + Three.js + Recharts site (Vercel-ready)
```

## Limitations

- Per-robot IK and gripper adapters below the API are hand-written. That is where the morphology-specific work happens.
- SFT is trained on one hand-written program per task, using the same prompt as evaluation. It mostly reproduces known Morph-1 programs.
- The privileged critic hypothesis is not supported for success at this scale (3B model, 4 candidates × 3 rounds). No sampled program ever solved obstacle_clear.
- Each seed produces one program per task. Episodes are therefore correlated, and episode-level tests overstate precision. Seed-level SD is 0 for all code-policy conditions.
- Results are simulation only, with one active end-effector at a time and a naive joint-space transfer baseline (truncation/padding).

## Lineage

Inspired by CaPtain-style Code-as-Policy with low-level primitives and a privileged-physics critic, ASPIRE skill discovery, and Grammar-of-Simulation ideas. It builds on Code as Policies (Liang et al., ICRA 2023) and asymmetric actor-critic (Pinto et al., RSS 2018).
