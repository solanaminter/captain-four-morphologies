"""Joint-Space Behavioral Cloning + Reward-Weighted RL Baseline (PyTorch).

Trains per-task joint-space MLP policies EXCLUSIVELY on Morphology 1 (arm_6dof) with
exact observation-action alignment (including normalized episode phase), then evaluates
in-distribution on arm_6dof and zero-shot on Morphologies 2, 3, and 4 via standard
dimension truncation/zero-padding of the joint control vector.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .api_22 import MultiMorphologyEnv
from .morphologies import MORPHOLOGY_NAMES
from .tasks import TASK_NAMES, TaskSpec, sample_task


OBS_DIM = 39  # qpos(8) + prev_ctrl(8) + ee(3) + grip(1) + obj1(3) + obj2(3) + goal(3) + 3 ee-relative vectors(9) + phase(1)
ACT_DIM = 8   # arm_6dof has 8 actuators (6 revolute + 2 gripper)


def _prev_ctrl(env: MultiMorphologyEnv) -> np.ndarray:
    c_pad = np.zeros(ACT_DIM, dtype=np.float32)
    k = min(ACT_DIM, env.model.nu)
    c_pad[:k] = env.data.ctrl[:k]
    return c_pad


def extract_joint_obs(env: MultiMorphologyEnv, phase: float) -> np.ndarray:
    """Fixed 39-dim observation: qpos (8) + previous joint command (8) + ee (3) + grip (1) + objs (6) + goal (3) + ee-relative obj/goal vectors (9) + phase (1)."""
    n_obj_qpos = 7 * len(env.task_spec.objects)
    robot_q = env.data.qpos[n_obj_qpos:]
    q_pad = np.zeros(8, dtype=np.float32)
    k = min(8, len(robot_q))
    q_pad[:k] = robot_q[:k]

    c_pad = _prev_ctrl(env)

    ee = env.get_ee_pose_np().astype(np.float32)
    # Gripper state from the previously executed command (not the expert's upcoming intent) to avoid label leakage
    grip = np.array([1.0 if (env.model.nu > 6 and env.data.ctrl[6] < -0.001) else 0.0], dtype=np.float32)

    obj_names = list(env._obj_body_ids.keys())
    o1 = env.data.xpos[env._obj_body_ids[obj_names[0]]].astype(np.float32)
    o2 = (
        env.data.xpos[env._obj_body_ids[obj_names[1]]].astype(np.float32)
        if len(obj_names) > 1
        else np.zeros(3, dtype=np.float32)
    )
    goal_names = list(env._goal_site_ids.keys())
    g1 = env.data.site_xpos[env._goal_site_ids[goal_names[0]]].astype(np.float32)

    return np.concatenate([q_pad, c_pad, ee, grip, o1, o2, g1, o1 - ee, o2 - ee, g1 - ee, np.array([phase], dtype=np.float32)], axis=0)


class JointPolicyMLP(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, act_dim),
        )
        self.register_buffer("act_mean", torch.zeros(act_dim))
        self.register_buffer("act_std", torch.ones(act_dim))

    def set_action_stats(self, y: np.ndarray) -> None:
        self.act_mean.copy_(torch.from_numpy(y.mean(axis=0).astype(np.float32)))
        self.act_std.copy_(torch.from_numpy(np.maximum(y.std(axis=0), 1e-3).astype(np.float32)))

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE in per-dimension standardized action space (keeps the gripper channel from being ignored)."""
        return ((self.net(x) - (y - self.act_mean) / self.act_std) ** 2).mean(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * self.act_std + self.act_mean


def _expert_waypoints(task_spec: TaskSpec, env: MultiMorphologyEnv) -> List[Tuple[str, Tuple]]:
    """Scripted Morph-1 demonstration waypoints for generating joint-space BC trajectories."""
    t = task_spec.task_name
    if t == "reach_lift":
        p = env.get_obj_pose("red_cube")
        return [
            ("grip", (1.0,)),
            ("move", (p[0], p[1], 0.14)),
            ("move", (p[0], p[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (p[0], p[1], 0.20)),
        ]
    if t == "push_goal":
        p = env.get_obj_pose("blue_cube")
        g = env.get_goal_pose("green_goal")
        return [
            ("grip", (1.0,)),
            ("move", (p[0], p[1], 0.14)),
            ("move", (p[0], p[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (p[0], p[1], 0.15)),
            ("move", (g[0], g[1], 0.15)),
            ("move", (g[0], g[1], 0.032)),
            ("grip", (1.0,)),
            ("move", (g[0], g[1], 0.14)),
        ]
    if t == "stack":
        r = env.get_obj_pose("red_cube")
        b = env.get_obj_pose("blue_cube")
        return [
            ("grip", (1.0,)),
            ("move", (r[0], r[1], 0.14)),
            ("move", (r[0], r[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (r[0], r[1], 0.16)),
            ("move", (b[0], b[1], 0.16)),
            ("move", (b[0], b[1], b[2] + 0.048)),
            ("grip", (1.0,)),
            ("move", (b[0], b[1], 0.18)),
        ]
    if t == "sort_color":
        r = env.get_obj_pose("red_cube")
        b = env.get_obj_pose("blue_cube")
        rz = env.get_goal_pose("red_zone")
        bz = env.get_goal_pose("blue_zone")
        return [
            ("grip", (1.0,)),
            ("move", (r[0], r[1], 0.14)),
            ("move", (r[0], r[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (r[0], r[1], 0.16)),
            ("move", (rz[0], rz[1], 0.16)),
            ("move", (rz[0], rz[1], 0.032)),
            ("grip", (1.0,)),
            ("move", (rz[0], rz[1], 0.15)),
            ("move", (b[0], b[1], 0.15)),
            ("move", (b[0], b[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (b[0], b[1], 0.16)),
            ("move", (bz[0], bz[1], 0.16)),
            ("move", (bz[0], bz[1], 0.032)),
            ("grip", (1.0,)),
            ("move", (bz[0], bz[1], 0.15)),
        ]
    if t == "obstacle_clear":
        yo = env.get_obj_pose("yellow_obstacle")
        r = env.get_obj_pose("red_cube")
        g = env.get_goal_pose("green_goal")
        return [
            ("grip", (1.0,)),
            ("move", (yo[0], yo[1], 0.14)),
            ("move", (yo[0], yo[1], 0.025)),
            ("grip", (0.0,)),
            ("move", (yo[0], yo[1], 0.16)),
            ("move", (0.0, 0.16, 0.16)),
            ("move", (0.0, 0.16, 0.034)),
            ("grip", (1.0,)),
            ("move", (0.0, 0.16, 0.15)),
            ("move", (r[0], r[1], 0.15)),
            ("move", (r[0], r[1], 0.024)),
            ("grip", (0.0,)),
            ("move", (r[0], r[1], 0.16)),
            ("move", (g[0], g[1], 0.16)),
            ("move", (g[0], g[1], 0.032)),
            ("grip", (1.0,)),
            ("move", (g[0], g[1], 0.15)),
        ]
    raise ValueError(t)


def collect_task_demos(task_name: str, seed: int, episodes: int = 40) -> Tuple[np.ndarray, np.ndarray, int]:
    """Collect (obs, absolute joint command) demonstrations for one task on arm_6dof only."""
    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    horizon = 0

    for ep in range(episodes):
        spec = sample_task(task_name, seed * 1000 + ep)
        env = MultiMorphologyEnv("arm_6dof", spec)
        wps = _expert_waypoints(spec, env)

        # Precompute exact control sequence (at stride = 2 physics steps per control step)
        ep_cmds: List[np.ndarray] = []
        ep_obs: List[np.ndarray] = []
        # Count total steps first so phase is exact
        total_steps = sum(10 if kind == "grip" else 20 for kind, _ in wps)
        horizon = total_steps
        step_idx = 0

        # DART-style noise injection: execute perturbed commands, label with the clean expert target
        rng = np.random.default_rng(seed * 7919 + ep)
        noise_scale = 0.0 if ep % 3 == 0 else 0.03
        clean = env.data.ctrl.copy()

        def _emit(cmd: np.ndarray) -> None:
            nonlocal step_idx
            ep_obs.append(extract_joint_obs(env, step_idx / max(1, total_steps)))
            ep_cmds.append(cmd.astype(np.float32))
            executed = cmd.copy()
            executed[:6] += rng.normal(0.0, noise_scale, size=6)
            env.data.ctrl[:] = executed
            env._step_physics(3)
            step_idx += 1

        for kind, args in wps:
            if kind == "grip":
                target_open = args[0]
                env.gripper_open = target_open
                gc = env._grip_ctrl(target_open)
                tgt = clean.copy()
                tgt[6] = gc
                tgt[7] = gc
                for _ in range(10):
                    _emit(tgt)
                clean = tgt
            else:
                tx, ty, tz = args
                tgt = env._ik_ctrl(tx, ty, tz, yaw=0.0, open_frac=env.gripper_open)
                start = clean.copy()
                for k in range(1, 17):
                    a = k / 16.0
                    _emit((1.0 - a) * start + a * tgt)
                for _ in range(4):
                    _emit(tgt)
                clean = tgt

        obs_list.extend(ep_obs)
        act_list.extend(ep_cmds)

    return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32), horizon


def rollout_joint_policy(
    model: JointPolicyMLP,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    morphology: str,
    task_spec: TaskSpec,
    device: torch.device,
    horizon: int,
    noise_std: float = 0.0,
) -> Tuple[Dict, List[np.ndarray], List[np.ndarray]]:
    """Roll out the joint-space policy on any morphology (truncating/zero-padding ctrl dim)."""
    env = MultiMorphologyEnv(morphology, task_spec)
    n_act = env.model.nu
    traj_obs: List[np.ndarray] = []
    traj_act: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for step_idx in range(horizon):
            obs = extract_joint_obs(env, step_idx / max(1, horizon))
            obs_n = (obs - obs_mean) / (obs_std + 1e-6)
            x = torch.from_numpy(obs_n).unsqueeze(0).to(device)
            pred = model(x).squeeze(0).cpu().numpy()
            if noise_std > 0.0:
                pred = pred + np.random.normal(0.0, noise_std, size=pred.shape).astype(np.float32)
            traj_obs.append(obs)
            traj_act.append(pred)

            # Absolute joint command (extra/missing actuators truncated/zero-padded)
            ctrl = np.zeros(n_act, dtype=np.float64)
            k = min(n_act, len(pred))
            ctrl[:k] = pred[:k]
            env.gripper_open = 1.0 if (n_act > 6 and float(ctrl[6]) < -0.001) else 0.0
            env.data.ctrl[:] = ctrl
            env._step_physics(3)

    env._step_physics(15)
    ev = env.evaluate()
    return ev, traj_obs, traj_act


def train_and_eval_joint_bc_rl(
    seed: int,
    eval_seeds_per_task: List[int],
    device: torch.device,
) -> Dict:
    """Train per-task Joint-Space BC + Reward-Weighted RL on arm_6dof, evaluate on all 4 morphologies."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    results_by_morph: Dict[str, Dict[str, List[Dict]]] = {m: {} for m in MORPHOLOGY_NAMES}

    for tidx, tname in enumerate(TASK_NAMES):
        X, Y, horizon = collect_task_demos(tname, seed=seed * 10 + tidx, episodes=80)
        obs_mean = X.mean(axis=0)
        obs_std = np.maximum(X.std(axis=0), 0.02).astype(np.float32)
        Xn = (X - obs_mean) / obs_std

        model = JointPolicyMLP()
        model.set_action_stats(Y)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
        ds = TensorDataset(torch.from_numpy(Xn), torch.from_numpy(Y))
        loader = DataLoader(ds, batch_size=128, shuffle=True)

        # Phase 1: Behavioral Cloning on Morph 1
        model.train()
        for _ in range(100):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                loss = model.loss(bx, by).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

        # Phase 2: On-policy Reward-Weighted RL fine-tuning on Morph 1 ONLY
        rl_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4)
        for _r in range(2):
            rl_obs, rl_act, rl_w = [], [], []
            for ep in range(8):
                spec = sample_task(tname, 50000 + seed * 1000 + _r * 100 + tidx * 20 + ep)
                ev, tobs, tact = rollout_joint_policy(
                    model, obs_mean, obs_std, "arm_6dof", spec, device, horizon=horizon, noise_std=0.012
                )
                if ev["critic_score"] > 0.70:
                    w = float(np.exp(2.5 * ev["critic_score"]))
                    rl_obs.extend(tobs)
                    rl_act.extend(tact)
                    rl_w.extend([w] * len(tobs))
            if rl_obs:
                rx = torch.from_numpy(((np.asarray(rl_obs) - obs_mean) / obs_std).astype(np.float32)).to(device)
                ry = torch.from_numpy(np.asarray(rl_act, dtype=np.float32)).to(device)
                rw = torch.from_numpy(np.asarray(rl_w, dtype=np.float32)).to(device)
                rw = rw / (rw.mean() + 1e-6)
                model.train()
                for _ in range(4):
                    loss = (model.loss(rx, ry) * rw).mean()
                    rl_opt.zero_grad()
                    loss.backward()
                    rl_opt.step()

        # Evaluate across ALL 4 morphologies
        for morph in MORPHOLOGY_NAMES:
            ep_results = []
            for es in eval_seeds_per_task:
                spec = sample_task(tname, es)
                ev, _, _ = rollout_joint_policy(
                    model, obs_mean, obs_std, morph, spec, device, horizon=horizon, noise_std=0.0
                )
                ep_results.append({
                    "seed": es,
                    "success": ev["success"],
                    "critic_score": ev["critic_score"],
                    "task_score": ev["task_score"],
                    "max_contact_force": ev["max_contact_force"],
                })
            results_by_morph[morph][tname] = ep_results

    return results_by_morph
