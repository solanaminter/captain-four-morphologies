"""Five tabletop manipulation tasks with deterministic seeded randomization and privileged-physics evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .morphologies import GoalZone, SceneObject


TASK_NAMES = ("reach_lift", "push_goal", "stack", "sort_color", "obstacle_clear")

TASK_DESCRIPTIONS: Dict[str, str] = {
    "reach_lift": (
        "Locate 'red_cube', approach above it, descend to grasp it securely with the gripper, "
        "and lift it to at least z=0.18m above the table without dropping it."
    ),
    "push_goal": (
        "Move 'blue_cube' into 'green_goal' (within 0.055m XY) and leave it resting stably on the table. "
        "You may either push it from behind or pick-and-place it gently onto 'green_goal'."
    ),
    "stack": (
        "Pick up 'red_cube' and stack it cleanly on top of 'blue_cube' so that 'red_cube' rests stably "
        "centered above 'blue_cube' after releasing the gripper and retreating upward."
    ),
    "sort_color": (
        "Sort the colored cubes into their matching goal zones: place 'red_cube' inside 'red_zone' "
        "and place 'blue_cube' inside 'blue_zone', leaving both resting stably on the table."
    ),
    "obstacle_clear": (
        "Clear 'yellow_obstacle' away from the corridor between 'red_cube' and 'green_goal' (move it "
        "to y >= 0.14m or y <= -0.14m), then transport 'red_cube' into 'green_goal' and release it stably."
    ),
}


@dataclass
class TaskSpec:
    task_name: str
    seed: int
    objects: List[SceneObject]
    goal_zones: List[GoalZone]
    corridor_mid: Tuple[float, float] = (0.0, 0.0)


def sample_task(task_name: str, seed: int) -> TaskSpec:
    rng = np.random.default_rng(seed)

    if task_name == "reach_lift":
        rx = float(rng.uniform(-0.12, 0.12))
        ry = float(rng.uniform(-0.11, 0.11))
        # Distractor well-separated
        for _ in range(30):
            bx = float(rng.uniform(-0.14, 0.14))
            by = float(rng.uniform(-0.13, 0.13))
            if np.hypot(bx - rx, by - ry) > 0.11:
                break
        objects = [
            SceneObject("red_cube", "red", (0.92, 0.24, 0.24, 1.0), (rx, ry, 0.022)),
            SceneObject("blue_cube", "blue", (0.22, 0.50, 0.94, 1.0), (bx, by, 0.022)),
        ]
        zones = [
            GoalZone("lift_zone", (rx, ry, 0.0), (0.92, 0.24, 0.24, 0.30), radius=0.055),
        ]
        return TaskSpec(task_name, seed, objects, zones)

    if task_name == "push_goal":
        bx = float(rng.uniform(-0.13, -0.02))
        by = float(rng.uniform(-0.10, 0.10))
        gx = float(rng.uniform(0.06, 0.14))
        gy = float(rng.uniform(-0.08, 0.08))
        objects = [
            SceneObject("blue_cube", "blue", (0.22, 0.50, 0.94, 1.0), (bx, by, 0.022)),
        ]
        zones = [
            GoalZone("green_goal", (gx, gy, 0.0), (0.18, 0.82, 0.44, 0.45), radius=0.055),
        ]
        return TaskSpec(task_name, seed, objects, zones)

    if task_name == "stack":
        rx = float(rng.uniform(-0.13, -0.02))
        ry = float(rng.uniform(-0.10, 0.10))
        bx = float(rng.uniform(0.03, 0.13))
        by = float(rng.uniform(-0.10, 0.10))
        objects = [
            SceneObject("red_cube", "red", (0.92, 0.24, 0.24, 1.0), (rx, ry, 0.022)),
            SceneObject("blue_cube", "blue", (0.22, 0.50, 0.94, 1.0), (bx, by, 0.022)),
        ]
        zones = [
            GoalZone("stack_base", (bx, by, 0.0), (0.22, 0.50, 0.94, 0.25), radius=0.050),
        ]
        return TaskSpec(task_name, seed, objects, zones)

    if task_name == "sort_color":
        # Start cubes in lower/middle workspace, sort to upper-left (red) and upper-right (blue)
        rx = float(rng.uniform(-0.04, 0.12))
        ry = float(rng.uniform(-0.12, -0.01))
        bx = float(rng.uniform(-0.12, 0.04))
        by = float(rng.uniform(-0.12, -0.01))
        if np.hypot(rx - bx, ry - by) < 0.09:
            rx = 0.08
            bx = -0.08
        objects = [
            SceneObject("red_cube", "red", (0.92, 0.24, 0.24, 1.0), (rx, ry, 0.022)),
            SceneObject("blue_cube", "blue", (0.22, 0.50, 0.94, 1.0), (bx, by, 0.022)),
        ]
        zones = [
            GoalZone("red_zone", (-0.12, 0.11, 0.0), (0.92, 0.24, 0.24, 0.42), radius=0.060),
            GoalZone("blue_zone", (0.12, 0.11, 0.0), (0.22, 0.50, 0.94, 0.42), radius=0.060),
        ]
        return TaskSpec(task_name, seed, objects, zones)

    if task_name == "obstacle_clear":
        rx = float(rng.uniform(-0.14, -0.09))
        ry = float(rng.uniform(-0.04, 0.04))
        gx = float(rng.uniform(0.09, 0.14))
        gy = float(rng.uniform(-0.04, 0.04))
        mx = 0.5 * (rx + gx)
        my = 0.5 * (ry + gy)
        objects = [
            SceneObject("red_cube", "red", (0.92, 0.24, 0.24, 1.0), (rx, ry, 0.022)),
            SceneObject(
                "yellow_obstacle",
                "yellow",
                (0.96, 0.78, 0.18, 1.0),
                (mx, my, 0.023),
                half_size=(0.022, 0.026, 0.023),
                mass=0.10,
            ),
        ]
        zones = [
            GoalZone("green_goal", (gx, gy, 0.0), (0.18, 0.82, 0.44, 0.45), radius=0.055),
        ]
        return TaskSpec(task_name, seed, objects, zones, corridor_mid=(mx, my))

    raise ValueError(f"Unknown task: {task_name}")


def evaluate_task(
    task_spec: TaskSpec,
    obj_poses: Dict[str, np.ndarray],
    obj_vels: Dict[str, np.ndarray],
    goal_poses: Dict[str, np.ndarray],
    ee_pos: np.ndarray,
    max_contact_force: float,
    peak_object_height: Dict[str, float],
    total_ee_path: float,
) -> Dict:
    """Compute binary success + dense privileged-physics critic score and diagnostic feedback."""
    t = task_spec.task_name
    diagnostics: List[str] = []
    sub_scores: Dict[str, float] = {}
    success = False

    if t == "reach_lift":
        rp = obj_poses["red_cube"]
        z_now = float(rp[2])
        z_peak = float(peak_object_height.get("red_cube", z_now))
        lift_score = float(np.clip((z_now - 0.022) / 0.11, 0.0, 1.0))
        reach_score = float(np.exp(-6.0 * np.linalg.norm(ee_pos - rp)))
        success = z_now >= 0.125
        if not success:
            if z_peak > 0.08 and z_now < 0.08:
                diagnostics.append(
                    f"red_cube slipped/dropped after lifting to z={z_peak:.3f}m (final z={z_now:.3f}m); "
                    "close gripper tightly (0.0) and wait_settle before lifting."
                )
            else:
                diagnostics.append(
                    f"red_cube not lifted (final z={z_now:.3f}m, ee_dist={np.linalg.norm(ee_pos-rp):.3f}m); "
                    "align XY exactly, descend to z=0.024m, close gripper, then lift to z=0.20m."
                )
        sub_scores = {"lift": lift_score, "reach": reach_score}
        task_score = 0.75 * lift_score + 0.25 * reach_score

    elif t == "push_goal":
        bp = obj_poses["blue_cube"]
        gp = goal_poses["green_goal"]
        xy_err = float(np.hypot(bp[0] - gp[0], bp[1] - gp[1]))
        on_table = float(bp[2]) < 0.055
        dist_score = float(np.exp(-8.0 * max(0.0, xy_err - 0.02)))
        success = (xy_err <= 0.055) and on_table
        if not success:
            diagnostics.append(
                f"blue_cube is {xy_err:.3f}m from green_goal (need <=0.055m, z={bp[2]:.3f}m); "
                "pick blue_cube cleanly and place it at green_goal XY with z=0.032m, then open gripper."
            )
        sub_scores = {"goal_dist": dist_score, "on_table": 1.0 if on_table else 0.0}
        task_score = 0.85 * dist_score + 0.15 * (1.0 if on_table else 0.0)

    elif t == "stack":
        rp = obj_poses["red_cube"]
        bp = obj_poses["blue_cube"]
        xy_err = float(np.hypot(rp[0] - bp[0], rp[1] - bp[1]))
        dz = float(rp[2] - bp[2])
        rv = float(np.linalg.norm(obj_vels["red_cube"]))
        ee_clear = float(np.linalg.norm(ee_pos - rp)) > 0.045
        xy_score = float(np.exp(-12.0 * xy_err))
        z_score = float(np.clip(dz / 0.044, 0.0, 1.0)) if dz > 0.01 else 0.0
        success = (xy_err <= 0.038) and (dz >= 0.034) and (rv < 0.08) and ee_clear
        if not success:
            diagnostics.append(
                f"stack failed: xy_err={xy_err:.3f}m (need <=0.038m), dz={dz:.3f}m (need >=0.034m), "
                f"ee_clear={ee_clear}; descend to blue_z+0.048m, open gripper, wait_settle, then retreat upward."
            )
        sub_scores = {"xy_align": xy_score, "z_stack": z_score, "ee_clear": 1.0 if ee_clear else 0.0}
        task_score = 0.45 * xy_score + 0.45 * z_score + 0.10 * (1.0 if ee_clear else 0.0)

    elif t == "sort_color":
        rp = obj_poses["red_cube"]
        bp = obj_poses["blue_cube"]
        rz = goal_poses["red_zone"]
        bz = goal_poses["blue_zone"]
        r_err = float(np.hypot(rp[0] - rz[0], rp[1] - rz[1]))
        b_err = float(np.hypot(bp[0] - bz[0], bp[1] - bz[1]))
        r_ok = (r_err <= 0.065) and (rp[2] < 0.055)
        b_ok = (b_err <= 0.065) and (bp[2] < 0.055)
        r_score = float(np.exp(-7.0 * max(0.0, r_err - 0.02)))
        b_score = float(np.exp(-7.0 * max(0.0, b_err - 0.02)))
        success = r_ok and b_ok
        if not success:
            diagnostics.append(
                f"sort incomplete: red_err={r_err:.3f}m (ok={r_ok}), blue_err={b_err:.3f}m (ok={b_ok}); "
                "transport both cubes sequentially to their matching zones and release at z=0.032m."
            )
        sub_scores = {"red_sort": r_score, "blue_sort": b_score}
        task_score = 0.5 * r_score + 0.5 * b_score

    elif t == "obstacle_clear":
        rp = obj_poses["red_cube"]
        yp = obj_poses["yellow_obstacle"]
        gp = goal_poses["green_goal"]
        mx, my = task_spec.corridor_mid
        obs_disp = float(np.hypot(yp[0] - mx, yp[1] - my))
        r_err = float(np.hypot(rp[0] - gp[0], rp[1] - gp[1]))
        obs_ok = obs_disp >= 0.070
        r_ok = (r_err <= 0.060) and (rp[2] < 0.055)
        obs_score = float(np.clip(obs_disp / 0.09, 0.0, 1.0))
        r_score = float(np.exp(-8.0 * max(0.0, r_err - 0.02)))
        success = obs_ok and r_ok
        if not success:
            diagnostics.append(
                f"obstacle_clear: obs_disp={obs_disp:.3f}m (need >=0.070m), red_err={r_err:.3f}m (need <=0.060m); "
                "first pick yellow_obstacle and move it aside to (0.0, 0.16, 0.032), then place red_cube at green_goal."
            )
        sub_scores = {"obstacle_cleared": obs_score, "red_to_goal": r_score}
        task_score = 0.45 * obs_score + 0.55 * r_score

    else:
        raise ValueError(f"Unknown task: {t}")

    # Privileged-physics penalties: excessive impact force or wasteful path length
    force_penalty = float(np.clip((max_contact_force - 45.0) / 120.0, 0.0, 0.15))
    path_penalty = float(np.clip((total_ee_path - 1.8) / 4.0, 0.0, 0.10))
    critic_score = float(np.clip(task_score - force_penalty - path_penalty + (0.15 if success else 0.0), 0.0, 1.0))

    if max_contact_force > 50.0:
        diagnostics.append(
            f"High contact force detected ({max_contact_force:.1f}N); move_above before descending to avoid collisions."
        )

    return {
        "success": bool(success),
        "task_score": round(task_score, 4),
        "critic_score": round(critic_score, 4),
        "max_contact_force": round(float(max_contact_force), 2),
        "total_ee_path": round(float(total_ee_path), 4),
        "sub_scores": {k: round(v, 4) for k, v in sub_scores.items()},
        "diagnostics": diagnostics,
    }
