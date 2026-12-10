"""Unified 22-Primitive Code-as-Policy API & MuJoCo Multi-Morphology Simulator.

All 4 robot morphologies expose the EXACT same 22 Python primitives.
Morphology-specific kinematics (analytical + clamped IK) and actuator routing live strictly
below the 22-primitive abstraction layer, enabling zero-shot morphology transfer of
Code-as-Policy programs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import mujoco
import numpy as np

from .morphologies import MORPHOLOGY_NAMES, build_mjcf_xml
from .tasks import TaskSpec, evaluate_task


PRIMITIVE_LIST = [
    # Perception (6)
    "perceive_obj",
    "list_objects",
    "get_obj_pose",
    "get_obj_color",
    "get_obj_size",
    "get_goal_pose",
    # Measurement (5)
    "measure_dist",
    "measure_xy_dist",
    "measure_z_gap",
    "is_within_reach",
    "check_obstacle_between",
    # Proprioception & Physics (4)
    "get_ee_pose",
    "get_gripper_state",
    "check_contact",
    "get_contact_force",
    # Motion & IK (5)
    "move_ee",
    "move_ee_relative",
    "move_above",
    "descend_to",
    "retreat_home",
    # Actuation (2)
    "set_gripper",
    "wait_settle",
]

assert len(PRIMITIVE_LIST) == 22

REDUCED_12_PRIMITIVES = [
    "get_obj_pose",
    "get_goal_pose",
    "list_objects",
    "get_ee_pose",
    "get_gripper_state",
    "move_ee",
    "move_ee_relative",
    "move_above",
    "descend_to",
    "retreat_home",
    "set_gripper",
    "wait_settle",
]

API_DOCSTRING = """Available 22-Primitive Unified Control API (accessible via object `api`):
Perception:
  api.perceive_obj(name) -> dict{'pos':(x,y,z), 'color':str, 'size':(sx,sy,sz), 'exists':bool}
  api.list_objects() -> list[str]
  api.get_obj_pose(name) -> (x, y, z)
  api.get_obj_color(name) -> str
  api.get_obj_size(name) -> (sx, sy, sz)
  api.get_goal_pose(name) -> (x, y, z)
Measurement:
  api.measure_dist(p1, p2) -> float (3D meters)
  api.measure_xy_dist(p1, p2) -> float (2D meters)
  api.measure_z_gap(p1, p2) -> float (p1[2] - p2[2])
  api.is_within_reach(x, y, z) -> bool
  api.check_obstacle_between(p1, p2, ignore=None) -> str | None
Proprioception & Physics:
  api.get_ee_pose() -> (x, y, z)
  api.get_gripper_state() -> float (0.0=closed, 1.0=open)
  api.check_contact(obj_name) -> bool
  api.get_contact_force(obj_name=None) -> float (Newtons)
Motion & IK:
  api.move_ee(x, y, z, yaw=0.0, speed=1.0) -> bool
  api.move_ee_relative(dx, dy, dz, speed=1.0) -> bool
  api.move_above(target, clearance=0.12) -> bool  # target: obj/goal name or (x,y,z)
  api.descend_to(z, speed=0.6) -> bool
  api.retreat_home() -> bool
Actuation:
  api.set_gripper(open_frac) -> bool  # 0.0=closed grasp, 1.0=fully open
  api.wait_settle(steps=25) -> None
Notes:
  - Tabletop is at z=0.0; standard cubes have height 0.044m (center z=0.022m).
  - Reliable grasp height for a table cube is z=0.024m; open gripper (1.0) before descending,
    close gripper (0.0) and call wait_settle(20) before lifting.
  - Reliable place height on table is z=0.032m; on top of another cube is target_z + 0.048m.
"""


def _solve_2link_vertical_ik(
    dx: float,
    dy: float,
    dz: float,
    l1: float = 0.32,
    l2: float = 0.28,
    mirrored_x: bool = False,
) -> Tuple[float, float, float, float]:
    """Closed-form elbow-up IK for a 4-DoF vertical-wrist articulated arm."""
    if mirrored_x:
        j1 = math.atan2(-dy, -dx)
    else:
        j1 = math.atan2(dy, dx)
    u = math.hypot(dx, dy)
    v = -dz  # positive pitch tilts +X (or -X for mirrored) downward
    d = math.hypot(u, v)
    max_r = (l1 + l2) * 0.992
    min_r = abs(l1 - l2) + 0.02
    if d > max_r:
        scale = max_r / (d + 1e-9)
        u *= scale
        v *= scale
        d = max_r
    elif d < min_r:
        scale = min_r / (d + 1e-9)
        u *= scale
        v *= scale
        d = min_r
    cos_q3 = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    q3 = math.acos(cos_q3)  # elbow-up branch
    q2 = math.atan2(v, u) - math.atan2(l2 * math.sin(q3), l1 + l2 * math.cos(q3))
    q4 = -(q2 + q3)
    return j1, q2, q3, q4


class MultiMorphologyEnv:
    """MuJoCo tabletop simulation supporting all 4 robot morphologies and privileged physics readout."""

    def __init__(
        self,
        morphology: str,
        task_spec: TaskSpec,
        record_trajectory: bool = False,
        record_stride: int = 8,
        allowed_primitives: Optional[Sequence[str]] = None,
    ):
        if morphology not in MORPHOLOGY_NAMES:
            raise ValueError(f"Unknown morphology: {morphology}")
        self.morphology = morphology
        self.task_spec = task_spec
        self.record_trajectory = record_trajectory
        self.record_stride = record_stride
        self.allowed_primitives = set(allowed_primitives) if allowed_primitives else set(PRIMITIVE_LIST)

        xml = build_mjcf_xml(morphology, task_spec.objects, task_spec.goal_zones)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self._obj_meta = {o.name: o for o in task_spec.objects}
        self._goal_meta = {g.name: g for g in task_spec.goal_zones}

        # State tracking
        self.active_arm = "left"  # for bimanual_dual
        self.gripper_open = 1.0
        self.sim_steps = 0
        self.max_contact_force = 0.0
        self.total_ee_path = 0.0
        self.peak_object_height: Dict[str, float] = {o.name: o.pos[2] for o in task_spec.objects}
        self.primitive_calls: List[str] = []
        self.current_action_label = "init"
        self.trajectory_frames: List[Dict[str, Any]] = []

        # Cache IDs
        self._obj_body_ids = {
            o.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{o.name}")
            for o in task_spec.objects
        }
        self._obj_geom_ids = {
            o.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{o.name}")
            for o in task_spec.objects
        }
        self._goal_site_ids = {
            g.name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"goal_{g.name}")
            for g in task_spec.goal_zones
        }
        if morphology == "bimanual_dual":
            self._ee_site_left = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_ee_site")
            self._ee_site_right = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_ee_site")
            self._finger_geom_ids = {
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in (
                    "left_finger_left_geom",
                    "left_finger_right_geom",
                    "right_finger_left_geom",
                    "right_finger_right_geom",
                )
            }
        else:
            self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
            self._finger_geom_ids = {
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                for n in ("finger_left_geom", "finger_right_geom")
            }

        self._reset_to_home()

    def _ee_site(self) -> int:
        if self.morphology == "bimanual_dual":
            return self._ee_site_left if self.active_arm == "left" else self._ee_site_right
        return self._ee_site_id

    def _grip_ctrl(self, open_frac: float) -> float:
        # range is [-0.018, 0.022]: -0.016 is fully open (~0.068m gap), +0.012 is tightly closed (~0.012m gap)
        open_frac = float(np.clip(open_frac, 0.0, 1.0))
        return 0.014 - 0.030 * open_frac

    def _ik_ctrl(self, x: float, y: float, z: float, yaw: float = 0.0, open_frac: Optional[float] = None) -> np.ndarray:
        if open_frac is None:
            open_frac = self.gripper_open
        gc = self._grip_ctrl(open_frac)
        x = float(np.clip(x, -0.28, 0.28))
        y = float(np.clip(y, -0.24, 0.24))
        z = float(np.clip(z, 0.018, 0.30))

        if self.morphology == "arm_6dof":
            j1, j2, j3, j4 = _solve_2link_vertical_ik(
                x - (-0.36), y - 0.0, (z + 0.108) - 0.26, 0.32, 0.28, mirrored_x=False
            )
            j5 = 0.0
            j6 = float(np.clip(yaw - j1, -3.0, 3.0))
            return np.array([j1, j2, j3, j4, j5, j6, gc, gc], dtype=np.float64)

        if self.morphology == "gantry_4dof":
            gx = float(np.clip(x, -0.34, 0.34))
            gy = float(np.clip(y, -0.26, 0.26))
            gz = float(np.clip(z - 0.292, -0.31, 0.06))
            gyaw = float(np.clip(yaw, -3.0, 3.0))
            return np.array([gx, gy, gz, gyaw, gc, gc], dtype=np.float64)

        if self.morphology == "planar_2link":
            dx = x - 0.0
            dy = y - (-0.36)
            l1, l2 = 0.32, 0.30
            d = math.hypot(dx, dy)
            max_r = (l1 + l2) * 0.99
            min_r = abs(l1 - l2) + 0.02
            if d > max_r:
                dx *= max_r / (d + 1e-9)
                dy *= max_r / (d + 1e-9)
                d = max_r
            elif d < min_r:
                dx *= min_r / (d + 1e-9)
                dy *= min_r / (d + 1e-9)
                d = min_r
            phi = math.atan2(-dx, dy)
            cos_q2 = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
            q2 = math.acos(cos_q2)
            q1 = phi - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
            q3 = float(np.clip(z - 0.232, -0.24, 0.11))
            q4 = float(np.clip(yaw - (q1 + q2), -3.0, 3.0))
            return np.array([q1, q2, q3, q4, gc, gc], dtype=np.float64)

        if self.morphology == "bimanual_dual":
            # Left park: (-0.22, -0.14, 0.24), Right park: (+0.22, 0.14, 0.24)
            open_gc = self._grip_ctrl(1.0)
            if self.active_arm == "left":
                l1, l2, l3, l4 = _solve_2link_vertical_ik(
                    x - (-0.38), y - 0.0, (z + 0.068) - 0.25, 0.32, 0.28, mirrored_x=False
                )
                r1, r2, r3, r4 = _solve_2link_vertical_ik(
                    0.22 - 0.38, 0.14, (0.25 + 0.068) - 0.25, 0.32, 0.28, mirrored_x=True
                )
                return np.array([l1, l2, l3, l4, gc, gc, r1, r2, r3, r4, open_gc, open_gc], dtype=np.float64)
            else:
                l1, l2, l3, l4 = _solve_2link_vertical_ik(
                    -0.22 - (-0.38), -0.14, (0.25 + 0.068) - 0.25, 0.32, 0.28, mirrored_x=False
                )
                r1, r2, r3, r4 = _solve_2link_vertical_ik(
                    x - 0.38, y - 0.0, (z + 0.068) - 0.25, 0.32, 0.28, mirrored_x=True
                )
                return np.array([l1, l2, l3, l4, open_gc, open_gc, r1, r2, r3, r4, gc, gc], dtype=np.float64)

        raise ValueError(self.morphology)

    def _reset_to_home(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.active_arm = "left"
        self.gripper_open = 1.0
        ctrl = self._ik_ctrl(0.0, 0.0, 0.22, yaw=0.0, open_frac=1.0)
        self.data.ctrl[:] = ctrl
        # Initialize robot qpos directly to home pose (skip freejoints of objects)
        n_obj_qpos = 7 * len(self.task_spec.objects)
        self.data.qpos[n_obj_qpos : n_obj_qpos + len(ctrl)] = ctrl
        mujoco.mj_forward(self.model, self.data)
        self._last_ee = self.get_ee_pose_np().copy()
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
        self._last_ee = self.get_ee_pose_np().copy()
        if self.record_trajectory:
            self._capture_frame()

    def _step_physics(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            self.sim_steps += 1
            ee_now = self.get_ee_pose_np()
            self.total_ee_path += float(np.linalg.norm(ee_now - self._last_ee))
            self._last_ee = ee_now.copy()
            cf = self._read_contact_force(None)
            if cf > self.max_contact_force:
                self.max_contact_force = cf
            for name, bid in self._obj_body_ids.items():
                z = float(self.data.xpos[bid][2])
                if z > self.peak_object_height[name]:
                    self.peak_object_height[name] = z
            if self.record_trajectory and (self.sim_steps % self.record_stride == 0):
                self._capture_frame()

    def _capture_frame(self) -> None:
        """Record exact MuJoCo body world positions for physically faithful Three.js playback."""
        # Extract key robot joint/link world points for Three.js rendering
        if self.morphology == "arm_6dof":
            body_names = [
                "base_pedestal",
                "link1_shoulder",
                "link2_upper",
                "link3_forearm",
                "link4_wrist_p",
                "gripper_base",
                "finger_left",
                "finger_right",
            ]
        elif self.morphology == "gantry_4dof":
            body_names = [
                "gantry_bridge_x",
                "gantry_carriage_y",
                "gantry_quill_z",
                "gripper_base",
                "finger_left",
                "finger_right",
            ]
        elif self.morphology == "planar_2link":
            body_names = [
                "scara_base",
                "scara_link1",
                "scara_link2",
                "scara_quill",
                "gripper_base",
                "finger_left",
                "finger_right",
            ]
        else:
            body_names = [
                "left_pedestal",
                "left_link1",
                "left_link2",
                "left_link3",
                "left_wrist",
                "left_gripper_base",
                "left_finger_left",
                "left_finger_right",
                "right_pedestal",
                "right_link1",
                "right_link2",
                "right_link3",
                "right_wrist",
                "right_gripper_base",
                "right_finger_left",
                "right_finger_right",
            ]

        links = {}
        for bn in body_names:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            links[bn] = [round(float(v), 4) for v in self.data.xpos[bid]]

        objs = {}
        for name, bid in self._obj_body_ids.items():
            pos = self.data.xpos[bid]
            quat = self.data.xquat[bid]
            objs[name] = {
                "pos": [round(float(v), 4) for v in pos],
                "quat": [round(float(v), 4) for v in quat],
            }

        ev = self.evaluate()
        self.trajectory_frames.append({
            "step": self.sim_steps,
            "action": self.current_action_label,
            "ee": [round(float(v), 4) for v in self.get_ee_pose_np()],
            "gripper_open": round(float(self.gripper_open), 3),
            "contact_force": round(float(self._read_contact_force(None)), 2),
            "critic_score": ev["critic_score"],
            "success": ev["success"],
            "active_arm": self.active_arm,
            "links": links,
            "objects": objs,
        })

    def get_ee_pose_np(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site()].copy()

    def _read_contact_force(self, obj_name: Optional[str] = None) -> float:
        target_gid = self._obj_geom_ids[obj_name] if (obj_name and obj_name in self._obj_geom_ids) else None
        total = 0.0
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            involves_finger = (g1 in self._finger_geom_ids) or (g2 in self._finger_geom_ids)
            if not involves_finger:
                continue
            if target_gid is not None and (g1 != target_gid and g2 != target_gid):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            total += float(np.linalg.norm(wrench[:3]))
        return total

    def get_privileged_state(self) -> Dict[str, Any]:
        obj_poses = {name: self.data.xpos[bid].copy() for name, bid in self._obj_body_ids.items()}
        obj_vels = {}
        for name, bid in self._obj_body_ids.items():
            # Freejoint linear velocity is first 3 entries of cvel[3:6]
            obj_vels[name] = self.data.cvel[bid][3:6].copy()
        goal_poses = {name: self.data.site_xpos[sid].copy() for name, sid in self._goal_site_ids.items()}
        return {
            "obj_poses": obj_poses,
            "obj_vels": obj_vels,
            "goal_poses": goal_poses,
            "ee_pos": self.get_ee_pose_np(),
            "max_contact_force": self.max_contact_force,
            "peak_object_height": dict(self.peak_object_height),
            "total_ee_path": self.total_ee_path,
        }

    def evaluate(self) -> Dict[str, Any]:
        st = self.get_privileged_state()
        return evaluate_task(
            self.task_spec,
            st["obj_poses"],
            st["obj_vels"],
            st["goal_poses"],
            st["ee_pos"],
            st["max_contact_force"],
            st["peak_object_height"],
            st["total_ee_path"],
        )

    def _check_allowed(self, name: str) -> None:
        if name not in self.allowed_primitives:
            raise PermissionError(f"Primitive '{name}' is disabled in this ablation.")
        self.primitive_calls.append(name)

    # =========================================================================
    # THE 22 UNIFIED PRIMITIVES
    # =========================================================================

    # --- Perception (6) ---
    def perceive_obj(self, name: str) -> Dict[str, Any]:
        self._check_allowed("perceive_obj")
        if name not in self._obj_body_ids:
            return {"exists": False, "pos": (0.0, 0.0, 0.0), "color": "unknown", "size": (0.0, 0.0, 0.0)}
        p = self.data.xpos[self._obj_body_ids[name]]
        m = self._obj_meta[name]
        return {
            "exists": True,
            "pos": (float(p[0]), float(p[1]), float(p[2])),
            "color": m.color_name,
            "size": (2 * m.half_size[0], 2 * m.half_size[1], 2 * m.half_size[2]),
        }

    def list_objects(self) -> List[str]:
        self._check_allowed("list_objects")
        return list(self._obj_body_ids.keys())

    def get_obj_pose(self, name: str) -> Tuple[float, float, float]:
        self._check_allowed("get_obj_pose")
        p = self.data.xpos[self._obj_body_ids[name]]
        return (float(p[0]), float(p[1]), float(p[2]))

    def get_obj_color(self, name: str) -> str:
        self._check_allowed("get_obj_color")
        return self._obj_meta[name].color_name

    def get_obj_size(self, name: str) -> Tuple[float, float, float]:
        self._check_allowed("get_obj_size")
        hs = self._obj_meta[name].half_size
        return (2 * hs[0], 2 * hs[1], 2 * hs[2])

    def get_goal_pose(self, name: str) -> Tuple[float, float, float]:
        self._check_allowed("get_goal_pose")
        p = self.data.site_xpos[self._goal_site_ids[name]]
        return (float(p[0]), float(p[1]), float(p[2]))

    # --- Measurement (5) ---
    def measure_dist(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        self._check_allowed("measure_dist")
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    def measure_xy_dist(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        self._check_allowed("measure_xy_dist")
        return float(math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1])))

    def measure_z_gap(self, p1: Sequence[float], p2: Sequence[float]) -> float:
        self._check_allowed("measure_z_gap")
        return float(p1[2]) - float(p2[2])

    def is_within_reach(self, x: float, y: float, z: float) -> bool:
        self._check_allowed("is_within_reach")
        return (-0.26 <= x <= 0.26) and (-0.22 <= y <= 0.22) and (0.015 <= z <= 0.28)

    def check_obstacle_between(
        self,
        p1: Sequence[float],
        p2: Sequence[float],
        ignore: Optional[Sequence[str]] = None,
    ) -> Optional[str]:
        self._check_allowed("check_obstacle_between")
        ign = set(ignore or [])
        a = np.asarray(p1[:2], dtype=float)
        b = np.asarray(p2[:2], dtype=float)
        ab = b - a
        ab_len2 = float(np.dot(ab, ab)) + 1e-9
        for name, bid in self._obj_body_ids.items():
            if name in ign:
                continue
            c = self.data.xpos[bid][:2]
            t = float(np.clip(np.dot(c - a, ab) / ab_len2, 0.0, 1.0))
            if 0.1 < t < 0.9:
                proj = a + t * ab
                if float(np.linalg.norm(c - proj)) < 0.055:
                    return name
        return None

    # --- Proprioception & Physics (4) ---
    def get_ee_pose(self) -> Tuple[float, float, float]:
        self._check_allowed("get_ee_pose")
        p = self.get_ee_pose_np()
        return (float(p[0]), float(p[1]), float(p[2]))

    def get_gripper_state(self) -> float:
        self._check_allowed("get_gripper_state")
        return float(self.gripper_open)

    def check_contact(self, obj_name: str) -> bool:
        self._check_allowed("check_contact")
        return self._read_contact_force(obj_name) > 0.2

    def get_contact_force(self, obj_name: Optional[str] = None) -> float:
        self._check_allowed("get_contact_force")
        return float(self._read_contact_force(obj_name))

    # --- Motion & IK (5) ---
    def move_ee(self, x: float, y: float, z: float, yaw: float = 0.0, speed: float = 1.0) -> bool:
        self._check_allowed("move_ee")
        self.current_action_label = f"move_ee({x:.2f},{y:.2f},{z:.2f})"
        if self.sim_steps > 2600:
            return False

        # Bimanual arm selection when gripper is open and safely above table
        if self.morphology == "bimanual_dual" and self.gripper_open > 0.5 and z >= 0.13 and self.get_ee_pose_np()[2] >= 0.11:
            desired_arm = "left" if x <= 0.0 else "right"
            if desired_arm != self.active_arm:
                self.active_arm = desired_arm

        start_ctrl = self.data.ctrl.copy()
        target_ctrl = self._ik_ctrl(x, y, z, yaw=yaw, open_frac=self.gripper_open)
        dist = float(np.linalg.norm(np.array([x, y, z]) - self.get_ee_pose_np()))
        n_interp = int(np.clip(dist / (0.004 * max(0.3, speed)), 18, 85))
        for k in range(1, n_interp + 1):
            alpha = k / n_interp
            s = 0.5 - 0.5 * math.cos(math.pi * alpha)
            self.data.ctrl[:] = (1.0 - s) * start_ctrl + s * target_ctrl
            self._step_physics(1)
        # Settle until within 4mm or max 45 steps
        target_pt = np.array([x, y, z], dtype=np.float64)
        for _ in range(45):
            self.data.ctrl[:] = target_ctrl
            self._step_physics(1)
            if float(np.linalg.norm(self.get_ee_pose_np() - target_pt)) < 0.004:
                break
        err = float(np.linalg.norm(self.get_ee_pose_np() - target_pt))
        return err < 0.025

    def move_ee_relative(self, dx: float, dy: float, dz: float, speed: float = 1.0) -> bool:
        self._check_allowed("move_ee_relative")
        cx, cy, cz = self.get_ee_pose_np()
        return self.move_ee(float(cx + dx), float(cy + dy), float(cz + dz), speed=speed)

    def move_above(self, target: Union[str, Sequence[float]], clearance: float = 0.12) -> bool:
        self._check_allowed("move_above")
        if isinstance(target, str):
            if target in self._obj_body_ids:
                p = self.data.xpos[self._obj_body_ids[target]]
                tx, ty, tz = float(p[0]), float(p[1]), float(p[2]) + clearance
            elif target in self._goal_site_ids:
                p = self.data.site_xpos[self._goal_site_ids[target]]
                tx, ty, tz = float(p[0]), float(p[1]), float(p[2]) + clearance
            else:
                raise KeyError(f"Unknown target: {target}")
        else:
            tx, ty, tz = float(target[0]), float(target[1]), float(target[2]) + clearance
        self.current_action_label = f"move_above({target})"
        # First lift vertically if currently low to avoid knocking objects over
        cx, cy, cz = self.get_ee_pose_np()
        safe_z = max(tz, 0.14)
        if cz < 0.11 and math.hypot(tx - cx, ty - cy) > 0.04:
            self.move_ee(float(cx), float(cy), safe_z, speed=1.1)
        return self.move_ee(tx, ty, max(tz, 0.11), speed=1.0)

    def descend_to(self, z: float, speed: float = 0.6) -> bool:
        self._check_allowed("descend_to")
        cx, cy, _ = self.get_ee_pose_np()
        self.current_action_label = f"descend_to({z:.3f})"
        return self.move_ee(float(cx), float(cy), float(z), speed=speed)

    def retreat_home(self) -> bool:
        self._check_allowed("retreat_home")
        self.current_action_label = "retreat_home()"
        cx, cy, cz = self.get_ee_pose_np()
        if cz < 0.16:
            self.move_ee(float(cx), float(cy), 0.20, speed=1.1)
        return self.move_ee(0.0, 0.0, 0.22, speed=1.0)

    # --- Actuation (2) ---
    def set_gripper(self, open_frac: float) -> bool:
        self._check_allowed("set_gripper")
        self.gripper_open = float(np.clip(open_frac, 0.0, 1.0))
        self.current_action_label = f"set_gripper({self.gripper_open:.1f})"
        gc = self._grip_ctrl(self.gripper_open)
        if self.morphology == "arm_6dof":
            idxs = [6, 7]
        elif self.morphology in ("gantry_4dof", "planar_2link"):
            idxs = [4, 5]
        else:
            idxs = [4, 5] if self.active_arm == "left" else [10, 11]
        start_vals = self.data.ctrl[idxs].copy()
        for k in range(1, 22):
            a = k / 21.0
            self.data.ctrl[idxs] = (1.0 - a) * start_vals + a * gc
            self._step_physics(1)
        return True

    def wait_settle(self, steps: int = 25) -> None:
        self._check_allowed("wait_settle")
        self.current_action_label = f"wait_settle({steps})"
        self._step_physics(int(np.clip(steps, 1, 100)))


def execute_policy_code(
    code: str,
    morphology: str,
    task_spec: TaskSpec,
    record_trajectory: bool = False,
    allowed_primitives: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Safely execute a generated Code-as-Policy Python snippet against the 22-primitive API."""
    env = MultiMorphologyEnv(
        morphology=morphology,
        task_spec=task_spec,
        record_trajectory=record_trajectory,
        allowed_primitives=allowed_primitives,
    )
    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "math":
            return math
        if name == "numpy":
            return np
        raise ImportError(f"Import of '{name}' is not permitted in policy sandbox.")

    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "min": min,
        "max": max,
        "round": round,
        "len": len,
        "range": range,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "enumerate": enumerate,
        "zip": zip,
        "sorted": sorted,
        "sum": sum,
        "any": any,
        "all": all,
        "print": lambda *a, **kw: None,
        "True": True,
        "False": False,
        "None": None,
    }
    ns: Dict[str, Any] = {"__builtins__": safe_builtins, "api": env, "math": math, "np": np}
    error_msg: Optional[str] = None
    try:
        exec(compile(code, "<policy>", "exec"), ns, ns)
        if "run_policy" in ns and callable(ns["run_policy"]):
            ns["run_policy"](env)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    # Brief settle at end
    env._step_physics(15)
    ev = env.evaluate()
    if error_msg:
        ev["diagnostics"].insert(0, f"Runtime error: {error_msg}")
        ev["critic_score"] = round(max(0.0, ev["critic_score"] - 0.25), 4)
    ev["error"] = error_msg
    ev["sim_steps"] = env.sim_steps
    ev["num_primitive_calls"] = len(env.primitive_calls)
    ev["unique_primitives"] = len(set(env.primitive_calls))
    if record_trajectory:
        ev["trajectory"] = env.trajectory_frames
    return ev
