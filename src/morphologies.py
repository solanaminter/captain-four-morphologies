"""Programmatic MuJoCo MJCF builders for 4 distinct robot morphologies sharing a tabletop workspace.

Morphologies:
  1. arm_6dof      - 6-DoF articulated industrial arm (base pedestal + 6 revolute joints + parallel gripper)
  2. gantry_4dof   - 4-DoF Cartesian overhead gantry (X/Y/Z prismatic rails + yaw + parallel gripper)
  3. planar_2link  - 2-Link planar SCARA arm (2 horizontal revolute links + Z quill + yaw + parallel gripper)
  4. bimanual_dual - Dual-arm bimanual rig (two opposing 4-DoF articulated arms + 2 parallel grippers)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


MORPHOLOGY_NAMES = ("arm_6dof", "gantry_4dof", "planar_2link", "bimanual_dual")

MORPHOLOGY_META: Dict[str, Dict] = {
    "arm_6dof": {
        "display_name": "6-DoF Articulated Arm",
        "short_name": "6-DoF Arm",
        "dof": 6,
        "actuators": 8,
        "joint_types": "6 Revolute + 2 Prismatic Gripper",
        "base_pos": [-0.36, 0.0, 0.0],
        "color": "#38bdf8",
        "description": "Pedestal-mounted UR-style serial manipulator with 6 revolute joints.",
    },
    "gantry_4dof": {
        "display_name": "4-DoF Cartesian Gantry",
        "short_name": "4-DoF Gantry",
        "dof": 4,
        "actuators": 6,
        "joint_types": "3 Prismatic (X,Y,Z) + 1 Revolute Yaw + 2 Gripper",
        "base_pos": [0.0, 0.0, 0.50],
        "color": "#a78bfa",
        "description": "Overhead XYZ Cartesian bridge with vertical quill and wrist yaw.",
    },
    "planar_2link": {
        "display_name": "2-Link Planar SCARA",
        "short_name": "2-Link Planar",
        "dof": 4,
        "actuators": 6,
        "joint_types": "2 Horizontal Revolute + 1 Z Quill + 1 Yaw + 2 Gripper",
        "base_pos": [0.0, -0.36, 0.0],
        "color": "#34d399",
        "description": "South-mounted 2-link horizontal SCARA arm with vertical prismatic quill.",
    },
    "bimanual_dual": {
        "display_name": "Dual-Arm Bimanual Rig",
        "short_name": "Dual-Arm Rig",
        "dof": 8,
        "actuators": 12,
        "joint_types": "2x (4 Revolute + 2 Gripper)",
        "base_pos": [0.0, 0.0, 0.0],
        "color": "#fb923c",
        "description": "Two opposing 4-DoF articulated arms at X=-0.38m and X=+0.38m with dynamic arm routing.",
    },
}


@dataclass
class SceneObject:
    name: str
    color_name: str
    rgba: Tuple[float, float, float, float]
    pos: Tuple[float, float, float]
    half_size: Tuple[float, float, float] = (0.022, 0.022, 0.022)
    mass: float = 0.08


@dataclass
class GoalZone:
    name: str
    pos: Tuple[float, float, float]
    rgba: Tuple[float, float, float, float]
    radius: float = 0.055


def _gripper_xml(prefix: str = "") -> str:
    """Reusable parallel-jaw gripper pointing downward (-Z), fingertip center at (0, 0, -0.075)."""
    p = f"{prefix}_" if prefix else ""
    return f"""
        <body name="{p}gripper_base" pos="0 0 -0.02" gravcomp="1">
          <inertial pos="0 0 -0.02" mass="0.12" diaginertia="0.0002 0.0002 0.0002"/>
          <geom name="{p}palm_geom" type="box" size="0.032 0.016 0.012" pos="0 0 0"
                rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>
          <site name="{p}ee_site" pos="0 0 -0.048" size="0.008" rgba="0.98 0.8 0.1 0.9"/>
          <body name="{p}finger_left" pos="-0.024 0 -0.042" gravcomp="1">
            <inertial pos="0 0 0" mass="0.04" diaginertia="0.00005 0.00005 0.00005"/>
            <joint name="{p}grip_left" type="slide" axis="1 0 0" range="-0.018 0.022" damping="6.0"/>
            <geom name="{p}finger_left_geom" type="box" size="0.006 0.014 0.024"
                  rgba="0.85 0.88 0.92 1" friction="2.2 0.02 0.002" condim="4"
                  solref="0.008 1" solimp="0.95 0.99 0.001"/>
          </body>
          <body name="{p}finger_right" pos="0.024 0 -0.042" gravcomp="1">
            <inertial pos="0 0 0" mass="0.04" diaginertia="0.00005 0.00005 0.00005"/>
            <joint name="{p}grip_right" type="slide" axis="-1 0 0" range="-0.018 0.022" damping="6.0"/>
            <geom name="{p}finger_right_geom" type="box" size="0.006 0.014 0.024"
                  rgba="0.85 0.88 0.92 1" friction="2.2 0.02 0.002" condim="4"
                  solref="0.008 1" solimp="0.95 0.99 0.001"/>
          </body>
        </body>
    """


def _robot_arm_6dof() -> Tuple[str, str]:
    """Morphology 1: 6-DoF articulated industrial arm mounted at (-0.36, 0, 0)."""
    body = f"""
      <body name="base_pedestal" pos="-0.36 0 0">
        <geom name="pedestal_geom" type="cylinder" size="0.065 0.09" pos="0 0 0.09"
              rgba="0.22 0.26 0.34 1" contype="0" conaffinity="0"/>
        <body name="link1_shoulder" pos="0 0 0.18">
          <inertial pos="0 0 0.04" mass="1.2" diaginertia="0.005 0.005 0.005"/>
          <joint name="j1_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="4.0"/>
          <geom name="link1_geom" type="cylinder" size="0.042 0.04" pos="0 0 0.04"
                rgba="0.22 0.56 0.88 1" contype="0" conaffinity="0"/>
          <body name="link2_upper" pos="0 0 0.08">
            <inertial pos="0.16 0 0" mass="1.0" diaginertia="0.008 0.008 0.004"/>
            <joint name="j2_shoulder" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="4.0"/>
            <geom name="link2_geom" type="capsule" fromto="0 0 0 0.32 0 0" size="0.026"
                  rgba="0.26 0.66 0.94 1" contype="0" conaffinity="0"/>
            <body name="link3_forearm" pos="0.32 0 0">
              <inertial pos="0.14 0 0" mass="0.8" diaginertia="0.006 0.006 0.003"/>
              <joint name="j3_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="3.0"/>
              <geom name="link3_geom" type="capsule" fromto="0 0 0 0.28 0 0" size="0.022"
                    rgba="0.35 0.74 0.96 1" contype="0" conaffinity="0"/>
              <body name="link4_wrist_p" pos="0.28 0 0">
                <inertial pos="0 0 -0.02" mass="0.3" diaginertia="0.001 0.001 0.001"/>
                <joint name="j4_wrist_pitch" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="2.0"/>
                <geom name="link4_geom" type="sphere" size="0.024"
                      rgba="0.18 0.30 0.42 1" contype="0" conaffinity="0"/>
                <body name="link5_wrist_r" pos="0 0 -0.02">
                  <inertial pos="0 0 -0.01" mass="0.2" diaginertia="0.0005 0.0005 0.0005"/>
                  <joint name="j5_wrist_roll" type="hinge" axis="1 0 0" range="-2.2 2.2" damping="1.5"/>
                  <geom name="link5_geom" type="cylinder" size="0.018 0.015" pos="0 0 -0.01"
                        rgba="0.55 0.65 0.78 1" contype="0" conaffinity="0"/>
                  <body name="link6_wrist_y" pos="0 0 -0.02">
                    <inertial pos="0 0 -0.01" mass="0.15" diaginertia="0.0003 0.0003 0.0003"/>
                    <joint name="j6_wrist_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.2"/>
                    <geom name="link6_geom" type="cylinder" size="0.016 0.012" pos="0 0 -0.01"
                          rgba="0.72 0.78 0.86 1" contype="0" conaffinity="0"/>
                    {_gripper_xml()}
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    """
    actuators = """
      <position name="act_j1" joint="j1_yaw" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_j2" joint="j2_shoulder" kp="600" kv="40" forcerange="-180 180"/>
      <position name="act_j3" joint="j3_elbow" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_j4" joint="j4_wrist_pitch" kp="300" kv="22" forcerange="-80 80"/>
      <position name="act_j5" joint="j5_wrist_roll" kp="200" kv="16" forcerange="-50 50"/>
      <position name="act_j6" joint="j6_wrist_yaw" kp="160" kv="12" forcerange="-40 40"/>
      <position name="act_grip_l" joint="grip_left" kp="300" kv="18" forcerange="-45 45"/>
      <position name="act_grip_r" joint="grip_right" kp="300" kv="18" forcerange="-45 45"/>
    """
    return body, actuators


def _robot_gantry_4dof() -> Tuple[str, str]:
    """Morphology 2: 4-DoF Cartesian overhead gantry."""
    body = f"""
      <body name="gantry_frame" pos="0 0 0">
        <geom name="pillar_fl" type="cylinder" fromto="-0.40 -0.32 0 -0.40 -0.32 0.50" size="0.016"
              rgba="0.25 0.22 0.36 1" contype="0" conaffinity="0"/>
        <geom name="pillar_fr" type="cylinder" fromto="0.40 -0.32 0 0.40 -0.32 0.50" size="0.016"
              rgba="0.25 0.22 0.36 1" contype="0" conaffinity="0"/>
        <geom name="pillar_bl" type="cylinder" fromto="-0.40 0.32 0 -0.40 0.32 0.50" size="0.016"
              rgba="0.25 0.22 0.36 1" contype="0" conaffinity="0"/>
        <geom name="pillar_br" type="cylinder" fromto="0.40 0.32 0 0.40 0.32 0.50" size="0.016"
              rgba="0.25 0.22 0.36 1" contype="0" conaffinity="0"/>
        <geom name="rail_y_left" type="box" size="0.42 0.016 0.016" pos="0 -0.32 0.50"
              rgba="0.38 0.30 0.58 1" contype="0" conaffinity="0"/>
        <geom name="rail_y_right" type="box" size="0.42 0.016 0.016" pos="0 0.32 0.50"
              rgba="0.38 0.30 0.58 1" contype="0" conaffinity="0"/>
        <body name="gantry_bridge_x" pos="0 0 0.50">
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.01 0.02"/>
          <joint name="gx" type="slide" axis="1 0 0" range="-0.36 0.36" damping="12.0"/>
          <geom name="bridge_geom" type="box" size="0.020 0.34 0.018" pos="0 0 0"
                rgba="0.56 0.42 0.88 1" contype="0" conaffinity="0"/>
          <body name="gantry_carriage_y" pos="0 0 -0.02">
            <inertial pos="0 0 0" mass="0.6" diaginertia="0.005 0.005 0.005"/>
            <joint name="gy" type="slide" axis="0 1 0" range="-0.28 0.28" damping="10.0"/>
            <geom name="carriage_geom" type="box" size="0.036 0.036 0.022" pos="0 0 0"
                  rgba="0.68 0.54 0.96 1" contype="0" conaffinity="0"/>
            <body name="gantry_quill_z" pos="0 0 -0.10">
              <inertial pos="0 0 0" mass="0.4" diaginertia="0.003 0.003 0.002"/>
              <joint name="gz" type="slide" axis="0 0 1" range="-0.32 0.08" damping="10.0"/>
              <geom name="quill_geom" type="cylinder" size="0.016 0.14" pos="0 0 0.12"
                    rgba="0.78 0.72 0.96 1" contype="0" conaffinity="0"/>
              <body name="gantry_yaw" pos="0 0 -0.02">
                <inertial pos="0 0 0" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
                <joint name="gyaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.5"/>
                <geom name="gyaw_geom" type="cylinder" size="0.018 0.012" pos="0 0 -0.01"
                      rgba="0.85 0.82 0.95 1" contype="0" conaffinity="0"/>
                {_gripper_xml()}
              </body>
            </body>
          </body>
        </body>
      </body>
    """
    actuators = """
      <position name="act_gx" joint="gx" kp="800" kv="45" forcerange="-200 200"/>
      <position name="act_gy" joint="gy" kp="800" kv="45" forcerange="-200 200"/>
      <position name="act_gz" joint="gz" kp="800" kv="45" forcerange="-200 200"/>
      <position name="act_gyaw" joint="gyaw" kp="180" kv="14" forcerange="-40 40"/>
      <position name="act_grip_l" joint="grip_left" kp="300" kv="18" forcerange="-45 45"/>
      <position name="act_grip_r" joint="grip_right" kp="300" kv="18" forcerange="-45 45"/>
    """
    return body, actuators


def _robot_planar_2link() -> Tuple[str, str]:
    """Morphology 3: 2-Link Planar SCARA arm mounted at south base (0, -0.36, 0)."""
    body = f"""
      <body name="scara_base" pos="0 -0.36 0">
        <geom name="scara_pedestal" type="cylinder" size="0.058 0.17" pos="0 0 0.17"
              rgba="0.16 0.30 0.26 1" contype="0" conaffinity="0"/>
        <body name="scara_link1" pos="0 0 0.34">
          <inertial pos="0 0.16 0" mass="1.0" diaginertia="0.008 0.004 0.008"/>
          <joint name="s1_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="4.0"/>
          <geom name="scara_l1_geom" type="capsule" fromto="0 0 0 0 0.32 0" size="0.026"
                rgba="0.16 0.68 0.52 1" contype="0" conaffinity="0"/>
          <body name="scara_link2" pos="0 0.32 0.03">
            <inertial pos="0 0.15 0" mass="0.8" diaginertia="0.006 0.003 0.006"/>
            <joint name="s2_elbow" type="hinge" axis="0 0 1" range="-2.7 2.7" damping="3.0"/>
            <geom name="scara_l2_geom" type="capsule" fromto="0 0 0 0 0.30 0" size="0.022"
                  rgba="0.24 0.82 0.62 1" contype="0" conaffinity="0"/>
            <body name="scara_quill" pos="0 0.30 -0.05">
              <inertial pos="0 0 0" mass="0.35" diaginertia="0.002 0.002 0.001"/>
              <joint name="s3_quill" type="slide" axis="0 0 1" range="-0.24 0.12" damping="10.0"/>
              <geom name="scara_quill_geom" type="cylinder" size="0.015 0.11" pos="0 0 0.09"
                    rgba="0.65 0.90 0.82 1" contype="0" conaffinity="0"/>
              <body name="scara_wrist" pos="0 0 -0.02">
                <inertial pos="0 0 0" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
                <joint name="s4_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.2"/>
                <geom name="scara_wrist_geom" type="cylinder" size="0.016 0.012" pos="0 0 -0.01"
                      rgba="0.80 0.94 0.88 1" contype="0" conaffinity="0"/>
                {_gripper_xml()}
              </body>
            </body>
          </body>
        </body>
      </body>
    """
    actuators = """
      <position name="act_s1" joint="s1_yaw" kp="550" kv="38" forcerange="-160 160"/>
      <position name="act_s2" joint="s2_elbow" kp="500" kv="34" forcerange="-150 150"/>
      <position name="act_s3" joint="s3_quill" kp="750" kv="42" forcerange="-180 180"/>
      <position name="act_s4" joint="s4_yaw" kp="180" kv="14" forcerange="-40 40"/>
      <position name="act_grip_l" joint="grip_left" kp="300" kv="18" forcerange="-45 45"/>
      <position name="act_grip_r" joint="grip_right" kp="300" kv="18" forcerange="-45 45"/>
    """
    return body, actuators


def _robot_bimanual_dual() -> Tuple[str, str]:
    """Morphology 4: Dual-Arm Bimanual Rig (left arm at X=-0.38, right arm at X=+0.38)."""
    body = f"""
      <!-- Left Arm -->
      <body name="left_pedestal" pos="-0.38 0 0">
        <geom name="left_pedestal_geom" type="cylinder" size="0.055 0.09" pos="0 0 0.09"
              rgba="0.32 0.22 0.16 1" contype="0" conaffinity="0"/>
        <body name="left_link1" pos="0 0 0.18">
          <inertial pos="0 0 0.03" mass="0.9" diaginertia="0.004 0.004 0.004"/>
          <joint name="l_j1_yaw" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="4.0"/>
          <geom name="left_l1_geom" type="cylinder" size="0.036 0.035" pos="0 0 0.035"
                rgba="0.92 0.46 0.18 1" contype="0" conaffinity="0"/>
          <body name="left_link2" pos="0 0 0.07">
            <inertial pos="0.16 0 0" mass="0.85" diaginertia="0.006 0.006 0.003"/>
            <joint name="l_j2_shoulder" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="4.0"/>
            <geom name="left_l2_geom" type="capsule" fromto="0 0 0 0.32 0 0" size="0.023"
                  rgba="0.96 0.56 0.24 1" contype="0" conaffinity="0"/>
            <body name="left_link3" pos="0.32 0 0">
              <inertial pos="0.14 0 0" mass="0.7" diaginertia="0.005 0.005 0.002"/>
              <joint name="l_j3_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="3.0"/>
              <geom name="left_l3_geom" type="capsule" fromto="0 0 0 0.28 0 0" size="0.020"
                    rgba="0.98 0.68 0.36 1" contype="0" conaffinity="0"/>
              <body name="left_wrist" pos="0.28 0 0">
                <inertial pos="0 0 -0.02" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
                <joint name="l_j4_wrist" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="2.0"/>
                <geom name="left_w_geom" type="sphere" size="0.020"
                      rgba="0.40 0.28 0.20 1" contype="0" conaffinity="0"/>
                {_gripper_xml("left")}
              </body>
            </body>
          </body>
        </body>
      </body>

      <!-- Right Arm (mirrored at X=+0.38 facing -X) -->
      <body name="right_pedestal" pos="0.38 0 0">
        <geom name="right_pedestal_geom" type="cylinder" size="0.055 0.09" pos="0 0 0.09"
              rgba="0.32 0.22 0.16 1" contype="0" conaffinity="0"/>
        <body name="right_link1" pos="0 0 0.18">
          <inertial pos="0 0 0.03" mass="0.9" diaginertia="0.004 0.004 0.004"/>
          <joint name="r_j1_yaw" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="4.0"/>
          <geom name="right_l1_geom" type="cylinder" size="0.036 0.035" pos="0 0 0.035"
                rgba="0.92 0.36 0.42 1" contype="0" conaffinity="0"/>
          <body name="right_link2" pos="0 0 0.07">
            <inertial pos="-0.16 0 0" mass="0.85" diaginertia="0.006 0.006 0.003"/>
            <joint name="r_j2_shoulder" type="hinge" axis="0 -1 0" range="-1.8 1.8" damping="4.0"/>
            <geom name="right_l2_geom" type="capsule" fromto="0 0 0 -0.32 0 0" size="0.023"
                  rgba="0.96 0.46 0.48 1" contype="0" conaffinity="0"/>
            <body name="right_link3" pos="-0.32 0 0">
              <inertial pos="-0.14 0 0" mass="0.7" diaginertia="0.005 0.005 0.002"/>
              <joint name="r_j3_elbow" type="hinge" axis="0 -1 0" range="-2.4 2.4" damping="3.0"/>
              <geom name="right_l3_geom" type="capsule" fromto="0 0 0 -0.28 0 0" size="0.020"
                    rgba="0.98 0.58 0.58 1" contype="0" conaffinity="0"/>
              <body name="right_wrist" pos="-0.28 0 0">
                <inertial pos="0 0 -0.02" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
                <joint name="r_j4_wrist" type="hinge" axis="0 -1 0" range="-2.4 2.4" damping="2.0"/>
                <geom name="right_w_geom" type="sphere" size="0.020"
                      rgba="0.40 0.24 0.26 1" contype="0" conaffinity="0"/>
                {_gripper_xml("right")}
              </body>
            </body>
          </body>
        </body>
      </body>
    """
    actuators = """
      <position name="act_l1" joint="l_j1_yaw" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_l2" joint="l_j2_shoulder" kp="600" kv="40" forcerange="-180 180"/>
      <position name="act_l3" joint="l_j3_elbow" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_l4" joint="l_j4_wrist" kp="300" kv="22" forcerange="-80 80"/>
      <position name="act_lgrip_l" joint="left_grip_left" kp="300" kv="18" forcerange="-45 45"/>
      <position name="act_lgrip_r" joint="left_grip_right" kp="300" kv="18" forcerange="-45 45"/>

      <position name="act_r1" joint="r_j1_yaw" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_r2" joint="r_j2_shoulder" kp="600" kv="40" forcerange="-180 180"/>
      <position name="act_r3" joint="r_j3_elbow" kp="500" kv="35" forcerange="-150 150"/>
      <position name="act_r4" joint="r_j4_wrist" kp="300" kv="22" forcerange="-80 80"/>
      <position name="act_rgrip_l" joint="right_grip_left" kp="300" kv="18" forcerange="-45 45"/>
      <position name="act_rgrip_r" joint="right_grip_right" kp="300" kv="18" forcerange="-45 45"/>
    """
    return body, actuators


def build_mjcf_xml(
    morphology: str,
    objects: List[SceneObject],
    goal_zones: List[GoalZone],
) -> str:
    """Build complete MuJoCo MJCF XML for the requested morphology and task scene."""
    if morphology == "arm_6dof":
        robot_body, robot_act = _robot_arm_6dof()
    elif morphology == "gantry_4dof":
        robot_body, robot_act = _robot_gantry_4dof()
    elif morphology == "planar_2link":
        robot_body, robot_act = _robot_planar_2link()
    elif morphology == "bimanual_dual":
        robot_body, robot_act = _robot_bimanual_dual()
    else:
        raise ValueError(f"Unknown morphology: {morphology}")

    # Enable onboard gravity compensation on robot links (standard in industrial manipulators)
    robot_body = robot_body.replace('gravcomp="1"', '').replace('<body ', '<body gravcomp="1" ')

    obj_xml_parts = []
    for obj in objects:
        px, py, pz = obj.pos
        hx, hy, hz = obj.half_size
        r, g, b, a = obj.rgba
        obj_xml_parts.append(f"""
      <body name="obj_{obj.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
        <freejoint name="fj_{obj.name}"/>
        <inertial pos="0 0 0" mass="{obj.mass:.4f}" diaginertia="0.00003 0.00003 0.00003"/>
        <geom name="geom_{obj.name}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}"
              rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"
              friction="1.4 0.02 0.002" condim="4"
              solref="0.01 1" solimp="0.95 0.99 0.001"/>
      </body>""")

    zone_xml_parts = []
    for z in goal_zones:
        zx, zy, zz = z.pos
        r, g, b, a = z.rgba
        zone_xml_parts.append(f"""
      <site name="goal_{z.name}" type="cylinder" pos="{zx:.4f} {zy:.4f} {zz + 0.001:.4f}"
            size="{z.radius:.4f} 0.0015" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}"/>""")

    return f"""<mujoco model="captain_{morphology}">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" iterations="40"/>
  <default>
    <joint armature="0.01" damping="1.0"/>
    <geom margin="0.001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <default class="robot">
      <general/>
    </default>
  </default>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <!-- Tabletop -->
    <body name="table" pos="0 0 -0.02">
      <geom name="table_geom" type="box" size="0.45 0.36 0.02"
            rgba="0.12 0.14 0.18 1" friction="0.85 0.01 0.001" condim="4"/>
    </body>
    {''.join(zone_xml_parts)}
    {''.join(obj_xml_parts)}
    {robot_body}
  </worldbody>
  <actuator>
    {robot_act}
  </actuator>
</mujoco>
"""
