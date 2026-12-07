"""Skating-inspired procedural motions for the TRON 1 wheel-legged biped.

The WF_TRON1A has two driven wheels, so roller/ice-skating metaphors map
naturally: glide on both wheels, carve S-turns, pirouette on one leg, and
arabesque on one wheel.  Each frame is checked with MuJoCo forward kinematics
so the support wheel stays on the floor and no collision geom penetrates it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from extra_robots import _clamp, _hinge_info, _lowest_geom_z
from humanoid_reference import _canonical_save, _entry

FPS = 50.0
WHEEL_RADIUS = 0.08
HALF_WIDTH = 0.16


def _smoothstep(u: float) -> float:
  u = max(0.0, min(1.0, u))
  return u * u * (3.0 - 2.0 * u)


def _quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
  return R.from_euler("xyz", [roll, pitch, yaw]).as_quat()[[3, 0, 1, 2]]


def _stand_q(names: list[str]) -> np.ndarray:
  idx = {n: i for i, n in enumerate(names)}
  q = np.zeros(len(names), dtype=np.float64)
  q[idx["hip_L_Joint"]] = 0.42
  q[idx["hip_R_Joint"]] = -0.42
  q[idx["knee_L_Joint"]] = 0.84
  q[idx["knee_R_Joint"]] = -0.84
  return q


def _mode_pose(
  mode: str, t: float, duration: float
) -> tuple[float, float, float, float, float, float, float, float]:
  """Return v, yaw, roll, pitch, hipL, kneeL, hipR, kneeR; abad handled below."""
  ramp = _smoothstep(t / 0.45) * _smoothstep(max(0.0, duration - t) / 0.45)
  if mode == "glide":
    v = 2.0 * ramp
    yaw = roll = 0.0
    pitch = 0.08 * ramp
    hip_l, knee_l = 0.55, 1.00
    hip_r, knee_r = -0.55, -1.00
  elif mode == "slalom":
    freq = 0.75
    phase = 2.0 * math.pi * freq * t
    v = 1.8 * ramp
    yaw = math.atan2(0.45 * 2.0 * math.pi * freq * math.cos(phase) * ramp, max(0.3, v))
    roll = -0.22 * math.sin(phase) * ramp
    pitch = 0.06 * ramp
    shift = math.sin(phase) * ramp
    hip_l, knee_l = 0.50 + 0.08 * shift, 0.96 + 0.10 * abs(shift)
    hip_r, knee_r = -0.50 + 0.08 * shift, -0.96 - 0.10 * abs(shift)
  elif mode == "spin":
    # Two full turns, smooth start/stop, support on the left wheel.
    u = t / duration
    yaw = 4.0 * math.pi * _smoothstep(u)
    roll = pitch = 0.0
    v = 0.0
    lift = ramp
    hip_l, knee_l = 0.30, 0.70
    hip_r = -0.20 - 0.15 * lift
    knee_r = -1.40 * lift - 0.10
  elif mode == "arabesque":
    v = 1.6 * ramp
    yaw = roll = 0.0
    pitch = 0.35 * ramp
    hip_l, knee_l = 0.20, 0.50
    hip_r = -0.20 - 0.60 * ramp
    knee_r = -0.15 - 0.10 * ramp
  else:  # crossover
    freq = 0.75
    phase = 2.0 * math.pi * freq * t
    v = 1.5 * ramp
    yaw = math.atan2(0.35 * 2.0 * math.pi * freq * math.cos(phase) * ramp, max(0.3, v))
    roll = -0.20 * math.sin(phase) * ramp
    pitch = 0.05 * ramp
    swing = math.sin(phase)
    lift_l = max(0.0, swing) * ramp
    lift_r = max(0.0, -swing) * ramp
    hip_l, knee_l = 0.50, 0.96 + 0.55 * lift_l
    hip_r, knee_r = -0.50, -0.96 - 0.55 * lift_r
  return v, yaw, roll, pitch, hip_l, knee_l, hip_r, knee_r


def _build_skating(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  mode: str,
  duration: float,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  difficulty: str,
) -> dict[str, Any]:
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  names, qadrs, _vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  q_stand = _stand_q(names)
  q_stand = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q_stand, ranges)])

  frames = int(round(duration * FPS)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.zeros((frames, 4), dtype=np.float64)
  joints = np.zeros((frames, len(names)), dtype=np.float64)
  x = y = 0.0
  wheel_l = wheel_r = 0.0
  for k in range(frames):
    t = k / FPS
    v, yaw, roll, pitch, hip_l, knee_l, hip_r, knee_r = _mode_pose(mode, t, duration)
    if k > 0:
      x += v * math.cos(yaw) / FPS
      y += v * math.sin(yaw) / FPS
      yaw_prev = _mode_pose(mode, (k - 1) / FPS, duration)[1]
      yaw_rate = (yaw - yaw_prev) * FPS
      wheel_l += (v + yaw_rate * HALF_WIDTH) / WHEEL_RADIUS / FPS
      wheel_r += (v - yaw_rate * HALF_WIDTH) / WHEEL_RADIUS / FPS

    if mode == "slalom":
      # Prescribed lateral carve; x comes from the forward speed integral.
      y = 0.45 * math.sin(2.0 * math.pi * 0.75 * t) * _smoothstep(t / 0.45) * _smoothstep(max(0.0, duration - t) / 0.45)
    elif mode == "crossover":
      y = 0.35 * math.sin(2.0 * math.pi * 0.75 * t) * _smoothstep(t / 0.45) * _smoothstep(max(0.0, duration - t) / 0.45)

    ramp = _smoothstep(t / 0.45) * _smoothstep(max(0.0, duration - t) / 0.45)
    # Blend every skating pose from/to the natural standing pose so the
    # trajectory starts and ends cleanly on both wheels.
    hip_l = 0.42 + (hip_l - 0.42) * ramp
    knee_l = 0.84 + (knee_l - 0.84) * ramp
    hip_r = -0.42 + (hip_r + 0.42) * ramp
    knee_r = -0.84 + (knee_r + 0.84) * ramp
    q = q_stand.copy()
    q[idx["hip_L_Joint"]] = hip_l
    q[idx["hip_R_Joint"]] = hip_r
    q[idx["knee_L_Joint"]] = knee_l
    q[idx["knee_R_Joint"]] = knee_r
    if mode == "slalom":
      q[idx["abad_L_Joint"]] = 0.10 * math.sin(2.0 * math.pi * 0.75 * t) * ramp
      q[idx["abad_R_Joint"]] = -0.10 * math.sin(2.0 * math.pi * 0.75 * t) * ramp
    elif mode == "crossover":
      q[idx["abad_L_Joint"]] = 0.12 * math.sin(2.0 * math.pi * 0.75 * t) * ramp
      q[idx["abad_R_Joint"]] = -0.12 * math.sin(2.0 * math.pi * 0.75 * t) * ramp
    elif mode == "spin":
      q[idx["abad_R_Joint"]] = -0.18 * ramp
    elif mode == "arabesque":
      q[idx["abad_R_Joint"]] = -0.22 * ramp
    q[idx["wheel_L_Joint"]] = wheel_l
    q[idx["wheel_R_Joint"]] = wheel_r
    q = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q, ranges)])
    joints[k] = q

    data.qpos[:] = 0.0
    data.qpos[0:3] = [x, y, 1.0]
    data.qpos[3:7] = _quat_wxyz(roll, pitch, yaw)
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(q[i])
    mujoco.mj_forward(model, data)
    root_pos[k, 0] = x
    root_pos[k, 1] = y
    root_pos[k, 2] = 1.0 - _lowest_geom_z(model, data)
    root_quat[k] = _quat_wxyz(roll, pitch, yaw)

  out_path = motion_dir / f"{robot_id}_skate_{mode}.npz"
  _canonical_save(out_path, names, root_pos, root_quat, joints, fps=FPS)
  return _entry(
    motion_id=f"{robot_id}_skate_{mode}",
    title=title,
    title_zh=title_zh,
    summary=summary,
    summary_zh=summary_zh,
    category="skating",
    category_zh="花样滑行",
    source="MuJoCo FK procedural skating",
    tags=["wheel-legged", "skating", "figure-skating", mode, "mujoco"],
    difficulty=difficulty,
    composer={"start": "stand", "motion": "skating", "variant": mode, "end": "stand"},
    out_path=out_path,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joints,
    fps=FPS,
    phases=[
      {"start_frame": 0, "end_frame": 18, "label": "Stand", "label_zh": "直立预备"},
      {"start_frame": 19, "end_frame": frames - 19, "label": title, "label_zh": title_zh},
      {"start_frame": frames - 18, "end_frame": frames - 1, "label": "Settle", "label_zh": "收势站立"},
    ],
    schematic_frames=[0, 25, frames // 2, frames - 25, frames - 1],
  )


def build_wf_skating_motions(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
) -> list[dict[str, Any]]:
  specs = [
    ("glide", 3.0, "Skate Glide", "平滑滑行", "Smooth two-wheel acceleration and glide with a forward skating lean.", "双轮平滑加速滑行，身体前倾，保持稳定滑行姿态。", "easy"),
    ("slalom", 4.0, "Slalom Carve", "蛇形绕桩", "S-curve carving with lateral weight shift and body roll.", "左右蛇形压弯，重心侧移并配合身体侧倾。", "medium"),
    ("spin", 3.0, "Figure Spin", "原地旋转", "Two-turn one-wheel figure-skating spin with the free leg lifted.", "单轮支撑、自由腿抬起的原地两圈花样旋转。", "hard"),
    ("arabesque", 3.5, "Arabesque Glide", "燕式平衡", "Forward glide on one wheel with the other leg extended back in arabesque.", "单轮前滑，另一腿向后上方伸展的燕式平衡。", "hard"),
    ("crossover", 4.0, "Crossover Steps", "交叉压步", "Alternating crossover pushes along an S-curve with body roll.", "沿 S 形路线交替抬腿交叉压步，配合身体侧倾。", "medium"),
  ]
  return [
    _build_skating(robot_id, xml_path, motion_dir, *spec)
    for spec in specs
  ]


SKATING_SCHEMA_ENTRY = {
  "id": "skating",
  "label": "Skating",
  "label_zh": "花样滑行",
  "variants": [
    {"id": "glide", "label": "Glide", "label_zh": "平滑滑行"},
    {"id": "slalom", "label": "Slalom Carve", "label_zh": "蛇形绕桩"},
    {"id": "spin", "label": "Figure Spin", "label_zh": "原地旋转"},
    {"id": "arabesque", "label": "Arabesque Glide", "label_zh": "燕式平衡"},
    {"id": "crossover", "label": "Crossover Steps", "label_zh": "交叉压步"},
  ],
}
