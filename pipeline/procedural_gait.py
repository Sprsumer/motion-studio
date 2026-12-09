"""Procedural forward walk / run references for the point-foot TRON biped.

The PF_TRON1A has zero-area point feet and no ankles, so a closed-loop walking
controller is fragile.  These two trajectories are generated as a kinematic
gait (alternating hip sweep + swing-leg knee flex + forward root translation),
then every frame is evaluated with MuJoCo forward kinematics so the stance foot
is pinned to the floor and no collision geom penetrates it.  Velocities are
finite-differenced into the canonical 8-field SuperMimic / mjlab ``.npz``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from extra_robots import _clamp, _hinge_info, _lowest_geom_z
from motion_io import _canonical_save, _entry


def _smoothstep(u: float) -> float:
  u = max(0.0, min(1.0, u))
  return u * u * (3.0 - 2.0 * u)


def _generate(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  *,
  name: str,
  duration: float,
  freq: float,
  amp_hip: float,
  amp_knee: float,
  speed: float,
  bounce: float,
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
  q_stand = np.zeros(len(names), dtype=np.float64)
  q_stand[idx["hip_L_Joint"]] = 0.42
  q_stand[idx["knee_L_Joint"]] = 0.80
  q_stand[idx["hip_R_Joint"]] = -0.42
  q_stand[idx["knee_R_Joint"]] = -0.80
  q_stand = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q_stand, ranges)])

  fps = 50.0
  frames = int(round(duration * fps)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 1))
  joints = np.zeros((frames, len(names)), dtype=np.float64)
  x = 0.0
  for k in range(frames):
    t = k / fps
    ramp = _smoothstep(t / 0.32) * _smoothstep(max(0.0, duration - t) / 0.32)
    phase = 2.0 * math.pi * freq * t
    s = math.sin(phase)
    q = q_stand.copy()
    q[idx["hip_L_Joint"]] = 0.42 + amp_hip * ramp * s
    q[idx["hip_R_Joint"]] = -0.42 + amp_hip * ramp * s
    q[idx["knee_L_Joint"]] = 0.80 + amp_knee * ramp * max(0.0, -s)
    q[idx["knee_R_Joint"]] = -0.80 - amp_knee * ramp * max(0.0, s)
    q = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q, ranges)])
    joints[k] = q

    if k > 0:
      x += speed * ramp / fps
    root_pos[k, 0] = x

    data.qpos[:] = 0.0
    data.qpos[0:3] = [x, 0.0, 1.0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(q[i])
    mujoco.mj_forward(model, data)
    min_z = _lowest_geom_z(model, data)
    root_pos[k, 2] = 1.0 - min_z
    if bounce > 0.0:
      root_pos[k, 2] += bounce * ramp * (0.5 + 0.5 * math.sin(2.0 * phase))

  out_path = motion_dir / f"{robot_id}_{name}.npz"
  _canonical_save(out_path, names, root_pos, root_quat, joints, fps=fps)
  phases = [
    {"start_frame": 0, "end_frame": 15, "label": "Stand", "label_zh": "直立预备"},
    {
      "start_frame": 16,
      "end_frame": frames - 16,
      "label": "Forward walk" if name == "walk" else "Forward run",
      "label_zh": "前向步行" if name == "walk" else "前向奔跑",
    },
    {"start_frame": frames - 15, "end_frame": frames - 1, "label": "Settle", "label_zh": "收步站立"},
  ]
  return _entry(
    motion_id=f"{robot_id}_{name}",
    title=title,
    title_zh=title_zh,
    summary=summary,
    summary_zh=summary_zh,
    category="locomotion",
    category_zh="移动步态",
    source="MuJoCo FK procedural gait",
    tags=["pointfoot", "locomotion", name, "mujoco", "procedural"],
    difficulty=difficulty,
    composer={"start": "stand", "motion": "locomotion", "variant": name, "end": "stand"},
    out_path=out_path,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joints,
    fps=fps,
    phases=phases,
    schematic_frames=[0, 20, frames // 2, frames - 20, frames - 1],
  )


def build_pf_walk_run(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
) -> list[dict[str, Any]]:
  walk = _generate(
    robot_id, xml_path, motion_dir,
    name="walk", duration=3.0, freq=1.55, amp_hip=0.34, amp_knee=0.55, speed=0.45, bounce=0.0,
    title="Forward Walk", title_zh="前向步行",
    summary="Point-foot alternating walk: hip sweep + swing-leg knee flex, stance foot pinned by MuJoCo FK.",
    summary_zh="点足交替步行：髋部前后摆腿 + 摆动腿屈膝抬脚，支撑脚由 MuJoCo FK 贴地约束。",
    difficulty="easy",
  )
  run = _generate(
    robot_id, xml_path, motion_dir,
    name="run", duration=2.2, freq=2.55, amp_hip=0.55, amp_knee=0.95, speed=1.15, bounce=0.035,
    title="Forward Run", title_zh="前向奔跑",
    summary="Fast point-foot run with larger stride, airborne bounce and MuJoCo FK floor clearance.",
    summary_zh="点足快速奔跑：更大的步幅、腾空起伏，并由 MuJoCo FK 保证足端离地/不穿地。",
    difficulty="medium",
  )
  return [walk, run]


def _posture_sequence(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  *,
  name: str,
  duration: float,
  depth_profile: list[tuple[float, float]],
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  composer: dict[str, str],
  phases: list[dict[str, Any]],
) -> dict[str, Any]:
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  names, qadrs, _vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  fps = 50.0
  frames = int(round(duration * fps)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 1))
  joints = np.zeros((frames, len(names)), dtype=np.float64)
  for k in range(frames):
    t = k / fps
    # smooth interpolation between profile knots
    knots = [(0.0, 0.0)] + depth_profile
    for i in range(1, len(knots)):
      t0, d0 = knots[i - 1]
      t1, d1 = knots[i]
      if t0 <= t <= t1:
        u = (t - t0) / max(1e-6, t1 - t0)
        u = u * u * (3.0 - 2.0 * u)
        depth = d0 + (d1 - d0) * u
        break
    q = np.zeros(len(names), dtype=np.float64)
    q[idx["hip_L_Joint"]] = 0.42 + 0.45 * depth
    q[idx["knee_L_Joint"]] = 0.80 + 0.85 * depth
    q[idx["hip_R_Joint"]] = -0.42 - 0.45 * depth
    q[idx["knee_R_Joint"]] = -0.80 - 0.85 * depth
    q = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q, ranges)])
    joints[k] = q

    data.qpos[:] = 0.0
    data.qpos[0:3] = [0.0, 0.0, 1.0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(q[i])
    mujoco.mj_forward(model, data)
    root_pos[k, 2] = 1.0 - _lowest_geom_z(model, data)

  out_path = motion_dir / f"{robot_id}_{name}.npz"
  _canonical_save(out_path, names, root_pos, root_quat, joints, fps=fps)
  return _entry(
    motion_id=f"{robot_id}_{name}",
    title=title,
    title_zh=title_zh,
    summary=summary,
    summary_zh=summary_zh,
    category=category,
    category_zh=category_zh,
    source="MuJoCo FK procedural posture",
    tags=["pointfoot", name, "mujoco", "procedural"],
    difficulty="easy",
    composer=composer,
    out_path=out_path,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joints,
    fps=fps,
    phases=phases,
    schematic_frames=[0, frames // 4, frames // 2, (3 * frames) // 4, frames - 1],
  )


def build_pf_postures(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
) -> list[dict[str, Any]]:
  squat = _posture_sequence(
    robot_id, xml_path, motion_dir,
    name="squat_cycle", duration=2.6,
    depth_profile=[(0.35, 0.0), (0.95, 0.95), (1.35, 0.95), (1.95, 0.0), (2.6, 0.0)],
    title="Balanced Squat Cycle", title_zh="平衡深蹲起立",
    summary="Point-foot squat: smooth hip/knee lowering, hold, then rise with feet pinned by MuJoCo FK.",
    summary_zh="点足深蹲：髋膝平滑下压、停顿、起身，足端由 MuJoCo FK 贴地约束。",
    category="balance", category_zh="平衡控制",
    composer={"start": "stand", "motion": "squat", "variant": "cycle", "end": "stand"},
    phases=[
      {"start_frame": 0, "end_frame": 17, "label": "Stand", "label_zh": "直立预备"},
      {"start_frame": 18, "end_frame": 67, "label": "Squat down", "label_zh": "深蹲下压"},
      {"start_frame": 68, "end_frame": 97, "label": "Bottom hold", "label_zh": "蹲底保持"},
      {"start_frame": 98, "end_frame": 129, "label": "Rise", "label_zh": "起身回正"},
    ],
  )
  crouch = _posture_sequence(
    robot_id, xml_path, motion_dir,
    name="stand_to_crouch", duration=2.0,
    depth_profile=[(0.30, 0.0), (1.20, 0.95), (2.0, 0.95)],
    title="Stand to Low Crouch", title_zh="站立转低姿",
    summary="Point-foot lower from upright stance to a compact crouch, feet pinned by MuJoCo FK.",
    summary_zh="点足从直立站姿平滑下压到低姿蹲伏，足端由 MuJoCo FK 贴地约束。",
    category="transition", category_zh="姿态过渡",
    composer={"start": "stand", "motion": "transition", "variant": "to_crouch", "end": "crouch"},
    phases=[
      {"start_frame": 0, "end_frame": 14, "label": "Stand", "label_zh": "直立站姿"},
      {"start_frame": 15, "end_frame": 59, "label": "Lowering", "label_zh": "重心下压"},
      {"start_frame": 60, "end_frame": 100, "label": "Low crouch", "label_zh": "低姿保持"},
    ],
  )
  return [squat, crouch]


# ---------------------------------------------------------------------------
# Generic TRON biped locomotion (forward / backward / turning / spinning)
# ---------------------------------------------------------------------------

_BIPED_CONFIG: dict[str, dict[str, Any]] = {
  "pf1": {
    "kind": "stepping", "hip": ("hip_L_Joint", "hip_R_Joint"),
    "knee": ("knee_L_Joint", "knee_R_Joint"), "ankle": None, "wheel": None,
    "stand_hip": 0.42, "stand_knee": 0.80, "hip_style": "mirror",
  },
  "sf1": {
    "kind": "stepping", "hip": ("hip_L_Joint", "hip_R_Joint"),
    "knee": ("knee_L_Joint", "knee_R_Joint"), "ankle": ("ankle_L_Joint", "ankle_R_Joint"),
    "wheel": None, "stand_hip": 0.38, "stand_knee": 0.76, "stand_ankle": -0.38,
    "hip_style": "mirror",
  },
  "wf1": {
    "kind": "wheeled", "hip": ("hip_L_Joint", "hip_R_Joint"),
    "knee": ("knee_L_Joint", "knee_R_Joint"), "ankle": None,
    "wheel": ("wheel_L_Joint", "wheel_R_Joint"),
    "stand_hip": 0.42, "stand_knee": 0.84, "hip_style": "mirror",
  },
  "wf2": {
    "kind": "wheeled", "hip": ("proximal_pitch_L_Joint", "proximal_pitch_R_Joint"),
    "knee": ("knee_L_Joint", "knee_R_Joint"), "ankle": None,
    "wheel": ("wheel_L_Joint", "wheel_R_Joint"),
    "stand_hip": 0.36, "stand_knee": -0.72, "hip_style": "same",
  },
  "sf2": {
    "kind": "stepping", "hip": ("proximal_pitch_L_Joint", "proximal_pitch_R_Joint"),
    "knee": ("knee_L_Joint", "knee_R_Joint"),
    "ankle": ("ankle_pitch_L_Joint", "ankle_pitch_R_Joint"),
    "wheel": None, "stand_hip": 0.36, "stand_knee": -0.72, "stand_ankle": 0.36,
    "hip_style": "same",
  },
}

_GAIT_MODES: dict[str, dict[str, Any]] = {
  "march": dict(speed=0.0, freq=1.55, amp=0.22, knee=0.50, yaw=0.0, duration=2.4, title="Step In Place", title_zh="原地踏步", difficulty="easy"),
  "walk": dict(speed=0.45, freq=1.55, amp=0.34, knee=0.55, yaw=0.0, duration=3.0, title="Forward Walk", title_zh="前向步行", difficulty="easy"),
  "run": dict(speed=1.15, freq=2.55, amp=0.55, knee=0.95, yaw=0.0, duration=2.2, bounce=0.035, title="Forward Run", title_zh="前向奔跑", difficulty="medium"),
  "backward": dict(speed=-0.35, freq=1.45, amp=0.30, knee=0.50, yaw=0.0, duration=3.0, title="Backward Walk", title_zh="后退步行", difficulty="easy"),
  "turn_left": dict(speed=0.30, freq=1.45, amp=0.30, knee=0.50, yaw=0.55, duration=3.0, title="Turn Left", title_zh="左转弯", difficulty="medium"),
  "turn_right": dict(speed=0.30, freq=1.45, amp=0.30, knee=0.50, yaw=-0.55, duration=3.0, title="Turn Right", title_zh="右转弯", difficulty="medium"),
  "spin_left": dict(speed=0.0, freq=1.35, amp=0.12, knee=0.55, yaw=0.85, duration=2.6, title="Spin Left In Place", title_zh="原地左转", difficulty="medium"),
  "spin_right": dict(speed=0.0, freq=1.35, amp=0.12, knee=0.55, yaw=-0.85, duration=2.6, title="Spin Right In Place", title_zh="原地右转", difficulty="medium"),
}


def _gait_joint_pose(
  cfg: dict[str, Any], idx: dict[str, int], s: float, amp: float, knee_amp: float
) -> tuple[float, float, float, float, float, float]:
  """Return (hipL, hipR, kneeL, kneeR, ankleL, ankleR) for phase value s."""
  sh = float(cfg["stand_hip"])
  sk = float(cfg["stand_knee"])
  if cfg["hip_style"] == "mirror":
    hip_l = sh + amp * s
    hip_r = -sh + amp * s
    knee_l = sk + knee_amp * max(0.0, -s)
    knee_r = -sk - knee_amp * max(0.0, s)
    if cfg.get("ankle") is not None:
      ankle_l = float(cfg["stand_ankle"]) - knee_amp * max(0.0, -s) + amp * s
      ankle_r = float(cfg["stand_ankle"]) - knee_amp * max(0.0, s) + amp * s
    else:
      ankle_l = ankle_r = 0.0
  else:
    hip_l = sh - amp * s
    hip_r = sh + amp * s
    knee_l = sk - knee_amp * max(0.0, s)
    knee_r = sk - knee_amp * max(0.0, -s)
    if cfg.get("ankle") is not None:
      ankle_l = hip_l
      ankle_r = hip_r
    else:
      ankle_l = ankle_r = 0.0
  return hip_l, hip_r, knee_l, knee_r, ankle_l, ankle_r


def _biped_locomotion_motion(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  variant: str,
  mode: str,
) -> dict[str, Any]:
  cfg = _BIPED_CONFIG[variant]
  spec = _GAIT_MODES[mode]
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  names, qadrs, _vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  fps = 50.0
  duration = float(spec["duration"])
  frames = int(round(duration * fps)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.zeros((frames, 4), dtype=np.float64)
  joints = np.zeros((frames, len(names)), dtype=np.float64)
  q_stand = np.zeros(len(names), dtype=np.float64)
  q_stand[idx[cfg["hip"][0]]] = cfg["stand_hip"]
  q_stand[idx[cfg["hip"][1]]] = -cfg["stand_hip"] if cfg["hip_style"] == "mirror" else cfg["stand_hip"]
  q_stand[idx[cfg["knee"][0]]] = cfg["stand_knee"]
  q_stand[idx[cfg["knee"][1]]] = -cfg["stand_knee"] if cfg["hip_style"] == "mirror" else cfg["stand_knee"]
  if cfg.get("ankle") is not None:
    q_stand[idx[cfg["ankle"][0]]] = cfg["stand_ankle"]
    q_stand[idx[cfg["ankle"][1]]] = cfg["stand_ankle"]
  q_stand = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q_stand, ranges)])

  yaw = 0.0
  x = y = 0.0
  wheel_l = wheel_r = 0.0
  wheel_radius = 0.08 if variant == "wf1" else 0.10
  half_width = 0.16
  speed = float(spec["speed"])
  if cfg["kind"] == "wheeled" and mode == "run":
    # Wheel-legged robots accelerate smoothly instead of hopping.
    speed = 2.2
  yaw_rate = float(spec["yaw"])
  for k in range(frames):
    t = k / fps
    ramp = _smoothstep(t / 0.32) * _smoothstep(max(0.0, duration - t) / 0.32)
    dt = 1.0 / fps
    if k > 0:
      yaw += yaw_rate * ramp * dt
      v = speed * ramp
      x += v * math.cos(yaw) * dt
      y += v * math.sin(yaw) * dt
      if cfg["kind"] == "wheeled":
        vl = v + yaw_rate * ramp * half_width
        vr = v - yaw_rate * ramp * half_width
        wheel_l += vl / wheel_radius * dt
        wheel_r += vr / wheel_radius * dt
    root_pos[k, 0] = x
    root_pos[k, 1] = y
    root_quat[k] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    q = q_stand.copy()
    if cfg["kind"] == "stepping":
      phase = 2.0 * math.pi * float(spec["freq"]) * t
      direction = 1.0 if speed >= 0.0 else -1.0
      s = direction * math.sin(phase)
      hip_l, hip_r, knee_l, knee_r, ankle_l, ankle_r = _gait_joint_pose(
        cfg, idx, s, float(spec["amp"]) * ramp, float(spec["knee"]) * ramp
      )
      q[idx[cfg["hip"][0]]] = hip_l
      q[idx[cfg["hip"][1]]] = hip_r
      q[idx[cfg["knee"][0]]] = knee_l
      q[idx[cfg["knee"][1]]] = knee_r
      if cfg.get("ankle") is not None:
        q[idx[cfg["ankle"][0]]] = ankle_l
        q[idx[cfg["ankle"][1]]] = ankle_r
    else:
      if cfg.get("wheel") is not None:
        q[idx[cfg["wheel"][0]]] = wheel_l
        q[idx[cfg["wheel"][1]]] = wheel_r
    q = np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q, ranges)])
    joints[k] = q

    data.qpos[:] = 0.0
    data.qpos[0:3] = [x, y, 1.0]
    data.qpos[3:7] = root_quat[k]
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(q[i])
    mujoco.mj_forward(model, data)
    root_pos[k, 2] = 1.0 - _lowest_geom_z(model, data)
    if spec.get("bounce") and cfg["kind"] != "wheeled":
      phase = 2.0 * math.pi * float(spec["freq"]) * t
      root_pos[k, 2] += float(spec["bounce"]) * ramp * (0.5 + 0.5 * math.sin(2.0 * phase))

  out_path = motion_dir / f"{robot_id}_{mode}.npz"
  _canonical_save(out_path, names, root_pos, root_quat, joints, fps=fps)
  if cfg["kind"] == "wheeled" and mode == "run":
    summary = "Wheeled acceleration run: continuous wheel drive and forward lean, no vertical bounce."
    summary_zh = "轮式加速奔跑：双轮持续驱动、身体前倾加速，垂直方向稳定无上下弹跳。"
  else:
    summary = f"Procedural {'wheeled' if cfg['kind'] == 'wheeled' else 'stepping'} {mode.replace('_', ' ')} with MuJoCo FK floor contact."
    summary_zh = f"程序化{'轮式' if cfg['kind'] == 'wheeled' else '步态'}{spec['title_zh']}，MuJoCo FK 足端/轮端贴地约束。"
  return _entry(
    motion_id=f"{robot_id}_{mode}",
    title=str(spec["title"]),
    title_zh=str(spec["title_zh"]),
    summary=summary,
    summary_zh=summary_zh,
    category="locomotion",
    category_zh="移动步态",
    source="MuJoCo FK procedural gait",
    tags=["biped", "locomotion", mode, "mujoco", "procedural"],
    difficulty=str(spec["difficulty"]),
    composer={"start": "stand", "motion": "locomotion", "variant": mode, "end": "stand"},
    out_path=out_path,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joints,
    fps=fps,
    phases=[
      {"start_frame": 0, "end_frame": 15, "label": "Stand", "label_zh": "直立预备"},
      {"start_frame": 16, "end_frame": frames - 16, "label": spec["title"], "label_zh": spec["title_zh"]},
      {"start_frame": frames - 15, "end_frame": frames - 1, "label": "Settle", "label_zh": "收步站立"},
    ],
    schematic_frames=[0, 20, frames // 2, frames - 20, frames - 1],
  )


def build_biped_locomotion(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  variant: str,
  *,
  include_spins: bool = True,
) -> list[dict[str, Any]]:
  modes = ["walk", "run", "backward", "turn_left", "turn_right"]
  if include_spins:
    modes.extend(("spin_left", "spin_right"))
  if variant in ("pf1", "sf1", "sf2"):
    modes.insert(0, "march")
  return [
    _biped_locomotion_motion(robot_id, xml_path, motion_dir, variant, mode)
    for mode in modes
  ]


BIPED_LOCOMOTION_SCHEMA = {
  "id": "locomotion",
  "label": "Locomotion",
  "label_zh": "移动步态",
  "variants": [
    {"id": "march", "label": "Step In Place", "label_zh": "原地踏步"},
    {"id": "walk", "label": "Forward Walk", "label_zh": "前向步行"},
    {"id": "run", "label": "Forward Run", "label_zh": "前向奔跑"},
    {"id": "backward", "label": "Backward Walk", "label_zh": "后退步行"},
    {"id": "turn_left", "label": "Turn Left", "label_zh": "左转弯"},
    {"id": "turn_right", "label": "Turn Right", "label_zh": "右转弯"},
    {"id": "spin_left", "label": "Spin Left In Place", "label_zh": "原地左转"},
    {"id": "spin_right", "label": "Spin Right In Place", "label_zh": "原地右转"},
    {"id": "sprint", "label": "Sprint", "label_zh": "冲刺"},
    {"id": "sidestep", "label": "Sidestep", "label_zh": "侧移步"},
    {"id": "grapevine", "label": "Grapevine", "label_zh": "葡萄藤步"},
    {"id": "heel_toe_walk", "label": "Heel-toe Walk", "label_zh": "脚跟-脚尖步行"},
    {"id": "pivot_left", "label": "Pivot Left", "label_zh": "左 pivot"},
    {"id": "pivot_right", "label": "Pivot Right", "label_zh": "右 pivot"},
    {"id": "ramp", "label": "Ramp Walk", "label_zh": "斜坡行走"},
  ],
}
