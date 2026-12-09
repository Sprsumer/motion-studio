"""Contact-corrected skill references for the TRON 1 PF/SF bipeds.

The point-foot PF has no ankle; the sole-foot SF has a flat foot.  These clips
are keyframe-based kinematic references with MuJoCo FK foot pinning, not
closed-loop actuator rollouts.  Jumps and squats remain in the physics
recorder; this module covers kicks, stances, ballet/dance poses, and balance
holds where a support foot can be pinned cleanly.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from extra_robots import _clamp, _hinge_info, _lowest_geom_z
from motion_io import _canonical_save, _entry

FPS = 50.0
SKILL_SOURCE = "MuJoCo FK contact skills"
SKILL_SCHEMA_ENTRY = {
  "id": "skills",
  "label": "Skills & poses",
  "label_zh": "技巧与造型",
  "variants": [
    {"id": "pistol_squat", "label": "Pistol squat", "label_zh": "手枪蹲"},
    {"id": "front_kick", "label": "Front kick", "label_zh": "正踢"},
    {"id": "side_kick", "label": "Side kick", "label_zh": "侧踢"},
    {"id": "roundhouse_kick", "label": "Roundhouse kick", "label_zh": "回旋踢"},
    {"id": "soccer_kick", "label": "Soccer kick", "label_zh": "足球踢"},
    {"id": "arabesque", "label": "Arabesque", "label_zh": "燕式平衡"},
    {"id": "horse_stance", "label": "Horse stance", "label_zh": "马步"},
    {"id": "lunge", "label": "Lunge", "label_zh": "弓步"},
    {"id": "split_squat", "label": "Split squat", "label_zh": "分腿蹲"},
    {"id": "pirouette", "label": "Pirouette", "label_zh": "芭蕾旋转"},
    {"id": "waltz_box", "label": "Waltz box step", "label_zh": "华尔兹方步"},
    {"id": "tango_step", "label": "Tango step", "label_zh": "探戈步"},
    {"id": "calf_raise", "label": "Calf raise", "label_zh": "提踵"},
    {"id": "single_leg_stand", "label": "Single-leg stand", "label_zh": "单腿站立"},
  ],
}


class _Rig:
  def __init__(self, xml_path: Path, variant: str):
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    self.names, self.qadrs, _, self.ranges = _hinge_info(self.model)
    self.idx = {n: i for i, n in enumerate(self.names)}
    self.variant = variant
    self.stand_hip = 0.42 if variant == "pf1" else 0.38
    self.stand_knee = 0.80 if variant == "pf1" else 0.76
    self.stand_ankle = -0.38 if variant == "sf1" else None
    self.foot_bodies = {}
    for side in "LR":
      for geom_name in (f"foot_{side}_collision", f"ankle_{side}_collision"):
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid >= 0:
          self.foot_bodies[side] = int(self.model.geom_bodyid[gid])
          break
      if side not in self.foot_bodies:
        for b in range(1, self.model.nbody):
          name = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
          if f"foot_{side.lower()}" in name or f"ankle_{side.lower()}" in name:
            self.foot_bodies[side] = b
            break
    if len(self.foot_bodies) != 2:
      raise RuntimeError(f"{variant}: could not find both foot bodies")

  def q_stand(self) -> np.ndarray:
    q = np.zeros(len(self.names))
    q[self.idx["hip_L_Joint"]] = self.stand_hip
    q[self.idx["knee_L_Joint"]] = self.stand_knee
    q[self.idx["hip_R_Joint"]] = -self.stand_hip
    q[self.idx["knee_R_Joint"]] = -self.stand_knee
    if self.stand_ankle is not None:
      q[self.idx["ankle_L_Joint"]] = self.stand_ankle
      q[self.idx["ankle_R_Joint"]] = self.stand_ankle
    return self.clamp(q)

  def clamp(self, q: np.ndarray) -> np.ndarray:
    return np.array([_clamp(float(v), lo, hi) for v, (lo, hi) in zip(q, self.ranges)])

  def leg(
    self, q: np.ndarray, side: str, *, hip: float, knee: float, ankle: float | None = None,
    abad: float | None = None,
  ) -> None:
    q[self.idx[f"hip_{side}_Joint"]] = hip
    q[self.idx[f"knee_{side}_Joint"]] = knee
    if abad is not None:
      q[self.idx[f"abad_{side}_Joint"]] = abad
    if self.variant == "sf1":
      q[self.idx[f"ankle_{side}_Joint"]] = -(knee - hip) if ankle is None else ankle

  def pose(self, *, left=None, right=None, abad_l=None, abad_r=None, base=None) -> np.ndarray:
    q = self.q_stand() if base is None else base.copy()
    if left is not None:
      self.leg(q, "L", hip=left[0], knee=left[1], ankle=left[2] if len(left) > 2 else None, abad=abad_l)
    if right is not None:
      self.leg(q, "R", hip=right[0], knee=right[1], ankle=right[2] if len(right) > 2 else None, abad=abad_r)
    return self.clamp(q)

  def frame(self, q: np.ndarray, xy: tuple[float, float], yaw: float, roll: float, pitch: float):
    quat = R.from_euler("xyz", [roll, pitch, yaw]).as_quat()[[3, 0, 1, 2]]
    self.data.qpos[:] = 0.0
    self.data.qpos[0] = xy[0]
    self.data.qpos[1] = xy[1]
    self.data.qpos[2] = 1.0
    self.data.qpos[3:7] = quat
    for i, qadr in enumerate(self.qadrs):
      self.data.qpos[qadr] = float(q[i])
    mujoco.mj_forward(self.model, self.data)
    z = 1.0 - _lowest_geom_z(self.model, self.data)
    return z, quat

  def foot_xy(self, q: np.ndarray, yaw: float, roll: float, pitch: float, side: str) -> np.ndarray:
    self.frame(q, (0.0, 0.0), yaw, roll, pitch)
    return np.array(self.data.xpos[self.foot_bodies[side]][:2], dtype=np.float64)


def _lerp(a, b, u):
  return a + (b - a) * u


def _smoothstep(u: float) -> float:
  u = max(0.0, min(1.0, u))
  return u * u * (3.0 - 2.0 * u)


def _key(t: float, q: np.ndarray, xy=(0.0, 0.0), yaw=0.0, roll=0.0, pitch=0.0):
  return {"t": t, "q": q, "xy": np.array(xy, dtype=np.float64), "yaw": yaw, "roll": roll, "pitch": pitch}


def _build(
  rig: _Rig, motion_dir: Path, robot_id: str, *, motion_id: str, title: str, title_zh: str,
  summary: str, summary_zh: str, variant: str, keys: list[dict[str, Any]],
  support: str | None = None, duration: float | None = None, difficulty: str = "medium",
  tags: list[str] | None = None,
) -> dict[str, Any]:
  keys = sorted(keys, key=lambda k: k["t"])
  duration = float(keys[-1]["t"] if duration is None else duration)
  frames = int(round(duration * FPS)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.zeros((frames, 4), dtype=np.float64)
  joints = np.zeros((frames, len(rig.names)), dtype=np.float64)

  # Anchor the support foot at its first-frame world position.
  anchor = None
  if support is not None:
    k0 = keys[0]
    f0 = rig.foot_xy(k0["q"], k0["yaw"], k0["roll"], k0["pitch"], support)
    anchor = k0["xy"] + f0

  for k in range(frames):
    t = k / FPS
    i = 0
    while i + 1 < len(keys) and t > keys[i + 1]["t"]:
      i += 1
    a, b = keys[i], keys[min(i + 1, len(keys) - 1)]
    u = 0.0 if b["t"] <= a["t"] else _smoothstep((t - a["t"]) / (b["t"] - a["t"]))
    q = _lerp(a["q"], b["q"], u)
    xy = _lerp(a["xy"], b["xy"], u)
    yaw = _lerp(a["yaw"], b["yaw"], u)
    roll = _lerp(a["roll"], b["roll"], u)
    pitch = _lerp(a["pitch"], b["pitch"], u)
    if support is not None:
      fxy = rig.foot_xy(q, yaw, roll, pitch, support)
      xy = anchor - fxy
    z, quat = rig.frame(q, (float(xy[0]), float(xy[1])), yaw, roll, pitch)
    joints[k] = q
    root_pos[k] = (xy[0], xy[1], z)
    root_quat[k] = quat

  out_path = motion_dir / f"{motion_id}.npz"
  for k in range(1, len(root_quat)):
    if float(np.dot(root_quat[k], root_quat[k - 1])) < 0.0:
      root_quat[k] *= -1.0
  _canonical_save(out_path, rig.names, root_pos, root_quat, joints, fps=FPS)
  return _entry(
    motion_id=motion_id, title=title, title_zh=title_zh,
    summary=summary, summary_zh=summary_zh,
    category="skills", category_zh="技巧与造型", source=SKILL_SOURCE,
    tags=["biped", "skill", *([] if tags is None else tags), "mujoco"],
    difficulty=difficulty,
    composer={"start": "stand", "motion": "skills", "variant": variant, "end": "stand"},
    out_path=out_path, root_pos=root_pos, root_quat=root_quat, joint_pos=joints, fps=FPS,
    phases=[
      {"start_frame": 0, "end_frame": max(8, frames // 5), "label": "Prepare", "label_zh": "准备"},
      {"start_frame": max(8, frames // 5) + 1, "end_frame": frames - max(8, frames // 5) - 2, "label": title, "label_zh": title_zh},
      {"start_frame": frames - max(8, frames // 5) - 1, "end_frame": frames - 1, "label": "Recover", "label_zh": "收势"},
    ],
    schematic_frames=[0, frames // 4, frames // 2, 3 * frames // 4, frames - 1],
  )


def _kick(
  rig: _Rig, motion_dir: Path, robot_id: str, *, variant: str, side: str,
  title: str, title_zh: str, support: str, chamber, extend, yaw=0.0, roll=0.0, pitch=0.0,
) -> dict[str, Any]:
  q0 = rig.q_stand()
  qc = rig.pose(left=chamber if side == "L" else None, right=chamber if side == "R" else None)
  qe = rig.pose(left=extend if side == "L" else None, right=extend if side == "R" else None)
  # Keep the support leg in the natural stance for both key poses.
  keys = [
    _key(0.0, q0), _key(0.25, q0),
    _key(0.55, qc, yaw=yaw, roll=roll, pitch=pitch),
    _key(0.85, qe, yaw=yaw, roll=roll, pitch=pitch),
    _key(1.15, qc, yaw=yaw, roll=roll, pitch=pitch),
    _key(1.45, q0), _key(1.65, q0),
  ]
  return _build(
    rig, motion_dir, robot_id,
    motion_id=f"{robot_id}_{variant}", title=title, title_zh=title_zh,
    summary=f"{title} with a planted support foot and FK floor contact.",
    summary_zh=f"{title_zh}，支撑脚由 MuJoCo FK 固定贴地。",
    variant=variant, keys=keys, support=support, difficulty="medium",
    tags=["kick", variant],
  )


def build_biped_skills(robot_id: str, xml_path: Path, motion_dir: Path, variant: str) -> list[dict[str, Any]]:
  rig = _Rig(xml_path, variant)
  q0 = rig.q_stand()
  out: list[dict[str, Any]] = []

  # Balance / strength poses.
  pistol_support = rig.pose(left=(-0.30, 0.55, 0.85), right=(1.00, 1.35, -0.35))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_pistol_squat",
    title="Pistol Squat", title_zh="手枪蹲",
    summary="Single-leg deep squat with the free leg extended forward, support foot pinned.",
    summary_zh="单腿深蹲，自由腿前伸，支撑脚由 FK 固定。",
    variant="pistol_squat",
    keys=[_key(0.0, q0), _key(0.35, q0), _key(0.95, pistol_support, roll=-0.10),
          _key(1.55, pistol_support, roll=-0.10), _key(2.15, q0), _key(2.35, q0)],
    support="R", tags=["balance", "squat"],
  ))

  horse = rig.pose(left=(0.72, 1.20), right=(-0.72, -1.20), abad_l=0.48, abad_r=-0.48)
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_horse_stance",
    title="Horse Stance", title_zh="马步",
    summary="Wide horse stance with both feet planted and knees bent.",
    summary_zh="双腿外展、双足贴地的马步下沉。",
    variant="horse_stance",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, horse), _key(1.7, horse), _key(2.2, q0), _key(2.4, q0)],
    tags=["stance", "strength"],
  ))

  lunge = rig.pose(left=(0.85, 1.10, -0.25), right=(-0.55, -0.35, 0.90))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_lunge",
    title="Lunge", title_zh="弓步",
    summary="Forward lunge with a bent front leg and extended rear leg, both feet grounded.",
    summary_zh="前腿屈膝、后腿伸展的双足弓步。",
    variant="lunge",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, lunge, pitch=0.08), _key(1.7, lunge, pitch=0.08), _key(2.3, q0), _key(2.5, q0)],
    tags=["stance", "lunge"],
  ))

  split = rig.pose(left=(0.70, 1.00, -0.30), right=(-0.50, -0.80, 1.20))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_split_squat",
    title="Split Squat", title_zh="分腿蹲",
    summary="Split squat with the front knee bent and the rear knee lowered.",
    summary_zh="前腿屈膝、后腿下沉的分腿蹲。",
    variant="split_squat",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, split, pitch=0.06), _key(1.7, split, pitch=0.06), _key(2.3, q0), _key(2.5, q0)],
    tags=["stance", "squat"],
  ))

  arabesque = rig.pose(left=(-0.95, -0.20, 0.80), right=(0.38, 0.76, -0.38))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_arabesque",
    title="Arabesque", title_zh="燕式平衡",
    summary="Single-leg arabesque with the free leg extended behind and the torso pitched forward.",
    summary_zh="单腿支撑、自由腿后伸、身体前倾的燕式平衡。",
    variant="arabesque",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, arabesque, pitch=0.22),
          _key(1.8, arabesque, pitch=0.22), _key(2.4, q0), _key(2.6, q0)],
    support="R", tags=["balance", "arabesque"],
  ))

  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_single_leg_stand",
    title="Single-Leg Stand", title_zh="单腿站立",
    summary="Lift one leg into a compact single-leg stand, hold, then return to both feet.",
    summary_zh="抬起一侧腿形成单腿站立，保持后回到双足。",
    variant="single_leg_stand",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, rig.pose(left=(0.65, 1.05, -0.40), right=(0.38, 0.76, -0.38)), roll=-0.06),
          _key(1.8, rig.pose(left=(0.65, 1.05, -0.40), right=(0.38, 0.76, -0.38)), roll=-0.06),
          _key(2.4, q0), _key(2.6, q0)],
    support="R", tags=["balance"],
  ))

  # Kicks.
  out.append(_kick(rig, motion_dir, robot_id, variant="front_kick", side="L",
                   title="Front Kick", title_zh="正踢", support="R",
                   chamber=(1.10, 1.20, -0.10), extend=(1.25, 0.10, -1.10), pitch=-0.08))
  out.append(_kick(rig, motion_dir, robot_id, variant="side_kick", side="L",
                   title="Side Kick", title_zh="侧踢", support="R",
                   chamber=(0.55, 1.15, -0.20), extend=(0.55, 0.10, -0.45), roll=-0.10))
  out.append(_kick(rig, motion_dir, robot_id, variant="roundhouse_kick", side="L",
                   title="Roundhouse Kick", title_zh="回旋踢", support="R",
                   chamber=(0.80, 1.20, -0.20), extend=(1.00, 0.35, -0.65), yaw=0.15, roll=-0.08))
  out.append(_kick(rig, motion_dir, robot_id, variant="soccer_kick", side="L",
                   title="Soccer Kick", title_zh="足球踢", support="R",
                   chamber=(-0.55, -0.80, 1.10), extend=(1.10, 0.10, -0.90), pitch=0.06))

  # Pirouette: support foot pinned, free leg in passé, 360° yaw.
  passe = rig.pose(left=(0.80, 1.20, -0.40), right=(0.38, 0.76, -0.38))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_pirouette",
    title="Pirouette", title_zh="芭蕾旋转",
    summary="Single-leg pirouette with the free leg in passé and the support foot pinned.",
    summary_zh="单腿支撑、自由腿 passé、支撑脚固定的芭蕾旋转。",
    variant="pirouette",
    keys=[_key(0.0, q0), _key(0.35, q0), _key(0.8, passe, yaw=0.0, roll=-0.06),
          _key(2.0, passe, yaw=2.0 * math.pi, roll=-0.06),
          _key(2.4, q0, yaw=2.0 * math.pi), _key(2.6, q0, yaw=2.0 * math.pi)],
    support="R", tags=["spin", "ballet"], difficulty="hard",
  ))

  # Waltz box step: four small steps with a 90° turn.
  step_l = rig.pose(left=(0.65, 0.95, -0.30), right=(0.38, 0.76, -0.38))
  step_r = rig.pose(left=(0.38, 0.76, -0.38), right=(-0.65, -0.95, 0.30))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_waltz_box",
    title="Waltz Box Step", title_zh="华尔兹方步",
    summary="Four-step waltz box with alternating foot lifts and a quarter turn.",
    summary_zh="四步华尔兹方步，交替抬脚并完成 90° 转向。",
    variant="waltz_box",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(0.9, step_l, yaw=0.35),
          _key(1.4, q0, yaw=0.7), _key(1.9, step_r, yaw=1.05),
          _key(2.4, q0, yaw=math.pi / 2), _key(2.6, q0, yaw=math.pi / 2)],
    tags=["dance", "waltz"],
  ))

  # Tango step: a crossing step with a 180° turn.
  cross = rig.pose(left=(-0.45, -0.60, 0.85), right=(0.55, 0.95, -0.40))
  out.append(_build(
    rig, motion_dir, robot_id, motion_id=f"{robot_id}_tango_step",
    title="Tango Step", title_zh="探戈步",
    summary="Crossing tango step with a half turn and a held finish.",
    summary_zh="交叉探戈步，配合半圈转向与收势。",
    variant="tango_step",
    keys=[_key(0.0, q0), _key(0.4, q0), _key(0.9, cross, yaw=0.5),
          _key(1.4, cross, yaw=1.1), _key(2.0, q0, yaw=math.pi),
          _key(2.5, q0, yaw=math.pi)],
    tags=["dance", "tango"],
  ))

  # SF-only calf raise; PF gets a toe-stand variant via leg extension.
  if variant == "sf1":
    raise_pose = rig.pose(left=(0.38, 0.76, 0.28), right=(-0.38, -0.76, 0.28))
    out.append(_build(
      rig, motion_dir, robot_id, motion_id=f"{robot_id}_calf_raise",
      title="Calf Raise", title_zh="提踵",
      summary="Rise onto the toes, hold, then lower the heels with both feet planted.",
      summary_zh="双足提踵上升，保持后缓慢落下。",
      variant="calf_raise",
      keys=[_key(0.0, q0), _key(0.4, q0), _key(1.0, raise_pose), _key(1.7, raise_pose), _key(2.3, q0), _key(2.5, q0)],
      tags=["balance", "calf"],
    ))
  return out


def _gait(
  rig: _Rig, motion_dir: Path, robot_id: str, *, variant: str, title: str, title_zh: str,
  summary: str, summary_zh: str, duration: float, speed_x: float = 0.0, speed_y: float = 0.0,
  yaw_rate: float = 0.0, freq: float = 1.6, amp: float = 0.35, knee: float = 0.55,
  ankle_amp: float = 0.0, pitch: float = 0.0, bounce: float = 0.0, lateral: bool = False,
) -> dict[str, Any]:
  q_stand = rig.q_stand()
  frames = int(round(duration * FPS)) + 1
  root_pos = np.zeros((frames, 3), dtype=np.float64)
  root_quat = np.zeros((frames, 4), dtype=np.float64)
  joints = np.zeros((frames, len(rig.names)), dtype=np.float64)
  x = y = yaw = 0.0
  for k in range(frames):
    t = k / FPS
    ramp = _smoothstep(t / 0.35) * _smoothstep(max(0.0, duration - t) / 0.35)
    dt = 1.0 / FPS
    if k > 0:
      x += speed_x * ramp * dt
      y += speed_y * ramp * dt
      yaw += yaw_rate * ramp * dt
    phase = 2.0 * math.pi * freq * t
    s = math.sin(phase)
    q = q_stand.copy()
    if lateral:
      q[rig.idx["abad_L_Joint"]] += amp * s * ramp
      q[rig.idx["abad_R_Joint"]] += amp * s * ramp
      q[rig.idx["hip_L_Joint"]] += 0.18 * max(0.0, s) * ramp
      q[rig.idx["knee_L_Joint"]] += 0.32 * max(0.0, s) * ramp
      q[rig.idx["hip_R_Joint"]] -= 0.18 * max(0.0, -s) * ramp
      q[rig.idx["knee_R_Joint"]] -= 0.32 * max(0.0, -s) * ramp
    else:
      q[rig.idx["hip_L_Joint"]] += amp * s * ramp
      q[rig.idx["hip_R_Joint"]] += amp * s * ramp
      q[rig.idx["knee_L_Joint"]] += knee * max(0.0, -s) * ramp
      q[rig.idx["knee_R_Joint"]] -= knee * max(0.0, s) * ramp
    if rig.variant == "sf1":
      q[rig.idx["ankle_L_Joint"]] += ankle_amp * s * ramp
      q[rig.idx["ankle_R_Joint"]] -= ankle_amp * s * ramp
    q = rig.clamp(q)
    joints[k] = q
    root_quat[k] = R.from_euler("xyz", [0.0, pitch, yaw]).as_quat()[[3, 0, 1, 2]]
    z, quat = rig.frame(q, (x, y), yaw, 0.0, pitch)
    root_pos[k] = (x, y, z + bounce * ramp * (0.5 + 0.5 * math.sin(2.0 * phase)))
  out_path = motion_dir / f"{robot_id}_{variant}.npz"
  _canonical_save(out_path, rig.names, root_pos, root_quat, joints, fps=FPS)
  return _entry(
    motion_id=f"{robot_id}_{variant}", title=title, title_zh=title_zh,
    summary=summary, summary_zh=summary_zh,
    category="locomotion", category_zh="移动步态", source=SKILL_SOURCE,
    tags=["biped", "locomotion", variant, "mujoco"], difficulty="medium",
    composer={"start": "stand", "motion": "locomotion", "variant": variant, "end": "stand"},
    out_path=out_path, root_pos=root_pos, root_quat=root_quat, joint_pos=joints, fps=FPS,
    phases=[
      {"start_frame": 0, "end_frame": 15, "label": "Stand", "label_zh": "直立预备"},
      {"start_frame": 16, "end_frame": frames - 16, "label": title, "label_zh": title_zh},
      {"start_frame": frames - 15, "end_frame": frames - 1, "label": "Settle", "label_zh": "收步站立"},
    ],
    schematic_frames=[0, 20, frames // 2, frames - 20, frames - 1],
  )


def build_biped_skill_gaits(robot_id: str, xml_path: Path, motion_dir: Path, variant: str) -> list[dict[str, Any]]:
  rig = _Rig(xml_path, variant)
  out = [
    _gait(rig, motion_dir, robot_id, variant="sprint", title="Sprint", title_zh="冲刺",
          summary="Fast forward sprint with a larger stride and short flight phase.",
          summary_zh="大步幅、短腾空的前向冲刺。",
          duration=2.2, speed_x=1.8, freq=2.8, amp=0.55, knee=1.0, bounce=0.04),
    _gait(rig, motion_dir, robot_id, variant="sidestep", title="Sidestep", title_zh="侧移步",
          summary="Lateral shuffle with alternating weight shifts and lifted feet.",
          summary_zh="左右交替抬脚、重心侧移的侧移步。",
          duration=2.8, speed_y=0.55, freq=1.8, amp=0.35, knee=0.55, lateral=True),
    _gait(rig, motion_dir, robot_id, variant="grapevine", title="Grapevine", title_zh="葡萄藤步",
          summary="Crossing lateral step with alternating front/back foot placement.",
          summary_zh="左右交叉、前后交替落脚的葡萄藤步。",
          duration=3.0, speed_y=0.45, freq=1.7, amp=0.45, knee=0.7, lateral=True),
    _gait(rig, motion_dir, robot_id, variant="pivot_left", title="Pivot Left", title_zh="左 pivot",
          summary="In-place pivot turn to the left with small stepping adjustments.",
          summary_zh="原地向左的 pivot 转身，配合小步调整。",
          duration=2.0, yaw_rate=math.pi / 1.4, freq=1.8, amp=0.25, knee=0.6),
    _gait(rig, motion_dir, robot_id, variant="pivot_right", title="Pivot Right", title_zh="右 pivot",
          summary="In-place pivot turn to the right with small stepping adjustments.",
          summary_zh="原地向右的 pivot 转身，配合小步调整。",
          duration=2.0, yaw_rate=-math.pi / 1.4, freq=1.8, amp=0.25, knee=0.6),
    _gait(rig, motion_dir, robot_id, variant="ramp", title="Ramp Walk", title_zh="斜坡行走",
          summary="Forward walk with a slight body pitch, suitable for ramp references.",
          summary_zh="身体轻微前倾的前向斜坡行走参考。",
          duration=3.0, speed_x=0.6, freq=1.5, amp=0.30, knee=0.50, pitch=0.12),
  ]
  if variant == "sf1":
    out.append(_gait(
      rig, motion_dir, robot_id, variant="heel_toe_walk", title="Heel-toe Walk", title_zh="脚跟-脚尖步行",
      summary="Forward walk with alternating heel-strike and toe-off ankle motion.",
      summary_zh="脚跟落地、脚尖离地的交替踝关节步行。",
      duration=3.0, speed_x=0.5, freq=1.5, amp=0.35, knee=0.55, ankle_amp=0.25,
    ))
  return out
