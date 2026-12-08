"""Contact-aligned TRON 1 WF poses, support transfers, and rotation references.

These are 50 Hz kinematic references, not actuator-controlled rollouts. Each
frame is evaluated with MuJoCo FK. In single support, horizontal root motion is
computed about the support wheel's ground contact rather than the body origin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from extra_robots import _hinge_info, _lowest_geom_z
from humanoid_reference import _canonical_save, _entry

FPS = 50.0
STANCE_SOURCE = "MuJoCo FK procedural stance"
STANCE_SCHEMA_POSES = [
  {"id": "stand", "label": "Two-leg stand", "label_zh": "双腿站立"},
  {"id": "crouch", "label": "Low crouch", "label_zh": "低姿下蹲"},
  {"id": "stand_left", "label": "Left-leg support", "label_zh": "左腿支撑"},
  {"id": "stand_right", "label": "Right-leg support", "label_zh": "右腿支撑"},
]
STANCE_SCHEMA_GROUPS = [
  {"id": "double", "label": "Two legs", "label_zh": "双腿", "pose_ids": ["stand", "crouch"]},
  {"id": "single", "label": "Single leg", "label_zh": "单腿", "pose_ids": ["stand_left", "stand_right"]},
]
ROTATION_SCHEMA_ENTRY = {
  "id": "rotation",
  "label": "In-place rotation",
  "label_zh": "原地旋转",
  "variants": [
    {"id": "single_left", "label": "Left-leg spin", "label_zh": "左腿原地旋转"},
    {"id": "single_right", "label": "Right-leg spin", "label_zh": "右腿原地旋转"},
    {"id": "left", "label": "Turn left in place", "label_zh": "原地左转"},
    {"id": "right", "label": "Turn right in place", "label_zh": "原地右转"},
  ],
}

_POSE_LABELS = {pose["id"]: (pose["label"], pose["label_zh"]) for pose in STANCE_SCHEMA_POSES}
_ENDPOINT_POSES = [pose["id"] for pose in STANCE_SCHEMA_POSES]
_SUPPORT = {"stand_left": 0, "stand_right": 1}
_SETTLE_S = 0.20


@dataclass(frozen=True)
class _Pose:
  joints: np.ndarray
  roll: float = 0.0
  pitch: float = 0.0

  def blend(self, target: _Pose, u: float) -> _Pose:
    return _Pose(
      self.joints + u * (target.joints - self.joints),
      self.roll + u * (target.roll - self.roll),
      self.pitch + u * (target.pitch - self.pitch),
    )


class _WfModel:
  def __init__(self, xml_path: Path):
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.data = mujoco.MjData(self.model)
    self.names, self.qadrs, _, ranges = _hinge_info(self.model)
    idx = {name: i for i, name in enumerate(self.names)}
    self.wheels = [idx[f"wheel_{side}_Joint"] for side in "LR"]
    self.wheel_geoms = [self.model.geom(f"wheel_{side}_collision").id for side in "LR"]
    self.wheel_radii = self.model.geom_size[self.wheel_geoms, 0]
    leg_indices = [idx[f"{j}_{s}_Joint"] for s in "LR" for j in ("abad", "hip", "knee")]

    def pose(left: tuple[float, ...], right: tuple[float, ...], roll=0.0, pitch=0.0) -> _Pose:
      q = np.zeros(len(self.names))
      q[leg_indices] = (*left, *right)
      if any(not lo <= value <= hi for value, (lo, hi) in zip(q, ranges)):
        raise ValueError("WF stance exceeds the MJCF joint limits")
      return _Pose(q, roll, pitch)

    # Mirror the single-support pose and put the COM over the actual wheel
    # contact patch, including the displacement along the cambered rim.
    left = (-0.30, 0.42, 0.84)
    free_right = (-0.15, -0.20, -1.30)
    self.poses = {
      "stand": pose((0.0, 0.42, 0.84), (0.0, -0.42, -0.84)),
      "crouch": pose((0.0, 0.68, 1.34), (0.0, -0.68, -1.34)),
      "stand_left": pose(left, free_right, roll=-0.075, pitch=-0.082),
      "stand_right": pose(tuple(-v for v in free_right), tuple(-v for v in left), roll=0.075, pitch=-0.082),
      # Figure-skating poses. These are internal targets for a spin or glide;
      # they are not extra composer endpoint poses.
      "camel_left": pose(left, (-0.10, -0.90, -0.15), roll=-0.075, pitch=0.078),
      "camel_right": pose((0.10, 0.90, 0.15), tuple(-v for v in left), roll=0.075, pitch=0.078),
      "sit_left": pose((-0.30, 0.95, 1.35), (-0.15, 0.70, -0.20), roll=-0.254, pitch=-0.50),
      "sit_right": pose((0.15, -0.70, 0.20), (0.30, -0.95, -1.35), roll=0.254, pitch=-0.50),
      "layback_left": pose(left, free_right, roll=-0.079, pitch=-0.20),
      "layback_right": pose(tuple(-v for v in free_right), tuple(-v for v in left), roll=0.079, pitch=-0.20),
      "duck_left": pose((-0.30, 0.95, 1.35), (-0.15, 0.85, -0.15), roll=-0.247, pitch=-0.50),
      "duck_right": pose((0.15, -0.85, 0.15), (0.30, -0.95, -1.35), roll=0.247, pitch=-0.50),
      "spread": pose((0.45, 0.42, 0.84), (-0.45, -0.42, -0.84)),
      "ina": pose((0.10, 0.60, 0.70), (-0.10, -0.60, -0.70), pitch=-0.15),
      "lunge": pose((0.05, 0.85, 1.20), (-0.05, -0.75, -0.35), pitch=0.10),
    }

  def frame(self, pose: _Pose, yaw: float) -> tuple[np.ndarray, float, np.ndarray]:
    quat = R.from_euler("xyz", [pose.roll, pose.pitch, yaw]).as_quat()[[3, 0, 1, 2]]
    self.data.qpos[:3] = (0, 0, 1)
    self.data.qpos[3:7] = quat
    self.data.qpos[self.qadrs] = pose.joints
    mujoco.mj_forward(self.model, self.data)
    root_z = 1.0 - _lowest_geom_z(self.model, self.data)

    # Lowest rim projection for each cylindrical collision wheel. Near zero
    # camber the contact spans the full tread; blend the horizontal anchor in
    # that band to avoid a half-tread jump as a wheel first tilts. Use the
    # exact lowest geometry above for the vertical placement regardless.
    axis = self.data.geom_xmat[self.wheel_geoms].reshape((-1, 3, 3))[:, :, 2]
    down = np.array([0.0, 0.0, -1.0])
    axial = axis @ down
    radial = down - axial[:, None] * axis
    center = self.data.geom_xpos[self.wheel_geoms]
    rim = radial * (self.wheel_radii / np.linalg.norm(radial, axis=1))[:, None]
    tread = (np.clip(axial / 0.03, -1, 1) * self.model.geom_size[self.wheel_geoms, 1])[:, None] * axis
    return quat, root_z, (center + rim + tread)[:, :2]


class _Clip:
  def __init__(self, wf: _WfModel, start: str):
    self.wf = wf
    self.start = self.pose = start
    self.yaw = 0.0
    self.wheel_angle = np.zeros(2)
    self.phases: list[dict[str, Any]] = []
    quat, z, contacts = wf.frame(wf.poses[start], self.yaw)
    self.contacts = contacts
    self.positions = [np.array([0.0, 0.0, z])]
    self.quats = [quat]
    self.joints = [wf.poses[start].joints.copy()]

  def segment(
    self, end: str, seconds: float, label: tuple[str, str], *,
    support: int | None = None, turn: float = 0.0, travel: float = 0.0,
  ) -> None:
    start_pose, end_pose = self.wf.poses[self.pose], self.wf.poses[end]
    yaw0 = self.yaw
    heading = np.array([math.cos(yaw0), math.sin(yaw0)])
    lateral = np.array([-heading[1], heading[0]])
    pivot = self.contacts.mean(0) if support is None else self.contacts[support]
    anchor = self.positions[-1][:2] + pivot
    if support is None:
      # Both wheel joints roll forward for positive rotation about their +Y
      # axes. Positive yaw sends the left wheel backward and right forward.
      wheel_delta = (travel - turn * ((self.contacts - pivot) @ lateral)) / self.wf.wheel_radii
    else:
      # A single-wheel pirouette pivots about the tread, not a rolling axle.
      wheel_delta = np.zeros(2)

    first = len(self.positions) if self.phases else 0
    frames = round(seconds * FPS)
    for k in range(1, frames + 1):
      u = k / frames
      u = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
      pose = start_pose.blend(end_pose, u)
      yaw = yaw0 + turn * u
      quat, z, self.contacts = self.wf.frame(pose, yaw)
      contact = self.contacts.mean(0) if support is None else self.contacts[support]
      xy = anchor + travel * u * heading - contact
      q = pose.joints.copy()
      q[self.wf.wheels] = self.wheel_angle + u * wheel_delta
      self.positions.append(np.array([*xy, z]))
      self.quats.append(quat)
      self.joints.append(q)
    self.wheel_angle += wheel_delta
    self.pose = end
    self.yaw = yaw0 + turn
    self.phases.append({
      "start_frame": first, "end_frame": len(self.positions) - 1,
      "label": label[0], "label_zh": label[1],
    })

  def hold(self, seconds: float = _SETTLE_S) -> None:
    # A single-leg hold must pivot on its support wheel, not the midpoint
    # between the grounded and lifted wheels.
    self.segment(self.pose, seconds, _POSE_LABELS[self.pose], support=_SUPPORT.get(self.pose))

  def transfer(self, end: str) -> None:
    if self.pose == end:
      return
    if self.pose in _SUPPORT and end in _SUPPORT:
      self.transfer("stand")
      self.hold(0.30)
    support = _SUPPORT.get(self.pose, _SUPPORT.get(end))
    self.segment(end, 1.35, ("Shift support", "换撑"), support=support)

  def export(
    self, out_dir: Path, motion_id: str, title: tuple[str, str], action: tuple[str, str],
    family: str, variant: str, category: tuple[str, str], *, tags: list[str], difficulty: str = "medium",
    source: str = STANCE_SOURCE,
  ) -> dict[str, Any]:
    path = out_dir / f"{motion_id}.npz"
    pos, quat, joints = map(np.asarray, (self.positions, self.quats, self.joints))
    _canonical_save(path, self.wf.names, pos, quat, joints, fps=FPS)
    start, end = _POSE_LABELS[self.start], _POSE_LABELS[self.pose]
    return _entry(
      motion_id=motion_id, title=title[0], title_zh=title[1],
      summary=f"{start[0]} → {action[0]} → {end[0]}",
      summary_zh=f"{start[1]} → {action[1]} → {end[1]}",
      category=category[0], category_zh=category[1], source=source,
      tags=["wheel-legged", "mujoco", *tags], difficulty=difficulty,
      composer={"start": self.start, "motion": family, "variant": variant, "end": self.pose},
      out_path=path, root_pos=pos, root_quat=quat, joint_pos=joints, fps=FPS, phases=self.phases,
      schematic_frames=np.linspace(0, len(pos) - 1, 5, dtype=int).tolist(),
    )


def build_wf_stance_motions(robot_id: str, xml_path: Path, motion_dir: Path) -> list[dict[str, Any]]:
  wf = _WfModel(xml_path)
  motions: list[dict[str, Any]] = []
  transition = ("transition", "姿态过渡")
  skating = ("skating", "花样滑行")
  for start in _ENDPOINT_POSES:
    for end in _ENDPOINT_POSES:
      # Keep the existing MuJoCo rollouts for these double-support motions.
      if start == end or {start, end} == {"stand", "crouch"}:
        continue
      clip = _Clip(wf, start)
      clip.hold()
      clip.transfer(end)
      clip.hold()
      title = tuple(f"{a} → {b}" for a, b in zip(_POSE_LABELS[start], _POSE_LABELS[end]))
      action = ("Transfer via both wheels", "经双轮换撑") if start in _SUPPORT and end in _SUPPORT else (
        "Shift weight and transfer support", "转移重心与支撑轮",
      )
      motions.append(clip.export(
        motion_dir, f"{robot_id}_{start}_to_{end}", title, action,
        "transition", "standard", transition, tags=["stance", start, end],
      ))

  for pose, suffix in [("stand_left", "left"), ("stand_right", "right"), ("crouch", "crouch")]:
    clip = _Clip(wf, pose)
    clip.hold(2.4)
    label, zh = _POSE_LABELS[pose]
    motions.append(clip.export(
      motion_dir, f"{robot_id}_balance_{suffix}", (f"{label} hold", f"{zh}保持"),
      ("Hold the pose", "原地保持"), "transition", "hold", ("balance", "平衡控制"),
      tags=["balance", pose],
    ))

  for side, sign, zh_side in [("left", 1, "左"), ("right", -1, "右")]:
    support_pose = f"stand_{side}"
    for start in ("stand", support_pose):
      for end in ("stand", support_pose):
        clip = _Clip(wf, start)
        clip.hold()
        clip.transfer(support_pose)
        title = (f"{side.title()}-leg spin", f"{zh_side}腿原地旋转")
        clip.segment(support_pose, 3.0, title, support=_SUPPORT[support_pose], turn=sign * 4.0 * math.pi)
        clip.transfer(end)
        clip.hold()
        # Preserve the existing URL for the left-leg figure spin from/to stand.
        if start == end == "stand" and side == "left":
          suffix = "skate_spin"
        elif start == end == support_pose:
          suffix = f"skate_spin_{side}"
        else:
          suffix = f"skate_spin_{side}_{start}_to_{end}"
        motions.append(clip.export(
          motion_dir, f"{robot_id}_{suffix}", title,
          (f"Spin 720° on the {side} wheel", f"{zh_side}轮单腿支撑旋转 720°"),
          "rotation", f"single_{side}", skating, tags=["spin", support_pose], difficulty="hard",
        ))

    pairs = [(pose, pose) for pose in _ENDPOINT_POSES] + [("stand", "crouch"), ("crouch", "stand")]
    for start, end in pairs:
      clip = _Clip(wf, start)
      clip.hold()
      title = (f"Turn {side} in place", f"原地{zh_side}转")
      clip.segment(end, 2.8, title, support=_SUPPORT.get(start), turn=sign * 2.0 * math.pi)
      clip.hold()
      if start == end == "stand":
        suffix = f"spin_{side}"
      else:
        suffix = f"spin_{side}_{start}" if start == end else f"spin_{side}_{start}_to_{end}"
      if start == end:
        label, zh = _POSE_LABELS[start]
        full_title = (f"{label} · {title[0]}", f"{zh}·{title[1]}")
      else:
        label, zh = _POSE_LABELS[end]
        full_title = (f"{title[0]} to {label.lower()}", f"{title[1]}至{zh}")
      motions.append(clip.export(
        motion_dir, f"{robot_id}_{suffix}", full_title,
        (f"Turn {side} 360°", f"原地向{zh_side}旋转 360°"), "rotation", side,
        ("locomotion", "移动步态") if start == end == "stand" else skating,
        tags=["spin", start, end, side], difficulty="hard" if start in _SUPPORT else "medium",
      ))

  for start, end, suffix, title in [
    ("crouch", "crouch", "crouch_glide", ("Low crouch glide", "低姿滑行")),
    ("stand", "crouch", "glide_to_crouch", ("Glide into a crouch", "滑行中下蹲")),
    ("crouch", "stand", "glide_to_stand", ("Rise while gliding", "低姿滑行起身")),
  ]:
    clip = _Clip(wf, start)
    clip.hold()
    clip.segment(end, 3.2, title, travel=2.8)
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_skate_{suffix}", title, title,
      "skating", "crouch_glide", skating, tags=["glide", "crouch"],
    ))
  return motions
