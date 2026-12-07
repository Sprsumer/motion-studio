"""Retarget a public open-source wheel-legged quadruped motion catalogue onto MuJoCo quadrupeds.

The reference data contains 104 trajectories for a wheel-legged quadruped
(3 stances: Q = four-wheel, H = rear-wheel, F = front-wheel; 5 families:
jump / pitch flip / roll flip / twist flip / pose transition).  The reference
and the Unitree Go2W/B2W share the same 16-DoF leg-wheel kinematic tree:

    each leg: hip roll (X), thigh pitch (Y), calf pitch (Y), wheel spin (Y)

so a reference can be retargeted by:

1. copying the 16 joint angles (clamped to the target joint limits),
2. scaling the root XY translation by the hip spacing ratio,
3. offsetting root Z by the target-vs-reference stance height, and
4. applying a contact-aware root-height correction computed with real MuJoCo
   forward kinematics so no collision geom penetrates the floor and every
   non-flight frame keeps its lowest geom on the ground.

The exporter writes the canonical 8-field SuperMimic / mjlab ``.npz``.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from extra_robots import _clamp, _hinge_info, _lowest_geom_z

REFERENCE_DATA_DIR = Path(__file__).resolve().parent.parent / "external_motions" / "quadruped_reference"
CATALOGUE_PATH = REFERENCE_DATA_DIR / "catalogue.json"
MODEL_PATH = REFERENCE_DATA_DIR / "model.json"
TRACKS_DIR = REFERENCE_DATA_DIR / "tracks"
REF_Q_Z = 0.3403539550954401  # reference Q-stance root height
SITE_FPS = 50.0

LEGS = ("FL", "FR", "RL", "RR")
SITE_JOINT_NAMES = [
  f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf", "wheel")
]
SITE_JOINT_INDEX = {name: i for i, name in enumerate(SITE_JOINT_NAMES)}

POSE_INFO: dict[str, dict[str, str]] = {
  "Q": {"label": "Four-wheel stance", "label_zh": "四轮站立"},
  "H": {"label": "Rear-wheel stand", "label_zh": "后轮直立"},
  "F": {"label": "Front-wheel stand", "label_zh": "前轮倒立"},
}
POSE_INFO_LEGGED: dict[str, dict[str, str]] = {
  "Q": {"label": "Reference four-leg stance", "label_zh": "参考四足站姿"},
  "H": {"label": "Reference rear-leg stand", "label_zh": "参考后足直立"},
  "F": {"label": "Reference front-leg stand", "label_zh": "参考前足倒立"},
}

FAMILY_INFO: dict[str, dict[str, str]] = {
  "jump": {"id": "jump", "label": "Jump", "label_zh": "原地跳跃",
           "category": "jump", "category_zh": "跳跃动作"},
  "pitch": {"id": "flip", "label": "Flip", "label_zh": "纵向空翻",
            "category": "flip", "category_zh": "空翻特技"},
  "roll": {"id": "roll", "label": "Side Flip", "label_zh": "侧向空翻",
           "category": "roll", "category_zh": "侧空翻特技"},
  "twist": {"id": "twist", "label": "Twisting Flip", "label_zh": "空翻加转体",
            "category": "twist", "category_zh": "转体空翻"},
  "none": {"id": "transition", "label": "Pose Transition", "label_zh": "姿态过渡",
           "category": "transition", "category_zh": "姿态过渡"},
}

VARIANT_LABELS: dict[str, list[dict[str, str]]] = {
  "jump": [
    {"id": "yaw0", "label": "0° heading", "label_zh": "0° 朝向"},
    {"id": "yaw180", "label": "180° turn", "label_zh": "转体 180°"},
    {"id": "yaw360", "label": "360° turn", "label_zh": "转体 360°"},
  ],
  "flip": [
    {"id": "back_1turn", "label": "Backward · standard", "label_zh": "后翻 · 标准"},
    {"id": "back_2turn", "label": "Backward · extra turn", "label_zh": "后翻 · 加一圈"},
    {"id": "front_1turn", "label": "Forward · standard", "label_zh": "前翻 · 标准"},
    {"id": "front_2turn", "label": "Forward · extra turn", "label_zh": "前翻 · 加一圈"},
  ],
  "roll": [
    {"id": "left", "label": "Left side flip", "label_zh": "左侧翻"},
    {"id": "right", "label": "Right side flip", "label_zh": "右侧翻"},
  ],
  "twist": [
    {"id": "back", "label": "Backflip + 180° twist", "label_zh": "后空翻 + 转体 180°"},
    {"id": "front", "label": "Frontflip + 180° twist", "label_zh": "前空翻 + 转体 180°"},
  ],
  "none": [
    {"id": "standard", "label": "Direct transition", "label_zh": "直接姿态切换"},
  ],
}

PHASE_LABELS: dict[str, tuple[str, str]] = {
  "stand0": ("Initial hold", "起始站定"),
  "crouch": ("Crouch", "下蹲"),
  "push": ("Push-off", "蹬地"),
  "release": ("Liftoff", "离地"),
  "flight": ("In flight", "腾空"),
  "catch": ("Landing impact", "触地缓冲"),
  "land": ("Landing", "落地"),
  "stand1": ("Final hold", "结束站定"),
  "pivot": ("Pivot", "支撑转动"),
  "rise": ("Rising", "起身"),
  "lower": ("Lowering", "下降"),
  "settle": ("Settling", "站稳"),
  "prep": ("Preparation", "准备"),
  "transition": ("Pose change", "姿态切换"),
  "shift": ("Weight shift", "转移重心"),
}


def load_catalogue() -> dict[str, Any]:
  return json.loads(CATALOGUE_PATH.read_text())


_MODEL_CACHE: dict[str, mujoco.MjModel] = {}


def _cached_model(xml_path: Path) -> mujoco.MjModel:
  key = str(Path(xml_path).resolve())
  model = _MODEL_CACHE.get(key)
  if model is None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    _MODEL_CACHE[key] = model
  return model


_SITE_MODEL: dict[str, Any] | None = None


def load_model() -> dict[str, Any]:
  global _SITE_MODEL
  if _SITE_MODEL is None:
    _SITE_MODEL = json.loads(MODEL_PATH.read_text())
  return _SITE_MODEL


def load_reference(motion_id: str) -> dict[str, np.ndarray]:
  path = TRACKS_DIR / f"{motion_id}.npz"
  if not path.exists():
    raise FileNotFoundError(
      f"Missing reference data {path}"
    )
  with np.load(path) as data:
    return {
      "root_pos_w": np.asarray(data["root_pos_w"], dtype=np.float64),
      "root_quat_w": np.asarray(data["root_quat_w"], dtype=np.float64),
      "joint_pos": np.asarray(data["joint_pos"], dtype=np.float64),
    }


def reference_motion_id(robot_id: str, row: dict[str, Any]) -> str:
  start, end = row["start"], row["end"]
  middle = row["middle"]
  action = middle["action"]
  if action == "pitch":
    name = "backflip" if middle["direction"] == "back" else "frontflip"
    return f"{robot_id}_{start}2{end}_{name}_{int(row['angle'])}"
  if action == "roll":
    return f"{robot_id}_{start}2{end}_sideflip_{middle['direction']}_{int(row['angle'])}"
  if action == "twist":
    name = "backflip" if middle["direction"] == "back" else "frontflip"
    return f"{robot_id}_{start}2{end}_{name}_twist_{int(row['angle'])}"
  if action == "jump":
    yaw = int(round(float(middle.get("yaw") or 0.0)))
    return f"{robot_id}_{start}2{end}_jump_yaw{yaw}"
  return f"{robot_id}_{start}2{end}_transition"


def variant_id(row: dict[str, Any]) -> str:
  middle = row["middle"]
  action = middle["action"]
  if action == "jump":
    return f"yaw{int(round(float(middle.get('yaw') or 0.0)))}"
  if action == "pitch":
    turn = "2turn" if int(middle.get("winding") or 0) else "1turn"
    return f"{middle['direction']}_{turn}"
  if action == "roll":
    return str(middle["direction"])
  if action == "twist":
    return str(middle["direction"])
  return "standard"


def _target_hinge_map(
  target_names: list[str],
) -> tuple[list[int | None], list[str]]:
  """Map every target hinge to its index in the 16-DoF reference."""
  mapping = [SITE_JOINT_INDEX.get(name) for name in target_names]
  unmapped = [name for name, idx in zip(target_names, mapping) if idx is None]
  return mapping, unmapped


def _apply_site_joints(
  target_joints: np.ndarray,
  site_joints: np.ndarray,
  mapping: list[int | None],
) -> None:
  for i, site_idx in enumerate(mapping):
    if site_idx is not None:
      target_joints[i] = float(site_joints[site_idx])


def _pose_stance_z(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  qadrs: list[int],
  ranges: list[tuple[float, float]],
  mapping: list[int | None],
  node: dict[str, Any],
) -> float:
  data.qpos[:] = 0.0
  data.qpos[2] = 1.0
  data.qpos[3:7] = np.asarray(node["quaternion"], dtype=np.float64)
  site_joints = np.asarray(node["joints"], dtype=np.float64)
  for i, site_idx in enumerate(mapping):
    if site_idx is None:
      continue
    lo, hi = ranges[i]
    data.qpos[qadrs[i]] = _clamp(float(site_joints[site_idx]), lo, hi)
  mujoco.mj_forward(model, data)
  return 1.0 - _lowest_geom_z(model, data)


def _hip_spacing(model: mujoco.MjModel) -> tuple[float, float]:
  xs: list[float] = []
  ys: list[float] = []
  for leg in LEGS:
    name = f"{leg}_hip"
    try:
      body_id = model.body(name).id
    except KeyError:
      body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
      continue
    xs.append(abs(float(model.body_pos[body_id, 0])))
    ys.append(abs(float(model.body_pos[body_id, 1])))
  if not xs or not ys:
    return 1.0, 1.0
  site_x = 0.219991
  site_y = 0.0729982
  return float(np.mean(xs) / site_x), float(np.mean(ys) / site_y)


def _leg_scale(model: mujoco.MjModel) -> float:
  """Target upper+lower leg length divided by the reference leg length."""
  def _body(name: str) -> int:
    try:
      return int(model.body(name).id)
    except KeyError:
      return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))

  thigh = _body("FL_thigh")
  calf = _body("FL_calf")
  if thigh < 0 or calf < 0:
    return 1.0
  upper = abs(float(model.body_pos[calf, 2]))
  lower = upper
  for candidate in ("FL_wheel_link", "FL_foot", "FL_toe", "FL_wheel"):
    bid = _body(candidate)
    if bid >= 0:
      lower = abs(float(model.body_pos[bid, 2]))
      break
  site_length = 0.2 + 0.219
  return float((upper + lower) / site_length)


def _quat_sign_continuous(quats: np.ndarray) -> np.ndarray:
  out = quats.copy()
  for i in range(1, len(out)):
    if float(np.dot(out[i], out[i - 1])) < 0.0:
      out[i] = -out[i]
  return out


def _phase_segments(row: dict[str, Any], frames: int) -> list[dict[str, Any]]:
  raw = row.get("phases") or []
  segments: list[dict[str, Any]] = []
  for i, (start, name) in enumerate(raw):
    end = int(raw[i + 1][0]) - 1 if i + 1 < len(raw) else frames - 1
    base = str(name).split("_part")[0]
    label, label_zh = PHASE_LABELS.get(str(name)) or PHASE_LABELS.get(base) or (str(name), str(name))
    segments.append(
      {
        "start_frame": int(start),
        "end_frame": int(max(start, end)),
        "label": label,
        "label_zh": label_zh,
      }
    )
  return segments


def _airborne_mask(row: dict[str, Any], frames: int) -> np.ndarray:
  phases = row.get("phases") or []
  names = [name for _, name in phases]
  start: int | None = None
  end: int | None = None
  if "release" in names:
    start = int(phases[names.index("release")][0])
  elif "flight" in names:
    start = int(phases[names.index("flight")][0])
  if start is not None:
    for idx, name in phases:
      if int(idx) > start and (name.startswith("catch") or name.startswith("land")):
        end = int(idx)
        break
  mask = np.zeros(frames, dtype=bool)
  if start is not None:
    # The catch/land frame is the touchdown contact, so it is not airborne.
    stop = frames if end is None else min(end, frames)
    mask[start:stop] = True
  return mask


def _signed_rotation_angles(start_quat: np.ndarray, end_quat: np.ndarray) -> tuple[float, float, float]:
  """Return end-minus-start roll/pitch/yaw in degrees (XYZ Euler, shortest arc)."""
  r0 = R.from_quat(np.asarray(start_quat, dtype=np.float64)[[1, 2, 3, 0]])
  r1 = R.from_quat(np.asarray(end_quat, dtype=np.float64)[[1, 2, 3, 0]])
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    roll, pitch, yaw = (r1 * r0.inv()).as_euler("xyz", degrees=True)
  return float(roll), float(pitch), float(yaw)


def _display_angles(row: dict[str, Any]) -> tuple[float, float, float, float]:
  """Return (net_pitch, peak_pitch, cum_roll, net_yaw) for catalog display."""
  action = row["middle"]["action"]
  angle = float(row.get("angle") or 0.0)
  direction = row["middle"].get("direction")
  yaw = float(row["middle"].get("yaw") or 0.0)
  if action == "pitch":
    signed = -angle if direction == "back" else angle
    return signed, abs(signed), 0.0, 0.0
  if action == "twist":
    signed = -angle if direction == "back" else angle
    return signed, abs(signed), 0.0, 180.0
  if action == "roll":
    signed = angle if direction == "left" else -angle
    return 0.0, 0.0, signed, 0.0
  if action == "jump":
    return 0.0, 0.0, 0.0, yaw
  return 0.0, 0.0, 0.0, 0.0


def _title(row: dict[str, Any], poses: dict[str, dict[str, str]]) -> tuple[str, str]:
  start = poses[row["start"]]["label"]
  end = poses[row["end"]]["label"]
  start_zh = poses[row["start"]]["label_zh"]
  end_zh = poses[row["end"]]["label_zh"]
  action = row["middle"]["action"]
  angle = int(row.get("angle") or 0)
  if action == "pitch":
    direction = "Backflip" if row["middle"]["direction"] == "back" else "Frontflip"
    direction_zh = "后空翻" if row["middle"]["direction"] == "back" else "前空翻"
    return f"{start} → {end} · {angle}° {direction}", f"{start_zh} → {end_zh} · {angle}° {direction_zh}"
  if action == "roll":
    direction = "Left" if row["middle"]["direction"] == "left" else "Right"
    direction_zh = "左侧翻" if row["middle"]["direction"] == "left" else "右侧翻"
    return f"{start} → {end} · {angle}° {direction} Side Flip", f"{start_zh} → {end_zh} · {angle}° {direction_zh}"
  if action == "twist":
    direction = "Backflip" if row["middle"]["direction"] == "back" else "Frontflip"
    direction_zh = "后空翻" if row["middle"]["direction"] == "back" else "前空翻"
    return (
      f"{start} → {end} · {angle}° {direction} + 180° Twist",
      f"{start_zh} → {end_zh} · {angle}° {direction_zh} + 转体 180°",
    )
  if action == "jump":
    yaw = int(round(float(row["middle"].get("yaw") or 0.0)))
    suffix = "Jump" if yaw == 0 else f"Jump · {yaw}° Turn"
    suffix_zh = "原地跳跃" if yaw == 0 else f"跳跃转体 {yaw}°"
    return f"{start} → {end} · {suffix}", f"{start_zh} → {end_zh} · {suffix_zh}"
  return f"{start} → {end} · Pose Transition", f"{start_zh} → {end_zh} · 姿态过渡"


def _summary(row: dict[str, Any], poses: dict[str, dict[str, str]]) -> tuple[str, str]:
  action = row["middle"]["action"]
  flight = float(row.get("flight") or 0.0)
  start = poses[row["start"]]["label"]
  end = poses[row["end"]]["label"]
  start_zh = poses[row["start"]]["label_zh"]
  end_zh = poses[row["end"]]["label_zh"]
  if action == "none":
    return (
      f"Open-source trajectory reproduction: smooth {start.lower()} → {end.lower()} transition.",
      f"网络开源轨迹复现：{start_zh} → {end_zh} 平滑姿态过渡。",
    )
  angle = int(row.get("angle") or 0)
  direction = row["middle"].get("direction")
  yaw = int(round(float(row["middle"].get("yaw") or 0.0)))
  if action == "pitch":
    move = f"{angle}° {'backward' if direction == 'back' else 'forward'} flip"
    move_zh = f"{angle}° {'后' if direction == 'back' else '前'}空翻"
  elif action == "roll":
    move = f"{angle}° {direction} side flip"
    move_zh = f"{angle}° {'左' if direction == 'left' else '右'}侧空翻"
  elif action == "twist":
    move = f"{angle}° {'backward' if direction == 'back' else 'forward'} flip + 180° twist"
    move_zh = f"{angle}° {'后' if direction == 'back' else '前'}空翻 + 转体 180°"
  else:
    move = f"jump with {yaw}° heading change"
    move_zh = f"原地跳跃并转体 {yaw}°"
  return (
    f"Open-source trajectory reproduction: {start} → push-off → {flight:.2f} s flight → {move} → {end}.",
    f"网络开源轨迹复现：{start_zh} → 蹬地起跳 → 腾空 {flight:.2f} s → {move_zh} → {end_zh}。",
  )


def retarget_reference(
  robot_id: str,
  xml_path: Path,
  row: dict[str, Any],
  out_path: Path,
  *,
  legged: bool = False,
) -> dict[str, Any]:
  """Retarget one reference motion onto a target quadruped MJCF."""
  model = _cached_model(xml_path)
  data = mujoco.MjData(model)
  names, qadrs, _vadrs, ranges = _hinge_info(model)
  mapping, _unmapped = _target_hinge_map(names)
  ref = load_reference(row["id"])
  site_model = load_model()

  poses = POSE_INFO_LEGGED if legged else POSE_INFO
  sx, sy = _hip_spacing(model)
  sz = _leg_scale(model)
  target_q_z = _pose_stance_z(
    model, data, qadrs, ranges, mapping, site_model["nodes"]["Q"]
  )

  root_pos = ref["root_pos_w"].copy()
  root_quat = _quat_sign_continuous(ref["root_quat_w"])
  joint_pos = ref["joint_pos"].copy()
  frames = len(root_pos)

  root_pos[:, 0] *= sx
  root_pos[:, 1] *= sy
  root_pos[:, 2] = target_q_z + (root_pos[:, 2] - REF_Q_Z) * sz

  target_joints = np.zeros((frames, len(names)), dtype=np.float64)
  for t in range(frames):
    _apply_site_joints(target_joints[t], joint_pos[t], mapping)
    for i, (lo, hi) in enumerate(ranges):
      target_joints[t, i] = _clamp(float(target_joints[t, i]), lo, hi)

  airborne = _airborne_mask(row, frames)

  def _min_geom_z(root_z: float, quat: np.ndarray, joints: np.ndarray) -> float:
    data.qpos[:] = 0.0
    data.qpos[0:3] = root_pos[0]
    data.qpos[2] = root_z
    data.qpos[3:7] = quat
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(joints[i])
    mujoco.mj_forward(model, data)
    return _lowest_geom_z(model, data)

  # Contact-aware root height: exact FK lowest point, then smooth.  Non-flight
  # frames are pinned to the ground; flight frames only get penetration fixes.
  for _ in range(3):
    mins = np.empty(frames, dtype=np.float64)
    for t in range(frames):
      mins[t] = _min_geom_z(root_pos[t, 2], root_quat[t], target_joints[t])
    correction = np.where(airborne, np.maximum(0.0, -mins), -mins)
    correction = gaussian_filter1d(correction, 1.0)
    root_pos[:, 2] += correction
  # Final safety pass: never allow a collidable geom below the floor.
  for t in range(frames):
    min_z = _min_geom_z(root_pos[t, 2], root_quat[t], target_joints[t])
    if min_z < -0.004:
      root_pos[t, 2] += (-min_z) - 0.004

  net_pitch, peak_pitch, cum_roll, net_yaw = _display_angles(row)
  phases = _phase_segments(row, frames)
  duration = (frames - 1) / SITE_FPS
  dt = 1.0 / SITE_FPS
  lin_vel = np.gradient(root_pos, dt, axis=0).astype(np.float32)
  rots = R.from_quat(root_quat[:, [1, 2, 3, 0]])
  if frames > 2:
    rel = rots[2:] * rots[:-2].inv()
    omega = rel.as_rotvec() / (2.0 * dt)
    ang_vel = np.concatenate([omega[:1], omega, omega[-1:]], axis=0).astype(np.float32)
  else:
    ang_vel = np.zeros((frames, 3), dtype=np.float32)
  joint_vel = np.gradient(target_joints, dt, axis=0).astype(np.float32)

  min_z = min(
    _min_geom_z(root_pos[t, 2], root_quat[t], target_joints[t]) for t in range(frames)
  )

  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    out_path,
    fps=np.array([SITE_FPS], dtype=np.float32),
    joint_names=np.array(names),
    root_pos_w=root_pos.astype(np.float32),
    root_quat_w=root_quat.astype(np.float32),
    root_lin_vel_w=lin_vel,
    root_ang_vel_w=ang_vel,
    joint_pos=target_joints.astype(np.float32),
    joint_vel=joint_vel,
  )

  title, title_zh = _title(row, poses)
  summary, summary_zh = _summary(row, poses)
  family = FAMILY_INFO[row["middle"]["action"]]
  end_roll, end_pitch, end_yaw = _signed_rotation_angles(root_quat[0], root_quat[-1])
  tags = ["open-source", "reference", "quadruped" if legged else "wheelquad", row["middle"]["action"]]
  difficulty = (
    "acrobatic"
    if row["middle"]["action"] in ("pitch", "roll", "twist")
    else "hard" if row["middle"]["action"] == "jump" and float(row["middle"].get("yaw") or 0.0) > 0 else
    "medium" if row["middle"]["action"] == "jump" else "easy"
  )
  return {
    "id": reference_motion_id(robot_id, row),
    "title": title,
    "title_zh": title_zh,
    "summary": summary,
    "summary_zh": summary_zh,
    "category": family["category"],
    "category_zh": family["category_zh"],
    "source": "Open-source trajectory reproduction (retargeted)",
    "tags": tags,
    "difficulty": difficulty,
    "file": f"motions/{out_path.name}",
    "file_size_kb": round(os.path.getsize(out_path) / 1024.0, 1),
    "frames": frames,
    "fps": SITE_FPS,
    "duration_s": round(duration, 3),
    "flight_time_s": float(row.get("flight") or 0.0),
    "max_root_z": round(float(root_pos[:, 2].max()), 4),
    "min_root_z": round(float(root_pos[:, 2].min()), 4),
    "net_pitch_deg": round(net_pitch, 1),
    "peak_pitch_deg": round(peak_pitch, 1),
    "phases": phases,
    "schematic_frames": [seg["start_frame"] for seg in phases] + [frames - 1],
    "composer": {
      "start": row["start"],
      "motion": family["id"],
      "variant": variant_id(row),
      "end": row["end"],
    },
    "quality": {
      "ground_penetration_ok": bool(min_z >= -0.01),
      "finite_ok": bool(
        np.isfinite(root_pos).all()
        and np.isfinite(root_quat).all()
        and np.isfinite(target_joints).all()
      ),
      "supermimic_compatible": True,
    },
    "stats": {
      "cum_pitch_deg": round(net_pitch, 1),
      "cum_roll_deg": round(cum_roll, 1),
      "end_pitch_deg": round(end_pitch, 2),
      "end_roll_deg": round(end_roll, 2),
      "end_yaw_deg": round(end_yaw, 2),
      "net_yaw_deg": round(net_yaw, 1),
    },
    "reference_meta": {
      "motion": row["id"],
      "start": row["start"],
      "end": row["end"],
      "action": row["middle"]["action"],
      "direction": row["middle"].get("direction"),
      "angle": row.get("angle"),
      "yaw": row["middle"].get("yaw"),
      "winding": row["middle"].get("winding"),
      "flight_s": row.get("flight"),
    },
  }


def _schema() -> dict[str, Any]:
  return {
    "start_poses": [
      {"id": "Q", **POSE_INFO["Q"]},
      {"id": "H", **POSE_INFO["H"]},
      {"id": "F", **POSE_INFO["F"]},
    ],
    "end_poses": [
      {"id": "Q", **POSE_INFO["Q"]},
      {"id": "H", **POSE_INFO["H"]},
      {"id": "F", **POSE_INFO["F"]},
    ],
    "motions": [
      {
        "id": "jump",
        "label": FAMILY_INFO["jump"]["label"],
        "label_zh": FAMILY_INFO["jump"]["label_zh"],
        "variants": VARIANT_LABELS["jump"],
      },
      {
        "id": "flip",
        "label": FAMILY_INFO["pitch"]["label"],
        "label_zh": FAMILY_INFO["pitch"]["label_zh"],
        "variants": VARIANT_LABELS["flip"],
      },
      {
        "id": "roll",
        "label": FAMILY_INFO["roll"]["label"],
        "label_zh": FAMILY_INFO["roll"]["label_zh"],
        "variants": VARIANT_LABELS["roll"],
      },
      {
        "id": "twist",
        "label": FAMILY_INFO["twist"]["label"],
        "label_zh": FAMILY_INFO["twist"]["label_zh"],
        "variants": VARIANT_LABELS["twist"],
      },
      {
        "id": "transition",
        "label": FAMILY_INFO["none"]["label"],
        "label_zh": FAMILY_INFO["none"]["label_zh"],
        "variants": VARIANT_LABELS["none"],
      },
    ],
  }


def build_wheelquad_reference_catalogue(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Record the full 104-motion reference catalogue for a wheeled quadruped."""
  catalogue = load_catalogue()
  motions: list[dict[str, Any]] = []
  for row in catalogue["rows"]:
    out_path = motion_dir / f"{reference_motion_id(robot_id, row)}.npz"
    entry = retarget_reference(robot_id, xml_path, row, out_path)
    motions.append(entry)
  print(f"    {robot_id}: {len(motions)} open-source reference motions exported")
  return motions, _schema()


QUADRUPED_REFERENCE_SUBSET = (
  # same-pose acrobatics
  "Q2Q_jump",
  "Q2Q_back360",
  "Q2Q_back720",
  "Q2Q_front360",
  "Q2Q_front720",
  "Q2Q_left360",
  "Q2Q_right360",
  "Q2Q_back360_twist180_approx",
  "Q2Q_front360_twist180_approx",
  # Q -> H
  "Q2H",
  "Q2H_jump",
  "Q2H_back450",
  "Q2H_back810",
  "Q2H_front630",
  # H -> Q
  "H2Q",
  "H2Q_back270",
  "H2Q_back630",
  # Q -> F
  "Q2F",
  "Q2F_back630",
  "Q2F_front810",
  # F -> Q
  "F2Q",
  "F2Q_back810",
  "F2Q_front630",
  # H <-> F
  "H2F_back540",
  "H2F_front540",
  "F2H_back540",
  "F2H_front540",
  # same-pose H / F extra turns
  "H2H_back720",
  "H2H_front720",
  "F2F_back720",
  "F2F_front720",
)


def build_quadruped_reference_suite(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  motion_ids: tuple[str, ...] = QUADRUPED_REFERENCE_SUBSET,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Record a representative open-source reference subset for a footed quadruped."""
  catalogue = load_catalogue()
  by_id = {row["id"]: row for row in catalogue["rows"]}
  motions: list[dict[str, Any]] = []
  for ref_id in motion_ids:
    row = by_id.get(ref_id)
    if row is None:
      continue
    out_path = motion_dir / f"{reference_motion_id(robot_id, row)}.npz"
    entry = retarget_reference(robot_id, xml_path, row, out_path, legged=True)
    motions.append(entry)
  print(f"    {robot_id}: {len(motions)} open-source reference motions exported")
  schema = _schema()
  schema["start_poses"] = [
    {"id": "Q", **POSE_INFO_LEGGED["Q"]},
    {"id": "H", **POSE_INFO_LEGGED["H"]},
    {"id": "F", **POSE_INFO_LEGGED["F"]},
  ]
  schema["end_poses"] = [
    {"id": "Q", **POSE_INFO_LEGGED["Q"]},
    {"id": "H", **POSE_INFO_LEGGED["H"]},
    {"id": "F", **POSE_INFO_LEGGED["F"]},
  ]
  return motions, schema
