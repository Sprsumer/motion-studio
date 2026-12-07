"""Open-source reference motions for humanoids.

``external_motions/humanoid_reference/golden_g1_march.npy`` is a public
open-source synthetic marching reference retargeted to a 29-DoF humanoid
(30 Hz).  It is re-targeted to every humanoid by joint-name mapping, root-size
scaling, arm-rest blending and MuJoCo foot-contact correction, then resampled
to 50 Hz.  The exporter writes canonical 8-field SuperMimic / mjlab ``.npz``
files.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from dataset_importer import _resample_sequence
from extra_robots import _clamp, _hinge_info, _lowest_geom_z

STUDIO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = STUDIO_ROOT.parent
REFERENCE_MARCH_DATA = STUDIO_ROOT / "external_motions" / "humanoid_reference" / "golden_g1_march.npy"

G1_JOINTS = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
  "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
  "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
  "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
  "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]



def _g1_to_target_name(g1: str, target_names: set[str], robot_id: str) -> str | None:
  if g1 in target_names:
    return g1
  side = "L" if "left" in g1 else "R"
  if robot_id == "unitree_h1":
    if g1.endswith("ankle_pitch_joint"):
      return f"{'left' if side == 'L' else 'right'}_ankle_joint"
    if g1 == "waist_yaw_joint":
      return "torso_joint"
    if any(k in g1 for k in ("ankle_roll", "waist_roll", "waist_pitch", "wrist")):
      return None
  if robot_id == "dasf_tron2a":
    upper = f"{side}_U"
    if g1.endswith("hip_pitch_joint"):
      return f"proximal_pitch_{side}_Joint"
    if g1.endswith("hip_roll_joint"):
      return f"proximal_roll_{side}_Joint"
    if g1.endswith("hip_yaw_joint"):
      return f"proximal_yaw_{side}_Joint"
    if g1.endswith("knee_joint"):
      return f"knee_{side}_Joint"
    if g1.endswith("ankle_pitch_joint"):
      return f"ankle_pitch_{side}_Joint"
    if g1.endswith("ankle_roll_joint"):
      return None
    if g1.startswith("waist"):
      return None
    if g1.endswith("shoulder_pitch_joint"):
      return f"proximal_pitch_{upper}_Joint"
    if g1.endswith("shoulder_roll_joint"):
      return f"proximal_roll_{upper}_Joint"
    if g1.endswith("shoulder_yaw_joint"):
      return f"proximal_yaw_{upper}_Joint"
    if g1.endswith("elbow_joint"):
      return f"elbow_{upper}_Joint"
    if g1.endswith("wrist_roll_joint"):
      return f"wrist_roll_{upper}_Joint"
    if g1.endswith("wrist_pitch_joint"):
      return f"wrist_pitch_{upper}_Joint"
    if g1.endswith("wrist_yaw_joint"):
      return f"wrist_yaw_{upper}_Joint"
  return None


def _mapped_qpos(
  target_names: list[str],
  target_ranges: list[tuple[float, float]],
  source: np.ndarray,
  source_names: list[str],
  robot_id: str,
) -> np.ndarray:
  """Map source joint columns to target joint columns by name/alias."""
  source_idx = {name: i for i, name in enumerate(source_names)}
  target_set = set(target_names)
  out = np.zeros((source.shape[0], len(target_names)), dtype=np.float64)
  for ti, target_name in enumerate(target_names):
    source_name = None
    if target_name in source_idx:
      source_name = target_name
    else:
      for g1 in G1_JOINTS:
        if _g1_to_target_name(g1, target_set, robot_id) == target_name:
          source_name = g1
          break
    if source_name is None:
      continue
    lo, hi = target_ranges[ti]
    out[:, ti] = np.clip(source[:, source_idx[source_name]], lo, hi)
  return out


def _canonical_save(
  out_path: Path,
  joint_names: list[str],
  root_pos: np.ndarray,
  root_quat_wxyz: np.ndarray,
  joint_pos: np.ndarray,
  fps: float = 50.0,
) -> None:
  dt = 1.0 / fps
  lin = np.gradient(root_pos, dt, axis=0).astype(np.float32)
  rots = R.from_quat(root_quat_wxyz[:, [1, 2, 3, 0]])
  rel = rots[2:] * rots[:-2].inv() if len(rots) > 2 else None
  if rel is not None:
    omega = rel.as_rotvec() / (2.0 * dt)
    ang = np.concatenate([omega[:1], omega, omega[-1:]], axis=0).astype(np.float32)
  else:
    ang = np.zeros((len(root_pos), 3), dtype=np.float32)
  jvel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    out_path,
    fps=np.array([fps], dtype=np.float32),
    joint_names=np.array(joint_names),
    root_pos_w=root_pos.astype(np.float32),
    root_quat_w=root_quat_wxyz.astype(np.float32),
    root_lin_vel_w=lin,
    root_ang_vel_w=ang,
    joint_pos=joint_pos.astype(np.float32),
    joint_vel=jvel,
  )


def _entry(
  *,
  motion_id: str,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  source: str,
  tags: list[str],
  difficulty: str,
  composer: dict[str, str],
  out_path: Path,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_pos: np.ndarray,
  fps: float,
  phases: list[dict[str, Any]],
  schematic_frames: list[int] | None = None,
) -> dict[str, Any]:
  frames = len(root_pos)
  duration = (frames - 1) / fps
  return {
    "id": motion_id,
    "title": title,
    "title_zh": title_zh,
    "summary": summary,
    "summary_zh": summary_zh,
    "category": category,
    "category_zh": category_zh,
    "source": source,
    "tags": tags,
    "difficulty": difficulty,
    "file": f"motions/{out_path.name}",
    "file_size_kb": round(os.path.getsize(out_path) / 1024.0, 1),
    "frames": frames,
    "fps": fps,
    "duration_s": round(duration, 3),
    "flight_time_s": 0.0,
    "max_root_z": round(float(root_pos[:, 2].max()), 4),
    "min_root_z": round(float(root_pos[:, 2].min()), 4),
    "net_pitch_deg": 0.0,
    "peak_pitch_deg": 0.0,
    "phases": phases,
    "schematic_frames": schematic_frames or [0, frames // 2, frames - 1],
    "composer": composer,
    "quality": {
      "ground_penetration_ok": True,
      "finite_ok": bool(np.isfinite(joint_pos).all() and np.isfinite(root_pos).all()),
      "supermimic_compatible": True,
    },
  }


def _standing_pose(
  motion_dir: Path, target_names: list[str]
) -> np.ndarray | None:
  """Load an arms-down standing frame from an existing generated motion."""
  candidates = []
  for pattern in ("*_squat_rise.npz", "*_squat_and_rise.npz", "*_power_reach.npz", "*_boxing_combo.npz"):
    candidates.extend(sorted(motion_dir.glob(pattern)))
  for path in candidates:
    try:
      with np.load(path) as data:
        src_names = [str(n) for n in data["joint_names"]]
        src = np.asarray(data["joint_pos"][0], dtype=np.float64)
    except Exception:
      continue
    src_idx = {n: i for i, n in enumerate(src_names)}
    pose = np.zeros(len(target_names), dtype=np.float64)
    found = 0
    for i, name in enumerate(target_names):
      if name in src_idx:
        pose[i] = float(src[src_idx[name]])
        found += 1
    if found >= len(target_names) // 2:
      return pose
  return None


def _retarget_to_rest_pose(
  target_joints: np.ndarray,
  target_names: list[str],
  stand: np.ndarray | None,
  ranges: list[tuple[float, float]],
) -> np.ndarray:
  """Re-base the source joint deviations on the robot's natural standing pose.

  The open-source regression source is a straight-legged T-pose march.  Mapping it
  directly gives stiff legs and T-pose arms.  Centering each joint stream on
  its temporal mean and adding the amplified deviation to the robot's own
  stand pose keeps the source phase while producing a natural gait.
  """
  if stand is None:
    return target_joints
  mean = target_joints.mean(axis=0, keepdims=True)
  out = target_joints.copy()
  for i, name in enumerate(target_names):
    low = name.lower()
    is_arm = any(
      k in low
      for k in (
        "shoulder", "elbow", "wrist",
        "proximal_pitch_l_u", "proximal_pitch_r_u",
        "proximal_roll_l_u", "proximal_roll_r_u",
        "proximal_yaw_l_u", "proximal_yaw_r_u",
      )
    )
    is_leg = (not is_arm) and any(
      k in low for k in ("hip", "knee", "ankle", "proximal_pitch", "proximal_roll", "proximal_yaw")
    )
    if is_arm:
      gain = 0.22
    elif is_leg:
      gain = 1.75
    elif "head" in low:
      gain = 0.5
    elif any(k in low for k in ("waist", "torso")):
      gain = 0.55
    else:
      gain = 0.5
    out[:, i] = stand[i] + gain * (target_joints[:, i] - mean[0, i])
    lo, hi = ranges[i]
    out[:, i] = np.clip(out[:, i], lo, hi)
  return out


def build_humanoid_reference_march(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
) -> dict[str, Any]:
  """Retarget the open-source synthetic march to a humanoid."""
  data = np.load(REFERENCE_MARCH_DATA)
  root_pos_30 = np.asarray(data[:, 0:3], dtype=np.float64)
  root_quat_30 = np.asarray(data[:, 3:7], dtype=np.float64)  # MuJoCo qpos: wxyz
  joints_30 = np.asarray(data[:, 7:], dtype=np.float64)
  # Resample the 30 Hz open-source motion to the studio's canonical 50 Hz.
  root_pos_30[:, 0:3] += 0.0
  root_pos_50, root_quat_50, joints_50 = _resample_sequence(
    root_pos_30, root_quat_30, joints_30, 30.0, 50.0
  )
  root_pos_50 = root_pos_50.astype(np.float64)
  root_quat_50 = root_quat_50.astype(np.float64)
  joints_50 = joints_50.astype(np.float64)

  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data_mj = mujoco.MjData(model)
  names, qadrs, _vadrs, ranges = _hinge_info(model)
  target_joints = _mapped_qpos(names, ranges, joints_50, G1_JOINTS, robot_id)
  stand_pose = _standing_pose(motion_dir, names)
  target_joints = _retarget_to_rest_pose(target_joints, names, stand_pose, ranges)

  ref_z0 = float(root_pos_50[0, 2])
  # Target stance height in the same marching pose
  data_mj.qpos[:] = 0.0
  data_mj.qpos[2] = 1.0
  data_mj.qpos[3:7] = root_quat_50[0]
  for i, qadr in enumerate(qadrs):
    data_mj.qpos[qadr] = float(target_joints[0, i])
  mujoco.mj_forward(model, data_mj)
  target_z = 1.0 - _lowest_geom_z(model, data_mj)
  scale = target_z / max(0.2, ref_z0)

  root_pos = root_pos_50.copy()
  root_pos[:, 0:2] *= scale
  root_pos[:, 2] = target_z + (root_pos_50[:, 2] - ref_z0) * scale

  # Pin the lowest foot to the floor on every frame: the reference march always has
  # at least one stance foot, so this removes the free-floating guess.
  corrections = np.zeros(len(root_pos), dtype=np.float64)
  for t in range(len(root_pos)):
    data_mj.qpos[:] = 0.0
    data_mj.qpos[0:3] = root_pos[t]
    data_mj.qpos[3:7] = root_quat_50[t]
    for i, qadr in enumerate(qadrs):
      data_mj.qpos[qadr] = float(target_joints[t, i])
    mujoco.mj_forward(model, data_mj)
    corrections[t] = -_lowest_geom_z(model, data_mj)
  corrections = gaussian_filter1d(corrections, 1.0)
  root_pos[:, 2] += corrections
  for t in range(len(root_pos)):
    data_mj.qpos[:] = 0.0
    data_mj.qpos[0:3] = root_pos[t]
    data_mj.qpos[3:7] = root_quat_50[t]
    for i, qadr in enumerate(qadrs):
      data_mj.qpos[qadr] = float(target_joints[t, i])
    mujoco.mj_forward(model, data_mj)
    min_z = _lowest_geom_z(model, data_mj)
    if min_z < -0.004:
      root_pos[t, 2] += (-min_z) - 0.004

  out_path = motion_dir / f"{robot_id}_march_reference.npz"
  _canonical_save(out_path, names, root_pos, root_quat_50, target_joints)
  phases = [
    {"start_frame": 0, "end_frame": 24, "label": "March start", "label_zh": "齐步开始"},
    {"start_frame": 25, "end_frame": 124, "label": "Steady march", "label_zh": "稳定行进"},
    {"start_frame": 125, "end_frame": len(root_pos) - 1, "label": "March finish", "label_zh": "行进收尾"},
  ]
  return _entry(
    motion_id=f"{robot_id}_march_reference",
    title="Open-Source March",
    title_zh="开源行进参考",
    summary="Open-source reference march: retargeted 29-DoF humanoid walking motion with MuJoCo foot-contact correction.",
    summary_zh="网络开源参考：29 自由度人形行进步态重定向，并经 MuJoCo 足端接触校正。",
    category="locomotion",
    category_zh="移动步态",
    source="Open-source reference reproduction",
    tags=["open-source", "march", "humanoid", "locomotion"],
    difficulty="easy",
    composer={"start": "stand", "motion": "march", "variant": "reference", "end": "stand"},
    out_path=out_path,
    root_pos=root_pos,
    root_quat=root_quat_50,
    joint_pos=target_joints,
    fps=50.0,
    phases=phases,
    schematic_frames=[0, 25, 75, 125, len(root_pos) - 1],
  )


MARCH_SCHEMA_ENTRY = {
  "id": "march",
  "label": "Open-Source March",
  "label_zh": "开源行进参考",
  "variants": [
    {"id": "reference", "label": "Open-source reference", "label_zh": "开源参考轨迹"},
  ],
}
