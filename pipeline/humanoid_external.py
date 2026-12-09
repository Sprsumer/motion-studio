"""Import curated external humanoid datasets into the studio format.

Currently supports:
  * MOSAIC G1 NPZ (BeyondMimic-style body/joint arrays, 50 Hz)
  * OmniRetarget G1 NPZ (qpos + fps)
  * PHUMA G1 NPY dictionaries

The source files live in ``external_motions/humanoid_external``.  Only
permissively licensed subsets are included: MOSAIC is CDLA-Permissive-2.0,
OmniRetarget is MIT, and PHUMA's HF release is Apache-2.0.  LAFAN1/SuperMimic
W&B artifacts are intentionally not bundled because the upstream LAFAN1 data
is CC BY-NC-ND.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from dataset_importer import _resample_sequence
from extra_robots import _hinge_info, _lowest_geom_z
from motion_io import _canonical_save, _entry

STUDIO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_ROOT = STUDIO_ROOT / "external_motions" / "humanoid_external"

G1_JOINT_ORDER = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Curated clips. Each entry is (source file, variant id, title, title_zh).
MOSAIC_CLIPS = [
  ("mosaic/g1_DA10_stageii.npz", "mosaic_optical_10", "MOSAIC Optical 10", "MOSAIC 光学动捕 10"),
  ("mosaic/g1_DA120_stageii.npz", "mosaic_optical_120", "MOSAIC Optical 120", "MOSAIC 光学动捕 120"),
  ("mosaic/g1_DA137_stageii.npz", "mosaic_optical_137", "MOSAIC Optical 137", "MOSAIC 光学动捕 137"),
  ("mosaic/g1_dance_rosbag2_20251210_112436_0_0_299.npz", "mosaic_dance", "MOSAIC Inertial Dance", "MOSAIC 惯性动捕舞蹈"),
  ("mosaic/g1_genmo_daily_activaties_0001.npz", "mosaic_daily_1", "MOSAIC Generated Daily 1", "MOSAIC 生成日常动作 1"),
]

EXTERNAL_SCHEMA_ENTRY = {
  "id": "datasets",
  "label": "Open datasets",
  "label_zh": "开源数据集",
  "variants": [
    {"id": variant, "label": title, "label_zh": title_zh}
    for _file, variant, title, title_zh in MOSAIC_CLIPS
  ],
}


def _map_joints(source: np.ndarray, source_order: list[str], target_names: list[str]) -> np.ndarray:
  src_idx = {name: i for i, name in enumerate(source_order)}
  out = np.zeros((source.shape[0], len(target_names)), dtype=np.float64)
  for j, name in enumerate(target_names):
    if name in src_idx:
      out[:, j] = source[:, src_idx[name]]
  return out


def _resample_if_needed(
  fps: float, root_pos: np.ndarray, root_quat: np.ndarray, joints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  if abs(fps - 50.0) < 1e-6:
    return root_pos, root_quat, joints
  return _resample_sequence(root_pos, root_quat, joints, fps, 50.0)


def _save_external(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  *,
  source_path: Path,
  variant: str,
  title: str,
  title_zh: str,
  source_label: str,
  category: str,
  category_zh: str,
  tags: list[str],
) -> dict[str, Any]:
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  names, qadrs, _vadrs, _ranges = _hinge_info(model)
  if source_path.suffix == ".npy":
    # PHUMA dictionary (G1 release): root_ori is xyzw.
    payload = np.load(source_path, allow_pickle=True).item()
    fps = float(np.asarray(payload["fps"]).reshape(-1)[0])
    root_pos = np.asarray(payload["root_trans"], dtype=np.float64)
    ori = np.asarray(payload["root_ori"], dtype=np.float64)
    root_quat = np.concatenate([ori[:, 3:4], ori[:, 0:3]], axis=1)
    joints = _map_joints(np.asarray(payload["dof_pos"], dtype=np.float64), G1_JOINT_ORDER, names)
  else:
    with np.load(source_path, allow_pickle=True) as d:
      if "joint_pos" in d and "body_pos_w" in d:
        # MOSAIC / BeyondMimic body arrays.
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        root_pos = np.asarray(d["body_pos_w"][:, 0, :], dtype=np.float64)
        root_quat = np.asarray(d["body_quat_w"][:, 0, :], dtype=np.float64)  # wxyz
        joints = _map_joints(np.asarray(d["joint_pos"], dtype=np.float64), G1_JOINT_ORDER, names)
      elif "qpos" in d:
        # OmniRetarget: [qw,qx,qy,qz,x,y,z, joints...].
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        qpos = np.asarray(d["qpos"], dtype=np.float64)
        root_quat = qpos[:, 0:4]
        root_pos = qpos[:, 4:7]
        joints = _map_joints(qpos[:, 7:36], G1_JOINT_ORDER, names)
      else:
        raise ValueError(f"Unsupported external motion: {source_path}")

  root_pos, root_quat, joints = _resample_if_needed(fps, root_pos, root_quat, joints)
  # Lift only frames that penetrate the floor; never pull an airborne frame down.
  corrections = np.zeros(len(root_pos), dtype=np.float64)
  for k in range(len(root_pos)):
    data.qpos[:] = 0.0
    data.qpos[0:3] = root_pos[k]
    data.qpos[3:7] = root_quat[k]
    for j, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(joints[k, j])
    mujoco.mj_forward(model, data)
    corrections[k] = max(0.0, -_lowest_geom_z(model, data))
  corrections = gaussian_filter1d(corrections, 1.0)
  root_pos[:, 2] += corrections
  for k in range(1, len(root_quat)):
    if float(np.dot(root_quat[k], root_quat[k - 1])) < 0.0:
      root_quat[k] *= -1.0
  out_path = motion_dir / f"{robot_id}_{variant}.npz"
  _canonical_save(out_path, names, root_pos, root_quat, joints, fps=50.0)
  frames = len(root_pos)
  return _entry(
    motion_id=f"{robot_id}_{variant}", title=title, title_zh=title_zh,
    summary=f"{source_label} reference motion, retargeted and converted to 50 Hz.",
    summary_zh=f"{source_label} 参考动作，重定向并转换为 50 Hz。",
    category=category, category_zh=category_zh, source=source_label,
    tags=["humanoid", "external-dataset", *tags, "50hz"],
    difficulty="medium",
    composer={"start": "stand", "motion": "datasets", "variant": variant, "end": "stand"},
    out_path=out_path, root_pos=root_pos, root_quat=root_quat, joint_pos=joints, fps=50.0,
    phases=[
      {"start_frame": 0, "end_frame": max(10, frames // 6), "label": "Start", "label_zh": "起始"},
      {"start_frame": max(10, frames // 6) + 1, "end_frame": frames - max(10, frames // 6) - 2,
       "label": title, "label_zh": title_zh},
      {"start_frame": frames - max(10, frames // 6) - 1, "end_frame": frames - 1,
       "label": "End", "label_zh": "结束"},
    ],
    schematic_frames=[0, frames // 4, frames // 2, 3 * frames // 4, frames - 1],
  )


def build_external_humanoid_motions(
  robot_id: str, xml_path: Path, motion_dir: Path,
) -> list[dict[str, Any]]:
  """Return curated MOSAIC G1 motions for the Unitree G1 catalog."""
  if robot_id != "unitree_g1":
    return []
  motions: list[dict[str, Any]] = []
  for rel, variant, title, title_zh in MOSAIC_CLIPS:
    path = EXTERNAL_ROOT / rel
    if not path.exists():
      continue
    motions.append(_save_external(
      robot_id, xml_path, motion_dir,
      source_path=path, variant=variant, title=title, title_zh=title_zh,
      source_label="MOSAIC G1 (CDLA-Permissive-2.0)",
      category="reference", category_zh="开源参考",
      tags=["mosaic", "motion-capture"],
    ))
  return motions
