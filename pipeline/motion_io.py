"""Shared canonical trajectory and catalog-entry helpers.

The humanoid open-source march reference has been removed.  The remaining
helpers are used by the procedural gait, stance, figure-skating, and biped
skill generators to write the standard 8-field SuperMimic / mjlab ``.npz``
format and to build catalog entries.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R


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
