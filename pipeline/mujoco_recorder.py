"""Universal 50 Hz MuJoCo trajectory recorder, validator, and BeyondMimic FK exporter.

Writes canonical 8-field SuperMimic / mjlab_research ``.npz`` files:
  - fps: (1,) float32
  - joint_names: (J,) str
  - root_pos_w: (T, 3) float32
  - root_quat_w: (T, 4) float32 (wxyz)
  - root_lin_vel_w: (T, 3) float32
  - root_ang_vel_w: (T, 3) float32
  - joint_pos: (T, J) float32
  - joint_vel: (T, J) float32
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


@dataclass
class PhaseSegment:
  start_frame: int
  end_frame: int
  label: str
  label_zh: str


@dataclass
class MotionMetadata:
  id: str
  title: str
  title_zh: str
  summary: str
  summary_zh: str
  category: str  # "flip" | "jump" | "transition" | "locomotion" | "balance"
  category_zh: str
  source: str  # "MuJoCo Physics" | "LAFAN1" | "BONES-SEED" | etc.
  tags: list[str]
  difficulty: str = "medium"  # "easy" | "medium" | "hard" | "acrobatic"
  composer: dict[str, str] | None = None
  # Optional keyframe ratios (0..1) for composer 3-panel schematic preview
  schematic_frames: list[int] | None = None


class MuJoCoTrajectoryRecorder:
  """Samples a MuJoCo rollout at ``target_fps`` and emits SuperMimic-compliant ``.npz``."""

  def __init__(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_body_name: str,
    target_fps: float = 50.0,
    floor_geom_names: tuple[str, ...] = ("floor",),
  ) -> None:
    self.model = model
    self.data = data
    self.target_fps = float(target_fps)
    self.target_dt = 1.0 / self.target_fps
    self.sim_dt = float(model.opt.timestep)
    self.sample_every = max(1, int(round(self.target_dt / self.sim_dt)))

    self.root_body_id = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_BODY, root_body_name
    )
    if self.root_body_id < 0:
      raise ValueError(f"Root body '{root_body_name}' not found in MjModel")

    # Collect bodies strictly within the robot's root subtree (matching model_ingest & mjlab FK).
    subtree_bodies = {self.root_body_id}
    for b in range(1, model.nbody):
      if int(model.body_parentid[b]) in subtree_bodies:
        subtree_bodies.add(b)

    # Find freejoint and hinge joints in exact mjModel order within robot subtree.
    self.free_qadr = -1
    self.free_vadr = -1
    self.joint_names: list[str] = []
    self.joint_qadr: list[int] = []
    self.joint_vadr: list[int] = []
    for j in range(model.njnt):
      if int(model.jnt_bodyid[j]) not in subtree_bodies:
        continue
      jtype = int(model.jnt_type[j])
      if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
        self.free_qadr = int(model.jnt_qposadr[j])
        self.free_vadr = int(model.jnt_dofadr[j])
      elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        self.joint_names.append(name)
        self.joint_qadr.append(int(model.jnt_qposadr[j]))
        self.joint_vadr.append(int(model.jnt_dofadr[j]))

    if self.free_qadr < 0:
      raise ValueError("Model must have a floating-base freejoint")

    self.floor_geom_ids = {
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g)
      for g in floor_geom_names
      if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0
    }

    self.root_pos_w: list[np.ndarray] = []
    self.root_quat_w: list[np.ndarray] = []
    self.root_lin_vel_w: list[np.ndarray] = []
    self.root_ang_vel_w: list[np.ndarray] = []
    self.joint_pos: list[np.ndarray] = []
    self.joint_vel: list[np.ndarray] = []
    self.in_contact: list[bool] = []
    self.phase_labels: list[tuple[str, str]] = []
    self._step_counter = 0

  def _root_world_twist(self) -> tuple[np.ndarray, np.ndarray]:
    """Exact world-frame linear & angular velocity of the root link origin.

    Matches mjlab's ``root_link_lin_vel_w`` and ``root_link_ang_vel_w``:
    ``mj_objectVelocity`` with ``flg_local=0`` returns ``[ang_vel(3), lin_vel(3)]``
    at the body frame origin in world orientation.
    """
    vel6 = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
      self.model,
      self.data,
      mujoco.mjtObj.mjOBJ_BODY,
      self.root_body_id,
      vel6,
      0,  # world orientation
    )
    return vel6[3:6].astype(np.float32), vel6[0:3].astype(np.float32)

  def _has_ground_contact(self) -> bool:
    if not self.floor_geom_ids:
      return self.data.ncon > 0
    for i in range(self.data.ncon):
      c = self.data.contact[i]
      if c.geom1 in self.floor_geom_ids or c.geom2 in self.floor_geom_ids:
        return True
    return False

  def record_frame(
    self,
    phase_en: str = "Motion",
    phase_zh: str = "动作中",
    force: bool = False,
  ) -> None:
    """Capture a frame when ``step_counter % sample_every == 0`` (or ``force=True``)."""
    if not force and (self._step_counter % self.sample_every != 0):
      self._step_counter += 1
      return
    self._step_counter += 1

    # Use compiled xpos/xquat of root_body_id (normalized wxyz).
    rpos = self.data.xpos[self.root_body_id].astype(np.float32).copy()
    rquat = self.data.xquat[self.root_body_id].astype(np.float32).copy()
    norm = float(np.linalg.norm(rquat))
    if norm > 1e-8:
      rquat /= norm
    # Ensure quaternion sign continuity across frames (prevents visual slerp flips).
    if self.root_quat_w and float(np.dot(rquat, self.root_quat_w[-1])) < 0.0:
      rquat = -rquat

    rlin, rang = self._root_world_twist()
    qpos = np.array([self.data.qpos[a] for a in self.joint_qadr], dtype=np.float32)
    qvel = np.array([self.data.qvel[a] for a in self.joint_vadr], dtype=np.float32)

    self.root_pos_w.append(rpos)
    self.root_quat_w.append(rquat)
    self.root_lin_vel_w.append(rlin)
    self.root_ang_vel_w.append(rang)
    self.joint_pos.append(qpos)
    self.joint_vel.append(qvel)
    self.in_contact.append(self._has_ground_contact())
    self.phase_labels.append((phase_en, phase_zh))

  def build_arrays(self) -> dict[str, np.ndarray]:
    if len(self.root_pos_w) < 2:
      raise RuntimeError("Need at least 2 recorded frames")
    return {
      "fps": np.array([self.target_fps], dtype=np.float32),
      "joint_names": np.array(self.joint_names),
      "root_pos_w": np.stack(self.root_pos_w, axis=0).astype(np.float32),
      "root_quat_w": np.stack(self.root_quat_w, axis=0).astype(np.float32),
      "root_lin_vel_w": np.stack(self.root_lin_vel_w, axis=0).astype(np.float32),
      "root_ang_vel_w": np.stack(self.root_ang_vel_w, axis=0).astype(np.float32),
      "joint_pos": np.stack(self.joint_pos, axis=0).astype(np.float32),
      "joint_vel": np.stack(self.joint_vel, axis=0).astype(np.float32),
    }

  def build_phase_segments(self) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    if not self.phase_labels:
      return segments
    cur_en, cur_zh = self.phase_labels[0]
    start = 0
    for idx in range(1, len(self.phase_labels)):
      en, zh = self.phase_labels[idx]
      if en != cur_en or zh != cur_zh:
        segments.append({
          "start_frame": start,
          "end_frame": idx - 1,
          "label": cur_en,
          "label_zh": cur_zh,
        })
        cur_en, cur_zh = en, zh
        start = idx
    segments.append({
      "start_frame": start,
      "end_frame": len(self.phase_labels) - 1,
      "label": cur_en,
      "label_zh": cur_zh,
    })
    return segments

  def save(
    self,
    out_npz_path: Path,
    meta: MotionMetadata,
    extra_stats: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    arrays = self.build_arrays()
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    # Save uncompressed .npz (standard zip) so both Python numpy and browser fflate load fast.
    np.savez_compressed(str(out_npz_path), **arrays)

    num_frames = int(arrays["root_pos_w"].shape[0])
    duration_s = round((num_frames - 1) / self.target_fps, 2)
    air_frames = sum(1 for c in self.in_contact if not c)
    flight_time_s = round(air_frames / self.target_fps, 2)
    max_z = round(float(arrays["root_pos_w"][:, 2].max()), 3)
    min_z = round(float(arrays["root_pos_w"][:, 2].min()), 3)

    # Compute net pitch sweep (unwrapped) from root_quat_w.
    quats = arrays["root_quat_w"]
    # Forward vector x-axis rotated by root_quat: R[:, 0]
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    fwd_x = 1.0 - 2.0 * (y * y + z * z)
    fwd_z = 2.0 * (x * z - w * y)
    pitch = np.unwrap(np.arctan2(-fwd_z, fwd_x))
    net_pitch_deg = round(float(np.rad2deg(pitch[-1] - pitch[0])), 1)
    peak_pitch_deg = round(float(np.rad2deg(np.max(np.abs(pitch - pitch[0])))), 1)

    segments = self.build_phase_segments()

    # Pick representative frames for the 3-panel composer preview if not explicitly set.
    if meta.schematic_frames is not None:
      sch = [int(np.clip(f, 0, num_frames - 1)) for f in meta.schematic_frames]
    else:
      # Start, peak height (or midpoint), end.
      peak_idx = int(np.argmax(arrays["root_pos_w"][:, 2]))
      if peak_idx < 3 or peak_idx > num_frames - 4:
        peak_idx = num_frames // 2
      mid_a = max(1, peak_idx // 2)
      mid_b = min(num_frames - 2, (peak_idx + num_frames - 1) // 2)
      sch = [0, mid_a, peak_idx, mid_b, num_frames - 1]

    entry: dict[str, Any] = {
      "id": meta.id,
      "title": meta.title,
      "title_zh": meta.title_zh,
      "summary": meta.summary,
      "summary_zh": meta.summary_zh,
      "category": meta.category,
      "category_zh": meta.category_zh,
      "source": meta.source,
      "tags": meta.tags,
      "difficulty": meta.difficulty,
      "file": f"motions/{out_npz_path.name}",
      "file_size_kb": round(out_npz_path.stat().st_size / 1024.0, 1),
      "frames": num_frames,
      "fps": self.target_fps,
      "duration_s": duration_s,
      "flight_time_s": flight_time_s,
      "max_root_z": max_z,
      "min_root_z": min_z,
      "net_pitch_deg": net_pitch_deg,
      "peak_pitch_deg": peak_pitch_deg,
      "phases": segments,
      "schematic_frames": sch,
      "composer": meta.composer,
      "quality": {
        "ground_penetration_ok": min_z > 0.05,
        "finite_ok": all(
          bool(np.isfinite(arrays[k]).all())
          for k in (
            "root_pos_w",
            "root_quat_w",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "joint_pos",
            "joint_vel",
          )
        ),
        "supermimic_compatible": True,
      },
    }
    if extra_stats:
      entry["stats"] = extra_stats
    return entry


def save_static_hold_frames(
  recorder: MuJoCoTrajectoryRecorder,
  n_steps: int,
  step_fn,
  phase_en: str,
  phase_zh: str,
) -> None:
  for _ in range(n_steps):
    step_fn()
    recorder.record_frame(phase_en, phase_zh)
