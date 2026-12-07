"""Import external public robot motion datasets into canonical SuperMimic 8-field .npz.

Supports:
  1. External CSV files: columns [x, y, z, qx, qy, qz, qw, q_1..q_J]
  2. BeyondMimic / mjlab legacy .npz files (with body_pos_w / body_quat_w)
  3. OmniRetarget .npz files (with fps + qpos [root_pos(3), root_quat(4), q_joints(J)])
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _finite_diff_lin(arr: np.ndarray, dt: float) -> np.ndarray:
  return np.gradient(arr, dt, axis=0).astype(np.float32)


def _finite_diff_ang_vel_world(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
  """World-frame angular velocity from a sequence of wxyz unit quaternions."""
  n = quats_wxyz.shape[0]
  if n < 2:
    return np.zeros((n, 3), dtype=np.float32)
  # scipy expects xyzw
  xyzw = quats_wxyz[:, [1, 2, 3, 0]]
  rots = Rotation.from_quat(xyzw)
  if n == 2:
    rv = (rots[1] * rots[0].inv()).as_rotvec() / dt
    return np.stack([rv, rv], axis=0).astype(np.float32)
  rel = rots[2:] * rots[:-2].inv()
  omega = rel.as_rotvec() / (2.0 * dt)
  return np.concatenate([omega[:1], omega, omega[-1:]], axis=0).astype(np.float32)


def _resample_sequence(
  root_pos: np.ndarray,
  root_quat_wxyz: np.ndarray,
  joint_pos: np.ndarray,
  input_fps: float,
  output_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  if abs(input_fps - output_fps) < 1e-4:
    return (
      root_pos.astype(np.float32),
      root_quat_wxyz.astype(np.float32),
      joint_pos.astype(np.float32),
    )
  n_in = root_pos.shape[0]
  duration = (n_in - 1) / input_fps
  t_in = np.linspace(0.0, duration, n_in)
  n_out = int(math.floor(duration * output_fps + 1e-6)) + 1
  t_out = np.linspace(0.0, duration, n_out)

  rp_out = np.stack([np.interp(t_out, t_in, root_pos[:, i]) for i in range(3)], axis=-1)
  jp_out = np.stack(
    [np.interp(t_out, t_in, joint_pos[:, i]) for i in range(joint_pos.shape[1])],
    axis=-1,
  )
  slerp = Slerp(t_in, Rotation.from_quat(root_quat_wxyz[:, [1, 2, 3, 0]]))
  rq_xyzw = slerp(t_out).as_quat()
  rq_wxyz = rq_xyzw[:, [3, 0, 1, 2]]
  return (
    rp_out.astype(np.float32),
    rq_wxyz.astype(np.float32),
    jp_out.astype(np.float32),
  )


def import_csv_to_canonical_npz(
  csv_path: Path,
  out_npz_path: Path,
  joint_names: list[str],
  input_fps: float = 30.0,
  output_fps: float = 50.0,
) -> Path:
  """Convert an external CSV into canonical 8-field SuperMimic .npz."""
  raw = np.loadtxt(str(csv_path), delimiter=",", dtype=np.float64)
  expected_cols = 7 + len(joint_names)
  if raw.ndim != 2 or raw.shape[1] != expected_cols:
    raise ValueError(
      f"{csv_path}: expected {expected_cols} columns, got shape {raw.shape}"
    )
  root_pos = raw[:, 0:3]
  # CSV stores xyzw -> convert to wxyz
  root_quat_wxyz = raw[:, [6, 3, 4, 5]]
  joint_pos = raw[:, 7:]

  rp, rq, jp = _resample_sequence(
    root_pos, root_quat_wxyz, joint_pos, input_fps, output_fps
  )
  dt = 1.0 / output_fps
  out_npz_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    str(out_npz_path),
    fps=np.array([output_fps], dtype=np.float32),
    joint_names=np.array(joint_names),
    root_pos_w=rp,
    root_quat_w=rq,
    root_lin_vel_w=_finite_diff_lin(rp, dt),
    root_ang_vel_w=_finite_diff_ang_vel_world(rq, dt),
    joint_pos=jp,
    joint_vel=_finite_diff_lin(jp, dt),
  )
  return out_npz_path


def import_legacy_npz_to_canonical(
  in_npz_path: Path,
  out_npz_path: Path,
  joint_names: list[str],
  output_fps: float = 50.0,
) -> Path:
  """Convert BeyondMimic or OmniRetarget .npz into canonical 8-field SuperMimic .npz."""
  with np.load(str(in_npz_path)) as data:
    fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else output_fps
    if "root_pos_w" in data.files and "joint_pos" in data.files:
      rp = data["root_pos_w"].astype(np.float32)
      rq = data["root_quat_w"].astype(np.float32)
      jp = data["joint_pos"].astype(np.float32)
    elif "body_pos_w" in data.files and "joint_pos" in data.files:
      rp = data["body_pos_w"][:, 0, :].astype(np.float32)
      rq = data["body_quat_w"][:, 0, :].astype(np.float32)
      jp = data["joint_pos"].astype(np.float32)
    elif "qpos" in data.files:
      qpos = data["qpos"].astype(np.float32)
      rp = qpos[:, 0:3]
      rq = qpos[:, 3:7]
      jp = qpos[:, 7:]
    else:
      raise ValueError(f"{in_npz_path}: unsupported keys {data.files}")

  rp, rq, jp = _resample_sequence(rp, rq, jp, fps, output_fps)
  dt = 1.0 / output_fps
  out_npz_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    str(out_npz_path),
    fps=np.array([output_fps], dtype=np.float32),
    joint_names=np.array(joint_names),
    root_pos_w=rp,
    root_quat_w=rq,
    root_lin_vel_w=_finite_diff_lin(rp, dt),
    root_ang_vel_w=_finite_diff_ang_vel_world(rq, dt),
    joint_pos=jp,
    joint_vel=_finite_diff_lin(jp, dt),
  )
  return out_npz_path


def main() -> None:
  ap = argparse.ArgumentParser(description="Convert external motion file to SuperMimic .npz")
  ap.add_argument("input", type=Path)
  ap.add_argument("output", type=Path)
  ap.add_argument("--robot-json", type=Path, required=True)
  ap.add_argument("--input-fps", type=float, default=30.0)
  ap.add_argument("--output-fps", type=float, default=50.0)
  args = ap.parse_args()

  import json

  robot = json.loads(args.robot_json.read_text())
  joint_names = robot["joint_names"]
  if args.input.suffix.lower() == ".csv":
    import_csv_to_canonical_npz(
      args.input, args.output, joint_names, args.input_fps, args.output_fps
    )
  else:
    import_legacy_npz_to_canonical(
      args.input, args.output, joint_names, args.output_fps
    )
  print(f"Converted {args.input} -> {args.output}")


if __name__ == "__main__":
  main()
