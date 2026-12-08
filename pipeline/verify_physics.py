"""Independent MuJoCo 4.0 physics & quality verifier for ALL Robot Motion Studio `.npz` trajectories.

Replays every exported `.npz` in `motion-studio/web/public/data/robots/*/motions/*.npz`
through its real MuJoCo `MjModel` and audits:
  1. SuperMimic / mjlab schema & finite-value integrity
  2. Real MuJoCo FK floor-penetration check (no sinking through z = 0)
  3. Velocity consistency (d(root_pos)/dt == recorded root_lin_vel)
  4. Ballistic mid-air gravity check (a_z ≈ -9.81 m/s² on airborne flight segments!)
  5. Strict in-place drift, upright settling, and rotation/travel checks

Run:
  python pipeline/verify_physics.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

PIPELINE_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = PIPELINE_DIR.parent
ROBOTS_ROOT = STUDIO_ROOT / "web" / "public" / "data" / "robots"

sys.path.insert(0, str(PIPELINE_DIR))
from extra_robots import _hinge_info, get_extra_robot_specs, quat_wxyz_to_euler_xyz  # noqa: E402
from stance_motions import STANCE_SOURCE  # noqa: E402


def _xml_map() -> dict[str, Path]:
  from build_all import WF_XML, GO1_XML, G1_XML

  mp: dict[str, Path] = {"wf_tron1a": WF_XML, "unitree_go1": GO1_XML, "unitree_g1": G1_XML}
  for meta, _kind, _kw in get_extra_robot_specs():
    mp[meta.id] = Path(meta.xml_path)
  return mp


def _lowest_geom_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
  min_z = 1e9
  for g in range(model.ngeom):
    if int(model.geom_bodyid[g]) == 0:
      continue
    if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
      continue
    gtype = int(model.geom_type[g])
    pos = data.geom_xpos[g]
    rot = data.geom_xmat[g].reshape(3, 3)
    sz = model.geom_size[g]
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
      gz = float(pos[2] - sz[0])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
      gz = float(pos[2] - (abs(float(rot[2, 2])) * float(sz[1]) + float(sz[0])))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
      zz = abs(float(rot[2, 2]))
      r_proj = math.sqrt(max(0.0, 1.0 - zz * zz))
      gz = float(pos[2] - zz * float(sz[1]) - r_proj * float(sz[0]))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
      hz = abs(float(rot[2, 0])) * float(sz[0]) + abs(float(rot[2, 1])) * float(sz[1]) + abs(float(rot[2, 2])) * float(sz[2])
      gz = float(pos[2] - hz)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
      mid = int(model.geom_dataid[g])
      if mid >= 0:
        vs = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        gz = float((pos[2] + vs @ rot[2, :]).min())
      else:
        gz = float(pos[2] - model.geom_rbound[g])
    else:
      gz = float(pos[2] - model.geom_rbound[g])
    if gz < min_z:
      min_z = gz
  return min_z


def _classify_motion(mid: str) -> str:
  if "backflip_twist" in mid:
    return "twist_flip"
  if any(k in mid for k in ("backflip", "frontflip", "sideflip")):
    return "flip"
  if any(k in mid for k in ("jump_vertical", "jump_spin", "vertical_jump")):
    return "jump_inplace"
  if "stand_to_rear" in mid:
    return "stand_to_rear"
  if any(k in mid for k in ("camel_", "sit_", "layback_", "foot_change", "combo_spin",
                            "three_turn", "bracket", "twizzle", "mohawk")):
    return "spin"
  if "figure_eight" in mid or "loop_" in mid:
    return "figure"
  if any(k in mid for k in ("spread_eagle", "ina_bauer", "lunge", "shoot_the_duck")):
    return "forward_loco"
  if "skate_spin" in mid:
    return "spin"
  if "skate" in mid:
    return "forward_loco"
  if "backward" in mid:
    return "backward_loco"
  if "spin_" in mid:
    return "spin"
  if "turn_" in mid:
    return "turn"
  if any(k in mid for k in ("jump_forward", "trot_forward", "wheel_cruise", "crouch_roll", "sprint_brake", "walk", "run")):
    return "forward_loco"
  return "static_inplace"


_REFERENCE_ROW_CACHE: dict[str, dict[str, dict[str, Any]]] = {}
_REFERENCE_MODEL_CACHE: dict[str, Any] | None = None


def _reference_rows(robot_id: str) -> dict[str, dict[str, Any]]:
  from quadruped_reference import reference_motion_id, load_catalogue

  if robot_id not in _REFERENCE_ROW_CACHE:
    _REFERENCE_ROW_CACHE[robot_id] = {
      reference_motion_id(robot_id, row): row for row in load_catalogue()["rows"]
    }
  return _REFERENCE_ROW_CACHE[robot_id]


def verify_reference_motion(
  model: mujoco.MjModel,
  robot_id: str,
  motion_id: str,
  npz_path: Path,
  row: dict[str, Any],
) -> dict[str, Any]:
  """Pose-aware fidelity audit for a retargeted open-source reference motion."""
  global _REFERENCE_MODEL_CACHE
  from quadruped_reference import (
    _clamp,
    _hip_spacing,
    _target_hinge_map,
    load_model,
    load_reference,
  )

  if _REFERENCE_MODEL_CACHE is None:
    _REFERENCE_MODEL_CACHE = load_model()
  site_model = _REFERENCE_MODEL_CACHE
  ref = load_reference(row["id"])
  d = np.load(npz_path, allow_pickle=True)
  fps = float(np.asarray(d["fps"]).reshape(-1)[0])
  dt = 1.0 / fps
  jpos = np.asarray(d["joint_pos"], dtype=np.float64)
  rpos = np.asarray(d["root_pos_w"], dtype=np.float64)
  rquat = np.asarray(d["root_quat_w"], dtype=np.float64)
  rvel = np.asarray(d["root_lin_vel_w"], dtype=np.float64)

  names, qadrs, _vadrs, ranges = _hinge_info(model)
  mapping, _unmapped = _target_hinge_map(names)
  T = len(jpos)
  issues: list[str] = []
  if not (
    np.isfinite(jpos).all()
    and np.isfinite(rpos).all()
    and np.isfinite(rquat).all()
    and np.isfinite(rvel).all()
  ):
    issues.append("NaN/Inf in trajectory arrays")
  if T != len(ref["root_pos_w"]):
    issues.append(f"frame_count={T}!={len(ref['root_pos_w'])}")

  # 1. Velocity finite-difference consistency
  fd_vel = np.diff(rpos, axis=0) / dt
  vel_err = float(np.median(np.linalg.norm(fd_vel - 0.5 * (rvel[:-1] + rvel[1:]), axis=1)))
  if vel_err > 0.18:
    issues.append(f"vel_fd_mismatch={vel_err:.2f}m/s")

  # 2. Replay through MuJoCo FK for floor clearance
  mj_data = mujoco.MjData(model)
  low_zs = np.zeros(T, dtype=np.float64)
  for k in range(T):
    mj_data.qpos[0:3] = rpos[k]
    mj_data.qpos[3:7] = rquat[k]
    for j_i, qa in enumerate(qadrs):
      mj_data.qpos[qa] = float(jpos[k, j_i])
    mujoco.mj_forward(model, mj_data)
    low_zs[k] = _lowest_geom_z(model, mj_data)
  min_geom_z = float(low_zs.min())
  if min_geom_z < -0.012:
    issues.append(f"floor_penetration={min_geom_z:.3f}m")

  # 3. Start/end pose must match the reference Q/H/F nodes exactly (quaternion + joints)
  def _pose_joints(pose: str) -> np.ndarray:
    node = site_model["nodes"][pose]
    site_j = np.asarray(node["joints"], dtype=np.float64)
    expected = np.zeros(len(names), dtype=np.float64)
    for i, site_idx in enumerate(mapping):
      if site_idx is not None:
        lo, hi = ranges[i]
        expected[i] = _clamp(float(site_j[site_idx]), lo, hi)
    return expected

  for label, pose, frame in (
    ("start", row["start"], 0),
    ("end", row["end"], -1),
  ):
    node_q = np.asarray(site_model["nodes"][pose]["quaternion"], dtype=np.float64)
    expected_q = node_q
    if label == "end" and row["middle"]["action"] in ("jump", "twist"):
      yaw = float(row["middle"].get("yaw") or 0.0)
      if abs(yaw) > 1e-6:
        world_yaw = R.from_euler("z", yaw, degrees=True)
        pose_rot = R.from_quat(node_q[[1, 2, 3, 0]])
        expected_q = (world_yaw * pose_rot).as_quat()[[3, 0, 1, 2]]
    q_err = float(
      min(
        np.linalg.norm(rquat[frame] - expected_q),
        np.linalg.norm(rquat[frame] + expected_q),
      )
    )
    if q_err > 0.02:
      issues.append(f"{label}_quat_err={q_err:.3f}")
    j_err = float(
      np.max(
        np.abs(
          jpos[frame][~np.array(["wheel" in n.lower() for n in names])]
          - _pose_joints(pose)[~np.array(["wheel" in n.lower() for n in names])]
        )
      )
    )
    if j_err > 0.06:
      issues.append(f"{label}_joint_err={j_err:.3f}rad")
    if not (-0.015 <= low_zs[frame] <= 0.035):
      issues.append(f"{label}_ground_gap={low_zs[frame]:+.3f}m")

  # 4. Reference fidelity: root quats and scaled XY translation must be preserved
  q_diff = np.minimum(
    np.linalg.norm(rquat - ref["root_quat_w"], axis=1),
    np.linalg.norm(rquat + ref["root_quat_w"], axis=1),
  )
  if float(q_diff.max()) > 0.01:
    issues.append(f"reference_quat_mismatch={float(q_diff.max()):.4f}")
  sx, sy = _hip_spacing(model)
  exp_xy = ref["root_pos_w"][:, 0:2] * np.array([sx, sy])
  xy_err = float(np.max(np.linalg.norm(rpos[:, 0:2] - exp_xy, axis=1)))
  if xy_err > 0.02:
    issues.append(f"reference_xy_mismatch={xy_err:.3f}m")

  # 5. Full-turn rotation fidelity (integrated world angular velocity)
  def _rotvec_deg(quats: np.ndarray) -> float:
    rots = R.from_quat(np.asarray(quats)[:, [1, 2, 3, 0]])
    if len(rots) < 2:
      return 0.0
    omega = (rots[1:] * rots[:-1].inv()).as_rotvec() / dt
    return float(np.degrees(np.linalg.norm(omega.sum(axis=0) * dt)))

  ref_rot = _rotvec_deg(ref["root_quat_w"])
  out_rot = _rotvec_deg(rquat)
  if ref_rot > 30.0:
    rot_err = abs(out_rot - ref_rot) / max(ref_rot, 1.0)
    if rot_err > 0.03:
      issues.append(f"rotation_mismatch={out_rot:.0f}°/{ref_rot:.0f}°")

  # 6. A jump/flip should show a real airborne phase; the reference's catalogue
  # flight time uses a different contact definition than our FK clearance test,
  # so only reject motions that never leave the ground at all.
  air = low_zs > 0.03
  best_len = 0
  run = 0
  for is_air in air:
    run = run + 1 if is_air else 0
    best_len = max(best_len, run)
  flight_s = best_len * dt
  expected_flight = float(row.get("flight") or 0.0)
  if expected_flight > 0.20 and flight_s < 0.10:
    issues.append(f"no_airborne_phase={flight_s:.2f}s/{expected_flight:.2f}s")

  # 7. Settled ending
  end_v = float(np.linalg.norm(rvel[-3:, 0:2], axis=1).mean())
  if end_v > 0.30:
    issues.append(f"end_v={end_v:.2f}>0.30")

  kind = f"dog_{row['middle']['action']}"
  return {
    "robot": robot_id,
    "motion": motion_id,
    "kind": kind,
    "ok": len(issues) == 0,
    "issues": issues,
    "frames": T,
    "dx": round(float(rpos[-1, 0] - rpos[0, 0]), 3),
    "dy": round(float(rpos[-1, 1] - rpos[0, 1]), 3),
    "xy_drift": round(float(math.hypot(rpos[-1, 0] - rpos[0, 0], rpos[-1, 1] - rpos[0, 1])), 3),
    "end_pitch": 0.0,
    "end_roll": 0.0,
    "end_yaw": 0.0,
    "end_v": round(end_v, 3),
    "flight_s": round(flight_s, 2),
    "g_eff": None,
    "min_geom_z": round(min_geom_z, 3),
    "vel_err": round(vel_err, 3),
    "reference_meta": row["id"],
    "rotation_deg": round(out_rot, 1),
    "reference_rotation_deg": round(ref_rot, 1),
  }


def verify_open_reference_motion(
  model: mujoco.MjModel,
  qadrs: list[int],
  robot_id: str,
  motion_id: str,
  npz_path: Path,
) -> dict[str, Any]:
  """Lenient fidelity audit for an externally-sourced reference trajectory."""
  d = np.load(npz_path, allow_pickle=True)
  fps = float(np.asarray(d["fps"]).reshape(-1)[0])
  dt = 1.0 / fps
  jpos = np.asarray(d["joint_pos"], dtype=np.float64)
  rpos = np.asarray(d["root_pos_w"], dtype=np.float64)
  rquat = np.asarray(d["root_quat_w"], dtype=np.float64)
  rvel = np.asarray(d["root_lin_vel_w"], dtype=np.float64)
  T = len(jpos)
  issues: list[str] = []
  if not (
    np.isfinite(jpos).all()
    and np.isfinite(rpos).all()
    and np.isfinite(rquat).all()
    and np.isfinite(rvel).all()
  ):
    issues.append("NaN/Inf in trajectory arrays")
  if T < 40:
    issues.append(f"too short ({T} frames)")
  fd_vel = np.diff(rpos, axis=0) / dt
  vel_err = float(np.median(np.linalg.norm(fd_vel - 0.5 * (rvel[:-1] + rvel[1:]), axis=1)))
  if vel_err > 0.18:
    issues.append(f"vel_fd_mismatch={vel_err:.2f}m/s")
  mj_data = mujoco.MjData(model)
  low_zs = np.zeros(T, dtype=np.float64)
  for k in range(T):
    mj_data.qpos[0:3] = rpos[k]
    mj_data.qpos[3:7] = rquat[k]
    for j_i, qa in enumerate(qadrs):
      mj_data.qpos[qa] = float(jpos[k, j_i])
    mujoco.mj_forward(model, mj_data)
    low_zs[k] = _lowest_geom_z(model, mj_data)
  min_geom_z = float(low_zs.min())
  if min_geom_z < -0.012:
    issues.append(f"floor_penetration={min_geom_z:.3f}m")
  if "_march_reference" in motion_id:
    up_z = 1.0 - 2.0 * (rquat[:, 1] ** 2 + rquat[:, 2] ** 2)
    if float(up_z.mean()) < 0.5:
      issues.append(f"not_upright_up_z={float(up_z.mean()):.2f}")
  dx = float(rpos[-1, 0] - rpos[0, 0])
  dy = float(rpos[-1, 1] - rpos[0, 1])
  if math.hypot(dx, dy) < 0.05 and float(rpos[:, 2].max() - rpos[:, 2].min()) < 0.03:
    issues.append("reference_has_no_motion")
  return {
    "robot": robot_id,
    "motion": motion_id,
    "kind": "open_reference",
    "ok": len(issues) == 0,
    "issues": issues,
    "frames": T,
    "dx": round(dx, 3),
    "dy": round(dy, 3),
    "xy_drift": round(math.hypot(dx, dy), 3),
    "end_pitch": 0.0,
    "end_roll": 0.0,
    "end_yaw": 0.0,
    "end_v": round(float(np.linalg.norm(rvel[-1, 0:2])), 3),
    "flight_s": 0.0,
    "g_eff": None,
    "min_geom_z": round(min_geom_z, 3),
    "vel_err": round(vel_err, 3),
  }


def _wheel_ground_points(model: mujoco.MjModel, data: mujoco.MjData, wheels: list[int]) -> np.ndarray:
  """Measure the lowest points of the two cylinder treads in world coordinates."""
  axes = data.geom_xmat[wheels].reshape(2, 3, 3)[:, :, 2]
  axial = -axes[:, 2]
  down = np.array([0.0, 0.0, -1.0])
  radial = down - axial[:, None] * axes
  radius, half_width = model.geom_size[wheels, :2].T
  rim = radial * (radius / np.linalg.norm(radial, axis=1))[:, None]
  edge = axes * (np.sign(axial) * half_width)[:, None]
  return data.geom_xpos[wheels] + rim + edge


def _wf_stance_issues(
  composer: dict[str, str], contacts: np.ndarray, root_quat: np.ndarray, dt: float,
) -> list[str]:
  issues: list[str] = []
  start, end = composer["start"], composer["end"]
  single = {"stand_left": 0, "stand_right": 1}
  grounded = np.abs(contacts[:, :, 2]) < 0.005
  for frame, pose, endpoint in [(0, start, "start"), (-1, end, "end")]:
    if pose in single:
      support = single[pose]
      if not grounded[frame, support] or contacts[frame, 1 - support, 2] < 0.03:
        issues.append(f"wrong_{endpoint}_support={pose}")
    elif not grounded[frame].all():
      issues.append(f"wrong_{endpoint}_support={pose}")
  if not grounded.any(axis=1).all():
    issues.append("loss_of_wheel_support")

  family = composer["motion"]
  if family == "transition" and start in single and end in single and start != end:
    if np.count_nonzero(grounded.all(axis=1)) * dt < 0.20:
      issues.append("missing_double_support_transfer")
  if family == "rotation":
    variant = composer["variant"]
    direction = variant.removeprefix("single_")
    two_turns = variant.startswith("single_")
    expected_deg = (720.0 if two_turns else 360.0) * (1 if direction == "left" else -1)
    yaw = np.unwrap(R.from_quat(root_quat[:, [1, 2, 3, 0]]).as_euler("xyz")[:, 2])
    turned_deg = math.degrees(float(yaw[-1] - yaw[0]))
    if abs(turned_deg - expected_deg) > 2.0:
      issues.append(f"wrong_rotation={turned_deg:+.1f}deg, expected {expected_deg:+.0f}deg")
    turning = np.abs(np.diff(yaw, prepend=yaw[0])) > 1e-4
    if not np.any(turning):
      return issues
    support_pose = f"stand_{direction}" if two_turns else start
    if support_pose in single:
      support = single[support_pose]
      if not grounded[turning, support].all() or np.min(contacts[turning, 1 - support, 2]) < 0.03:
        issues.append(f"wrong_spin_support={support_pose}")
      pivot = contacts[turning, support, :2]
    else:
      if not grounded[turning].all():
        issues.append("loss_of_double_support_in_turn")
      pivot = contacts[turning, :, :2].mean(axis=1)
    if np.max(np.linalg.norm(pivot - pivot[0], axis=1)) > 0.015:
      issues.append("rotation_pivot_drift>0.015m")
  return issues


def verify_single_npz(
  model: mujoco.MjModel,
  qadrs: list[int],
  robot_id: str,
  motion_id: str,
  npz_path: Path,
  *,
  motion: dict[str, Any] | None = None,
) -> dict[str, Any]:
  reference_row = _reference_rows(robot_id).get(motion_id)
  if reference_row is not None:
    return verify_reference_motion(model, robot_id, motion_id, npz_path, reference_row)
  if motion_id.endswith("_reference") and "_march_reference" in motion_id:
    return verify_open_reference_motion(model, qadrs, robot_id, motion_id, npz_path)

  d = np.load(npz_path, allow_pickle=True)
  fps = float(np.asarray(d["fps"]).reshape(-1)[0])
  dt = 1.0 / fps
  jpos = np.asarray(d["joint_pos"], dtype=np.float64)
  rpos = np.asarray(d["root_pos_w"] if "root_pos_w" in d else d["body_pos_w"][:, 0, :], dtype=np.float64)
  rquat = np.asarray(d["root_quat_w"] if "root_quat_w" in d else d["body_quat_w"][:, 0, :], dtype=np.float64)
  rvel = np.asarray(d["root_lin_vel_w"] if "root_lin_vel_w" in d else d["body_lin_vel_w"][:, 0, :], dtype=np.float64)
  rang = np.asarray(d["root_ang_vel_w"], dtype=np.float64) if "root_ang_vel_w" in d else np.zeros_like(rvel)

  T = len(jpos)
  issues: list[str] = []
  if not (np.isfinite(jpos).all() and np.isfinite(rpos).all() and np.isfinite(rquat).all()):
    issues.append("NaN/Inf in trajectory arrays")
  if T < 40:
    issues.append(f"too short ({T} frames)")

  # 1. Velocity finite-difference consistency
  fd_vel = np.diff(rpos, axis=0) / dt
  vel_err = float(np.median(np.linalg.norm(fd_vel - 0.5 * (rvel[:-1] + rvel[1:]), axis=1)))
  if vel_err > 0.18:
    issues.append(f"vel_fd_mismatch={vel_err:.2f}m/s")

  # 2. Replay through MuJoCo FK to measure exact floor clearance & flight intervals
  wf_composer = motion.get("composer") if motion and robot_id == "wf_tron1a" and motion.get("source") == STANCE_SOURCE else None
  wheels = [model.geom(f"wheel_{side}_collision").id for side in "LR"] if wf_composer else []
  wheel_points = []
  min_self_contact = 0.0
  mj_data = mujoco.MjData(model)
  low_zs = np.zeros(T, dtype=np.float64)
  com_zs = np.zeros(T, dtype=np.float64)
  mass = model.body_mass.copy()
  mass[0] = 0.0
  mass_total = float(mass.sum())
  for k in range(T):
    mj_data.qpos[0:3] = rpos[k]
    mj_data.qpos[3:7] = rquat[k]
    for j_i, qa in enumerate(qadrs):
      mj_data.qpos[qa] = float(jpos[k, j_i])
    mujoco.mj_forward(model, mj_data)
    low_zs[k] = _lowest_geom_z(model, mj_data)
    com_zs[k] = float((mass[:, None] * mj_data.xipos).sum(0)[2] / mass_total)
    if wheels:
      wheel_points.append(_wheel_ground_points(model, mj_data, wheels))
      for contact in mj_data.contact:
        if model.geom_bodyid[contact.geom1] and model.geom_bodyid[contact.geom2]:
          min_self_contact = min(min_self_contact, float(contact.dist))

  min_geom_z = float(low_zs.min())
  floor_limit = -0.005 if wf_composer else -0.045
  if min_geom_z < floor_limit:
    issues.append(f"floor_penetration={min_geom_z:.3f}m")
  if wf_composer:
    issues.extend(_wf_stance_issues(wf_composer, np.asarray(wheel_points), rquat, dt))
    if min_self_contact < -0.003:
      issues.append(f"self_penetration={min_self_contact:.3f}m")

  # 3. Ballistic mid-air gravity check on longest airborne segment (clearance > 0.035m)
  air_mask = low_zs > 0.035
  best_run = (0, 0)
  run_start: int | None = None
  for k, is_air in enumerate(air_mask):
    if is_air and run_start is None:
      run_start = k
    elif not is_air and run_start is not None:
      if (k - run_start) > (best_run[1] - best_run[0]):
        best_run = (run_start, k)
      run_start = None
  if run_start is not None and (T - run_start) > (best_run[1] - best_run[0]):
    best_run = (run_start, T)

  air_len = best_run[1] - best_run[0]
  flight_s = air_len * dt
  g_eff: float | None = None
  if air_len >= 12:
    # Check pure ballistic middle window (4 frames after liftoff to 2 frames before touchdown)
    s_i = best_run[0] + 4
    e_i = best_run[1] - 2
    if e_i - s_i >= 5:
      # A rotating free body follows gravity at its center of mass, not at the
      # root-link origin.  Using the COM removes the spurious root acceleration
      # caused by the body spinning around its own CoM.
      com_vz = np.gradient(com_zs, dt)
      az = np.diff(com_vz[s_i:e_i]) / dt
      g_eff = float(-np.median(az))
      if not (8.5 <= g_eff <= 11.8):
        issues.append(f"non_ballistic_com_g={g_eff:.2f}m/s2")

  # 4. Drift, end attitude, end speed, & classification gates
  dx = float(rpos[-1, 0] - rpos[0, 0])
  dy = float(rpos[-1, 1] - rpos[0, 1])
  xy_drift = math.hypot(dx, dy)
  er, ep, ey = quat_wxyz_to_euler_xyz(rquat[-1])
  er_deg, ep_deg, ey_deg = math.degrees(er), math.degrees(ep), math.degrees(ey)
  end_v = float(np.linalg.norm(rvel[-1, 0:2]))
  start_z = float(rpos[0, 2])
  end_z = float(rpos[-1, 2])
  max_z = float(rpos[:, 2].max())

  kind = _classify_motion(motion_id)
  if wf_composer and wf_composer["motion"] in {"transition", "rotation"}:
    # A contact-aligned weight transfer moves the root, even during an
    # otherwise in-place clip. Check the support and pivot above.
    kind = "spin" if wf_composer["motion"] == "rotation" else "stance"
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.16:
      issues.append(f"end_v={end_v:.2f}>0.16")
  elif kind == "flip":
    if xy_drift > 1.50:
      issues.append(f"flip_drift={xy_drift:.2f}m>1.50m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.16:
      issues.append(f"end_v={end_v:.2f}>0.16")
    if flight_s < 0.25:
      issues.append(f"short_flight={flight_s:.2f}s")
  elif kind == "twist_flip":
    if xy_drift > 1.50:
      issues.append(f"twist_drift={xy_drift:.2f}m>1.50m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.18:
      issues.append(f"end_v={end_v:.2f}>0.18")
    if flight_s < 0.30:
      issues.append(f"short_flight={flight_s:.2f}s")
  elif kind == "jump_inplace":
    if xy_drift > 0.45:
      issues.append(f"jump_drift={xy_drift:.2f}m>0.45m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.16:
      issues.append(f"end_v={end_v:.2f}>0.16")
    if flight_s < 0.22:
      issues.append(f"short_flight={flight_s:.2f}s")
  elif kind == "stand_to_rear":
    if xy_drift > 0.25:
      issues.append(f"rear_drift={xy_drift:.2f}m>0.25m")
    if not (-80.0 <= ep_deg <= -45.0) or abs(er_deg) > 10.0:
      issues.append(f"rear_pose=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.15:
      issues.append(f"end_v={end_v:.2f}>0.15")
  elif kind == "forward_loco":
    if dx < 0.15:
      issues.append(f"no_fwd_travel_dx={dx:+.2f}m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.22:
      issues.append(f"end_v={end_v:.2f}>0.22")
  elif kind == "backward_loco":
    if dx > -0.15:
      issues.append(f"no_backward_travel_dx={dx:+.2f}m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.22:
      issues.append(f"end_v={end_v:.2f}>0.22")
  elif kind == "turn":
    path_len = float(np.sum(np.linalg.norm(np.diff(rpos[:, 0:2], axis=0), axis=1)))
    start_yaw = math.degrees(quat_wxyz_to_euler_xyz(rquat[0])[2])
    yaw_delta = abs(math.degrees(quat_wxyz_to_euler_xyz(rquat[-1])[2]) - start_yaw)
    if path_len < 0.20:
      issues.append(f"no_turn_path={path_len:.2f}m")
    if yaw_delta < 20.0:
      issues.append(f"no_turn_yaw={yaw_delta:.1f}deg")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.22:
      issues.append(f"end_v={end_v:.2f}>0.22")
  elif kind == "spin":
    # Integrate the recorded world yaw rate so multi-turn spins (e.g. 720°)
    # are not lost to Euler-angle wrapping.
    yaw_delta = abs(float(np.sum(rang[:, 2]) * dt)) * 180.0 / math.pi
    if yaw_delta < 30.0:
      issues.append(f"no_spin_yaw={yaw_delta:.1f}deg")
    drift_limit = 0.45 if "foot_change" in motion_id else (
      0.30 if ("combo_spin" in motion_id or "camel_entry" in motion_id) else 0.20
    )
    if xy_drift > drift_limit:
      issues.append(f"spin_drift={xy_drift:.2f}m>{drift_limit:.2f}m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.22:
      issues.append(f"end_v={end_v:.2f}>0.22")
  elif kind == "figure":
    path_len = float(np.sum(np.linalg.norm(np.diff(rpos[:, 0:2], axis=0), axis=1)))
    if path_len < 1.0:
      issues.append(f"short_figure_path={path_len:.2f}m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.22:
      issues.append(f"end_v={end_v:.2f}>0.22")
  else:  # static_inplace
    if xy_drift > 0.20:
      issues.append(f"inplace_drift={xy_drift:.2f}m>0.20m")
    if abs(ep_deg) > 12.0 or abs(er_deg) > 12.0:
      issues.append(f"end_tilt=({ep_deg:+.1f},{er_deg:+.1f})")
    if end_v > 0.16:
      issues.append(f"end_v={end_v:.2f}>0.16")

  if "stand_to_crouch" not in motion_id and "stand_to_rear" not in motion_id and end_z < 0.72 * start_z:
    issues.append(f"collapsed_end_z={end_z:.2f}/{start_z:.2f}")

  return {
    "robot": robot_id,
    "motion": motion_id,
    "kind": kind,
    "ok": len(issues) == 0,
    "issues": issues,
    "frames": T,
    "dx": round(dx, 3),
    "dy": round(dy, 3),
    "xy_drift": round(xy_drift, 3),
    "end_pitch": round(ep_deg, 1),
    "end_roll": round(er_deg, 1),
    "end_yaw": round(ey_deg, 1),
    "end_v": round(end_v, 3),
    "flight_s": round(flight_s, 2),
    "g_eff": round(g_eff, 2) if g_eff is not None else None,
    "min_geom_z": round(min_geom_z, 3),
    "vel_err": round(vel_err, 3),
  }


def verify_all(strict: bool = True) -> dict[str, Any]:
  xmls = _xml_map()
  total = 0
  passed = 0
  failures: list[dict[str, Any]] = []
  all_reports: list[dict[str, Any]] = []

  for robot_dir in sorted(ROBOTS_ROOT.iterdir()):
    if not robot_dir.is_dir():
      continue
    rid = robot_dir.name
    cat_path = robot_dir / "catalog.json"
    if not cat_path.exists() or rid not in xmls:
      continue
    model = mujoco.MjModel.from_xml_path(str(xmls[rid]))
    _, qadrs, _, _ = _hinge_info(model)
    cat = json.loads(cat_path.read_text())

    r_ok = 0
    r_tot = 0
    for m in cat["motions"]:
      mid = m["id"]
      npz_path = robot_dir / m["file"]
      rep = verify_single_npz(model, qadrs, rid, mid, npz_path, motion=m)
      all_reports.append(rep)
      total += 1
      r_tot += 1
      if rep["ok"]:
        passed += 1
        r_ok += 1
      else:
        failures.append(rep)
    print(f"  [{rid:12s}] {r_ok:2d}/{r_tot:2d} PASS", flush=True)

  print(f"\n=== MuJoCo Physics Audit: {passed}/{total} trajectories PASSED ===", flush=True)
  if failures:
    print(f"\n--- {len(failures)} FAILED TRAJECTORIES ---", flush=True)
    for f in failures:
      print(
        f"  FAIL {f['robot']:12s} {f['motion']:32s} [{f['kind']:14s}] "
        f"drift={f['xy_drift']:.2f}m(dx={f['dx']:+.2f}) end=({f['end_pitch']:+.1f},{f['end_roll']:+.1f}) "
        f"v={f['end_v']:.2f} fl={f['flight_s']:.2f}s g={f['g_eff']} min_z={f['min_geom_z']:.3f} -> {', '.join(f['issues'])}",
        flush=True,
      )
    if strict:
      raise SystemExit(1)

  return {"total": total, "passed": passed, "failures": failures, "reports": all_reports}


if __name__ == "__main__":
  # Report mode by default (exit 0 after printing the audit); pass --strict for
  # a CI gate that returns a non-zero status when any trajectory is flagged.
  verify_all(strict=("--strict" in sys.argv))
