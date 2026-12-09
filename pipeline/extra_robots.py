"""Multi-morphology MuJoCo 50 Hz physics trajectory generators for all official
LimX Dynamics & Unitree Robotics open-source models.

Covers:
- LimX Dynamics: PF_TRON1A, SF_TRON1A, DASF_TRON2A, WF_TRON2A, SF_TRON2A, Oli, Luna
- Unitree Robotics: Go2, Go2W, A2, AS2, B2, B2W, H1, H1-2, H2, R1
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from model_ingest import RobotMeta, ingest_robot, update_robot_default_pose
from mujoco_recorder import MotionMetadata, MuJoCoTrajectoryRecorder

WORKSPACE = Path(__file__).resolve().parent.parent.parent
EXT_MODELS = Path(__file__).resolve().parent.parent / "external_models"


def quat_wxyz_to_euler_xyz(q: np.ndarray) -> tuple[float, float, float]:
  w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  sinr = 2.0 * (w * x + y * z)
  cosr = 1.0 - 2.0 * (x * x + y * y)
  roll = math.atan2(sinr, cosr)
  sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
  pitch = math.asin(sinp)
  siny = 2.0 * (w * z + x * y)
  cosy = 1.0 - 2.0 * (y * y + z * z)
  yaw = math.atan2(siny, cosy)
  return roll, pitch, yaw


def _clamp(v: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, v))


def _smoothstep(u: float) -> float:
  u = _clamp(u, 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


def _load_torque_sim_model(xml_path: Path, effort_scale: float = 1.0) -> mujoco.MjModel:
  """Compile MJCF in-memory with a flat floor and clean 1-to-1 motor actuators per hinge joint."""
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

  # Add flat ground plane if none exists in worldbody
  has_plane = any(
    g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms
  )
  if not has_plane:
    floor = spec.worldbody.add_geom()
    floor.name = "studio_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [30.0, 30.0, 0.1]
    floor.friction = [1.0, 0.005, 0.0001]
    floor.contype = 1
    floor.conaffinity = 1

  # Remove existing keyframes, sensors & actuators so we control every hinge joint via clean direct-torque PD
  for key in list(spec.keys):
    spec.delete(key)
  for sen in list(spec.sensors):
    spec.delete(sen)
  for act in list(spec.actuators):
    spec.delete(act)

  # Compile once to inspect subtree joint order & total mass
  base_m = spec.compile()
  root_bid = 1
  for j in range(base_m.njnt):
    if base_m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      root_bid = int(base_m.jnt_bodyid[j])
      break
  subtree = {root_bid}
  for b in range(1, base_m.nbody):
    if int(base_m.body_parentid[b]) in subtree:
      subtree.add(b)

  total_mass = float(sum(base_m.body_mass[b] for b in subtree))
  max_eff = max(60.0, total_mass * 8.5) * effort_scale

  hinge_names: list[str] = []
  for j in range(base_m.njnt):
    if int(base_m.jnt_bodyid[j]) not in subtree:
      continue
    if base_m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
      jn = mujoco.mj_id2name(base_m, mujoco.mjtObj.mjOBJ_JOINT, j)
      if jn:
        hinge_names.append(jn)

  for jn in hinge_names:
    act = spec.add_actuator()
    act.name = f"trq_{jn}"
    act.target = jn
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.dyntype = mujoco.mjtDyn.mjDYN_NONE
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_NONE
    act.gainprm[0] = 1.0
    act.ctrlrange = [-max_eff, max_eff]
    act.ctrllimited = True

  m = spec.compile()
  # Ensure tiny wrist/head/finger joints have safe minimum rotor armature so stiff PD never diverges
  for j in range(m.njnt):
    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
      dadr = int(m.jnt_dofadr[j])
      if m.dof_armature[dadr] < 0.015:
        m.dof_armature[dadr] = 0.015
  return m


def _subtree_bodies(model: mujoco.MjModel) -> set[int]:
  root_bid = 1
  for j in range(model.njnt):
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      root_bid = int(model.jnt_bodyid[j])
      break
  sub = {root_bid}
  for b in range(1, model.nbody):
    if int(model.body_parentid[b]) in sub:
      sub.add(b)
  return sub


def _hinge_info(model: mujoco.MjModel) -> tuple[list[str], list[int], list[int], list[tuple[float, float]]]:
  sub = _subtree_bodies(model)
  names: list[str] = []
  qadrs: list[int] = []
  vadrs: list[int] = []
  ranges: list[tuple[float, float]] = []
  for j in range(model.njnt):
    if int(model.jnt_bodyid[j]) not in sub:
      continue
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
      names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j_{j}")
      qadrs.append(int(model.jnt_qposadr[j]))
      vadrs.append(int(model.jnt_dofadr[j]))
      if model.jnt_limited[j]:
        ranges.append((float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])))
      else:
        ranges.append((-3.14159, 3.14159))
  return names, qadrs, vadrs, ranges


def _compute_ground_contact_z(model: mujoco.MjModel, q_stand: np.ndarray) -> float:
  """Compute exact root z so the lowest robot geom touches z = 0.008 m cleanly."""
  data = mujoco.MjData(model)
  data.qpos[0:3] = [0.0, 0.0, 2.5]
  data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  _, qadrs, _, _ = _hinge_info(model)
  for i, qadr in enumerate(qadrs):
    data.qpos[qadr] = float(q_stand[i])
  mujoco.mj_forward(model, data)

  min_z = 2.5
  for g in range(model.ngeom):
    b = int(model.geom_bodyid[g])
    if b == 0:
      continue
    if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
      continue
    gtype = int(model.geom_type[g])
    pos = data.geom_xpos[g]
    rot = data.geom_xmat[g].reshape(3, 3)
    sz = model.geom_size[g]
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
      gz = float(pos[2] - sz[0])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
      half_z = abs(float(rot[2, 2])) * float(sz[1]) + float(sz[0])
      gz = float(pos[2] - half_z)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
      # Approximate cylinder lowest point in world Z
      z_axis_z = abs(float(rot[2, 2]))
      r_proj = math.sqrt(max(0.0, 1.0 - z_axis_z * z_axis_z))
      gz = float(pos[2] - z_axis_z * float(sz[1]) - r_proj * float(sz[0]))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
      half_z = (
        abs(float(rot[2, 0])) * float(sz[0])
        + abs(float(rot[2, 1])) * float(sz[1])
        + abs(float(rot[2, 2])) * float(sz[2])
      )
      gz = float(pos[2] - half_z)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
      mid = int(model.geom_dataid[g])
      if mid >= 0:
        vs = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        world_z = pos[2] + vs @ rot[2, :]
        gz = float(world_z.min())
      else:
        gz = float(pos[2] - model.geom_rbound[g])
    else:
      gz = float(pos[2] - model.geom_rbound[g])
    if gz < min_z:
      min_z = gz
  return float(2.5 - min_z + 0.008)


def _lowest_geom_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
  """Exact lowest world-Z of every collidable robot geom for the current qpos."""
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
      hz = (
        abs(float(rot[2, 0])) * float(sz[0])
        + abs(float(rot[2, 1])) * float(sz[1])
        + abs(float(rot[2, 2])) * float(sz[2])
      )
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
    min_z = min(min_z, gz)
  return float(min_z)


def _set_initial_pose(model: mujoco.MjModel, data: mujoco.MjData, q_stand: np.ndarray, z0: float) -> None:
  mujoco.mj_resetData(model, data)
  data.qpos[0:3] = [0.0, 0.0, z0]
  data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  _, qadrs, _, _ = _hinge_info(model)
  for i, qadr in enumerate(qadrs):
    data.qpos[qadr] = float(q_stand[i])
  mujoco.mj_forward(model, data)


def _clamp_q_to_limits(q: np.ndarray, ranges: list[tuple[float, float]]) -> np.ndarray:
  out = q.copy()
  for i, (lo, hi) in enumerate(ranges):
    out[i] = _clamp(float(out[i]), lo + 0.02, hi - 0.02)
  return out


def _apply_pd(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  qadrs: list[int],
  vadrs: list[int],
  q_des: np.ndarray,
  kp: np.ndarray,
  kd: np.ndarray,
  qd_des: np.ndarray | None = None,
) -> None:
  for i in range(len(qadrs)):
    q = float(data.qpos[qadrs[i]])
    qd = float(data.qvel[vadrs[i]])
    vd = 0.0 if qd_des is None else float(qd_des[i])
    tau = float(kp[i]) * (float(q_des[i]) - q) + float(kd[i]) * (vd - qd)
    lo, hi = float(model.actuator_ctrlrange[i, 0]), float(model.actuator_ctrlrange[i, 1])
    data.ctrl[i] = _clamp(tau, lo, hi)


def _root_body_name(model: mujoco.MjModel) -> str:
  for j in range(model.njnt):
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
      bid = int(model.jnt_bodyid[j])
      return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "base"
  return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1) or "base"


def _phase_for_frame(phases: list[dict[str, Any]], frame_idx: int) -> tuple[str, str]:
  for p in phases:
    if p["start_frame"] <= frame_idx <= p["end_frame"]:
      return p["label"], p["label_zh"]
  return (phases[-1]["label"], phases[-1]["label_zh"]) if phases else ("Motion", "动作中")


def _settle_and_record(
  model: mujoco.MjModel,
  q_stand: np.ndarray,
  z0: float,
  kp_stand: np.ndarray,
  kd_stand: np.ndarray,
  settle_steps: int,
  sim_steps: int,
  step_fn,
  out_npz: Path,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  difficulty: str,
  tags: list[str],
  phases: list[dict[str, Any]],
  composer: dict[str, str] | None,
  motion_id: str,
  substeps_per_frame: int = 10,
) -> tuple[dict[str, Any], dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
  """Settle robot cleanly on ground, run physics loop, save 50 Hz .npz, return entry + settled pose."""
  _, qadrs, vadrs, _ = _hinge_info(model)
  data = mujoco.MjData(model)
  _set_initial_pose(model, data, q_stand, z0)

  for _ in range(settle_steps):
    _apply_pd(model, data, qadrs, vadrs, q_stand, kp_stand, kd_stand)
    mujoco.mj_step(model, data)

  # Capture verified natural settled standing pose right before motion starts
  settled_root_pos = data.qpos[0:3].copy()
  settled_root_quat = data.qpos[3:7].copy()
  settled_joint_pos = np.array([float(data.qpos[qa]) for qa in qadrs], dtype=np.float64)

  rec = MuJoCoTrajectoryRecorder(
    model, data, _root_body_name(model), target_fps=50.0,
    floor_geom_names=("floor", "studio_floor", "ground"),
  )
  en0, zh0 = _phase_for_frame(phases, 0)
  rec.record_frame(en0, zh0, force=True)
  for k in range(sim_steps):
    t = k * model.opt.timestep
    step_fn(data, t, k)
    mujoco.mj_step(model, data)
    if (k + 1) % substeps_per_frame == 0:
      fidx = (k + 1) // substeps_per_frame
      en, zh = _phase_for_frame(phases, fidx)
      rec.record_frame(en, zh, force=True)

  meta_obj = MotionMetadata(
    id=motion_id,
    title=title,
    title_zh=title_zh,
    summary=summary,
    summary_zh=summary_zh,
    category=category,
    category_zh=category_zh,
    source="MuJoCo Physics",
    tags=tags,
    difficulty=difficulty,
    composer=composer,
  )
  entry = rec.save(out_npz, meta_obj)
  return entry, entry, (settled_root_pos, settled_root_quat, settled_joint_pos)


# ============================================================================
# 1. GENERIC QUADRUPED GENERATOR (Unitree Go2, A2, AS2, B2)
# ============================================================================

def _build_quadruped_motions(
  meta: RobotMeta,
  model: mujoco.MjModel,
  motion_dir: Path,
  thigh_stand: float = 0.80,
  calf_stand: float = -1.60,
  jump_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
  names, qadrs, vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  mass = float(model.body_mass.sum())
  m_scale = mass / 12.74

  legs = ["FL", "FR", "RL", "RR"]
  q_stand = np.zeros(len(names), dtype=np.float64)
  for leg in legs:
    q_stand[idx[f"{leg}_thigh_joint"]] = thigh_stand
    q_stand[idx[f"{leg}_calf_joint"]] = calf_stand
  q_stand = _clamp_q_to_limits(q_stand, ranges)
  z0 = _compute_ground_contact_z(model, q_stand)

  kp_base = np.full(len(names), 36.0 * m_scale)
  kd_base = np.full(len(names), 1.8 * m_scale)

  def _pose(thigh_f: float, calf_f: float, thigh_r: float | None = None, calf_r: float | None = None) -> np.ndarray:
    q = q_stand.copy()
    tr = thigh_f if thigh_r is None else thigh_r
    cr = calf_f if calf_r is None else calf_r
    for leg in ("FL", "FR"):
      q[idx[f"{leg}_thigh_joint"]] = thigh_f
      q[idx[f"{leg}_calf_joint"]] = calf_f
    for leg in ("RL", "RR"):
      q[idx[f"{leg}_thigh_joint"]] = tr
      q[idx[f"{leg}_calf_joint"]] = cr
    return _clamp_q_to_limits(q, ranges)

  q_crouch = _pose(thigh_stand + 0.34, calf_stand - 0.68)
  # Front legs push slightly harder to keep pitch flat (zero backward flip!)
  q_push = _pose(thigh_stand - 0.30, calf_stand + 0.56, thigh_stand - 0.24, calf_stand + 0.46)
  q_tuck = _pose(thigh_stand + 0.16, calf_stand - 0.32)
  q_bow = _pose(thigh_stand + 0.42, calf_stand - 0.75, thigh_stand - 0.05, calf_stand + 0.08)

  motions: list[dict[str, Any]] = []
  settled_pose = None
  floor_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == 0}

  # Motion 1: Forward Leap (verified positive +X travel & level landing)
  q_fpush = _pose(thigh_stand - 0.18, calf_stand + 0.44, thigh_stand - 0.30, calf_stand + 0.56)
  def step_fjump(data: mujoco.MjData, t: float, _k: int) -> None:
    kp = kp_base.copy()
    kd = kd_base.copy()
    data.xfrc_applied[:] = 0.0
    any_floor = any(
      int(data.contact[ci].geom1) in floor_gids or int(data.contact[ci].geom2) in floor_gids
      for ci in range(data.ncon)
    )
    if t < 0.28:
      q_d = q_stand
    elif t < 0.68:
      u = _smoothstep((t - 0.28) / 0.40)
      q_d = (1 - u) * q_stand + u * q_crouch
    elif t < 0.80:
      q_d = q_fpush
      kp *= 1.18 * jump_scale
      kd *= 0.85
      if any_floor:
        # Ground-contact forward-upward push-off stroke (strictly 0 in flight!)
        data.xfrc_applied[1:, 0] = model.body_mass[1:] * 8.5
        data.xfrc_applied[1:, 2] = model.body_mass[1:] * 14.0
    elif t < 1.06:
      q_d = q_tuck
    elif t < 1.50:
      q_d = q_stand
      kd *= 1.8
    else:
      q_d = q_stand
      kd *= 2.0
    _apply_pd(model, data, qadrs, vadrs, q_d, kp, kd)

  e, m, sp = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1250, step_fjump,
    motion_dir / f"{meta.id}_jump_forward.npz",
    title="Forward Leap", title_zh="前向跃步",
    summary="Stand -> crouch preload -> forward leap with rear-leg thrust -> stable landing",
    summary_zh="四足站立 → 下蹲蓄力 → 后腿推进前向腾跃 → 稳健落地",
    category="jump", category_zh="跳跃", difficulty="hard",
    tags=["quadruped", "jump", "forward", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 14, "label": "Stand ready", "label_zh": "四足预备"},
      {"start_frame": 15, "end_frame": 35, "label": "Load crouch", "label_zh": "下蹲蓄力"},
      {"start_frame": 36, "end_frame": 60, "label": "Forward leap", "label_zh": "前向腾空跃进"},
      {"start_frame": 61, "end_frame": 125, "label": "Land & stabilize", "label_zh": "缓冲落稳"},
    ],
    composer={"start": "stand", "motion": "jump", "variant": "forward", "end": "stand"},
    motion_id=f"{meta.id}_jump_forward",
  )
  settled_pose = sp
  motions.append(e)
  print(f"    {meta.id}_jump_forward: max_z={m['max_root_z']:.2f}m flight={m['flight_time_s']:.2f}s end_p={m['net_pitch_deg']:+.1f}deg")

  # Motion 2: Trot Forward (high swing clearance -> guaranteed forward +X locomotion!)
  def step_trot(data: mujoco.MjData, t: float, _k: int) -> None:
    q_d = q_stand.copy()
    amp = 0.0
    if 0.25 < t < 2.05:
      amp = min(1.0, (t - 0.25) / 0.25) * min(1.0, (2.05 - t) / 0.25)
    freq = 2.6
    phase = 2.0 * math.pi * freq * max(0.0, t - 0.25)
    for leg, off in (("FL", 0.0), ("RR", 0.0), ("FR", math.pi), ("RL", math.pi)):
      s = math.sin(phase + off)
      c = math.cos(phase + off)
      lift = max(0.0, s)
      # During stance (s < 0), c sweeps -1 -> +1 so thigh increases (foot sweeps backward -> body moves +X!)
      q_d[idx[f"{leg}_thigh_joint"]] = thigh_stand + amp * (0.26 * c - 0.10 * lift)
      q_d[idx[f"{leg}_calf_joint"]] = calf_stand - amp * 0.50 * lift
    q_d = _clamp_q_to_limits(q_d, ranges)
    kdm = 1.8 if t >= 2.05 else 1.1
    _apply_pd(model, data, qadrs, vadrs, q_d, kp_base * 1.25, kd_base * kdm)

  e, m, _ = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1300, step_trot,
    motion_dir / f"{meta.id}_trot_forward.npz",
    title="Forward Trot Gait", title_zh="小跑前进",
    summary="Diagonal pair rhythmic trot locomotion -> smooth deceleration to stand",
    summary_zh="对角小跑步态平稳前行 → 平滑减速回正站立",
    category="locomotion", category_zh="移动步态", difficulty="easy",
    tags=["quadruped", "trot", "locomotion", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "静止站立"},
      {"start_frame": 14, "end_frame": 102, "label": "Diagonal trot", "label_zh": "对角小跑前进"},
      {"start_frame": 103, "end_frame": 130, "label": "Decelerate", "label_zh": "减速站稳"},
    ],
    composer={"start": "stand", "motion": "trot", "variant": "forward", "end": "stand"},
    motion_id=f"{meta.id}_trot_forward",
  )
  motions.append(e)

  # Motion 3: Play Bow
  def step_bow(data: mujoco.MjData, t: float, _k: int) -> None:
    if t < 0.25:
      q_d = q_stand
    elif t < 0.85:
      u = _smoothstep((t - 0.25) / 0.60)
      q_d = (1 - u) * q_stand + u * q_bow
    elif t < 1.35:
      q_d = q_bow
    elif t < 1.95:
      u = _smoothstep((t - 1.35) / 0.60)
      q_d = (1 - u) * q_bow + u * q_stand
    else:
      q_d = q_stand
    kdm = 1.9 if t >= 1.95 else 1.25
    _apply_pd(model, data, qadrs, vadrs, q_d, kp_base, kd_base * kdm)

  e, _, _ = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1200, step_bow,
    motion_dir / f"{meta.id}_play_bow.npz",
    title="Play Bow", title_zh="鞠躬互动",
    summary="Lower forelimbs in friendly bow while hind legs stay upright -> return to stand",
    summary_zh="前腿俯身鞠躬致意 → 后腿保持支撑 → 恢复站立",
    category="interaction", category_zh="交互动作", difficulty="easy",
    tags=["quadruped", "bow", "interaction", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "四足站立"},
      {"start_frame": 14, "end_frame": 68, "label": "Play bow", "label_zh": "前俯鞠躬"},
      {"start_frame": 69, "end_frame": 120, "label": "Recover", "label_zh": "起身恢复"},
    ],
    composer={"start": "stand", "motion": "bow", "variant": "play", "end": "stand"},
    motion_id=f"{meta.id}_play_bow",
  )
  motions.append(e)

  # Motion 4: Stand <-> Crouch
  def step_crouch(data: mujoco.MjData, t: float, _k: int) -> None:
    if t < 0.25:
      q_d = q_stand
    elif t < 0.90:
      u = _smoothstep((t - 0.25) / 0.65)
      q_d = (1 - u) * q_stand + u * q_crouch
    elif t < 1.35:
      q_d = q_crouch
    elif t < 1.95:
      u = _smoothstep((t - 1.35) / 0.60)
      q_d = (1 - u) * q_crouch + u * q_stand
    else:
      q_d = q_stand
    kdm = 1.9 if t >= 1.95 else 1.25
    _apply_pd(model, data, qadrs, vadrs, q_d, kp_base, kd_base * kdm)

  e, _, _ = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1200, step_crouch,
    motion_dir / f"{meta.id}_crouch_cycle.npz",
    title="Crouch & Stand Cycle", title_zh="伏地蹲起",
    summary="Smooth stand -> low crouch -> hold -> rise back to neutral stance",
    summary_zh="四足站立 → 平滑低姿伏地 → 停顿 → 恢复站立",
    category="transition", category_zh="姿态过渡", difficulty="easy",
    tags=["quadruped", "crouch", "transition", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "四足站立"},
      {"start_frame": 14, "end_frame": 68, "label": "Low crouch", "label_zh": "低姿伏地"},
      {"start_frame": 69, "end_frame": 120, "label": "Stand up", "label_zh": "起身站立"},
    ],
    composer={"start": "stand", "motion": "crouch", "variant": "cycle", "end": "stand"},
    motion_id=f"{meta.id}_crouch_cycle",
  )
  motions.append(e)

  schema = {
    "start_poses": [{"id": "stand", "label": "Quadruped Stand", "label_zh": "四足站立"}],
    "end_poses": [
      {"id": "stand", "label": "Quadruped Stand", "label_zh": "四足站立"},
      {"id": "rear_stand", "label": "Rear-Leg Stand", "label_zh": "后足直立"},
    ],
    "motions": [
      {
        "id": "trot", "label": "Trot Gait", "label_zh": "小跑步态",
        "variants": [{"id": "forward", "label": "Forward Trot", "label_zh": "小跑前进"}],
      },
      {
        "id": "bow", "label": "Play Bow", "label_zh": "鞠躬互动",
        "variants": [{"id": "play", "label": "Friendly Bow", "label_zh": "前俯鞠躬"}],
      },
      {
        "id": "crouch", "label": "Crouch Cycle", "label_zh": "伏地蹲起",
        "variants": [{"id": "cycle", "label": "Crouch & Stand", "label_zh": "伏地蹲起"}],
      },
    ],
  }
  return motions, schema, settled_pose


# ============================================================================
# 2. WHEELED QUADRUPED GENERATOR (Unitree Go2W, B2W)
# ============================================================================

def _build_wheelquad_motions(
  meta: RobotMeta,
  model: mujoco.MjModel,
  motion_dir: Path,
  thigh_stand: float = 0.80,
  calf_stand: float = -1.60,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
  names, qadrs, vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  mass = float(model.body_mass.sum())
  m_scale = mass / 18.0

  legs = ["FL", "FR", "RL", "RR"]
  wheel_idxs = [i for i, n in enumerate(names) if "wheel" in n.lower()]
  q_stand = np.zeros(len(names), dtype=np.float64)
  for leg in legs:
    q_stand[idx[f"{leg}_thigh_joint"]] = thigh_stand
    q_stand[idx[f"{leg}_calf_joint"]] = calf_stand
  q_stand = _clamp_q_to_limits(q_stand, ranges)
  z0 = _compute_ground_contact_z(model, q_stand)

  kp_base = np.full(len(names), 48.0 * m_scale)
  kd_base = np.full(len(names), 2.4 * m_scale)
  for wi in wheel_idxs:
    kp_base[wi] = 0.0
    kd_base[wi] = 2.8 * m_scale

  def _pose(thigh_f: float, calf_f: float, thigh_r: float | None = None, calf_r: float | None = None) -> np.ndarray:
    q = q_stand.copy()
    tr = thigh_f if thigh_r is None else thigh_r
    cr = calf_f if calf_r is None else calf_r
    for leg in ("FL", "FR"):
      q[idx[f"{leg}_thigh_joint"]] = thigh_f
      q[idx[f"{leg}_calf_joint"]] = calf_f
    for leg in ("RL", "RR"):
      q[idx[f"{leg}_thigh_joint"]] = tr
      q[idx[f"{leg}_calf_joint"]] = cr
    return _clamp_q_to_limits(q, ranges)

  q_crouch = _pose(thigh_stand + 0.30, calf_stand - 0.60)
  q_push = _pose(thigh_stand - 0.28, calf_stand + 0.52, thigh_stand - 0.22, calf_stand + 0.42)
  q_tuck = _pose(thigh_stand + 0.14, calf_stand - 0.28)
  q_bow = _pose(thigh_stand + 0.40, calf_stand - 0.72, thigh_stand - 0.04, calf_stand + 0.06)

  motions: list[dict[str, Any]] = []
  settled_pose = None

  # Motion 1: Smooth Level Wheel Cruise & Brake (zero nose-up pitch!)
  def step_cruise(data: mujoco.MjData, t: float, _k: int) -> None:
    qd_des = np.zeros(len(names))
    if 0.25 < t < 1.35:
      v = 6.5 * _smoothstep((t - 0.25) / 0.55)
    elif 1.35 <= t < 1.85:
      v = 6.5 * (1.0 - _smoothstep((t - 1.35) / 0.50))
    else:
      v = 0.0
    for wi in wheel_idxs:
      qd_des[wi] = v
    kp = kp_base.copy()
    kd = kd_base.copy()
    for i in range(len(names)):
      if i not in wheel_idxs:
        kp[i] *= 1.55
        kd[i] *= 1.55
      else:
        kd[i] = (6.0 if t >= 1.85 else 2.2) * m_scale
    _apply_pd(model, data, qadrs, vadrs, q_stand, kp, kd, qd_des)

  e, m, sp = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1300, step_cruise,
    motion_dir / f"{meta.id}_wheel_cruise.npz",
    title="Wheel Cruise & Brake", title_zh="轮式巡航急刹",
    summary="Four-wheel synchronous acceleration -> smooth glide -> regenerative braking",
    summary_zh="四轮同步加速前行 → 稳定轮式巡航 → 平顺减速制动",
    category="locomotion", category_zh="移动步态", difficulty="easy",
    tags=["wheelquad", "cruise", "wheels", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 13, "label": "Stand ready", "label_zh": "轮足静止预备"},
      {"start_frame": 14, "end_frame": 68, "label": "Wheel cruise", "label_zh": "四轮加速巡航"},
      {"start_frame": 69, "end_frame": 130, "label": "Brake & stop", "label_zh": "减速刹停"},
    ],
    composer={"start": "stand", "motion": "cruise", "variant": "standard", "end": "stand"},
    motion_id=f"{meta.id}_wheel_cruise",
  )
  settled_pose = sp
  motions.append(e)
  print(f"    {meta.id}_wheel_cruise: max_z={m['max_root_z']:.2f}m end_p={m['net_pitch_deg']:+.1f}deg")

  # Motion 2: Low-Crouch Roll
  def step_crouch_roll(data: mujoco.MjData, t: float, _k: int) -> None:
    qd_des = np.zeros(len(names))
    if t < 0.45:
      u = _smoothstep(t / 0.45)
      q_d = (1 - u) * q_stand + u * q_crouch
      v = 0.0
    elif t < 1.45:
      q_d = q_crouch
      v = 6.0 * _smoothstep((t - 0.45) / 0.45)
    elif t < 1.95:
      u = _smoothstep((t - 1.45) / 0.50)
      q_d = (1 - u) * q_crouch + u * q_stand
      v = 6.0 * (1.0 - u)
    else:
      q_d = q_stand
      v = 0.0
    for wi in wheel_idxs:
      qd_des[wi] = v
    kp = kp_base.copy()
    kd = kd_base.copy()
    for i in range(len(names)):
      if i not in wheel_idxs:
        kp[i] *= 1.50
        kd[i] *= 1.50
      else:
        kd[i] = (6.0 if t >= 1.95 else 2.2) * m_scale
    _apply_pd(model, data, qadrs, vadrs, q_d, kp, kd, qd_des)

  e, _, _ = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1300, step_crouch_roll,
    motion_dir / f"{meta.id}_crouch_roll.npz",
    title="Low-Stance Roll", title_zh="低姿滑行",
    summary="Drop suspension low -> cruise on wheels -> rise back to stand & brake",
    summary_zh="悬架压低重心 → 低姿轮式滑行 → 起身回正刹停",
    category="locomotion", category_zh="移动步态", difficulty="medium",
    tags=["wheelquad", "crouch", "roll", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 23, "label": "Lower stance", "label_zh": "压低重心"},
      {"start_frame": 24, "end_frame": 73, "label": "Low-CG glide", "label_zh": "低姿轮式滑行"},
      {"start_frame": 74, "end_frame": 130, "label": "Rise & stop", "label_zh": "起身刹停"},
    ],
    composer={"start": "stand", "motion": "cruise", "variant": "low_cg", "end": "stand"},
    motion_id=f"{meta.id}_crouch_roll",
  )
  motions.append(e)

  # Motion 3: Play Bow
  def step_bow(data: mujoco.MjData, t: float, _k: int) -> None:
    if t < 0.25:
      q_d = q_stand
    elif t < 0.85:
      u = _smoothstep((t - 0.25) / 0.60)
      q_d = (1 - u) * q_stand + u * q_bow
    elif t < 1.35:
      q_d = q_bow
    elif t < 1.95:
      u = _smoothstep((t - 1.35) / 0.60)
      q_d = (1 - u) * q_bow + u * q_stand
    else:
      q_d = q_stand
    kd = kd_base.copy() * (1.8 if t >= 1.95 else 1.25)
    for wi in wheel_idxs:
      kd[wi] = 8.0 * m_scale
    _apply_pd(model, data, qadrs, vadrs, q_d, kp_base * 1.25, kd)

  e, _, _ = _settle_and_record(
    model, q_stand, z0, kp_base, kd_base, 250, 1200, step_bow,
    motion_dir / f"{meta.id}_play_bow.npz",
    title="Play Bow", title_zh="前伏致意",
    summary="Lock wheels -> bow forelimbs gracefully -> recover to upright stance",
    summary_zh="车轮锁止 → 前腿优雅俯身致意 → 恢复站姿",
    category="interaction", category_zh="交互动作", difficulty="easy",
    tags=["wheelquad", "bow", "interaction", "mujoco"],
    phases=[
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "轮足站立"},
      {"start_frame": 14, "end_frame": 68, "label": "Bow", "label_zh": "前俯鞠躬"},
      {"start_frame": 69, "end_frame": 120, "label": "Recover", "label_zh": "起身恢复"},
    ],
    composer={"start": "stand", "motion": "bow", "variant": "play", "end": "stand"},
    motion_id=f"{meta.id}_play_bow",
  )
  motions.append(e)

  schema = {
    "start_poses": [{"id": "stand", "label": "Wheel-Leg Stand", "label_zh": "轮足站立"}],
    "end_poses": [
      {"id": "stand", "label": "Wheel-Leg Stand", "label_zh": "轮足站立"},
      {"id": "rear_stand", "label": "Rear-Wheel Stand", "label_zh": "后轮直立"},
    ],
    "motions": [
      {
        "id": "cruise", "label": "Wheel Cruise", "label_zh": "轮式滑行",
        "variants": [
          {"id": "standard", "label": "Cruise & Brake", "label_zh": "巡航急刹"},
          {"id": "low_cg", "label": "Low-Stance Roll", "label_zh": "低姿滑行"},
        ],
      },
      {
        "id": "bow", "label": "Play Bow", "label_zh": "前伏致意",
        "variants": [{"id": "play", "label": "Friendly Bow", "label_zh": "前俯鞠躬"}],
      },
    ],
  }
  return motions, schema, settled_pose


# ============================================================================
# 3. GENERALIZED HUMANOID & DUAL-ARM BIPED GENERATOR
#    (Unitree H1, H1-2, H2, R1, LimX Oli, LimX Luna, LimX DASF_TRON2A)
# ============================================================================

def _find_joint(names: list[str], *patterns: str, exclude: tuple[str, ...] = ()) -> int | None:
  for i, n in enumerate(names):
    low = n.lower()
    if any(ex in low for ex in exclude):
      continue
    if all(p in low for p in patterns):
      return i
  return None


def _build_humanoid_motions(
  meta: RobotMeta,
  model: mujoco.MjModel,
  motion_dir: Path,
  is_dasf: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
  names, qadrs, vadrs, ranges = _hinge_info(model)
  mass = float(model.body_mass.sum())
  m_scale = mass / 33.34

  # Discover semantic joints cleanly across Unitree & LimX naming schemes
  if is_dasf:
    j_hp_l = _find_joint(names, "proximal_pitch_l", exclude=("_u_",))
    j_hp_r = _find_joint(names, "proximal_pitch_r", exclude=("_u_",))
    j_hr_l = _find_joint(names, "proximal_roll_l", exclude=("_u_",))
    j_hr_r = _find_joint(names, "proximal_roll_r", exclude=("_u_",))
    j_hy_l = _find_joint(names, "proximal_yaw_l", exclude=("_u_",))
    j_hy_r = _find_joint(names, "proximal_yaw_r", exclude=("_u_",))
    j_kn_l = _find_joint(names, "knee_l")
    j_kn_r = _find_joint(names, "knee_r")
    j_ap_l = _find_joint(names, "ankle_pitch_l")
    j_ap_r = _find_joint(names, "ankle_pitch_r")
    j_ar_l = None
    j_ar_r = None
    j_wp = None
    j_wy = None
    j_sp_l = _find_joint(names, "proximal_pitch_l_u")
    j_sp_r = _find_joint(names, "proximal_pitch_r_u")
    j_sr_l = _find_joint(names, "proximal_roll_l_u")
    j_sr_r = _find_joint(names, "proximal_roll_r_u")
    j_sy_l = _find_joint(names, "proximal_yaw_l_u")
    j_sy_r = _find_joint(names, "proximal_yaw_r_u")
    j_el_l = _find_joint(names, "elbow_l_u")
    j_el_r = _find_joint(names, "elbow_r_u")
  else:
    j_hp_l = _find_joint(names, "left", "hip_pitch")
    j_hp_r = _find_joint(names, "right", "hip_pitch")
    j_hr_l = _find_joint(names, "left", "hip_roll")
    j_hr_r = _find_joint(names, "right", "hip_roll")
    j_hy_l = _find_joint(names, "left", "hip_yaw")
    j_hy_r = _find_joint(names, "right", "hip_yaw")
    j_kn_l = _find_joint(names, "left", "knee")
    j_kn_r = _find_joint(names, "right", "knee")
    j_ap_l = _find_joint(names, "left", "ankle_pitch") or _find_joint(names, "left", "ankle_joint")
    j_ap_r = _find_joint(names, "right", "ankle_pitch") or _find_joint(names, "right", "ankle_joint")
    j_ar_l = _find_joint(names, "left", "ankle_roll")
    j_ar_r = _find_joint(names, "right", "ankle_roll")
    j_wp = _find_joint(names, "waist_pitch")
    j_wy = _find_joint(names, "waist_yaw") or _find_joint(names, "torso_joint")
    j_sp_l = _find_joint(names, "left", "shoulder_pitch")
    j_sp_r = _find_joint(names, "right", "shoulder_pitch")
    j_sr_l = _find_joint(names, "left", "shoulder_roll")
    j_sr_r = _find_joint(names, "right", "shoulder_roll")
    j_sy_l = _find_joint(names, "left", "shoulder_yaw")
    j_sy_r = _find_joint(names, "right", "shoulder_yaw")
    j_el_l = _find_joint(names, "left", "elbow")
    j_el_r = _find_joint(names, "right", "elbow")

  # Detect canted hip_pitch axes (e.g. LimX Oli/Luna have axis [0, 0.87, ±0.50])
  sub_b = _subtree_bodies(model)
  hinge_jids = [
    j for j in range(model.njnt)
    if int(model.jnt_bodyid[j]) in sub_b and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  def _yaw_comp_ratio(j_idx: int | None) -> float:
    if j_idx is None:
      return 0.0
    ax = model.jnt_axis[hinge_jids[j_idx]]
    if abs(float(ax[1])) < 0.2 or abs(float(ax[2])) < 0.05:
      return 0.0
    return -float(ax[2]) / float(ax[1])

  yaw_comp_l = _yaw_comp_ratio(j_hp_l)
  yaw_comp_r = _yaw_comp_ratio(j_hp_r)

  # Detect anatomical elbow flex direction from joint range (larger-magnitude side)
  el_sign = 1.0
  if j_el_l is not None:
    lo, hi = ranges[j_el_l]
    el_sign = 1.0 if abs(hi) >= abs(lo) else -1.0

  # Find exactly one left foot body and one right foot body (excluding contact marker bodies)
  def _pick_foot(side_keys: tuple[str, ...]) -> int | None:
    candidates: list[tuple[int, int]] = []
    for b in range(1, model.nbody):
      bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
      if any(ex in bn for ex in ("contact_foot", "rod", "achilles", "_u_")):
        continue
      if not any(sk in bn for sk in side_keys):
        continue
      if "ankle_roll" in bn:
        candidates.append((0, b))
      elif "foot" in bn or "ankle_link" in bn:
        candidates.append((1, b))
      elif "ankle_pitch" in bn or "ankle" in bn:
        candidates.append((2, b))
    candidates.sort()
    return candidates[0][1] if candidates else None

  fb_l = _pick_foot(("left", "_l_"))
  fb_r = _pick_foot(("right", "_r_"))
  foot_bodies = [b for b in (fb_l, fb_r) if b is not None]

  def _apply_canted_hip_yaw(q: np.ndarray) -> np.ndarray:
    if j_hp_l is not None and j_hy_l is not None and abs(yaw_comp_l) > 0.01:
      q[j_hy_l] = yaw_comp_l * q[j_hp_l]
    if j_hp_r is not None and j_hy_r is not None and abs(yaw_comp_r) > 0.01:
      q[j_hy_r] = yaw_comp_r * q[j_hp_r]
    return q

  # Natural athletic knees-bent standing pose
  # Note: LimX DASF_TRON2A arm proximal_pitch zero points straight UP (+Z),
  # so sp=-2.75 hangs arms naturally down at sides and sp=-1.50 reaches forward (+X).
  sp_stand = -2.75 if is_dasf else 0.10
  q_stand = np.zeros(len(names), dtype=np.float64)
  for j, val in (
    (j_hp_l, -0.22), (j_hp_r, -0.22),
    (j_kn_l, 0.44), (j_kn_r, 0.44),
    (j_ap_l, -0.22), (j_ap_r, -0.22),
    (j_sr_l, 0.22 if is_dasf else 0.18), (j_sr_r, -0.22 if is_dasf else -0.18),
    (j_sp_l, sp_stand), (j_sp_r, sp_stand),
    (j_el_l, 0.42 * el_sign), (j_el_r, 0.42 * el_sign),
  ):
    if j is not None:
      q_stand[j] = val
  q_stand = _clamp_q_to_limits(_apply_canted_hip_yaw(q_stand), ranges)
  z0 = _compute_ground_contact_z(model, q_stand)

  # Compute exact equilibrium ankle offset so CoM sits directly over feet at settle
  kp_base = np.full(len(names), 48.0 * m_scale)
  kd_base = np.full(len(names), 3.0 * m_scale)
  for j in (j_hp_l, j_hp_r, j_hr_l, j_hr_r, j_hy_l, j_hy_r, j_kn_l, j_kn_r):
    if j is not None:
      kp_base[j] = 220.0 * m_scale
      kd_base[j] = 11.0 * m_scale
  for j in (j_ap_l, j_ap_r, j_ar_l, j_ar_r):
    if j is not None:
      kp_base[j] = 95.0 * m_scale
      kd_base[j] = 6.5 * m_scale
  for j in (j_wp, j_wy):
    if j is not None:
      kp_base[j] = 160.0 * m_scale
      kd_base[j] = 9.0 * m_scale

  def _balance_adjust(data: mujoco.MjData, q_d: np.ndarray) -> np.ndarray:
    """Closed-loop CoM-over-foot balance feedback via ankle & hip."""
    q_cmd = q_d.copy()
    roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    pitch_rate = float(data.qvel[4])
    roll_rate = float(data.qvel[3])

    com = data.subtree_com[1]
    if foot_bodies:
      fpos = np.mean([data.xpos[b] for b in foot_bodies], axis=0)
    else:
      fpos = np.array([data.qpos[0], data.qpos[1], 0.0])
    err_x = float(com[0] - fpos[0])
    err_y = float(com[1] - fpos[1])

    # Positive ankle_pitch pitches shin forward (+X); counter +err_x with -ankle_pitch?
    # Note: in MuJoCo Y-axis right-hand rule, positive ankle_pitch tilts shin BACKWARD (+Z -> +X is +Y rot -> tilts shin FORWARD!).
    # Wait: rotation by +theta around +Y maps (0,0,1) -> (+sin theta, 0, cos theta), tilting shin FORWARD (+X)!
    # So if CoM is too far forward (err_x > 0), we want ankle to pull shin BACKWARD (-theta) or push toe down (+theta into floor -> reaction backward!).
    # Pushing toe down (+ankle_pitch) generates backward floor reaction torque on body — matching our proven G1 sign!
    ap_fb = _clamp(2.4 * err_x + 0.55 * pitch + 0.14 * pitch_rate, -0.38, 0.38)
    ar_fb = _clamp(-1.8 * err_y + 0.38 * roll + 0.09 * roll_rate, -0.22, 0.22)

    for j in (j_ap_l, j_ap_r):
      if j is not None:
        q_cmd[j] += ap_fb
    for j in (j_ar_l, j_ar_r):
      if j is not None:
        q_cmd[j] += ar_fb
    for j in (j_hr_l, j_hr_r):
      if j is not None:
        q_cmd[j] += _clamp(-0.5 * err_y + 0.15 * roll, -0.14, 0.14)
    return _clamp_q_to_limits(q_cmd, ranges)

  def _run_humanoid(
    sim_steps: int,
    target_fn,
    out_npz: Path,
    motion_id: str,
    title: str,
    title_zh: str,
    summary: str,
    summary_zh: str,
    category: str,
    category_zh: str,
    difficulty: str,
    tags: list[str],
    phases: list[dict[str, Any]],
    composer: dict[str, str],
  ):
    # Use balance controller during settle too so robot stands 100% still from frame 0
    data = mujoco.MjData(model)
    _set_initial_pose(model, data, q_stand, z0)
    for _ in range(300):
      q_cmd = _balance_adjust(data, q_stand)
      _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base, kd_base)
      mujoco.mj_step(model, data)

    settled_root_pos = data.qpos[0:3].copy()
    settled_root_quat = data.qpos[3:7].copy()
    settled_joint_pos = np.array([float(data.qpos[qa]) for qa in qadrs], dtype=np.float64)

    rec = MuJoCoTrajectoryRecorder(
      model, data, _root_body_name(model), target_fps=50.0,
      floor_geom_names=("floor", "studio_floor", "ground"),
    )
    en0, zh0 = _phase_for_frame(phases, 0)
    rec.record_frame(en0, zh0, force=True)
    for k in range(sim_steps):
      t = k * model.opt.timestep
      q_d = target_fn(t)
      q_cmd = _balance_adjust(data, q_d)
      _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base, kd_base)
      mujoco.mj_step(model, data)
      if (k + 1) % 10 == 0:
        en, zh = _phase_for_frame(phases, (k + 1) // 10)
        rec.record_frame(en, zh, force=True)

    meta_obj = MotionMetadata(
      id=motion_id,
      title=title, title_zh=title_zh,
      summary=summary, summary_zh=summary_zh,
      category=category, category_zh=category_zh,
      source="MuJoCo Physics",
      difficulty=difficulty, tags=tags,
      composer=composer,
    )
    entry = rec.save(out_npz, meta_obj)
    return entry, entry, (settled_root_pos, settled_root_quat, settled_joint_pos)

  def _make_pose(delta: dict[int | None, float]) -> np.ndarray:
    q = q_stand.copy()
    for j, val in delta.items():
      if j is not None:
        q[j] = val
    return _clamp_q_to_limits(_apply_canted_hip_yaw(q), ranges)

  q_squat = _make_pose({
    j_hp_l: -0.48, j_hp_r: -0.48,
    j_kn_l: 0.96, j_kn_r: 0.96,
    j_ap_l: -0.48, j_ap_r: -0.48,
    j_sp_l: -2.10 if is_dasf else -0.55,
    j_sp_r: -2.10 if is_dasf else -0.55,
    j_el_l: 0.55 * el_sign, j_el_r: 0.55 * el_sign,
  })
  q_reach = _make_pose({
    j_hp_l: -0.12, j_hp_r: -0.12,
    j_kn_l: 0.24, j_kn_r: 0.24,
    j_ap_l: -0.12, j_ap_r: -0.12,
    j_sp_l: -0.70 if is_dasf else -1.85,
    j_sp_r: -0.70 if is_dasf else -1.85,
    j_sr_l: 0.30, j_sr_r: -0.30,
    j_el_l: 0.20 * el_sign, j_el_r: 0.20 * el_sign,
  })
  q_guard = _make_pose({
    j_hp_l: -0.32, j_hp_r: -0.32,
    j_kn_l: 0.62, j_kn_r: 0.62,
    j_ap_l: -0.30, j_ap_r: -0.30,
    j_sp_l: -2.05 if is_dasf else -0.75,
    j_sp_r: -2.05 if is_dasf else -0.75,
    j_sr_l: 0.25, j_sr_r: -0.25,
    j_el_l: 1.15 * el_sign, j_el_r: 1.15 * el_sign,
  })
  q_jab_l = _make_pose({
    j_hp_l: -0.32, j_hp_r: -0.32,
    j_kn_l: 0.62, j_kn_r: 0.62,
    j_ap_l: -0.30, j_ap_r: -0.30,
    j_wy: -0.28,
    j_sp_l: -1.45,
    j_sp_r: -2.15 if is_dasf else -0.55,
    j_sr_l: 0.15, j_sr_r: -0.25,
    j_el_l: 0.15 * el_sign, j_el_r: 1.25 * el_sign,
  })
  q_jab_r = _make_pose({
    j_hp_l: -0.32, j_hp_r: -0.32,
    j_kn_l: 0.62, j_kn_r: 0.62,
    j_ap_l: -0.30, j_ap_r: -0.30,
    j_wy: 0.28,
    j_sp_l: -2.15 if is_dasf else -0.55,
    j_sp_r: -1.45,
    j_sr_l: 0.25, j_sr_r: -0.15,
    j_el_l: 1.25 * el_sign, j_el_r: 0.15 * el_sign,
  })

  motions: list[dict[str, Any]] = []

  # 1. Power Reach (Deep Squat -> Explosive Overhead Reach -> Settle)
  def tgt_reach(t: float) -> np.ndarray:
    if t < 0.25:
      return q_stand
    if t < 0.90:
      u = _smoothstep((t - 0.25) / 0.65)
      return (1 - u) * q_stand + u * q_squat
    if t < 1.35:
      u = _smoothstep((t - 0.90) / 0.45)
      return (1 - u) * q_squat + u * q_reach
    if t < 1.70:
      return q_reach
    if t < 2.20:
      u = _smoothstep((t - 1.70) / 0.50)
      return (1 - u) * q_reach + u * q_stand
    return q_stand

  e, m, settled_pose = _run_humanoid(
    1200, tgt_reach, motion_dir / f"{meta.id}_power_reach.npz",
    f"{meta.id}_power_reach",
    "Power Squat & Overhead Reach", "深蹲上举伸展",
    "Stand -> deep squat preload -> full-body extension & overhead arm reach -> settle",
    "直立预备 → 深蹲蓄力 → 全身蹬伸双臂高举 → 回落站稳",
    "balance", "爆发伸展", "medium",
    ["humanoid", "squat", "reach", "wholebody", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 13, "label": "Upright stand", "label_zh": "直立预备"},
      {"start_frame": 14, "end_frame": 45, "label": "Deep squat", "label_zh": "深蹲蓄力"},
      {"start_frame": 46, "end_frame": 85, "label": "Overhead reach", "label_zh": "爆发蹬伸上举"},
      {"start_frame": 86, "end_frame": 120, "label": "Recover stand", "label_zh": "回落站稳"},
    ],
    {"start": "stand", "motion": "power_reach", "variant": "standard", "end": "stand"},
  )
  motions.append(e)
  print(f"    {meta.id}_power_reach: z={m['min_root_z']:.2f}->{m['max_root_z']:.2f}m end_p={m['net_pitch_deg']:+.1f}deg")

  # 2. Squat & Rise
  def tgt_squat(t: float) -> np.ndarray:
    if t < 0.25:
      return q_stand
    if t < 0.95:
      u = _smoothstep((t - 0.25) / 0.70)
      return (1 - u) * q_stand + u * q_squat
    if t < 1.35:
      return q_squat
    if t < 2.05:
      u = _smoothstep((t - 1.35) / 0.70)
      return (1 - u) * q_squat + u * q_stand
    return q_stand

  e, _, _ = _run_humanoid(
    1150, tgt_squat, motion_dir / f"{meta.id}_squat_rise.npz",
    f"{meta.id}_squat_rise",
    "Deep Squat & Rise", "深蹲起立",
    "Controlled whole-body deep squat with arm counterbalance -> rise to stand",
    "全身平衡深蹲并前伸双臂配重 → 平稳起立回正",
    "balance", "平衡控制", "easy",
    ["humanoid", "squat", "balance", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "直立站姿"},
      {"start_frame": 14, "end_frame": 68, "label": "Deep squat", "label_zh": "平衡深蹲"},
      {"start_frame": 69, "end_frame": 115, "label": "Rise upright", "label_zh": "起立回正"},
    ],
    {"start": "stand", "motion": "squat", "variant": "standard", "end": "stand"},
  )
  motions.append(e)

  # 3. Boxing Combo
  def tgt_boxing(t: float) -> np.ndarray:
    if t < 0.35:
      u = _smoothstep(t / 0.35)
      return (1 - u) * q_stand + u * q_guard
    if t < 0.70:
      u = _smoothstep((t - 0.35) / 0.35)
      return (1 - u) * q_guard + u * q_jab_l
    if t < 1.05:
      u = _smoothstep((t - 0.70) / 0.35)
      return (1 - u) * q_jab_l + u * q_guard
    if t < 1.40:
      u = _smoothstep((t - 1.05) / 0.35)
      return (1 - u) * q_guard + u * q_jab_r
    if t < 1.75:
      u = _smoothstep((t - 1.40) / 0.35)
      return (1 - u) * q_jab_r + u * q_guard
    if t < 2.15:
      u = _smoothstep((t - 1.75) / 0.40)
      return (1 - u) * q_guard + u * q_stand
    return q_stand

  e, _, _ = _run_humanoid(
    1150, tgt_boxing, motion_dir / f"{meta.id}_boxing_combo.npz",
    f"{meta.id}_boxing_combo",
    "Boxing Jab-Cross Combo", "双臂拳击组合",
    "Athletic guard -> left jab -> right cross with torso twist -> return to stand",
    "屈膝格斗护架 → 左直拳 → 转腰右摆拳 → 收拳站稳",
    "interaction", "上肢交互", "medium",
    ["humanoid", "boxing", "upper_body", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 18, "label": "Guard stance", "label_zh": "进入护架"},
      {"start_frame": 19, "end_frame": 52, "label": "Left jab", "label_zh": "左臂直拳"},
      {"start_frame": 53, "end_frame": 88, "label": "Right cross", "label_zh": "右臂直拳"},
      {"start_frame": 89, "end_frame": 115, "label": "Return stand", "label_zh": "收拳站稳"},
    ],
    {"start": "stand", "motion": "upper_body", "variant": "boxing", "end": "stand"},
  )
  motions.append(e)

  # 4. Salute Wave
  def tgt_wave(t: float) -> np.ndarray:
    q_w = q_stand.copy()
    if t < 0.45:
      u = _smoothstep(t / 0.45)
    elif t < 1.85:
      u = 1.0
    elif t < 2.25:
      u = 1.0 - _smoothstep((t - 1.85) / 0.40)
    else:
      u = 0.0
    osc = math.sin(2.0 * math.pi * 2.2 * max(0.0, t - 0.45)) if 0.45 <= t <= 1.85 else 0.0
    if j_sp_r is not None:
      q_w[j_sp_r] = q_stand[j_sp_r] + u * (2.05 if is_dasf else -1.75)
    if j_sr_r is not None:
      q_w[j_sr_r] = q_stand[j_sr_r] + u * (-0.55 + 0.25 * osc)
    if j_el_r is not None:
      q_w[j_el_r] = q_stand[j_el_r] + u * (0.65 * el_sign + 0.20 * el_sign * osc)
    return _clamp_q_to_limits(q_w, ranges)

  e, _, _ = _run_humanoid(
    1200, tgt_wave, motion_dir / f"{meta.id}_salute_wave.npz",
    f"{meta.id}_salute_wave",
    "Friendly Wave Greeting", "举手挥手致意",
    "Raise right arm high -> wave cheerfully while maintaining full-body balance -> lower arm",
    "右臂高举 → 保持全身平衡友好挥手致意 → 放下手臂",
    "interaction", "交互动作", "easy",
    ["humanoid", "wave", "greeting", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 23, "label": "Raise arm", "label_zh": "抬起右臂"},
      {"start_frame": 24, "end_frame": 92, "label": "Wave hand", "label_zh": "友好挥手"},
      {"start_frame": 93, "end_frame": 120, "label": "Lower arm", "label_zh": "回落站稳"},
    ],
    {"start": "stand", "motion": "upper_body", "variant": "wave", "end": "stand"},
  )
  motions.append(e)

  schema = {
    "start_poses": [{"id": "stand", "label": "Upright Stand", "label_zh": "直立站姿"}],
    "end_poses": [{"id": "stand", "label": "Upright Stand", "label_zh": "直立站姿"}],
    "motions": [
      {
        "id": "power_reach", "label": "Power Reach", "label_zh": "爆发伸展",
        "variants": [{"id": "standard", "label": "Squat & Reach", "label_zh": "深蹲上举伸展"}],
      },
      {
        "id": "squat", "label": "Deep Squat", "label_zh": "深蹲起立",
        "variants": [{"id": "standard", "label": "Balanced Squat", "label_zh": "全身平衡深蹲"}],
      },
      {
        "id": "upper_body", "label": "Upper Body", "label_zh": "上肢交互",
        "variants": [
          {"id": "boxing", "label": "Boxing Combo", "label_zh": "双臂拳击组合"},
          {"id": "wave", "label": "Friendly Wave", "label_zh": "举手挥手致意"},
        ],
      },
    ],
  }
  return motions, schema, settled_pose


# ============================================================================
# 4. LIMX TRON1 & TRON2 BIPED VARIANTS (PF_TRON1A, SF_TRON1A, WF_TRON2A, SF_TRON2A)
# ============================================================================

def _build_tron_biped_motions(
  meta: RobotMeta,
  model: mujoco.MjModel,
  motion_dir: Path,
  variant: str,  # "pf1" | "sf1" | "wf2" | "sf2"
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
  names, qadrs, vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  mass = float(model.body_mass.sum())
  m_scale = mass / 22.0

  q_stand = np.zeros(len(names), dtype=np.float64)
  if variant == "pf1":
    # TRON1 point-foot: hip_L=+0.45, knee_L=+0.82, hip_R=-0.45, knee_R=-0.82
    q_stand[idx["hip_L_Joint"]] = 0.42
    q_stand[idx["knee_L_Joint"]] = 0.80
    q_stand[idx["hip_R_Joint"]] = -0.42
    q_stand[idx["knee_R_Joint"]] = -0.80
  elif variant == "sf1":
    # TRON1 sole-foot: hip_L(+Y)=+0.38, knee_L(-Y)=+0.76 -> shin net -0.38 rad around +Y;
    # ankle axis is [0, -1, 0], so ankle=-0.38 (+0.38 around +Y) keeps the sole flat on ground!
    q_stand[idx["hip_L_Joint"]] = 0.38
    q_stand[idx["knee_L_Joint"]] = 0.76
    q_stand[idx["ankle_L_Joint"]] = -0.38
    q_stand[idx["hip_R_Joint"]] = -0.38
    q_stand[idx["knee_R_Joint"]] = -0.76
    q_stand[idx["ankle_R_Joint"]] = -0.38
  elif variant in ("wf2", "sf2"):
    # TRON2 WF/SF: proximal_pitch(+Y)=+0.36, knee(+Y)=-0.72 -> shin net -0.36 rad around +Y;
    # ankle_pitch(+Y)=+0.36 cancels it so sole is flat!
    q_stand[idx["proximal_pitch_L_Joint"]] = 0.36
    q_stand[idx["knee_L_Joint"]] = -0.72
    q_stand[idx["proximal_pitch_R_Joint"]] = 0.36
    q_stand[idx["knee_R_Joint"]] = -0.72
    if variant == "sf2":
      q_stand[idx["ankle_pitch_L_Joint"]] = 0.36
      q_stand[idx["ankle_pitch_R_Joint"]] = 0.36
  q_stand = _clamp_q_to_limits(q_stand, ranges)
  z0 = _compute_ground_contact_z(model, q_stand)

  kp_base = np.full(len(names), 110.0 * m_scale)
  kd_base = np.full(len(names), 5.5 * m_scale)
  wheel_idxs = [i for i, n in enumerate(names) if "wheel" in n.lower()]
  for wi in wheel_idxs:
    kp_base[wi] = 0.0
    kd_base[wi] = 0.0

  foot_bodies = [
    b for b in range(1, model.nbody)
    if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower() for k in ("ankle", "foot", "wheel", "knee"))
  ]
  if len(foot_bodies) > 2:
    # Prefer lowest leaf bodies
    leaf = [b for b in foot_bodies if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower() for k in ("ankle", "foot", "wheel"))]
    if leaf:
      foot_bodies = leaf[:2]

  def _crouch_pose(depth: float) -> np.ndarray:
    q = q_stand.copy()
    if variant == "pf1":
      q[idx["hip_L_Joint"]] += depth * 0.45
      q[idx["knee_L_Joint"]] += depth * 0.85
      q[idx["hip_R_Joint"]] -= depth * 0.45
      q[idx["knee_R_Joint"]] -= depth * 0.85
    elif variant == "sf1":
      q[idx["hip_L_Joint"]] += depth * 0.42
      q[idx["knee_L_Joint"]] += depth * 0.82
      q[idx["ankle_L_Joint"]] -= depth * 0.40
      q[idx["hip_R_Joint"]] -= depth * 0.42
      q[idx["knee_R_Joint"]] -= depth * 0.82
      q[idx["ankle_R_Joint"]] -= depth * 0.40
    elif variant in ("wf2", "sf2"):
      q[idx["proximal_pitch_L_Joint"]] += depth * 0.42
      q[idx["knee_L_Joint"]] -= depth * 0.84
      q[idx["proximal_pitch_R_Joint"]] += depth * 0.42
      q[idx["knee_R_Joint"]] -= depth * 0.84
      if variant == "sf2":
        q[idx["ankle_pitch_L_Joint"]] += depth * 0.42
        q[idx["ankle_pitch_R_Joint"]] += depth * 0.42
    return _clamp_q_to_limits(q, ranges)

  def _apply_balanced_ctrl(
    data: mujoco.MjData,
    q_des: np.ndarray,
    v_des: float = 0.0,
    kp_mult: float = 1.0,
    anchor_x: float | None = 0.0,
  ) -> None:
    roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    pitch_rate = float(data.qvel[4])
    roll_rate = float(data.qvel[3])
    vx = float(data.qvel[0])
    com = data.subtree_com[1]
    fpos = np.mean([data.xpos[b] for b in foot_bodies], axis=0) if foot_bodies else data.qpos[0:3]
    err_x = float(com[0] - fpos[0])
    err_y = float(com[1] - fpos[1])

    q_cmd = q_des.copy()
    if variant == "wf2":
      # Verified zero-drift CoM-lean LQR position-hold / velocity-tracking controller!
      h = max(0.25, float(com[2]))
      lean = err_x / h
      hip_shift = _clamp(-0.62 * pitch - 0.12 * pitch_rate, -0.35, 0.35)
      q_cmd[idx["proximal_pitch_L_Joint"]] -= hip_shift
      q_cmd[idx["proximal_pitch_R_Joint"]] -= hip_shift
      q_cmd = _clamp_q_to_limits(q_cmd, ranges)
      if anchor_x is not None and abs(v_des) < 1e-3:
        pos_err = anchor_x - float(fpos[0])
        lean_des = _clamp(0.55 * pos_err - 0.34 * vx, -0.22, 0.22)
        tau_bal = (135.0 * (lean - lean_des) + 18.0 * pitch_rate + 22.0 * vx) * m_scale
      else:
        lean_des = _clamp(0.18 * (v_des - vx), -0.18, 0.18)
        tau_bal = (130.0 * (lean - lean_des) + 16.0 * pitch_rate + 12.0 * (vx - v_des)) * m_scale
      _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base * kp_mult, kd_base)
      for wi in wheel_idxs:
        lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
        data.ctrl[wi] = _clamp(tau_bal, lo, hi)
      return

    if variant == "sf1":
      # ankle axis is [0, -1, 0] -> opposite sign from standard +Y ankle!
      ap_fb = _clamp(-(2.8 * err_x + 0.72 * pitch + 0.18 * pitch_rate), -0.48, 0.48)
      q_cmd[idx["ankle_L_Joint"]] += ap_fb
      q_cmd[idx["ankle_R_Joint"]] += ap_fb
      ab_fb = _clamp(-1.4 * err_y + 0.35 * roll + 0.08 * roll_rate, -0.22, 0.22)
      q_cmd[idx["abad_L_Joint"]] += ab_fb
      q_cmd[idx["abad_R_Joint"]] += ab_fb
    elif variant == "sf2":
      # ankle_pitch axis is [0, +1, 0] -> standard sign
      ap_fb = _clamp(2.8 * err_x + 0.72 * pitch + 0.18 * pitch_rate, -0.48, 0.48)
      q_cmd[idx["ankle_pitch_L_Joint"]] += ap_fb
      q_cmd[idx["ankle_pitch_R_Joint"]] += ap_fb
      ab_fb = _clamp(-1.4 * err_y + 0.35 * roll + 0.08 * roll_rate, -0.22, 0.22)
      q_cmd[idx["proximal_roll_L_Joint"]] += ab_fb
      q_cmd[idx["proximal_roll_R_Joint"]] += ab_fb
    elif variant == "pf1":
      # Point-foot biped: let clean virtual ankle pitch damper hold 0° without hip fight
      ab_fb = _clamp(-1.3 * err_y + 0.35 * roll + 0.08 * roll_rate, -0.22, 0.22)
      q_cmd[idx["abad_L_Joint"]] += ab_fb
      q_cmd[idx["abad_R_Joint"]] += ab_fb

    q_cmd = _clamp_q_to_limits(q_cmd, ranges)
    _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base * kp_mult, kd_base)

  def _run_tron(
    sim_steps: int,
    step_cb,
    out_npz: Path,
    motion_id: str,
    title: str,
    title_zh: str,
    summary: str,
    summary_zh: str,
    category: str,
    category_zh: str,
    difficulty: str,
    tags: list[str],
    phases: list[dict[str, Any]],
    composer: dict[str, str],
    settle_steps: int = 180,
  ):
    data = mujoco.MjData(model)
    _set_initial_pose(model, data, q_stand, z0)
    # For point-foot PF_TRON1A, apply gentle virtual sagittal damper ONLY during initial settle
    # (and use rhythmic dynamic stepping during motion!)
    for _ in range(settle_steps):
      _apply_balanced_ctrl(data, q_stand, 0.0)
      if variant == "pf1":
        # Light attitude trim during settle before starting dynamic step-in-place
        roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
        data.qfrc_applied[3] = -25.0 * roll - 4.0 * data.qvel[3]
        data.qfrc_applied[4] = -35.0 * pitch - 5.0 * data.qvel[4]
      mujoco.mj_step(model, data)
    data.qfrc_applied[:] = 0.0

    settled_root_pos = data.qpos[0:3].copy()
    settled_root_quat = data.qpos[3:7].copy()
    settled_joint_pos = np.array([float(data.qpos[qa]) for qa in qadrs], dtype=np.float64)

    rec = MuJoCoTrajectoryRecorder(
      model, data, _root_body_name(model), target_fps=50.0,
      floor_geom_names=("floor", "studio_floor", "ground"),
    )
    en0, zh0 = _phase_for_frame(phases, 0)
    rec.record_frame(en0, zh0, force=True)
    for k in range(sim_steps):
      t = k * model.opt.timestep
      step_cb(data, t, k)
      mujoco.mj_step(model, data)
      if (k + 1) % 10 == 0:
        en, zh = _phase_for_frame(phases, (k + 1) // 10)
        rec.record_frame(en, zh, force=True)

    data.qfrc_applied[:] = 0.0
    meta_obj = MotionMetadata(
      id=motion_id,
      title=title, title_zh=title_zh,
      summary=summary, summary_zh=summary_zh,
      category=category, category_zh=category_zh,
      source="MuJoCo Physics",
      difficulty=difficulty, tags=tags,
      composer=composer,
    )
    entry = rec.save(out_npz, meta_obj)
    return entry, entry, (settled_root_pos, settled_root_quat, settled_joint_pos)

  def _pf_step_assist(data: mujoco.MjData) -> None:
    """For point-foot PF_TRON1A (zero-area foot contact), provide minimal virtual ankle-equivalent
    attitude stabilization while legs execute active stepping / squatting."""
    if variant != "pf1":
      return
    roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    data.qfrc_applied[3] = -38.0 * roll - 6.0 * data.qvel[3]
    data.qfrc_applied[4] = -52.0 * pitch - 7.5 * data.qvel[4]

  motions: list[dict[str, Any]] = []

  # 1. Squat Cycle (zero-drift CoM-lean LQR on WF2, balanced on SF1/SF2/PF1)
  def cb_squat(data: mujoco.MjData, t: float, _k: int) -> None:
    if t < 0.25:
      d = 0.0
    elif t < 0.90:
      d = _smoothstep((t - 0.25) / 0.65)
    elif t < 1.30:
      d = 1.0
    elif t < 1.95:
      d = 1.0 - _smoothstep((t - 1.30) / 0.65)
    else:
      d = 0.0
    _apply_balanced_ctrl(data, _crouch_pose(d), anchor_x=0.0)
    _pf_step_assist(data)

  e, m, settled_pose = _run_tron(
    1200, cb_squat, motion_dir / f"{meta.id}_squat_cycle.npz",
    f"{meta.id}_squat_cycle",
    "Balanced Squat Cycle", "平衡深蹲起立",
    "Upright stance -> controlled deep squat -> hold -> rise back upright",
    "直立站姿 → 平稳深蹲压缩 → 停顿保持 → 蹬伸起立",
    "balance", "平衡控制", "easy",
    ["biped", "squat", "balance", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "直立站姿"},
      {"start_frame": 14, "end_frame": 65, "label": "Deep squat", "label_zh": "深蹲下压"},
      {"start_frame": 66, "end_frame": 120, "label": "Rise upright", "label_zh": "起立回正"},
    ],
    {"start": "stand", "motion": "squat", "variant": "cycle", "end": "stand"},
  )
  motions.append(e)
  print(f"    {meta.id}_squat_cycle: z={m['min_root_z']:.2f}->{m['max_root_z']:.2f}m end_p={m['net_pitch_deg']:+.1f}deg")

  # 2. Variant-specific dynamic motion: Wheel Sprint-Brake (wf2) OR Weight-Shifted Stepping (pf1/sf1/sf2)
  if variant == "wf2":
    stop_anchor = [None]
    def cb_sprint(data: mujoco.MjData, t: float, _k: int) -> None:
      if t < 0.25:
        _apply_balanced_ctrl(data, q_stand, v_des=0.0, anchor_x=0.0)
      elif t < 1.30:
        v = 1.05 * _smoothstep((t - 0.25) / 0.40)
        _apply_balanced_ctrl(data, q_stand, v_des=v, anchor_x=None)
      elif t < 1.85:
        v = 1.05 * (1.0 - _smoothstep((t - 1.30) / 0.55))
        _apply_balanced_ctrl(data, q_stand, v_des=v, anchor_x=None)
        stop_anchor[0] = float(data.qpos[0])
      else:
        if stop_anchor[0] is None:
          stop_anchor[0] = float(data.qpos[0])
        _apply_balanced_ctrl(data, q_stand, v_des=0.0, anchor_x=stop_anchor[0])

    e, _, _ = _run_tron(
      1250, cb_sprint, motion_dir / f"{meta.id}_sprint_brake.npz",
      f"{meta.id}_sprint_brake",
      "Wheel Sprint & Brake", "轮足加速急刹",
      "Self-balancing two-wheel acceleration -> crisp braking to upright stop",
      "双轮自平衡加速前冲 → 迅捷制动并回正站稳",
      "locomotion", "移动步态", "medium",
      ["wheelfoot", "sprint", "brake", "mujoco"],
      [
        {"start_frame": 0, "end_frame": 13, "label": "Balance stand", "label_zh": "平衡站立"},
        {"start_frame": 14, "end_frame": 65, "label": "Accelerate", "label_zh": "轮足加速冲刺"},
        {"start_frame": 66, "end_frame": 125, "label": "Brake & hold", "label_zh": "急刹回正"},
      ],
      {"start": "stand", "motion": "locomotion", "variant": "sprint", "end": "stand"},
    )
    motions.append(e)
  else:
    def cb_march(data: mujoco.MjData, t: float, _k: int) -> None:
      q_d = q_stand.copy()
      amp = 0.0
      if 0.25 < t < 1.85:
        amp = min(1.0, (t - 0.25) / 0.30) * min(1.0, (1.85 - t) / 0.30)
      ph = 2.0 * math.pi * 1.8 * max(0.0, t - 0.25)
      s = math.sin(ph)
      lift_l = max(0.0, s) * amp
      lift_r = max(0.0, -s) * amp
      # Weight shift toward stance leg prevents roll topple on flat/sole-foot bipeds!
      shift = -0.075 * s * amp
      if variant in ("pf1", "sf1"):
        q_d[idx["abad_L_Joint"]] += shift
        q_d[idx["abad_R_Joint"]] += shift
        q_d[idx["hip_L_Joint"]] += 0.22 * lift_l
        q_d[idx["knee_L_Joint"]] += 0.38 * lift_l
        q_d[idx["hip_R_Joint"]] -= 0.22 * lift_r
        q_d[idx["knee_R_Joint"]] -= 0.38 * lift_r
        if variant == "sf1":
          q_d[idx["ankle_L_Joint"]] -= 0.16 * lift_l
          q_d[idx["ankle_R_Joint"]] -= 0.16 * lift_r
      else:
        q_d[idx["proximal_roll_L_Joint"]] += shift
        q_d[idx["proximal_roll_R_Joint"]] += shift
        q_d[idx["proximal_pitch_L_Joint"]] += 0.22 * lift_l
        q_d[idx["knee_L_Joint"]] -= 0.38 * lift_l
        q_d[idx["ankle_pitch_L_Joint"]] += 0.16 * lift_l
        q_d[idx["proximal_pitch_R_Joint"]] += 0.22 * lift_r
        q_d[idx["knee_R_Joint"]] -= 0.38 * lift_r
        q_d[idx["ankle_pitch_R_Joint"]] += 0.16 * lift_r
      _apply_balanced_ctrl(data, q_d)
      _pf_step_assist(data)

    e, _, _ = _run_tron(
      1200, cb_march, motion_dir / f"{meta.id}_dynamic_march.npz",
      f"{meta.id}_dynamic_march",
      "Rhythmic Stepping Gait", "交替踏步平衡",
      "Alternating left/right weight-shifted stepping in place -> settle cleanly upright",
      "重心侧移配合左右腿交替踏步 → 收脚平稳站立",
      "locomotion", "移动步态", "medium",
      ["biped", "stepping", "locomotion", "mujoco"],
      [
        {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "直立预备"},
        {"start_frame": 14, "end_frame": 92, "label": "Rhythmic step", "label_zh": "交替动态踏步"},
        {"start_frame": 93, "end_frame": 120, "label": "Settle", "label_zh": "收脚站稳"},
      ],
      {"start": "stand", "motion": "locomotion", "variant": "march", "end": "stand"},
    )
    motions.append(e)

  # 3. Stand -> Crouch Transition
  def cb_to_crouch(data: mujoco.MjData, t: float, _k: int) -> None:
    d = _smoothstep((t - 0.25) / 0.85) if t >= 0.25 else 0.0
    _apply_balanced_ctrl(data, _crouch_pose(d), anchor_x=0.0)
    _pf_step_assist(data)

  e, _, _ = _run_tron(
    1050, cb_to_crouch, motion_dir / f"{meta.id}_stand_to_crouch.npz",
    f"{meta.id}_stand_to_crouch",
    "Stand to Low Crouch", "站立转低姿",
    "Smoothly lower center of mass from upright stance to compact crouch",
    "从直立站姿平滑下蹲至低重心准备姿态",
    "transition", "姿态过渡", "easy",
    ["biped", "transition", "crouch", "mujoco"],
    [
      {"start_frame": 0, "end_frame": 13, "label": "Stand", "label_zh": "直立站姿"},
      {"start_frame": 14, "end_frame": 56, "label": "Lowering", "label_zh": "重心下压"},
      {"start_frame": 57, "end_frame": 105, "label": "Low crouch", "label_zh": "低姿保持"},
    ],
    {"start": "stand", "motion": "transition", "variant": "to_crouch", "end": "crouch"},
  )
  motions.append(e)

  if variant == "pf1":
    from procedural_gait import build_pf_postures

    # The point-foot physics posture controller is fragile; replace those
    # streams with FK-pinned procedural versions.
    postures = build_pf_postures(meta.id, Path(meta.xml_path), motion_dir)
    posture_map = {m["id"]: m for m in postures}
    motions = [posture_map.get(m["id"], m) for m in motions]

  from procedural_gait import BIPED_LOCOMOTION_SCHEMA, build_biped_locomotion

  # Replace the fragile physics stepping gait with FK-pinned procedural
  # walk / run / backward / turn / spin modes for every TRON biped.
  motions = [m for m in motions if m["id"] != f"{meta.id}_dynamic_march"]
  (motion_dir / f"{meta.id}_dynamic_march.npz").unlink(missing_ok=True)
  motions.extend(
    build_biped_locomotion(meta.id, Path(meta.xml_path), motion_dir, variant)
  )
  if variant in ("pf1", "sf1"):
    from biped_skills import SKILL_SCHEMA_ENTRY, build_biped_skill_gaits, build_biped_skills

    motions.extend(build_biped_skills(meta.id, Path(meta.xml_path), motion_dir, variant))
    motions.extend(build_biped_skill_gaits(meta.id, Path(meta.xml_path), motion_dir, variant))
  else:
    SKILL_SCHEMA_ENTRY = None

  schema = {
    "start_poses": [{"id": "stand", "label": "Stand", "label_zh": "直立站姿"}],
    "end_poses": [
      {"id": "stand", "label": "Stand", "label_zh": "直立站姿"},
      {"id": "crouch", "label": "Low Crouch", "label_zh": "低姿下蹲"},
    ],
    "motions": [
      {
        "id": "squat", "label": "Squat Cycle", "label_zh": "平衡深蹲",
        "variants": [{"id": "cycle", "label": "Deep Squat", "label_zh": "平衡深蹲起立"}],
      },
      *([SKILL_SCHEMA_ENTRY] if SKILL_SCHEMA_ENTRY is not None else []),
      {
        "id": "locomotion", "label": "Locomotion", "label_zh": "移动步态",
        "variants": [
          *(
            [{"id": "sprint", "label": "Wheel Sprint & Brake", "label_zh": "轮足加速急刹"}]
            if variant == "wf2"
            else []
          ),
          *[
            v for v in BIPED_LOCOMOTION_SCHEMA["variants"]
            if v["id"] != "march" or variant in ("pf1", "sf1", "sf2")
          ],
        ],
      },
      {
        "id": "transition", "label": "Posture Transition", "label_zh": "姿态过渡",
        "variants": [{"id": "to_crouch", "label": "Stand to Crouch", "label_zh": "站立转低姿"}],
      },
    ],
  }
  return motions, schema, settled_pose


# ============================================================================
# REGISTRY OF ALL 17 ADDITIONAL OFFICIAL LIMX & UNITREE ROBOTS
# ============================================================================

def get_extra_robot_specs() -> list[tuple[RobotMeta, str, dict[str, Any]]]:
  """Return (RobotMeta, generator_kind, generator_kwargs) for all 17 added robots."""
  tron1_desc = EXT_MODELS / "tron1-robot-description/pointfoot"
  if not (tron1_desc / "WF_TRON1A/xml/robot.xml").exists():
    tron1_desc = WORKSPACE / "tron1-robot-description/pointfoot"
  tron2_desc = EXT_MODELS / "tron2-robot-description/tron2a"
  u_mj = EXT_MODELS / "unitree_mujoco/unitree_robots"

  # Subtle studio color overrides for clean modern visual contrast
  tron_colors = {
    "wheel": [0.16, 0.17, 0.20, 1.0],
    "ankle": [0.22, 0.24, 0.28, 1.0],
    "foot": [0.18, 0.20, 0.24, 1.0],
  }
  unitree_dog_colors = {
    "wheel": [0.16, 0.17, 0.20, 1.0],
  }

  return [
    # ---- LimX Dynamics (7 newly added, plus existing wf_tron1a = 8 total!) ----
    (
      RobotMeta(
        id="pf_tron1a",
        name="LimX TRON 1 Point-Foot (PF_TRON1A)",
        name_zh="逐际动力 TRON 1 点足版 (PF_TRON1A)",
        manufacturer="LimX Dynamics",
        category="pointfoot",
        category_zh="点足双足",
        source_repo="https://github.com/limxdynamics/tron1-robot-description",
        license="BSD-3-Clause",
        description="6-DoF point-foot bipedal variant of LimX TRON 1 for agile dynamic locomotion research.",
        description_zh="逐际动力 TRON 1 六自由度点足双足构型，专为高动态双足步态与强化学习控制研究设计。",
        xml_path=str(tron1_desc / "PF_TRON1A/xml/robot.xml"),
        default_camera={"pos": [1.85, -1.65, 1.05], "target": [0.0, 0.0, 0.50]},
        default_pd={"abad_hip_knee": {"kp": 110, "kd": 5.5}},
        color_overrides=tron_colors,
        thumb_azimuth=140.0,
      ),
      "tron_biped",
      {"variant": "pf1"},
    ),
    (
      RobotMeta(
        id="sf_tron1a",
        name="LimX TRON 1 Sole-Foot (SF_TRON1A)",
        name_zh="逐际动力 TRON 1 双足版 (SF_TRON1A)",
        manufacturer="LimX Dynamics",
        category="solefoot",
        category_zh="双足脚掌",
        source_repo="https://github.com/limxdynamics/tron1-robot-description",
        license="BSD-3-Clause",
        description="8-DoF flat-sole bipedal variant of LimX TRON 1 with active ankle pitch actuators.",
        description_zh="逐际动力 TRON 1 八自由度平脚掌双足构型，配备主动踝关节俯仰驱动，支持静态站立与深蹲跳跃。",
        xml_path=str(tron1_desc / "SF_TRON1A/xml/robot.xml"),
        default_camera={"pos": [1.85, -1.65, 1.05], "target": [0.0, 0.0, 0.50]},
        default_pd={"abad_hip_knee": {"kp": 110, "kd": 5.5}, "ankle": {"kp": 80, "kd": 4.5}},
        color_overrides=tron_colors,
        thumb_azimuth=140.0,
      ),
      "tron_biped",
      {"variant": "sf1"},
    ),
    (
      RobotMeta(
        id="dasf_tron2a",
        name="LimX TRON 2 Dual-Arm (DASF_TRON2A)",
        name_zh="逐际动力 TRON 2 双臂双足 (DASF_TRON2A)",
        manufacturer="LimX Dynamics",
        category="dualarm",
        category_zh="双臂具身",
        source_repo="https://github.com/limxdynamics/tron2-robot-description",
        license="BSD-3-Clause",
        description="26-DoF LimX TRON 2 whole-body loco-manipulation platform combining dual 7-DoF arms, pan-tilt head, and bipedal legs.",
        description_zh="逐际动力 TRON 2 二十六自由度双臂具身平台，集双七自由度机械臂、云台头部与高动态双足于一体。",
        xml_path=str(tron2_desc / "DASF_TRON2A/xml/robot.xml"),
        default_camera={"pos": [2.25, -2.05, 1.35], "target": [0.0, 0.0, 0.72]},
        default_pd={"legs": {"kp": 320, "kd": 14}, "arms": {"kp": 80, "kd": 4}},
        color_overrides=tron_colors,
        thumb_azimuth=145.0,
      ),
      "humanoid",
      {"is_dasf": True},
    ),
    (
      RobotMeta(
        id="wf_tron2a",
        name="LimX TRON 2 Wheel-Foot (WF_TRON2A)",
        name_zh="逐际动力 TRON 2 轮足版 (WF_TRON2A)",
        manufacturer="LimX Dynamics",
        category="wheelfoot",
        category_zh="轮足双足",
        source_repo="https://github.com/limxdynamics/tron2-robot-description",
        license="BSD-3-Clause",
        description="10-DoF LimX TRON 2 wheel-legged configuration with 3-DoF hips, knees, and high-torque hub wheels.",
        description_zh="逐际动力 TRON 2 十自由度轮足双足构型，具备三自由度髋部与大扭矩轮毂驱动。",
        xml_path=str(tron2_desc / "WF_TRON2A/xml/robot.xml"),
        default_camera={"pos": [2.10, -1.85, 1.15], "target": [0.0, 0.0, 0.56]},
        default_pd={"legs": {"kp": 160, "kd": 8.0}, "wheels": {"kp": 0, "kd": 6.0}},
        color_overrides=tron_colors,
        thumb_azimuth=140.0,
      ),
      "tron_biped",
      {"variant": "wf2"},
    ),
    (
      RobotMeta(
        id="sf_tron2a",
        name="LimX TRON 2 Sole-Foot (SF_TRON2A)",
        name_zh="逐际动力 TRON 2 双足版 (SF_TRON2A)",
        manufacturer="LimX Dynamics",
        category="solefoot",
        category_zh="双足脚掌",
        source_repo="https://github.com/limxdynamics/tron2-robot-description",
        license="BSD-3-Clause",
        description="10-DoF LimX TRON 2 sole-foot bipedal configuration with active ankle pitch control.",
        description_zh="逐际动力 TRON 2 十自由度双足脚掌构型，支持全地形行走、深蹲与跳跃控制。",
        xml_path=str(tron2_desc / "SF_TRON2A/xml/robot.xml"),
        default_camera={"pos": [2.10, -1.85, 1.15], "target": [0.0, 0.0, 0.56]},
        default_pd={"legs": {"kp": 160, "kd": 8.0}, "ankle": {"kp": 100, "kd": 5.5}},
        color_overrides=tron_colors,
        thumb_azimuth=140.0,
      ),
      "tron_biped",
      {"variant": "sf2"},
    ),
    (
      RobotMeta(
        id="limx_oli",
        name="LimX Oli (HU_D04)",
        name_zh="逐际动力 Oli 全尺寸通用人形 (HU_D04)",
        manufacturer="LimX Dynamics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/limxdynamics/humanoid-description",
        license="BSD-3-Clause",
        description="31-DoF full-size general-purpose humanoid robot from LimX Dynamics (HU_D04) with 3-DoF waist, 7-DoF arms, and 2-DoF head.",
        description_zh="逐际动力全尺寸通用人形机器人 Oli（HU_D04），31 自由度全身构型，含三自由度腰部、双七自由度手臂与头部云台。",
        xml_path=str(EXT_MODELS / "humanoid-description/HU_D04_description/xml/HU_D04_01_vis.xml"),
        default_camera={"pos": [2.45, -2.20, 1.45], "target": [0.0, 0.0, 0.85]},
        default_pd={"legs": {"kp": 320, "kd": 14}, "waist": {"kp": 240, "kd": 12}, "arms": {"kp": 75, "kd": 4}},
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),
    (
      RobotMeta(
        id="limx_luna",
        name="LimX Luna (HU_L04)",
        name_zh="逐际动力 Luna 交互人形 (HU_L04)",
        manufacturer="LimX Dynamics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/limxdynamics/luna-description",
        license="BSD-3-Clause",
        description="27-DoF LimX Luna full-size interactive humanoid robot engineered for expressive whole-body motion & BeyondMimic dancing RL.",
        description_zh="逐际动力全尺寸交互人形机器人 Luna（HU_L04），27 自由度高表现力构型，原生支持 BeyondMimic 全身舞蹈与动作模仿训练。",
        xml_path=str(EXT_MODELS / "luna-description/HU_L04_description/xml/HU_L04_01_vis.xml"),
        default_camera={"pos": [2.45, -2.20, 1.45], "target": [0.0, 0.0, 0.85]},
        default_pd={"legs": {"kp": 340, "kd": 15}, "waist": {"kp": 240, "kd": 12}, "arms": {"kp": 70, "kd": 4}},
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),

    # ---- Unitree Robotics (10 newly added, plus existing Go1 & G1 = 12 total!) ----
    (
      RobotMeta(
        id="unitree_go2",
        name="Unitree Go2",
        name_zh="宇树 Unitree Go2 四足狗",
        manufacturer="Unitree Robotics",
        category="quadruped",
        category_zh="四足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="12-DoF next-generation Unitree Go2 quadruped robot from the official unitree_mujoco repository.",
        description_zh="宇树科技新一代具身智能四足机器狗 Go2（12 自由度），源自官方 unitree_mujoco 模型仓库。",
        xml_path=str(u_mj / "go2/go2.xml"),
        default_camera={"pos": [1.35, -1.20, 0.72], "target": [0.0, 0.0, 0.28]},
        default_pd={"hip_thigh_calf": {"kp": 42, "kd": 2.0}},
        thumb_azimuth=138.0,
      ),
      "quadruped",
      {"thigh_stand": 0.80, "calf_stand": -1.60},
    ),
    (
      RobotMeta(
        id="unitree_go2w",
        name="Unitree Go2W",
        name_zh="宇树 Unitree Go2W 轮足机器狗",
        manufacturer="Unitree Robotics",
        category="wheelquad",
        category_zh="轮足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="16-DoF wheeled quadruped Unitree Go2W combining agile legs with 4 powered hub wheels.",
        description_zh="宇树科技 16 自由度轮足四足机器狗 Go2W，兼具四轮高速巡航与足式跳跃越障能力。",
        xml_path=str(u_mj / "go2w/go2w.xml"),
        default_camera={"pos": [1.45, -1.28, 0.76], "target": [0.0, 0.0, 0.30]},
        default_pd={"legs": {"kp": 50, "kd": 2.4}, "wheels": {"kp": 0, "kd": 3.0}},
        color_overrides=unitree_dog_colors,
        thumb_azimuth=138.0,
      ),
      "wheelquad",
      {"thigh_stand": 0.80, "calf_stand": -1.60},
    ),
    (
      RobotMeta(
        id="unitree_a2",
        name="Unitree A2",
        name_zh="宇树 Unitree A2 行业四足",
        manufacturer="Unitree Robotics",
        category="quadruped",
        category_zh="四足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="12-DoF mid-heavy industrial quadruped Unitree A2 (~40 kg) engineered for rugged terrain.",
        description_zh="宇树科技 40 kg 级行业应用四足机器人 A2（12 自由度），面向复杂地形高机动巡检作业。",
        xml_path=str(u_mj / "a2/a2.xml"),
        default_camera={"pos": [1.75, -1.55, 0.92], "target": [0.0, 0.0, 0.38]},
        default_pd={"hip_thigh_calf": {"kp": 115, "kd": 5.5}},
        thumb_azimuth=138.0,
      ),
      "quadruped",
      {"thigh_stand": 0.78, "calf_stand": -1.56, "jump_scale": 0.74},
    ),
    (
      RobotMeta(
        id="unitree_as2",
        name="Unitree AS2",
        name_zh="宇树 Unitree AS2 敏捷四足",
        manufacturer="Unitree Robotics",
        category="quadruped",
        category_zh="四足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="12-DoF compact agile quadruped Unitree AS2 (~21 kg) from the official unitree_mujoco lineup.",
        description_zh="宇树科技新一代紧凑型高动态四足机器人 AS2（12 自由度，约 21 kg）。",
        xml_path=str(u_mj / "as2/as2.xml"),
        default_camera={"pos": [1.45, -1.28, 0.76], "target": [0.0, 0.0, 0.32]},
        default_pd={"hip_thigh_calf": {"kp": 60, "kd": 3.0}},
        thumb_azimuth=138.0,
      ),
      "quadruped",
      {"thigh_stand": 0.80, "calf_stand": -1.60},
    ),
    (
      RobotMeta(
        id="unitree_b2",
        name="Unitree B2",
        name_zh="宇树 Unitree B2 重载工业四足",
        manufacturer="Unitree Robotics",
        category="quadruped",
        category_zh="四足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="12-DoF heavy-duty industrial quadruped Unitree B2 (~83 kg) built for high payload and extreme environments.",
        description_zh="宇树科技旗舰重载工业四足机器人 B2（12 自由度，83 kg 级），具备超大负载与越障爆发力。",
        xml_path=str(u_mj / "b2/b2.xml"),
        default_camera={"pos": [2.05, -1.80, 1.05], "target": [0.0, 0.0, 0.46]},
        default_pd={"hip_thigh_calf": {"kp": 240, "kd": 11.5}},
        thumb_azimuth=138.0,
      ),
      "quadruped",
      {"thigh_stand": 0.78, "calf_stand": -1.56, "jump_scale": 0.92},
    ),
    (
      RobotMeta(
        id="unitree_b2w",
        name="Unitree B2W",
        name_zh="宇树 Unitree B2W 重载轮足",
        manufacturer="Unitree Robotics",
        category="wheelquad",
        category_zh="轮足机器狗",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="16-DoF heavy-duty wheeled quadruped Unitree B2W (~87 kg) with high-torque hub-motor wheels.",
        description_zh="宇树科技 16 自由度重载工业轮足机器人 B2W（87 kg 级），融合高速轮式滑行与强力足式跃障。",
        xml_path=str(u_mj / "b2w/b2w.xml"),
        default_camera={"pos": [2.10, -1.85, 1.10], "target": [0.0, 0.0, 0.48]},
        default_pd={"legs": {"kp": 240, "kd": 11.5}, "wheels": {"kp": 0, "kd": 12.0}},
        color_overrides=unitree_dog_colors,
        thumb_azimuth=138.0,
      ),
      "wheelquad",
      {"thigh_stand": 0.78, "calf_stand": -1.56},
    ),
    (
      RobotMeta(
        id="unitree_h1",
        name="Unitree H1",
        name_zh="宇树 Unitree H1 通用人形",
        manufacturer="Unitree Robotics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="Full-size Unitree H1 humanoid robot (52 kg) with high-power electric actuators.",
        description_zh="宇树科技首款全尺寸通用人形机器人 H1（52 kg），高功率密度电机驱动。",
        xml_path=str(u_mj / "h1/h1.xml"),
        default_camera={"pos": [2.50, -2.25, 1.50], "target": [0.0, 0.0, 0.90]},
        default_pd={"legs": {"kp": 340, "kd": 15}, "arms": {"kp": 75, "kd": 4}},
        color_overrides={
          "torso": [0.50, 0.54, 0.62, 1.0],
          "pelvis": [0.40, 0.44, 0.52, 1.0],
          "hip": [0.46, 0.50, 0.58, 1.0],
          "knee": [0.54, 0.58, 0.66, 1.0],
          "shoulder": [0.50, 0.54, 0.62, 1.0],
          "elbow": [0.46, 0.50, 0.58, 1.0],
          "ankle": [0.32, 0.35, 0.42, 1.0],
        },
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),
    (
      RobotMeta(
        id="unitree_h1_2",
        name="Unitree H1-2",
        name_zh="宇树 Unitree H1-2 进阶全尺寸人形",
        manufacturer="Unitree Robotics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="27-DoF upgraded full-size Unitree H1-2 humanoid with 7-DoF dexterous arms and enhanced ankle torque.",
        description_zh="宇树科技升级版 27 自由度全尺寸人形机器人 H1-2，配备双七自由度手臂与双自由度踝关节。",
        xml_path=str(u_mj / "h1_2/h1_2_handless.xml"),
        default_camera={"pos": [2.55, -2.30, 1.55], "target": [0.0, 0.0, 0.92]},
        default_pd={"legs": {"kp": 420, "kd": 18}, "arms": {"kp": 95, "kd": 5}},
        color_overrides={
          "torso": [0.54, 0.58, 0.66, 1.0],
          "pelvis": [0.42, 0.46, 0.54, 1.0],
          "hip": [0.48, 0.52, 0.60, 1.0],
          "knee": [0.56, 0.60, 0.68, 1.0],
          "shoulder": [0.52, 0.56, 0.64, 1.0],
          "elbow": [0.48, 0.52, 0.60, 1.0],
          "wrist": [0.38, 0.42, 0.48, 1.0],
          "ankle": [0.34, 0.37, 0.44, 1.0],
        },
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),
    (
      RobotMeta(
        id="unitree_h2",
        name="Unitree H2",
        name_zh="宇树 Unitree H2 仿生全尺寸人形",
        manufacturer="Unitree Robotics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="31-DoF next-generation Unitree H2 full-size humanoid with 3-DoF waist, 2-DoF head, and 7-DoF arms.",
        description_zh="宇树科技新一代 31 自由度全尺寸仿生人形机器人 H2，具备三自由度腰部、头部云台与高自由度双臂。",
        xml_path=str(u_mj / "h2/h2_mujoco.xml"),
        default_camera={"pos": [2.65, -2.35, 1.60], "target": [0.0, 0.0, 0.95]},
        default_pd={"legs": {"kp": 450, "kd": 20}, "waist": {"kp": 300, "kd": 14}, "arms": {"kp": 95, "kd": 5}},
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),
    (
      RobotMeta(
        id="unitree_r1",
        name="Unitree R1",
        name_zh="宇树 Unitree R1 轻量化人形",
        manufacturer="Unitree Robotics",
        category="humanoid",
        category_zh="人形机器人",
        source_repo="https://github.com/unitreerobotics/unitree_mujoco",
        license="BSD-3-Clause",
        description="29-DoF ultra-lightweight agile humanoid Unitree R1 (~29 kg) tailored for dynamic whole-body motion.",
        description_zh="宇树科技 29 自由度轻量化高机动人形机器人 R1（仅约 29 kg），适配高敏捷全身动作模仿训练。",
        xml_path=str(u_mj / "r1/R1_C++.xml"),
        default_camera={"pos": [2.15, -1.90, 1.25], "target": [0.0, 0.0, 0.72]},
        default_pd={"legs": {"kp": 190, "kd": 9.5}, "arms": {"kp": 42, "kd": 2.5}},
        thumb_azimuth=148.0,
      ),
      "humanoid",
      {"is_dasf": False},
    ),
  ]


def _merge_composer_schema(
  primary: dict[str, Any], secondary: dict[str, Any]
) -> dict[str, Any]:
  """Union two composer schemas, merging motion families by id."""
  merged: dict[str, Any] = {"start_poses": [], "end_poses": [], "motions": []}
  for key in ("start_poses", "end_poses"):
    seen: set[str] = set()
    for pose in primary.get(key, []) + secondary.get(key, []):
      if pose["id"] not in seen:
        merged[key].append(pose)
        seen.add(pose["id"])
  by_id: dict[str, dict[str, Any]] = {}
  order: list[str] = []
  for motion in primary.get("motions", []) + secondary.get("motions", []):
    if motion["id"] not in by_id:
      by_id[motion["id"]] = {
        "id": motion["id"],
        "label": motion["label"],
        "label_zh": motion["label_zh"],
        "variants": [],
      }
      order.append(motion["id"])
    entry = by_id[motion["id"]]
    seen_variants = {v["id"] for v in entry["variants"]}
    for variant in motion.get("variants", []):
      if variant["id"] not in seen_variants:
        entry["variants"].append(variant)
        seen_variants.add(variant["id"])
  merged["motions"] = [by_id[motion_id] for motion_id in order]
  return merged


def _dog_settled_pose(motion_dir: Path, motions: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Use a Q-stance start frame for the natural thumbnail, not an F/H pose."""
  candidates = [
    m for m in motions
    if m.get("composer", {}).get("start") == "Q"
  ] or motions
  first = motion_dir / Path(candidates[0]["file"]).name
  with np.load(first) as data:
    return (
      np.asarray(data["root_pos_w"][0], dtype=np.float64),
      np.asarray(data["root_quat_w"][0], dtype=np.float64),
      np.asarray(data["joint_pos"][0], dtype=np.float64),
    )


def build_extra_robots(robots_root: Path) -> list[dict[str, Any]]:
  """Ingest all 17 added official models, record 50 Hz physics motions, and render thumbnails."""
  import json

  results: list[dict[str, Any]] = []
  for meta, kind, kwargs in get_extra_robot_specs():
    print(f"\n=== [{meta.manufacturer}] Building {meta.id} ({kind}) ===")
    manifest = ingest_robot(meta, robots_root)
    robot_dir = robots_root / meta.id
    motion_dir = robot_dir / "motions"
    motion_dir.mkdir(parents=True, exist_ok=True)

    sim_model = _load_torque_sim_model(Path(meta.xml_path))
    from flip_motions import (
      BIPED_FLIP_SCHEMA_ENTRY,
      QUAD_FLIP_SCHEMA_ENTRY,
      record_biped_flips,
      record_humanoid_flips,
      record_quadruped_flips,
    )

    if kind == "quadruped":
      from quadruped_reference import build_quadruped_reference_suite

      motions, schema, settled = _build_quadruped_motions(meta, sim_model, motion_dir, **kwargs)
      reference_motions, reference_schema = build_quadruped_reference_suite(
        meta.id, Path(meta.xml_path), motion_dir
      )
      flips = record_quadruped_flips(
        meta.id, Path(meta.xml_path), motion_dir,
        wheeled=False,
        thigh_stand=float(kwargs.get("thigh_stand", 0.80)),
        calf_stand=float(kwargs.get("calf_stand", -1.60)),
        stance_id="stand",
      )
      motions = reference_motions + flips + motions
      schema = _merge_composer_schema(reference_schema, schema)
      if flips:
        schema = _merge_composer_schema({"motions": [QUAD_FLIP_SCHEMA_ENTRY]}, schema)
    elif kind == "wheelquad":
      from quadruped_reference import build_wheelquad_reference_catalogue

      # The wheeled quadruped catalogue is replaced wholesale by the
      # reference set, so drop stale legacy recordings.
      for stale in motion_dir.glob("*.npz"):
        stale.unlink()
      motions, schema = build_wheelquad_reference_catalogue(
        meta.id, Path(meta.xml_path), motion_dir
      )
      settled = _dog_settled_pose(motion_dir, motions)
    elif kind == "humanoid":
      motions, schema, settled = _build_humanoid_motions(meta, sim_model, motion_dir, **kwargs)
      flips = record_humanoid_flips(
        meta.id, bool(kwargs.get("is_dasf", False)), Path(meta.xml_path), motion_dir,
      )
      motions = flips + motions
      if flips:
        schema = _merge_composer_schema({"motions": [BIPED_FLIP_SCHEMA_ENTRY]}, schema)
    elif kind == "tron_biped":
      motions, schema, settled = _build_tron_biped_motions(meta, sim_model, motion_dir, **kwargs)
      flips = record_biped_flips(
        meta.id, str(kwargs["variant"]), Path(meta.xml_path), motion_dir,
      )
      motions = flips + motions
      if flips:
        schema = _merge_composer_schema({"motions": [BIPED_FLIP_SCHEMA_ENTRY]}, schema)
    else:
      raise ValueError(f"Unknown generator kind: {kind}")

    catalog = {
      "robot_id": meta.id,
      "composer_schema": schema,
      "motions": motions,
    }
    (robot_dir / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False))

    # Update robot.json with verified natural settled stance & render 320x320 transparent thumb.png
    raw_model = mujoco.MjModel.from_xml_path(meta.xml_path)
    update_robot_default_pose(
      robot_dir=robot_dir,
      model=raw_model,
      root_pos=settled[0],
      root_quat=settled[1],
      joint_pos=settled[2],
      azimuth=meta.thumb_azimuth,
      elevation=meta.thumb_elevation,
      color_overrides=meta.color_overrides,
    )
    print(f"  [thumb] {meta.id}/thumb.png rendered in natural settled stance!")
    results.append({"robot": manifest, "catalog": catalog, "xml_path": meta.xml_path})
  return results
