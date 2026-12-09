"""Build all robot web assets and MuJoCo physics trajectories for Robot Motion Studio.

Run with SuperMimic's Python (which has mujoco, trimesh, numpy, scipy, and mjlab):
  python pipeline/build_all.py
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
WORKSPACE_ROOT = STUDIO_ROOT.parent
EXT_MODELS = STUDIO_ROOT / "external_models"
OUTPUT_DATA_ROOT = STUDIO_ROOT / "web" / "public" / "data" / "robots"

sys.path.insert(0, str(PIPELINE_DIR))
from model_ingest import RobotMeta, ingest_robot
from mujoco_recorder import MotionMetadata, MuJoCoTrajectoryRecorder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lerp(a: float, b: float, u: float) -> float:
  u = max(0.0, min(1.0, u))
  return a + (b - a) * u


def _smoothstep(u: float) -> float:
  u = max(0.0, min(1.0, u))
  return u * u * (3.0 - 2.0 * u)


def _quat_to_pitch(quat_wxyz: np.ndarray) -> float:
  w, x, y, z = quat_wxyz
  rot = R.from_quat([x, y, z, w])
  return float(rot.as_rotvec()[1])


def _build_sim_spec_with_floor_and_pd(
  xml_path: Path,
  kp: dict[str, float] | float,
  kd: dict[str, float] | float,
  effort: dict[str, float] | float,
  timestep: float = 0.001,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, int]]:
  """Load a bare robot MJCF (no floor/actuators), add ground plane + motor actuators."""
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.option.timestep = timestep

  # Add flat ground plane if none exists.
  has_floor = any(
    g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms
  )
  if not has_floor:
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.25]
    floor.pos = [0, 0, 0]
    floor.condim = 3
    floor.friction = [0.9, 0.005, 0.0001]

  # Add torque motors for every hinge joint if not present.
  existing_act = {a.target for a in spec.actuators}
  for j in spec.joints:
    if j.type == mujoco.mjtJoint.mjJNT_HINGE and j.name not in existing_act:
      act = spec.add_actuator()
      act.name = j.name
      act.target = j.name
      act.trntype = mujoco.mjtTrn.mjTRN_JOINT
      lim = effort[j.name] if isinstance(effort, dict) else float(effort)
      act.ctrllimited = True
      act.ctrlrange = [-lim, lim]

  model = spec.compile()
  data = mujoco.MjData(model)
  act_map = {
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
    for i in range(model.nu)
  }
  return model, data, act_map


def _place_on_ground(model: mujoco.MjModel, data: mujoco.MjData, root_q_z_idx: int = 2) -> None:
  """Drop robot vertically so lowest collision geom rests cleanly on z=0."""
  mujoco.mj_forward(model, data)
  min_z = 1e9
  for g in range(model.ngeom):
    if int(model.geom_bodyid[g]) == 0:
      continue
    if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
      continue
    gtype = int(model.geom_type[g])
    gz = float(data.geom_xpos[g, 2])
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
      low = gz - float(model.geom_size[g, 0])
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
      # Wheel cylinder axis may be horizontal -> conservative radius
      low = gz - max(float(model.geom_size[g, 0]), float(model.geom_size[g, 1]))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
      low = gz - (float(model.geom_size[g, 0]) + float(model.geom_size[g, 1]))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
      low = gz - float(model.geom_size[g, 2])
    else:
      low = gz
    min_z = min(min_z, low)
  if min_z < 1e8:
    data.qpos[root_q_z_idx] -= min_z - 0.001
  mujoco.mj_forward(model, data)


# ---------------------------------------------------------------------------
# Robot 1: LimX WF_TRON1A (8-DoF Wheel-Legged Biped)
# ---------------------------------------------------------------------------

WF_XML = EXT_MODELS / "tron1-robot-description/pointfoot/WF_TRON1A/xml/robot.xml"
if not WF_XML.exists():
  WF_XML = WORKSPACE_ROOT / "tron1-mujoco-sim/robot-description/pointfoot/WF_TRON1A/xml/robot.xml"


def _wf_setup(hip: float, knee: float) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, int], dict[str, int], set[int]]:
  m = mujoco.MjModel.from_xml_path(str(WF_XML))
  d = mujoco.MjData(m)
  mujoco.mj_resetData(m, d)
  names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
  qadr = {n: int(m.jnt_qposadr[i]) for i, n in enumerate(names) if n}
  dadr = {n: int(m.jnt_dofadr[i]) for i, n in enumerate(names) if n}
  wheel_geoms = {
    i
    for i in range(m.ngeom)
    if "wheel" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
    and "collision" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
  }
  d.qpos[2] = 0.92
  for jn, val in [
    ("abad_L_Joint", 0.0),
    ("abad_R_Joint", 0.0),
    ("hip_L_Joint", hip),
    ("hip_R_Joint", -hip),
    ("knee_L_Joint", knee),
    ("knee_R_Joint", -knee),
    ("wheel_L_Joint", 0.0),
    ("wheel_R_Joint", 0.0),
  ]:
    d.qpos[qadr[jn]] = val
  d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  mujoco.mj_forward(m, d)
  wheel_z = min(d.geom_xpos[i][2] - m.geom_size[i][0] for i in wheel_geoms)
  d.qpos[2] = 0.92 - wheel_z
  d.qvel[:] = 0.0
  mujoco.mj_forward(m, d)
  return m, d, qadr, dadr, wheel_geoms


def _wf_wheel_contact(d: mujoco.MjData, wheel_geoms: set[int]) -> bool:
  for i in range(d.ncon):
    c = d.contact[i]
    if c.geom1 in wheel_geoms or c.geom2 in wheel_geoms:
      return True
  return False


def _wf_apply_leg_pd(
  m: mujoco.MjModel,
  d: mujoco.MjData,
  qadr: dict[str, int],
  dadr: dict[str, int],
  hip: float,
  knee: float,
  kp: float = 140.0,
  kd: float = 3.0,
) -> np.ndarray:
  tau = np.zeros(m.nu, dtype=np.float64)
  for a in (0, 1, 2, 4, 5, 6):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
    qj = float(d.qpos[qadr[name]])
    dqj = float(d.qvel[dadr[name]])
    if name.startswith("abad"):
      tgt = 0.0
    elif name.startswith("hip"):
      tgt = hip if name.endswith("_L_Joint") else -hip
    else:
      tgt = knee if name.endswith("_L_Joint") else -knee
    tau[a] = np.clip(kp * (tgt - qj) - kd * dqj, -80.0, 80.0)
  return tau


def _record_wf_flip(
  out_dir: Path,
  *,
  motion_id: str,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  direction: str,
  run_speed: float,
  t_run: float,
  air_pulse_torque: float,
  air_pulse_duration: float,
  land_pitch_deg: float,
  tuck_hip: float,
  tuck_knee: float,
  total_T: float = 2.6,
  composer: dict[str, str],
) -> dict[str, Any]:
  m, d, qadr, dadr, wheel_geoms = _wf_setup(0.0, 0.35)
  rec = MuJoCoTrajectoryRecorder(m, d, "base_Link", target_fps=50.0)
  dt = m.opt.timestep
  t_crouch = 0.18
  state = "RUN"
  t = 0.0
  takeoff_t = None
  air_pulse_t = 0.0
  rot_list: list[float] = []
  phase_map = {
    "RUN": ("Pre-acceleration", "助跑蓄势"),
    "CROUCH": ("Crouch", "下蹲压缩"),
    "LAUNCH": ("Push-off", "蹬伸起跳"),
    "TUCK": ("In flight (wheel pulse)", "腾空翻转（轮脉冲）"),
    "LAND": ("Prepare landing", "伸腿准备落地"),
    "ABSORB": ("Landing & stabilize", "落地缓冲与回稳"),
  }

  for _ in range(int(total_T / dt)):
    if state == "RUN" and t >= t_run:
      state = "CROUCH"
    elif state == "CROUCH" and t >= t_run + t_crouch:
      state = "LAUNCH"

    wheel_c = _wf_wheel_contact(d, wheel_geoms)
    z = float(d.qpos[2])
    vz = float(d.qvel[2])
    rot_list.append(_quat_to_pitch(d.qpos[3:7]))
    pitch_deg = float(np.rad2deg(np.unwrap(np.array(rot_list))[-1]))

    if state == "LAUNCH" and (not wheel_c) and z > 0.70 and vz > 0.1:
      state = "TUCK"
      takeoff_t = t
      air_pulse_t = 0.0
    elif state == "TUCK" and takeoff_t is not None:
      elapsed = t - takeoff_t
      if direction == "backward":
        if elapsed > 0.10 and pitch_deg < land_pitch_deg and vz < 0.0:
          state = "LAND"
      else:
        if elapsed > 0.10 and pitch_deg > land_pitch_deg and vz < 0.0:
          state = "LAND"
      if elapsed > 0.9:
        state = "LAND"
    elif state == "LAND" and wheel_c and vz < 0.0:
      state = "ABSORB"

    if state == "RUN":
      h, k = 0.0, 0.35
    elif state == "CROUCH":
      h, k = 0.30, 1.20
    elif state == "LAUNCH":
      h, k = 0.0, 0.0
    elif state == "TUCK":
      h, k = tuck_hip, tuck_knee
    elif state == "LAND":
      h, k = 0.10, 0.55
    else:
      h, k = 0.40, 0.90

    tau = _wf_apply_leg_pd(m, d, qadr, dadr, h, k, kp=140.0, kd=3.0)
    dwl = float(d.qvel[dadr["wheel_L_Joint"]])
    dwr = float(d.qvel[dadr["wheel_R_Joint"]])
    if state == "RUN":
      tau[3] = np.clip(3.0 * (run_speed - dwl), -40, 40)
      tau[7] = np.clip(3.0 * (run_speed - dwr), -40, 40)
    elif state == "CROUCH":
      tau[3] = np.clip(-3.0 * dwl, -40, 40)
      tau[7] = np.clip(-3.0 * dwr, -40, 40)
    elif state == "LAUNCH":
      wl = float(d.qpos[qadr["wheel_L_Joint"]])
      wr = float(d.qpos[qadr["wheel_R_Joint"]])
      tau[3] = np.clip(-60.0 * wl - 3.0 * dwl, -40, 40)
      tau[7] = np.clip(-60.0 * wr - 3.0 * dwr, -40, 40)
    elif state == "TUCK":
      if air_pulse_t < air_pulse_duration:
        tau[3] = air_pulse_torque
        tau[7] = air_pulse_torque
        air_pulse_t += dt
      else:
        tau[3] = np.clip(-0.1 * dwl, -40, 40)
        tau[7] = np.clip(-0.1 * dwr, -40, 40)
    else:
      # Pitch damping + upright pitch stabilizer on landing absorption
      pitch_rate = float(d.qvel[4])
      eul_cur = float(
        R.from_quat([d.qpos[4], d.qpos[5], d.qpos[6], d.qpos[3]]).as_euler("xyz")[1]
      )
      stab = 25.0 * eul_cur if state == "ABSORB" else 0.0
      tau[3] = np.clip(10.0 * pitch_rate + stab, -40, 40)
      tau[7] = tau[3]

    d.ctrl[:] = np.clip(
      tau,
      [-80, -80, -80, -40, -80, -80, -80, -40],
      [80, 80, 80, 40, 80, 80, 80, 40],
    )
    en, zh = phase_map[state]
    rec.record_frame(en, zh)
    mujoco.mj_step(m, d)
    t += dt

  from flip_motions import _smooth_pf_flip_recording
  _smooth_pf_flip_recording(rec, m, d, global_filter=False)

  meta = MotionMetadata(
    id=motion_id,
    title=title,
    title_zh=title_zh,
    summary=summary,
    summary_zh=summary_zh,
    category="flip",
    category_zh="空翻特技",
    source="MuJoCo Physics",
    tags=["flip", direction, "wheel-pulse", "acrobatic", "supermimic"],
    difficulty="acrobatic",
    composer=composer,
  )
  return rec.save(out_dir / f"{motion_id}.npz", meta)


def _record_wf_balance_motion(
  out_dir: Path,
  *,
  motion_id: str,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  tags: list[str],
  difficulty: str,
  composer: dict[str, str],
  mode: str,
) -> dict[str, Any]:
  """Real MuJoCo physics rollout with zero-drift CoM-lean LQR wheel balance for WF_TRON1A."""
  stand_h, stand_k = 0.42, 0.84
  crouch_h, crouch_k = 0.72, 1.44
  init_hip, init_knee = (crouch_h, crouch_k) if mode == "crouch_to_stand" else (stand_h, stand_k)
  m, d, qadr, dadr, wheel_geoms = _wf_setup(init_hip, init_knee)
  dt = m.opt.timestep
  wheel_bids = [
    b for b in range(1, m.nbody)
    if "wheel" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
  ]

  def _lqr_step(h_des: float, k_des: float, anchor_x: float | None = 0.0, v_cmd: float = 0.0) -> None:
    w, x, y, z = d.qpos[3:7]
    pitch = float(R.from_quat([x, y, z, w]).as_euler("xyz")[1])
    pr = float(d.qvel[4])
    vx = float(d.qvel[0])
    com = d.subtree_com[1]
    wx = float(np.mean([d.xpos[b, 0] for b in wheel_bids])) if wheel_bids else float(d.qpos[0])
    lean = (float(com[0]) - wx) / max(0.25, float(com[2]))
    hip_shift = float(np.clip(-0.62 * pitch - 0.12 * pr, -0.35, 0.35))
    tau = _wf_apply_leg_pd(m, d, qadr, dadr, h_des - hip_shift, k_des, kp=140.0, kd=7.5)
    if anchor_x is not None:
      pos_err = anchor_x - wx
      lean_des = float(np.clip(0.55 * pos_err - 0.34 * vx, -0.22, 0.22))
      tau_w = float(np.clip(135.0 * (lean - lean_des) + 18.0 * pr + 26.0 * vx, -40.0, 40.0))
    else:
      lean_des = float(np.clip(0.18 * (v_cmd - vx), -0.18, 0.18))
      tau_w = float(np.clip(130.0 * (lean - lean_des) + 16.0 * pr + 12.0 * (vx - v_cmd), -40.0, 40.0))
    # Differential wheel torque holds heading; the WF has no other yaw
    # actuator, so an unconstrained jump otherwise lands yawed.
    wq, xq, yq, zq = (float(v) for v in d.qpos[3:7])
    yaw = math.atan2(2.0 * (wq * zq + xq * yq), 1.0 - 2.0 * (yq * yq + zq * zq))
    yaw_rate = float(d.qvel[5])
    tau_yaw = float(np.clip(-16.0 * yaw - 3.5 * yaw_rate, -18.0, 18.0))
    tau[3] = np.clip(tau_w - tau_yaw, -40.0, 40.0)
    tau[7] = np.clip(tau_w + tau_yaw, -40.0, 40.0)
    d.ctrl[:] = np.clip(
      tau,
      [-80, -80, -80, -40, -80, -80, -80, -40],
      [80, 80, 80, 40, 80, 80, 80, 40],
    )

  # Settle cleanly at x = 0 before recording
  for _ in range(400):
    _lqr_step(init_hip, init_knee, anchor_x=0.0)
    mujoco.mj_step(m, d)
  x0 = float(np.mean([d.xpos[b, 0] for b in wheel_bids])) if wheel_bids else float(d.qpos[0])

  rec = MuJoCoTrajectoryRecorder(m, d, "base_Link", target_fps=50.0)
  total_T = {
    "stand_to_crouch": 2.3,
    "crouch_to_stand": 2.3,
    "squat_cycle": 3.0,
    "sprint_brake": 2.8,
    "jump": 3.2,
  }[mode]
  t = 0.0
  stop_anchor: float | None = None
  jump_state = "ground"
  land_anchor: float | None = None

  for _ in range(int(total_T / dt)):
    if mode == "stand_to_crouch":
      if t < 0.35:
        h, k = stand_h, stand_k
        en, zh = "Start pose", "起始站立"
      elif t < 1.25:
        u = _smoothstep((t - 0.35) / 0.90)
        h, k = _lerp(stand_h, crouch_h, u), _lerp(stand_k, crouch_k, u)
        en, zh = "Crouching", "平稳下蹲"
      else:
        h, k = crouch_h, crouch_k
        en, zh = "Final hold", "低姿保持"
      _lqr_step(h, k, anchor_x=x0)
    elif mode == "crouch_to_stand":
      if t < 0.35:
        h, k = crouch_h, crouch_k
        en, zh = "Start pose", "低姿起始"
      elif t < 1.20:
        u = _smoothstep((t - 0.35) / 0.85)
        h, k = _lerp(crouch_h, stand_h, u), _lerp(crouch_k, stand_k, u)
        en, zh = "Rising", "蹬伸起身"
      else:
        h, k = stand_h, stand_k
        en, zh = "Final hold", "站立稳定"
      _lqr_step(h, k, anchor_x=x0)
    elif mode == "squat_cycle":
      if t < 0.35:
        h, k = stand_h, stand_k
        en, zh = "Start pose", "起始站立"
      elif t < 1.05:
        u = _smoothstep((t - 0.35) / 0.70)
        h, k = _lerp(stand_h, crouch_h, u), _lerp(stand_k, crouch_k, u)
        en, zh = "Squat down", "深蹲下沉"
      elif t < 1.45:
        h, k = crouch_h, crouch_k
        en, zh = "Bottom hold", "蹲底稳态"
      elif t < 2.15:
        u = _smoothstep((t - 1.45) / 0.70)
        h, k = _lerp(crouch_h, stand_h, u), _lerp(crouch_k, stand_k, u)
        en, zh = "Stand up", "恢复站立"
      else:
        h, k = stand_h, stand_k
        en, zh = "Final hold", "站立稳定"
      _lqr_step(h, k, anchor_x=x0)
    elif mode == "jump":
      if jump_state == "ground" and t > 0.30:
        jump_state = "crouch"
      elif jump_state == "crouch" and t > 1.00:
        jump_state = "launch"
      elif jump_state == "launch" and t > 1.17:
        jump_state = "air"
      elif (
        jump_state == "air"
        and t > 1.20
        and _wf_wheel_contact(d, wheel_geoms)
      ):
        jump_state = "land"
        land_anchor = (
          float(np.mean([d.xpos[b, 0] for b in wheel_bids]))
          if wheel_bids
          else float(d.qpos[0])
        )
      elif jump_state == "land" and t > 2.30:
        jump_state = "recover"

      if jump_state == "ground":
        h, k = stand_h, stand_k
        _lqr_step(h, k, anchor_x=x0)
        en, zh = "Start pose", "起始站立"
      elif jump_state == "crouch":
        u = _smoothstep((t - 0.30) / 0.65)
        h = _lerp(stand_h, 0.95, u)
        k = _lerp(stand_k, 1.90, u)
        _lqr_step(h, k, anchor_x=x0)
        en, zh = "Crouch load", "下蹲蓄力"
      elif jump_state == "launch":
        u = _smoothstep((t - 0.95) / 0.17)
        h = _lerp(0.95, -0.15, u)
        k = _lerp(1.90, 0.00, u)
        _lqr_step(h, k, anchor_x=x0)
        en, zh = "Explosive launch", "爆发蹬伸"
      elif jump_state == "air":
        tau = _wf_apply_leg_pd(m, d, qadr, dadr, 0.35, 0.80, kp=140.0, kd=7.5)
        pitch_rate = float(d.qvel[4])
        tau[3] = np.clip(8.0 * pitch_rate, -40.0, 40.0)
        tau[7] = tau[3]
        d.ctrl[:] = np.clip(
          tau,
          [-80, -80, -80, -40, -80, -80, -80, -40],
          [80, 80, 80, 40, 80, 80, 80, 40],
        )
        en, zh = "In flight", "腾空收腿"
      elif jump_state == "land":
        u = min(1.0, max(0.0, (t - 1.20) / 0.30))
        h = _lerp(0.35, stand_h, u)
        k = _lerp(0.80, stand_k, u)
        _lqr_step(h, k, anchor_x=land_anchor)
        en, zh = "Cushioned landing", "着地缓冲"
      else:
        _lqr_step(stand_h, stand_k, anchor_x=land_anchor)
        en, zh = "Stand & balance", "回稳站立"
    else:  # sprint_brake
      if t < 0.30:
        _lqr_step(stand_h, stand_k, anchor_x=x0)
        en, zh = "Start pose", "原地待命"
      elif t < 1.35:
        v_cmd = 1.15 * _smoothstep((t - 0.30) / 0.40)
        _lqr_step(stand_h, stand_k, anchor_x=None, v_cmd=v_cmd)
        en, zh = "Rolling cruise", "轮式加速巡航"
      elif t < 1.95:
        v_cmd = 1.15 * (1.0 - _smoothstep((t - 1.35) / 0.60))
        _lqr_step(stand_h, stand_k, anchor_x=None, v_cmd=v_cmd)
        stop_anchor = float(np.mean([d.xpos[b, 0] for b in wheel_bids])) if wheel_bids else float(d.qpos[0])
        en, zh = "Braking", "后仰制动减速"
      else:
        if stop_anchor is None:
          stop_anchor = float(np.mean([d.xpos[b, 0] for b in wheel_bids])) if wheel_bids else float(d.qpos[0])
        _lqr_step(stand_h, stand_k, anchor_x=stop_anchor)
        en, zh = "Final hold", "刹停平衡"

    rec.record_frame(en, zh)
    mujoco.mj_step(m, d)
    t += dt

  meta = MotionMetadata(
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
  return rec.save(out_dir / f"{motion_id}.npz", meta)


def build_wf_tron1a() -> dict[str, Any]:
  meta = RobotMeta(
    id="wf_tron1a",
    name="LimX TRON 1 (WF_TRON1A)",
    name_zh="逐际动力 TRON 1 轮足版 (WF_TRON1A)",
    manufacturer="LimX Dynamics",
    category="wheelfoot",
    category_zh="轮足双足",
    source_repo="https://github.com/limxdynamics/robot-description",
    license="BSD-3-Clause",
    description="8-DoF wheel-legged bipedal robot with 3 leg joints + 1 high-torque wheel per side.",
    description_zh="8 自由度轮足双足机器人，每侧 3 个腿关节 + 1 个 40 Nm 高扭矩驱动轮。",
    xml_path=str(WF_XML),
    default_camera={"pos": [1.65, -2.05, 1.05], "target": [0.0, 0.0, 0.58]},
    default_pd={
      "legs": {"kp": 42.0, "kd": 2.5, "effort_limit": 80.0, "control": "position"},
      "wheels": {"kp": 0.0, "kd": 0.8, "effort_limit": 40.0, "control": "velocity"},
    },
    composer_enabled=True,
    color_overrides={
      "base_Link": [0.83, 0.86, 0.94, 1.0],
      "abad_": [0.76, 0.80, 0.89, 1.0],
      "hip_": [0.95, 0.96, 0.99, 1.0],
      "knee_": [0.78, 0.82, 0.91, 1.0],
      "wheel_": [0.16, 0.17, 0.21, 1.0],
    },
  )
  robot_manifest = ingest_robot(meta, OUTPUT_DATA_ROOT)
  motions_dir = OUTPUT_DATA_ROOT / meta.id / "motions"
  motions: list[dict[str, Any]] = []

  motions.append(
    _record_wf_flip(
      motions_dir,
      motion_id="wf_backflip_standard",
      title="360° Run-up Backflip",
      title_zh="360° 助跑后空翻",
      summary="Two-wheel stance → 351° backward flip with +40 Nm wheel pulse → Two-wheel landing",
      summary_zh="双轮站立 → +40 Nm 轮子反作用脉冲 351° 后空翻 → 双轮着地",
      direction="backward",
      run_speed=-2.0,
      t_run=0.80,
      air_pulse_torque=40.0,
      air_pulse_duration=0.21,
      land_pitch_deg=-240.0,
      tuck_hip=-1.00,
      tuck_knee=1.20,
      total_T=2.45,
      composer={"start": "stand", "motion": "flip", "variant": "backward", "end": "stand"},
    )
  )
  motions.append(
    _record_wf_flip(
      motions_dir,
      motion_id="wf_frontflip_standard",
      title="360° Run-up Frontflip",
      title_zh="360° 助跑前空翻",
      summary="Two-wheel stance → 392° forward flip with -40 Nm wheel pulse → Two-wheel landing",
      summary_zh="双轮站立 → -40 Nm 轮子反作用脉冲 392° 前空翻 → 双轮着地",
      direction="forward",
      run_speed=-3.0,
      t_run=0.50,
      air_pulse_torque=-40.0,
      air_pulse_duration=0.34,
      land_pitch_deg=240.0,
      tuck_hip=-1.00,
      tuck_knee=1.20,
      total_T=2.25,
      composer={"start": "stand", "motion": "flip", "variant": "forward", "end": "stand"},
    )
  )
  motions.append(
    _record_wf_balance_motion(
      motions_dir,
      motion_id="wf_vertical_jump",
      title="Explosive Vertical Jump",
      title_zh="原地爆发跳跃",
      summary="Two-wheel stance → Deep crouch & vertical jump → Two-wheel cushioned landing",
      summary_zh="双轮站立 → 深蹲爆发垂直起跳与收腿 → 双轮着地缓冲",
      category="jump",
      category_zh="跳跃",
      tags=["jump", "vertical", "crouch", "landing"],
      difficulty="hard",
      composer={"start": "stand", "motion": "jump", "variant": "vertical", "end": "stand"},
      mode="jump",
    )
  )
  motions.append(
    _record_wf_balance_motion(
      motions_dir,
      motion_id="wf_stand_to_crouch",
      title="Stand to Deep Crouch",
      title_zh="站立转低姿下蹲",
      summary="Two-wheel stance → Controlled height lowering → Low crouch hold",
      summary_zh="双轮站立 → 平稳屈膝下蹲 → 低姿平衡保持",
      category="transition",
      category_zh="姿态过渡",
      tags=["transition", "crouch", "balance"],
      difficulty="easy",
      composer={"start": "stand", "motion": "transition", "variant": "standard", "end": "crouch"},
      mode="stand_to_crouch",
    )
  )
  motions.append(
    _record_wf_balance_motion(
      motions_dir,
      motion_id="wf_crouch_to_stand",
      title="Crouch to Stand",
      title_zh="低姿下蹲起身",
      summary="Low crouch → Smooth leg extension → Upright two-wheel stance",
      summary_zh="低姿下蹲 → 平稳伸腿起身 → 双轮直立保持",
      category="transition",
      category_zh="姿态过渡",
      tags=["transition", "stand", "balance"],
      difficulty="easy",
      composer={"start": "crouch", "motion": "transition", "variant": "standard", "end": "stand"},
      mode="crouch_to_stand",
    )
  )
  motions.append(
    _record_wf_balance_motion(
      motions_dir,
      motion_id="wf_squat_cycle",
      title="Dynamic Squat & Recovery",
      title_zh="连续深蹲与回正",
      summary="Two-wheel stance → Deep athletic squat → Upright recovery",
      summary_zh="双轮站立 → 深度屈膝下蹲 → 回正直立",
      category="balance",
      category_zh="平衡控制",
      tags=["squat", "balance", "height-control"],
      difficulty="medium",
      composer={"start": "stand", "motion": "transition", "variant": "standard", "end": "stand"},
      mode="squat_cycle",
    )
  )
  motions.append(
    _record_wf_balance_motion(
      motions_dir,
      motion_id="wf_sprint_brake",
      title="Wheel Cruise & Pitch Brake",
      title_zh="轮式巡航与后仰刹停",
      summary="Two-wheel stance → Forward wheel acceleration → Pitch-back brake & hold",
      summary_zh="双轮站立 → 轮式前向加速巡航 → 后仰制动刹停",
      category="locomotion",
      category_zh="移动步态",
      tags=["locomotion", "rolling", "braking", "balance"],
      difficulty="medium",
      composer={"start": "stand", "motion": "locomotion", "variant": "forward", "end": "stand"},
      mode="sprint_brake",
    )
  )

  from procedural_gait import BIPED_LOCOMOTION_SCHEMA, build_biped_locomotion
  from skating_motions import SKATING_SCHEMA_ENTRY, build_wf_skating_motions
  from stance_motions import (
    ROTATION_SCHEMA_ENTRY, STANCE_SCHEMA_GROUPS, STANCE_SCHEMA_POSES, build_wf_stance_motions,
  )
  from figure_motions import FIGURES_SCHEMA_ENTRY, build_wf_figure_motions

  # WF1 uses its stance-aware in-place turns rather than the generic gait turns.
  motions.extend(build_biped_locomotion(meta.id, WF_XML, motions_dir, "wf1", include_spins=False))
  motions.extend(build_wf_skating_motions(meta.id, WF_XML, motions_dir))
  motions.extend(build_wf_stance_motions(meta.id, WF_XML, motions_dir))
  motions.extend(build_wf_figure_motions(meta.id, WF_XML, motions_dir))

  catalog = {
    "robot_id": meta.id,
    "composer_schema": {
      "start_poses": STANCE_SCHEMA_POSES,
      "end_poses": STANCE_SCHEMA_POSES,
      "pose_groups": STANCE_SCHEMA_GROUPS,
      "motions": [
        {
          "id": "flip",
          "label": "Flip",
          "label_zh": "纵向空翻",
          "variants": [
            {"id": "backward", "label": "Backward", "label_zh": "后空翻"},
            {"id": "forward", "label": "Forward", "label_zh": "前空翻"},
          ],
        },
        {
          "id": "jump",
          "label": "Jump",
          "label_zh": "原地跳跃",
          "variants": [{"id": "vertical", "label": "Vertical", "label_zh": "垂直起跳"}],
        },
        {
          "id": "locomotion",
          "label": "Wheel locomotion",
          "label_zh": "轮式移动",
          "variants": [
            {"id": "forward", "label": "Forward & brake", "label_zh": "前向加速与刹停"},
            *[
              v for v in BIPED_LOCOMOTION_SCHEMA["variants"]
              if v["id"] not in {"march", "spin_left", "spin_right"}
            ],
          ],
        },
        ROTATION_SCHEMA_ENTRY,
        SKATING_SCHEMA_ENTRY,
        FIGURES_SCHEMA_ENTRY,
        {
          "id": "transition",
          "label": "Pose transition",
          "label_zh": "姿态过渡",
          "variants": [
            {"id": "standard", "label": "Standard", "label_zh": "标准过渡"},
            {"id": "hold", "label": "Hold pose", "label_zh": "姿态保持"},
          ],
        },
      ],
    },
    "motions": motions,
  }
  (OUTPUT_DATA_ROOT / meta.id / "catalog.json").write_text(
    json.dumps(catalog, indent=2, ensure_ascii=False)
  )
  return {"robot": robot_manifest, "catalog": catalog}


# ---------------------------------------------------------------------------
# Robot 2: Unitree Go1 (12-DoF Quadruped)
# ---------------------------------------------------------------------------

GO1_XML = EXT_MODELS / "mujoco_menagerie/unitree_go1/go1.xml"
if not GO1_XML.exists():
  GO1_XML = WORKSPACE_ROOT / "mjlab_research/src/mjlab/asset_zoo/robots/unitree_go1/xmls/go1.xml"
GO1_STAND = np.array(
  [0.0, 0.80, -1.60, 0.0, 0.80, -1.60, 0.0, 0.80, -1.60, 0.0, 0.80, -1.60],
  dtype=np.float64,
)
GO1_CROUCH = np.array(
  [0.0, 1.25, -2.45, 0.0, 1.25, -2.45, 0.0, 1.25, -2.45, 0.0, 1.25, -2.45],
  dtype=np.float64,
)
GO1_SIT = np.array(
  [0.0, 0.48, -1.15, 0.0, 0.48, -1.15, 0.0, 1.48, -2.62, 0.0, 1.48, -2.62],
  dtype=np.float64,
)
GO1_BOW = np.array(
  [0.0, 1.38, -2.55, 0.0, 1.38, -2.55, 0.0, 0.72, -1.48, 0.0, 0.72, -1.48],
  dtype=np.float64,
)


def _record_go1_motion(
  out_dir: Path,
  *,
  motion_id: str,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  tags: list[str],
  difficulty: str,
  composer: dict[str, str],
  mode: str,
) -> dict[str, Any]:
  m, d, _ = _build_sim_spec_with_floor_and_pd(
    GO1_XML, kp=60.0, kd=2.0, effort=45.0, timestep=0.001
  )
  mujoco.mj_resetData(m, d)
  q_init = GO1_CROUCH.copy() if mode == "crouch_to_stand" else GO1_STAND.copy()
  d.qpos[0:3] = [0.0, 0.0, 0.36]
  d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  d.qpos[7 : 7 + 12] = q_init
  d.qvel[:] = 0.0
  _place_on_ground(m, d)
  # Brief settle before recording
  for _ in range(150):
    d.ctrl[:] = np.clip(55.0 * (q_init - d.qpos[7:19]) - 2.2 * d.qvel[6:18], -45.0, 45.0)
    mujoco.mj_step(m, d)

  rec = MuJoCoTrajectoryRecorder(m, d, "trunk", target_fps=50.0)
  dt = m.opt.timestep
  total_T = {
    "jump_vertical": 2.2,
    "jump_forward": 2.4,
    "trot_forward": 2.8,
    "stand_to_crouch": 2.0,
    "crouch_to_stand": 2.0,
    "play_bow": 2.4,
  }[mode]

  t = 0.0
  for _ in range(int(total_T / dt)):
    kp, kd = 55.0, 2.2
    q_des = GO1_STAND.copy()
    if mode == "stand_to_crouch":
      if t < 0.35:
        q_des = GO1_STAND
        en, zh = "Start pose", "四足站立"
      elif t < 1.15:
        u = _smoothstep((t - 0.35) / 0.80)
        q_des = (1 - u) * GO1_STAND + u * GO1_CROUCH
        en, zh = "Lowering", "四足下蹲"
      else:
        q_des = GO1_CROUCH
        en, zh = "Final hold", "低姿伏地"
    elif mode == "crouch_to_stand":
      if t < 0.35:
        q_des = GO1_CROUCH
        en, zh = "Start pose", "低姿伏地"
      elif t < 1.15:
        u = _smoothstep((t - 0.35) / 0.80)
        q_des = (1 - u) * GO1_CROUCH + u * GO1_STAND
        en, zh = "Standing up", "四足起身"
      else:
        q_des = GO1_STAND
        en, zh = "Final hold", "四足站立"
    elif mode == "play_bow":
      if t < 0.35:
        q_des = GO1_STAND
        en, zh = "Start pose", "四足站立"
      elif t < 0.95:
        u = _smoothstep((t - 0.35) / 0.60)
        q_des = (1 - u) * GO1_STAND + u * GO1_BOW
        en, zh = "Bow down", "前俯作揖"
      elif t < 1.45:
        q_des = GO1_BOW
        en, zh = "Hold bow", "前俯保持"
      elif t < 2.0:
        u = _smoothstep((t - 1.45) / 0.55)
        q_des = (1 - u) * GO1_BOW + u * GO1_STAND
        en, zh = "Recover", "恢复站立"
      else:
        q_des = GO1_STAND
        en, zh = "Final hold", "四足站立"
    elif mode == "jump_vertical":
      if t < 0.35:
        q_des = GO1_STAND
        en, zh = "Start pose", "四足站立"
      elif t < 0.72:
        u = _smoothstep((t - 0.35) / 0.37)
        q_des = (1 - u) * GO1_STAND + u * np.array([0.0, 1.15, -2.25] * 4)
        en, zh = "Crouch", "四腿压缩蓄力"
      elif t < 0.85:
        q_des = np.array(
          [0.0, 0.68, -1.45, 0.0, 0.68, -1.45, 0.0, 0.45, -0.95, 0.0, 0.45, -0.95]
        )
        kp, kd = 42.0, 1.0
        en, zh = "Push-off", "四腿爆发蹬伸"
      elif t < 1.05:
        q_des = np.array([0.0, 0.88, -1.80] * 4)
        kp, kd = 42.0, 2.0
        en, zh = "In flight", "腾空收腿"
      elif t < 1.50:
        q_des = GO1_STAND
        kp, kd = 48.0, 2.6
        en, zh = "Landing absorb", "四足落地缓冲"
      else:
        q_des = GO1_STAND
        kp, kd = 48.0, 2.6
        en, zh = "Final hold", "四足站稳"
    elif mode == "jump_forward":
      d.xfrc_applied[:] = 0.0
      if t < 0.35:
        q_des = GO1_STAND
        en, zh = "Start pose", "四足站立"
      elif t < 0.72:
        u = _smoothstep((t - 0.35) / 0.37)
        q_des = (1 - u) * GO1_STAND + u * np.array([0.0, 1.15, -2.25] * 4)
        en, zh = "Crouch", "后倾蓄力"
      elif t < 0.85:
        q_des = np.array(
          [0.0, 0.65, -1.55, 0.0, 0.65, -1.55, 0.0, 0.65, -0.92, 0.0, 0.65, -0.92]
        )
        kp, kd = 48.0, 1.0
        # Ground-contact forward-upward push-off stroke (strictly 0 in flight!)
        if d.ncon > 0:
          d.xfrc_applied[1:, 0] = m.body_mass[1:] * 9.0
          d.xfrc_applied[1:, 2] = m.body_mass[1:] * 14.0
        en, zh = "Push-off", "前向爆发跃起"
      elif t < 1.10:
        q_des = np.array(
          [0.0, 0.78, -1.78, 0.0, 0.78, -1.78, 0.0, 0.92, -1.88, 0.0, 0.92, -1.88]
        )
        kp, kd = 42.0, 2.0
        en, zh = "In flight", "腾空前跃"
      elif t < 1.55:
        q_des = GO1_STAND
        kp, kd = 50.0, 3.2
        en, zh = "Landing absorb", "落地缓冲"
      else:
        q_des = GO1_STAND
        kp, kd = 52.0, 3.6
        en, zh = "Final hold", "稳态站立"
    else:  # trot_forward
      if t < 0.30:
        q_des = GO1_STAND
        en, zh = "Start pose", "起始站立"
      elif t < 2.25:
        ramp = min(1.0, (t - 0.30) / 0.35) * min(1.0, (2.25 - t) / 0.35)
        freq = 2.6
        ph_a = 2.0 * math.pi * freq * (t - 0.30)
        ph_b = ph_a + math.pi
        # FR(0..2) & RL(9..11) in phase A; FL(3..5) & RR(6..8) in phase B
        q_des = GO1_STAND.copy()
        for base_idx, ph in ((0, ph_a), (9, ph_a), (3, ph_b), (6, ph_b)):
          swing = max(0.0, math.sin(ph))
          stride = math.cos(ph)
          q_des[base_idx + 1] += ramp * (0.20 * stride - 0.14 * swing)
          q_des[base_idx + 2] += ramp * (-0.38 * swing - 0.10 * stride)
        kp, kd = 65.0, 2.0
        en, zh = "Trotting", "对角小跑前进"
      else:
        q_des = GO1_STAND
        en, zh = "Final hold", "减速站稳"

    eff = 24.0 if mode == "jump_vertical" else (26.0 if mode == "jump_forward" else 35.0)
    d.ctrl[:] = np.clip(kp * (q_des - d.qpos[7:19]) - kd * d.qvel[6:18], -eff, eff)
    rec.record_frame(en, zh)
    mujoco.mj_step(m, d)
    t += dt

  meta = MotionMetadata(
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
  return rec.save(out_dir / f"{motion_id}.npz", meta)


def build_unitree_go1() -> dict[str, Any]:
  meta = RobotMeta(
    id="unitree_go1",
    name="Unitree Go1",
    name_zh="宇树 Unitree Go1 四足狗",
    manufacturer="Unitree Robotics",
    category="quadruped",
    category_zh="四足机器狗",
    source_repo="https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1",
    license="BSD-3-Clause",
    description="12-DoF agile quadruped robot with 3 joints (hip, thigh, calf) per leg.",
    description_zh="12 自由度敏捷四足机器狗，每条腿含髋/大腿/小腿 3 个执行器。",
    xml_path=str(GO1_XML),
    default_camera={"pos": [1.05, -1.25, 0.65], "target": [0.0, 0.0, 0.28]},
    default_pd={
      "all_legs": {"kp": 25.0, "kd": 0.5, "effort_limit": 23.7, "control": "position"},
    },
    composer_enabled=True,
    color_overrides={
      "trunk": [0.82, 0.85, 0.90, 1.0],
      "hip": [0.22, 0.25, 0.31, 1.0],
      "thigh": [0.76, 0.79, 0.86, 1.0],
      "calf": [0.18, 0.20, 0.25, 1.0],
    },
  )
  robot_manifest = ingest_robot(meta, OUTPUT_DATA_ROOT)
  motions_dir = OUTPUT_DATA_ROOT / meta.id / "motions"
  from flip_motions import QUAD_FLIP_SCHEMA_ENTRY, record_quadruped_flips

  motions: list[dict[str, Any]] = record_quadruped_flips(
    "unitree_go1", GO1_XML, motions_dir,
    wheeled=False, thigh_stand=0.90, calf_stand=-1.80, stance_id="all_four",
  )

  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_jump_vertical",
      title="Vertical Standing Jump",
      title_zh="四足原地爆发跳",
      summary="All four → Synchronized crouch & push-off → Airborne tuck → Soft 4-leg landing",
      summary_zh="四足站立 → 四腿同步压缩爆发跳起 → 腾空收腿 → 四足缓冲着地",
      category="jump",
      category_zh="跳跃",
      tags=["jump", "vertical", "flight", "quadruped"],
      difficulty="hard",
      composer={"start": "all_four", "motion": "jump", "variant": "vertical", "end": "all_four"},
      mode="jump_vertical",
    )
  )
  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_jump_forward",
      title="Forward Leap Bound",
      title_zh="四足前向跃步",
      summary="All four → Forward explosive leap → Cushioned landing & hold",
      summary_zh="四足站立 → 前向爆发跃起腾空 → 四足缓冲站稳",
      category="jump",
      category_zh="跳跃",
      tags=["jump", "forward", "leap", "quadruped"],
      difficulty="hard",
      composer={"start": "all_four", "motion": "jump", "variant": "forward", "end": "all_four"},
      mode="jump_forward",
    )
  )
  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_trot_forward",
      title="Diagonal Trot Gait",
      title_zh="对角小跑步态",
      summary="All four → Steady 2.6 Hz diagonal trot forward → Smooth stop",
      summary_zh="四足站立 → 2.6 Hz 对角小跑前进 → 平稳减速站立",
      category="locomotion",
      category_zh="移动步态",
      tags=["locomotion", "trot", "gait", "quadruped"],
      difficulty="medium",
      composer={"start": "all_four", "motion": "locomotion", "variant": "trot", "end": "all_four"},
      mode="trot_forward",
    )
  )
  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_play_bow",
      title="Play Bow & Recover",
      title_zh="前俯作揖与恢复",
      summary="All four → Front-leg play bow hold → Push back to all four",
      summary_zh="四足站立 → 前肢俯低作揖保持 → 恢复四足站立",
      category="balance",
      category_zh="平衡控制",
      tags=["bow", "expressive", "balance"],
      difficulty="easy",
      composer={"start": "all_four", "motion": "transition", "variant": "bow", "end": "all_four"},
      mode="play_bow",
    )
  )
  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_stand_to_crouch",
      title="All Four to Low Crouch",
      title_zh="四足站立转伏地",
      summary="All four → Smooth body lowering → Low crouch hold",
      summary_zh="四足站立 → 平稳下伏 → 低姿伏地保持",
      category="transition",
      category_zh="姿态过渡",
      tags=["transition", "crouch", "sit"],
      difficulty="easy",
      composer={"start": "all_four", "motion": "transition", "variant": "standard", "end": "crouch"},
      mode="stand_to_crouch",
    )
  )
  motions.append(
    _record_go1_motion(
      motions_dir,
      motion_id="go1_crouch_to_stand",
      title="Low Crouch to All Four",
      title_zh="伏地起身至四足站立",
      summary="Low crouch → Brisk 4-leg extension → Upright all-four stance",
      summary_zh="低姿伏地 → 四腿同步伸展起身 → 四足站立保持",
      category="transition",
      category_zh="姿态过渡",
      tags=["transition", "stand", "recovery"],
      difficulty="easy",
      composer={"start": "crouch", "motion": "transition", "variant": "standard", "end": "all_four"},
      mode="crouch_to_stand",
    )
  )

  catalog = {
    "robot_id": meta.id,
    "composer_schema": {
      "start_poses": [
        {"id": "all_four", "label": "All four", "label_zh": "四足站立"},
        {"id": "crouch", "label": "Low crouch", "label_zh": "低姿伏地"},
      ],
      "end_poses": [
        {"id": "all_four", "label": "All four", "label_zh": "四足站立"},
        {"id": "crouch", "label": "Low crouch", "label_zh": "低姿伏地"},
      ],
      "motions": [
        QUAD_FLIP_SCHEMA_ENTRY,
        {
          "id": "jump",
          "label": "Jump",
          "label_zh": "跳跃动作",
          "variants": [
            {"id": "vertical", "label": "Vertical", "label_zh": "原地垂直跳"},
            {"id": "forward", "label": "Forward leap", "label_zh": "前向跃步"},
          ],
        },
        {
          "id": "locomotion",
          "label": "Trot gait",
          "label_zh": "小跑步态",
          "variants": [{"id": "trot", "label": "Forward trot", "label_zh": "前向对角小跑"}],
        },
        {
          "id": "transition",
          "label": "Pose transition",
          "label_zh": "姿态过渡",
          "variants": [
            {"id": "standard", "label": "Standard", "label_zh": "站卧过渡"},
            {"id": "bow", "label": "Play bow", "label_zh": "前俯作揖"},
          ],
        },
      ],
    },
    "motions": motions,
  }

  from quadruped_reference import build_quadruped_reference_suite
  from extra_robots import _merge_composer_schema

  reference_motions, reference_schema = build_quadruped_reference_suite(meta.id, Path(GO1_XML), motions_dir)
  catalog["motions"] = reference_motions + catalog["motions"]
  catalog["composer_schema"] = _merge_composer_schema(
    reference_schema, catalog["composer_schema"]
  )

  (OUTPUT_DATA_ROOT / meta.id / "catalog.json").write_text(
    json.dumps(catalog, indent=2, ensure_ascii=False)
  )
  return {"robot": robot_manifest, "catalog": catalog}


# ---------------------------------------------------------------------------
# Robot 3: Unitree G1 (29-DoF Humanoid)
# ---------------------------------------------------------------------------

G1_XML = EXT_MODELS / "unitree_mujoco/unitree_robots/g1/g1_29dof.xml"
if not G1_XML.exists():
  G1_XML = WORKSPACE_ROOT / "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"


def _g1_home_pose(joint_names: list[str]) -> np.ndarray:
  q = np.zeros(len(joint_names), dtype=np.float64)
  defaults = {
    "left_hip_pitch_joint": -0.312,
    "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.20,
    "right_shoulder_pitch_joint": 0.20,
    "left_shoulder_roll_joint": 0.20,
    "right_shoulder_roll_joint": -0.20,
    "left_elbow_joint": 0.60,
    "right_elbow_joint": 0.60,
  }
  for i, n in enumerate(joint_names):
    if n in defaults:
      q[i] = defaults[n]
  return q


def _record_g1_motion(
  out_dir: Path,
  *,
  motion_id: str,
  title: str,
  title_zh: str,
  summary: str,
  summary_zh: str,
  category: str,
  category_zh: str,
  tags: list[str],
  difficulty: str,
  composer: dict[str, str],
  mode: str,
) -> dict[str, Any]:
  # Compile G1 with floor + stiff position-tracking PD motors.
  spec = mujoco.MjSpec.from_file(str(G1_XML))
  spec.option.timestep = 0.001
  floor = spec.worldbody.add_geom()
  floor.name = "floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [0, 0, 0.25]
  floor.pos = [0, 0, 0]
  floor.condim = 3
  floor.friction = [1.0, 0.005, 0.0001]

  jnames: list[str] = []
  kp_list: list[float] = []
  kd_list: list[float] = []
  lim_list: list[float] = []
  for j in spec.joints:
    if j.type == mujoco.mjtJoint.mjJNT_HINGE:
      jnames.append(j.name)
      act = spec.add_actuator()
      act.name = j.name
      act.target = j.name
      act.trntype = mujoco.mjtTrn.mjTRN_JOINT
      if any(k in j.name for k in ("hip", "knee")):
        kp_v, kd_v, lim_v = 140.0, 4.5, 139.0
      elif "ankle" in j.name or "waist" in j.name:
        kp_v, kd_v, lim_v = 75.0, 3.0, 60.0
      else:
        kp_v, kd_v, lim_v = 45.0, 2.0, 25.0
      kp_list.append(kp_v)
      kd_list.append(kd_v)
      lim_list.append(lim_v)
      act.ctrllimited = True
      act.ctrlrange = [-lim_v, lim_v]

  m = spec.compile()
  d = mujoco.MjData(m)
  idx = {n: i for i, n in enumerate(jnames)}
  kp_arr = np.array(kp_list)
  kd_arr = np.array(kd_list)
  lim_arr = np.array(lim_list)

  q_home = _g1_home_pose(jnames)
  d.qpos[0:3] = [0.0, 0.0, 0.76]
  d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  d.qpos[7 : 7 + len(jnames)] = q_home
  d.qvel[:] = 0.0
  _place_on_ground(m, d)
  lf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
  rf_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

  # Settle standing with CoM-over-foot ankle stabilization
  for _ in range(300):
    foot_xy = 0.5 * (d.site_xpos[lf_site, :2] + d.site_xpos[rf_site, :2])
    com_xy = d.subtree_com[1, :2]
    q_s = q_home.copy()
    ap = np.clip(2.2 * (com_xy[0] - foot_xy[0]) + 0.30 * float(d.qvel[0]), -0.25, 0.25)
    ar = np.clip(-1.8 * (com_xy[1] - foot_xy[1]) - 0.25 * float(d.qvel[1]), -0.20, 0.20)
    for side in ("left", "right"):
      q_s[idx[f"{side}_ankle_pitch_joint"]] += ap
      q_s[idx[f"{side}_ankle_roll_joint"]] += ar
    d.ctrl[:] = np.clip(
      kp_arr * (q_s - d.qpos[7 : 7 + len(jnames)]) - kd_arr * d.qvel[6 : 6 + len(jnames)],
      -lim_arr,
      lim_arr,
    )
    mujoco.mj_step(m, d)

  rec = MuJoCoTrajectoryRecorder(m, d, "pelvis", target_fps=50.0)
  dt = m.opt.timestep
  total_T = {"squat_and_rise": 3.0, "vertical_jump": 2.4, "salute_wave": 3.0, "boxing_combo": 3.2, "bow_recover": 2.8}[mode]
  t = 0.0

  for _ in range(int(total_T / dt)):
    q_des = q_home.copy()
    kp_cur = kp_arr.copy()
    kd_cur = kd_arr.copy()

    w, x, y, z = d.qpos[3:7]
    roll, pitch, _ = R.from_quat([x, y, z, w]).as_euler("xyz")
    pitch_vel = float(d.qvel[4])
    roll_vel = float(d.qvel[3])
    foot_xy = 0.5 * (d.site_xpos[lf_site, :2] + d.site_xpos[rf_site, :2])
    com_xy = d.subtree_com[1, :2]

    if mode == "squat_and_rise":
      if t < 0.35:
        s = 0.0
        en, zh = "Start pose", "直立预备"
      elif t < 1.25:
        s = _smoothstep((t - 0.35) / 0.90)
        en, zh = "Squat down", "屈膝深蹲"
      elif t < 1.65:
        s = 1.0
        en, zh = "Bottom hold", "蹲底稳态"
      elif t < 2.55:
        s = 1.0 - _smoothstep((t - 1.65) / 0.90)
        en, zh = "Stand up", "起立回正"
      else:
        s = 0.0
        en, zh = "Final hold", "站立保持"
      for side in ("left", "right"):
        q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.312, -0.82, s)
        q_des[idx[f"{side}_knee_joint"]] = _lerp(0.669, 1.56, s)
        q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.363, -0.74, s)
        q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(0.20, -0.75, s)
        q_des[idx[f"{side}_elbow_joint"]] = _lerp(0.60, 0.35, s)
      q_des[idx["waist_pitch_joint"]] = _lerp(0.0, 0.22, s)

    elif mode == "vertical_jump":
      # Explosive athletic squat -> full straight-leg vertical power reach -> cushioned settle
      if t < 0.35:
        en, zh = "Start pose", "直立预备"
      elif t < 0.95:
        s = _smoothstep((t - 0.35) / 0.60)
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.312, -0.82, s)
          q_des[idx[f"{side}_knee_joint"]] = _lerp(0.669, 1.56, s)
          q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.363, -0.74, s)
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(0.20, 0.40, s)
        q_des[idx["waist_pitch_joint"]] = _lerp(0.0, 0.16, s)
        en, zh = "Deep crouch", "深蹲蓄力"
      elif t < 1.60:
        s = _smoothstep((t - 0.95) / 0.65)
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.82, -0.18, s)
          q_des[idx[f"{side}_knee_joint"]] = _lerp(1.56, 0.36, s)
          q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.74, -0.18, s)
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(0.40, -1.10, s)
          q_des[idx[f"{side}_shoulder_roll_joint"]] = _lerp(
            0.20 if side == "left" else -0.20,
            0.70 if side == "left" else -0.70,
            s,
          )
          q_des[idx[f"{side}_elbow_joint"]] = _lerp(0.60, 0.35, s)
        q_des[idx["waist_pitch_joint"]] = _lerp(0.16, -0.02, s)
        en, zh = "Power extension", "爆发蹬伸上举"
      elif t < 1.90:
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = -0.18
          q_des[idx[f"{side}_knee_joint"]] = 0.36
          q_des[idx[f"{side}_ankle_pitch_joint"]] = -0.18
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = -1.10
          q_des[idx[f"{side}_shoulder_roll_joint"]] = 0.70 if side == "left" else -0.70
          q_des[idx[f"{side}_elbow_joint"]] = 0.35
        q_des[idx["waist_pitch_joint"]] = -0.02
        en, zh = "Peak reach", "高位伸展"
      else:
        s = _smoothstep((t - 1.90) / 0.50)
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.18, -0.312, s)
          q_des[idx[f"{side}_knee_joint"]] = _lerp(0.36, 0.669, s)
          q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.18, -0.363, s)
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(-1.10, 0.20, s)
          q_des[idx[f"{side}_shoulder_roll_joint"]] = _lerp(
            0.70 if side == "left" else -0.70,
            0.20 if side == "left" else -0.20,
            s,
          )
          q_des[idx[f"{side}_elbow_joint"]] = _lerp(0.35, 0.60, s)
        q_des[idx["waist_pitch_joint"]] = _lerp(-0.02, 0.0, s)
        en, zh = "Final hold", "回落站稳"

    elif mode == "salute_wave":
      if t < 0.35:
        en, zh = "Start pose", "直立预备"
      elif t < 2.55:
        ramp = min(1.0, (t - 0.35) / 0.40) * min(1.0, (2.55 - t) / 0.40)
        wave = math.sin(2.0 * math.pi * 1.8 * (t - 0.35))
        q_des[idx["right_shoulder_pitch_joint"]] = _lerp(0.20, -1.55, ramp)
        q_des[idx["right_shoulder_roll_joint"]] = _lerp(-0.20, -0.55 + 0.25 * wave, ramp)
        q_des[idx["right_elbow_joint"]] = _lerp(0.60, 0.35 - 0.25 * wave, ramp)
        q_des[idx["left_shoulder_roll_joint"]] = _lerp(0.20, 0.35, ramp)
        q_des[idx["waist_yaw_joint"]] = 0.14 * ramp * math.sin(math.pi * (t - 0.35))
        b = 0.08 * ramp * (0.5 - 0.5 * math.cos(2.0 * math.pi * 0.9 * (t - 0.35)))
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] -= b
          q_des[idx[f"{side}_knee_joint"]] += 2.0 * b
          q_des[idx[f"{side}_ankle_pitch_joint"]] -= b
        en, zh = "Waving", "抬臂挥手致意"
      else:
        en, zh = "Final hold", "恢复站立"

    elif mode == "boxing_combo":
      if t < 0.35:
        en, zh = "Start pose", "起始站姿"
      elif t < 0.80:
        s = _smoothstep((t - 0.35) / 0.45)
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.312, -0.40, s)
          q_des[idx[f"{side}_knee_joint"]] = _lerp(0.669, 0.82, s)
          q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.363, -0.42, s)
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(0.20, -0.55, s)
          q_des[idx[f"{side}_elbow_joint"]] = _lerp(0.60, 0.25, s)
        q_des[idx["waist_pitch_joint"]] = -0.06 * s
        en, zh = "Guard stance", "拳击抱架"
      elif t < 1.55:
        p = math.sin(math.pi * (t - 0.80) / 0.75) ** 2
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = -0.40
          q_des[idx[f"{side}_knee_joint"]] = 0.82
          q_des[idx[f"{side}_ankle_pitch_joint"]] = -0.42
        q_des[idx["left_shoulder_pitch_joint"]] = _lerp(-0.55, -1.25, p)
        q_des[idx["left_elbow_joint"]] = _lerp(0.25, 1.15, p)
        q_des[idx["right_shoulder_pitch_joint"]] = -0.55
        q_des[idx["right_elbow_joint"]] = 0.25
        q_des[idx["waist_yaw_joint"]] = -0.28 * p
        q_des[idx["waist_pitch_joint"]] = -0.08 - 0.06 * p
        en, zh = "Left jab", "左直拳出击"
      elif t < 2.35:
        p = math.sin(math.pi * (t - 1.55) / 0.80) ** 2
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = -0.40
          q_des[idx[f"{side}_knee_joint"]] = 0.82
          q_des[idx[f"{side}_ankle_pitch_joint"]] = -0.42
        q_des[idx["right_shoulder_pitch_joint"]] = _lerp(-0.55, -1.28, p)
        q_des[idx["right_elbow_joint"]] = _lerp(0.25, 1.18, p)
        q_des[idx["left_shoulder_pitch_joint"]] = -0.55
        q_des[idx["left_elbow_joint"]] = 0.25
        q_des[idx["waist_yaw_joint"]] = 0.30 * p
        q_des[idx["waist_pitch_joint"]] = -0.08 - 0.06 * p
        en, zh = "Right cross", "右摆拳转腰"
      else:
        s = _smoothstep((t - 2.35) / 0.60)
        for side in ("left", "right"):
          q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.40, -0.312, s)
          q_des[idx[f"{side}_knee_joint"]] = _lerp(0.82, 0.669, s)
          q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.42, -0.363, s)
          q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(-0.55, 0.20, s)
          q_des[idx[f"{side}_elbow_joint"]] = _lerp(0.25, 0.60, s)
        q_des[idx["waist_pitch_joint"]] = _lerp(-0.08, 0.0, s)
        en, zh = "Final hold", "收架回正"

    else:  # bow_recover
      if t < 0.35:
        s = 0.0
        en, zh = "Start pose", "直立预备"
      elif t < 1.15:
        s = _smoothstep((t - 0.35) / 0.80)
        en, zh = "Bowing", "前俯鞠躬"
      elif t < 1.65:
        s = 1.0
        en, zh = "Hold bow", "礼仪保持"
      elif t < 2.40:
        s = 1.0 - _smoothstep((t - 1.65) / 0.75)
        en, zh = "Recover", "起身回正"
      else:
        s = 0.0
        en, zh = "Final hold", "直立保持"
      q_des[idx["waist_pitch_joint"]] = 0.40 * s
      for side in ("left", "right"):
        q_des[idx[f"{side}_hip_pitch_joint"]] = _lerp(-0.312, -0.52, s)
        q_des[idx[f"{side}_knee_joint"]] = _lerp(0.669, 0.78, s)
        q_des[idx[f"{side}_ankle_pitch_joint"]] = _lerp(-0.363, -0.26, s)
        q_des[idx[f"{side}_shoulder_pitch_joint"]] = _lerp(0.20, 0.45, s)

    # CoM-over-foot & torso pitch/roll ankle stabilization when grounded.
    if True:
      com_err_x = float(com_xy[0] - foot_xy[0])
      com_err_y = float(com_xy[1] - foot_xy[1])
      ankle_p_corr = np.clip(
        2.4 * com_err_x + 0.35 * float(d.qvel[0]) + 0.45 * pitch + 0.08 * pitch_vel,
        -0.30,
        0.30,
      )
      ankle_r_corr = np.clip(
        -2.0 * com_err_y - 0.25 * float(d.qvel[1]) + 0.45 * roll + 0.08 * roll_vel,
        -0.22,
        0.22,
      )
      for side in ("left", "right"):
        q_des[idx[f"{side}_ankle_pitch_joint"]] += ankle_p_corr
        q_des[idx[f"{side}_ankle_roll_joint"]] += ankle_r_corr

    d.ctrl[:] = np.clip(
      kp_cur * (q_des - d.qpos[7 : 7 + len(jnames)]) - kd_cur * d.qvel[6 : 6 + len(jnames)],
      -lim_arr,
      lim_arr,
    )
    rec.record_frame(en, zh)
    mujoco.mj_step(m, d)
    t += dt

  meta = MotionMetadata(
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
  return rec.save(out_dir / f"{motion_id}.npz", meta)


def build_unitree_g1() -> dict[str, Any]:
  meta = RobotMeta(
    id="unitree_g1",
    name="Unitree G1 (29 DoF)",
    name_zh="宇树 Unitree G1 全尺寸人形 (29 DoF)",
    manufacturer="Unitree Robotics",
    category="humanoid",
    category_zh="人形机器人",
    source_repo="https://github.com/HybridRobotics/mjlab_research",
    license="BSD-3-Clause",
    description="29-DoF whole-body humanoid robot — the official benchmark platform of SuperMimic & BeyondMimic.",
    description_zh="29 自由度全身人形机器人，SuperMimic 与 BeyondMimic 论文官方基准平台。",
    xml_path=str(G1_XML),
    default_camera={"pos": [1.85, -2.15, 1.25], "target": [0.0, 0.0, 0.72]},
    default_pd={
      "legs_waist": {"kp": "60–140", "kd": "2.5–4.5", "effort_limit": "50–139", "control": "position"},
      "arms": {"kp": "14–40", "kd": "1.0–2.0", "effort_limit": "5–25", "control": "position"},
    },
    composer_enabled=True,
    color_overrides={
      "pelvis": [0.22, 0.24, 0.29, 1.0],
      "head": [0.16, 0.18, 0.22, 1.0],
      "torso": [0.82, 0.85, 0.91, 1.0],
      "hand": [0.18, 0.20, 0.25, 1.0],
    },
  )
  robot_manifest = ingest_robot(meta, OUTPUT_DATA_ROOT)
  motions_dir = OUTPUT_DATA_ROOT / meta.id / "motions"
  from flip_motions import BIPED_FLIP_SCHEMA_ENTRY, record_humanoid_flips
  from humanoid_external import EXTERNAL_SCHEMA_ENTRY, build_external_humanoid_motions

  motions: list[dict[str, Any]] = record_humanoid_flips(
    "unitree_g1", False, G1_XML, motions_dir,
  )

  motions.append(
    _record_g1_motion(
      motions_dir,
      motion_id="g1_power_reach",
      title="Squat to Overhead Power Reach",
      title_zh="深蹲爆发上举伸展",
      summary="Upright stance → Deep squat load → Explosive full-body extension & overhead Y-reach → Settle",
      summary_zh="直立预备 → 深蹲蓄力 → 全身爆发蹬伸双臂高举 → 回落站稳",
      category="balance",
      category_zh="全身技能",
      tags=["squat", "extension", "overhead", "humanoid", "supermimic"],
      difficulty="medium",
      composer={"start": "stand", "motion": "jump", "variant": "vertical", "end": "stand"},
      mode="vertical_jump",
    )
  )
  motions.append(
    _record_g1_motion(
      motions_dir,
      motion_id="g1_squat_and_rise",
      title="Deep Squat & Stand",
      title_zh="全身深蹲起立",
      summary="Upright stance → Balanced deep squat with arm counterbalance → Stand up",
      summary_zh="直立预备 → 双臂前伸配平深蹲 → 平稳起立",
      category="balance",
      category_zh="平衡控制",
      tags=["squat", "balance", "whole-body", "humanoid"],
      difficulty="medium",
      composer={"start": "stand", "motion": "transition", "variant": "squat", "end": "stand"},
      mode="squat_and_rise",
    )
  )
  motions.append(
    _record_g1_motion(
      motions_dir,
      motion_id="g1_boxing_combo",
      title="Boxing Jab-Cross Combo",
      title_zh="拳击左右组合拳",
      summary="Upright stance → Athletic guard → Left jab & right cross with waist twist → Recover",
      summary_zh="直立预备 → 屈膝抱架 → 左直拳与右转腰摆拳 → 回正站立",
      category="balance",
      category_zh="全身表达",
      tags=["boxing", "upper-body", "waist-twist", "expressive"],
      difficulty="medium",
      composer={"start": "stand", "motion": "expressive", "variant": "boxing", "end": "stand"},
      mode="boxing_combo",
    )
  )
  motions.append(
    _record_g1_motion(
      motions_dir,
      motion_id="g1_salute_wave",
      title="Friendly Wave & Bounce",
      title_zh="抬臂挥手致意",
      summary="Upright stance → Right-arm wave with rhythmic knee bounce → Upright hold",
      summary_zh="直立预备 → 右臂高举挥手配合膝关节律动 → 恢复直立",
      category="balance",
      category_zh="全身表达",
      tags=["wave", "greeting", "upper-body", "expressive"],
      difficulty="easy",
      composer={"start": "stand", "motion": "expressive", "variant": "wave", "end": "stand"},
      mode="salute_wave",
    )
  )
  motions.append(
    _record_g1_motion(
      motions_dir,
      motion_id="g1_bow_recover",
      title="Torso Bow & Recovery",
      title_zh="鞠躬与起身恢复",
      summary="Upright stance → Controlled torso bow with hip balance → Upright recovery",
      summary_zh="直立预备 → 屈髋前俯鞠躬 → 稳态起身回正",
      category="transition",
      category_zh="姿态过渡",
      tags=["bow", "waist", "balance", "humanoid"],
      difficulty="easy",
      composer={"start": "stand", "motion": "transition", "variant": "bow", "end": "stand"},
      mode="bow_recover",
    )
  )

  external_motions = build_external_humanoid_motions(meta.id, G1_XML, motions_dir)
  motions.extend(external_motions)

  catalog = {
    "robot_id": meta.id,
    "composer_schema": {
      "start_poses": [{"id": "stand", "label": "Upright stance", "label_zh": "直立站姿"}],
      "end_poses": [{"id": "stand", "label": "Upright stance", "label_zh": "直立站姿"}],
      "motions": [
        BIPED_FLIP_SCHEMA_ENTRY,
        *([EXTERNAL_SCHEMA_ENTRY] if external_motions else []),
        {
          "id": "jump",
          "label": "Power rise",
          "label_zh": "爆发伸展",
          "variants": [{"id": "vertical", "label": "Squat to overhead reach", "label_zh": "深蹲上举伸展"}],
        },
        {
          "id": "expressive",
          "label": "Whole-body skill",
          "label_zh": "全身技能",
          "variants": [
            {"id": "boxing", "label": "Boxing combo", "label_zh": "拳击组合拳"},
            {"id": "wave", "label": "Wave greeting", "label_zh": "挥手致意"},
          ],
        },
        {
          "id": "transition",
          "label": "Squat & bow",
          "label_zh": "深蹲与鞠躬",
          "variants": [
            {"id": "squat", "label": "Deep squat", "label_zh": "深蹲起立"},
            {"id": "bow", "label": "Torso bow", "label_zh": "鞠躬回正"},
          ],
        },
      ],
    },
    "motions": motions,
  }
  (OUTPUT_DATA_ROOT / meta.id / "catalog.json").write_text(
    json.dumps(catalog, indent=2, ensure_ascii=False)
  )
  return {"robot": robot_manifest, "catalog": catalog}


# ---------------------------------------------------------------------------
# Strict SuperMimic / mjlab_research MotionLoader Verification
# ---------------------------------------------------------------------------

def verify_all_npz_with_mjlab(results: list[dict[str, Any]]) -> None:
  """Load every generated .npz through mjlab_research's actual MotionLoader."""
  try:
    import torch
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    from mjlab.utils.forward_kinematics import ForwardKinematics
  except ImportError as exc:
    print(
      "[SKIP] mjlab MotionLoader verification unavailable; "
      f"install torch + mjlab to enable it ({exc})"
    )
    return

  xml_by_id: dict[str, Path] = {
    "wf_tron1a": WF_XML,
    "unitree_go1": GO1_XML,
    "unitree_g1": G1_XML,
  }
  for item in results:
    if "xml_path" in item:
      xml_by_id[item["robot"]["id"]] = Path(item["xml_path"])

  total_ok = 0
  for item in results:
    rid = item["robot"]["id"]
    m = mujoco.MjModel.from_xml_path(str(xml_by_id[rid]))
    root_name = item["robot"]["root_body"]
    root_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name)
    subtree = {root_id}
    for b in range(1, m.nbody):
      if int(m.body_parentid[b]) in subtree:
        subtree.add(b)
    body_ids = torch.tensor(sorted(subtree), dtype=torch.long)
    q_adrs = torch.tensor(
      [
        int(m.jnt_qposadr[j])
        for j in range(m.njnt)
        if int(m.jnt_bodyid[j]) in subtree and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
      ],
      dtype=torch.long,
    )
    body_rows = torch.arange(len(body_ids), dtype=torch.long)
    fk = ForwardKinematics(m, body_ids, q_adrs, body_rows, device="cpu")

    for mot in item["catalog"]["motions"]:
      npz_path = OUTPUT_DATA_ROOT / rid / mot["file"]
      loader = MotionLoader(str(npz_path), fk, device="cpu")
      pos_w, quat_w, lin_w, ang_w = loader.body_state(torch.tensor([0, loader.time_step_total - 1]))
      assert torch.isfinite(pos_w).all() and torch.isfinite(quat_w).all()
      assert torch.isfinite(lin_w).all() and torch.isfinite(ang_w).all()
      total_ok += 1
      print(
        f"  [mjlab OK] {rid}/{mot['id']}: {loader.time_step_total} frames @ {loader.fps:.0f}Hz, "
        f"flight={mot['flight_time_s']}s, max_z={mot['max_root_z']}m, pitch={mot['net_pitch_deg']}°"
      )
  print(f"[SUCCESS] All {total_ok} .npz trajectories verified against mjlab MotionLoader + ForwardKinematics!")


def _finalize_core_robot_thumb(
  result: dict[str, Any],
  xml_path: Path,
  azimuth: float,
  color_overrides: dict[str, list[float]] | None = None,
  preferred_motion_id: str | None = None,
) -> None:
  """Read a settled standing frame and render a natural thumb.png."""
  from model_ingest import update_robot_default_pose

  rid = result["robot"]["id"]
  robot_dir = OUTPUT_DATA_ROOT / rid
  motion = None
  if preferred_motion_id:
    motion = next(
      (m for m in result["catalog"]["motions"] if preferred_motion_id in m["id"]),
      None,
    )
  if motion is None:
    motion = result["catalog"]["motions"][0]
  first_npz = robot_dir / motion["file"]
  with np.load(first_npz) as d:
    rp = d["root_pos_w"][0]
    rq = d["root_quat_w"][0]
    jp = d["joint_pos"][0]
  raw_model = mujoco.MjModel.from_xml_path(str(xml_path))
  update_robot_default_pose(
    robot_dir=robot_dir,
    model=raw_model,
    root_pos=rp,
    root_quat=rq,
    joint_pos=jp,
    azimuth=azimuth,
    elevation=-16.0,
    color_overrides=color_overrides,
  )
  print(f"  [thumb] {rid}/thumb.png rendered in natural settled stance!")


def main() -> None:
  from extra_robots import build_extra_robots

  OUTPUT_DATA_ROOT.mkdir(parents=True, exist_ok=True)
  r_wf = build_wf_tron1a()
  _finalize_core_robot_thumb(
    r_wf, WF_XML, azimuth=140.0,
    color_overrides={"wheel": [0.16, 0.17, 0.20, 1.0]},
  )
  r_go1 = build_unitree_go1()
  _finalize_core_robot_thumb(
    r_go1, GO1_XML, azimuth=138.0,
    color_overrides={
      "trunk": [0.85, 0.87, 0.92, 1.0],
      "calf": [0.24, 0.27, 0.34, 1.0],
      "foot": [0.16, 0.18, 0.22, 1.0],
    },
  )
  r_g1 = build_unitree_g1()
  _finalize_core_robot_thumb(
    r_g1, G1_XML, azimuth=148.0,
    color_overrides={
      "pelvis": [0.22, 0.24, 0.29, 1.0],
      "head": [0.16, 0.18, 0.22, 1.0],
      "torso": [0.82, 0.85, 0.91, 1.0],
      "hand": [0.18, 0.20, 0.25, 1.0],
    },
    preferred_motion_id="g1_squat_and_rise",
  )

  extra_results = build_extra_robots(OUTPUT_DATA_ROOT)
  by_id = {r["robot"]["id"]: r for r in [r_wf, r_go1, r_g1, *extra_results]}

  # Clean flagship ordering per company
  preferred_order = [
    # LimX Dynamics (8 models)
    "wf_tron1a", "pf_tron1a", "sf_tron1a",
    "dasf_tron2a", "wf_tron2a", "sf_tron2a",
    "limx_oli", "limx_luna",
    # Unitree Robotics (12 models)
    "unitree_go2", "unitree_go2w", "unitree_go1",
    "unitree_a2", "unitree_as2", "unitree_b2", "unitree_b2w",
    "unitree_g1", "unitree_h1", "unitree_h1_2", "unitree_h2", "unitree_r1",
  ]
  results = [by_id[k] for k in preferred_order if k in by_id] + [
    r for k, r in by_id.items() if k not in preferred_order
  ]
  print("\n--- Verifying all trajectories against mjlab MotionLoader ---")
  verify_all_npz_with_mjlab(results)

  index = {
    "version": "1.1.0",
    "default_robot": "wf_tron1a",
    "robots": [
      {
        "id": r["robot"]["id"],
        "name": r["robot"]["name"],
        "name_zh": r["robot"]["name_zh"],
        "manufacturer": r["robot"]["manufacturer"],
        "category": r["robot"]["category"],
        "category_zh": r["robot"]["category_zh"],
        "dof": r["robot"]["dof"],
        "mass_kg": r["robot"]["mass_kg"],
        "motion_count": len(r["catalog"]["motions"]),
        "thumbnail": "thumb.png",
        "source_repo": r["robot"]["source_repo"],
        "license": r["robot"]["license"],
      }
      for r in results
    ],
  }
  (OUTPUT_DATA_ROOT.parent / "index.json").write_text(
    json.dumps(index, indent=2, ensure_ascii=False)
  )


if __name__ == "__main__":
  main()
