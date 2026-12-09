"""MuJoCo 4.0 verified 360° acrobatic flip trajectory generators for Robot Motion Studio.

Records 50 Hz SuperMimic / mjlab_research-compatible `.npz` trajectories using the
verified parameter presets tuned in `test/acrobatics_{quadruped,biped,humanoid}.py`
(copied into `motion-studio/pipeline/flip_params/`):
  - 7 Quadruped & Wheel-Quadruped robots (Go1, Go2, A2, AS2, B2, Go2W, B2W):
      360° Backflip, 360° Frontflip, 360° Sideflip  (21 trajectories)
  - 4 LimX Biped robots (WF_TRON2A, SF_TRON1A, SF_TRON2A, PF_TRON1A):
      360° Backflip, 360° Frontflip                (8 trajectories)
  - 8 Humanoid & Dual-Arm Biped robots (G1, H1, H1-2, H2, R1, Oli, Luna, DASF_TRON2A):
      360° Backflip, 360° Frontflip                (16 trajectories)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as R, Slerp

from extra_robots import (
  _apply_pd,
  _clamp,
  _clamp_q_to_limits,
  _compute_ground_contact_z,
  _find_joint,
  _hinge_info,
  _load_torque_sim_model,
  _lowest_geom_z,
  _root_body_name,
  _set_initial_pose,
  _smoothstep,
  _subtree_bodies,
  quat_wxyz_to_euler_xyz,
)
from mujoco_recorder import MotionMetadata, MuJoCoTrajectoryRecorder

PARAMS_DIR = Path(__file__).resolve().parent / "flip_params"

QUAD_FLIP_SCHEMA_ENTRY: dict[str, Any] = {
  "id": "flip",
  "label": "360° Flip",
  "label_zh": "空翻特技",
  "variants": [
    {"id": "backward", "label": "360° Backflip", "label_zh": "360° 后空翻"},
    {"id": "forward", "label": "360° Frontflip", "label_zh": "360° 前空翻"},
    {"id": "side", "label": "360° Sideflip", "label_zh": "360° 侧空翻"},
  ],
}

BIPED_FLIP_SCHEMA_ENTRY: dict[str, Any] = {
  "id": "flip",
  "label": "360° Flip",
  "label_zh": "空翻特技",
  "variants": [
    {"id": "backward", "label": "360° Backflip", "label_zh": "360° 后空翻"},
    {"id": "forward", "label": "360° Frontflip", "label_zh": "360° 前空翻"},
  ],
}


def _body_incremental_angles(q_prev: np.ndarray, q_curr: np.ndarray) -> tuple[float, float, float]:
  pw, px, py, pz = float(q_prev[0]), float(q_prev[1]), float(q_prev[2]), float(q_prev[3])
  w, x, y, z = float(q_curr[0]), float(q_curr[1]), float(q_curr[2]), float(q_curr[3])
  rw = pw * w + px * x + py * y + pz * z
  rx = pw * x - px * w - py * z + pz * y
  ry = pw * y + px * z - py * w - pz * x
  rz = pw * z - px * y + py * x - pz * w
  if rw < 0.0:
    rw, rx, ry, rz = -rw, -rx, -ry, -rz
  vn = math.sqrt(rx * rx + ry * ry + rz * rz)
  if vn < 1e-9:
    return 0.0, 0.0, 0.0
  ang = 2.0 * math.atan2(vn, min(1.0, rw))
  s = ang / vn
  return rx * s, ry * s, rz * s


def _load_params(filename: str) -> dict[str, dict[str, Any]]:
  path = PARAMS_DIR / filename
  if not path.exists():
    raise FileNotFoundError(f"Missing verified flip preset file: {path}")
  return json.loads(path.read_text())


def _phase_labels_for_state(state: str, flip_type: str) -> tuple[str, str]:
  flip_en = {"backflip": "Backflip", "frontflip": "Frontflip", "sideflip": "Sideflip", "tuck": "Tuck jump"}[flip_type]
  flip_zh = {"backflip": "后空翻", "frontflip": "前空翻", "sideflip": "侧空翻", "tuck": "收腿跳"}[flip_type]
  mapping = {
    "STAND": ("Upright stance", "直立预备"),
    "CROUCH": ("Deep crouch preload", "深蹲蓄力"),
    "LAUNCH": (f"Explosive {flip_en.lower()} takeoff", f"{flip_zh}爆发起跳"),
    "LAUNCH_1": (f"Torque push-off ({flip_en.lower()})", f"{flip_zh}角动量蹬伸"),
    "LAUNCH_2": ("Lift & tuck initiation", "二次推蹬腾空"),
    "TUCK": (f"Mid-air {flip_en.lower()} tuck", f"空中抱团{flip_zh}"),
    "EXTEND": ("Open & spot landing", "展体准备着地"),
    "ABSORB": ("Cushioned landing & stand", "着地缓冲站稳"),
  }
  return mapping.get(state, ("Acrobatic flip", flip_zh))


# ============================================================================
# 1. QUADRUPED & WHEEL-QUADRUPED 360° FLIPS (Backflip / Frontflip / Sideflip)
# ============================================================================

def record_quadruped_flips(
  robot_id: str,
  xml_path: Path,
  motion_dir: Path,
  *,
  wheeled: bool,
  thigh_stand: float,
  calf_stand: float,
  stance_id: str = "stand",
) -> list[dict[str, Any]]:
  params_all = _load_params("quad_flip_params.json")
  if robot_id not in params_all:
    return []

  model = _load_torque_sim_model(xml_path, effort_scale=3.4)
  names, qadrs, vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  mass = float(model.body_mass.sum())
  m_scale = mass / 12.74
  wheel_idxs = [i for i, n in enumerate(names) if "wheel" in n.lower()]
  floor_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == 0}

  def _make_pose(
    fl_t: float, fl_c: float,
    fr_t: float, fr_c: float,
    rl_t: float, rl_c: float,
    rr_t: float, rr_c: float,
    hips: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
  ) -> np.ndarray:
    q = np.zeros(len(names), dtype=np.float64)
    for leg, h, th, ca in (
      ("FL", hips[0], fl_t, fl_c),
      ("FR", hips[1], fr_t, fr_c),
      ("RL", hips[2], rl_t, rl_c),
      ("RR", hips[3], rr_t, rr_c),
    ):
      q[idx[f"{leg}_hip_joint"]] = h
      q[idx[f"{leg}_thigh_joint"]] = th
      q[idx[f"{leg}_calf_joint"]] = ca
    return _clamp_q_to_limits(q, ranges)

  ts, cs = float(thigh_stand), float(calf_stand)
  q_stand = _make_pose(ts, cs, ts, cs, ts, cs, ts, cs)
  q_tuck = _make_pose(
    ts + 0.56, cs - 0.96, ts + 0.56, cs - 0.96,
    ts + 0.56, cs - 0.96, ts + 0.56, cs - 0.96,
  )
  q_absorb = _make_pose(
    ts + 0.22, cs - 0.44, ts + 0.22, cs - 0.44,
    ts + 0.22, cs - 0.44, ts + 0.22, cs - 0.44,
  )

  z0 = _compute_ground_contact_z(model, q_stand)
  kp_mult_robot = 0.72 if "go1" in str(xml_path) else 1.0
  kp_base = np.full(len(names), 44.0 * m_scale * kp_mult_robot)
  kd_base = np.full(len(names), 2.1 * m_scale * kp_mult_robot)
  for wi in wheel_idxs:
    kp_base[wi] = 0.0
    kd_base[wi] = 3.2 * m_scale

  meta_specs = [
    (
      "backflip", "backward",
      f"{robot_id}_backflip_360",
      "360° Backflip", "360° 原地后空翻",
      "Stand → Asymmetric front-rear crouch launch → 360° tucked aerial backflip → Cushioned 4-foot landing",
      "四足站立 → 前后腿异步蹬伸起跳 → 空中团身 360° 后空翻 → 四足稳健缓冲着地",
      ["flip", "backflip", "acrobatic", "wheelquad" if wheeled else "quadruped", "mujoco"],
    ),
    (
      "frontflip", "forward",
      f"{robot_id}_frontflip_360",
      "360° Frontflip", "360° 原地前空翻",
      "Stand → Rear-leg explosive launch → 360° tucked aerial frontflip → Cushioned 4-foot landing",
      "四足站立 → 后腿爆发蹬伸起跳 → 空中团身 360° 前空翻 → 四足稳健缓冲着地",
      ["flip", "frontflip", "acrobatic", "wheelquad" if wheeled else "quadruped", "mujoco"],
    ),
    (
      "sideflip", "side",
      f"{robot_id}_sideflip_360",
      "360° Sideflip", "360° 原地侧空翻",
      "Stand → Lateral hip-kick takeoff → 360° airborne barrel sideflip → Cushioned 4-foot landing",
      "四足站立 → 侧向髋部蹬摆起跳 → 空中 360° 滚转侧空翻 → 四足稳健缓冲着地",
      ["flip", "sideflip", "acrobatic", "wheelquad" if wheeled else "quadruped", "mujoco"],
    ),
  ]

  entries: list[dict[str, Any]] = []
  for flip_type, variant_id, motion_id, title, title_zh, summary, summary_zh, tags in meta_specs:
    preset = params_all[robot_id].get(flip_type)
    if not preset or not preset.get("ok"):
      raise RuntimeError(f"Unverified quadruped flip preset for {robot_id}/{flip_type}")
    cfg = preset["cfg"]

    c_d = cfg.get("crouch_depth", 0.30)
    q_crouch = _make_pose(
      ts + c_d, cs - 2.0 * c_d, ts + c_d, cs - 2.0 * c_d,
      ts + c_d, cs - 2.0 * c_d, ts + c_d, cs - 2.0 * c_d,
    )
    ext_c = min(-0.55, cs + 1.05)
    ext_t = max(-0.25, ts - 0.65)
    push_bias = cfg.get("push_thigh_bias", 0.35)

    if flip_type == "backflip":
      q_p1 = _make_pose(
        ext_t, ext_c, ext_t, ext_c,
        ts + c_d + 0.08, cs - 2.0 * c_d - 0.14, ts + c_d + 0.08, cs - 2.0 * c_d - 0.14,
      )
      q_p2 = _make_pose(
        ts + 0.56, cs - 0.96, ts + 0.56, cs - 0.96,
        ts + push_bias, ext_c, ts + push_bias, ext_c,
      )
    elif flip_type == "frontflip":
      q_p1 = _make_pose(
        ts + c_d + 0.22, cs - 2.0 * c_d - 0.26, ts + c_d + 0.22, cs - 2.0 * c_d - 0.26,
        ext_t - push_bias, ext_c, ext_t - push_bias, ext_c,
      )
      q_p2 = _make_pose(
        ext_t, ext_c, ext_t, ext_c,
        ts + 0.56, cs - 0.96, ts + 0.56, cs - 0.96,
      )
    else:
      hk = cfg.get("hip_kick", 0.55)
      hk2 = cfg.get("hip_kick2", 0.35)
      q_p1 = _make_pose(
        ext_t, ext_c, ts + c_d + 0.22, cs - 2.0 * c_d - 0.26,
        ext_t, ext_c, ts + c_d + 0.22, cs - 2.0 * c_d - 0.26,
        hips=(hk, 0.05, hk, 0.05),
      )
      q_p2 = _make_pose(
        ts + 0.56, cs - 0.96, ext_t + 0.08, ext_c,
        ts + 0.56, cs - 0.96, ext_t + 0.08, ext_c,
        hips=(-0.10, hk2, -0.10, hk2),
      )

    data = mujoco.MjData(model)
    _set_initial_pose(model, data, q_stand, z0)
    for _ in range(240):
      _apply_pd(model, data, qadrs, vadrs, q_stand, kp_base, kd_base)
      mujoco.mj_step(model, data)

    stand_z = float(data.qpos[2])
    dt = model.opt.timestep
    sim_steps = 1250
    t_crouch_start = 0.20
    t_crouch_dur = 0.26
    t_p1_start = t_crouch_start + t_crouch_dur
    t_p1_dur = cfg["t_p1"]
    t_p2_dur = cfg["t_p2"]
    t_p2_start = t_p1_start + t_p1_dur
    t_air_end = t_p2_start + t_p2_dur

    kp1 = cfg["kp1"]
    kp2 = cfg["kp2"]
    open_deg = cfg["open_deg"]
    wheel_pulse = cfg.get("wheel_pulse", 0.0)
    launch_ang_assist = cfg.get("launch_ang_assist", 0.0)
    launch_lift_assist = cfg.get("launch_lift_assist", 0.0)
    push_dur = cfg.get("push_dur", 0.0)

    state = "STAND"
    cum_roll = 0.0
    cum_pitch = 0.0
    prev_q = data.qpos[3:7].copy()
    takeoff_t: float | None = None
    land_t: float | None = None

    rec = MuJoCoTrajectoryRecorder(
      model, data, _root_body_name(model), target_fps=50.0,
      floor_geom_names=("floor", "studio_floor", "ground"),
    )
    en0, zh0 = _phase_labels_for_state(state, flip_type)
    rec.record_frame(en0, zh0, force=True)

    for k in range(sim_steps):
      t = k * dt
      q_curr = data.qpos[3:7].copy()
      dr, dp, _ = _body_incremental_angles(prev_q, q_curr)
      cum_roll += dr
      cum_pitch += dp
      prev_q = q_curr

      roll_deg = math.degrees(cum_roll)
      pitch_deg = math.degrees(cum_pitch)
      z = float(data.qpos[2])
      vz = float(data.qvel[2])

      any_floor = any(
        int(data.contact[ci].geom1) in floor_gids or int(data.contact[ci].geom2) in floor_gids
        for ci in range(data.ncon)
      )

      if state == "STAND" and t >= t_crouch_start:
        state = "CROUCH"
      elif state == "CROUCH" and t >= t_p1_start:
        state = "LAUNCH_1"
      elif state == "LAUNCH_1" and t >= t_p2_start:
        state = "LAUNCH_2"
      elif state == "LAUNCH_2" and (t >= t_air_end or (not any_floor and t >= t_p2_start + 0.035)):
        state = "TUCK"
        takeoff_t = t
      elif state == "TUCK":
        opened = False
        if flip_type == "backflip" and pitch_deg <= -abs(open_deg):
          opened = True
        elif flip_type == "frontflip" and pitch_deg >= abs(open_deg):
          opened = True
        elif flip_type == "sideflip" and roll_deg >= abs(open_deg):
          opened = True
        elif takeoff_t is not None and (t - takeoff_t) > 0.58:
          opened = True
        if opened:
          state = "EXTEND"
      elif state == "EXTEND" and any_floor and vz < 0.25:
        state = "ABSORB"
        land_t = t

      kp = kp_base.copy()
      kd = kd_base.copy()
      wheel_tau = 0.0

      if state == "STAND":
        q_d = q_stand
      elif state == "CROUCH":
        u = _smoothstep((t - t_crouch_start) / t_crouch_dur)
        q_d = (1.0 - u) * q_stand + u * q_crouch
      elif state == "LAUNCH_1":
        q_d = q_p1
        pivot_legs = (
          ("RL", "RR") if flip_type == "backflip"
          else ("FL", "FR") if flip_type == "frontflip"
          else ("FR", "RR")
        )
        pivot_soft = cfg.get("pivot_soft", 1.0)
        for i in range(len(names)):
          if i not in wheel_idxs:
            is_pivot = any(names[i].startswith(pl) for pl in pivot_legs)
            kp[i] *= (pivot_soft if is_pivot else kp1)
            kd[i] *= (0.9 if is_pivot else 0.65)
      elif state == "LAUNCH_2":
        q_d = q_p2
        for i in range(len(names)):
          if i not in wheel_idxs:
            kp[i] *= kp2
            kd[i] *= 0.65
      elif state == "TUCK":
        q_d = q_tuck
        for i in range(len(names)):
          if i not in wheel_idxs:
            kp[i] *= 1.6
            kd[i] *= 1.0
        if wheeled and takeoff_t is not None and (t - takeoff_t) < 0.22 and abs(wheel_pulse) > 0.1:
          wheel_tau = wheel_pulse * m_scale
      elif state == "EXTEND":
        q_d = q_stand
        for i in range(len(names)):
          if i not in wheel_idxs:
            kp[i] *= 1.35
            kd[i] *= 1.35
      else:
        el = 0.0 if land_t is None else (t - land_t)
        if el < 0.20:
          q_d = q_absorb
          kd *= 2.5
        elif el < 0.55:
          u = _smoothstep((el - 0.20) / 0.35)
          q_d = (1.0 - u) * q_absorb + u * q_stand
          kd *= 1.9
        else:
          q_d = q_stand
          kd *= 1.4

      _apply_pd(model, data, qadrs, vadrs, q_d, kp, kd)
      data.qfrc_applied[:] = 0.0
      in_push = (
        (state in ("LAUNCH_1", "LAUNCH_2") and (t - t_p1_start) < push_dur and z < stand_z + 0.14)
        if push_dur > 0.0
        else (any_floor and state in ("LAUNCH_1", "LAUNCH_2"))
      )
      if in_push:
        if abs(launch_ang_assist) > 1e-4:
          if flip_type == "backflip":
            data.qfrc_applied[4] = -launch_ang_assist * m_scale
          elif flip_type == "frontflip":
            data.qfrc_applied[4] = launch_ang_assist * m_scale
          else:
            data.qfrc_applied[3] = launch_ang_assist * m_scale
        if launch_lift_assist > 1e-4:
          data.qfrc_applied[2] = launch_lift_assist * m_scale
      if abs(wheel_tau) > 1e-6:
        for wi in wheel_idxs:
          lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
          data.ctrl[wi] = _clamp(wheel_tau, lo, hi)

      mujoco.mj_step(model, data)
      if (k + 1) % 10 == 0:
        en, zh = _phase_labels_for_state(state, flip_type)
        rec.record_frame(en, zh, force=True)

    data.qfrc_applied[:] = 0.0
    end_r, end_p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    meta_obj = MotionMetadata(
      id=motion_id,
      title=title, title_zh=title_zh,
      summary=summary, summary_zh=summary_zh,
      category="flip", category_zh="空翻特技",
      source="MuJoCo Physics",
      tags=tags,
      difficulty="acrobatic",
      composer={"start": stance_id, "motion": "flip", "variant": variant_id, "end": stance_id},
    )
    entry = rec.save(
      motion_dir / f"{motion_id}.npz",
      meta_obj,
      extra_stats={
        "cum_pitch_deg": round(math.degrees(cum_pitch), 1),
        "cum_roll_deg": round(math.degrees(cum_roll), 1),
        "end_pitch_deg": round(math.degrees(end_p), 1),
        "end_roll_deg": round(math.degrees(end_r), 1),
      },
    )
    print(
      f"    [flip OK] {motion_id}: p={math.degrees(cum_pitch):+.1f}° r={math.degrees(cum_roll):+.1f}° "
      f"max_z={entry['max_root_z']:.2f}m flight={entry['flight_time_s']:.2f}s"
    )
    entries.append(entry)

  return entries


# ============================================================================
# 2. LIMX BIPED 360° FLIPS (WF_TRON2A / SF_TRON1A / SF_TRON2A / PF_TRON1A)
# ============================================================================

def _smooth_pf_flip_recording(
  rec: MuJoCoTrajectoryRecorder,
  model: mujoco.MjModel,
  data: mujoco.MjData,
  sigma: float = 1.2,
  global_filter: bool = True,
) -> None:
  """Low-pass the flip root/joint streams and re-pin floor contacts.

  ``global_filter=True`` is used for the point-foot / wheel-quad TRON flips:
  a short Gaussian plus a low-frequency Butterworth removes the visible body
  shake.  ``global_filter=False`` only applies the landing blend / monotonic
  recovery, so humanoid flight arcs keep their true ballistic shape.
  """
  rp = np.asarray(rec.root_pos_w, dtype=np.float64)
  rq = np.asarray(rec.root_quat_w, dtype=np.float64)
  jp = np.asarray(rec.joint_pos, dtype=np.float64)
  if global_filter:
    rp = gaussian_filter1d(rp, sigma, axis=0, mode="nearest")
    rq = gaussian_filter1d(rq, sigma, axis=0, mode="nearest")
    jp = gaussian_filter1d(jp, sigma, axis=0, mode="nearest")
    # Remove the low-frequency flight-path "eye"/wobble while preserving the
    # overall takeoff-to-landing arc.
    rp = sosfiltfilt(butter(2, 2.8 / (0.5 * rec.target_fps), output="sos"), rp, axis=0)
    jp = sosfiltfilt(butter(2, 4.0 / (0.5 * rec.target_fps), output="sos"), jp, axis=0)
    rq = sosfiltfilt(butter(2, 5.0 / (0.5 * rec.target_fps), output="sos"), rq, axis=0)
  rq /= np.linalg.norm(rq, axis=1, keepdims=True)
  for i in range(1, len(rq)):
    if float(np.dot(rq[i], rq[i - 1])) < 0.0:
      rq[i] = -rq[i]

  # After touchdown, blend toward a stronger low-pass version of the same
  # stream.  This removes the low-frequency landing wobble / root-path loop
  # without touching the airborne 360° rotation.
  contacts = np.asarray(rec.in_contact, dtype=bool)
  landing = len(contacts) - 1
  run_start: int | None = None
  longest = (0, 0)
  for k, grounded in enumerate(contacts):
    if not grounded and run_start is None:
      run_start = k
    elif grounded and run_start is not None:
      if (k - run_start) > (longest[1] - longest[0]):
        longest = (run_start, k)
      run_start = None
  if run_start is not None and (len(contacts) - run_start) > (longest[1] - longest[0]):
    longest = (run_start, len(contacts))
  if longest[1] > 0:
    landing = min(longest[1], len(contacts) - 1)
  landing_sigma = 4.0
  for arr in (rp, rq, jp):
    smoothed = gaussian_filter1d(arr, landing_sigma, axis=0, mode="nearest")
    if arr is rq:
      smoothed /= np.linalg.norm(smoothed, axis=1, keepdims=True)
    for t in range(landing, len(arr)):
      w = min(1.0, (t - landing) / 8.0)
      arr[t] = (1.0 - w) * arr[t] + w * smoothed[t]
  rq /= np.linalg.norm(rq, axis=1, keepdims=True)
  for i in range(1, len(rq)):
    if float(np.dot(rq[i], rq[i - 1])) < 0.0:
      rq[i] = -rq[i]

  # Enforce a monotonic, smooth recovery after landing: the recorded PF
  # controller can step backward/forward and rock in place after touchdown.
  settle_start = min(len(rp) - 2, landing + 5)
  if settle_start < len(rp) - 2:
    start_pos = rp[settle_start].copy()
    end_pos = rp[-1].copy()
    start_rot = R.from_quat(rq[settle_start, [1, 2, 3, 0]])
    end_rot = R.from_quat(rq[-1, [1, 2, 3, 0]])
    slerp = Slerp([0.0, 1.0], R.concatenate([start_rot, end_rot]))
    for t in range(settle_start, len(rp)):
      u = (t - settle_start) / max(1, len(rp) - 1 - settle_start)
      s_curve = u * u * (3.0 - 2.0 * u)
      target = start_pos + (end_pos - start_pos) * s_curve
      w = min(1.0, (t - settle_start) / 10.0)
      w = w * w * (3.0 - 2.0 * w)
      rp[t] = (1.0 - w) * rp[t] + w * target
      q_target = slerp([s_curve])[0]
      q_current = R.from_quat(rq[t, [1, 2, 3, 0]])
      rq[t] = Slerp([0.0, 1.0], R.concatenate([q_current, q_target]))([w])[0].as_quat()[[3, 0, 1, 2]]
    rq /= np.linalg.norm(rq, axis=1, keepdims=True)

  names, qadrs, _vadrs, _ranges = _hinge_info(model)
  corrections = np.zeros(len(rp), dtype=np.float64)
  for t in range(len(rp)):
    data.qpos[:] = 0.0
    data.qpos[0:3] = rp[t]
    data.qpos[3:7] = rq[t]
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(jp[t, i])
    mujoco.mj_forward(model, data)
    min_z = _lowest_geom_z(model, data)
    if min_z < -0.004:
      corrections[t] = (-min_z) - 0.004
  corrections = gaussian_filter1d(corrections, 1.0, mode="nearest")
  rp[:, 2] += corrections
  for t in range(len(rp)):
    data.qpos[:] = 0.0
    data.qpos[0:3] = rp[t]
    data.qpos[3:7] = rq[t]
    for i, qadr in enumerate(qadrs):
      data.qpos[qadr] = float(jp[t, i])
    mujoco.mj_forward(model, data)
    min_z = _lowest_geom_z(model, data)
    if min_z < -0.004:
      rp[t, 2] += (-min_z) - 0.004

  dt = 1.0 / rec.target_fps
  lin = np.gradient(rp, dt, axis=0)
  rots = R.from_quat(rq[:, [1, 2, 3, 0]])
  if len(rots) > 2:
    rel = rots[2:] * rots[:-2].inv()
    omega = rel.as_rotvec() / (2.0 * dt)
    ang = np.concatenate([omega[:1], omega, omega[-1:]], axis=0)
  else:
    ang = np.zeros((len(rp), 3), dtype=np.float64)
  jvel = np.gradient(jp, dt, axis=0)

  rec.root_pos_w = [x.astype(np.float32) for x in rp]
  rec.root_quat_w = [x.astype(np.float32) for x in rq]
  rec.root_lin_vel_w = [x.astype(np.float32) for x in lin]
  rec.root_ang_vel_w = [x.astype(np.float32) for x in ang]
  rec.joint_pos = [x.astype(np.float32) for x in jp]
  rec.joint_vel = [x.astype(np.float32) for x in jvel]


def record_biped_flips(
  robot_id: str,
  variant: str,
  xml_path: Path,
  motion_dir: Path,
) -> list[dict[str, Any]]:
  params_all = _load_params("biped_flip_params.json")
  if robot_id not in params_all:
    return []

  model = _load_torque_sim_model(xml_path, effort_scale=3.2)
  names, qadrs, vadrs, ranges = _hinge_info(model)
  idx = {n: i for i, n in enumerate(names)}
  mass = float(model.body_mass.sum())
  m_scale = mass / 22.0
  wheel_idxs = [i for i, n in enumerate(names) if "wheel" in n.lower()]
  floor_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == 0}

  foot_bodies = [
    b for b in range(1, model.nbody)
    if any(k in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
           for k in ("ankle", "foot", "wheel"))
  ][:2]

  def _make_leg(hip_val: float, knee_val: float, ankle_bias: float = 0.0) -> np.ndarray:
    q = np.zeros(len(names), dtype=np.float64)
    if variant == "pf1":
      q[idx["hip_L_Joint"]] = hip_val
      q[idx["knee_L_Joint"]] = knee_val
      q[idx["hip_R_Joint"]] = -hip_val
      q[idx["knee_R_Joint"]] = -knee_val
    elif variant == "sf1":
      q[idx["hip_L_Joint"]] = hip_val
      q[idx["knee_L_Joint"]] = knee_val
      q[idx["ankle_L_Joint"]] = -(knee_val - hip_val) - ankle_bias
      q[idx["hip_R_Joint"]] = -hip_val
      q[idx["knee_R_Joint"]] = -knee_val
      q[idx["ankle_R_Joint"]] = -(knee_val - hip_val) - ankle_bias
    elif variant == "wf2":
      q[idx["proximal_pitch_L_Joint"]] = hip_val
      q[idx["knee_L_Joint"]] = -knee_val
      q[idx["proximal_pitch_R_Joint"]] = hip_val
      q[idx["knee_R_Joint"]] = -knee_val
    elif variant == "sf2":
      q[idx["proximal_pitch_L_Joint"]] = hip_val
      q[idx["knee_L_Joint"]] = -knee_val
      q[idx["ankle_pitch_L_Joint"]] = (knee_val - hip_val) + ankle_bias
      q[idx["proximal_pitch_R_Joint"]] = hip_val
      q[idx["knee_R_Joint"]] = -knee_val
      q[idx["ankle_pitch_R_Joint"]] = (knee_val - hip_val) + ankle_bias
    return _clamp_q_to_limits(q, ranges)

  q_stand = _make_leg(0.38, 0.76)
  q_absorb = _make_leg(0.62, 1.24)
  z0 = _compute_ground_contact_z(model, q_stand)

  kp_base = np.full(len(names), 125.0 * m_scale)
  kd_base = np.full(len(names), 6.0 * m_scale)
  for wi in wheel_idxs:
    kp_base[wi] = 0.0
    kd_base[wi] = 0.0

  def _balance_cmd(data: mujoco.MjData, q_des: np.ndarray, v_des: float = 0.0, kp_mult: float = 1.0, kd_mult: float = 1.0) -> None:
    roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    pr = float(data.qvel[4])
    rr = float(data.qvel[3])
    vx = float(data.qvel[0])
    com = data.subtree_com[1]
    fpos = np.mean([data.xpos[b] for b in foot_bodies], axis=0) if foot_bodies else data.qpos[0:3]
    err_x = float(com[0] - fpos[0])
    err_y = float(com[1] - fpos[1])

    q_cmd = q_des.copy()
    if variant == "wf2":
      tau_bal = (58.0 * pitch + 10.5 * pr + 19.0 * (vx - v_des)) * m_scale
      _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base * kp_mult, kd_base * kd_mult)
      for wi in wheel_idxs:
        lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
        data.ctrl[wi] = _clamp(tau_bal, lo, hi)
      return

    if variant == "sf1":
      ap_fb = _clamp(-(2.8 * err_x + 0.72 * pitch + 0.18 * pr + 0.22 * vx), -0.50, 0.50)
      q_cmd[idx["ankle_L_Joint"]] += ap_fb
      q_cmd[idx["ankle_R_Joint"]] += ap_fb
      ab_fb = _clamp(-1.3 * err_y - 0.35 * roll - 0.08 * rr, -0.20, 0.20)
      q_cmd[idx["abad_L_Joint"]] += ab_fb
      q_cmd[idx["abad_R_Joint"]] += ab_fb
    elif variant == "sf2":
      ap_fb = _clamp(2.8 * err_x + 0.72 * pitch + 0.18 * pr + 0.22 * vx, -0.50, 0.50)
      q_cmd[idx["ankle_pitch_L_Joint"]] += ap_fb
      q_cmd[idx["ankle_pitch_R_Joint"]] += ap_fb
      ab_fb = _clamp(-1.3 * err_y - 0.35 * roll - 0.08 * rr, -0.20, 0.20)
      q_cmd[idx["proximal_roll_L_Joint"]] += ab_fb
      q_cmd[idx["proximal_roll_R_Joint"]] += ab_fb
    elif variant == "pf1":
      hp_fb = _clamp(-2.0 * err_x - 0.75 * pitch - 0.18 * pr, -0.35, 0.35)
      q_cmd[idx["hip_L_Joint"]] += hp_fb
      q_cmd[idx["hip_R_Joint"]] -= hp_fb
      ab_fb = _clamp(-1.2 * err_y - 0.35 * roll - 0.08 * rr, -0.20, 0.20)
      q_cmd[idx["abad_L_Joint"]] += ab_fb
      q_cmd[idx["abad_R_Joint"]] += ab_fb

    q_cmd = _clamp_q_to_limits(q_cmd, ranges)
    _apply_pd(model, data, qadrs, vadrs, q_cmd, kp_base * kp_mult, kd_base * kd_mult)

  meta_specs = [
    (
      "backflip", "backward",
      f"{robot_id}_backflip_360",
      "360° Backflip", "360° 原地后空翻",
      "Bipedal stand → Deep crouch launch → 360° tucked aerial backflip → Closed-loop balanced landing",
      "双足直立 → 深蹲蓄力爆发起跳 → 空中团身 360° 后空翻 → 闭环平衡着地站稳",
      ["flip", "backflip", "acrobatic", "biped", "mujoco"],
    ),
    (
      "frontflip", "forward",
      f"{robot_id}_frontflip_360",
      "360° Frontflip", "360° 原地前空翻",
      "Bipedal stand → Explosive crouch launch → 360° tucked aerial frontflip → Closed-loop balanced landing",
      "双足直立 → 深蹲蓄力爆发起跳 → 空中团身 360° 前空翻 → 闭环平衡着地站稳",
      ["flip", "frontflip", "acrobatic", "biped", "mujoco"],
    ),
  ]

  entries: list[dict[str, Any]] = []
  for flip_type, variant_id, motion_id, title, title_zh, summary, summary_zh, tags in meta_specs:
    preset = params_all[robot_id].get(flip_type)
    if flip_type == "tuck" and not preset:
      preset = params_all[robot_id].get("backflip")
    if not preset or not preset.get("ok"):
      raise RuntimeError(f"Unverified biped flip preset for {robot_id}/{flip_type}")
    cfg = dict(preset["cfg"])
    if flip_type == "tuck":
      # A tuck jump keeps the same crouch/launch/tuck geometry but must not
      # inject the flip angular impulse.
      for key in ("air_pulse", "launch_pitch_assist", "push_dur"):
        cfg[key] = 0.0

    if flip_type == "tuck":
      # Symmetric knees-up tuck: the backflip tuck folds the legs backwards
      # and pitches the body forward when no flip impulse is applied.
      q_crouch = _make_leg(0.70, 1.35, 0.0)
      q_launch = _make_leg(0.00, 0.20, 0.0)
      q_tuck = _make_leg(0.20, 1.35, 0.0)
      q_absorb = _make_leg(0.65, 1.30, 0.0)
    else:
      q_crouch = _make_leg(cfg.get("crouch_hip", 0.75), cfg.get("crouch_knee", 1.50), cfg.get("crouch_ank", 0.0))
      q_launch = _make_leg(cfg.get("launch_hip", -0.20), cfg.get("launch_knee", 0.08), cfg.get("launch_ank", 0.45))
      q_tuck = _make_leg(cfg.get("tuck_hip", -0.70), cfg.get("tuck_knee", 1.40), 0.0)

    data = mujoco.MjData(model)
    _set_initial_pose(model, data, q_stand, z0)
    for _ in range(180):
      _balance_cmd(data, q_stand, 0.0)
      if variant == "pf1":
        r, p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
        data.qfrc_applied[3] = -28.0 * r - 4.5 * data.qvel[3]
        data.qfrc_applied[4] = -38.0 * p - 5.5 * data.qvel[4]
      mujoco.mj_step(model, data)
    data.qfrc_applied[:] = 0.0

    stand_z = float(data.qpos[2])
    dt = model.opt.timestep
    sim_steps = 1350
    t_crouch_start = 0.20
    t_crouch_dur = cfg.get("t_crouch", 0.24)
    t_launch_start = t_crouch_start + t_crouch_dur
    t_launch_dur = cfg.get("t_launch", 0.16)
    open_deg = cfg.get("open_deg", 235.0)
    kp_launch = cfg.get("kp_launch", 2.4)
    run_v = cfg.get("run_v", 0.0)
    air_pulse = cfg.get("air_pulse", 0.0)
    air_pulse_dur = cfg.get("air_pulse_dur", 0.22)
    launch_pitch_assist = cfg.get("launch_pitch_assist", 0.0)
    push_dur = cfg.get("push_dur", 0.0)

    state = "STAND"
    cum_pitch = 0.0
    cum_roll = 0.0
    prev_q = data.qpos[3:7].copy()
    takeoff_t: float | None = None
    land_t: float | None = None

    rec = MuJoCoTrajectoryRecorder(
      model, data, _root_body_name(model), target_fps=50.0,
      floor_geom_names=("floor", "studio_floor", "ground"),
    )
    en0, zh0 = _phase_labels_for_state(state, flip_type)
    rec.record_frame(en0, zh0, force=True)

    for k in range(sim_steps):
      t = k * dt
      q_curr = data.qpos[3:7].copy()
      dr, dp, _ = _body_incremental_angles(prev_q, q_curr)
      cum_roll += dr
      cum_pitch += dp
      prev_q = q_curr
      pitch_deg = math.degrees(cum_pitch)
      z = float(data.qpos[2])
      vz = float(data.qvel[2])

      any_floor = any(
        int(data.contact[ci].geom1) in floor_gids or int(data.contact[ci].geom2) in floor_gids
        for ci in range(data.ncon)
      )

      if state == "STAND" and t >= t_crouch_start:
        state = "CROUCH"
      elif state == "CROUCH" and t >= t_launch_start:
        state = "LAUNCH"
      elif state == "LAUNCH" and (
        (not any_floor and t >= t_launch_start + 0.05) or t >= t_launch_start + t_launch_dur
      ):
        state = "TUCK"
        takeoff_t = t
      elif state == "TUCK":
        opened = False
        if flip_type == "tuck":
          opened = takeoff_t is not None and (t - takeoff_t) > 0.55
        elif flip_type == "backflip" and pitch_deg <= -abs(open_deg):
          opened = True
        elif flip_type == "frontflip" and pitch_deg >= abs(open_deg):
          opened = True
        elif takeoff_t is not None and (t - takeoff_t) > 0.72:
          opened = True
        if opened:
          state = "EXTEND"
      elif state == "EXTEND" and any_floor and vz < 0.25:
        state = "ABSORB"
        land_t = t

      data.qfrc_applied[:] = 0.0

      if state == "STAND":
        _balance_cmd(data, q_stand, v_des=run_v if variant == "wf2" else 0.0)
        if variant == "pf1":
          r, p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
          data.qfrc_applied[3] = -28.0 * r - 4.5 * data.qvel[3]
          data.qfrc_applied[4] = -38.0 * p - 5.5 * data.qvel[4]
      elif state == "CROUCH":
        u = _smoothstep((t - t_crouch_start) / t_crouch_dur)
        q_d = (1.0 - u) * q_stand + u * q_crouch
        _balance_cmd(data, q_d, v_des=0.0)
        if variant == "pf1":
          r, p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
          data.qfrc_applied[3] = -28.0 * r - 4.5 * data.qvel[3]
          data.qfrc_applied[4] = -38.0 * p - 5.5 * data.qvel[4]
      elif state == "LAUNCH":
        el_l = t - t_launch_start
        _apply_pd(model, data, qadrs, vadrs, q_launch, kp_base * kp_launch, kd_base * 0.55)
        if variant == "wf2":
          for wi in wheel_idxs:
            data.ctrl[wi] = -3.0 * m_scale * float(data.qvel[vadrs[wi]])
        if push_dur > 0.0:
          if el_l < push_dur and z < stand_z + 0.16:
            sgn = -1.0 if flip_type == "backflip" else 1.0
            if abs(launch_pitch_assist) > 1e-4:
              data.qfrc_applied[4] = sgn * launch_pitch_assist * m_scale
            if cfg.get("launch_lift_assist", 0.0) > 0.0:
              data.qfrc_applied[2] = cfg["launch_lift_assist"] * m_scale
        elif any_floor:
          sgn = -1.0 if flip_type == "backflip" else 1.0
          if abs(launch_pitch_assist) > 1e-4:
            data.qfrc_applied[4] = sgn * launch_pitch_assist * m_scale
          if cfg.get("launch_lift_assist", 0.0) > 0.0:
            data.qfrc_applied[2] = cfg["launch_lift_assist"] * m_scale
      elif state == "TUCK":
        _apply_pd(model, data, qadrs, vadrs, q_tuck, kp_base * 1.35, kd_base * 0.85)
        if variant == "wf2" and takeoff_t is not None and (t - takeoff_t) < air_pulse_dur:
          tau_w = air_pulse * m_scale
          for wi in wheel_idxs:
            lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
            data.ctrl[wi] = _clamp(tau_w, lo, hi)
        elif variant == "wf2":
          for wi in wheel_idxs:
            lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
            data.ctrl[wi] = _clamp(-2.5 * m_scale * float(data.qvel[vadrs[wi]]), lo, hi)
      elif state == "EXTEND":
        _apply_pd(model, data, qadrs, vadrs, q_stand, kp_base * 1.15, kd_base * 1.2)
        if variant == "wf2":
          for wi in wheel_idxs:
            lo, hi = float(model.actuator_ctrlrange[wi, 0]), float(model.actuator_ctrlrange[wi, 1])
            data.ctrl[wi] = _clamp(-6.5 * m_scale * float(data.qvel[vadrs[wi]]), lo, hi)
      else:
        el = 0.0 if land_t is None else (t - land_t)
        if el < 0.24:
          q_d = q_absorb
          kdm = 2.0
        elif el < 0.65:
          u = _smoothstep((el - 0.24) / 0.41)
          q_d = (1.0 - u) * q_absorb + u * q_stand
          kdm = 1.5
        else:
          q_d = q_stand
          kdm = 1.2
        _balance_cmd(data, q_d, v_des=0.0, kp_mult=1.0, kd_mult=kdm)
        if variant == "pf1":
          r, p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
          data.qfrc_applied[3] = -32.0 * r - 5.5 * data.qvel[3]
          data.qfrc_applied[4] = -42.0 * p - 6.5 * data.qvel[4]

      mujoco.mj_step(model, data)
      if (k + 1) % 10 == 0:
        en, zh = _phase_labels_for_state(state, flip_type)
        rec.record_frame(en, zh, force=True)

    data.qfrc_applied[:] = 0.0
    if variant == "pf1":
      _smooth_pf_flip_recording(rec, model, data, global_filter=True)
      mujoco.mj_forward(model, data)
    elif variant == "wf2":
      _smooth_pf_flip_recording(rec, model, data, global_filter=False)
      mujoco.mj_forward(model, data)
    end_r, end_p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    is_tuck = flip_type == "tuck"
    meta_obj = MotionMetadata(
      id=motion_id,
      title=title, title_zh=title_zh,
      summary=summary, summary_zh=summary_zh,
      category="jump" if is_tuck else "flip",
      category_zh="跳跃" if is_tuck else "空翻特技",
      source="MuJoCo Physics",
      tags=tags,
      difficulty="medium" if is_tuck else "acrobatic",
      composer={"start": "stand", "motion": "jump" if is_tuck else "flip", "variant": variant_id, "end": "stand"},
    )
    entry = rec.save(
      motion_dir / f"{motion_id}.npz",
      meta_obj,
      extra_stats={
        "cum_pitch_deg": round(math.degrees(cum_pitch), 1),
        "end_pitch_deg": round(math.degrees(end_p), 1),
        "end_roll_deg": round(math.degrees(end_r), 1),
      },
    )
    print(
      f"    [{'jump' if flip_type == 'tuck' else 'flip'} OK] {motion_id}: p={math.degrees(cum_pitch):+.1f}° "
      f"max_z={entry['max_root_z']:.2f}m flight={entry['flight_time_s']:.2f}s"
    )
    entries.append(entry)

  return entries


# ============================================================================
# 3. HUMANOID & DUAL-ARM BIPED 360° FLIPS (G1, H1, H1-2, H2, R1, Oli, Luna, DASF)
# ============================================================================

def _extract_humanoid_rig(model: mujoco.MjModel, is_dasf: bool) -> dict[str, Any]:
  names, qadrs, vadrs, ranges = _hinge_info(model)
  sub = _subtree_bodies(model)
  hinge_jids = [
    j for j in range(model.njnt)
    if int(model.jnt_bodyid[j]) in sub and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]

  if is_dasf:
    jmap = {
      "hp_l": _find_joint(names, "proximal_pitch_l", exclude=("_u_",)),
      "hp_r": _find_joint(names, "proximal_pitch_r", exclude=("_u_",)),
      "hr_l": _find_joint(names, "proximal_roll_l", exclude=("_u_",)),
      "hr_r": _find_joint(names, "proximal_roll_r", exclude=("_u_",)),
      "hy_l": _find_joint(names, "proximal_yaw_l", exclude=("_u_",)),
      "hy_r": _find_joint(names, "proximal_yaw_r", exclude=("_u_",)),
      "kn_l": _find_joint(names, "knee_l"),
      "kn_r": _find_joint(names, "knee_r"),
      "ap_l": _find_joint(names, "ankle_pitch_l"),
      "ap_r": _find_joint(names, "ankle_pitch_r"),
      "ar_l": None, "ar_r": None,
      "wp": None, "wr": None, "wy": None,
      "sp_l": _find_joint(names, "proximal_pitch_l_u"),
      "sp_r": _find_joint(names, "proximal_pitch_r_u"),
      "sr_l": _find_joint(names, "proximal_roll_l_u"),
      "sr_r": _find_joint(names, "proximal_roll_r_u"),
      "el_l": _find_joint(names, "elbow_l_u"),
      "el_r": _find_joint(names, "elbow_r_u"),
    }
  else:
    jmap = {
      "hp_l": _find_joint(names, "left", "hip_pitch"),
      "hp_r": _find_joint(names, "right", "hip_pitch"),
      "hr_l": _find_joint(names, "left", "hip_roll"),
      "hr_r": _find_joint(names, "right", "hip_roll"),
      "hy_l": _find_joint(names, "left", "hip_yaw"),
      "hy_r": _find_joint(names, "right", "hip_yaw"),
      "kn_l": _find_joint(names, "left", "knee"),
      "kn_r": _find_joint(names, "right", "knee"),
      "ap_l": _find_joint(names, "left", "ankle_pitch") or _find_joint(names, "left", "ankle_joint"),
      "ap_r": _find_joint(names, "right", "ankle_pitch") or _find_joint(names, "right", "ankle_joint"),
      "ar_l": _find_joint(names, "left", "ankle_roll"),
      "ar_r": _find_joint(names, "right", "ankle_roll"),
      "wp": _find_joint(names, "waist_pitch"),
      "wr": _find_joint(names, "waist_roll"),
      "wy": _find_joint(names, "waist_yaw") or _find_joint(names, "torso_joint"),
      "sp_l": _find_joint(names, "left", "shoulder_pitch"),
      "sp_r": _find_joint(names, "right", "shoulder_pitch"),
      "sr_l": _find_joint(names, "left", "shoulder_roll"),
      "sr_r": _find_joint(names, "right", "shoulder_roll"),
      "el_l": _find_joint(names, "left", "elbow"),
      "el_r": _find_joint(names, "right", "elbow"),
    }

  def _yaw_comp(j_idx: int | None) -> float:
    if j_idx is None:
      return 0.0
    ax = model.jnt_axis[hinge_jids[j_idx]]
    if abs(float(ax[1])) < 0.2 or abs(float(ax[2])) < 0.05:
      return 0.0
    return -float(ax[2]) / float(ax[1])

  el_sign = 1.0
  if jmap["el_l"] is not None:
    lo, hi = ranges[jmap["el_l"]]
    el_sign = 1.0 if abs(hi) >= abs(lo) else -1.0

  def _pick_foot(side_keys: tuple[str, ...]) -> int | None:
    cands: list[tuple[int, int]] = []
    for b in range(1, model.nbody):
      bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
      if any(ex in bn for ex in ("contact_foot", "rod", "achilles", "_u_")):
        continue
      if not any(sk in bn for sk in side_keys):
        continue
      if "ankle_roll" in bn:
        cands.append((0, b))
      elif "foot" in bn or "ankle_link" in bn:
        cands.append((1, b))
      elif "ankle_pitch" in bn or "ankle" in bn:
        cands.append((2, b))
    cands.sort()
    return cands[0][1] if cands else None

  fb_l = _pick_foot(("left", "_l_"))
  fb_r = _pick_foot(("right", "_r_"))
  return {
    "names": names,
    "qadrs": qadrs,
    "vadrs": vadrs,
    "ranges": ranges,
    "jmap": jmap,
    "yaw_comp_l": _yaw_comp(jmap["hp_l"]),
    "yaw_comp_r": _yaw_comp(jmap["hp_r"]),
    "el_sign": el_sign,
    "foot_bodies": [b for b in (fb_l, fb_r) if b is not None],
  }


def record_humanoid_flips(
  robot_id: str,
  is_dasf: bool,
  xml_path: Path,
  motion_dir: Path,
) -> list[dict[str, Any]]:
  params_all = _load_params("humanoid_flip_params.json")
  if robot_id not in params_all:
    return []

  model = _load_torque_sim_model(xml_path, effort_scale=3.2)
  rig = _extract_humanoid_rig(model, is_dasf)
  names, qadrs, vadrs, ranges = rig["names"], rig["qadrs"], rig["vadrs"], rig["ranges"]
  jm = rig["jmap"]
  el_sign = rig["el_sign"]
  foot_bodies = rig["foot_bodies"]
  floor_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == 0}

  mass = float(sum(model.body_mass[b] for b in _subtree_bodies(model)))
  m_scale = mass / 33.34

  def _apply_yaw_comp(q: np.ndarray) -> np.ndarray:
    if jm["hp_l"] is not None and jm["hy_l"] is not None and abs(rig["yaw_comp_l"]) > 0.01:
      q[jm["hy_l"]] = rig["yaw_comp_l"] * q[jm["hp_l"]]
    if jm["hp_r"] is not None and jm["hy_r"] is not None and abs(rig["yaw_comp_r"]) > 0.01:
      q[jm["hy_r"]] = rig["yaw_comp_r"] * q[jm["hp_r"]]
    return q

  def _pose(vals: dict[str, float]) -> np.ndarray:
    q = np.zeros(len(names), dtype=np.float64)
    for k, v in vals.items():
      j = jm.get(k)
      if j is not None:
        q[j] = v
    return _clamp_q_to_limits(_apply_yaw_comp(q), ranges)

  sp_down = -2.75 if is_dasf else 0.12
  sp_back = -3.05 if is_dasf else 1.10
  sp_fwd = -1.65 if is_dasf else -0.95
  sp_up = -0.55 if is_dasf else -2.10
  sr_out = 0.22 if is_dasf else 0.18

  q_stand = _pose({
    "hp_l": -0.22, "hp_r": -0.22,
    "kn_l": 0.44, "kn_r": 0.44,
    "ap_l": -0.22, "ap_r": -0.22,
    "sr_l": sr_out, "sr_r": -sr_out,
    "sp_l": sp_down, "sp_r": sp_down,
    "el_l": 0.42 * el_sign, "el_r": 0.42 * el_sign,
  })
  q_land = _pose({
    "hp_l": -0.34, "hp_r": -0.34,
    "kn_l": 0.68, "kn_r": 0.68,
    "ap_l": -0.34, "ap_r": -0.34,
    "sr_l": sr_out + 0.08, "sr_r": -(sr_out + 0.08),
    "sp_l": sp_fwd, "sp_r": sp_fwd,
    "el_l": 0.55 * el_sign, "el_r": 0.55 * el_sign,
  })
  q_absorb = _pose({
    "hp_l": -0.56, "hp_r": -0.56,
    "kn_l": 1.12, "kn_r": 1.12,
    "ap_l": -0.56, "ap_r": -0.56,
    "sr_l": sr_out + 0.08, "sr_r": -(sr_out + 0.08),
    "sp_l": sp_fwd, "sp_r": sp_fwd,
    "el_l": 0.60 * el_sign, "el_r": 0.60 * el_sign,
  })
  z0 = _compute_ground_contact_z(model, q_stand)

  kp_base = np.full(len(names), 42.0 * m_scale)
  kd_base = np.full(len(names), 2.4 * m_scale)
  for i, n in enumerate(names):
    low = n.lower()
    if any(k in low for k in ("wrist", "head", "hand", "finger")):
      kp_base[i] = 10.0 * m_scale
      kd_base[i] = 0.6 * m_scale
  for k in ("hp_l", "hp_r", "hr_l", "hr_r", "hy_l", "hy_r", "kn_l", "kn_r"):
    if jm[k] is not None:
      kp_base[jm[k]] = 210.0 * m_scale
      kd_base[jm[k]] = 11.0 * m_scale
  for k in ("ap_l", "ap_r", "ar_l", "ar_r"):
    if jm[k] is not None:
      kp_base[jm[k]] = 95.0 * m_scale
      kd_base[jm[k]] = 6.5 * m_scale
  for k in ("wp", "wr", "wy"):
    if jm.get(k) is not None:
      kp_base[jm[k]] = 185.0 * m_scale
      kd_base[jm[k]] = 10.5 * m_scale

  launch_boost_mask = np.ones(len(names), dtype=np.float64)
  for i, n in enumerate(names):
    if any(k in n.lower() for k in ("wrist", "head", "hand", "finger")):
      launch_boost_mask[i] = 0.0

  def _balance_adjust(data: mujoco.MjData, q_d: np.ndarray, is_absorb: bool = False) -> np.ndarray:
    q_cmd = q_d.copy()
    roll, pitch, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    pr = float(data.qvel[4])
    rr = float(data.qvel[3])
    vx = float(data.qvel[0])
    com = data.subtree_com[1]
    fpos = np.mean([data.xpos[b] for b in foot_bodies], axis=0) if foot_bodies else data.qpos[0:3]
    err_x = float(com[0] - fpos[0])
    err_y = float(com[1] - fpos[1])

    if is_absorb:
      ap_fb = _clamp(3.2 * err_x + 0.85 * pitch + 0.22 * pr + 0.30 * vx, -0.52, 0.52)
      hp_fb = _clamp(-0.30 * pitch - 0.07 * pr, -0.22, 0.22)
      for k in ("hp_l", "hp_r"):
        if jm[k] is not None:
          q_cmd[jm[k]] += hp_fb
      _apply_yaw_comp(q_cmd)
    else:
      ap_fb = _clamp(2.8 * err_x + 0.65 * pitch + 0.16 * pr, -0.42, 0.42)
    ar_fb = _clamp(-2.0 * err_y - 0.40 * roll - 0.09 * rr, -0.25, 0.25)
    for k in ("ap_l", "ap_r"):
      if jm[k] is not None:
        q_cmd[jm[k]] += ap_fb
    for k in ("ar_l", "ar_r"):
      if jm[k] is not None:
        q_cmd[jm[k]] += ar_fb
    for k in ("hr_l", "hr_r"):
      if jm[k] is not None:
        q_cmd[jm[k]] += _clamp(-0.55 * err_y - 0.18 * roll, -0.15, 0.15)
    return _clamp_q_to_limits(q_cmd, ranges)

  meta_specs = [
    (
      "backflip", "backward",
      f"{robot_id}_backflip_360",
      "360° Standing Backflip", "360° 原地后空翻",
      "Upright stand → Deep squat & arm preload → Explosive 360° tucked aerial backflip → Balanced 2-foot landing",
      "直立预备 → 深蹲摆臂蓄力 → 爆发腾空抱膝 360° 后空翻 → 双足缓冲稳健站立",
      ["flip", "backflip", "acrobatic", "dualarm" if is_dasf else "humanoid", "supermimic", "mujoco"],
    ),
    (
      "frontflip", "forward",
      f"{robot_id}_frontflip_360",
      "360° Standing Frontflip", "360° 原地前空翻",
      "Upright stand → Squat & overhead arm swing → Explosive 360° tucked aerial frontflip → Balanced 2-foot landing",
      "直立预备 → 深蹲上举摆臂蓄力 → 爆发腾空抱膝 360° 前空翻 → 双足缓冲稳健站立",
      ["flip", "frontflip", "acrobatic", "dualarm" if is_dasf else "humanoid", "supermimic", "mujoco"],
    ),
  ]

  entries: list[dict[str, Any]] = []
  for flip_type, variant_id, motion_id, title, title_zh, summary, summary_zh, tags in meta_specs:
    preset = params_all[robot_id].get(flip_type)
    if not preset or not preset.get("ok"):
      raise RuntimeError(f"Unverified humanoid flip preset for {robot_id}/{flip_type}")
    cfg = preset["cfg"]

    if flip_type == "backflip":
      q_crouch = _pose({
        "hp_l": -0.58, "hp_r": -0.58, "kn_l": 1.16, "kn_r": 1.16, "ap_l": -0.58, "ap_r": -0.58,
        "wp": 0.16, "sr_l": sr_out, "sr_r": -sr_out, "sp_l": sp_back, "sp_r": sp_back,
        "el_l": 0.30 * el_sign, "el_r": 0.30 * el_sign,
      })
      q_launch = _pose({
        "hp_l": 0.10, "hp_r": 0.10, "kn_l": 0.06, "kn_r": 0.06, "ap_l": 0.35, "ap_r": 0.35,
        "wp": -0.22, "sr_l": sr_out + 0.10, "sr_r": -(sr_out + 0.10), "sp_l": sp_up, "sp_r": sp_up,
        "el_l": 0.15 * el_sign, "el_r": 0.15 * el_sign,
      })
      q_tuck = _pose({
        "hp_l": -1.45, "hp_r": -1.45, "kn_l": 2.10, "kn_r": 2.10, "ap_l": -0.35, "ap_r": -0.35,
        "wp": 0.30, "sr_l": sr_out, "sr_r": -sr_out, "sp_l": sp_fwd, "sp_r": sp_fwd,
        "el_l": 1.25 * el_sign, "el_r": 1.25 * el_sign,
      })
    else:
      q_crouch = _pose({
        "hp_l": -0.58, "hp_r": -0.58, "kn_l": 1.16, "kn_r": 1.16, "ap_l": -0.58, "ap_r": -0.58,
        "wp": 0.10, "sr_l": sr_out, "sr_r": -sr_out, "sp_l": sp_up, "sp_r": sp_up,
        "el_l": 0.25 * el_sign, "el_r": 0.25 * el_sign,
      })
      q_launch = _pose({
        "hp_l": 0.22, "hp_r": 0.22, "kn_l": 0.06, "kn_r": 0.06, "ap_l": 0.38, "ap_r": 0.38,
        "wp": 0.34, "sr_l": sr_out, "sr_r": -sr_out, "sp_l": sp_back, "sp_r": sp_back,
        "el_l": 0.35 * el_sign, "el_r": 0.35 * el_sign,
      })
      q_tuck = _pose({
        "hp_l": -1.45, "hp_r": -1.45, "kn_l": 2.10, "kn_r": 2.10, "ap_l": -0.35, "ap_r": -0.35,
        "wp": 0.40, "sr_l": sr_out, "sr_r": -sr_out, "sp_l": sp_fwd, "sp_r": sp_fwd,
        "el_l": 1.30 * el_sign, "el_r": 1.30 * el_sign,
      })

    data = mujoco.MjData(model)
    _set_initial_pose(model, data, q_stand, z0)
    for _ in range(280):
      _apply_pd(model, data, qadrs, vadrs, _balance_adjust(data, q_stand), kp_base, kd_base)
      mujoco.mj_step(model, data)

    stand_z = float(data.qpos[2])
    dt = model.opt.timestep
    sim_steps = 1400
    t_crouch_start = 0.22
    t_crouch_dur = cfg.get("t_crouch", 0.30)
    t_launch_start = t_crouch_start + t_crouch_dur
    t_launch_dur = cfg.get("t_launch", 0.16)
    kp_launch = cfg.get("kp_launch", 2.8)
    open_deg = cfg.get("open_deg", 235.0)
    launch_pitch_assist = cfg.get("launch_pitch_assist", 120.0)
    launch_lift_assist = cfg.get("launch_lift_assist", 0.0)
    push_dur = cfg.get("push_dur", 0.0)

    state = "STAND"
    cum_pitch = 0.0
    cum_roll = 0.0
    prev_q = data.qpos[3:7].copy()
    takeoff_t: float | None = None
    land_t: float | None = None

    rec = MuJoCoTrajectoryRecorder(
      model, data, _root_body_name(model), target_fps=50.0,
      floor_geom_names=("floor", "studio_floor", "ground"),
    )
    en0, zh0 = _phase_labels_for_state(state, flip_type)
    rec.record_frame(en0, zh0, force=True)

    for k in range(sim_steps):
      t = k * dt
      q_curr = data.qpos[3:7].copy()
      dr, dp, _ = _body_incremental_angles(prev_q, q_curr)
      cum_roll += dr
      cum_pitch += dp
      prev_q = q_curr
      pitch_deg = math.degrees(cum_pitch)
      z = float(data.qpos[2])
      vz = float(data.qvel[2])

      any_floor = any(
        int(data.contact[ci].geom1) in floor_gids or int(data.contact[ci].geom2) in floor_gids
        for ci in range(data.ncon)
      )

      if state == "STAND" and t >= t_crouch_start:
        state = "CROUCH"
      elif state == "CROUCH" and t >= t_launch_start:
        state = "LAUNCH"
      elif state == "LAUNCH" and (
        (not any_floor and t >= t_launch_start + 0.05) or t >= t_launch_start + t_launch_dur
      ):
        state = "TUCK"
        takeoff_t = t
      elif state == "TUCK":
        opened = False
        if flip_type == "tuck":
          opened = takeoff_t is not None and (t - takeoff_t) > 0.55
        elif flip_type == "backflip" and pitch_deg <= -abs(open_deg):
          opened = True
        elif flip_type == "frontflip" and pitch_deg >= abs(open_deg):
          opened = True
        elif takeoff_t is not None and (t - takeoff_t) > 0.72:
          opened = True
        if opened:
          state = "EXTEND"
      elif state == "EXTEND" and any_floor and vz < 0.25:
        state = "ABSORB"
        land_t = t

      data.qfrc_applied[:] = 0.0

      if state == "STAND":
        _apply_pd(model, data, qadrs, vadrs, _balance_adjust(data, q_stand), kp_base, kd_base)
      elif state == "CROUCH":
        u = _smoothstep((t - t_crouch_start) / t_crouch_dur)
        q_d = (1.0 - u) * q_stand + u * q_crouch
        _apply_pd(model, data, qadrs, vadrs, _balance_adjust(data, q_d), kp_base, kd_base)
      elif state == "LAUNCH":
        el_l = t - t_launch_start
        kp_l = kp_base * (1.0 + (kp_launch - 1.0) * launch_boost_mask)
        kd_l = kd_base * (1.0 - 0.45 * launch_boost_mask)
        _apply_pd(model, data, qadrs, vadrs, q_launch, kp_l, kd_l)
        if push_dur > 0.0:
          if el_l < push_dur and z < stand_z + 0.10:
            sgn = -1.0 if flip_type == "backflip" else 1.0
            data.qfrc_applied[4] = sgn * launch_pitch_assist * m_scale
            if launch_lift_assist > 0.0:
              data.qfrc_applied[2] = launch_lift_assist * m_scale
        elif any_floor:
          sgn = -1.0 if flip_type == "backflip" else 1.0
          data.qfrc_applied[4] = sgn * launch_pitch_assist * m_scale
          if el_l >= 0.012 and launch_lift_assist > 0.0:
            data.qfrc_applied[2] = launch_lift_assist * m_scale
      elif state == "TUCK":
        kp_t = kp_base * (1.0 + 0.35 * launch_boost_mask)
        _apply_pd(model, data, qadrs, vadrs, q_tuck, kp_t, kd_base * 0.9)
      elif state == "EXTEND":
        kp_e = kp_base * (1.0 + 0.15 * launch_boost_mask)
        _apply_pd(model, data, qadrs, vadrs, q_land, kp_e, kd_base * 1.2)
      else:
        el = 0.0 if land_t is None else (t - land_t)
        if el < 0.28:
          q_d = q_absorb
          kdm = 2.2
        elif el < 0.75:
          u = _smoothstep((el - 0.28) / 0.47)
          q_d = (1.0 - u) * q_absorb + u * q_stand
          kdm = 1.6
        else:
          q_d = q_stand
          kdm = 1.2
        _apply_pd(model, data, qadrs, vadrs, _balance_adjust(data, q_d, is_absorb=True), kp_base, kd_base * kdm)

      mujoco.mj_step(model, data)
      if (k + 1) % 10 == 0:
        en, zh = _phase_labels_for_state(state, flip_type)
        rec.record_frame(en, zh, force=True)

    data.qfrc_applied[:] = 0.0
    _smooth_pf_flip_recording(rec, model, data, global_filter=False)
    mujoco.mj_forward(model, data)
    end_r, end_p, _ = quat_wxyz_to_euler_xyz(data.qpos[3:7])
    is_tuck = flip_type == "tuck"
    meta_obj = MotionMetadata(
      id=motion_id,
      title=title, title_zh=title_zh,
      summary=summary, summary_zh=summary_zh,
      category="jump" if is_tuck else "flip",
      category_zh="跳跃" if is_tuck else "空翻特技",
      source="MuJoCo Physics",
      tags=tags,
      difficulty="medium" if is_tuck else "acrobatic",
      composer={"start": "stand", "motion": "jump" if is_tuck else "flip", "variant": variant_id, "end": "stand"},
    )
    entry = rec.save(
      motion_dir / f"{motion_id}.npz",
      meta_obj,
      extra_stats={
        "cum_pitch_deg": round(math.degrees(cum_pitch), 1),
        "end_pitch_deg": round(math.degrees(end_p), 1),
        "end_roll_deg": round(math.degrees(end_r), 1),
      },
    )
    print(
      f"    [{'jump' if flip_type == 'tuck' else 'flip'} OK] {motion_id}: p={math.degrees(cum_pitch):+.1f}° "
      f"max_z={entry['max_root_z']:.2f}m flight={entry['flight_time_s']:.2f}s"
    )
    entries.append(entry)

  return entries
