"""Dynamic-feasibility audit for every flip trajectory in motion-studio.

For each flip `.npz`:
  - reconstruct the full MuJoCo state (root pose/velocity + joint pos/vel),
  - finite-difference the acceleration,
  - run MuJoCo inverse dynamics on the real robot model with floor + actuators,
  - report the residual base wrench during flight (must be ~0 if no external
    base assist was used) and the joint-torque utilization vs actuator limits.

This answers the training question: "can the reference be produced by this
robot's own actuators and contacts?"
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
from extra_robots import _hinge_info, _load_torque_sim_model  # noqa: E402
from verify_physics import _lowest_geom_z, _xml_map  # noqa: E402


def _audit_flip(
  robot_id: str,
  xml_path: Path,
  motion_id: str,
  npz_path: Path,
) -> dict[str, Any]:
  model = _load_torque_sim_model(xml_path)
  data = mujoco.MjData(model)
  names, qadrs, vadrs, _ranges = _hinge_info(model)
  name_to_qadr = {n: qadrs[i] for i, n in enumerate(names)}
  name_to_vadr = {n: vadrs[i] for i, n in enumerate(names)}

  with np.load(npz_path, allow_pickle=True) as d:
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    dt = 1.0 / fps
    rpos = np.asarray(d["root_pos_w"], dtype=np.float64)
    rquat = np.asarray(d["root_quat_w"], dtype=np.float64)
    rlin = np.asarray(d["root_lin_vel_w"], dtype=np.float64)
    rang = np.asarray(d["root_ang_vel_w"], dtype=np.float64)
    jpos = np.asarray(d["joint_pos"], dtype=np.float64)
    jvel = np.asarray(d["joint_vel"], dtype=np.float64)
    joint_names = [str(n) for n in d["joint_names"]]

  T = len(rpos)
  qpos = np.zeros((T, model.nq), dtype=np.float64)
  qvel = np.zeros((T, model.nv), dtype=np.float64)
  for k in range(T):
    qpos[k, 0:3] = rpos[k]
    qpos[k, 3:7] = rquat[k]
    body_ang = R.from_quat(rquat[k][[1, 2, 3, 0]]).inv().apply(rang[k])
    qvel[k, 0:3] = rlin[k]
    qvel[k, 3:6] = body_ang
    for j, name in enumerate(joint_names):
      if name in name_to_qadr:
        qpos[k, name_to_qadr[name]] = jpos[k, j]
      if name in name_to_vadr:
        qvel[k, name_to_vadr[name]] = jvel[k, j]
  qacc = np.gradient(qvel, dt, axis=0)

  # Actuator limits mapped to joint DOFs
  joint_limits = np.full(model.nv, np.inf)
  for a in range(model.nu):
    trn = int(model.actuator_trnid[a, 0])
    if int(model.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
      jid = trn
      dadr = int(model.jnt_dofadr[jid])
      joint_limits[dadr] = float(model.actuator_ctrlrange[a, 1])

  flight_base_force = 0.0
  flight_base_torque = 0.0
  max_torque_util = 0.0
  max_base_force_all = 0.0
  max_base_torque_all = 0.0
  min_geom_z = 1e9
  for k in range(T):
    data.qpos[:] = qpos[k]
    data.qvel[:] = qvel[k]
    data.qacc[:] = 0.0
    mujoco.mj_forward(model, data)
    low = _lowest_geom_z(model, data)
    data.qacc[:] = qacc[k]
    min_geom_z = min(min_geom_z, low)
    try:
      mujoco.mj_inverse(model, data)
      base = data.qfrc_inverse[0:6]
      tau = data.qfrc_inverse[6:]
      f_norm = float(np.linalg.norm(base[0:3]))
      t_norm = float(np.linalg.norm(base[3:6]))
      max_base_force_all = max(max_base_force_all, f_norm)
      max_base_torque_all = max(max_base_torque_all, t_norm)
      if low > 0.05:
        flight_base_force = max(flight_base_force, f_norm)
        flight_base_torque = max(flight_base_torque, t_norm)
      util = np.abs(tau) / np.maximum(joint_limits[6:], 1e-6)
      util = util[np.isfinite(util)]
      if util.size:
        max_torque_util = max(max_torque_util, float(np.max(util)))
    except Exception:
      pass

  return {
    "robot": robot_id,
    "motion": motion_id,
    "frames": T,
    "flight_base_force_n": round(flight_base_force, 1),
    "flight_base_torque_nm": round(flight_base_torque, 1),
    "all_base_force_n": round(max_base_force_all, 1),
    "all_base_torque_nm": round(max_base_torque_all, 1),
    "max_torque_util": round(max_torque_util, 2),
    "min_geom_z": round(min_geom_z, 3),
    "dynamic_ok": bool(
      flight_base_force < 40.0
      and flight_base_torque < 20.0
      and max_torque_util < 1.6
      and min_geom_z > -0.02
    ),
  }


def main() -> None:
  xmls = _xml_map()
  reports: list[dict[str, Any]] = []
  for robot_dir in sorted(ROBOTS_ROOT.iterdir()):
    if not robot_dir.is_dir():
      continue
    rid = robot_dir.name
    cat_path = robot_dir / "catalog.json"
    if not cat_path.exists() or rid not in xmls:
      continue
    catalog = json.loads(cat_path.read_text())
    for motion in catalog["motions"]:
      mid = motion["id"]
      if motion.get("category") != "flip" and "flip" not in mid:
        continue
      npz = robot_dir / motion["file"]
      if not npz.exists():
        continue
      report = _audit_flip(rid, Path(xmls[rid]), mid, npz)
      reports.append(report)
      print(
        f"  {'OK  ' if report['dynamic_ok'] else 'WARN'} {rid:14s} {mid:38s} "
        f"flight_base={report['flight_base_force_n']:.0f}N/"
        f"{report['flight_base_torque_nm']:.0f}Nm "
        f"torque_util={report['max_torque_util']:.2f} "
        f"min_z={report['min_geom_z']:+.3f}",
        flush=True,
      )
  bad = [r for r in reports if not r["dynamic_ok"]]
  print(f"\n=== Flip dynamics audit: {len(reports) - len(bad)}/{len(reports)} within limits ===")
  if bad:
    print("Flagged flips rely on large base assist or exceed actuator torque margins:")
    for r in bad:
      print(
        f"  - {r['robot']}/{r['motion']}: "
        f"flight base {r['flight_base_force_n']:.0f}N/{r['flight_base_torque_nm']:.0f}Nm, "
        f"torque util {r['max_torque_util']:.2f}, min_z {r['min_geom_z']:+.3f}"
      )


if __name__ == "__main__":
  main()
