"""Figure-skating-inspired trajectories for the TRON 1 WF.

The motions reuse the contact-aligned stance machinery in stance_motions.py:
single-wheel spins pivot about the tread and two-wheel glides stay on both
wheels. They are kinematic references, not actuator rollouts. Airborne yaw
jumps are intentionally excluded because WF has no yaw actuator in flight.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from stance_motions import FPS, _Clip, _POSE_LABELS, _SUPPORT, _WfModel

FIGURES_SOURCE = "MuJoCo FK figure skating"
FIGURES_SCHEMA_ENTRY = {
  "id": "figures",
  "label": "Figure skating",
  "label_zh": "花滑动作",
  "variants": [
    {"id": "camel_left", "label": "Camel spin · left", "label_zh": "燕式旋转·左腿"},
    {"id": "camel_right", "label": "Camel spin · right", "label_zh": "燕式旋转·右腿"},
    {"id": "sit_left", "label": "Sit spin · left", "label_zh": "蹲踞旋转·左腿"},
    {"id": "sit_right", "label": "Sit spin · right", "label_zh": "蹲踞旋转·右腿"},
    {"id": "layback_left", "label": "Layback spin · left", "label_zh": "后仰旋转·左腿"},
    {"id": "layback_right", "label": "Layback spin · right", "label_zh": "后仰旋转·右腿"},
    {"id": "foot_change", "label": "Foot-change spin", "label_zh": "换足旋转"},
    {"id": "combo_spin", "label": "Combination spin", "label_zh": "联合旋转"},
    {"id": "camel_entry", "label": "Camel spin entry", "label_zh": "燕式旋转入场"},
    {"id": "three_turn", "label": "Three-turn", "label_zh": "3 字转"},
    {"id": "bracket", "label": "Bracket turn", "label_zh": "括弧步"},
    {"id": "twizzle", "label": "Twizzle", "label_zh": "捻转步"},
    {"id": "mohawk", "label": "Mohawk", "label_zh": "莫霍克步"},
    {"id": "loop", "label": "Loop figure", "label_zh": "圆形弧线"},
    {"id": "figure_eight", "label": "Figure eight", "label_zh": "8 字滑行"},
    {"id": "spread_eagle", "label": "Spread eagle", "label_zh": "横一字"},
    {"id": "ina_bauer", "label": "Ina Bauer", "label_zh": "伊娜·鲍尔"},
    {"id": "lunge", "label": "Lunge", "label_zh": "弓箭步"},
    {"id": "shoot_the_duck_left", "label": "Shoot-the-duck · left", "label_zh": "蹲踞滑行·左腿"},
    {"id": "shoot_the_duck_right", "label": "Shoot-the-duck · right", "label_zh": "蹲踞滑行·右腿"},
  ],
}

_CATEGORY = ("figures", "花滑动作")
_SPIN_LABELS = {
  "camel_left": ("Camel spin", "燕式旋转"),
  "camel_right": ("Camel spin", "燕式旋转"),
  "sit_left": ("Sit spin", "蹲踞旋转"),
  "sit_right": ("Sit spin", "蹲踞旋转"),
  "layback_left": ("Layback spin", "后仰旋转"),
  "layback_right": ("Layback spin", "后仰旋转"),
}


def _spin_at(
  clip: _Clip, mid: str, end: str, seconds: float, turn: float, support: int,
  label: tuple[str, str],
) -> None:
  clip.segment(mid, 0.65, ("Prepare spin", "进入旋转"), support=support)
  clip.segment(mid, seconds, label, support=support, turn=turn)
  clip.segment(end, 0.65, ("Recover", "收势"), support=support)


def _glide_at(
  clip: _Clip, mid: str, end: str, seconds: float, travel: float,
  support: int | None, label: tuple[str, str],
) -> None:
  clip.segment(mid, 0.6, ("Set the edge", "进入滑行"), support=support)
  clip.segment(mid, seconds, label, support=support, travel=travel)
  clip.segment(end, 0.6, ("Recover", "收势"), support=support)


def _spin_entry(
  wf: _WfModel, motion_dir: Path, robot_id: str, side: str, mid: str,
  variant: str, title: tuple[str, str], action: tuple[str, str], seconds: float,
) -> dict[str, Any]:
  pose = f"stand_{side}"
  support = _SUPPORT[pose]
  clip = _Clip(wf, pose)
  clip.hold()
  _spin_at(clip, mid, pose, seconds, 4.0 * math.pi, support, _SPIN_LABELS[mid])
  clip.hold()
  return clip.export(
    motion_dir, f"{robot_id}_fig_{variant}", title, action, "figures", variant,
    _CATEGORY, tags=["figure-skating", "spin", side], difficulty="hard",
    source=FIGURES_SOURCE,
  )


def _append_path_frame(
  clip: _Clip, pose: str, yaw: float, xy: tuple[float, float],
) -> None:
  quat, z, contacts = clip.wf.frame(clip.wf.poses[pose], yaw)
  clip.contacts = contacts
  clip.positions.append(np.array([xy[0], xy[1], z]))
  clip.quats.append(quat)
  clip.joints.append(clip.wf.poses[pose].joints.copy())


def _build_loop(
  wf: _WfModel, motion_dir: Path, robot_id: str, side: str,
) -> dict[str, Any]:
  pose = f"stand_{side}"
  direction = 1 if side == "left" else -1
  clip = _Clip(wf, pose)
  clip.hold()
  first = len(clip.positions)
  frames = 120
  radius = 1.2
  for k in range(1, frames + 1):
    theta = direction * 2.0 * math.pi * k / frames
    xy = (radius * math.sin(theta), direction * radius * (1.0 - math.cos(theta)))
    _append_path_frame(clip, pose, theta, xy)
  clip.pose = pose
  clip.yaw = direction * 2.0 * math.pi
  clip.phases.append({
    "start_frame": first, "end_frame": len(clip.positions) - 1,
    "label": "Loop figure", "label_zh": "圆形弧线",
  })
  clip.hold()
  return clip.export(
    motion_dir, f"{robot_id}_fig_loop_{side}",
    (f"Loop figure · {side}", f"圆形弧线·{'左' if side == 'left' else '右'}腿"),
    ("Carve a full circle", "单轮画圆一周"), "figures", "loop", _CATEGORY,
    tags=["figure-skating", "loop", side], difficulty="medium", source=FIGURES_SOURCE,
  )


def _build_figure_eight(wf: _WfModel, motion_dir: Path, robot_id: str) -> dict[str, Any]:
  clip = _Clip(wf, "stand")
  clip.hold()
  first = len(clip.positions)
  frames = 160
  for k in range(1, frames + 1):
    u = k / frames
    xy = (1.3 * math.sin(2.0 * math.pi * u), 0.8 * math.sin(4.0 * math.pi * u))
    _append_path_frame(clip, "stand", 2.0 * math.pi * u, xy)
  clip.pose = "stand"
  clip.yaw = 2.0 * math.pi
  clip.phases.append({
    "start_frame": first, "end_frame": len(clip.positions) - 1,
    "label": "Figure eight", "label_zh": "8 字滑行",
  })
  clip.hold()
  return clip.export(
    motion_dir, f"{robot_id}_fig_figure_eight",
    ("Figure eight", "8 字滑行"), ("Trace two crossing arcs", "连续两个反向圆弧"),
    "figures", "figure_eight", _CATEGORY, tags=["figure-skating", "figure-eight"],
    difficulty="medium", source=FIGURES_SOURCE,
  )


def build_wf_figure_motions(robot_id: str, xml_path: Path, motion_dir: Path) -> list[dict[str, Any]]:
  wf = _WfModel(xml_path)
  motions: list[dict[str, Any]] = []

  for side in ("left", "right"):
    other = "right" if side == "left" else "left"
    for kind in ("camel", "sit", "layback"):
      mid = f"{kind}_{side}"
      label, zh = _SPIN_LABELS[mid]
      motions.append(_spin_entry(
        wf, motion_dir, robot_id, side, mid, f"{kind}_{side}",
        (f"{label} · {side}", f"{zh}·{'左' if side == 'left' else '右'}腿"),
        (f"720° {label.lower()}", f"{zh} 720°"), 3.0,
      ))

    # One-foot three-turn / bracket / twizzle.
    for variant, label, zh, turn in [
      ("three_turn", "Three-turn", "3 字转", math.pi),
      ("bracket", "Bracket turn", "括弧步", math.pi),
      ("twizzle", "Twizzle", "捻转步", 4.0 * math.pi),
    ]:
      pose = f"stand_{side}"
      clip = _Clip(wf, pose)
      clip.hold()
      clip.segment(pose, 2.4, (label, zh), support=_SUPPORT[pose], turn=turn)
      clip.hold()
      motions.append(clip.export(
        motion_dir, f"{robot_id}_fig_{variant}_{side}",
        (f"{label} · {side}", f"{zh}·{'左' if side == 'left' else '右'}腿"),
        (f"{label} on one wheel", f"单轮{zh}"), "figures", variant, _CATEGORY,
        tags=["figure-skating", variant, side], difficulty="medium", source=FIGURES_SOURCE,
      ))

    # Low single-leg glide: shoot-the-duck.
    clip = _Clip(wf, "crouch")
    clip.hold()
    _glide_at(clip, f"duck_{side}", "crouch", 2.6, 2.2, _SUPPORT[f"stand_{side}"],
              ("Shoot-the-duck", "蹲踞滑行"))
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_shoot_the_duck_{side}",
      (f"Shoot-the-duck · {side}", f"蹲踞滑行·{'左' if side == 'left' else '右'}腿"),
      ("Low one-wheel glide", "低姿单轮滑行"), "figures", f"shoot_the_duck_{side}", _CATEGORY,
      tags=["figure-skating", "shoot-the-duck", side], difficulty="hard",
      source=FIGURES_SOURCE,
    ))

  # Foot-change spin: left wheel 360° -> right wheel 360°.
  for start, end in (("left", "right"), ("right", "left")):
    clip = _Clip(wf, f"stand_{start}")
    clip.hold()
    clip.segment(f"stand_{start}", 2.0, ("First spin", "第一圈"), support=_SUPPORT[f"stand_{start}"], turn=2.0 * math.pi)
    clip.transfer(f"stand_{end}")
    clip.segment(f"stand_{end}", 2.0, ("Second spin", "第二圈"), support=_SUPPORT[f"stand_{end}"], turn=2.0 * math.pi)
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_foot_change_{start}_to_{end}",
      (f"Foot-change spin · {start} to {end}", f"换足旋转·{'左' if start == 'left' else '右'}换{'右' if end == 'right' else '左'}"),
      ("360° + 360° on alternating wheels", "左右轮各转 360°"), "figures", "foot_change",
      _CATEGORY, tags=["figure-skating", "foot-change", start, end],
      difficulty="hard", source=FIGURES_SOURCE,
    ))

  # Combination spin and flying camel, mirrored on both support legs.
  for side in ("left", "right"):
    support = _SUPPORT[f"stand_{side}"]
    zh_side = "左" if side == "left" else "右"
    clip = _Clip(wf, f"stand_{side}")
    clip.hold()
    clip.segment(f"stand_{side}", 1.8, ("Upright spin", "直立旋转"), support=support, turn=2.0 * math.pi)
    clip.segment(f"camel_{side}", 0.7, ("Camel position", "燕式姿态"), support=support)
    clip.segment(f"camel_{side}", 1.8, ("Camel spin", "燕式旋转"), support=support, turn=2.0 * math.pi)
    clip.segment(f"sit_{side}", 0.7, ("Sit position", "蹲踞姿态"), support=support)
    clip.segment(f"sit_{side}", 1.8, ("Sit spin", "蹲踞旋转"), support=support, turn=2.0 * math.pi)
    clip.segment(f"stand_{side}", 0.7, ("Rise", "起身"), support=support)
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_combo_spin_{side}",
      (f"Combination spin · {side}", f"联合旋转·{zh_side}腿"),
      ("Upright → camel → sit", "直立→燕式→蹲踞"), "figures", "combo_spin",
      _CATEGORY, tags=["figure-skating", "combination-spin", side],
      difficulty="hard", source=FIGURES_SOURCE,
    ))

    # Grounded camel-spin entry. A true airborne 180° jump is not
    # actuator-feasible on WF: the wheel motors have no yaw authority in flight.
    clip = _Clip(wf, "stand")
    clip.hold()
    clip.transfer(f"stand_{side}")
    _spin_at(clip, f"camel_{side}", f"stand_{side}", 2.0, 2.0 * math.pi, support, ("Camel spin", "燕式旋转"))
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_camel_entry_{side}",
      (f"Camel spin entry · {side}", f"燕式旋转入场·{zh_side}腿"),
      ("Grounded entry into a one-wheel camel spin", "由双腿站立进入单轮燕式旋转"),
      "figures", "camel_entry", _CATEGORY,
      tags=["figure-skating", "camel-entry", side], difficulty="medium", source=FIGURES_SOURCE,
    ))

  # Two-wheel glides: spread eagle, Ina Bauer, lunge.
  for variant, mid, start_pose, label, zh in [
    ("spread_eagle", "spread", "stand", "Spread eagle", "横一字"),
    ("ina_bauer", "ina", "stand", "Ina Bauer", "伊娜·鲍尔"),
    ("lunge", "lunge", "crouch", "Lunge", "弓箭步"),
  ]:
    clip = _Clip(wf, start_pose)
    clip.hold()
    _glide_at(clip, mid, start_pose, 2.8, 2.4, None, (label, zh))
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_{variant}", (label, zh),
      ("Two-wheel artistic glide", "双轮艺术滑行"), "figures", variant, _CATEGORY,
      tags=["figure-skating", variant], difficulty="medium", source=FIGURES_SOURCE,
    ))

  # Mohawk: change support foot while turning 180°.
  for start, end in (("left", "right"), ("right", "left")):
    clip = _Clip(wf, f"stand_{start}")
    clip.hold()
    clip.segment(f"stand_{end}", 1.6, ("Mohawk", "莫霍克步"), support=None, turn=math.pi)
    clip.hold()
    motions.append(clip.export(
      motion_dir, f"{robot_id}_fig_mohawk_{start}_to_{end}",
      (f"Mohawk · {start} to {end}", f"莫霍克步·{'左' if start == 'left' else '右'}换{'右' if end == 'right' else '左'}"),
      ("180° two-wheel foot change", "双轮 180° 换足"), "figures", "mohawk",
      _CATEGORY, tags=["figure-skating", "mohawk", start, end],
      difficulty="medium", source=FIGURES_SOURCE,
    ))

  # Circle figures.
  motions.append(_build_loop(wf, motion_dir, robot_id, "left"))
  motions.append(_build_loop(wf, motion_dir, robot_id, "right"))
  motions.append(_build_figure_eight(wf, motion_dir, robot_id))

  return motions
