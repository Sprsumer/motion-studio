"""Ingest an open-source MuJoCo MJCF robot model into Web-ready assets.

Extracts the exact kinematic tree from a compiled ``mujoco.MjModel``, exports
every visual mesh in MuJoCo's internal frame as a compact binary GLB file, and
renders a crisp transparent 320x320 studio product thumbnail (``thumb.png``)
in the robot's natural standing pose.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
import trimesh


@dataclass
class RobotMeta:
  id: str
  name: str
  name_zh: str
  manufacturer: str
  category: str  # "wheelfoot" | "pointfoot" | "solefoot" | "dualarm" | "quadruped" | "wheelquad" | "humanoid"
  category_zh: str
  source_repo: str
  license: str
  description: str
  description_zh: str
  xml_path: str
  default_camera: dict[str, list[float]]
  default_pd: dict[str, Any]
  composer_enabled: bool = True
  root_body_override: str | None = None
  color_overrides: dict[str, list[float]] | None = None
  thumb_azimuth: float = 142.0
  thumb_elevation: float = -16.0


def _export_mesh_glb(
  model: mujoco.MjModel, mesh_id: int, out_path: Path
) -> dict[str, Any]:
  """Export a single mesh from compiled MjModel buffers to binary GLB."""
  v_start = int(model.mesh_vertadr[mesh_id])
  v_num = int(model.mesh_vertnum[mesh_id])
  f_start = int(model.mesh_faceadr[mesh_id])
  f_num = int(model.mesh_facenum[mesh_id])

  verts = np.array(model.mesh_vert[v_start : v_start + v_num], dtype=np.float32)
  faces = np.array(model.mesh_face[f_start : f_start + f_num], dtype=np.int32)

  mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  glb_bytes = mesh.export(file_type="glb")
  out_path.write_bytes(glb_bytes)
  return {
    "file": out_path.name,
    "vertices": int(len(verts)),
    "faces": int(len(faces)),
    "bytes": int(len(glb_bytes)),
  }


def _resolve_geom_rgba(
  model: mujoco.MjModel,
  geom_id: int,
  body_name: str,
  geom_name: str,
  color_overrides: dict[str, list[float]] | None,
) -> list[float]:
  if color_overrides:
    for pattern, rgba in color_overrides.items():
      if pattern in geom_name or pattern in body_name:
        return [float(c) for c in rgba]
  mat_id = int(model.geom_matid[geom_id])
  if mat_id >= 0:
    rgba = model.mat_rgba[mat_id]
  else:
    rgba = model.geom_rgba[geom_id]
  out = [float(c) for c in rgba]
  if out[3] < 0.05:
    out[3] = 1.0
  return out


def select_visual_geom_ids(model: mujoco.MjModel, subtree_bodies: set[int]) -> set[int]:
  """Select visual geoms per body with clean fallback for contact-only visual wheels."""
  selected: set[int] = set()
  for b in subtree_bodies:
    g_adr = int(model.body_geomadr[b])
    g_num = int(model.body_geomnum[b])
    if g_num <= 0:
      continue
    primary: list[int] = []
    for g in range(g_adr, g_adr + g_num):
      if int(model.geom_group[g]) == 3:
        continue
      if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
        primary.append(g)
    if primary:
      selected.update(primary)
      continue
    # Fallback (e.g. Unitree Go2W / B2W wheel_link where visual tire mesh has contype=1)
    fallback = [
      g
      for g in range(g_adr, g_adr + g_num)
      if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
      and int(model.geom_group[g]) != 3
    ]
    if fallback:
      selected.update(fallback)
    else:
      # Last resort: non-group-3 primitive geoms
      prim_fb = [g for g in range(g_adr, g_adr + g_num) if int(model.geom_group[g]) != 3]
      selected.update(prim_fb)
  return selected


def render_robot_thumbnail(
  model: mujoco.MjModel,
  root_pos: list[float] | np.ndarray,
  root_quat: list[float] | np.ndarray,
  joint_pos: list[float] | np.ndarray,
  out_png: Path,
  azimuth: float = 142.0,
  elevation: float = -16.0,
  color_overrides: dict[str, list[float]] | None = None,
) -> None:
  """Render a crisp transparent 320x320 RGBA studio thumbnail at the given pose."""
  # Work on a shallow copy of visual colors/visibility so we never mutate caller state
  orig_rgba = model.geom_rgba.copy()
  orig_matid = model.geom_matid.copy()
  orig_headlight = (
    model.vis.headlight.ambient.copy(),
    model.vis.headlight.diffuse.copy(),
    model.vis.headlight.specular.copy(),
  )

  try:
    root_body_id = 1
    for j in range(model.njnt):
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        root_body_id = int(model.jnt_bodyid[j])
        break

    subtree_bodies: set[int] = {root_body_id}
    for b in range(1, model.nbody):
      if int(model.body_parentid[b]) in subtree_bodies:
        subtree_bodies.add(b)
    vis_ids = select_visual_geom_ids(model, subtree_bodies)

    # Hide floor and non-visual collision geoms; ensure crisp bright studio colors
    for g in range(model.ngeom):
      if g not in vis_ids:
        model.geom_rgba[g, 3] = 0.0
      else:
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        rgba = _resolve_geom_rgba(model, g, bname, gname, color_overrides)
        # Balance extreme albedo values so shading & mechanical contours stay crisp on both light & dark cards
        if rgba[0] < 0.16 and rgba[1] < 0.16 and rgba[2] < 0.16:
          rgba = [0.22, 0.24, 0.28, 1.0]
        elif rgba[0] > 0.85 and rgba[1] > 0.85 and rgba[2] > 0.85:
          rgba = [0.80, 0.82, 0.86, 1.0]
        model.geom_matid[g] = -1
        model.geom_rgba[g] = np.array(rgba, dtype=np.float32)

    # Balanced studio headlight with rich 3D shading (no blown-out highlights)
    model.vis.headlight.ambient[:] = [0.24, 0.25, 0.28]
    model.vis.headlight.diffuse[:] = [0.68, 0.70, 0.74]
    model.vis.headlight.specular[:] = [0.22, 0.24, 0.28]

    data = mujoco.MjData(model)
    free_qadr = None
    hinge_qadrs: list[int] = []
    for j in range(model.njnt):
      if int(model.jnt_bodyid[j]) not in subtree_bodies:
        continue
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and free_qadr is None:
        free_qadr = int(model.jnt_qposadr[j])
      elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
        hinge_qadrs.append(int(model.jnt_qposadr[j]))

    if free_qadr is not None:
      data.qpos[free_qadr : free_qadr + 3] = np.asarray(root_pos, dtype=np.float64)
      data.qpos[free_qadr + 3 : free_qadr + 7] = np.asarray(root_quat, dtype=np.float64)
    for idx, qadr in enumerate(hinge_qadrs):
      if idx < len(joint_pos):
        data.qpos[qadr] = float(joint_pos[idx])
    mujoco.mj_forward(model, data)

    # Compute visual bounding box across all visible geoms in world coordinates
    pts: list[np.ndarray] = []
    for g in vis_ids:
      pos = data.geom_xpos[g]
      r = float(model.geom_rbound[g])
      if r <= 0.0:
        r = 0.05
      pts.append(pos - r)
      pts.append(pos + r)
    if pts:
      arr = np.vstack(pts)
      lo = arr.min(axis=0)
      hi = arr.max(axis=0)
      center = 0.5 * (lo + hi)
      span = float(np.linalg.norm(hi - lo))
    else:
      center = data.xpos[root_body_id].copy()
      span = 1.0

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = max(0.45, span * 1.38)
    cam.azimuth = azimuth
    cam.elevation = elevation

    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    opt.geomgroup[3] = 0

    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 640)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 640)

    renderer = mujoco.Renderer(model, height=640, width=640)
    try:
      renderer.update_scene(data, camera=cam, scene_option=opt)
      rgb = renderer.render()

      renderer.enable_segmentation_rendering()
      renderer.update_scene(data, camera=cam, scene_option=opt)
      seg = renderer.render()
      renderer.disable_segmentation_rendering()
    finally:
      renderer.close()

    # Build clean alpha mask from segmentation IDs belonging to visual geoms
    geom_ids_img = seg[:, :, 0]
    mask = np.isin(geom_ids_img, list(vis_ids))
    rgba_img = np.zeros((640, 640, 4), dtype=np.uint8)
    rgba_img[:, :, :3] = rgb
    rgba_img[:, :, 3] = np.where(mask, 255, 0).astype(np.uint8)

    # Tight-crop around robot pixels and center into a padded square
    ys, xs = np.where(mask)
    if len(xs) > 20:
      x0, x1 = int(xs.min()), int(xs.max()) + 1
      y0, y1 = int(ys.min()), int(ys.max()) + 1
      crop = rgba_img[y0:y1, x0:x1]
      cw, ch = x1 - x0, y1 - y0
      side = int(max(cw, ch) * 1.16)
      canvas = np.zeros((side, side, 4), dtype=np.uint8)
      ox = (side - cw) // 2
      oy = (side - ch) // 2
      canvas[oy : oy + ch, ox : ox + cw] = crop
      pil_img = Image.fromarray(canvas, mode="RGBA").resize((320, 320), Image.Resampling.LANCZOS)
    else:
      pil_img = Image.fromarray(rgba_img, mode="RGBA").resize((320, 320), Image.Resampling.LANCZOS)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(str(out_png), optimize=True)
  finally:
    model.geom_rgba[:] = orig_rgba
    model.geom_matid[:] = orig_matid
    model.vis.headlight.ambient[:] = orig_headlight[0]
    model.vis.headlight.diffuse[:] = orig_headlight[1]
    model.vis.headlight.specular[:] = orig_headlight[2]


def update_robot_default_pose(
  robot_dir: Path,
  model: mujoco.MjModel,
  root_pos: list[float] | np.ndarray,
  root_quat: list[float] | np.ndarray,
  joint_pos: list[float] | np.ndarray,
  azimuth: float = 142.0,
  elevation: float = -16.0,
  color_overrides: dict[str, list[float]] | None = None,
) -> None:
  """Update robot.json default pose to the verified settled stance and render thumb.png."""
  json_path = robot_dir / "robot.json"
  manifest = json.loads(json_path.read_text())
  manifest["default_root_pos"] = [round(float(x), 5) for x in root_pos]
  manifest["default_root_quat"] = [round(float(x), 5) for x in root_quat]
  manifest["default_joint_pos"] = [round(float(x), 5) for x in joint_pos]
  manifest["thumbnail"] = "thumb.png"
  json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

  render_robot_thumbnail(
    model=model,
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joint_pos,
    out_png=robot_dir / "thumb.png",
    azimuth=azimuth,
    elevation=elevation,
    color_overrides=color_overrides,
  )


def ingest_robot(meta: RobotMeta, output_root: Path) -> dict[str, Any]:
  """Parse MJCF and write ``robot.json`` + GLB meshes under ``output_root/<id>/``."""
  xml_path = Path(meta.xml_path).resolve()
  if not xml_path.exists():
    raise FileNotFoundError(f"Robot XML not found: {xml_path}")

  model = mujoco.MjModel.from_xml_path(str(xml_path))
  robot_dir = output_root / meta.id
  mesh_dir = robot_dir / "meshes"
  mesh_dir.mkdir(parents=True, exist_ok=True)

  root_body_id = 1
  if meta.root_body_override:
    root_body_id = mujoco.mj_name2id(
      model, mujoco.mjtObj.mjOBJ_BODY, meta.root_body_override
    )
  else:
    for j in range(model.njnt):
      if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        root_body_id = int(model.jnt_bodyid[j])
        break

  subtree_bodies: set[int] = {root_body_id}
  for b in range(1, model.nbody):
    parent = int(model.body_parentid[b])
    if parent in subtree_bodies:
      subtree_bodies.add(b)
  ordered_bodies = sorted(subtree_bodies)

  vis_geom_ids = select_visual_geom_ids(model, subtree_bodies)

  exported_meshes: dict[int, dict[str, Any]] = {}
  total_mesh_bytes = 0
  for g in sorted(vis_geom_ids):
    if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH):
      mid = int(model.geom_dataid[g])
      if mid >= 0 and mid not in exported_meshes:
        mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh_{mid}"
        safe_name = mname.replace("/", "_").replace(" ", "_")
        info = _export_mesh_glb(model, mid, mesh_dir / f"{safe_name}.glb")
        exported_meshes[mid] = info
        total_mesh_bytes += info["bytes"]

  joints_out: list[dict[str, Any]] = []
  joint_id_to_col: dict[int, int] = {}
  for j in range(model.njnt):
    b = int(model.jnt_bodyid[j])
    if b not in subtree_bodies:
      continue
    if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
      continue
    col = len(joints_out)
    joint_id_to_col[j] = col
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
    qadr = int(model.jnt_qposadr[j])
    limited = bool(model.jnt_limited[j])
    jrange = (
      [float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])]
      if limited
      else [-3.14159, 3.14159]
    )
    joints_out.append({
      "index": col,
      "name": jname,
      "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}",
      "pos": [float(x) for x in model.jnt_pos[j]],
      "axis": [float(x) for x in model.jnt_axis[j]],
      "qpos0": float(model.qpos0[qadr]),
      "limited": limited,
      "range": jrange,
    })

  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  default_root_pos = [float(x) for x in data.xpos[root_body_id]]
  default_root_quat = [float(x) for x in data.xquat[root_body_id]]
  default_joint_pos = [j["qpos0"] for j in joints_out]

  bodies_out: list[dict[str, Any]] = []
  geom_type_names = {
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
  }

  for b in ordered_bodies:
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
    parent_id = int(model.body_parentid[b])
    parent_name = (
      None
      if b == root_body_id or parent_id == 0
      else (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id) or f"body_{parent_id}")
    )

    body_joints: list[dict[str, Any]] = []
    j_adr = int(model.body_jntadr[b])
    j_num = int(model.body_jntnum[b])
    for j in range(j_adr, j_adr + j_num):
      if j in joint_id_to_col:
        body_joints.append({
          "col": joint_id_to_col[j],
          "name": joints_out[joint_id_to_col[j]]["name"],
          "pos": [float(x) for x in model.jnt_pos[j]],
          "axis": [float(x) for x in model.jnt_axis[j]],
          "qpos0": joints_out[joint_id_to_col[j]]["qpos0"],
        })

    geoms_out: list[dict[str, Any]] = []
    g_adr = int(model.body_geomadr[b])
    g_num = int(model.body_geomnum[b])
    for g in range(g_adr, g_adr + g_num):
      if g not in vis_geom_ids:
        continue
      gtype_int = int(model.geom_type[g])
      gtype = geom_type_names.get(gtype_int)
      if gtype is None:
        continue
      gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
      rgba = _resolve_geom_rgba(model, g, bname, gname, meta.color_overrides)
      entry: dict[str, Any] = {
        "name": gname,
        "type": gtype,
        "pos": [float(x) for x in model.geom_pos[g]],
        "quat": [float(x) for x in model.geom_quat[g]],
        "size": [float(x) for x in model.geom_size[g]],
        "rgba": rgba,
      }
      if gtype == "mesh":
        mid = int(model.geom_dataid[g])
        if mid not in exported_meshes:
          continue
        entry["mesh"] = f"meshes/{exported_meshes[mid]['file']}"
      geoms_out.append(entry)

    bodies_out.append({
      "name": bname,
      "parent": parent_name,
      "pos": [float(x) for x in model.body_pos[b]],
      "quat": [float(x) for x in model.body_quat[b]],
      "mass": float(model.body_mass[b]),
      "joints": body_joints,
      "geoms": geoms_out,
    })

  total_mass = float(sum(model.body_mass[b] for b in ordered_bodies))
  robot_manifest = {
    "id": meta.id,
    "name": meta.name,
    "name_zh": meta.name_zh,
    "manufacturer": meta.manufacturer,
    "category": meta.category,
    "category_zh": meta.category_zh,
    "source_repo": meta.source_repo,
    "license": meta.license,
    "description": meta.description,
    "description_zh": meta.description_zh,
    "dof": len(joints_out),
    "mass_kg": round(total_mass, 2),
    "root_body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root_body_id),
    "default_root_pos": default_root_pos,
    "default_root_quat": default_root_quat,
    "default_joint_pos": default_joint_pos,
    "thumbnail": "thumb.png",
    "default_camera": meta.default_camera,
    "default_pd": meta.default_pd,
    "composer_enabled": meta.composer_enabled,
    "joint_names": [j["name"] for j in joints_out],
    "joints": joints_out,
    "bodies": bodies_out,
    "mesh_total_kb": round(total_mesh_bytes / 1024.0, 1),
  }

  out_json = robot_dir / "robot.json"
  out_json.write_text(json.dumps(robot_manifest, indent=2, ensure_ascii=False))
  print(
    f"[ingest] {meta.id}: {len(bodies_out)} bodies, {len(joints_out)} DoF, "
    f"{len(exported_meshes)} GLB meshes ({total_mesh_bytes / 1024:.1f} KB) -> {out_json}"
  )
  return robot_manifest
