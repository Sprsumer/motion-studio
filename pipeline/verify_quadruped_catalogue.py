"""Audit that the wheel-legged quadruped catalogues match the reference catalogue exactly.

Checks, for every wheel-quadruped robot:
  - 104 reference motions are present,
  - the 9 start/end pose-pair counts match the reference catalogue,
  - the 5 family counts (jump / pitch / roll / twist / none) match,
  - every reference row maps to exactly one catalog motion,
  - every .npz exists, is 50 Hz, and has finite arrays.

Run:
  python pipeline/verify_quadruped_catalogue.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parent
STUDIO_ROOT = PIPELINE_DIR.parent
ROBOTS_ROOT = STUDIO_ROOT / "web" / "public" / "data" / "robots"
REFERENCE_ROBOTS = ("unitree_go2w", "unitree_b2w")
REFERENCE_CATALOGUE = STUDIO_ROOT / "external_motions" / "quadruped_reference" / "catalogue.json"
ACTION_TO_FAMILY = {
  "jump": "jump",
  "pitch": "flip",
  "roll": "roll",
  "twist": "twist",
  "none": "transition",
}


def main() -> None:
  reference = json.loads(REFERENCE_CATALOGUE.read_text())
  reference_rows = reference["rows"]
  reference_pairs = Counter((r["start"], r["end"]) for r in reference_rows)
  reference_families = Counter(ACTION_TO_FAMILY[r["middle"]["action"]] for r in reference_rows)
  failures: list[str] = []
  for robot_id in REFERENCE_ROBOTS:
    catalog_path = ROBOTS_ROOT / robot_id / "catalog.json"
    if not catalog_path.exists():
      failures.append(f"{robot_id}: missing catalog.json")
      continue
    catalog = json.loads(catalog_path.read_text())
    motions = [
      m
      for m in catalog["motions"]
      if m.get("composer")
      and m["composer"]["start"] in ("Q", "H", "F")
      and m["composer"]["end"] in ("Q", "H", "F")
    ]
    pairs = Counter((m["composer"]["start"], m["composer"]["end"]) for m in motions)
    families = Counter(m["composer"]["motion"] for m in motions)
    if len(motions) != 104:
      failures.append(f"{robot_id}: {len(motions)} dog motions != 104")
    if pairs != reference_pairs:
      failures.append(f"{robot_id}: pose-pair counts differ from site: {dict(pairs)}")
    if families != reference_families:
      failures.append(f"{robot_id}: family counts differ from site: {dict(families)}")
    ids = {m["reference_meta"]["motion"] for m in motions if m.get("reference_meta")}
    if ids != {r["id"] for r in reference_rows}:
      failures.append(f"{robot_id}: dog reference ids do not cover the site catalogue")
    for motion in motions:
      npz = ROBOTS_ROOT / robot_id / motion["file"]
      if not npz.exists():
        failures.append(f"{robot_id}: missing {npz.name}")
        continue
      with np.load(npz) as data:
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        if abs(fps - 50.0) > 1e-4:
          failures.append(f"{robot_id}/{npz.name}: fps={fps}")
        for key in ("root_pos_w", "root_quat_w", "joint_pos", "joint_vel"):
          if not np.isfinite(data[key]).all():
            failures.append(f"{robot_id}/{npz.name}: non-finite {key}")
    print(f"  [{robot_id:14s}] {len(motions):3d} reference motions, {len(ids):3d} reference ids covered")

  if failures:
    print("\nFAIL")
    for failure in failures:
      print("  -", failure)
    raise SystemExit(1)
  print("\n[SUCCESS] Go2W/B2W catalogues match the open-source reference: 104 motions each, same pose pairs and families.")


if __name__ == "__main__":
  main()
