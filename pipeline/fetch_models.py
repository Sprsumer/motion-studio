"""Fast selective downloader for official LimX Dynamics & Unitree Robotics MJCF models.

1. Downloads only the lightweight MJCF XML files first.
2. Parses <mesh file="..."/> and <include file="..."/> references to identify the
   exact mesh files actually required by MuJoCo (skipping huge USD/terrain/unused files).
3. Fetches required meshes in parallel with gzip transfer encoding and retry support.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT_ROOT = Path(__file__).resolve().parent.parent / "external_models"


def _detect_proxy() -> str | None:
  for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
    val = os.environ.get(env_key)
    if val:
      return val
  try:
    out = subprocess.check_output(
      ["git", "config", "--get", "https.proxy"], text=True, stderr=subprocess.DEVNULL
    ).strip()
    if out:
      return out
  except Exception:
    pass
  return None


PROXY_URL = _detect_proxy()


def _make_opener() -> urllib.request.OpenerDirector:
  if PROXY_URL:
    return urllib.request.build_opener(
      urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    )
  return urllib.request.build_opener()


def _fetch_bytes(url: str, timeout: int = 45, retries: int = 4) -> bytes:
  last_err: Exception | None = None
  for attempt in range(retries):
    try:
      opener = _make_opener()
      req = urllib.request.Request(
        url,
        headers={
          "User-Agent": "robot-motion-studio",
          "Accept-Encoding": "gzip",
        },
      )
      with opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
          raw = gzip.decompress(raw)
        return raw
    except Exception as exc:
      last_err = exc
      time.sleep(0.8 * (attempt + 1))
  raise RuntimeError(f"Failed to download {url}: {last_err}")


def _raw_url(repo: str, branch: str, rel_path: str) -> str:
  encoded = urllib.parse.quote(rel_path, safe="/")
  return f"https://raw.githubusercontent.com/{repo}/{branch}/{encoded}"


def _download_file(repo: str, branch: str, rel_path: str, local_path: Path) -> tuple[str, int, bool]:
  if local_path.exists() and local_path.stat().st_size > 0:
    return rel_path, local_path.stat().st_size, True
  data = _fetch_bytes(_raw_url(repo, branch, rel_path))
  local_path.parent.mkdir(parents=True, exist_ok=True)
  tmp = local_path.with_suffix(local_path.suffix + ".tmp")
  tmp.write_bytes(data)
  tmp.replace(local_path)
  return rel_path, len(data), False


def _collect_xml_deps(xml_path: Path, repo_root: Path) -> tuple[set[str], set[str]]:
  """Return (included_xml_rel_paths, referenced_asset_rel_paths) from an MJCF XML."""
  includes: set[str] = set()
  assets: set[str] = set()
  try:
    root = ET.parse(xml_path).getroot()
  except Exception as e:
    print(f"  [warn] XML parse failed for {xml_path}: {e}")
    return includes, assets

  xml_dir = xml_path.parent
  meshdir = ""
  texturedir = ""
  for comp in root.findall(".//compiler"):
    if comp.attrib.get("meshdir"):
      meshdir = comp.attrib["meshdir"]
    if comp.attrib.get("texturedir"):
      texturedir = comp.attrib["texturedir"]
    if comp.attrib.get("assetdir"):
      meshdir = meshdir or comp.attrib["assetdir"]
      texturedir = texturedir or comp.attrib["assetdir"]

  for inc in root.findall(".//include"):
    f = inc.attrib.get("file")
    if f:
      resolved = (xml_dir / f).resolve()
      try:
        includes.add(resolved.relative_to(repo_root.resolve()).as_posix())
      except ValueError:
        pass

  for m in root.findall(".//mesh"):
    f = m.attrib.get("file")
    if f:
      base = (xml_dir / meshdir) if meshdir else xml_dir
      resolved = (base / f).resolve()
      try:
        assets.add(resolved.relative_to(repo_root.resolve()).as_posix())
      except ValueError:
        pass

  for tx in root.findall(".//texture"):
    f = tx.attrib.get("file")
    if f:
      base = (xml_dir / texturedir) if texturedir else xml_dir
      resolved = (base / f).resolve()
      try:
        assets.add(resolved.relative_to(repo_root.resolve()).as_posix())
      except ValueError:
        pass

  return includes, assets


# Exact target MJCF entry files from LimX Dynamics & Unitree Robotics official repos
TARGETS: list[tuple[str, str, str, list[str]]] = [
  (
    "unitree_mujoco",
    "unitreerobotics/unitree_mujoco",
    "main",
    [
      "unitree_robots/go2/go2.xml",
      "unitree_robots/go2w/go2w.xml",
      "unitree_robots/a2/a2.xml",
      "unitree_robots/as2/as2.xml",
      "unitree_robots/b2/b2.xml",
      "unitree_robots/b2w/b2w.xml",
      "unitree_robots/h1/h1.xml",
      "unitree_robots/h1_2/h1_2_handless.xml",
      "unitree_robots/h2/h2_mujoco.xml",
      "unitree_robots/r1/R1_C++.xml",
      "unitree_robots/g1/g1_29dof.xml",
    ],
  ),
  (
    "mujoco_menagerie",
    "google-deepmind/mujoco_menagerie",
    "main",
    ["unitree_go1/go1.xml"],
  ),
  (
    "tron1-robot-description",
    "limxdynamics/tron1-robot-description",
    "master",
    [
      "pointfoot/WF_TRON1A/xml/robot.xml",
      "pointfoot/PF_TRON1A/xml/robot.xml",
      "pointfoot/SF_TRON1A/xml/robot.xml",
    ],
  ),
  (
    "luna-description",
    "limxdynamics/luna-description",
    "main",
    [
      "HU_L04_description/xml/HU_L04_01.xml",
      "HU_L04_description/xml/HU_L04_01_vis.xml",
    ],
  ),
  (
    "humanoid-description",
    "limxdynamics/humanoid-description",
    "master",
    [
      "HU_D04_description/xml/HU_D04_01.xml",
      "HU_D04_description/xml/HU_D04_01_vis.xml",
    ],
  ),
  (
    "tron2-robot-description",
    "limxdynamics/tron2-robot-description",
    "main",
    [
      "tron2a/DASF_TRON2A/xml/robot.xml",
      "tron2a/WF_TRON2A/xml/robot.xml",
      "tron2a/SF_TRON2A/xml/robot.xml",
    ],
  ),
]


def main() -> None:
  print(f"Proxy: {PROXY_URL or 'direct'}")
  OUT_ROOT.mkdir(parents=True, exist_ok=True)

  all_jobs: list[tuple[str, str, str, Path]] = []

  for local_dir, repo, branch, xml_list in TARGETS:
    repo_root = OUT_ROOT / local_dir
    repo_root.mkdir(parents=True, exist_ok=True)
    seen_xml: set[str] = set()
    queue = list(xml_list)
    needed_assets: set[str] = set()

    print(f"\n[{local_dir}] Fetching MJCF XML manifests...")
    while queue:
      rel = queue.pop(0)
      if rel in seen_xml:
        continue
      seen_xml.add(rel)
      local_p = repo_root / rel
      try:
        _, sz, cached = _download_file(repo, branch, rel, local_p)
        print(f"  XML {'(cached)' if cached else '(ok)'}: {rel} ({sz/1024:.1f} KB)")
      except Exception as e:
        print(f"  [ERROR] XML {rel}: {e}")
        continue
      incs, assets = _collect_xml_deps(local_p, repo_root)
      for inc in incs:
        if inc not in seen_xml:
          queue.append(inc)
      needed_assets.update(assets)

    print(f"  -> Found {len(needed_assets)} referenced mesh/texture assets")
    for rel in sorted(needed_assets):
      all_jobs.append((repo, branch, rel, repo_root / rel))

  print(f"\nDownloading {len(all_jobs)} referenced assets with 16 parallel workers...")
  t0 = time.time()
  done = 0
  total_bytes = 0
  failures: list[str] = []

  with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
    futs = {
      pool.submit(_download_file, repo, branch, rel, lp): (repo, rel)
      for repo, branch, rel, lp in all_jobs
    }
    for fut in concurrent.futures.as_completed(futs):
      repo, rel = futs[fut]
      done += 1
      try:
        _, sz, _ = fut.result()
        total_bytes += sz
        if done % 25 == 0 or done == len(all_jobs):
          elapsed = max(time.time() - t0, 0.1)
          mb = total_bytes / (1024 * 1024)
          print(
            f"  [{done}/{len(all_jobs)}] {mb:.1f} MB ({mb/elapsed:.2f} MB/s) - {rel}",
            flush=True,
          )
      except Exception as e:
        failures.append(f"{repo}/{rel}: {e}")
        print(f"  [FAIL] {repo}/{rel}: {e}", flush=True)

  print(
    f"\nDone in {time.time() - t0:.1f}s! Total={total_bytes/1024/1024:.1f} MB, failures={len(failures)}"
  )
  if failures:
    for f in failures[:10]:
      print("  !", f)
    sys.exit(1)


if __name__ == "__main__":
  main()
