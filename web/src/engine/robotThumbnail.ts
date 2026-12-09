/**
 * Renders crisp transparent studio-lit 3D product thumbnails for each robot
 * using a single shared offscreen WebGLRenderer (preventing WebGL context leaks)
 * and caches the resulting PNG data URLs in memory.
 */

import * as THREE from 'three';
import { DATA_BASE } from './paths';
import { buildRobotRig } from './robotBuilder';
import type { RobotManifest } from './types';

const THUMB_SIZE = 240;
const thumbCache = new Map<string, Promise<string>>();

let sharedRenderer: THREE.WebGLRenderer | null = null;
let renderQueue: Promise<unknown> = Promise.resolve();

function getOffscreenRenderer(): THREE.WebGLRenderer {
  if (!sharedRenderer) {
    sharedRenderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    sharedRenderer.setPixelRatio(1);
    sharedRenderer.setSize(THUMB_SIZE, THUMB_SIZE, false);
    sharedRenderer.toneMapping = THREE.ACESFilmicToneMapping;
    sharedRenderer.toneMappingExposure = 1.12;
  }
  return sharedRenderer;
}

async function renderRobotSnapshot(robotId: string): Promise<string> {
  const baseUrl = `${DATA_BASE}/robots/${robotId}`;
  const resp = await fetch(`${baseUrl}/robot.json`);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const manifest = (await resp.json()) as RobotManifest;

  const rig = await buildRobotRig(manifest, baseUrl, { opacity: 1.0, castShadow: false });
  const defaultQ =
    manifest.default_joint_pos && manifest.default_joint_pos.length === manifest.dof
      ? new Float32Array(manifest.default_joint_pos)
      : new Float32Array(manifest.dof);
  rig.applyRawPose(manifest.default_root_pos, manifest.default_root_quat, defaultQ);

  const scene = new THREE.Scene();

  // High-contrast studio product lighting (pops cleanly on both dark & light cards)
  const hemi = new THREE.HemisphereLight(0xffffff, 0x64748b, 1.55);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xffffff, 1.65);
  key.position.set(2.5, 4.5, 3.8);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xdbeafe, 1.15);
  rim.position.set(-3.2, 2.2, -3.0);
  scene.add(rim);

  const worldRoot = new THREE.Group();
  worldRoot.rotation.x = -Math.PI / 2;
  worldRoot.add(rig.rootGroup);
  scene.add(worldRoot);
  scene.updateMatrixWorld(true);

  // Auto-frame the robot tightly from a hero 3/4 product perspective
  const box = new THREE.Box3().setFromObject(worldRoot);
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);

  const fovDeg = 30;
  const camera = new THREE.PerspectiveCamera(fovDeg, 1, 0.02, 50);
  const maxSpan = Math.max(size.x, size.y, size.z, 0.35);
  const fovRad = (fovDeg * Math.PI) / 180;
  const dist = (maxSpan / (2 * Math.tan(fovRad / 2))) * 1.48;

  // Classic 3/4 front-right studio product angle
  const dir = new THREE.Vector3(0.68, 0.24, 0.7).normalize();
  camera.position.copy(center).addScaledVector(dir, dist);
  camera.lookAt(center);

  // Serialize GPU draw calls through the single shared offscreen renderer
  const dataUrl = await new Promise<string>((resolve) => {
    renderQueue = renderQueue.then(() => {
      const renderer = getOffscreenRenderer();
      renderer.setClearColor(0x000000, 0);
      renderer.clear();
      renderer.render(scene, camera);
      resolve(renderer.domElement.toDataURL('image/png'));
    });
  });

  rig.dispose();
  return dataUrl;
}

export function getRobotThumbnail(robotId: string): Promise<string> {
  let cached = thumbCache.get(robotId);
  if (!cached) {
    cached = renderRobotSnapshot(robotId).catch((err) => {
      thumbCache.delete(robotId);
      throw err;
    });
    thumbCache.set(robotId, cached);
  }
  return cached;
}
