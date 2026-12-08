/**
 * Universal Three.js MJCF Robot Rig builder with exact MuJoCo Forward Kinematics.
 *
 * All bodies, hinges, meshes, and trajectories live inside a single Z-up group
 * rotated by -PI/2 around X into Three.js Y-up space, guaranteeing 100% alignment
 * with MuJoCo's native quaternions (wxyz), body offsets, and hinge axes.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { LoadedTrajectory, RobotManifest } from './types';

interface HingeHandle {
  col: number;
  node: THREE.Group;
  axis: THREE.Vector3;
  qpos0: number;
}

export interface RobotRig {
  /** Z-up group; place inside a parent with rotation.x = -Math.PI / 2. */
  rootGroup: THREE.Group;
  rootBodyNode: THREE.Group;
  bodyNodes: THREE.Group[];
  hinges: HingeHandle[];
  applyFrame: (traj: LoadedTrajectory, frameIndex: number, offsetX?: number, offsetZ?: number) => void;
  applyRawPose: (
    rootPos: [number, number, number],
    rootQuatWxyz: [number, number, number, number],
    jointPos: ArrayLike<number>
  ) => void;
  setOpacity: (opacity: number) => void;
  dispose: () => void;
}

const gltfLoader = new GLTFLoader();
const geometryCache = new Map<string, Promise<THREE.BufferGeometry[]>>();

function loadGlbGeometries(url: string): Promise<THREE.BufferGeometry[]> {
  let cached = geometryCache.get(url);
  if (!cached) {
    cached = new Promise((resolve, reject) => {
      gltfLoader.load(
        url,
        (gltf) => {
          const geos: THREE.BufferGeometry[] = [];
          gltf.scene.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const mesh = obj as THREE.Mesh;
              const geom = mesh.geometry.clone();
              geom.computeVertexNormals();
              geos.push(geom);
            }
          });
          resolve(geos);
        },
        undefined,
        (err) => reject(err)
      );
    });
    geometryCache.set(url, cached);
  }
  return cached;
}

function makeStudioMaterial(rgba: [number, number, number, number], opacity = 1.0): THREE.MeshStandardMaterial {
  const color = new THREE.Color(rgba[0], rgba[1], rgba[2]);
  const lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
  // Dark parts (wheels / rubber / joints) look like matte anodized titanium/rubber;
  // light parts look like crisp studio ceramic/aluminum.
  const isDark = lum < 0.32;
  return new THREE.MeshStandardMaterial({
    color,
    roughness: isDark ? 0.52 : 0.36,
    metalness: isDark ? 0.18 : 0.22,
    transparent: opacity < 0.99 || rgba[3] < 0.99,
    opacity: opacity * rgba[3],
  });
}

export async function buildRobotRig(
  manifest: RobotManifest,
  baseUrl: string,
  options?: { opacity?: number; castShadow?: boolean }
): Promise<RobotRig> {
  const opacity = options?.opacity ?? 1.0;
  const castShadow = options?.castShadow ?? true;

  const rootGroup = new THREE.Group();
  const bodyMap = new Map<string, THREE.Group>();
  const bodyNodes: THREE.Group[] = [];
  const hinges: HingeHandle[] = [];
  const materials: THREE.MeshStandardMaterial[] = [];
  let rootBodyNode: THREE.Group | null = null;

  // Pre-fetch all unique GLB meshes in parallel for snappy loading.
  const uniqueMeshUrls = new Set<string>();
  for (const b of manifest.bodies) {
    for (const g of b.geoms) {
      if (g.type === 'mesh' && g.mesh) {
        uniqueMeshUrls.add(`${baseUrl}/${g.mesh}`);
      }
    }
  }
  const meshResults = new Map<string, THREE.BufferGeometry[]>();
  await Promise.all(
    Array.from(uniqueMeshUrls).map(async (url) => {
      try {
        const geos = await loadGlbGeometries(url);
        meshResults.set(url, geos);
      } catch (e) {
        console.warn('[RobotRig] Failed loading mesh:', url, e);
      }
    })
  );

  // Build exact MuJoCo body hierarchy.
  for (const b of manifest.bodies) {
    const offsetNode = new THREE.Group();
    offsetNode.name = `${b.name}_offset`;
    offsetNode.position.set(b.pos[0], b.pos[1], b.pos[2]);
    offsetNode.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);

    let attachParent: THREE.Group = offsetNode;
    if (b.parent === null) {
      rootGroup.add(offsetNode);
      rootBodyNode = offsetNode;
    } else {
      const parentGroup = bodyMap.get(b.parent);
      if (parentGroup) {
        parentGroup.add(offsetNode);
      } else {
        rootGroup.add(offsetNode);
      }
    }

    // Apply hinge joint chain on this body (in MuJoCo order).
    for (const j of b.joints) {
      const anchor = new THREE.Group();
      anchor.position.set(j.pos[0], j.pos[1], j.pos[2]);
      const rotNode = new THREE.Group();
      rotNode.name = `jnt_${j.name}`;
      const unanchor = new THREE.Group();
      unanchor.position.set(-j.pos[0], -j.pos[1], -j.pos[2]);

      attachParent.add(anchor);
      anchor.add(rotNode);
      rotNode.add(unanchor);
      attachParent = unanchor;

      hinges.push({
        col: j.col,
        node: rotNode,
        axis: new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize(),
        qpos0: j.qpos0,
      });
    }

    // Attach visual geoms to the body frame (`attachParent`).
    for (const g of b.geoms) {
      const geomFrame = new THREE.Group();
      geomFrame.position.set(g.pos[0], g.pos[1], g.pos[2]);
      geomFrame.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      const mat = makeStudioMaterial(g.rgba, opacity);
      materials.push(mat);

      if (g.type === 'mesh' && g.mesh) {
        const geos = meshResults.get(`${baseUrl}/${g.mesh}`);
        if (geos) {
          for (const geo of geos) {
            const mesh = new THREE.Mesh(geo, mat);
            mesh.castShadow = castShadow;
            mesh.receiveShadow = castShadow;
            geomFrame.add(mesh);
          }
        }
      } else if (g.type === 'box') {
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2),
          mat
        );
        mesh.castShadow = castShadow;
        geomFrame.add(mesh);
      } else if (g.type === 'sphere') {
        const mesh = new THREE.Mesh(new THREE.SphereGeometry(g.size[0], 18, 14), mat);
        mesh.castShadow = castShadow;
        geomFrame.add(mesh);
      } else if (g.type === 'cylinder') {
        const geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 20);
        geo.rotateX(Math.PI / 2); // MuJoCo cylinder axis is Z
        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = castShadow;
        geomFrame.add(mesh);
      } else if (g.type === 'capsule') {
        const geo = new THREE.CapsuleGeometry(g.size[0], g.size[1] * 2, 8, 16);
        geo.rotateX(Math.PI / 2);
        const mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = castShadow;
        geomFrame.add(mesh);
      }

      attachParent.add(geomFrame);
    }

    bodyMap.set(b.name, attachParent);
    bodyNodes.push(attachParent);
  }

  if (!rootBodyNode) {
    throw new Error(`Robot ${manifest.id} has no root body`);
  }

  const rootNode = rootBodyNode;

  const applyRawPose = (
    rootPos: [number, number, number],
    rootQuatWxyz: [number, number, number, number],
    jointPos: ArrayLike<number>
  ) => {
    rootNode.position.set(rootPos[0], rootPos[1], rootPos[2]);
    rootNode.quaternion.set(rootQuatWxyz[1], rootQuatWxyz[2], rootQuatWxyz[3], rootQuatWxyz[0]);
    for (let i = 0; i < hinges.length; i++) {
      const h = hinges[i];
      const q = h.col < jointPos.length ? jointPos[h.col] : h.qpos0;
      h.node.quaternion.setFromAxisAngle(h.axis, q - h.qpos0);
    }
  };

  const applyFrame = (traj: LoadedTrajectory, frameIndex: number, offsetX = 0, offsetZ = 0) => {
    const f = Math.max(0, Math.min(traj.numFrames - 1, frameIndex));
    const pOff = f * 3;
    const qOff = f * 4;
    const jOff = f * traj.numJoints;
    rootNode.position.set(
      traj.rootPosW[pOff] + offsetX,
      traj.rootPosW[pOff + 1],
      traj.rootPosW[pOff + 2] + offsetZ
    );
    rootNode.quaternion.set(
      traj.rootQuatW[qOff + 1],
      traj.rootQuatW[qOff + 2],
      traj.rootQuatW[qOff + 3],
      traj.rootQuatW[qOff]
    );
    for (let i = 0; i < hinges.length; i++) {
      const h = hinges[i];
      const q = h.col < traj.numJoints ? traj.jointPos[jOff + h.col] : h.qpos0;
      h.node.quaternion.setFromAxisAngle(h.axis, q - h.qpos0);
    }
  };

  const setOpacity = (op: number) => {
    for (const m of materials) {
      m.transparent = op < 0.99;
      m.opacity = op;
      m.depthWrite = op >= 0.95;
    }
  };

  const dispose = () => {
    for (const m of materials) {
      m.dispose();
    }
  };

  return {
    rootGroup,
    rootBodyNode: rootNode,
    bodyNodes,
    hinges,
    applyFrame,
    applyRawPose,
    setOpacity,
    dispose,
  };
}

/**
 * Evaluate exact world-frame (Z-up) body poses & velocities for BeyondMimic .npz export
 * directly from the Three.js kinematic tree (zero server round-trip).
 */
export function computeFullBodyTrajectories(
  rig: RobotRig,
  traj: LoadedTrajectory
): {
  bodyPosW: Float32Array;
  bodyQuatW: Float32Array;
  bodyLinVelW: Float32Array;
  bodyAngVelW: Float32Array;
  numBodies: number;
} {
  const T = traj.numFrames;
  const B = rig.bodyNodes.length;
  const dt = 1.0 / Math.max(traj.fps, 1e-3);

  const bodyPosW = new Float32Array(T * B * 3);
  const bodyQuatW = new Float32Array(T * B * 4);
  const bodyLinVelW = new Float32Array(T * B * 3);
  const bodyAngVelW = new Float32Array(T * B * 3);

  // Temporarily detach from any Y-up rotated parent so world matrices are pure MuJoCo Z-up.
  const prevParent = rig.rootGroup.parent;
  const tempScene = new THREE.Group();
  tempScene.add(rig.rootGroup);

  const pos = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();

  for (let t = 0; t < T; t++) {
    rig.applyFrame(traj, t);
    rig.rootGroup.updateMatrixWorld(true);
    for (let b = 0; b < B; b++) {
      rig.bodyNodes[b].matrixWorld.decompose(pos, quat, scale);
      const po = (t * B + b) * 3;
      const qo = (t * B + b) * 4;
      bodyPosW[po] = pos.x;
      bodyPosW[po + 1] = pos.y;
      bodyPosW[po + 2] = pos.z;
      // Store in wxyz order
      bodyQuatW[qo] = quat.w;
      bodyQuatW[qo + 1] = quat.x;
      bodyQuatW[qo + 2] = quat.y;
      bodyQuatW[qo + 3] = quat.z;
    }
  }

  // Restore original parent
  if (prevParent) {
    prevParent.add(rig.rootGroup);
  }

  // Central finite differences for linear and angular velocities
  const qPrev = new THREE.Quaternion();
  const qNext = new THREE.Quaternion();
  const qRel = new THREE.Quaternion();

  for (let t = 0; t < T; t++) {
    const t0 = Math.max(0, t - 1);
    const t1 = Math.min(T - 1, t + 1);
    const span = Math.max((t1 - t0) * dt, 1e-6);
    for (let b = 0; b < B; b++) {
      const p0 = (t0 * B + b) * 3;
      const p1 = (t1 * B + b) * 3;
      const po = (t * B + b) * 3;
      bodyLinVelW[po] = (bodyPosW[p1] - bodyPosW[p0]) / span;
      bodyLinVelW[po + 1] = (bodyPosW[p1 + 1] - bodyPosW[p0 + 1]) / span;
      bodyLinVelW[po + 2] = (bodyPosW[p1 + 2] - bodyPosW[p0 + 2]) / span;

      const q0o = (t0 * B + b) * 4;
      const q1o = (t1 * B + b) * 4;
      qPrev.set(bodyQuatW[q0o + 1], bodyQuatW[q0o + 2], bodyQuatW[q0o + 3], bodyQuatW[q0o]);
      qNext.set(bodyQuatW[q1o + 1], bodyQuatW[q1o + 2], bodyQuatW[q1o + 3], bodyQuatW[q1o]);
      if (qPrev.dot(qNext) < 0) {
        qNext.set(-qNext.x, -qNext.y, -qNext.z, -qNext.w);
      }
      qRel.copy(qNext).multiply(qPrev.clone().invert()).normalize();
      const sinHalf = Math.hypot(qRel.x, qRel.y, qRel.z);
      const angle = 2 * Math.atan2(sinHalf, qRel.w);
      if (sinHalf > 1e-6) {
        const s = angle / (sinHalf * span);
        bodyAngVelW[po] = qRel.x * s;
        bodyAngVelW[po + 1] = qRel.y * s;
        bodyAngVelW[po + 2] = qRel.z * s;
      }
    }
  }

  return { bodyPosW, bodyQuatW, bodyLinVelW, bodyAngVelW, numBodies: B };
}
