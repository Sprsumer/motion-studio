/**
 * 3-panel live 3D schematic banner:
 *   [ Start pose ]    [ 3-stage mid-motion sequence + dotted arc ]    [ End pose ]
 */

import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { buildRobotRig, type RobotRig } from '../engine/robotBuilder';
import type { LoadedTrajectory, MotionEntry, RobotManifest, Theme } from '../engine/types';

interface ComposerBanner3DProps {
  manifest: RobotManifest;
  baseUrl: string;
  motion: MotionEntry | null;
  trajectory: LoadedTrajectory | null;
  theme: Theme;
}

export function ComposerBanner3D({
  manifest,
  baseUrl,
  motion,
  trajectory,
  theme,
}: ComposerBanner3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneStateRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    worldRoot: THREE.Group;
    rigs: RobotRig[];
    arcLine: THREE.Line | null;
    shadows: THREE.Mesh[];
  } | null>(null);

  // Build WebGL scene + 5 lightweight robot instances (start, midA, apex, midB, end)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let cancelled = false;
    const width = container.clientWidth || 920;
    const height = container.clientHeight || 200;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    // Scale camera framing cleanly to robot height with headroom for high jumps/flips
    const hScale = Math.max(0.46, manifest.default_root_pos[2]);
    const camera = new THREE.PerspectiveCamera(28, width / height, 0.05, 50);
    const camY = hScale * 0.94;
    const camDist = hScale * 5.6;
    camera.position.set(0, camY, camDist);
    camera.lookAt(0, hScale * 0.78, 0);

    // Crisp studio lighting
    const hemi = new THREE.HemisphereLight(0xf8faff, 0x94a3b8, 1.35);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(0xffffff, 1.5);
    key.position.set(3, 6, 5);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xdbeafe, 0.8);
    rim.position.set(-4, 3, -4);
    scene.add(rim);

    // MuJoCo Z-up container
    const worldRoot = new THREE.Group();
    worldRoot.rotation.x = -Math.PI / 2;
    scene.add(worldRoot);

    const state = {
      renderer,
      scene,
      camera,
      worldRoot,
      rigs: [] as RobotRig[],
      arcLine: null as THREE.Line | null,
      shadows: [] as THREE.Mesh[],
    };
    sceneStateRef.current = state;

    // Soft contact shadow discs under left, center, right vignettes
    const spread = hScale * 2.55;
    const shadowGeo = new THREE.CircleGeometry(hScale * 0.45, 32);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x64748b,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
    });
    for (const sx of [-spread, 0, spread]) {
      const disc = new THREE.Mesh(shadowGeo, shadowMat);
      disc.position.set(sx, 0, 0.002);
      worldRoot.add(disc);
      state.shadows.push(disc);
    }

    // Build 5 rigs sharing cached BufferGeometries: [start, midA, apex, midB, end]
    const opacities = [1.0, 0.58, 1.0, 0.58, 1.0];
    Promise.all(
      opacities.map((op) => buildRobotRig(manifest, baseUrl, { opacity: op, castShadow: false }))
    ).then((rigs) => {
      if (cancelled) {
        rigs.forEach((r) => r.dispose());
        return;
      }
      state.rigs = rigs;
      for (const rig of rigs) {
        worldRoot.add(rig.rootGroup);
      }
      // Trigger pose update via synthetic resize/render
      renderBannerPoses(state, manifest, motion, trajectory, theme);
    });

    const ro = new ResizeObserver(() => {
      const w = container.clientWidth || 920;
      const h = container.clientHeight || 200;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      renderer.render(scene, camera);
    });
    ro.observe(container);

    return () => {
      cancelled = true;
      ro.disconnect();
      if (state.arcLine) {
        state.arcLine.geometry.dispose();
        (state.arcLine.material as THREE.Material).dispose();
      }
      shadowGeo.dispose();
      shadowMat.dispose();
      state.rigs.forEach((r) => r.dispose());
      renderer.dispose();
      sceneStateRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [manifest.id, baseUrl]);

  // Update poses whenever selected motion, trajectory, or theme changes
  useEffect(() => {
    const state = sceneStateRef.current;
    if (!state || state.rigs.length < 5) return;
    renderBannerPoses(state, manifest, motion, trajectory, theme);
  }, [manifest, motion, trajectory, theme]);

  return (
    <div className="relative h-44 w-full overflow-hidden rounded-[26px] bg-gradient-to-b from-[#eaedf8] via-[#eef0fa] to-[#e7ebf7] sm:h-52 dark:from-[#161c2c] dark:via-[#141927] dark:to-[#111522]">
      <div ref={containerRef} className="h-full w-full" />
    </div>
  );
}

function renderBannerPoses(
  state: NonNullable<React.RefObject<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    worldRoot: THREE.Group;
    rigs: RobotRig[];
    arcLine: THREE.Line | null;
    shadows: THREE.Mesh[];
  }>['current']>,
  manifest: RobotManifest,
  motion: MotionEntry | null,
  traj: LoadedTrajectory | null,
  theme: Theme
) {
  const hScale = Math.max(0.45, manifest.default_root_pos[2]);
  const spread = hScale * 2.55;
  const subSpread = hScale * 0.72;
  const xSlots = [-spread, -subSpread, 0, subSpread, spread];
  const scales = [1.0, 0.74, 0.96, 0.74, 1.0];

  if (traj && motion) {
    const T = traj.numFrames;
    const frames =
      motion.schematic_frames && motion.schematic_frames.length === 5
        ? motion.schematic_frames
        : [0, Math.floor(T * 0.28), Math.floor(T * 0.5), Math.floor(T * 0.72), T - 1];

    const arcPts: THREE.Vector3[] = [];
    for (let i = 0; i < 5; i++) {
      const f = Math.max(0, Math.min(T - 1, frames[i]));
      const rig = state.rigs[i];
      // Re-center x & y around slot so robot stays cleanly centered in its vignette
      const rx = traj.rootPosW[f * 3];
      const ry = traj.rootPosW[f * 3 + 1];
      const rz = traj.rootPosW[f * 3 + 2];
      const lift = i === 2 && motion.flight_time_s > 0.05 ? hScale * 0.12 : 0;
      rig.rootGroup.scale.setScalar(scales[i]);
      rig.applyFrame(traj, f, -rx);
      rig.rootBodyNode.position.set(xSlots[i] / scales[i], -ry * 0.0, rz + lift);
      if (i >= 1 && i <= 3) {
        arcPts.push(new THREE.Vector3(xSlots[i], 0, (rz + lift) * scales[i]));
      }
    }

    // Dotted parabolic arc through the 3 center poses
    if (state.arcLine) {
      state.worldRoot.remove(state.arcLine);
      state.arcLine.geometry.dispose();
      (state.arcLine.material as THREE.Material).dispose();
      state.arcLine = null;
    }
    if (arcPts.length === 3) {
      const curve = new THREE.QuadraticBezierCurve3(
        arcPts[0],
        new THREE.Vector3(arcPts[1].x, 0, Math.max(arcPts[1].z, arcPts[0].z) + hScale * 0.25),
        arcPts[2]
      );
      const pts = curve.getPoints(36);
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineDashedMaterial({
        color: theme === 'dark' ? 0x60a5fa : 0x94a3b8,
        dashSize: hScale * 0.045,
        gapSize: hScale * 0.045,
        transparent: true,
        opacity: 0.65,
      });
      const line = new THREE.Line(geo, mat);
      line.computeLineDistances();
      state.worldRoot.add(line);
      state.arcLine = line;
    }
  } else {
    // Fallback default natural standing pose across slots
    const defaultQ =
      manifest.default_joint_pos && manifest.default_joint_pos.length === manifest.dof
        ? new Float32Array(manifest.default_joint_pos)
        : new Float32Array(manifest.dof);
    for (let i = 0; i < 5; i++) {
      const rig = state.rigs[i];
      rig.rootGroup.scale.setScalar(scales[i]);
      rig.applyRawPose(
        [xSlots[i] / scales[i], 0, manifest.default_root_pos[2]],
        manifest.default_root_quat,
        defaultQ
      );
    }
  }

  state.renderer.render(state.scene, state.camera);
}
