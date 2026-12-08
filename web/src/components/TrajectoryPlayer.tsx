/**
 * Main interactive 3D trajectory previewer.
 * with multi-format downloads (SuperMimic .npz / BeyondMimic .npz / LAFAN1 .csv),
 * live phase caption, 3D blue CoM trail, camera follow, and collapsible physics curves.
 */

import {
  Activity,
  Camera,
  Download,
  Eye,
  FileCode2,
  Info,
  Maximize2,
  Minimize2,
  Mountain,
  Pause,
  Play,
  RotateCcw,
  Spline,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  encodeBeyondMimicNpz,
  encodeLafonCsv,
  encodeSuperMimicNpz,
  triggerBlobDownload,
} from '../engine/npzCodec';
import {
  buildRobotRig,
  computeFullBodyTrajectories,
  type RobotRig,
} from '../engine/robotBuilder';
import type {
  Lang,
  LoadedTrajectory,
  MotionEntry,
  RobotManifest,
  Theme,
} from '../engine/types';
import {
  buildTerrain,
  TERRAIN_PRESETS,
  terrainHeightAt,
  type TerrainBuild,
  type TerrainId,
} from '../engine/terrain';
import { t } from '../i18n/dict';
import { JointPlots } from './JointPlots';

interface TrajectoryPlayerProps {
  manifest: RobotManifest;
  baseUrl: string;
  motion: MotionEntry | null;
  trajectory: LoadedTrajectory | null;
  localLabel?: string | null;
  lang: Lang;
  theme: Theme;
}

const SPEEDS = [1, 0.5, 0.25, 2] as const;

function makeTrail(traj: LoadedTrajectory, terrainId: TerrainId) {
  const positions = new Float32Array(traj.numFrames * 3);
  for (let f = 0; f < traj.numFrames; f += 1) {
    const x = traj.rootPosW[f * 3];
    const y = traj.rootPosW[f * 3 + 1];
    positions[f * 3] = x;
    positions[f * 3 + 1] = y;
    positions[f * 3 + 2] = traj.rootPosW[f * 3 + 2] +
      (terrainId === 'flat' ? 0 : terrainHeightAt(terrainId, x, y));
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setDrawRange(0, 1);
  const mat = new THREE.LineBasicMaterial({
    color: 0x3b82f6,
    transparent: true,
    opacity: 0.78,
  });
  const line = new THREE.Line(geo, mat);
  return { line, geo };
}

export function TrajectoryPlayer({
  manifest,
  baseUrl,
  motion,
  trajectory,
  localLabel,
  lang,
  theme,
}: TrajectoryPlayerProps) {
  const tr = t(lang);
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasHostRef = useRef<HTMLDivElement>(null);

  const [isPlaying, setIsPlaying] = useState(true);
  const [frame, setFrame] = useState(0);
  const [speedIdx, setSpeedIdx] = useState(0);
  const [followCam, setFollowCam] = useState(true);
  const [showTrail, setShowTrail] = useState(true);
  const [showCurves, setShowCurves] = useState(false);
  const [showModelInfo, setShowModelInfo] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [loadingMesh, setLoadingMesh] = useState(true);
  const [terrainIdx, setTerrainIdx] = useState(0);

  const speed = SPEEDS[speedIdx];
  const terrain = TERRAIN_PRESETS[terrainIdx];
  const terrainIdRef = useRef<TerrainId>(terrain.id);
  terrainIdRef.current = terrain.id;

  // Mutable playback refs read by requestAnimationFrame without re-creating scene
  const playRef = useRef({
    isPlaying: true,
    speed: 1,
    frameFloat: 0,
    followCam: true,
    showTrail: true,
    lastTime: 0,
    prevRootX: 0,
    prevRootY: 0,
    hasPrevRoot: false,
    trajectory: null as LoadedTrajectory | null,
  });

  const threeRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    dirLight: THREE.DirectionalLight;
    worldRoot: THREE.Group;
    grid: THREE.GridHelper;
    ground: THREE.Mesh;
    terrain: TerrainBuild | null;
    terrainId: TerrainId;
    rig: RobotRig | null;
    trailLine: THREE.Line | null;
    trailGeo: THREE.BufferGeometry | null;
  } | null>(null);

  /** Snap camera, OrbitControls target, and shadow light cleanly to default framing around (rx, ry). */
  const applyDefaultCameraAt = useCallback(
    (rx: number, ry: number) => {
      const ctx = threeRef.current;
      if (!ctx) return;
      const [cx, cy, cz] = manifest.default_camera.pos;
      const [tx, ty, tz] = manifest.default_camera.target;
      // Map MuJoCo (x, y, z) -> Three Y-up (x, z, -y), centered on robot's current (rx, ry)
      ctx.camera.position.set(cx + rx, cz, -cy - ry);
      ctx.controls.target.set(tx + rx, tz, -ty - ry);
      ctx.dirLight.position.set(rx + 3.5, 6.5, -ry + 4.5);
      ctx.dirLight.target.position.set(rx, 0, -ry);
      ctx.dirLight.target.updateMatrixWorld();
      // Temporarily disable damping for one update so residual inertia never drags the reset view
      const prevDamping = ctx.controls.enableDamping;
      ctx.controls.enableDamping = false;
      ctx.controls.update();
      ctx.controls.enableDamping = prevDamping;

      playRef.current.prevRootX = rx;
      playRef.current.prevRootY = ry;
      playRef.current.hasPrevRoot = true;
    },
    [manifest]
  );

  useEffect(() => {
    playRef.current.isPlaying = isPlaying;
  }, [isPlaying]);
  useEffect(() => {
    playRef.current.speed = speed;
  }, [speed]);
  useEffect(() => {
    playRef.current.followCam = followCam;
  }, [followCam]);
  useEffect(() => {
    playRef.current.showTrail = showTrail;
    if (threeRef.current?.trailLine) {
      threeRef.current.trailLine.visible = showTrail;
    }
  }, [showTrail]);

  // Reset frame and camera when trajectory changes
  useEffect(() => {
    playRef.current.trajectory = trajectory;
    playRef.current.frameFloat = 0;
    setFrame(0);
    setIsPlaying(true);

    // Build full trajectory trail buffer for the new trajectory
    const ctx = threeRef.current;
    if (ctx) {
      if (ctx.trailLine) {
        ctx.worldRoot.remove(ctx.trailLine);
        ctx.trailGeo?.dispose();
        (ctx.trailLine.material as THREE.Material).dispose();
        ctx.trailLine = null;
        ctx.trailGeo = null;
      }
      if (trajectory && trajectory.numFrames > 1) {
        const { line, geo } = makeTrail(trajectory, ctx.terrainId);
        line.visible = playRef.current.showTrail;
        ctx.worldRoot.add(line);
        ctx.trailLine = line;
        ctx.trailGeo = geo;
      }

      const rx0 = trajectory && trajectory.numFrames > 0 ? trajectory.rootPosW[0] : 0;
      const ry0 = trajectory && trajectory.numFrames > 0 ? trajectory.rootPosW[1] : 0;
      applyDefaultCameraAt(rx0, ry0);
    }
  }, [trajectory, applyDefaultCameraAt]);

  const resetCamera = useCallback(() => {
    const traj = playRef.current.trajectory;
    const f = traj
      ? Math.max(0, Math.min(traj.numFrames - 1, Math.floor(playRef.current.frameFloat)))
      : 0;
    const rx = traj && traj.numFrames > 0 ? traj.rootPosW[f * 3] : 0;
    const ry = traj && traj.numFrames > 0 ? traj.rootPosW[f * 3 + 1] : 0;
    applyDefaultCameraAt(rx, ry);
  }, [applyDefaultCameraAt]);

  // Initialize Three.js Scene + RobotRig when robot changes
  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;
    let cancelled = false;
    setLoadingMesh(true);

    const width = host.clientWidth || 960;
    const height = host.clientHeight || 440;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    host.innerHTML = '';
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 80);
    const [cx, cy, cz] = manifest.default_camera.pos;
    const [tx, ty, tz] = manifest.default_camera.target;
    camera.position.set(cx, cz, -cy);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 0.5;
    controls.maxDistance = 12;
    controls.target.set(tx, tz, -ty);
    controls.update();

    // Studio three-point lighting
    const hemi = new THREE.HemisphereLight(0xf8faff, 0x94a3b8, 1.25);
    scene.add(hemi);

    const dirLight = new THREE.DirectionalLight(0xffffff, 1.55);
    dirLight.position.set(3.5, 6.5, 4.5);
    dirLight.castShadow = true;
    dirLight.shadow.mapSize.set(1024, 1024);
    dirLight.shadow.camera.near = 0.5;
    dirLight.shadow.camera.far = 20;
    const d = 4.5;
    dirLight.shadow.camera.left = -d;
    dirLight.shadow.camera.right = d;
    dirLight.shadow.camera.top = d;
    dirLight.shadow.camera.bottom = -d;
    dirLight.shadow.bias = -0.0005;
    scene.add(dirLight);
    scene.add(dirLight.target);

    const rim = new THREE.DirectionalLight(0xc7d2fe, 0.7);
    rim.position.set(-4.0, 3.0, -4.0);
    scene.add(rim);

    // Subtle ground shadow plane + minimal grid
    const groundGeo = new THREE.PlaneGeometry(40, 40);
    const groundMat = new THREE.ShadowMaterial({ opacity: 0.14 });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    const grid = new THREE.GridHelper(24, 48, 0xcbd5e1, 0xe2e8f0);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.42;
    grid.position.y = 0.001;
    scene.add(grid);

    // Start with the selected open-source terrain preset. Flat keeps the
    // original studio floor and grid; uneven presets replace them.
    const initialTerrain = buildTerrain(terrainIdRef.current, theme === 'dark');
    initialTerrain.mesh.visible = terrainIdRef.current !== 'flat';
    scene.add(initialTerrain.mesh);
    grid.visible = terrainIdRef.current === 'flat';
    ground.visible = terrainIdRef.current === 'flat';

    // MuJoCo Z-up world container
    const worldRoot = new THREE.Group();
    worldRoot.rotation.x = -Math.PI / 2;
    scene.add(worldRoot);

    const ctx = {
      renderer,
      scene,
      camera,
      controls,
      dirLight,
      worldRoot,
      grid,
      ground,
      terrain: initialTerrain,
      terrainId: terrainIdRef.current,
      rig: null as RobotRig | null,
      trailLine: null as THREE.Line | null,
      trailGeo: null as THREE.BufferGeometry | null,
    };
    threeRef.current = ctx;

    // Load robot rig
    buildRobotRig(manifest, baseUrl, { opacity: 1.0, castShadow: true }).then((rig) => {
      if (cancelled) {
        rig.dispose();
        return;
      }
      ctx.rig = rig;
      worldRoot.add(rig.rootGroup);
      setLoadingMesh(false);

      // Build trail if trajectory already loaded
      const traj = playRef.current.trajectory;
      if (traj && traj.numFrames > 1) {
        const { line, geo } = makeTrail(traj, ctx.terrainId);
        line.visible = playRef.current.showTrail;
        worldRoot.add(line);
        ctx.trailLine = line;
        ctx.trailGeo = geo;
        applyDefaultCameraAt(traj.rootPosW[0], traj.rootPosW[1]);
      }
    });

    // Animation loop
    let rafId = 0;
    let lastUiFrame = -1;

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const pr = playRef.current;
      const dt = pr.lastTime ? Math.min((now - pr.lastTime) / 1000, 0.05) : 0;
      pr.lastTime = now;

      const traj = pr.trajectory;
      if (ctx.rig && traj && traj.numFrames > 0) {
        let wrappedLoop = false;
        if (pr.isPlaying && traj.numFrames > 1) {
          pr.frameFloat += dt * traj.fps * pr.speed;
          if (pr.frameFloat >= traj.numFrames) {
            pr.frameFloat = pr.frameFloat % traj.numFrames;
            wrappedLoop = true;
          }
        }
        const f = Math.max(0, Math.min(traj.numFrames - 1, Math.floor(pr.frameFloat)));
        const rx = traj.rootPosW[f * 3];
        const ry = traj.rootPosW[f * 3 + 1];
        const terrainLift = ctx.terrainId === 'flat' ? 0 : terrainHeightAt(ctx.terrainId, rx, ry);
        ctx.rig.applyFrame(traj, f, 0, terrainLift);

        if (ctx.trailGeo) {
          ctx.trailGeo.setDrawRange(0, f + 1);
        }

        // Smooth camera follow in X/Y (mapped to Three X / -Z), resetting cleanly after each loop
        if (wrappedLoop) {
          applyDefaultCameraAt(rx, ry);
        } else if (pr.followCam) {
          if (pr.hasPrevRoot) {
            const dx = rx - pr.prevRootX;
            const dz = -(ry - pr.prevRootY);
            if (Math.abs(dx) > 1e-7 || Math.abs(dz) > 1e-7) {
              ctx.camera.position.x += dx;
              ctx.camera.position.z += dz;
              ctx.controls.target.x += dx;
              ctx.controls.target.z += dz;
              ctx.dirLight.position.x = rx + 3.5;
              ctx.dirLight.position.z = -ry + 4.5;
              ctx.dirLight.target.position.set(rx, 0, -ry);
              ctx.dirLight.target.updateMatrixWorld();
            }
          }
          pr.prevRootX = rx;
          pr.prevRootY = ry;
          pr.hasPrevRoot = true;
        } else {
          pr.hasPrevRoot = false;
        }

        if (f !== lastUiFrame) {
          lastUiFrame = f;
          setFrame(f);
        }
      }

      controls.update();
      renderer.render(scene, camera);
    };
    rafId = requestAnimationFrame(tick);

    const ro = new ResizeObserver(() => {
      const w = host.clientWidth || 960;
      const h = host.clientHeight || 440;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    ro.observe(host);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      groundGeo.dispose();
      groundMat.dispose();
      ctx.terrain?.dispose();
      ctx.trailGeo?.dispose();
      ctx.rig?.dispose();
      renderer.dispose();
      threeRef.current = null;
    };
  }, [manifest, baseUrl, applyDefaultCameraAt]);

  // Adjust grid tone for light/dark theme
  useEffect(() => {
    const ctx = threeRef.current;
    if (!ctx) return;
    const mat = ctx.grid.material as THREE.LineBasicMaterial;
    mat.opacity = theme === 'dark' ? 0.16 : 0.42;
    (ctx.ground.material as THREE.ShadowMaterial).opacity = theme === 'dark' ? 0.35 : 0.14;
    const terrainMat = ctx.terrain?.mesh.material;
    if (terrainMat instanceof THREE.MeshStandardMaterial) {
      terrainMat.color.set(theme === 'dark' ? 0x8f959d : 0xffffff);
    }
  }, [theme]);

  // Swap the open-source terrain preset without rebuilding the robot scene.
  useEffect(() => {
    const ctx = threeRef.current;
    if (!ctx || ctx.terrainId === terrain.id) return;
    if (ctx.terrain) {
      ctx.scene.remove(ctx.terrain.mesh);
      ctx.terrain.dispose();
    }
    const built = buildTerrain(terrain.id, theme === 'dark');
    built.mesh.visible = terrain.id !== 'flat';
    ctx.terrain = built;
    ctx.terrainId = terrain.id;
    ctx.scene.add(built.mesh);
    ctx.grid.visible = terrain.id === 'flat';
    ctx.ground.visible = terrain.id === 'flat';

    // The trail follows the same surface lift as the robot.
    if (ctx.trailLine) {
      ctx.worldRoot.remove(ctx.trailLine);
      ctx.trailGeo?.dispose();
      (ctx.trailLine.material as THREE.Material).dispose();
      ctx.trailLine = null;
      ctx.trailGeo = null;
    }
    const traj = playRef.current.trajectory;
    if (traj && traj.numFrames > 1) {
      const { line, geo } = makeTrail(traj, terrain.id);
      line.visible = playRef.current.showTrail;
      ctx.worldRoot.add(line);
      ctx.trailLine = line;
      ctx.trailGeo = geo;
    }
  }, [terrain.id]);

  // Keyboard shortcuts: Space play/pause, Left/Right step
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === 'Space') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.code === 'ArrowRight' && trajectory) {
        setIsPlaying(false);
        const next = Math.min(trajectory.numFrames - 1, Math.floor(playRef.current.frameFloat) + 1);
        playRef.current.frameFloat = next;
        setFrame(next);
      } else if (e.code === 'ArrowLeft' && trajectory) {
        setIsPlaying(false);
        const prev = Math.max(0, Math.floor(playRef.current.frameFloat) - 1);
        playRef.current.frameFloat = prev;
        setFrame(prev);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [trajectory]);

  const handleSeek = (nextFrame: number) => {
    playRef.current.frameFloat = nextFrame;
    setFrame(nextFrame);
  };

  const handleRestart = () => {
    playRef.current.frameFloat = 0;
    setFrame(0);
    setIsPlaying(true);
    const traj = playRef.current.trajectory;
    const rx0 = traj && traj.numFrames > 0 ? traj.rootPosW[0] : 0;
    const ry0 = traj && traj.numFrames > 0 ? traj.rootPosW[1] : 0;
    applyDefaultCameraAt(rx0, ry0);
  };

  const toggleFullscreen = () => {
    const el = stageRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().then(() => setIsFullscreen(true)).catch(() => {});
    } else {
      document.exitFullscreen?.().then(() => setIsFullscreen(false)).catch(() => {});
    }
  };

  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFs);
    return () => document.removeEventListener('fullscreenchange', onFs);
  }, []);

  // Resolve live phase caption for current frame
  const activePhase = motion?.phases.find(
    (p) => frame >= p.start_frame && frame <= p.end_frame
  );
  const phaseLabel = activePhase
    ? lang === 'zh'
      ? activePhase.label_zh
      : activePhase.label
    : localLabel
    ? tr.loadedLocal
    : '';

  const totalFrames = trajectory?.numFrames ?? motion?.frames ?? 1;
  const fps = trajectory?.fps ?? motion?.fps ?? 50;
  const currentSec = frame / fps;
  const totalSec = Math.max(0, (totalFrames - 1) / fps);
  const progressPct = totalFrames > 1 ? (frame / (totalFrames - 1)) * 100 : 0;

  const fileStem = motion?.id ?? `${manifest.id}_custom`;

  const handleDownloadSuperMimic = () => {
    if (!trajectory) return;
    const bytes = trajectory.rawNpzBytes ?? encodeSuperMimicNpz(trajectory);
    triggerBlobDownload(bytes, `${fileStem}_supermimic.npz`, 'application/octet-stream');
  };

  const handleDownloadBeyondMimic = () => {
    if (!trajectory || !threeRef.current?.rig) return;
    const full = computeFullBodyTrajectories(threeRef.current.rig, trajectory);
    const bytes = encodeBeyondMimicNpz(
      trajectory,
      full.bodyPosW,
      full.bodyQuatW,
      full.bodyLinVelW,
      full.bodyAngVelW,
      full.numBodies
    );
    triggerBlobDownload(bytes, `${fileStem}_beyondmimic.npz`, 'application/octet-stream');
  };

  const handleDownloadCsv = () => {
    if (!trajectory) return;
    const csv = encodeLafonCsv(trajectory);
    triggerBlobDownload(csv, `${fileStem}_lafan.csv`, 'text/csv;charset=utf-8');
  };

  return (
    <section
      id="preview"
      className="border-t border-slate-200/70 bg-slate-50/70 py-8 dark:border-slate-800/80 dark:bg-[#0e121b]"
    >
      <div className="mx-auto max-w-5xl px-4 sm:px-6">
        {/* Section header */}
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900 sm:text-2xl dark:text-white">
              {tr.trajectoryPreview}
            </h2>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {localLabel
                ? `${tr.loadedLocal}: ${localLabel}`
                : motion
                ? lang === 'zh'
                  ? motion.summary_zh
                  : motion.summary
                : ''}
            </p>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setFollowCam((v) => !v)}
              title={tr.followCam}
              className={`rounded-lg p-2 text-xs transition ${
                followCam
                  ? 'bg-blue-50 text-[#2e5bff] dark:bg-blue-500/15 dark:text-blue-300'
                  : 'text-slate-400 hover:bg-slate-200/60 hover:text-slate-700 dark:hover:bg-slate-800'
              }`}
            >
              <Camera className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => setShowTrail((v) => !v)}
              title={tr.showTrail}
              className={`rounded-lg p-2 text-xs transition ${
                showTrail
                  ? 'bg-blue-50 text-[#2e5bff] dark:bg-blue-500/15 dark:text-blue-300'
                  : 'text-slate-400 hover:bg-slate-200/60 hover:text-slate-700 dark:hover:bg-slate-800'
              }`}
            >
              <Spline className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={resetCamera}
              title={tr.resetView}
              className="rounded-lg p-2 text-slate-500 transition hover:bg-slate-200/60 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
            >
              <Eye className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={toggleFullscreen}
              title={tr.expand}
              className="rounded-lg p-2 text-slate-500 transition hover:bg-slate-200/60 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-white"
            >
              {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Main Studio Viewport Card */}
        <div
          ref={stageRef}
          className="mt-4 overflow-hidden rounded-[26px] border border-slate-200/80 bg-white shadow-sm dark:border-slate-800 dark:bg-[#131823]"
        >
          {/* 3D WebGL Canvas Stage */}
          <div className="relative h-[360px] w-full bg-gradient-to-b from-[#edf0f9] via-[#f1f3fb] to-[#e9edf7] sm:h-[430px] dark:from-[#151b2b] dark:via-[#121726] dark:to-[#0f1420]">
            <div ref={canvasHostRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

            {/* Top-left live phase caption */}
            {phaseLabel && (
              <div className="pointer-events-none absolute top-4 left-5 flex items-center gap-2">
                <span className="h-1.5 w-1.5 rounded-full bg-[#2e5bff]" />
                <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                  {phaseLabel}
                </span>
              </div>
            )}

            {/* Loading overlay */}
            {loadingMesh && (
              <div className="absolute inset-0 flex items-center justify-center bg-white/40 backdrop-blur-xs dark:bg-slate-950/40">
                <div className="rounded-full bg-white/90 px-4 py-2 text-xs font-medium text-slate-700 shadow-sm dark:bg-slate-900 dark:text-slate-200">
                  {tr.loading3d}
                </div>
              </div>
            )}

            {/* Bottom-right orbit hint */}
            <div className="pointer-events-none absolute right-5 bottom-3 text-[11px] text-slate-400 dark:text-slate-500">
              {tr.dragToRotate}
            </div>
          </div>

          {/* Transport bar */}
          <div className="flex items-center gap-3.5 border-t border-slate-100 bg-white px-4 py-3 sm:px-5 dark:border-slate-800/90 dark:bg-[#131823]">
            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              aria-label={isPlaying ? tr.pause : tr.play}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-slate-900 text-white transition hover:bg-[#2e5bff] active:scale-95 dark:bg-white dark:text-slate-900 dark:hover:bg-[#2e5bff] dark:hover:text-white"
            >
              {isPlaying ? (
                <Pause className="h-3.5 w-3.5 fill-current" />
              ) : (
                <Play className="ml-0.5 h-3.5 w-3.5 fill-current" />
              )}
            </button>

            <span className="w-11 shrink-0 font-mono text-xs text-slate-500 dark:text-slate-400">
              {currentSec.toFixed(2)} s
            </span>

            <div className="relative flex flex-1 items-center">
              <input
                type="range"
                min={0}
                max={Math.max(0, totalFrames - 1)}
                value={frame}
                onChange={(e) => {
                  setIsPlaying(false);
                  handleSeek(Number(e.target.value));
                }}
                style={{
                  background: `linear-gradient(to right, #2e5bff 0%, #2e5bff ${progressPct}%, ${
                    theme === 'dark' ? '#1e293b' : '#dbe3f5'
                  } ${progressPct}%, ${theme === 'dark' ? '#1e293b' : '#dbe3f5'} 100%)`,
                }}
                className="studio-slider h-1 w-full rounded-full"
              />
            </div>

            <span className="w-11 shrink-0 text-right font-mono text-xs text-slate-400">
              {totalSec.toFixed(2)} s
            </span>

            <button
              type="button"
              onClick={() => setSpeedIdx((i) => (i + 1) % SPEEDS.length)}
              className="w-11 shrink-0 rounded-md py-1 text-center font-mono text-xs font-semibold text-slate-700 transition hover:bg-slate-100 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {speed}×
            </button>

            <button
              type="button"
              onClick={handleRestart}
              title={tr.restart}
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-white"
            >
              <RotateCcw className="h-4 w-4" />
            </button>

            <button
              type="button"
              onClick={() => setTerrainIdx((i) => (i + 1) % TERRAIN_PRESETS.length)}
              title={`${tr.terrain}: ${lang === 'zh' ? terrain.label_zh : terrain.label} · ${terrain.source}`}
              aria-label={`${tr.terrain}: ${lang === 'zh' ? terrain.label_zh : terrain.label}`}
              className="flex shrink-0 items-center gap-1 rounded-lg px-1.5 py-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-white"
            >
              <Mountain className="h-4 w-4" />
              <span className="hidden max-w-24 truncate text-[11px] font-medium sm:inline">
                {lang === 'zh' ? terrain.label_zh : terrain.label}
              </span>
            </button>
          </div>
        </div>

        {/* Metadata Footer + Multi-Format Training Download Bar */}
        <div className="mt-3.5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          {/* Left: Export buttons */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold text-slate-400">{tr.downloadSection}:</span>
            <button
              type="button"
              disabled={!trajectory}
              onClick={handleDownloadSuperMimic}
              className="inline-flex items-center gap-1.5 rounded-full bg-[#2e5bff] px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs shadow-blue-500/20 transition hover:bg-[#234be0] disabled:opacity-40"
            >
              <Download className="h-3.5 w-3.5" />
              {tr.dlSuperMimic}
            </button>
            <button
              type="button"
              disabled={!trajectory || loadingMesh}
              onClick={handleDownloadBeyondMimic}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <Download className="h-3.5 w-3.5" />
              {tr.dlBeyondMimic}
            </button>
            <button
              type="button"
              disabled={!trajectory}
              onClick={handleDownloadCsv}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/90 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <FileCode2 className="h-3.5 w-3.5" />
              {tr.dlCsv}
            </button>
            <button
              type="button"
              onClick={() => setShowCurves((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                showCurves
                  ? 'border-[#2e5bff] bg-blue-50 text-[#2e5bff] dark:bg-blue-500/15 dark:text-blue-300'
                  : 'border-slate-200/90 bg-white text-slate-600 hover:border-slate-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300'
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              {showCurves ? tr.hideCurves : tr.showCurves}
            </button>
            <button
              type="button"
              onClick={() => setShowModelInfo((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1.5 text-xs font-medium transition ${
                showModelInfo
                  ? 'border-slate-400 bg-slate-200/70 text-slate-900 dark:border-slate-500 dark:bg-slate-800 dark:text-white'
                  : 'border-slate-200/90 bg-white text-slate-500 hover:border-slate-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400'
              }`}
            >
              <Info className="h-3.5 w-3.5" />
              {tr.dlMeta}
            </button>
          </div>

          {/* Right: compact metadata */}
          <div className="shrink-0 whitespace-nowrap font-mono text-[11px] text-slate-500 dark:text-slate-400">
            {totalFrames} {tr.frames} · {fps} Hz
            {motion && motion.flight_time_s > 0.02 && (
              <>
                {' '}
                · {motion.flight_time_s.toFixed(2)} s {tr.inFlight}
              </>
            )}
            {motion && (
              <>
                {' '}
                · {tr.maxHeight} {motion.max_root_z.toFixed(2)} m
              </>
            )}
          </div>
        </div>

        {/* Collapsible Synchronized Physics Curves */}
        {showCurves && trajectory && (
          <JointPlots
            trajectory={trajectory}
            currentFrame={frame}
            onSeek={(f) => {
              setIsPlaying(false);
              handleSeek(f);
            }}
            lang={lang}
          />
        )}

        {/* Collapsible Open-Source Robot Model Info */}
        {showModelInfo && (
          <div className="mt-4 rounded-2xl border border-slate-200/80 bg-white p-4 text-xs dark:border-slate-800 dark:bg-[#131823]">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div>
                <div className="font-semibold text-slate-900 dark:text-white">
                  {lang === 'zh' ? manifest.name_zh : manifest.name}
                </div>
                <p className="mt-1 text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? manifest.description_zh : manifest.description}
                </p>
                <div className="mt-2.5 flex flex-wrap gap-2">
                  <a
                    href={manifest.source_repo}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-blue-600 hover:underline dark:bg-slate-800 dark:text-blue-400"
                  >
                    {tr.openSourceModel} ↗
                  </a>
                  <span className="rounded-md bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    License: {manifest.license}
                  </span>
                  <span className="rounded-md bg-slate-100 px-2.5 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                    Root: {manifest.root_body}
                  </span>
                </div>
              </div>
              <div>
                <div className="font-semibold text-slate-700 dark:text-slate-200">
                  {tr.jointOrder} ({manifest.dof} {tr.dofUnit})
                </div>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {manifest.joint_names.map((jn, i) => (
                    <span
                      key={jn}
                      className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                    >
                      {i}:{jn}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
