/**
 * Procedural terrain meshes for the trajectory player.
 *
 * The heightfields follow the open-source mjlab / IsaacLab terrain definitions
 * (wave, random-uniform, pyramid slope) and TRON 1's rough-terrain curriculum.
 * They are generated locally so switching terrain never needs a network fetch.
 * The patches are visual only: playback remains the recorded MuJoCo reference.
 */

import * as THREE from 'three';

export type TerrainId = 'flat' | 'wave' | 'rough' | 'boxes' | 'stairs' | 'slope' | 'mixed';

export interface TerrainPreset {
  id: TerrainId;
  label: string;
  label_zh: string;
  source: string;
}

export const TERRAIN_PRESETS: TerrainPreset[] = [
  { id: 'flat', label: 'Flat', label_zh: '平地', source: 'MeshPlaneTerrain' },
  { id: 'wave', label: 'Waves', label_zh: '波浪', source: 'HfWaveTerrain' },
  { id: 'rough', label: 'Random rough', label_zh: '随机起伏', source: 'HfRandomUniformTerrain' },
  { id: 'boxes', label: 'Random boxes', label_zh: '随机箱块', source: 'MeshRandomGridTerrain' },
  { id: 'stairs', label: 'Pyramid stairs', label_zh: '金字塔台阶', source: 'MeshPyramidStairsTerrain' },
  { id: 'slope', label: 'Pyramid slope', label_zh: '金字塔斜坡', source: 'HfPyramidSlopedTerrain' },
  { id: 'mixed', label: 'TRON rough mix', label_zh: 'TRON 混合地形', source: 'TRON 1 BLIND_ROUGH_TERRAINS' },
];

const SIZE = 24;
const HALF = SIZE / 2;
const GRID = 160;

// Small deterministic PRNG so each preset always looks the same.
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fade(t: number) {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function perlinNoise(seed: number) {
  const rand = mulberry32(seed);
  const perm = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const p = [...perm, ...perm];
  const grad = (h: number, x: number, y: number) => {
    switch (h & 3) {
      case 0: return x + y;
      case 1: return x - y;
      case 2: return -x + y;
      default: return -x - y;
    }
  };
  return (x: number, y: number) => {
    const xi = Math.floor(x) & 255;
    const yi = Math.floor(y) & 255;
    const xf = x - Math.floor(x);
    const yf = y - Math.floor(y);
    const u = fade(xf);
    const v = fade(yf);
    const n00 = grad(p[p[xi] + yi], xf, yf);
    const n01 = grad(p[p[xi] + yi + 1], xf, yf - 1);
    const n10 = grad(p[p[xi + 1] + yi], xf - 1, yf);
    const n11 = grad(p[p[xi + 1] + yi + 1], xf - 1, yf - 1);
    const x1 = n00 + u * (n10 - n00);
    const x2 = n01 + u * (n11 - n01);
    return x1 + v * (x2 - x1);
  };
}

const noiseCache = new Map<string, (x: number, y: number) => number>();

function fractalNoise(seed: number, octaves = 4, scale = 1) {
  const key = `${seed}:${octaves}:${scale}`;
  const cached = noiseCache.get(key);
  if (cached) return cached;
  const perlin = perlinNoise(seed);
  const fn = (x: number, y: number) => {
    let amplitude = 1;
    let frequency = scale;
    let total = 0;
    let norm = 0;
    for (let o = 0; o < octaves; o += 1) {
      total += amplitude * perlin(x * frequency, y * frequency);
      norm += amplitude;
      amplitude *= 0.5;
      frequency *= 2;
    }
    return total / norm;
  };
  noiseCache.set(key, fn);
  return fn;
}

function heightAt(id: TerrainId, x: number, y: number): number {
  const r = Math.hypot(x, y);
  // Keep the spawn area and the first two metres of travel visually calm.
  const blend = THREE.MathUtils.smoothstep(r, 0.35, 2.2);

  if (id === 'flat') return 0;

  if (id === 'wave') {
    const envelope = Math.exp(-((r / 6.2) ** 2));
    return (0.075 * Math.sin(2.1 * x + 0.8 * y) + 0.035 * Math.sin(3.4 * x - 1.7 * y)) *
      Math.cos(1.4 * y) * envelope * blend;
  }

  if (id === 'rough') {
    const noise = fractalNoise(42, 4, 0.55);
    return 0.17 * noise(x * 0.9, y * 0.9) * Math.exp(-((r / 7.0) ** 2)) * blend;
  }

  if (id === 'boxes') {
    const cell = 0.7;
    const ix = Math.floor(x / cell);
    const iy = Math.floor(y / cell);
    const rand = mulberry32(ix * 73856093 ^ iy * 19349663 ^ 0x9e3779b9);
    const h = (rand() - 0.5) * 0.26;
    const edge = Math.min(Math.abs(x - ix * cell - cell / 2), Math.abs(y - iy * cell - cell / 2));
    const inCell = edge < cell / 2 - 0.07;
    return inCell ? h * Math.exp(-((r / 6.8) ** 2)) * blend : 0;
  }

  if (id === 'stairs') {
    // Concentric stepped rings, adapted from mjlab BoxPyramidStairsTerrainCfg.
    // The centre stays at floor level so the spawn pose and camera stay calm;
    // each square ring rises by one 22 cm step.
    const step = 0.22;
    const ring = Math.floor(Math.max(Math.abs(x), Math.abs(y)) / 0.8);
    const h = Math.min(4, ring) * step;
    const edge = 1 - THREE.MathUtils.smoothstep(r, 6.2, 8.0);
    return h * edge * blend;
  }

  if (id === 'slope') {
    // Pyramid slope with a flat centre, from HfPyramidSlopedTerrainCfg.
    const top = 1.6;
    const h = 0.52 * Math.max(0, Math.min(Math.abs(x), Math.abs(y)) - top) / (HALF - top);
    return h * blend;
  }

  // TRON 1 BLIND_ROUGH_TERRAINS: waves + random boxes + random rough.
  const wave = 0.08 * Math.sin(2.2 * x) * Math.cos(1.6 * y);
  const noise = fractalNoise(7, 4, 0.7)(x, y) * 0.11;
  const ix = Math.floor(x / 0.9);
  const iy = Math.floor(y / 0.9);
  const rand = mulberry32(ix * 83492791 ^ iy * 2971215073);
  const box = rand() > 0.68 ? (rand() - 0.5) * 0.2 : 0;
  const envelope = Math.exp(-((r / 7.4) ** 2));
  return (wave + noise + box) * envelope * blend;
}

function heightColor(h: number, mixed: boolean) {
  const t = THREE.MathUtils.clamp(h / 0.4, -1, 1);
  const color = new THREE.Color();
  if (mixed) {
    color.setHSL(0.31 - 0.16 * t, 0.3 + 0.2 * Math.abs(t), 0.54 - 0.14 * t);
  } else {
    color.setHSL(0.33 - 0.24 * t, 0.3 + 0.18 * Math.abs(t), 0.56 - 0.15 * t);
  }
  return color;
}

export interface TerrainBuild {
  mesh: THREE.Mesh;
  dispose: () => void;
}

export function buildTerrain(id: TerrainId, dark = false): TerrainBuild {
  const geometry = new THREE.PlaneGeometry(SIZE, SIZE, GRID, GRID);
  geometry.rotateX(-Math.PI / 2);

  const position = geometry.attributes.position as THREE.BufferAttribute;
  const colors = new Float32Array(position.count * 3);
  for (let i = 0; i < position.count; i += 1) {
    const x = position.getX(i);
    const y = position.getZ(i);
    const h = heightAt(id, x, y);
    position.setY(i, h);
    const c = heightColor(h, id === 'mixed');
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  position.needsUpdate = true;
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.9,
    metalness: 0.02,
    side: THREE.DoubleSide,
    flatShading: true,
  });
  material.color.set(dark ? 0x8f959d : 0xffffff);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  mesh.castShadow = false;

  return {
    mesh,
    dispose: () => {
      geometry.dispose();
      material.dispose();
    },
  };
}

/** Approximate terrain height, used for placing the robot on the surface. */
export function terrainHeightAt(id: TerrainId, x: number, y: number): number {
  return heightAt(id, x, y);
}
