/**
 * Pure client-side NumPy (.npy / .npz) decoder & encoder + external CSV exporter.
 * Supports canonical SuperMimic / mjlab_research 8-field .npz trajectories and
 * BeyondMimic full-body .npz export right inside the browser.
 */

import { unzipSync, zipSync } from 'fflate';
import type { LoadedTrajectory } from './types';

interface ParsedNpy {
  dtype: string;
  shape: number[];
  data: Float32Array | Float64Array | Int32Array | string[];
}

function parseNpy(bytes: Uint8Array): ParsedNpy {
  // Check magic "\x93NUMPY"
  if (
    bytes.length < 10 ||
    bytes[0] !== 0x93 ||
    bytes[1] !== 0x4e ||
    bytes[2] !== 0x55 ||
    bytes[3] !== 0x4d ||
    bytes[4] !== 0x50 ||
    bytes[5] !== 0x59
  ) {
    throw new Error('Invalid .npy header');
  }

  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen = 0;
  let offset = 0;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    offset = 10;
  } else if (major === 2 || major === 3) {
    headerLen = view.getUint32(8, true);
    offset = 12;
  } else {
    throw new Error(`Unsupported .npy version ${major}`);
  }

  const headerStr = new TextDecoder('utf-8').decode(bytes.subarray(offset, offset + headerLen));
  const dataOffset = offset + headerLen;

  const descrMatch = headerStr.match(/'descr'\s*:\s*'([^']+)'/);
  const shapeMatch = headerStr.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) {
    throw new Error(`Malformed .npy header: ${headerStr}`);
  }
  const dtype = descrMatch[1];
  const shapeParts = shapeMatch[1]
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => Number.parseInt(s, 10));
  const shape = shapeParts.length > 0 ? shapeParts : [1];
  const count = shape.reduce((a, b) => a * b, 1);

  const payload = bytes.subarray(dataOffset);
  // Copy to aligned buffer for typed arrays
  const aligned = new Uint8Array(payload.byteLength);
  aligned.set(payload);

  if (dtype === '<f4' || dtype === 'f4') {
    return { dtype, shape, data: new Float32Array(aligned.buffer, 0, count) };
  }
  if (dtype === '<f8' || dtype === 'f8') {
    return { dtype, shape, data: new Float64Array(aligned.buffer, 0, count) };
  }
  if (dtype === '<i4' || dtype === 'i4') {
    return { dtype, shape, data: new Int32Array(aligned.buffer, 0, count) };
  }
  if (dtype === '<i8' || dtype === 'i8') {
    const dv = new DataView(aligned.buffer);
    const arr = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      arr[i] = Number(dv.getBigInt64(i * 8, true));
    }
    return { dtype, shape, data: arr };
  }
  // Unicode string array <U{N} (UTF-32 LE)
  if (dtype.startsWith('<U') || dtype.startsWith('U')) {
    const charsPerStr = Number.parseInt(dtype.replace(/^<?U/, ''), 10);
    const dv = new DataView(aligned.buffer);
    const out: string[] = [];
    for (let i = 0; i < count; i++) {
      let s = '';
      for (let c = 0; c < charsPerStr; c++) {
        const cp = dv.getUint32((i * charsPerStr + c) * 4, true);
        if (cp === 0) break;
        s += String.fromCodePoint(cp);
      }
      out.push(s);
    }
    return { dtype, shape, data: out };
  }
  // ASCII byte string |S{N}
  if (dtype.startsWith('|S') || dtype.startsWith('S')) {
    const bytesPerStr = Number.parseInt(dtype.replace(/^\|?S/, ''), 10);
    const dec = new TextDecoder('utf-8');
    const out: string[] = [];
    for (let i = 0; i < count; i++) {
      const slice = aligned.subarray(i * bytesPerStr, (i + 1) * bytesPerStr);
      const zeroIdx = slice.indexOf(0);
      out.push(dec.decode(zeroIdx >= 0 ? slice.subarray(0, zeroIdx) : slice));
    }
    return { dtype, shape, data: out };
  }
  throw new Error(`Unsupported .npy dtype: ${dtype}`);
}

function toFloat32(npy: ParsedNpy): Float32Array {
  if (npy.data instanceof Float32Array) return npy.data;
  if (npy.data instanceof Float64Array || npy.data instanceof Int32Array) {
    return Float32Array.from(npy.data);
  }
  throw new Error(`Expected numeric array, got dtype ${npy.dtype}`);
}

function encodeNpyFloat32(arr: Float32Array, shape: number[]): Uint8Array {
  const shapeStr = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  const dict = `{'descr': '<f4', 'fortran_order': False, 'shape': ${shapeStr}, }`;
  const encoder = new TextEncoder();
  const headerRaw = encoder.encode(dict);
  // Pad total (10 + headerLen) to multiple of 64 bytes with spaces + '\n'
  const baseLen = 10 + headerRaw.length + 1;
  const padLen = (64 - (baseLen % 64)) % 64;
  const headerLen = headerRaw.length + padLen + 1;

  const out = new Uint8Array(10 + headerLen + arr.byteLength);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00], 0);
  const dv = new DataView(out.buffer);
  dv.setUint16(8, headerLen, true);
  out.set(headerRaw, 10);
  for (let i = 0; i < padLen; i++) {
    out[10 + headerRaw.length + i] = 0x20;
  }
  out[10 + headerLen - 1] = 0x0a;
  out.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), 10 + headerLen);
  return out;
}

function encodeNpyStrings(strings: string[]): Uint8Array {
  const maxLen = Math.max(1, ...strings.map((s) => s.length));
  const dict = `{'descr': '<U${maxLen}', 'fortran_order': False, 'shape': (${strings.length},), }`;
  const encoder = new TextEncoder();
  const headerRaw = encoder.encode(dict);
  const baseLen = 10 + headerRaw.length + 1;
  const padLen = (64 - (baseLen % 64)) % 64;
  const headerLen = headerRaw.length + padLen + 1;

  const dataBytes = strings.length * maxLen * 4;
  const out = new Uint8Array(10 + headerLen + dataBytes);
  out.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00], 0);
  const dv = new DataView(out.buffer);
  dv.setUint16(8, headerLen, true);
  out.set(headerRaw, 10);
  for (let i = 0; i < padLen; i++) {
    out[10 + headerRaw.length + i] = 0x20;
  }
  out[10 + headerLen - 1] = 0x0a;
  let pos = 10 + headerLen;
  for (const s of strings) {
    for (let c = 0; c < maxLen; c++) {
      const cp = c < s.length ? s.codePointAt(c) ?? 0 : 0;
      dv.setUint32(pos, cp, true);
      pos += 4;
    }
  }
  return out;
}

function finiteDiff(arr: Float32Array, T: number, D: number, dt: number): Float32Array {
  const out = new Float32Array(T * D);
  if (T < 2) return out;
  for (let t = 0; t < T; t++) {
    const tPrev = Math.max(0, t - 1);
    const tNext = Math.min(T - 1, t + 1);
    const span = (tNext - tPrev) * dt;
    for (let d = 0; d < D; d++) {
      out[t * D + d] = (arr[tNext * D + d] - arr[tPrev * D + d]) / span;
    }
  }
  return out;
}

/** Parse a SuperMimic / BeyondMimic / OmniRetarget .npz buffer into LoadedTrajectory. */
export function parseNpzTrajectory(
  npzBytes: Uint8Array,
  fallbackJointNames?: string[]
): LoadedTrajectory {
  const files = unzipSync(npzBytes);
  const get = (key: string): ParsedNpy | null => {
    const raw = files[`${key}.npy`];
    return raw ? parseNpy(raw) : null;
  };

  const fpsNpy = get('fps');
  const fps = fpsNpy ? toFloat32(fpsNpy)[0] : 50.0;
  const dt = 1.0 / Math.max(fps, 1e-3);

  let rootPosW: Float32Array;
  let rootQuatW: Float32Array;
  let rootLinVelW: Float32Array;
  let rootAngVelW: Float32Array;
  let jointPos: Float32Array;
  let jointVel: Float32Array;
  let numFrames = 0;
  let numJoints = 0;

  const rpNpy = get('root_pos_w');
  const bpNpy = get('body_pos_w');
  const qposNpy = get('qpos');

  if (rpNpy) {
    numFrames = rpNpy.shape[0];
    rootPosW = toFloat32(rpNpy);
    rootQuatW = toFloat32(get('root_quat_w')!);
    const jpNpy = get('joint_pos')!;
    numJoints = jpNpy.shape[1];
    jointPos = toFloat32(jpNpy);
    rootLinVelW = get('root_lin_vel_w')
      ? toFloat32(get('root_lin_vel_w')!)
      : finiteDiff(rootPosW, numFrames, 3, dt);
    rootAngVelW = get('root_ang_vel_w')
      ? toFloat32(get('root_ang_vel_w')!)
      : new Float32Array(numFrames * 3);
    jointVel = get('joint_vel')
      ? toFloat32(get('joint_vel')!)
      : finiteDiff(jointPos, numFrames, numJoints, dt);
  } else if (bpNpy) {
    // Legacy BeyondMimic format: extract root (body 0)
    numFrames = bpNpy.shape[0];
    const numBodies = bpNpy.shape[1];
    const bp = toFloat32(bpNpy);
    const bq = toFloat32(get('body_quat_w')!);
    rootPosW = new Float32Array(numFrames * 3);
    rootQuatW = new Float32Array(numFrames * 4);
    for (let t = 0; t < numFrames; t++) {
      rootPosW.set(bp.subarray(t * numBodies * 3, t * numBodies * 3 + 3), t * 3);
      rootQuatW.set(bq.subarray(t * numBodies * 4, t * numBodies * 4 + 4), t * 4);
    }
    const jpNpy = get('joint_pos')!;
    numJoints = jpNpy.shape[1];
    jointPos = toFloat32(jpNpy);
    rootLinVelW = finiteDiff(rootPosW, numFrames, 3, dt);
    rootAngVelW = new Float32Array(numFrames * 3);
    jointVel = get('joint_vel')
      ? toFloat32(get('joint_vel')!)
      : finiteDiff(jointPos, numFrames, numJoints, dt);
  } else if (qposNpy) {
    // OmniRetarget format: qpos = [root_pos(3), root_quat_wxyz(4), joint_pos(J)]
    numFrames = qposNpy.shape[0];
    const width = qposNpy.shape[1];
    numJoints = width - 7;
    const qp = toFloat32(qposNpy);
    rootPosW = new Float32Array(numFrames * 3);
    rootQuatW = new Float32Array(numFrames * 4);
    jointPos = new Float32Array(numFrames * numJoints);
    for (let t = 0; t < numFrames; t++) {
      const off = t * width;
      rootPosW.set(qp.subarray(off, off + 3), t * 3);
      rootQuatW.set(qp.subarray(off + 3, off + 7), t * 4);
      jointPos.set(qp.subarray(off + 7, off + width), t * numJoints);
    }
    rootLinVelW = finiteDiff(rootPosW, numFrames, 3, dt);
    rootAngVelW = new Float32Array(numFrames * 3);
    jointVel = finiteDiff(jointPos, numFrames, numJoints, dt);
  } else {
    throw new Error(
      `Unsupported .npz keys: ${Object.keys(files).join(', ')}. Expected root_pos_w, body_pos_w, or qpos.`
    );
  }

  const jnNpy = get('joint_names');
  let jointNames: string[];
  if (jnNpy && Array.isArray(jnNpy.data)) {
    jointNames = jnNpy.data;
  } else if (fallbackJointNames && fallbackJointNames.length === numJoints) {
    jointNames = [...fallbackJointNames];
  } else {
    jointNames = Array.from({ length: numJoints }, (_, i) => `joint_${i}`);
  }

  return {
    fps,
    numFrames,
    numJoints,
    jointNames,
    rootPosW,
    rootQuatW,
    rootLinVelW,
    rootAngVelW,
    jointPos,
    jointVel,
    rawNpzBytes: npzBytes,
  };
}

/** Parse external CSV: columns [x, y, z, qx, qy, qz, qw, q_0..q_{J-1}]. */
export function parseCsvTrajectory(
  csvText: string,
  jointNames: string[],
  fps = 50.0
): LoadedTrajectory {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));
  const rows = lines.map((l) => l.split(',').map((v) => Number.parseFloat(v.trim())));
  if (rows.length < 2) {
    throw new Error('CSV must contain at least 2 frames');
  }
  const cols = rows[0].length;
  const numJoints = cols - 7;
  if (numJoints <= 0) {
    throw new Error(`Expected >= 8 columns (root 7 + joints), got ${cols}`);
  }
  const T = rows.length;
  const rootPosW = new Float32Array(T * 3);
  const rootQuatW = new Float32Array(T * 4);
  const jointPos = new Float32Array(T * numJoints);
  for (let t = 0; t < T; t++) {
    const r = rows[t];
    rootPosW[t * 3] = r[0];
    rootPosW[t * 3 + 1] = r[1];
    rootPosW[t * 3 + 2] = r[2];
    // CSV xyzw -> wxyz
    rootQuatW[t * 4] = r[6];
    rootQuatW[t * 4 + 1] = r[3];
    rootQuatW[t * 4 + 2] = r[4];
    rootQuatW[t * 4 + 3] = r[5];
    for (let j = 0; j < numJoints; j++) {
      jointPos[t * numJoints + j] = r[7 + j];
    }
  }
  const dt = 1.0 / fps;
  const names =
    jointNames.length === numJoints
      ? [...jointNames]
      : Array.from({ length: numJoints }, (_, i) => `joint_${i}`);
  return {
    fps,
    numFrames: T,
    numJoints,
    jointNames: names,
    rootPosW,
    rootQuatW,
    rootLinVelW: finiteDiff(rootPosW, T, 3, dt),
    rootAngVelW: new Float32Array(T * 3),
    jointPos,
    jointVel: finiteDiff(jointPos, T, numJoints, dt),
  };
}

/** Encode canonical SuperMimic / mjlab_research 8-field .npz bytes. */
export function encodeSuperMimicNpz(traj: LoadedTrajectory): Uint8Array {
  const T = traj.numFrames;
  const J = traj.numJoints;
  return zipSync(
    {
      'fps.npy': encodeNpyFloat32(new Float32Array([traj.fps]), [1]),
      'joint_names.npy': encodeNpyStrings(traj.jointNames),
      'root_pos_w.npy': encodeNpyFloat32(traj.rootPosW, [T, 3]),
      'root_quat_w.npy': encodeNpyFloat32(traj.rootQuatW, [T, 4]),
      'root_lin_vel_w.npy': encodeNpyFloat32(traj.rootLinVelW, [T, 3]),
      'root_ang_vel_w.npy': encodeNpyFloat32(traj.rootAngVelW, [T, 3]),
      'joint_pos.npy': encodeNpyFloat32(traj.jointPos, [T, J]),
      'joint_vel.npy': encodeNpyFloat32(traj.jointVel, [T, J]),
    },
    { level: 6 }
  );
}

/** Encode BeyondMimic / IsaacLab legacy .npz with full-body poses & velocities. */
export function encodeBeyondMimicNpz(
  traj: LoadedTrajectory,
  bodyPosW: Float32Array,
  bodyQuatW: Float32Array,
  bodyLinVelW: Float32Array,
  bodyAngVelW: Float32Array,
  numBodies: number
): Uint8Array {
  const T = traj.numFrames;
  const J = traj.numJoints;
  return zipSync(
    {
      'fps.npy': encodeNpyFloat32(new Float32Array([traj.fps]), [1]),
      'joint_names.npy': encodeNpyStrings(traj.jointNames),
      'joint_pos.npy': encodeNpyFloat32(traj.jointPos, [T, J]),
      'joint_vel.npy': encodeNpyFloat32(traj.jointVel, [T, J]),
      'body_pos_w.npy': encodeNpyFloat32(bodyPosW, [T, numBodies, 3]),
      'body_quat_w.npy': encodeNpyFloat32(bodyQuatW, [T, numBodies, 4]),
      'body_lin_vel_w.npy': encodeNpyFloat32(bodyLinVelW, [T, numBodies, 3]),
      'body_ang_vel_w.npy': encodeNpyFloat32(bodyAngVelW, [T, numBodies, 3]),
    },
    { level: 6 }
  );
}

/** Export external CSV: [x, y, z, qx, qy, qz, qw, q_0..q_{J-1}]. */
export function encodeLafonCsv(traj: LoadedTrajectory): string {
  const lines: string[] = [];
  const T = traj.numFrames;
  const J = traj.numJoints;
  for (let t = 0; t < T; t++) {
    const row: string[] = [
      traj.rootPosW[t * 3].toFixed(6),
      traj.rootPosW[t * 3 + 1].toFixed(6),
      traj.rootPosW[t * 3 + 2].toFixed(6),
      // wxyz -> xyzw for CSV convention
      traj.rootQuatW[t * 4 + 1].toFixed(6),
      traj.rootQuatW[t * 4 + 2].toFixed(6),
      traj.rootQuatW[t * 4 + 3].toFixed(6),
      traj.rootQuatW[t * 4].toFixed(6),
    ];
    for (let j = 0; j < J; j++) {
      row.push(traj.jointPos[t * J + j].toFixed(6));
    }
    lines.push(row.join(','));
  }
  return lines.join('\n') + '\n';
}

export function triggerBlobDownload(data: Uint8Array | string, filename: string, mime: string): void {
  const part: BlobPart =
    typeof data === 'string'
      ? data
      : new Uint8Array(data).buffer;
  const blob = new Blob([part], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
