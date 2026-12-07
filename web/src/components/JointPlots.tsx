import { useMemo } from 'react';
import type { Lang, LoadedTrajectory } from '../engine/types';
import { t } from '../i18n/dict';

interface JointPlotsProps {
  trajectory: LoadedTrajectory;
  currentFrame: number;
  onSeek: (frame: number) => void;
  lang: Lang;
}

/**
 * Compute gimbal-lock-free continuous pitch (deg) and lateral bank roll (deg).
 * Integrates incremental body-Y rotation from relative quaternions so 360°
 * backflips / frontflips plot smoothly (0° -> ±360°) without ±90° Euler spikes.
 */
function computeContinuousPitchRollDeg(
  rootQuatW: Float32Array,
  numFrames: number
): { pitchVals: number[]; rollVals: number[] } {
  const pitchVals: number[] = new Array(numFrames);
  const rollVals: number[] = new Array(numFrames);
  if (numFrames === 0) return { pitchVals, rollVals };

  const radToDeg = 180 / Math.PI;
  const w0 = rootQuatW[0];
  const x0 = rootQuatW[1];
  const y0 = rootQuatW[2];
  const z0 = rootQuatW[3];
  // Initial sagittal pitch from body forward Z component and up Z component
  const bxZ0 = 2 * (x0 * z0 - w0 * y0);
  const bzZ0 = 1 - 2 * (x0 * x0 + y0 * y0);
  let cumPitchRad = Math.atan2(-bxZ0, bzZ0);

  for (let i = 0; i < numFrames; i++) {
    const w = rootQuatW[i * 4];
    const x = rootQuatW[i * 4 + 1];
    const y = rootQuatW[i * 4 + 2];
    const z = rootQuatW[i * 4 + 3];

    if (i > 0) {
      const pw = rootQuatW[(i - 1) * 4];
      const px = rootQuatW[(i - 1) * 4 + 1];
      const py = rootQuatW[(i - 1) * 4 + 2];
      const pz = rootQuatW[(i - 1) * 4 + 3];
      // q_rel = conj(q_prev) * q_curr (rotation in previous body frame)
      let rw = pw * w + px * x + py * y + pz * z;
      let rx = pw * x - px * w - py * z + pz * y;
      let ry = pw * y + px * z - py * w - pz * x;
      let rz = pw * z - px * y + py * x - pz * w;
      if (rw < 0) {
        rw = -rw;
        rx = -rx;
        ry = -ry;
        rz = -rz;
      }
      const vNorm = Math.hypot(rx, ry, rz);
      if (vNorm > 1e-8) {
        const angle = 2 * Math.atan2(vNorm, Math.min(1, rw));
        cumPitchRad += angle * (ry / vNorm);
      }
    }

    // Lateral bank roll = elevation of body +Y axis above horizontal (gimbal-lock free in flips)
    const byZ = Math.max(-1, Math.min(1, 2 * (y * z + w * x)));
    pitchVals[i] = cumPitchRad * radToDeg;
    rollVals[i] = Math.asin(byZ) * radToDeg;
  }

  return { pitchVals, rollVals };
}

function SparkChart({
  title,
  series,
  currentFrame,
  totalFrames,
  onSeek,
  unit,
}: {
  title: string;
  series: { name: string; color: string; values: number[] }[];
  currentFrame: number;
  totalFrames: number;
  onSeek: (frame: number) => void;
  unit: string;
}) {
  const W = 340;
  const H = 112;
  const padL = 34;
  const padR = 10;
  const padT = 10;
  const padB = 16;

  let minV = Infinity;
  let maxV = -Infinity;
  for (const s of series) {
    for (const v of s.values) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  if (!Number.isFinite(minV) || Math.abs(maxV - minV) < 1e-4) {
    minV = (Number.isFinite(minV) ? minV : 0) - 0.5;
    maxV = minV + 1.0;
  } else {
    const margin = (maxV - minV) * 0.1;
    minV -= margin;
    maxV += margin;
  }

  const xOf = (i: number) =>
    padL + (totalFrames > 1 ? (i / (totalFrames - 1)) * (W - padL - padR) : 0);
  const yOf = (v: number) => padT + ((maxV - v) / (maxV - minV)) * (H - padT - padB);

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const u = Math.max(0, Math.min(1, (relX - padL) / (W - padL - padR)));
    onSeek(Math.round(u * (totalFrames - 1)));
  };

  const cursorX = xOf(currentFrame);

  return (
    <div className="rounded-xl border border-slate-200/80 bg-white p-3 dark:border-slate-800 dark:bg-[#0f1420]">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
          {title}
        </span>
        <div className="flex flex-wrap items-center gap-2 text-[10px]">
          {series.map((s) => (
            <span key={s.name} className="inline-flex items-center gap-1 text-slate-500 dark:text-slate-400">
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: s.color }} />
              {s.name}:{' '}
              <strong className="font-mono text-slate-800 dark:text-slate-100">
                {(s.values[currentFrame] ?? 0).toFixed(2)}
                {unit}
              </strong>
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        onClick={handleClick}
        className="h-28 w-full cursor-crosshair select-none"
      >
        {/* Horizontal guide lines */}
        {[0, 0.5, 1].map((g) => {
          const val = maxV - g * (maxV - minV);
          const y = yOf(val);
          return (
            <g key={g}>
              <line
                x1={padL}
                x2={W - padR}
                y1={y}
                y2={y}
                stroke="currentColor"
                className="text-slate-200 dark:text-slate-800"
                strokeDasharray="2 3"
              />
              <text
                x={padL - 4}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[8.5px]"
              >
                {val.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* Data lines */}
        {series.map((s) => {
          const d = s.values
            .map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={s.name}
              d={d}
              fill="none"
              stroke={s.color}
              strokeWidth={1.7}
              strokeLinejoin="round"
            />
          );
        })}

        {/* Live playback cursor */}
        <line
          x1={cursorX}
          x2={cursorX}
          y1={padT}
          y2={H - padB}
          stroke="#2e5bff"
          strokeWidth={1.4}
        />
        {series.map((s) => (
          <circle
            key={s.name}
            cx={cursorX}
            cy={yOf(s.values[currentFrame] ?? 0)}
            r={2.8}
            fill={s.color}
          />
        ))}
      </svg>
    </div>
  );
}

export function JointPlots({ trajectory, currentFrame, onSeek, lang }: JointPlotsProps) {
  const tr = t(lang);

  const computed = useMemo(() => {
    const T = trajectory.numFrames;
    const J = trajectory.numJoints;
    const zVals: number[] = new Array(T);
    for (let i = 0; i < T; i++) {
      zVals[i] = trajectory.rootPosW[i * 3 + 2];
    }
    const { pitchVals, rollVals } = computeContinuousPitchRollDeg(trajectory.rootQuatW, T);

    // Pick top-3 most active non-wheel joints by variance
    const variances: { j: number; score: number }[] = [];
    for (let j = 0; j < J; j++) {
      const name = trajectory.jointNames[j] ?? '';
      if (name.toLowerCase().includes('wheel')) continue;
      let mean = 0;
      for (let i = 0; i < T; i++) mean += trajectory.jointPos[i * J + j];
      mean /= Math.max(T, 1);
      let v = 0;
      for (let i = 0; i < T; i++) {
        const d = trajectory.jointPos[i * J + j] - mean;
        v += d * d;
      }
      variances.push({ j, score: v });
    }
    variances.sort((a, b) => b.score - a.score);
    const palette = ['#2e5bff', '#10b981', '#f59e0b'];
    const jointSeries = variances.slice(0, 3).map(({ j }, idx) => {
      const vals: number[] = new Array(T);
      for (let i = 0; i < T; i++) vals[i] = trajectory.jointPos[i * J + j];
      const shortName = (trajectory.jointNames[j] ?? `J${j}`)
        .replace(/_Joint$/i, '')
        .replace(/_joint$/i, '');
      return { name: shortName, color: palette[idx], values: vals };
    });

    return { zVals, pitchVals, rollVals, jointSeries };
  }, [trajectory]);

  return (
    <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
      <SparkChart
        title={tr.baseHeightCurve}
        series={[{ name: 'z', color: '#2e5bff', values: computed.zVals }]}
        currentFrame={currentFrame}
        totalFrames={trajectory.numFrames}
        onSeek={onSeek}
        unit="m"
      />
      <SparkChart
        title={tr.pitchRollCurve}
        series={[
          { name: 'pitch', color: '#8b5cf6', values: computed.pitchVals },
          { name: 'roll', color: '#06b6d4', values: computed.rollVals },
        ]}
        currentFrame={currentFrame}
        totalFrames={trajectory.numFrames}
        onSeek={onSeek}
        unit="°"
      />
      <SparkChart
        title={tr.jointPosCurve}
        series={computed.jointSeries}
        currentFrame={currentFrame}
        totalFrames={trajectory.numFrames}
        onSeek={onSeek}
        unit=""
      />
    </div>
  );
}
