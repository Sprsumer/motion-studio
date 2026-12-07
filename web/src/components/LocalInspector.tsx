import { AlertTriangle, CheckCircle2, FileUp, X } from 'lucide-react';
import { useRef, useState } from 'react';
import { parseCsvTrajectory, parseNpzTrajectory } from '../engine/npzCodec';
import type { Lang, LoadedTrajectory, RobotManifest } from '../engine/types';
import { t } from '../i18n/dict';

interface LocalInspectorProps {
  manifest: RobotManifest;
  localLabel: string | null;
  localTraj: LoadedTrajectory | null;
  onLoadLocal: (traj: LoadedTrajectory, filename: string) => void;
  onClearLocal: () => void;
  lang: Lang;
}

export function LocalInspector({
  manifest,
  localLabel,
  localTraj,
  onLoadLocal,
  onClearLocal,
  lang,
}: LocalInspectorProps) {
  const tr = t(lang);
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setError(null);
    try {
      if (file.name.toLowerCase().endsWith('.npz')) {
        const buf = new Uint8Array(await file.arrayBuffer());
        const parsed = parseNpzTrajectory(buf, manifest.joint_names);
        onLoadLocal(parsed, file.name);
      } else if (file.name.toLowerCase().endsWith('.csv')) {
        const text = await file.text();
        const parsed = parseCsvTrajectory(text, manifest.joint_names, 50.0);
        onLoadLocal(parsed, file.name);
      } else {
        setError(lang === 'zh' ? '仅支持 .npz 或 .csv 格式轨迹文件' : 'Only .npz and .csv files are supported');
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const dofMatch = localTraj ? localTraj.numJoints === manifest.dof : true;

  return (
    <section className="mx-auto max-w-5xl px-4 pt-8 pb-4 sm:px-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            {tr.inspectorTitle}
          </h2>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-slate-500 dark:text-slate-400">
            {tr.inspectorSubtitle}
          </p>
        </div>

        {localLabel && (
          <button
            type="button"
            onClick={onClearLocal}
            className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
          >
            <X className="h-3.5 w-3.5" />
            {tr.clearLocal}
          </button>
        )}
      </div>

      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files[0];
          if (f) void handleFile(f);
        }}
        className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-9 text-center transition ${
          dragging
            ? 'border-[#2e5bff] bg-blue-50/70 dark:bg-blue-500/10'
            : 'border-slate-300/90 bg-white hover:border-[#2e5bff]/70 hover:bg-slate-50/60 dark:border-slate-700 dark:bg-[#131823] dark:hover:border-blue-500/60'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".npz,.csv"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleFile(f);
          }}
        />
        <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-50 text-[#2e5bff] dark:bg-blue-500/15 dark:text-blue-400">
          <FileUp className="h-5 w-5" />
        </div>
        <p className="mt-3 text-sm font-semibold text-slate-800 dark:text-slate-100">
          {tr.dropzoneText}
        </p>
        <p className="mt-1 text-xs text-slate-400">{tr.dropzoneHint}</p>
      </div>

      {error && (
        <div className="mt-3 rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {localTraj && localLabel && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-white px-4 py-2.5 text-xs dark:border-slate-800 dark:bg-[#131823]">
          <div className="flex items-center gap-2">
            {dofMatch ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-500" />
            ) : (
              <AlertTriangle className="h-4 w-4 text-amber-500" />
            )}
            <span className="font-semibold text-slate-800 dark:text-slate-100">{localLabel}</span>
            <span className="text-slate-400">·</span>
            <span className={dofMatch ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'}>
              {dofMatch ? tr.schemaValid : tr.schemaWarn}
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            {localTraj.numFrames} {tr.frames} · {localTraj.fps} Hz · {localTraj.numJoints} {tr.dofUnit}
          </span>
        </div>
      )}
    </section>
  );
}
