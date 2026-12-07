import { ArrowRight, ChevronDown } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import type {
  Lang,
  LoadedTrajectory,
  MotionEntry,
  RobotCatalog,
  RobotManifest,
  Theme,
} from '../engine/types';
import { t } from '../i18n/dict';
import { ComposerBanner3D } from './ComposerBanner3D';

interface MotionComposerProps {
  manifest: RobotManifest;
  catalog: RobotCatalog;
  baseUrl: string;
  activeMotion: MotionEntry | null;
  previewTrajectory: LoadedTrajectory | null;
  onSelectMotion: (motion: MotionEntry, scrollToPlayer?: boolean) => void;
  onOpenCatalog: () => void;
  lang: Lang;
  theme: Theme;
}

export function MotionComposer({
  manifest,
  catalog,
  baseUrl,
  activeMotion,
  previewTrajectory,
  onSelectMotion,
  onOpenCatalog,
  lang,
  theme,
}: MotionComposerProps) {
  const tr = t(lang);
  const schema = catalog.composer_schema;

  const [startPose, setStartPose] = useState<string>(
    activeMotion?.composer?.start ?? schema?.start_poses[0]?.id ?? 'stand'
  );
  const [motionType, setMotionType] = useState<string>(
    activeMotion?.composer?.motion ?? schema?.motions[0]?.id ?? 'flip'
  );
  const [variant, setVariant] = useState<string>(
    activeMotion?.composer?.variant ?? schema?.motions[0]?.variants[0]?.id ?? 'standard'
  );
  const [endPose, setEndPose] = useState<string>(
    activeMotion?.composer?.end ?? schema?.end_poses[0]?.id ?? 'stand'
  );

  // Reset composer state cleanly when switching robots
  useEffect(() => {
    const first = catalog.motions[0];
    if (first?.composer) {
      setStartPose(first.composer.start);
      setMotionType(first.composer.motion);
      setVariant(first.composer.variant);
      setEndPose(first.composer.end);
    } else if (schema) {
      setStartPose(schema.start_poses[0]?.id ?? 'stand');
      setMotionType(schema.motions[0]?.id ?? 'transition');
      setVariant(schema.motions[0]?.variants[0]?.id ?? 'standard');
      setEndPose(schema.end_poses[0]?.id ?? 'stand');
    }
  }, [catalog.robot_id, catalog.motions, schema]);

  const activeMotionDef = useMemo(
    () => schema?.motions.find((m) => m.id === motionType) ?? schema?.motions[0],
    [schema, motionType]
  );

  // Only surface variants that actually exist for the selected start/end pose pair.
  const availableVariants = useMemo(() => {
    if (!activeMotionDef) return [];
    const ids = new Set(
      catalog.motions
        .filter(
          (m) =>
            m.composer &&
            m.composer.start === startPose &&
            m.composer.motion === motionType &&
            m.composer.end === endPose
        )
        .map((m) => m.composer!.variant)
    );
    return activeMotionDef.variants.filter((v) => ids.has(v.id));
  }, [activeMotionDef, catalog.motions, startPose, motionType, endPose]);

  const displayVariants =
    availableVariants.length > 0 ? availableVariants : activeMotionDef?.variants ?? [];

  useEffect(() => {
    if (availableVariants.length > 0 && !availableVariants.some((v) => v.id === variant)) {
      setVariant(availableVariants[0].id);
    }
  }, [availableVariants, variant]);

  // Resolve exact matching motion (or best fallback within chosen motionType)
  const matchedMotion = useMemo(() => {
    const exact = catalog.motions.find(
      (m) =>
        m.composer &&
        m.composer.start === startPose &&
        m.composer.motion === motionType &&
        m.composer.variant === variant &&
        m.composer.end === endPose
    );
    if (exact) return { motion: exact, isExact: true };
    const byTypeVariant = catalog.motions.find(
      (m) => m.composer && m.composer.motion === motionType && m.composer.variant === variant
    );
    if (byTypeVariant) return { motion: byTypeVariant, isExact: false };
    const byType = catalog.motions.find((m) => m.composer && m.composer.motion === motionType);
    if (byType) return { motion: byType, isExact: false };
    return { motion: catalog.motions[0] ?? null, isExact: false };
  }, [catalog.motions, startPose, motionType, variant, endPose]);

  const handleMotionTypeChange = (nextType: string) => {
    setMotionType(nextType);
    const def = schema?.motions.find((m) => m.id === nextType);
    if (!def) return;
    const forPoses = catalog.motions.filter(
      (m) =>
        m.composer &&
        m.composer.motion === nextType &&
        m.composer.start === startPose &&
        m.composer.end === endPose
    );
    if (forPoses.length > 0 && forPoses[0].composer) {
      setVariant(forPoses[0].composer.variant);
      return;
    }
    const firstVariant = def.variants[0]?.id;
    if (firstVariant) {
      setVariant(firstVariant);
      const candidates = catalog.motions.filter(
        (m) => m.composer?.motion === nextType && m.composer?.variant === firstVariant
      );
      if (candidates.length >= 1 && candidates[0].composer) {
        setStartPose(candidates[0].composer.start);
        setEndPose(candidates[0].composer.end);
      }
    }
  };

  const handleVariantChange = (nextVariant: string) => {
    setVariant(nextVariant);
    const exactCur = catalog.motions.find(
      (m) =>
        m.composer &&
        m.composer.start === startPose &&
        m.composer.motion === motionType &&
        m.composer.variant === nextVariant &&
        m.composer.end === endPose
    );
    if (!exactCur) {
      const candidates = catalog.motions.filter(
        (m) => m.composer?.motion === motionType && m.composer?.variant === nextVariant
      );
      if (candidates.length >= 1 && candidates[0].composer) {
        setStartPose(candidates[0].composer.start);
        setEndPose(candidates[0].composer.end);
      }
    }
  };

  const handlePreviewClick = () => {
    if (matchedMotion.motion) {
      onSelectMotion(matchedMotion.motion, true);
    }
  };

  // Sync banner preview smoothly when selection matches an existing motion
  useEffect(() => {
    if (matchedMotion.motion && matchedMotion.motion.id !== activeMotion?.id) {
      onSelectMotion(matchedMotion.motion, false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [matchedMotion.motion?.id]);

  if (!schema) return null;

  return (
    <section id="composition" className="mx-auto max-w-5xl px-4 pt-8 pb-6 sm:px-6 sm:pt-11">
      {/* Hero heading */}
      <div className="text-center">
        <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-[42px] sm:leading-tight dark:text-white">
          {tr.studioTitle}
        </h1>
        <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
          {lang === 'zh' ? manifest.name_zh : manifest.name}
          <span className="mx-2 text-slate-300 dark:text-slate-600">·</span>
          {manifest.dof} {tr.dofUnit}
          <span className="mx-2 text-slate-300 dark:text-slate-600">·</span>
          {catalog.motions.length} {tr.trajectoriesAvailable}
        </p>
      </div>

      {/* 3-Panel live 3D schematic banner */}
      <div className="mt-7">
        <ComposerBanner3D
          manifest={manifest}
          baseUrl={baseUrl}
          motion={matchedMotion.motion}
          trajectory={
            matchedMotion.motion?.id === activeMotion?.id ? previewTrajectory : null
          }
          theme={theme}
        />
      </div>

      {/* 3-Column Combinatorial Selector */}
      <div className="mt-6 grid grid-cols-1 gap-6 sm:grid-cols-3 sm:gap-4">
        {/* Start pose */}
        <div className="flex flex-col items-center">
          <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
            {tr.startPose}
          </span>
          <div className="mt-2.5 inline-flex flex-wrap justify-center gap-1 rounded-full bg-slate-200/75 p-1 dark:bg-slate-800/80">
            {schema.start_poses.map((p) => {
              const selected = startPose === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setStartPose(p.id)}
                  className={`rounded-full px-3.5 py-1 text-xs font-medium transition ${
                    selected
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {lang === 'zh' ? p.label_zh : p.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Center Motion dropdown + sub-variants */}
        <div className="flex flex-col items-center">
          <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
            {tr.motion}
          </span>
          <div className="relative mt-2.5">
            <select
              value={motionType}
              onChange={(e) => handleMotionTypeChange(e.target.value)}
              className="appearance-none rounded-full bg-slate-200/75 py-1.5 pr-8 pl-4 text-xs font-semibold text-slate-900 outline-none transition hover:bg-slate-200 focus:ring-2 focus:ring-[#2e5bff]/40 dark:bg-slate-800 dark:text-white dark:hover:bg-slate-700"
            >
              {schema.motions.map((m) => (
                <option key={m.id} value={m.id}>
                  {lang === 'zh' ? m.label_zh : m.label}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          </div>

          {displayVariants.length > 0 && (
            <div className="mt-2.5 flex flex-wrap items-center justify-center gap-3 text-xs">
              {displayVariants.map((v) => {
                const isSelected = variant === v.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                  onClick={() => handleVariantChange(v.id)}
                    className={`transition ${
                      isSelected
                        ? 'font-semibold text-[#2e5bff] dark:text-blue-400'
                        : 'text-slate-400 hover:text-slate-700 dark:hover:text-slate-200'
                    }`}
                  >
                    {lang === 'zh' ? v.label_zh : v.label}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* End pose */}
        <div className="flex flex-col items-center">
          <span className="text-xs font-semibold text-slate-800 dark:text-slate-200">
            {tr.endPose}
          </span>
          <div className="mt-2.5 inline-flex flex-wrap justify-center gap-1 rounded-full bg-slate-200/75 p-1 dark:bg-slate-800/80">
            {schema.end_poses.map((p) => {
              const selected = endPose === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setEndPose(p.id)}
                  className={`rounded-full px-3.5 py-1 text-xs font-medium transition ${
                    selected
                      ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
                      : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                  }`}
                >
                  {lang === 'zh' ? p.label_zh : p.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Primary blue pill CTA button + live summary */}
      <div className="mt-7 flex flex-col items-center">
        <button
          type="button"
          onClick={handlePreviewClick}
          className="inline-flex items-center gap-2 rounded-full bg-[#2e5bff] px-7 py-2.5 text-sm font-semibold text-white shadow-md shadow-blue-600/25 transition hover:bg-[#234be0] active:scale-[0.98]"
        >
          <span>{tr.previewMotion}</span>
          <ArrowRight className="h-4 w-4" />
        </button>

        {matchedMotion.motion && (
          <p className="mt-3 max-w-2xl text-center text-xs text-slate-500 dark:text-slate-400">
            {lang === 'zh' ? matchedMotion.motion.summary_zh : matchedMotion.motion.summary}
          </p>
        )}

        {!matchedMotion.isExact && (
          <div className="mt-2 flex items-center gap-2 text-[11px] text-amber-600 dark:text-amber-400">
            <span>{tr.noMotionMatch}</span>
            <button
              type="button"
              onClick={onOpenCatalog}
              className="underline hover:opacity-80"
            >
              {tr.viewInCatalog}
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
