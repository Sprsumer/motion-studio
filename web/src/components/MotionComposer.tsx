import { ArrowRight, ChevronDown } from 'lucide-react';
import { useEffect, useId, useMemo, useState } from 'react';
import type {
  ComposerPoseGroup,
  ComposerPoseOption,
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
  onSelectMotion: (motion: MotionEntry | null, scrollToPlayer?: boolean) => void;
  onOpenCatalog: () => void;
  lang: Lang;
  theme: Theme;
}

const poseOptionsClass = 'inline-flex flex-wrap justify-center gap-1 rounded-2xl bg-slate-200/75 p-1 dark:bg-slate-800/80';

function optionLabel(option: ComposerPoseOption, lang: Lang) {
  return lang === 'zh' ? option.label_zh : option.label;
}

function PoseSelector({ title, poses, groups, value, onChange, lang }: {
  title: string;
  poses: ComposerPoseOption[];
  groups?: ComposerPoseGroup[];
  value: string;
  onChange: (value: string) => void;
  lang: Lang;
}) {
  const titleId = useId();
  const selectedGroup = groups?.find((group) => group.pose_ids.includes(value));
  const visiblePoses = selectedGroup
    ? poses.filter((pose) => selectedGroup.pose_ids.includes(pose.id))
    : poses;

  const renderButton = (option: ComposerPoseOption, selected: boolean, onClick: () => void) => (
    <button
      key={option.id}
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      className={`rounded-full px-3.5 py-1 text-xs font-medium transition ${
        selected
          ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-white'
          : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
      }`}
    >
      {optionLabel(option, lang)}
    </button>
  );

  return (
    <div role="group" aria-labelledby={titleId} className="flex flex-col items-center gap-2">
      <span id={titleId} className="text-xs font-semibold text-slate-800 dark:text-slate-200">
        {title}
      </span>
      {selectedGroup && (
        <div className={poseOptionsClass}>
          {groups?.map((group) => {
            const firstPose = poses.find((pose) => group.pose_ids.includes(pose.id));
            if (!firstPose) return null;
            const selected = selectedGroup.id === group.id;
            return renderButton(group, selected, () => {
              if (!selected) onChange(firstPose.id);
            });
          })}
        </div>
      )}
      <div className={poseOptionsClass}>
        {visiblePoses.map((pose) => renderButton(pose, value === pose.id, () => onChange(pose.id)))}
      </div>
    </div>
  );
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
  const familyId = useId();
  const composable = useMemo(() => {
    if (!schema) return [];
    return catalog.motions.filter(({ composer }) => composer &&
      schema.start_poses.some((p) => p.id === composer.start) &&
      schema.end_poses.some((p) => p.id === composer.end) &&
      schema.motions.some((m) => m.id === composer.motion &&
        m.variants.some((v) => v.id === composer.variant)));
  }, [catalog.motions, schema]);

  // App keys the composer by robot, so a new catalog gets a fresh selection.
  const [selection, setSelection] = useState(() => {
    const initial = (composable.find((m) => m.id === activeMotion?.id) ?? composable[0])?.composer;
    return initial ?? {
      start: schema?.start_poses[0]?.id ?? '',
      end: schema?.end_poses[0]?.id ?? '',
      motion: '',
      variant: '',
    };
  });
  const { start, end } = selection;

  // Retain the chosen poses. Derive families and variants from exact catalog matches;
  // changing an endpoint must never preview a clip for different endpoints.
  const poseMatches = composable.filter((m) => m.composer?.start === start && m.composer?.end === end);
  const families = schema?.motions.filter((def) => poseMatches.some((m) => m.composer?.motion === def.id)) ?? [];
  const family = families.find((m) => m.id === selection.motion)
    ?? families.find((m) => m.id === 'transition')
    ?? families[0];
  const variants = family?.variants.filter((def) => poseMatches.some((m) =>
    m.composer?.motion === family.id && m.composer.variant === def.id)) ?? [];
  const variant = variants.find((v) => v.id === selection.variant) ?? variants[0];
  const matchedMotion = poseMatches.find((m) =>
    m.composer?.motion === family?.id && m.composer?.variant === variant?.id) ?? null;

  const changePose = (side: 'start' | 'end', pose: string) => {
    setSelection((prev) => ({ ...prev, [side]: pose }));
  };

  useEffect(() => {
    if (schema && matchedMotion?.id !== activeMotion?.id) onSelectMotion(matchedMotion);
  }, [schema, matchedMotion, activeMotion, onSelectMotion]);

  if (!schema) return null;

  return (
    <section id="composition" className="mx-auto max-w-5xl px-4 pt-8 pb-6 sm:px-6 sm:pt-11">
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

      <div className="mt-7">
        <ComposerBanner3D
          manifest={manifest}
          baseUrl={baseUrl}
          motion={matchedMotion}
          trajectory={matchedMotion?.id === activeMotion?.id ? previewTrajectory : null}
          theme={theme}
        />
      </div>

      <div className="mt-6 grid grid-cols-1 gap-6 sm:grid-cols-3 sm:gap-4">
        <PoseSelector
          title={tr.startPose}
          poses={schema.start_poses}
          groups={schema.pose_groups}
          value={start}
          onChange={(pose) => changePose('start', pose)}
          lang={lang}
        />

        <div className="flex flex-col items-center">
          <label htmlFor={familyId} className="text-xs font-semibold text-slate-800 dark:text-slate-200">
            {tr.motion}
          </label>
          <div className="relative mt-2">
            <select
              id={familyId}
              value={family?.id ?? ''}
              onChange={(e) => setSelection({ start, end, motion: e.target.value, variant: '' })}
              disabled={families.length === 0}
              className="appearance-none rounded-full bg-slate-200/75 py-1.5 pr-8 pl-4 text-xs font-semibold text-slate-900 outline-none transition hover:bg-slate-200 focus:ring-2 focus:ring-[#2e5bff]/40 disabled:opacity-50 dark:bg-slate-800 dark:text-white dark:hover:bg-slate-700"
            >
              {families.length === 0 && <option value="">{tr.noAvailableMotion}</option>}
              {families.map((m) => (
                <option key={m.id} value={m.id}>
                  {optionLabel(m, lang)}
                </option>
              ))}
            </select>
            <ChevronDown className="pointer-events-none absolute top-1/2 right-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          </div>

          {family && variants.length > 0 && (
            <div className="mt-2.5 flex flex-wrap items-center justify-center gap-3 text-xs">
              {variants.map((v) => {
                const isSelected = variant?.id === v.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => setSelection({ start, end, motion: family.id, variant: v.id })}
                    className={`transition ${
                      isSelected
                        ? 'font-semibold text-[#2e5bff] dark:text-blue-400'
                        : 'text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200'
                    }`}
                  >
                    {optionLabel(v, lang)}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <PoseSelector
          title={tr.endPose}
          poses={schema.end_poses}
          groups={schema.pose_groups}
          value={end}
          onChange={(pose) => changePose('end', pose)}
          lang={lang}
        />
      </div>

      <div className="mt-7 flex flex-col items-center">
        <button
          type="button"
          disabled={!matchedMotion}
          onClick={() => matchedMotion && onSelectMotion(matchedMotion, true)}
          className="inline-flex items-center gap-2 rounded-full bg-[#2e5bff] px-7 py-2.5 text-sm font-semibold text-white shadow-md shadow-blue-600/25 transition enabled:hover:bg-[#234be0] enabled:active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
        >
          <span>{tr.previewMotion}</span>
          <ArrowRight className="h-4 w-4" />
        </button>

        {matchedMotion ? (
          <p className="mt-3 max-w-2xl text-center text-xs text-slate-500 dark:text-slate-400">
            {lang === 'zh' ? matchedMotion.summary_zh : matchedMotion.summary}
          </p>
        ) : (
          <div className="mt-3 flex items-center gap-2 text-[11px] text-amber-600 dark:text-amber-400">
            <span>{tr.noMotionMatch}</span>
            <button type="button" onClick={onOpenCatalog} className="underline hover:opacity-80">
              {tr.viewInCatalog}
            </button>
          </div>
        )}
      </div>
    </section>
  );
}
