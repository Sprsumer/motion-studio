import { Download, Play, Search, Sparkles } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { Lang, MotionEntry, RobotCatalog, RobotManifest } from '../engine/types';
import { t } from '../i18n/dict';

interface MotionCatalogProps {
  manifest: RobotManifest;
  catalog: RobotCatalog;
  baseUrl: string;
  activeMotionId: string | null;
  onSelectMotion: (motion: MotionEntry, scrollToPlayer?: boolean) => void;
  lang: Lang;
}

const DIFF_COLORS: Record<MotionEntry['difficulty'], string> = {
  easy: 'bg-emerald-50 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300',
  medium: 'bg-sky-50 text-sky-700 dark:bg-sky-500/15 dark:text-sky-300',
  hard: 'bg-amber-50 text-amber-700 dark:bg-amber-500/15 dark:text-amber-300',
  acrobatic: 'bg-violet-50 text-violet-700 dark:bg-violet-500/15 dark:text-violet-300',
};

export function MotionCatalog({
  manifest,
  catalog,
  baseUrl,
  activeMotionId,
  onSelectMotion,
  lang,
}: MotionCatalogProps) {
  const tr = t(lang);
  const [query, setQuery] = useState('');
  const [selectedCat, setSelectedCat] = useState<string>('all');

  const categories = useMemo(() => {
    const map = new Map<string, string>();
    for (const m of catalog.motions) {
      map.set(m.category, lang === 'zh' ? m.category_zh : m.category);
    }
    return Array.from(map.entries());
  }, [catalog.motions, lang]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return catalog.motions.filter((m) => {
      if (selectedCat !== 'all' && m.category !== selectedCat) return false;
      if (!q) return true;
      const hay = [
        m.id,
        m.title,
        m.title_zh,
        m.summary,
        m.summary_zh,
        m.source,
        m.category,
        m.category_zh,
        ...m.tags,
      ]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    });
  }, [catalog.motions, query, selectedCat]);

  return (
    <section className="mx-auto max-w-5xl px-4 pt-8 pb-4 sm:px-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            {lang === 'zh' ? manifest.name_zh : manifest.name}
          </h2>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            {lang === 'zh' ? manifest.description_zh : manifest.description}
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          <a
            href={manifest.source_repo}
            target="_blank"
            rel="noreferrer"
            className="rounded-full border border-slate-200 bg-white px-3 py-1 font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            {tr.openSourceModel} ↗
          </a>
          <span className="rounded-full bg-slate-200/70 px-2.5 py-1 font-medium dark:bg-slate-800">
            {manifest.license}
          </span>
        </div>
      </div>

      {/* Search + Category Pills */}
      <div className="mt-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={tr.searchPlaceholder}
            className="w-full rounded-full border border-slate-200/90 bg-white py-2 pr-4 pl-10 text-xs text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-[#2e5bff] focus:ring-2 focus:ring-[#2e5bff]/20 dark:border-slate-700/80 dark:bg-slate-900 dark:text-slate-100"
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSelectedCat('all')}
            className={`rounded-full px-3 py-1.5 text-xs font-medium transition ${
              selectedCat === 'all'
                ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-900'
                : 'bg-slate-200/70 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
            }`}
          >
            {tr.allCategories} ({catalog.motions.length})
          </button>
          {categories.map(([catId, label]) => (
            <button
              key={catId}
              type="button"
              onClick={() => setSelectedCat(catId)}
              className={`rounded-full px-3 py-1.5 text-xs font-medium capitalize transition ${
                selectedCat === catId
                  ? 'bg-[#2e5bff] text-white'
                  : 'bg-slate-200/70 text-slate-600 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Trajectory Cards Grid */}
      <div className="mt-5 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
        {filtered.map((m) => {
          const isSelected = m.id === activeMotionId;
          return (
            <div
              key={m.id}
              onClick={() => onSelectMotion(m, true)}
              className={`group flex cursor-pointer flex-col justify-between rounded-2xl border p-4 transition ${
                isSelected
                  ? 'border-[#2e5bff] bg-blue-50/40 shadow-sm shadow-blue-500/10 dark:border-blue-500 dark:bg-blue-500/10'
                  : 'border-slate-200/85 bg-white hover:border-slate-300 hover:shadow-md hover:shadow-slate-900/5 dark:border-slate-800 dark:bg-[#131823] dark:hover:border-slate-700'
              }`}
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900 group-hover:text-[#2e5bff] dark:text-white dark:group-hover:text-blue-400">
                    {lang === 'zh' ? m.title_zh : m.title}
                  </h3>
                  <span
                    className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${DIFF_COLORS[m.difficulty]}`}
                  >
                    {tr.difficulty[m.difficulty]}
                  </span>
                </div>
                <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? m.summary_zh : m.summary}
                </p>
              </div>

              <div className="mt-4">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[11px] text-slate-500 dark:text-slate-400">
                  <span>
                    {m.frames} {tr.frames}
                  </span>
                  <span>·</span>
                  <span>{m.fps} Hz</span>
                  {m.flight_time_s > 0.05 && (
                    <>
                      <span>·</span>
                      <span className="font-medium text-blue-600 dark:text-blue-400">
                        {m.flight_time_s.toFixed(2)}s {tr.inFlight}
                      </span>
                    </>
                  )}
                  <span>·</span>
                  <span>{m.file_size_kb} KB</span>
                </div>

                <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 dark:border-slate-800">
                  <span className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                    <Sparkles className="h-3 w-3 text-[#2e5bff]" />
                    {m.source}
                  </span>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectMotion(m, true);
                      }}
                      className="inline-flex items-center gap-1 rounded-full bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-white transition hover:bg-[#2e5bff] dark:bg-slate-700 dark:hover:bg-[#2e5bff]"
                    >
                      <Play className="h-2.5 w-2.5 fill-current" />
                      {lang === 'zh' ? '预览' : 'Play'}
                    </button>
                    <a
                      href={`${baseUrl}/${m.file}`}
                      download={`${m.id}.npz`}
                      onClick={(e) => e.stopPropagation()}
                      className="inline-flex items-center gap-1 rounded-full border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:border-blue-400 hover:text-blue-600 dark:border-slate-700 dark:text-slate-200"
                      title={tr.dlSuperMimic}
                    >
                      <Download className="h-3 w-3" />
                      .npz
                    </a>
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
