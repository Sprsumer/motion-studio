import { Check, Layers, Moon, SlidersHorizontal, Sun, Upload } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { getRobotCardMeta, groupRobotsByCompany } from '../engine/companies';
import { DATA_BASE } from '../engine/paths';
import { getRobotThumbnail } from '../engine/robotThumbnail';
import type { Lang, RobotSummary, Theme, ViewMode } from '../engine/types';
import { t } from '../i18n/dict';

interface HeaderProps {
  robots: RobotSummary[];
  activeRobotId: string;
  onSelectRobot: (id: string) => void;
  viewMode: ViewMode;
  onSelectView: (mode: ViewMode) => void;
  lang: Lang;
  onChangeLang: (lang: Lang) => void;
  theme: Theme;
  onChangeTheme: (theme: Theme) => void;
}

function RobotThumbImg({
  robotId,
  thumbnail,
  alt,
}: {
  robotId: string;
  thumbnail?: string;
  alt: string;
}) {
  const staticUrl = thumbnail ? `${DATA_BASE}/robots/${robotId}/${thumbnail}` : null;
  const [src, setSrc] = useState<string | null>(staticUrl);
  const [failedStatic, setFailedStatic] = useState(false);

  useEffect(() => {
    setFailedStatic(false);
    setSrc(staticUrl);
  }, [staticUrl]);

  useEffect(() => {
    if (src && !failedStatic) return;
    let alive = true;
    getRobotThumbnail(robotId)
      .then((url) => {
        if (alive) setSrc(url);
      })
      .catch(() => {
        // Ignore fallback failure
      });
    return () => {
      alive = false;
    };
  }, [robotId, src, failedStatic]);

  if (!src) {
    return (
      <div className="flex h-20 w-20 shrink-0 items-center justify-center rounded-xl bg-slate-200/60 dark:bg-white/5">
        <div className="h-5 w-5 animate-spin rounded-full border-2 border-slate-400/40 border-t-[#2e5bff]" />
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      draggable={false}
      onError={() => {
        if (!failedStatic) {
          setFailedStatic(true);
          setSrc(null);
        }
      }}
      className="h-20 w-20 shrink-0 select-none object-contain drop-shadow-[0_6px_12px_rgba(0,0,0,0.22)] transition-transform duration-300 group-hover:scale-108"
    />
  );
}

export function Header({
  robots,
  activeRobotId,
  onSelectRobot,
  viewMode,
  onSelectView,
  lang,
  onChangeLang,
  theme,
  onChangeTheme,
}: HeaderProps) {
  const tr = t(lang);
  const headerRef = useRef<HTMLElement>(null);

  // Separate dropdown states:
  // - 'products': LimX-style full-width robot category & product cards mega-menu (clicking Company name)
  // - 'company': compact manufacturer switcher dropdown (clicking the adjacent downward triangle)
  const [openMenu, setOpenMenu] = useState<'none' | 'products' | 'company'>('none');
  const [selectedCategory, setSelectedCategory] = useState<string>('all');

  const companies = useMemo(() => groupRobotsByCompany(robots), [robots]);
  const activeRobot = robots.find((r) => r.id === activeRobotId) ?? robots[0];
  const activeCompany = useMemo(
    () =>
      companies.find((c) => c.robots.some((r) => r.id === activeRobot?.id)) ?? companies[0],
    [companies, activeRobot]
  );

  // Reset category filter whenever active company changes
  useEffect(() => {
    setSelectedCategory('all');
  }, [activeCompany?.id]);

  // Close menus on outside click or Escape key
  useEffect(() => {
    const onDocMouseDown = (e: MouseEvent) => {
      if (headerRef.current && !headerRef.current.contains(e.target as Node)) {
        setOpenMenu('none');
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenMenu('none');
    };
    document.addEventListener('mousedown', onDocMouseDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const navItems: { id: ViewMode; label: string; icon: typeof SlidersHorizontal }[] = [
    { id: 'composer', label: tr.tabComposer, icon: SlidersHorizontal },
    { id: 'catalog', label: tr.tabCatalog, icon: Layers },
    { id: 'inspector', label: tr.tabInspector, icon: Upload },
  ];

  const visibleRobots = useMemo(() => {
    if (!activeCompany) return [];
    if (selectedCategory === 'all') return activeCompany.robots;
    return activeCompany.robots.filter((r) => r.category === selectedCategory);
  }, [activeCompany, selectedCategory]);

  const activeModelMeta = activeRobot ? getRobotCardMeta(activeRobot, lang) : null;

  return (
    <header
      ref={headerRef}
      className="sticky top-0 z-40 border-b border-slate-200/70 bg-white/85 backdrop-blur-xl dark:border-slate-800/80 dark:bg-[#0b0e14]/90"
    >
      <div className="mx-auto flex h-15 max-w-7xl items-center justify-between gap-2 px-4 sm:px-6">
        {/* Left: Brand + Split Company/Product Selector */}
        <div className="flex min-w-0 items-center gap-2.5">
          <button
            type="button"
            onClick={() => {
              setOpenMenu('none');
              onSelectView('composer');
            }}
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-xl px-1.5 py-1 text-left transition hover:opacity-85"
            title={tr.studioTitle}
          >
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#2e5bff] to-indigo-600 text-white shadow-sm shadow-blue-500/25">
              <svg
                viewBox="0 0 24 24"
                className="h-4.5 w-4.5 fill-none stroke-current"
                strokeWidth="2.1"
              >
                <circle cx="12" cy="7" r="2.5" />
                <path
                  d="M7 18l2.5-6h5L17 18"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="7" cy="18.5" r="1.5" />
                <circle cx="17" cy="18.5" r="1.5" />
              </svg>
            </div>
            <span className="hidden whitespace-nowrap text-sm font-semibold tracking-tight text-slate-900 sm:inline dark:text-white">
              {lang === 'zh' ? '轨迹工作室' : 'Motion Studio'}
            </span>
          </button>

          {/* Split Company Selector Pill:
              - Click Company Name -> opens LimX-style full-width Robot Product Mega-Menu
              - Click adjacent downward triangle -> opens Company Switcher dropdown */}
          {activeCompany && activeRobot && activeModelMeta && (
            <div className="relative min-w-0">
              <div
                className={`inline-flex items-stretch overflow-hidden rounded-full border transition ${
                  openMenu !== 'none'
                    ? 'border-[#2e5bff]/70 bg-white shadow-xs shadow-blue-500/10 dark:border-blue-500/70 dark:bg-slate-900'
                    : 'border-slate-200/90 bg-slate-50/90 hover:border-slate-300 dark:border-slate-700/80 dark:bg-slate-900/90 dark:hover:border-slate-600'
                }`}
              >
                {/* Left zone: Company name + active model tag -> toggles LimX-style product mega-menu */}
                <button
                  type="button"
                  onClick={() =>
                    setOpenMenu((prev) => (prev === 'products' ? 'none' : 'products'))
                  }
                  title={tr.browseProducts}
                  aria-expanded={openMenu === 'products'}
                  className={`flex items-center gap-2 whitespace-nowrap py-1.5 pl-3 pr-2.5 text-xs font-medium transition ${
                    openMenu === 'products'
                      ? 'bg-blue-50/80 text-[#2e5bff] dark:bg-blue-500/15 dark:text-blue-300'
                      : 'text-slate-800 hover:bg-slate-100/80 dark:text-slate-100 dark:hover:bg-slate-800/80'
                  }`}
                >
                  <span className="h-2 w-2 shrink-0 rounded-full bg-[#2e5bff]" />
                  <span className="max-w-[125px] truncate font-semibold lg:max-w-[160px]">
                    {lang === 'zh' ? activeCompany.name_zh : activeCompany.name_en}
                  </span>
                  <span className="hidden shrink-0 whitespace-nowrap rounded-full bg-slate-200/80 px-2 py-0.5 text-[10px] font-semibold text-slate-600 lg:inline dark:bg-slate-800 dark:text-slate-300">
                    {activeModelMeta.title}
                    {activeRobot.id.includes('tron') ? ` · ${activeModelMeta.pill}` : ''}
                  </span>
                </button>

                {/* Right zone: Vertical divider + downward triangle -> toggles Company Switcher */}
                <button
                  type="button"
                  onClick={() =>
                    setOpenMenu((prev) => (prev === 'company' ? 'none' : 'company'))
                  }
                  title={tr.switchCompany}
                  aria-label={tr.switchCompany}
                  aria-expanded={openMenu === 'company'}
                  className={`flex shrink-0 items-center justify-center border-l border-slate-200/90 px-2.5 transition dark:border-slate-700/80 ${
                    openMenu === 'company'
                      ? 'bg-blue-50 text-[#2e5bff] dark:bg-blue-500/20 dark:text-blue-300'
                      : 'text-slate-500 hover:bg-slate-100 hover:text-slate-800 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-100'
                  }`}
                >
                  <svg
                    viewBox="0 0 12 12"
                    className={`h-2.5 w-2.5 fill-current transition-transform duration-200 ${
                      openMenu === 'company' ? 'rotate-180' : ''
                    }`}
                  >
                    <path d="M2.2 4.1h7.6L6 8.6 2.2 4.1z" />
                  </svg>
                </button>
              </div>

              {/* Compact Company Switcher Dropdown (triggered ONLY by the downward triangle) */}
              {openMenu === 'company' && (
                <div className="absolute left-0 z-50 mt-2 w-76 overflow-hidden rounded-2xl border border-slate-200/90 bg-white p-1.5 shadow-xl shadow-slate-900/12 dark:border-slate-700/80 dark:bg-[#131823]">
                  <div className="px-2.5 py-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    {tr.switchCompany}
                  </div>
                  <div className="space-y-1">
                    {companies.map((company) => {
                      const isSelected = company.id === activeCompany.id;
                      return (
                        <button
                          key={company.id}
                          type="button"
                          onClick={() => {
                            if (company.id !== activeCompany.id && company.robots[0]) {
                              onSelectRobot(company.robots[0].id);
                            }
                            setSelectedCategory('all');
                            setOpenMenu('products');
                          }}
                          className={`flex w-full items-center justify-between gap-2 rounded-xl px-2.5 py-2.5 text-left transition ${
                            isSelected
                              ? 'bg-blue-50 text-blue-700 dark:bg-blue-500/15 dark:text-blue-300'
                              : 'text-slate-700 hover:bg-slate-100/80 dark:text-slate-200 dark:hover:bg-slate-800/70'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5 text-xs font-semibold">
                              <span className="truncate">
                                {lang === 'zh' ? company.name_zh : company.name_en}
                              </span>
                              {isSelected && <Check className="h-3.5 w-3.5 shrink-0" />}
                            </div>
                            <div className="mt-0.5 truncate text-[11px] text-slate-500 dark:text-slate-400">
                              {lang === 'zh' ? company.tagline_zh : company.tagline_en}
                            </div>
                          </div>
                          <span className="shrink-0 whitespace-nowrap rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                            {company.robots.length} {tr.modelsUnit}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Center: View tabs */}
        <nav className="hidden shrink-0 items-center gap-1 rounded-full border border-slate-200/80 bg-slate-100/75 p-1 md:flex dark:border-slate-800 dark:bg-slate-900/90">
          {navItems.map(({ id, label, icon: Icon }) => {
            const activeTab = viewMode === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setOpenMenu('none');
                  onSelectView(id);
                }}
                className={`flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 text-xs font-medium transition ${
                  activeTab
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-800 dark:text-white'
                    : 'text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                {label}
              </button>
            );
          })}
        </nav>

        {/* Right: Bilingual + Theme switchers */}
        <div className="flex shrink-0 items-center gap-2">
          <div className="flex shrink-0 items-center gap-1 text-xs font-medium">
            <button
              type="button"
              onClick={() => onChangeLang('zh')}
              className={`whitespace-nowrap rounded-md px-1.5 py-1 transition ${
                lang === 'zh'
                  ? 'font-semibold text-slate-900 dark:text-white'
                  : 'text-slate-400 hover:text-slate-700 dark:hover:text-slate-200'
              }`}
            >
              中文
            </button>
            <button
              type="button"
              onClick={() => onChangeLang('en')}
              className={`whitespace-nowrap rounded-md px-1.5 py-1 transition ${
                lang === 'en'
                  ? 'font-semibold text-slate-900 dark:text-white'
                  : 'text-slate-400 hover:text-slate-700 dark:hover:text-slate-200'
              }`}
            >
              English
            </button>
          </div>

          <div className="flex shrink-0 items-center rounded-full border border-slate-200/90 bg-slate-100/80 p-0.5 dark:border-slate-700/80 dark:bg-slate-900">
            <button
              type="button"
              aria-label="Light mode"
              onClick={() => onChangeTheme('light')}
              className={`rounded-full p-1.5 transition ${
                theme === 'light'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-400 hover:text-slate-600 dark:hover:text-slate-200'
              }`}
            >
              <Sun className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              aria-label="Dark mode"
              onClick={() => onChangeTheme('dark')}
              className={`rounded-full p-1.5 transition ${
                theme === 'dark'
                  ? 'bg-slate-800 text-blue-300 shadow-xs'
                  : 'text-slate-400 hover:text-slate-600'
              }`}
            >
              <Moon className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* LimX-style Full-Width Product Mega-Menu (triggered by clicking the Company Name) */}
      {openMenu === 'products' && activeCompany && (
        <>
          {/* Click-outside subtle backdrop starting flush below header */}
          <div
            onClick={() => setOpenMenu('none')}
            className="absolute inset-x-0 top-full z-30 h-screen bg-slate-950/20 backdrop-blur-[1px] dark:bg-black/45"
          />

          <div className="absolute inset-x-0 top-full z-40 border-b border-slate-200/90 bg-white/98 shadow-2xl shadow-slate-900/10 backdrop-blur-2xl dark:border-white/10 dark:bg-[#111318]/98 dark:shadow-black/60">
            <div className="mx-auto flex max-w-7xl flex-col gap-5 px-4 py-6 sm:px-6 md:flex-row md:items-start md:gap-8">
              {/* Left Sidebar: Robot Categories for the selected Company (like LimX 硬件/平台 pills) */}
              <div className="flex shrink-0 flex-row items-center gap-1.5 overflow-x-auto md:w-40 md:flex-col md:items-stretch">
                <div className="mb-1 hidden px-3 text-[11px] font-semibold tracking-wide text-slate-400 md:block dark:text-slate-500">
                  {lang === 'zh' ? activeCompany.name_zh : activeCompany.name_en}
                </div>

                <button
                  type="button"
                  onClick={() => setSelectedCategory('all')}
                  className={`flex shrink-0 items-center justify-between whitespace-nowrap rounded-xl px-3.5 py-2 text-xs font-medium transition ${
                    selectedCategory === 'all'
                      ? 'bg-slate-900 text-white shadow-xs dark:bg-white/12 dark:text-white'
                      : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-white/6 dark:hover:text-slate-200'
                  }`}
                >
                  <span>{tr.allModels}</span>
                  <span
                    className={`ml-2 text-[10px] ${
                      selectedCategory === 'all'
                        ? 'text-white/70'
                        : 'text-slate-400 dark:text-slate-500'
                    }`}
                  >
                    {activeCompany.robots.length}
                  </span>
                </button>

                {activeCompany.categories.map((cat) => {
                  const isCatActive = selectedCategory === cat.id;
                  return (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => setSelectedCategory(cat.id)}
                      className={`flex shrink-0 items-center justify-between whitespace-nowrap rounded-xl px-3.5 py-2 text-xs font-medium transition ${
                        isCatActive
                          ? 'bg-slate-900 text-white shadow-xs dark:bg-white/12 dark:text-white'
                          : 'text-slate-600 hover:bg-slate-100 dark:text-slate-400 dark:hover:bg-white/6 dark:hover:text-slate-200'
                      }`}
                    >
                      <span>{lang === 'zh' ? cat.label_zh : cat.label_en}</span>
                      <span
                        className={`ml-2 text-[10px] ${
                          isCatActive
                            ? 'text-white/70'
                            : 'text-slate-400 dark:text-slate-500'
                        }`}
                      >
                        {cat.count}
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Right Main Area: LimX-style Horizontal Product Cards Grid */}
              <div className="grid max-h-[70vh] flex-1 grid-cols-1 gap-3 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {visibleRobots.map((robot: RobotSummary) => {
                  const isSelected = robot.id === activeRobotId;
                  const meta = getRobotCardMeta(robot, lang);
                  return (
                    <button
                      key={robot.id}
                      type="button"
                      onClick={() => {
                        onSelectRobot(robot.id);
                        setOpenMenu('none');
                      }}
                      className={`group flex items-center gap-3.5 rounded-2xl border p-3.5 text-left transition duration-200 ${
                        isSelected
                          ? 'border-[#2e5bff]/70 bg-blue-50/70 shadow-sm shadow-blue-500/10 dark:border-blue-500/60 dark:bg-[#1b2130]'
                          : 'border-slate-200/80 bg-[#f4f6fb] hover:border-slate-300 hover:bg-[#edf1fa] dark:border-white/7 dark:bg-[#1a1d24] dark:hover:border-white/16 dark:hover:bg-[#222630]'
                      }`}
                    >
                      <RobotThumbImg
                        robotId={robot.id}
                        thumbnail={robot.thumbnail}
                        alt={meta.title}
                      />

                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-1.5">
                          <span className="truncate text-[15px] font-bold tracking-tight text-slate-900 dark:text-white">
                            {meta.title}
                          </span>
                          <span className="shrink-0 rounded-md bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-medium text-slate-600 dark:bg-white/8 dark:text-slate-300">
                            {meta.pill}
                          </span>
                          {isSelected && (
                            <span className="shrink-0 rounded-full bg-[#2e5bff] px-1.5 py-0.5 text-[9.5px] font-semibold text-white">
                              {tr.activeBadge}
                            </span>
                          )}
                        </div>

                        <p className="mt-1 truncate text-xs text-slate-500 dark:text-slate-400">
                          {meta.subtitle}
                        </p>

                        <div className="mt-2.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
                          <span>
                            {robot.dof} {tr.dofUnit}
                          </span>
                          <span className="text-slate-300 dark:text-slate-600">·</span>
                          <span>{robot.mass_kg} kg</span>
                          <span className="text-slate-300 dark:text-slate-600">·</span>
                          <span className="text-[#2e5bff] dark:text-blue-400">
                            {robot.motion_count} {tr.clipsUnit}
                          </span>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </>
      )}

      {/* Mobile tab strip */}
      <div className="flex justify-center border-t border-slate-200/60 px-4 py-1.5 md:hidden dark:border-slate-800/60">
        <div className="flex items-center gap-1 rounded-full bg-slate-100 p-0.5 dark:bg-slate-900">
          {navItems.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => {
                setOpenMenu('none');
                onSelectView(id);
              }}
              className={`flex items-center gap-1 rounded-full px-3 py-1 text-xs font-medium ${
                viewMode === id
                  ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-800 dark:text-white'
                  : 'text-slate-500 dark:text-slate-400'
              }`}
            >
              <Icon className="h-3 w-3" />
              {label}
            </button>
          ))}
        </div>
      </div>
    </header>
  );
}
