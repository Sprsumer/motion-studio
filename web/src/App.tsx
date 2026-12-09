import { useCallback, useEffect, useState } from 'react';
import { Header } from './components/Header';
import { LocalInspector } from './components/LocalInspector';
import { MotionCatalog } from './components/MotionCatalog';
import { MotionComposer } from './components/MotionComposer';
import { TrajectoryPlayer } from './components/TrajectoryPlayer';
import { parseNpzTrajectory } from './engine/npzCodec';
import { DATA_BASE } from './engine/paths';
import type {
  Lang,
  LoadedTrajectory,
  MotionEntry,
  RobotCatalog,
  RobotManifest,
  SiteIndex,
  Theme,
  ViewMode,
} from './engine/types';

export default function App() {
  const [lang, setLang] = useState<Lang>('zh');
  const [theme, setTheme] = useState<Theme>('light');
  const [viewMode, setViewMode] = useState<ViewMode>('composer');

  const [siteIndex, setSiteIndex] = useState<SiteIndex | null>(null);
  const [activeRobotId, setActiveRobotId] = useState<string>('');
  const [manifest, setManifest] = useState<RobotManifest | null>(null);
  const [catalog, setCatalog] = useState<RobotCatalog | null>(null);
  const [activeMotion, setActiveMotion] = useState<MotionEntry | null>(null);
  const [loadedMotion, setLoadedMotion] = useState<{
    robotId: string;
    motionId: string;
    trajectory: LoadedTrajectory;
  } | null>(null);

  const [localLabel, setLocalLabel] = useState<string | null>(null);
  const [localTraj, setLocalTraj] = useState<LoadedTrajectory | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Sync Tailwind dark mode class on <html>
  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  // Load master index
  useEffect(() => {
    fetch(`${DATA_BASE}/index.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((idx: SiteIndex) => {
        setSiteIndex(idx);
        setActiveRobotId(idx.default_robot || idx.robots[0]?.id || '');
      })
      .catch((e) => setError(`Failed to load ${DATA_BASE}/index.json: ${e.message}`));
  }, []);

  // Load selected robot manifest + catalog
  useEffect(() => {
    if (!activeRobotId) return;
    let cancelled = false;
    setLocalLabel(null);
    setLocalTraj(null);
    setActiveMotion(null);
    setLoadedMotion(null);

    const base = `${DATA_BASE}/robots/${activeRobotId}`;
    Promise.all([
      fetch(`${base}/robot.json`).then((r) => r.json()),
      fetch(`${base}/catalog.json`).then((r) => r.json()),
    ])
      .then(([rob, cat]: [RobotManifest, RobotCatalog]) => {
        if (cancelled) return;
        setManifest(rob);
        setCatalog(cat);
        setActiveMotion(cat.motions[0] ?? null);
      })
      .catch((e) => {
        if (!cancelled) setError(`Failed to load robot ${activeRobotId}: ${e.message}`);
      });

    return () => {
      cancelled = true;
    };
  }, [activeRobotId]);

  // Load active motion .npz from static assets
  useEffect(() => {
    if (
      !activeRobotId ||
      !activeMotion ||
      !manifest ||
      !catalog ||
      manifest.id !== activeRobotId ||
      catalog.robot_id !== activeRobotId
    ) {
      return;
    }
    let cancelled = false;
    const url = `${DATA_BASE}/robots/${manifest.id}/${activeMotion.file}`;

    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        const parsed = parseNpzTrajectory(new Uint8Array(buf), manifest.joint_names);
        setLoadedMotion({ robotId: manifest.id, motionId: activeMotion.id, trajectory: parsed });
      })
      .catch((e) => {
        if (!cancelled) console.error('Failed loading trajectory:', url, e);
      });

    return () => {
      cancelled = true;
    };
  }, [activeRobotId, activeMotion, manifest, catalog]);

  const handleSelectMotion = useCallback((motion: MotionEntry | null, scrollToPlayer = false) => {
    setLocalLabel(null);
    setLocalTraj(null);
    setActiveMotion(motion);
    if (motion && scrollToPlayer) {
      requestAnimationFrame(() => {
        document.getElementById('preview')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }
  }, []);

  const baseUrl = manifest ? `${DATA_BASE}/robots/${manifest.id}` : `${DATA_BASE}/robots/${activeRobotId}`;
  const trajectory = loadedMotion && loadedMotion.robotId === activeRobotId &&
    loadedMotion.motionId === activeMotion?.id ? loadedMotion.trajectory : null;
  const effectiveTraj = localTraj ?? trajectory;

  return (
    <div className="min-h-screen bg-[#f8f9fc] text-slate-900 dark:bg-[#0b0e14] dark:text-slate-100">
      <Header
        robots={siteIndex?.robots ?? []}
        activeRobotId={activeRobotId}
        onSelectRobot={(id) => setActiveRobotId(id)}
        viewMode={viewMode}
        onSelectView={setViewMode}
        lang={lang}
        onChangeLang={setLang}
        theme={theme}
        onChangeTheme={setTheme}
      />

      {error && (
        <div className="mx-auto mt-6 max-w-4xl rounded-2xl border border-red-200 bg-red-50 p-4 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
          {error}
        </div>
      )}

      {manifest?.id === activeRobotId && catalog?.robot_id === activeRobotId ? (
        <main>
          {viewMode === 'composer' && (
            <MotionComposer
              key={catalog.robot_id}
              manifest={manifest}
              catalog={catalog}
              baseUrl={baseUrl}
              activeMotion={activeMotion}
              previewTrajectory={trajectory}
              onSelectMotion={handleSelectMotion}
              onOpenCatalog={() => setViewMode('catalog')}
              lang={lang}
              theme={theme}
            />
          )}

          {viewMode === 'catalog' && (
            <MotionCatalog
              manifest={manifest}
              catalog={catalog}
              baseUrl={baseUrl}
              activeMotionId={activeMotion?.id ?? null}
              onSelectMotion={handleSelectMotion}
              lang={lang}
            />
          )}

          {viewMode === 'inspector' && (
            <LocalInspector
              manifest={manifest}
              localLabel={localLabel}
              localTraj={localTraj}
              onLoadLocal={(traj, fname) => {
                setLocalTraj(traj);
                setLocalLabel(fname);
              }}
              onClearLocal={() => {
                setLocalTraj(null);
                setLocalLabel(null);
              }}
              lang={lang}
            />
          )}

          <TrajectoryPlayer
            manifest={manifest}
            baseUrl={baseUrl}
            motion={localLabel ? null : activeMotion}
            trajectory={effectiveTraj}
            localLabel={localLabel}
            lang={lang}
            theme={theme}
          />
        </main>
      ) : (
        <div className="flex h-[70vh] items-center justify-center text-sm text-slate-400">
          {lang === 'zh' ? '正在初始化机器人轨迹工作室...' : 'Initializing Robot Motion Studio...'}
        </div>
      )}
    </div>
  );
}
