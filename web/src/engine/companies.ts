import type { Lang, RobotSummary } from './types';

export interface CompanyGroup {
  id: string; // normalized key, e.g. "LimX Dynamics"
  name_zh: string;
  name_en: string;
  tagline_zh: string;
  tagline_en: string;
  robots: RobotSummary[];
  totalMotions: number;
  categories: { id: string; label_zh: string; label_en: string; count: number }[];
}

const COMPANY_DISPLAY: Record<
  string,
  { name_zh: string; name_en: string; tagline_zh: string; tagline_en: string }
> = {
  'LimX Dynamics': {
    name_zh: '逐际动力 LimX',
    name_en: 'LimX Dynamics',
    tagline_zh: '全系列 TRON 1 / TRON 2 / Oli / Luna 开源平台',
    tagline_en: 'TRON 1 · TRON 2 · Oli · Luna Official Lineup',
  },
  'Unitree Robotics': {
    name_zh: '宇树 Unitree',
    name_en: 'Unitree Robotics',
    tagline_zh: 'Go / A2 / B2 四足轮足与 G1 / H1 / H2 / R1 人形全系列',
    tagline_en: 'Go · A2 · B2 Quadrupeds & G1 · H1 · H2 · R1 Humanoids',
  },
  'Boston Dynamics': {
    name_zh: '波士顿动力 Boston Dynamics',
    name_en: 'Boston Dynamics',
    tagline_zh: '高动态移动与足式机器人',
    tagline_en: 'Dynamic Legged & Mobile Robotics',
  },
  ANYbotics: {
    name_zh: 'ANYbotics',
    name_en: 'ANYbotics',
    tagline_zh: '工业巡检四足机器人',
    tagline_en: 'Industrial Inspection Quadrupeds',
  },
  'Booster Robotics': {
    name_zh: '加速进化 Booster',
    name_en: 'Booster Robotics',
    tagline_zh: '开源高动态人形机器人',
    tagline_en: 'Open-Source Dynamic Humanoids',
  },
};

const CATEGORY_EN: Record<string, string> = {
  wheelfoot: 'Wheel-Legged',
  pointfoot: 'Point-Foot',
  solefoot: 'Sole-Foot',
  dualarm: 'Dual-Arm',
  quadruped: 'Quadruped',
  wheelquad: 'Wheeled Dog',
  humanoid: 'Humanoid',
};

const MODEL_CARD_OVERRIDES: Record<
  string,
  {
    title: string;
    pill: string;
    subtitle_zh: string;
    subtitle_en: string;
  }
> = {
  // LimX Dynamics (8 official models)
  wf_tron1a: {
    title: 'TRON 1',
    pill: '轮足 WF',
    subtitle_zh: '多形态轮足双足机器人',
    subtitle_en: 'Multi-Modal Wheel-Legged Biped',
  },
  pf_tron1a: {
    title: 'TRON 1',
    pill: '点足 PF',
    subtitle_zh: '高动态点足双足机器人',
    subtitle_en: 'Agile Point-Foot Biped',
  },
  sf_tron1a: {
    title: 'TRON 1',
    pill: '双足 SF',
    subtitle_zh: '平脚掌双足机器人',
    subtitle_en: 'Flat-Sole Biped Robot',
  },
  dasf_tron2a: {
    title: 'TRON 2',
    pill: '双臂 DASF',
    subtitle_zh: '多形态双臂具身机器人',
    subtitle_en: 'Dual-Arm Embodied Biped',
  },
  wf_tron2a: {
    title: 'TRON 2',
    pill: '轮足 WF',
    subtitle_zh: '多形态轮足双足机器人',
    subtitle_en: 'Wheel-Legged TRON 2',
  },
  sf_tron2a: {
    title: 'TRON 2',
    pill: '双足 SF',
    subtitle_zh: '多形态平脚双足机器人',
    subtitle_en: 'Sole-Foot TRON 2',
  },
  limx_oli: {
    title: 'Oli',
    pill: 'HU_D04',
    subtitle_zh: '全尺寸通用人形机器人',
    subtitle_en: 'Full-Size General Humanoid',
  },
  limx_luna: {
    title: 'Luna',
    pill: 'HU_L04',
    subtitle_zh: '全尺寸交互人形机器人',
    subtitle_en: 'Interactive Humanoid Robot',
  },

  // Unitree Robotics (12 official models)
  unitree_go2: {
    title: 'Go2',
    pill: '12 DoF',
    subtitle_zh: '新一代具身智能四足狗',
    subtitle_en: 'Next-Gen Embodied Quadruped',
  },
  unitree_go2w: {
    title: 'Go2W',
    pill: '轮足 16 DoF',
    subtitle_zh: '轮足高速四足机器狗',
    subtitle_en: 'Wheeled Quadruped Robot',
  },
  unitree_go1: {
    title: 'Go1',
    pill: '12 DoF',
    subtitle_zh: '经典仿生高动态四足狗',
    subtitle_en: 'Classic Bionic Quadruped',
  },
  unitree_a2: {
    title: 'A2',
    pill: '40 kg',
    subtitle_zh: '行业级高机动四足机器人',
    subtitle_en: 'Industrial Agile Quadruped',
  },
  unitree_as2: {
    title: 'AS2',
    pill: '21 kg',
    subtitle_zh: '紧凑型敏捷四足机器人',
    subtitle_en: 'Compact Agile Quadruped',
  },
  unitree_b2: {
    title: 'B2',
    pill: '83 kg',
    subtitle_zh: '旗舰重载工业四足机器人',
    subtitle_en: 'Heavy-Duty Industrial Quadruped',
  },
  unitree_b2w: {
    title: 'B2W',
    pill: '轮足 87 kg',
    subtitle_zh: '旗舰重载工业轮足机器人',
    subtitle_en: 'Heavy-Duty Wheeled Quadruped',
  },
  unitree_g1: {
    title: 'G1',
    pill: '29 DoF',
    subtitle_zh: '全尺寸通用人形机器人',
    subtitle_en: 'Full-Size General Humanoid',
  },
  unitree_h1: {
    title: 'H1',
    pill: '19 DoF',
    subtitle_zh: '高功率通用全尺寸人形',
    subtitle_en: 'High-Power General Humanoid',
  },
  unitree_h1_2: {
    title: 'H1-2',
    pill: '27 DoF',
    subtitle_zh: '进阶全尺寸通用人形',
    subtitle_en: 'Upgraded Full-Size Humanoid',
  },
  unitree_h2: {
    title: 'H2',
    pill: '31 DoF',
    subtitle_zh: '新一代仿生全尺寸人形',
    subtitle_en: 'Next-Gen Bionic Humanoid',
  },
  unitree_r1: {
    title: 'R1',
    pill: '24 DoF',
    subtitle_zh: '轻量化高机动人形机器人',
    subtitle_en: 'Lightweight Agile Humanoid',
  },
};

export function groupRobotsByCompany(robots: RobotSummary[]): CompanyGroup[] {
  const byCompany = new Map<string, RobotSummary[]>();
  for (const r of robots) {
    const key = r.manufacturer || 'Open Source';
    const list = byCompany.get(key) ?? [];
    list.push(r);
    byCompany.set(key, list);
  }

  const groups: CompanyGroup[] = [];
  for (const [id, list] of byCompany.entries()) {
    const preset = COMPANY_DISPLAY[id];
    const catMap = new Map<string, { id: string; label_zh: string; label_en: string; count: number }>();
    let totalMotions = 0;
    for (const r of list) {
      totalMotions += r.motion_count;
      const existing = catMap.get(r.category);
      if (existing) {
        existing.count += 1;
      } else {
        catMap.set(r.category, {
          id: r.category,
          label_zh: r.category_zh,
          label_en: CATEGORY_EN[r.category] ?? r.category,
          count: 1,
        });
      }
    }
    groups.push({
      id,
      name_zh: preset?.name_zh ?? id,
      name_en: preset?.name_en ?? id,
      tagline_zh: preset?.tagline_zh ?? '开源机器人平台',
      tagline_en: preset?.tagline_en ?? 'Open-Source Robotics Platform',
      robots: list,
      totalMotions,
      categories: Array.from(catMap.values()),
    });
  }
  return groups;
}

export function getRobotCardMeta(robot: RobotSummary, lang: Lang) {
  const over = MODEL_CARD_OVERRIDES[robot.id];
  if (over) {
    return {
      title: over.title,
      pill: over.pill,
      subtitle: lang === 'zh' ? over.subtitle_zh : over.subtitle_en,
    };
  }
  return {
    title: lang === 'zh' ? robot.name_zh : robot.name,
    pill: `${robot.dof} DoF`,
    subtitle: lang === 'zh' ? robot.category_zh : (CATEGORY_EN[robot.category] ?? robot.category),
  };
}
