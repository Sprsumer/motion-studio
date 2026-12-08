export type Lang = 'zh' | 'en';
export type Theme = 'light' | 'dark';
export type ViewMode = 'composer' | 'catalog' | 'inspector';

export type RobotCategory =
  | 'wheelfoot'
  | 'pointfoot'
  | 'solefoot'
  | 'dualarm'
  | 'quadruped'
  | 'wheelquad'
  | 'humanoid';

export interface RobotSummary {
  id: string;
  name: string;
  name_zh: string;
  manufacturer: string;
  category: RobotCategory;
  category_zh: string;
  dof: number;
  mass_kg: number;
  motion_count: number;
  thumbnail?: string;
  source_repo: string;
  license: string;
}

export interface SiteIndex {
  version: string;
  default_robot: string;
  robots: RobotSummary[];
}

export interface JointSpec {
  index: number;
  name: string;
  body: string;
  pos: [number, number, number];
  axis: [number, number, number];
  qpos0: number;
  limited: boolean;
  range: [number, number];
}

export interface BodyJointRef {
  col: number;
  name: string;
  pos: [number, number, number];
  axis: [number, number, number];
  qpos0: number;
}

export interface GeomSpec {
  name: string;
  type: 'mesh' | 'box' | 'sphere' | 'capsule' | 'cylinder';
  pos: [number, number, number];
  quat: [number, number, number, number]; // wxyz
  size: [number, number, number];
  rgba: [number, number, number, number];
  mesh?: string;
}

export interface BodySpec {
  name: string;
  parent: string | null;
  pos: [number, number, number];
  quat: [number, number, number, number]; // wxyz
  mass: number;
  joints: BodyJointRef[];
  geoms: GeomSpec[];
}

export interface RobotManifest {
  id: string;
  name: string;
  name_zh: string;
  manufacturer: string;
  category: RobotCategory;
  category_zh: string;
  source_repo: string;
  license: string;
  description: string;
  description_zh: string;
  dof: number;
  mass_kg: number;
  root_body: string;
  default_root_pos: [number, number, number];
  default_root_quat: [number, number, number, number];
  default_joint_pos?: number[];
  thumbnail?: string;
  default_camera: {
    pos: [number, number, number];
    target: [number, number, number];
  };
  default_pd: Record<string, Record<string, string | number>>;
  composer_enabled: boolean;
  joint_names: string[];
  joints: JointSpec[];
  bodies: BodySpec[];
  mesh_total_kb: number;
}

export interface PhaseSegment {
  start_frame: number;
  end_frame: number;
  label: string;
  label_zh: string;
}

export interface ComposerPoseOption {
  id: string;
  label: string;
  label_zh: string;
}

export interface ComposerMotionOption {
  id: string;
  label: string;
  label_zh: string;
  variants: ComposerPoseOption[];
}

export interface ComposerPoseGroup extends ComposerPoseOption {
  pose_ids: string[];
}

export interface ComposerSchema {
  start_poses: ComposerPoseOption[];
  end_poses: ComposerPoseOption[];
  pose_groups?: ComposerPoseGroup[];
  motions: ComposerMotionOption[];
}

export interface MotionEntry {
  id: string;
  title: string;
  title_zh: string;
  summary: string;
  summary_zh: string;
  category: string;
  category_zh: string;
  source: string;
  tags: string[];
  difficulty: 'easy' | 'medium' | 'hard' | 'acrobatic';
  file: string;
  file_size_kb: number;
  frames: number;
  fps: number;
  duration_s: number;
  flight_time_s: number;
  max_root_z: number;
  min_root_z: number;
  net_pitch_deg: number;
  peak_pitch_deg: number;
  phases: PhaseSegment[];
  schematic_frames: number[];
  composer?: {
    start: string;
    motion: string;
    variant: string;
    end: string;
  } | null;
  quality?: {
    ground_penetration_ok: boolean;
    finite_ok: boolean;
    supermimic_compatible: boolean;
  };
}

export interface RobotCatalog {
  robot_id: string;
  composer_schema?: ComposerSchema;
  motions: MotionEntry[];
}

export interface LoadedTrajectory {
  fps: number;
  numFrames: number;
  numJoints: number;
  jointNames: string[];
  rootPosW: Float32Array;     // [T * 3]
  rootQuatW: Float32Array;    // [T * 4] wxyz
  rootLinVelW: Float32Array;  // [T * 3]
  rootAngVelW: Float32Array;  // [T * 3]
  jointPos: Float32Array;     // [T * J]
  jointVel: Float32Array;     // [T * J]
  rawNpzBytes?: Uint8Array;
}
