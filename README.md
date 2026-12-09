# Robot Motion Studio / 机器人轨迹工作室

开源多机器人 3D 运动轨迹预览、校验与导出平台，面向 **SuperMimic / mjlab / BeyondMimic** 等强化学习动作模仿训练管线。

轨迹库包含 **20 款开源机器人、622 条 50 Hz 轨迹**，部分基于网络开源动作/轨迹复现，部分由 MuJoCo 闭环物理仿真与正运动学/接触校正生成。

---

## 目录结构

```text
motion-studio/
├── external_motions/                 # 网络开源参考数据（仅数据，不执行）
│   ├── quadruped_reference/          # 轮足四足 catalogue + 104 decoded 50 Hz tracks
│   └── humanoid_external/            # MOSAIC G1 精选开源轨迹源文件
├── pipeline/                         # Python 离线资产解析 + 轨迹重定向/录制 + 格式转换
│   ├── model_ingest.py               # 从开源 MJCF XML 提取运动学树 + 导出紧凑 GLB 网格 + robot.json
│   ├── mujoco_recorder.py            # MuJoCo 50 Hz 物理仿真轨迹录制（输出 SuperMimic 标准 8 字段 .npz）
│   ├── dataset_importer.py           # 外部 CSV / .npz 转标准格式
│   ├── quadruped_reference.py        # 轮足四足参考 → Go2W/B2W/四足机器狗的重定向 + MuJoCo 接触校正
│   ├── motion_io.py                  # 共享标准 .npz 写入与 catalog entry 工具
│   ├── humanoid_external.py          # MOSAIC/PHUMA/OmniRetarget 人形轨迹导入
│   ├── procedural_gait.py            # 双足步行 / 奔跑 / 转向 / 原地旋转步态生成
│   ├── skating_motions.py            # 双轮足滑行 / 压弯 / 燕式 / 交叉压步
│   ├── stance_motions.py             # TRON 1 WF 单腿支撑、换撑、原地旋转与低姿滑行
│   ├── verify_physics.py             # 全量 .npz 物理/姿态/接触/保真度审计
│   └── build_all.py                  # 一键构建 20 款机器人模型与全部 50 Hz 轨迹，并用 mjlab MotionLoader 验真
└── web/                              # React 19 + TypeScript + Tailwind CSS v4 + Three.js 前端
    ├── public/data/                  # 离线生成的 index.json、robot.json、meshes/*.glb、catalog.json、motions/*.npz
    └── src/
        ├── engine/                   # 纯前端 .npz/.npy/.csv 编解码、GLB 机器人加载、实时 FK 与程序化地形
        ├── components/               # 顶部机器人切换、3 联 3D 示意横幅、组合选择器、目录、3D 播放器、物理曲线、本地验片器
        └── i18n/                     # 中英文双语词典
```

---

## 内置开源机器人与轨迹库（20 款官方机型 · 622 条 50 Hz 轨迹）

所有轨迹均以 **50 Hz** 导出；网络开源参考轨迹经真实 MuJoCo 正运动学足端/轮端接触校正，其他动作在 **MuJoCo** 中闭环录制或经 FK 足端接触校正，并通过 `mjlab.tasks.tracking.mdp.commands.MotionLoader` + `ForwardKinematics` 全量校验（安装 mjlab 时启用）；每款机型均离线渲染了自然站姿透明 3D 缩略图（`thumb.png`）：

| 厂商 | 机器人型号 | 分类 | DoF | 模型来源 | 轨迹数 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **逐际动力 LimX** | `TRON 1 (WF_TRON1A)` | 轮足双足 | 8 | `limxdynamics/tron1-robot-description` | 80 |
| **逐际动力 LimX** | `TRON 1 (PF_TRON1A)` | 点足双足 | 6 | `limxdynamics/tron1-robot-description` | 31 |
| **逐际动力 LimX** | `TRON 1 (SF_TRON1A)` | 双足脚掌 | 8 | `limxdynamics/tron1-robot-description` | 33 |
| **逐际动力 LimX** | `TRON 2 (DASF_TRON2A)` | 双臂具身 | 26 | `limxdynamics/tron2-robot-description` | 6 |
| **逐际动力 LimX** | `TRON 2 (WF_TRON2A)` | 轮足双足 | 10 | `limxdynamics/tron2-robot-description` | 12 |
| **逐际动力 LimX** | `TRON 2 (SF_TRON2A)` | 双足脚掌 | 10 | `limxdynamics/tron2-robot-description` | 12 |
| **逐际动力 LimX** | `LimX Oli (HU_D04)` | 人形机器人 | 31 | `limxdynamics/humanoid-description` | 6 |
| **逐际动力 LimX** | `LimX Luna (HU_L04)` | 人形机器人 | 27 | `limxdynamics/luna-description` | 6 |
| **宇树 Unitree** | `Go2` | 四足机器狗 | 12 | `unitreerobotics/unitree_mujoco` | 38 |
| **宇树 Unitree** | `Go2W` | 轮足机器狗 | 16 | `unitreerobotics/unitree_mujoco` | **104** |
| **宇树 Unitree** | `Go1` | 四足机器狗 | 12 | `mujoco_menagerie` / `mjlab_research` | 40 |
| **宇树 Unitree** | `A2` / `AS2` / `B2` | 四足机器狗 | 12 | `unitreerobotics/unitree_mujoco` | 38 × 3 |
| **宇树 Unitree** | `B2W` | 轮足机器狗 | 16 | `unitreerobotics/unitree_mujoco` | **104** |
| **宇树 Unitree** | `G1` | 人形机器人 | 29 | `unitreerobotics/unitree_mujoco` / `mjlab_research` | 12 |
| **宇树 Unitree** | `H1` / `H1-2` / `H2` / `R1` | 人形机器人 | 19–31 | `unitreerobotics/unitree_mujoco` | 6 × 4 |

### 轮足四足轨迹库（Go2W / B2W）

- **3 种起始/结束姿态**：`Q` 四轮站立、`H` 后轮直立、`F` 前轮倒立。
- **5 类中间动作**：
  - `jump`：原地跳跃（0° / 180° / 360° 转体）；
  - `flip`：纵向空翻（前/后 × 标准/加一圈，按姿态组合为 180°–810°）；
  - `roll`：左/右侧向空翻 360°；
  - `twist`：空翻 + 180° 转体；
  - `transition`：Q/H/F 之间的直接姿态过渡。
- 共 **104 条**轨迹/机型；变体按当前起始/结束姿态自动过滤（例如 H→Q 不存在前翻加一圈）。
- 无轮四足（Go1/Go2/A2/AS2/B2）各复现 **31 条**代表性动作（Q→Q 跳跃、前后/侧空翻、后空翻+转体、Q↔H/Q↔F 过渡与空翻，以及各姿态组合的 **“加一圈”720°/810°/630°/540° 空翻**），仅映射腿部关节，忽略轮关节。

### 双足与轮足动作复现

- **人形机器人**：保留各机型原生/物理动作（翻转、跳跃、深蹲、上肢动作等）；G1 另外接入 5 条 MOSAIC 开源动捕轨迹（CDLA-Permissive-2.0）。
- **TRON 双足系列（WF/PF/SF/TRON2 WF/SF）**：新增原地踏步、前向步行、前向奔跑、后退步行、左/右转弯、原地左/右转；点足/脚掌采用 FK 贴地程序化步态，轮足采用轮速差动 + 根轨迹航向。轮足的前向奔跑改为持续加速滑跑（不再上下弹跳），垂直方向保持稳定。SF 原先失稳的「交替踏步」已替换为直立原地踏步；PF 后空翻经 2.8 Hz 根轨迹低通 + 落地单调回稳消除抖动；WF 站立/跳跃加入差动轮偏航阻尼，垂直跳结束航向误差从 52° 降到 <0.1°。
- **TRON 1 WF 花样滑行**包括平滑滑行、蛇形绕桩、燕式平衡、交叉压步，以及低姿滑行、滑行中下蹲和滑行中起身。
- **TRON 1 WF 姿态组合**支持双腿站立、双腿低姿下蹲、左腿支撑和右腿支撑，覆盖 16 种起止姿态配对。原地旋转提供 720° 左腿和右腿旋转，以及 360° 原地左转和右转。低姿下蹲可保持、向左右旋转、滑行，或与站立和单腿支撑互相过渡。组合器根据起止姿态筛选可选动作。新增轨迹为 MuJoCo FK 接触校正后的运动学参考。
- **TRON 1 WF 花滑动作**新增 28 条：燕式/蹲踞/后仰旋转（左右腿）、换足旋转、联合旋转（左右腿）、燕式旋转入场（左右腿）、3 字转、括弧步、捻转步、莫霍克步、圆形弧线、8 字滑行、横一字、伊娜·鲍尔、弓箭步、蹲踞滑行（左右腿）。旋转按单轮支撑接触点定轴，滑行与步法保持轮端贴地。WF 没有腾空偏航执行器，因此未加入空中转体跳；真实物理跳跃见 `wf_vertical_jump`（MuJoCo 闭环屈膝—蹬伸—腾空—落地）。
- **TRON 1 PF/SF 技巧动作**：新增冲刺、侧移步、葡萄藤步、左右 pivot、斜坡行走；PF 另有点足踢腿/平衡/舞蹈，SF 另有脚跟-脚尖步行、提踵、弓步/分腿蹲、华尔兹方步、探戈步、芭蕾旋转和多种踢腿。PF 31 条、SF 33 条，均通过 MuJoCo 物理/接触审计。
- **各机型原生动作**：MuJoCo 闭环物理仿真得到的前/后/侧空翻、垂直跳、前向跃步、小跑、巡航、鞠躬、拳击、挥手、深蹲等。

### 外部人形数据集

- **MOSAIC G1**：已接入 5 条精选轨迹（光学动捕 3 条、惯性动捕舞蹈 1 条、生成日常动作 1 条），50 Hz，许可证 CDLA-Permissive-2.0；源文件位于 `external_motions/humanoid_external/mosaic/`。
- **PHUMA**：G1/H1-2，约 76k clips / 73h，HF 发布版 Apache-2.0；数据包 3.4GB，当前未打包进站点。
- **OmniRetarget**：G1，约 4h，NPZ `qpos+fps`，MIT；压缩包约 300MB，当前未打包进站点。
- **xwbc-retarget-data**：G1/H1/H1-2/H2/R1 等，NPZ，MIT；单机型 5–8GB，适合按需下载。
- **LAFAN1 / SuperMimic W&B**：动作丰富，但上游 LAFAN1 为 CC BY-NC-ND 4.0，公开站点未直接再分发；可通过 W&B registry 或 HF CSV 自行获取。

### 轨迹预览地形

播放器进度条右侧的地形按钮可循环切换 **平地、波浪、随机起伏、随机箱块、金字塔台阶、金字塔斜坡、TRON 1 混合地形**。地形在浏览器端按 mjlab / IsaacLab 开源地形定义和 TRON 1 `BLIND_ROUGH_TERRAINS` 配置生成，无需额外下载；平地保留原网格地面，其他地形会同步抬升机器人和运动尾迹。地形仅用于预览，轨迹本身仍是导出的 MuJoCo 参考。

---

## 克隆后的准备

`external_models/`（第三方 LimX / Unitree MJCF 与网格，约 460 MB）未纳入 git；克隆后如需重新构建模型资产或轨迹，先运行：

```bash
python pipeline/fetch_models.py
```

`web/public/data/` 已包含本次生成的 622 条轨迹、`catalog.json`、`index.json` 与 GLB 网格，因此只预览网站时不需要重新构建。

## 在线部署（GitHub Pages，免费）

当前使用 **gh-pages 分支**发布静态构建产物，源码保留在 `main`：

- 在线地址：`https://sprsumer.github.io/motion-studio/`
- 发布方式：`cd web && ./deploy_gh_pages.sh`，脚本会以 `VITE_BASE=/motion-studio/` 构建并推送 `gh-pages`
- 仓库 **Settings → Pages → Build and deployment → Source** 选择 **Deploy from a branch → gh-pages / (root)**
- 轨迹与 GLB 网格作为静态资源一起发布，网页内可直接下载单条 `.npz`；完整项目也可通过 GitHub **Code → Download ZIP** 获取
- 当前站点资源约 188 MB、最大单文件 5.2 MB，低于 GitHub Pages 的 1 GB 站点限制
- 也可以免费接到 Cloudflare Pages / Netlify / Vercel：构建目录 `web`、命令 `npm run build`、输出 `web/dist`

## 快速启动网站

```bash
# 确保 Node >= 20 在 PATH 中（若使用 nvm）
export PATH="$HOME/.nvm/versions/node/v24.18.0/bin:$PATH"

cd web
npm install
# 国内网络可选用镜像：npm install --registry=https://registry.npmmirror.com
npm run dev
```

浏览器打开：`http://localhost:5173`

生产构建：

```bash
npm run build
npm run preview
```

---

## 离线重新生成模型资产与轨迹

在仓库根目录创建虚拟环境并安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`mjlab` 的 `MotionLoader` 校验为可选项；如需启用，请按 `mjlab_research` 的方式安装 `torch` 与 `mjlab`。

```bash
python pipeline/build_all.py
```

该脚本会自动完成：
1. 解析各机器人的开源 MJCF 文件并导出 `web/public/data/<robot_id>/robot.json` 与 `meshes/*.glb`；
2. 解码/重定向网络开源参考库，生成双足步行/转向、轮足花样滑行与技巧动作，并录制各机型 MuJoCo 闭环动作，输出 `motions/*.npz`；
3. 生成前端所需的 `index.json` 与 `catalog.json`；
4. 调用 `mjlab` 的 `MotionLoader` 对每一条 `.npz` 进行字段、形状、四元数范数和 FK 兼容性校验。

目录一致性审计（Go2W/B2W 与网络开源参考逐项比对）：

```bash
python pipeline/verify_quadruped_catalogue.py
```

独立物理审计（姿态/接触/旋转保真度/地面穿透/速度一致性）：

```bash
# 报告模式（输出全部结果，退出码 0）
python pipeline/verify_physics.py

# CI 严格模式（存在未通过项时返回非零退出码）
python pipeline/verify_physics.py --strict
```

当前验证结果：

- **轮足四足目录一致性**：Go2W/B2W 各 104 条，9 种起止姿态组合、5 类动作的数量与网络开源参考逐项一致（`pipeline/verify_quadruped_catalogue.py`）。
- `mjlab MotionLoader + ForwardKinematics`：**622/622** 条 `.npz` 字段、形状、四元数范数与 FK 兼容。
- 独立物理审计（`pipeline/verify_physics.py`）通过 **603/622** 条，其中 WF_TRON1A **80/80**、PF_TRON1A **31/31**、SF_TRON1A **33/33**、G1 **11/12** 条。WF 姿态/换撑轨迹额外检查左右轮支撑、换腿时的双轮接触和支撑点漂移；花滑轨迹检查旋转方向和圈数，以及圆形/8 字路径。其余 19 条标记来自已有轨迹，包括部分四足空翻与步态、G1 `power_reach` 和 TRON 2 WF 前空翻。

---

## 扩展新机器人与外部轨迹

### 1. 添加来自 GitHub 的新开源机器人（MJCF / URDF）

1. 将目标开源仓库（如 `mujoco_menagerie` 中的 `unitree_go2`、`unitree_h1`、`boston_dynamics_spot`、`anybotics_anymal_c` 等）的 MJCF XML 放到本地；
2. 在 `pipeline/build_all.py` 中添加一个 `RobotMeta` 条目并实现/关联对应轨迹；
3. 运行 `python pipeline/build_all.py`，网站会自动在顶部机器人切换器中呈现新机器人及其 3D 模型。

### 2. 导入外部数据集（外部 `.csv`、BeyondMimic / OmniRetarget `.npz`）

```bash
python pipeline/dataset_importer.py \
  /path/to/external_motion.csv \
  web/public/data/unitree_g1/motions/my_walk.npz \
  --robot-json web/public/data/unitree_g1/robot.json \
  --input-fps 30 \
  --output-fps 50
```

也可以直接在网站右上角点击 **「本地 `.npz` / `.csv` 验片」**，将任意本地轨迹文件拖拽到浏览器中，立即在当前选中的 3D 机器人上回放、检查物理曲线并转换格式导出。

---

## 双足空翻动力学说明

- 所有双足空翻均由 MuJoCo 闭环 `mj_step` 录制（`source = MuJoCo Physics`），不是关键帧插值。
- 部分起跳/姿态预设使用 `qfrc_applied` 虚拟辅助力（见 `pipeline/flip_motions.py` 与 `pipeline/flip_params/`）。这些参考轨迹与辅助力条件下的动力学一致，但**不等于纯关节执行器可独立完成**；用于训练前建议先跑 tracking 策略复验。
- 已为 PF/SF/WF 及人形翻转加入落地制动/单调回稳，末端水平速度降到约 0.01–0.07 m/s；WF 垂直跳加入差动轮偏航阻尼，结束航向误差从 52° 降到 <0.1°。
- `pipeline/verify_physics.py` 会逐机器人报告 COM 弹道、地面接触、末端速度与倾角；`pipeline/verify_flip_dynamics.py` 是实验性的飞行段辅助力/关节力矩裕度审计。

## 在 SuperMimic / mjlab 中直接使用导出的 `.npz`

从网站点击 **「SuperMimic `.npz`」** 下载任意轨迹（例如 `unitree_go2w_Q2Q_backflip_360.npz`），其内部严格符合 `mjlab_research` / SuperMimic 标准 8 字段协议：

- `fps`: `(1,)` float32 (`50.0`)
- `joint_names`: `(J,)` 字符串数组（与 MJCF 关节名一一对应）
- `root_pos_w`: `(T, 3)` float32，世界系质心位置
- `root_quat_w`: `(T, 4)` float32，`wxyz` 顺序且符号连续
- `root_lin_vel_w`: `(T, 3)` float32，世界系线速度
- `root_ang_vel_w`: `(T, 3)` float32，世界系角速度
- `joint_pos`: `(T, J)` float32，关节角
- `joint_vel`: `(T, J)` float32，关节角速度

在 SuperMimic 训练命令中直接通过 `--motion-file` 指定下载的文件即可：

```bash
cd /path/to/supermimic
uv run train <your-tracking-task-id> \
  --motion-file /path/to/unitree_go2w_Q2Q_backflip_360.npz \
  --env.scene.num-envs 4096
```

同时支持一键导出：
- **BeyondMimic `.npz`**：前端通过实时 FK 自动补齐全部刚体的 `body_pos_w` / `body_quat_w` / `body_lin_vel_w` / `body_ang_vel_w`；
- **外部 `.csv`**：无表头 `[root_xyz, root_xyzw, joint_pos...]` 标准格式，兼容常见 Retargeting 工具链。
