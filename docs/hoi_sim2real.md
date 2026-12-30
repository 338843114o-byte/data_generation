# 无人售货柜 HOI 合成数据 Sim2Real 现实对齐实施方案

本方案基于 18 张真实无人售货柜顶视广角监控实拍图（覆盖塑料瓶、易拉罐、八宝粥、袋装零食等品类）的分布特征，结合 **Blender 5.3 + MPFB2 + GPU 服务器（Cycles OptiX < 8GB 显存，AI 精修 16–24GB 显存）** 现有管线，制定一套从“几何与姿态对齐”到“物理光学与 AI 域对齐”的完整落地指南。

---

## 一、实拍样本核心特征总结（Real-World 分布拆解）

通过对实拍图的逐帧分析，真实场景与常规合成预设之间存在 4 类核心分布差异：

| 维度 | 实拍高频特征 | 对合成管线的直接启示 |
| :--- | :--- | :--- |
| **身体姿态与站位** | 身体常呈 **30°–70° 侧身**，双脚自然外八或前后迈步；拿取低层/里侧商品时大幅俯身，**头顶、头发甚至侧脸眼镜框**直接入画；偶发同行者双脚入画 | 打破正面固定站姿，引入骨盆下沉、脊柱前倾与侧身旋转，并允许头部边缘入画（大角度姿态须配 Leg IK 锁地与防穿模约束） |
| **手部握姿与左右手** | **塑料瓶**多为直臂拉出、**捏住瓶肩/瓶颈大倾角斜提（30°–85°）**；**易拉罐/八宝粥**多为四指扣顶、罐底朝向镜头；**袋装零食**为捏边/揉捏袋身；**左手抓取**与**极近镜头鱼眼放大**高频出现 | 新握姿需进入 `03_solve_grasps.py` 离线物理闭合求解；左右手覆盖优先采用 3D 空间对称化而非 2D 镜像，保护商品文字正向可读 |
| **非抓取手与衣着配饰** | 扫码开门后，非抓取手（多为左手）极高频**握持智能手机（息屏或亮屏发光）**；衣物涵盖短袖工装、夹克、**蓬松厚重冬装羊羔绒袖口**，偶见白线劳保手套、单肩挎包 | 在角色资产池中加入亮屏/息屏手机模型及加厚冬装袖口近似（`Solidify` + 高 `Sheen`），消除“空手假人感” |
| **环境与相机光学** | 柜外地面多样（**脏水泥地、绿色环氧地坪、户外带草砖地、食堂/便利店地砖**），常带桌椅、塑料凳、地面警示条与电源线；柜内 LED 呈**点阵灯珠反光**；玻璃门有**局部冷凝水雾+清晰腿部/商品倒影**；门框封条有黑斑脏污；快动作带明显**运动模糊**，柜内外光比悬殊 | 放弃单一干净便利店假设，构建多材质地面/家具 Proxy、点阵 LED、起雾反光双层玻璃与真实运动模糊 |

---

## 二、先进技术对齐方案（4 大核心模块与工程安全边界）

### 模块 A：单目 3D 姿态先验提取 + 现有 IK/物理闭合融合

为彻底解决“身体姿态固定、握姿单一”且避免穿模与滑步，采用 **“实拍 3D 先验库 + 离线物理闭合 + Leg IK 锁地”** 架构：

1. **离线批量提取 `real_pose_bank.json`（轨道 B，需外部实拍图与权重）**：
   * **全身姿态（Multi-HMR / SMPLer-X）**：对实拍监控图批量推理，提取 SMPL-X 身体骨骼旋转，按 `stand / bend / squat / lean_head_in` 自动分类打标。
   * **手部握姿（WiLoR / HaMeR）**：裁剪手部区域单独回归 MANO 15 关节 3D 旋转，按包装形态（`bottle_neck`、`can_top`、`pouch_pinch`）存入先验库。
2. **严格防穿模与防滑步落地边界**：
   * **新握姿（瓶肩斜提 / 扣顶 / 捏边）**：**禁止**在 `04_generate_dataset.py` 中直接硬加 `±30°–75°` 腕部倾角。所有新握姿必须进入 `03_solve_grasps.py` 离线重新求解并通过 DQ 物理闭合审计后，才供 `04_generate_dataset.py` 调用。
   * **大角度侧身 / 弯腰 / 蹲下**：必须先在 `01_build_character.py` 补齐**双脚锁地 Leg IK**，并在 `04_generate_dataset.py` 中严格限制在右肩可达包络范围内（或由已通过防穿模校验的姿态库驱动）；未具备 Leg IK 前仅保留安全微扰（`±14°` 偏航与轻度前倾）+ BVHTree 柜门/货架防穿模校验。

### 模块 B：左右手通吃（文字正向保护）与高频交互资产补齐

1. **左右手与左右门覆盖（严禁默认 2D 镜像）**：
   * **为什么不用 2D 水平镜像作为默认**：对 18 类细粒度饮料/零食 SKU，2D 水平镜像会把瓶身品牌文字和 Logo 变成反字，污染模型对文字特征的学习。因此 `05_postprocess.py` 中 `--mirror-prob` **默认严格保持 `0.0`**（仅作为不依赖文字场景的可选开关）。
   * **正确替代方案（3D 空间对称化）**：在 `03_solve_grasps.py` 中对抓握骨骼/手腕轨迹做**左手镜像求解**（只镜像人和柜门朝向，**商品 3D 模型与贴图不镜像**），既覆盖左手抓取和左开门冷柜，又 100% 保证所有商品文字和 Logo 永远正向可读。
2. **左手手机与冬装袖口资产（轨道 A 已落地）**：
   * 构建低模智能手机 `Acc_Left_Phone`（黑屏反光玻璃 + 息屏/亮屏低强度 `Emission`），默认按 **45% 概率**绑定至 `wrist.L`，配合屈肘 `45°–68°` 抬手姿态。
   * 轨道 A 先用现有长袖加厚（向外 `Solidify 7–13mm` + 高 `Sheen Weight = 0.96`）近似厚重冬装袖口（`winter_sleeve_prob = 0.25`）；轨道 B 后续可补充 MPFB2 社区羊羔绒冬装/白线劳保手套资产。

### 模块 C：Cycles GPU OptiX 物理级环境与光学复刻（零错位鱼眼方案）

全面采用 **Cycles GPU OptiX**（`64–128 spp` + `Adaptive Sampling 0.02` + `OpenImageDenoise (RGB_ALBEDO_NORMAL, ACCURATE)` + `AgX` 色彩管理）：

1. **照明与点阵 LED**：
   * 将 `灯带补光1~4` 收窄为细长面光（`size = 0.035m`, `spread = 85°`），`energy` 调至 `~24` 消除过曝；在 `柜内灯带` 表面赋予程序化**黑白点阵 `Emission`**，使玻璃门与瓶身自然反射出成排灯珠高光。
   * 柜外环境光按 `day / night / backlit` 三种模式随机化，`night` 模式同步将柜外吸顶灯与 HDRI 亮度压低 **60%–80%** 还原真实强光比。
2. **双层起雾反光玻璃与门框做旧**：
   * 物理玻璃（`Transmission = 1.0`, `IOR = 1.52`），边缘冷凝水雾 `Roughness (0.015–0.32)` + `Voronoi` 水珠 `Bump` + `Is Shadow Ray` 透明穿透。
   * 对货架、内壁与门框注入 `AO` 角落积灰 + 低幅 `Noise` 污渍（跳过商品、玻璃、灯带与人物皮肤）；货架纵向横条错开消除共面 Z-fighting 黑斑。
3. **多场景 3D 地面与杂物 Proxy**：
   * 配置 **7 套 PBR 地面材质池**（浅灰瓷砖、暖色商场瓷砖、木纹店面、脏旧水泥地、绿色环氧地坪、户外灰砖、带黄色警示胶带地砖），并在柜外角落随机摆放 0–2 个低模凳子/边桌剪影（Mask ID=0）。
4. **手部微观皮肤、运动模糊与零错位鱼眼畸变**：
   * 皮肤采用 Cycles **`RANDOM_WALK_SKIN`** + `AO (3.2cm)` 指缝微红折痕 + 血色斑驳 + 指腹 `Shrinkwrap (-0.5mm)` 微压平；开启物理 `Motion Blur`（`shutter 0.20–0.38`，并校验模糊端点零穿模）。
   * **鱼眼畸变零错位规范**：Blender Compositor 严格保持 `Distortion = 0.0`（仅保留 Fog Glow 与轻微色散），确保渲染阶段的 RGB / Mask / Depth 三者均为无畸变针孔输出；需要鱼眼桶形畸变时，统一在 `05_postprocess.py` 通过 `cv2.initUndistortRectifyMap` 计算同一份映射表，对 RGB/Depth 使用 `INTER_LINEAR`、对 Instance/Amodal Mask 使用 `INTER_NEAREST` 同步 `cv2.remap`（`--fisheye-prob` / `--fisheye-k1`），并在畸变后从 Mask 重算 YOLO/COCO BBox，保证像素级零漂移。

### 模块 D：`07_ai_refine.py` 专属监控 LoRA + 双控三区重绘闭环

在 16–24GB 显存的 GPU 服务器上运行 **Depth + Canny 双控 + 三区渐变重绘 + CCTV 尾段退化**：

1. **专属 Real-Cooler LoRA 接口**：`07_ai_refine.py` 已支持 `--lora-path` 与 `--lora-scale`（推荐 `0.45–0.60`），待轨道 B 使用 40–80 张真实监控图离线训练 `.safetensors` 权重后可直接挂载。
2. **Depth + Canny 双控与三区保护**：Depth（`0.80`）+ Canny（`0.48`）；商品核心区（Pixel 1..99 内缩 2px）100% 像素锁定；手-物接触带（10px 环带）保守融合；背景与皮肤完全精修。
3. **监控 ISP 尾段退化**：LAB 色彩协调 + CMOS 彩噪 + YUV 4:2:0 色度子采样 + JPEG 压缩（Quality 80–91）。
4. **PyTorch / Diffusers 运维依赖策略**：
   * 若复用现有 `torch 2.0.1+cu117` 环境：**锁定经过验证的兼容组合** `diffusers==0.27.2`、`transformers==4.39.3`、`peft==0.10.0`、`accelerate==0.29.3`，稳定运行 SDXL + ControlNet (Depth/Canny) + LoRA，不要强上 Flux。
   * 若部署至独立 GPU 服务器：建议为 `07_ai_refine.py` 单独建立干净 conda 环境（`torch>=2.3 + cu121`），与 Blender 渲染环境彻底解耦。

---

## 三、双轨并行落地路线图

### 轨道 A：纯代码可落地（立即可跑，无外部数据阻塞）

| 任务 | 涉及脚本 | 状态 |
| :--- | :--- | :--- |
| Cycles OptiX + AgX、货架 Z-fighting 修复、窄束点阵 LED、双层起雾玻璃、柜体 AO 做旧 | `scene_realism.py`、`04_generate_dataset.py` | 已落地 |
| 7 套程序化 PBR 地面 Proxy、昼夜/逆光三模式、柜外角落低模家具剪影 | `scene_realism.py`、`04_generate_dataset.py` | 已落地 |
| 皮肤 `RANDOM_WALK_SKIN` + AO 折痕、指腹压平、手腕配饰、左手亮屏/息屏手机、加厚冬装袖口近似、运动模糊、BVH 防穿模/防遮挡 | `scene_realism.py`、`04_generate_dataset.py` | 已落地 |
| 零错位 OpenCV 同步鱼眼畸变（`--fisheye-prob` / `--fisheye-k1`）、默认关闭 2D 镜像（`--mirror-prob 0.0`） | `05_postprocess.py`、`04b_batch_multi_character.py` | 已落地 |
| Depth+Canny 双控三区精修、CCTV 尾段退化、`--lora-path` 接口、PyTorch 2.0.1 依赖锁定 | `07_ai_refine.py`、`linux_setup_4090.sh` | 已落地 |
| 3D 空间左手/左开门镜像求解（商品不镜像）+ 角色双脚锁地 Leg IK | `01_build_character.py`、`03_solve_grasps.py` | 下一阶段代码迭代 |

### 轨道 B：依赖外部数据/资产（分阶段解锁，不阻塞轨道 A）

| 任务 | 依赖输入 | 接入方式 |
| :--- | :--- | :--- |
| 离线构建 `real_pose_bank.json` | 真实实拍监控图（如 `pose.zip`）+ Multi-HMR/SMPLer-X & WiLoR/HaMeR 权重 | `00_extract_real_poses.py` -> `04_generate_dataset.py` (`pose_bank`) |
| 离线训练 Real-Cooler SDXL LoRA | 40–80 张裁去时间戳的真实监控图 + `kohya_ss` / `ai-toolkit` | 产出 `.safetensors` -> `07_ai_refine.py --lora-path` |
| 扩展真实冬装外套 / 白线劳保手套网格 | MPFB2 社区免费 `.mhclo` 资产包 | 写入 `configs/dr_characters_asian.json` 后重跑 `02_randomize_characters.py` |

---

## 四、质量验收标准

1. **几何与标注一致性**：随机抽检 100 帧，手指-商品接触误差 `< 1mm`（BVH 零穿模、零门框截断）；开启同步 OpenCV 鱼眼畸变时 Mask 与 RGB 像素级零漂移；AI 精修前后商品核心区 Mask（Pixel 1..99）IoU `> 0.98`，Logo 文字正向无畸变。
2. **分布覆盖度**：左手持手机占比 `35%–50%`，加厚冬装袖口与多样式上装覆盖完整，夜间强光比与 7 套多样地面均匀覆盖；3D 左手镜像求解上线后左右手抓取比例接近 `1:1` 且商品文字 100% 正向。
3. **视觉盲测（Sim2Real）**：合成图与真实监控图混合缩小至 720p/1080p 盲测，在点阵灯带倒影、玻璃雾化、脚底投影、手部肤色与运动模糊自然度上无明显 CG 塑料感或悬浮感。
