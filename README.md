# MPFB2 写实人物 + v5 多姿态物理抓握合成数据管线

本目录是面向无人售货柜场景的**写实手物交互（HOI）合成数据生成工程**，基于 **Blender 5.3 + MPFB2（CC0 开源写实人物）** 构建，覆盖全部 **18 类货架商品（9 类圆柱 + 9 类盒/桶/袋装）**，每类商品配备 **2–3 套经物理顺序闭合仿真与 Blender 双四元数蒙皮（DQ）审计的真实人类抓握姿势**。

---

## 1. 目录结构

```text
mpfb2_v3/
├─ README.md                                  # 项目文档与运行指南
├─ assets/
│  ├─ Vending_MPFB2_人物底座.blend            # MPFB2 写实人物底座场景（已升级皮肤/指甲材质、去除破面背景、接入室内 HDRI）
│  └─ hdris/                                  # 4 张 CC0 真实室内商场/门店 HDRI（Poly Haven）
├─ configs/
│  ├─ sku_grips_v5.json                       # 全部 18 类商品 × 39 套男性标准手型多姿态物理握持库（含 ref_wrist_mat 与 DQ 审计）
│  ├─ sku_grips_v5_female.json                # 全部 18 类商品 × 39 套东亚女性纤细手型专属物理握持库（中位误差 -0.69 mm）
│  ├─ dr_characters_asian.json                # 6 位黄种人（3 男 + 3 女）多体型/长短袖/服装域随机化角色清单
│  └─ comfyui_sim2real_depth_inpaint.json     # Step 2B ComfyUI SDXL + ControlNet Depth + Mask 精修工作流模板
├─ scripts/
│  ├─ mpfb_common.py                          # 公共骨骼/姿态/物体 3D 变换模块（供各脚本复用）
│  ├─ scene_realism.py                        # [Phase 1–3] Cycles OptiX/AgX、Z-Fighting 修复、冷柜玻璃、3D 便利店空间、东亚皮肤/指腹形变/手表配饰/动态站姿、CCTV 光学合成器
│  ├─ 01_build_character.py                   # [步骤 1] 生成/自定义 MPFB2 写实人物底座（性别/肤色/服装/手型/HDRI）
│  ├─ 02_randomize_characters.py              # [步骤 2A] 按黄种人清单批量生成 6 个不同性别/长短袖/服装的人物底座
│  ├─ 03_solve_grasps.py                      # [步骤 3] v5 多姿态物理顺序闭合抓握仿真器（支持主动指/自由放松指）
│  ├─ 04_generate_dataset.py                  # [步骤 4] 单人物批量渲染（默认 Cycles GPU OptiX + 16-bit Depth + 精确遮挡 Mask + 动态站姿 + 运动模糊）
│  ├─ 04b_batch_multi_character.py            # [步骤 2A] 多人物批量调度器（自动轮换 6 位黄种人及对应男女抓握库并合并导出）
│  ├─ 05_postprocess.py                       # [步骤 5] 后处理：解码实例 Mask、可见率、完整框、导出 YOLO/COCO 与 ISP 退化图
│  ├─ 06_render_previews.py                   # [工具] 渲染无遮挡多视角握持审计图
│  └─ 07_ai_refine.py                         # [Phase 3] 服务器端双控（Depth+Canny）三区渐变 Mask 保护 AI Sim2Real 精修器（支持 Diffusers / ComfyUI / A1111）
└─ previews/
   ├─ MPFB2_v3_效果总览对比.png                # 旧低模手 vs MPFB2 写实手及参考图 #1 对比
   ├─ MPFB2_v4_物理闭合全视角审计.png           # 6 类包装常规握持无遮挡三视角审计
   ├─ MPFB2_v5_多样化手势审计.png              # 6 类新增多样化手势审计（瓶盖顶抓/袋角捏持/盒端捏拉/桶面侧提）
   ├─ MPFB2_Step1_HDRI_深度与材质升级预览.png  # Step 1 皮肤/指甲材质升级 + 室内 HDRI + 16-bit 深度图预览
   ├─ MPFB2_Step2A_多人物黄种人域随机化预览.png # Step 2A 6 位黄种人（3 男 3 女，长短袖/毛衣/夹克）批量渲染对比
   ├─ MPFB2_Step2B_Mask保护精修管线预览.png    # Step 2B 16-bit 深度 + 严格商品像素锁定 Mask 精修管线审计
   ├─ MPFB2_Phase1_Cycles物理底座与3D门店预览.png # Phase 1 Cycles OptiX + 清澈冷凝玻璃 + 货架零黑斑 + 3D 便利店地面投影
   ├─ MPFB2_Phase2_人物手部写实与配饰预览.png  # Phase 2 RANDOM_WALK_SKIN + AO 折痕 + 指腹压平 + 自动贴合金属手表 + 毛衣绒感
   └─ MPFB2_Phase3_双控三区精修审计.png        # Phase 3 自动 Canny + 绿/黄/红三区 Mask + CCTV 编解码对齐审计
```

---

## 2. 已支持的多样化抓握模式（Grasp Taxonomy）

`03_solve_grasps.py` 通过**精确形态键网格（误差 < 0.001 mm）+ 外部射线 SDF + 逐指节二分物理闭合（`MCP→PIP→DIP`）+ 主动指/自由放松指分离**，为不同包装自动匹配不同手腕与手指姿态：

| 商品类别 | 包含 SKU | 已配置抓握模式 |
| --- | --- | --- |
| **高瓶/塑料瓶** | 水溶C100、可口可乐、百岁山、中沃体质能量、外星人电解质、茶π | `cyl_side_wrap`（侧身掌心包握）、`cyl_top_cap_claw`（瓶盖/瓶肩顶抓，瓶身向前延伸）、`cyl_precision_3finger`（三指轻捏，无名指小指放松） |
| **矮罐/易拉罐** | 东鹏特饮、银鹭八宝粥、CoCo罐 | `cyl_side_wrap`（全指包握）、`cyl_precision_3finger`（三指轻捏） |
| **1L 大瓶装** | 冰红茶 | `large_bottle_shoulder`（瓶肩收窄段包握）、`cyl_top_cap_claw`（瓶盖顶抓） |
| **小利乐盒** | 王老吉、酸酸乳（原味/草莓/蓝莓） | `box_side_wrap`（折角贴棱盒握）、`box_end_pinch`（三指端头轻捏） |
| **长条饼干盒** | 奥利奥（原味/草莓） | `long_box_wrap`（中段对向夹握）、`box_end_pinch`（三指端头抽出） |
| **宽口桶面** | 康师傅桶面 | `bucket_top_rim`（桶盖五指宽爪扣缘）、`bucket_side_rim`（前臂外旋侧提桶檐） |
| **膨化零食袋** | 魔法士 | `pouch_corner_pinch`（仅拇+食 2 指捏袋角，中/无名/小指放松）、`pouch_flat_pinch`（直指上缘平捏） |

---

## 3. 快速使用指南（Windows PowerShell）

```powershell
$blender = "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
$dir     = "C:\Users\一天\Desktop\数据生成\new-chat-1\mpfb2_v3"
$blend   = "$dir\assets\Vending_MPFB2_人物底座.blend"
$orig    = "C:\Users\一天\Desktop\数据生成\3D\Vending_材质版_货架包装商品_新增3款_右货柜摄像头_柜角外视版_手握可乐.blend"

# 【最常用】直接用已解好的 18 类 × 39 套多姿态握持库批量生成合成数据 + 导出 YOLO/COCO
# 默认已开启：3D IK 手腕轨迹随机化 + 货架随机缺货/歪斜 + LED 亮度/色温随机化 + 12% 空手负样本 + 可见率/完整框统计
$out = "$dir\output_dataset"
$env:SYNTH_ARGS = "{`"n`":36,`"seed`":20261224,`"out`":`"$($out -replace '\\','\\')`",`"engine`":`"EEVEE`",`"samples`":24}"
& $blender -b $blend --python "$dir\scripts\04_generate_dataset.py"
python "$dir\scripts\05_postprocess.py" $out --min-vis 0.15 --isp
```

### `04_generate_dataset.py` 支持的高级随机化参数（`SYNTH_ARGS`）

- `engine`：`"EEVEE"`（默认，约 25–30 s/帧）或 `"CYCLES"`（GPU OptiX + OpenImageDenoise，玻璃与手部零颗粒噪点）
- `samples`：渲染采样数（EEVEE 建议 16–24，Cycles 建议 32–48）
- `ik_trajectory`：默认 `true`，在货柜 3D 取货空间内随机采样手腕位置与腕角，用解析 2-Bone IK 联动整条手臂和手中商品
- `empty_hand_ratio`：默认 `0.12`（12% 空手伸入负样本，降低上线误报）
- `shelf_dropout`：默认 `[0.10, 0.35]`（每帧随机隐藏 10%–35% 非手持货架商品，模拟动态缺货）
- `light_rand`：默认 `true`（随机调整灯带亮度 0.72–1.35× 与色温 3600K–6500K）
- `hdri_rand`：默认 `true`（自动轮换 `assets/hdris/` 下 4 张 CC0 室内门店 HDRI，随机 Z 轴旋转 0–360° 与环境光强度，彻底替代原灰色破面背景）
- `export_depth`：默认 `true`（额外导出 `depth/depth_XXXX.png` 16-bit ControlNet 逆深度图，渲染时自动隐藏透明玻璃门，供后续 AI Sim2Real 写实精修直接使用）
- `amodal_mask`：默认 `true`（自动渲染无遮挡 Mask，在 `samples.json` 与 `coco.json` 中输出精确可见率 `visibility_ratio` 与完整框 `amodal_bbox`）
- `05_postprocess.py` 参数：`--min-vis 0.15`（标记可见率低于 15% 的极端遮挡样本）、`--isp`（额外输出 `images_isp/` 模拟真实监控相机曝光/轻微模糊/传感器噪声/JPEG 压缩）

### 进阶操作（GPU 服务器照片级全链路：Phase 1 + Phase 2 + Phase 3）

```powershell
# A. 一键构建 6 位黄种人人物底座（3 男 3 女，浅灰/米白/橄榄绿毛衣、短袖 Polo/T恤裸臂、深蓝夹克）
# 产物保存到 assets/dr_characters/（已加入 .gitignore 不占 Git 空间，可随时复现）
python "$dir\scripts\02_randomize_characters.py"

# B. 服务器端默认 Cycles GPU OptiX 批量出图（含 3D 便利店空间、清澈冷凝玻璃、RANDOM_WALK_SKIN、指腹压平、手表配饰、动态站姿、3D 运动模糊、16-bit Depth、精确遮挡 Mask）
$out_multi = "$dir\output_multi_char"
python "$dir\scripts\04b_batch_multi_character.py" --n 300 --seed 20261224 --out $out_multi --engine CYCLES --samples 64 --isp
# （本地快速预览可切 --engine EEVEE --samples 20）

# C. Phase 3 — 服务器端双控（16-bit Depth + 自动 Canny）+ 三区渐变 Mask 保护 AI Sim2Real 精修
# C1. 在 16-24GB+ GPU 服务器直接用 PyTorch Diffusers（SDXL + Multi-ControlNet Depth/Canny + YUV 4:2:0 监控对齐）：
python "$dir\scripts\07_ai_refine.py" $out_multi --backend diffusers --scope person_and_bg --denoise 0.36 --cctv-finish --compare

# C2. 或连接 ComfyUI（使用 configs/comfyui_sim2real_depth_inpaint.json 双控工作流）：
python "$dir\scripts\07_ai_refine.py" $out_multi --backend comfyui --server http://127.0.0.1:8188 --denoise 0.36 --cctv-finish --compare

# C3. 或连接 A1111/Forge WebUI：
python "$dir\scripts\07_ai_refine.py" $out_multi --backend a1111 --server http://127.0.0.1:7860 --denoise 0.36 --cctv-finish --compare

# C4. 无 GPU 时可先用离线光度模式验证三区 Mask 锁定与 Canny 提取：
python "$dir\scripts\07_ai_refine.py" $out_multi --backend local_photofx --cctv-finish --save-masks --compare

# D. 自定义单个人物外观（换性别/服装/颜色）重建默认人物底座
$env:MPFB_ARGS = '{"gender":0.0,"skin":"Young asian female","top":"Toigo basic tucked t-shirt","top_color":[0.25,0.35,0.48]}'
& $blender -b $orig --python "$dir\scripts\01_build_character.py"

# E. 重新求解某款商品的特定抓握模式（合并写入 configs/sku_grips_v5.json）
$env:SIM5_ARGS = '{"plan":{"水溶C100":["cyl_side_wrap","cyl_top_cap_claw"]},"iters":4,"merge":true}'
& $blender -b $blend --python "$dir\scripts\03_solve_grasps.py"

# F. 渲染指定商品与模式的无遮挡三视角审计图
$env:V5_PREV_ARGS = '{"pairs":[["水溶C100","cyl_top_cap_claw"],["魔法士","pouch_corner_pinch"]],"samples":10}'
& $blender -b $blend --python "$dir\scripts\06_render_previews.py"
```

---

## 4. Linux RTX 4090 服务器一键部署与开跑指南

本仓库已实现 **Windows / Linux 全跨平台自包含**：`02_randomize_characters.py` 默认直接基于仓库自带的 `assets/Vending_MPFB2_人物底座.blend` 重建 6 位黄种人角色，**无需从本机额外上传任何大 `.blend` 文件**。

```bash
# 1. 拉取仓库与 Git LFS 资产（.blend 与 4 张 2K 室内 HDRI）
git clone https://github.com/338843114o-byte/data_generation.git
cd data_generation
git lfs pull

# 2. 一键安装 Blender 5.3 Linux、MPFB2 + 5 套 CC0 资产包与 Python/Diffusers 依赖
bash scripts/linux_setup_4090.sh

# 3A. 单卡 RTX 4090 开跑（500 张 1080p Cycles OptiX 64 spp + SDXL Depth/Canny 双控精修，约 50-80 分钟）
N=500 SAMPLES=64 GPUS=0 RUN_AI_REFINE=1 bash scripts/linux_run_4090.sh

# 3B. 多卡 RTX 4090 并行（如 4 卡各自跑 500 张 = 2,000 张，约 1 小时完成）
N=500 SAMPLES=64 GPUS=0,1,2,3 RUN_AI_REFINE=1 bash scripts/linux_run_4090.sh

# 3C. 快速 720p 纯 Cycles 跑法（跳过 AI 精修，单卡 4090 500 张约 15-25 分钟，显存 < 5.5 GB）
N=500 RES_X=1280 RES_Y=720 SAMPLES=48 GPUS=0 RUN_AI_REFINE=0 bash scripts/linux_run_4090.sh
```

> **国内服务器提示**：`linux_run_4090.sh` 默认已设 `HF_ENDPOINT=https://hf-mirror.com` 加速拉取 SDXL / ControlNet 权重；若服务器无法联网装 MPFB2 资产包，可直接将 Windows 下 `%APPDATA%\Blender Foundation\Blender\5.3\extensions\.user\blender_org\mpfb\data` 打包拷到 Linux `~/.config/blender/5.3/extensions/.user/blender_org/mpfb/data`（或先传 `SINGLE_BASE=1` 仅用默认底座直接开跑）。

---

## 5. 环境依赖说明

- **Blender 5.3.0** + 官方扩展 **MPFB2**（已安装启用）
- 已导入的 5 套 MakeHuman **CC0** 资产包：`makehuman_system_assets`、`skins01`、`hands01`、`shirts01`、`pants01`
- 系统 Python（运行 `02_randomize_characters.py` / `04b_batch_multi_character.py` / `05_postprocess.py` / `07_ai_refine.py`）：需 `numpy` + `Pillow` + `opencv-python`
- 可选 Step 2B AI 精修 GPU 依赖：GPU 服务器安装 `torch` + `diffusers` + `transformers` + `accelerate`（或运行 ComfyUI / A1111）
