# 无人售货柜 HOI 写实合成数据管线（V4 / V7 主线）

本仓库是面向无人售货柜顶视监控场景的**写实手物交互（HOI）合成数据生成工程**，基于 **Blender 5.3 + MPFB2（CC0 开源东亚人物）+ Cycles CUDA + SDXL Dual-ControlNet LoRA v2** 构建。

当前 `main` 分支稳定在 **V4（V7）验收版本**：
- **18 类货架商品 × 男女双库 `112/112` 全通过**：基于细分网格指腹贴合求解器 `grasp_contact.py` 重建全部 18 类 SKU（每性别 56 套现役握姿），剔除穿模与不合理顶盖爪抓，非法姿态自动重试。
- **MPFB2 写实手部材质重构**：解耦皮肤与指甲共享节点组，使用 `RANDOM_WALK_SKIN` 雾面真实皮肤粗糙度贴图与双层 AO，消除 CG 塑料反光。
- **混合选择性 AI 精修（`clothes_hair_only`）**：SDXL Dual-ControlNet + Real-Cooler LoRA v2 仅精修衣物与头发质感，商品、手部、鞋子与 2K PBR 地板严格像素锁定（`exact_err = 0.0000`）。

---

## 1. 目录结构

```text
data_generation/
├── README.md                              # 项目说明与运行指南
├── docs/
│   └── hoi_sim2real.md                    # 实拍监控特征分析与 Sim2Real 对齐设计文档
├── assets/                                # 3D 底座、角色资产与 PBR 材质（大文件见 .gitignore / LFS）
│   ├── Vending_MPFB2_人物底座.blend        # MPFB2 写实人物与商业冷柜底座场景
│   ├── dr_characters/                     # 6 位东亚黄种人（3 男 3 女）域随机化 .blend 底座（自动生成）
│   ├── hdris/                             # 4 张 CC0 室内门店 HDRI（Poly Haven）
│   ├── pbr_floors/ & pbr_fabrics/         # 2K CC0 真实地面与织物 PBR 贴图
│   └── phone_screens/                     # 可选空闲手持手机息屏/亮屏贴图
├── configs/
│   ├── sku_grips_v5.json                  # 男性手型 18 类 SKU × 56 套现役物理握姿库（56/56 OK）
│   ├── sku_grips_v5_female.json           # 女性纤细手型 18 类 SKU × 56 套现役物理握姿库（56/56 OK）
│   ├── dr_characters_asian.json           # 6 位东亚角色（体型/肤色/服装）配置清单
│   └── comfyui_sim2real_depth_inpaint.json# ComfyUI 双控精修工作流模板
├── scripts/
│   ├── mpfb_common.py                     # 公共骨骼/手腕 3D 变换与带负重联动的解析 2-Bone IK
│   ├── grasp_contact.py                   # 细分网格指腹贴合求解器、软袋形变与接触/穿模审计
│   ├── scene_realism.py                   # Cycles/AgX、冷柜细节、3D 门店、MPFB2 皮肤/指甲解耦、CCTV 合成器
│   ├── 00_extract_real_poses.py           # 实拍参考姿态提取辅助脚本
│   ├── 01_build_character.py              # 生成/自定义单个人物底座
│   ├── 02_randomize_characters.py         # 批量生成 6 位东亚黄种人角色底座
│   ├── 03_solve_grasps.py                 # v5 离线物理闭合抓握求解器（含 DQ 审计）
│   ├── 04_generate_dataset.py             # 单人物 Cycles 批量渲染（RGB + 16-bit Depth + 实例/无遮挡 Mask）
│   ├── 04b_batch_multi_character.py       # 多角色批量调度与数据集汇总
│   ├── 05_postprocess.py                  # 解码实例 Mask、可见率、完整框，导出 YOLO/COCO 与 ISP 图
│   ├── 06_render_previews.py              # 渲染无遮挡多视角握持审计图
│   ├── 07_ai_refine.py                    # Phase 3 混合选择性 AI Sim2Real 精修（Diffusers / ComfyUI / A1111）
│   ├── 08_train_cooler_lora.py            # Real-Cooler SDXL LoRA 训练脚本
│   ├── download_cc0_pbr_assets.py         # CC0 2K PBR 材质下载脚本
│   ├── import_custom_character.py         # 自定义人物导入脚本
│   ├── replace_bottle_assets.py           # 瓶装模型资产替换工具
│   ├── linux_setup_4090.sh                # Linux RTX 4090 一键装环境脚本
│   └── linux_run_4090.sh                  # Linux 单卡/多卡 RTX 4090 一键生产脚本
├── models/                                # Real-Cooler SDXL LoRA v2 权重（不入 Git）
├── pose/ & 3000sku_seg/                   # 实拍参考图与 LoRA 训练素材（不入 Git）
├── previews/                              # Git 追踪的历史里程碑预览图
└── outputs/                               # 所有本地输出统一收口（已加入 .gitignore）
    ├── latest/                            # 当前主线 V4（V7）验收样本（v7_showcase / v7_full_12）
    ├── prod/                              # 生产批次（prod_108_gpu7）
    ├── version_compare/                   # 历史版本高清单图交互对比页（index.html）
    └── archive/                           # 历史中间验证与归档实验目录（含 v8/v9/v10 对比输出）
```

> 本地分支 `archive/v8-v9-gpt` 保留了此前物理 QP / 双手托底 / 局部手鞋精修等实验代码，未合入 `main`。

---

## 2. 18 类 SKU 现役抓握模式（男女双库 112/112 OK）

| 商品类别 | 包含 SKU | 现役校验通过的抓握模式 |
| --- | --- | --- |
| **500–600ml 塑料瓶** | 水溶C100、可口可乐、百岁山 | `cyl_side_wrap`、`bottle_upper_shoulder_pull`、`cyl_precision_3finger`、`bottle_horiz_mid`、`bottle_underhand_cradle` |
| **功能/电解质/茶饮瓶** | 中沃体质能量、外星人电解质、茶π | `cyl_side_wrap`、`bottle_upper_shoulder_pull`、`bottle_horiz_mid`、`bottle_underhand_cradle` |
| **易拉罐 / 罐装** | 东鹏特饮、银鹭八宝粥、CoCo罐 | `cyl_side_wrap`、`cyl_precision_3finger` |
| **1L 大瓶装** | 冰红茶 | `large_bottle_shoulder`、`bottle_upper_shoulder_pull`、`bottle_underhand_cradle` |
| **小利乐盒** | 王老吉、酸酸乳（原味/草莓/蓝莓） | `box_side_wrap`、`box_diagonal_carry`、`box_end_pinch` |
| **长条饼干盒** | 奥利奥（原味/草莓） | `long_box_wrap`、`box_diagonal_carry` |
| **宽口桶面** | 康师傅桶面 | `bucket_full_body_hug` |
| **膨化零食袋** | 魔法士 | `pouch_thumb_face_grab`、`pouch_flat_pinch`、`pouch_side_hold` |

---

## 3. Linux RTX 4090 快速运行指南

```bash
# 1. 拉取仓库与 Git LFS 资产
git clone https://github.com/338843114o-byte/data_generation.git
cd data_generation
git lfs pull

# 2. 首次环境安装（Blender 5.3 + MPFB2 + CC0 资产包 + Python/Diffusers）
bash scripts/linux_setup_4090.sh

# 3A. 单卡 RTX 4090 生产（默认 clothes_hair_only + SDXL LoRA v2，手/鞋/商品 0 误差锁定）
N=108 SAMPLES=64 GPUS=0 RUN_AI_REFINE=1 OUT_PREFIX=outputs/prod/batch_108 bash scripts/linux_run_4090.sh

# 3B. 多卡 RTX 4090 并行（4 卡各 500 张 = 2,000 张）
N=500 SAMPLES=64 GPUS=0,1,2,3 RUN_AI_REFINE=1 OUT_PREFIX=outputs/prod/batch_2000 bash scripts/linux_run_4090.sh

# 3C. 快速纯 Cycles + ISP 预览（跳过 AI 精修）
N=12 SAMPLES=48 GPUS=0 RUN_AI_REFINE=0 OUT_PREFIX=outputs/latest/preview_12 bash scripts/linux_run_4090.sh
```

> **国内服务器提示**：`linux_run_4090.sh` 默认已配置 `HF_ENDPOINT=https://hf-mirror.com`；首次运行会自动通过 `02_randomize_characters.py` 生成 6 位角色底座到 `assets/dr_characters/`。

---

## 4. 常用单步命令

```bash
# 重新求解指定 SKU 握姿并合并入库（男性 DR_00 / 女性 DR_03）
SIM5_ARGS='{"out":"configs/sku_grips_v5.json","merge":true,"refine_existing":true,"skip_ok":true,"plan":{"可口可乐":["cyl_side_wrap"]}}' \
  blender -b assets/dr_characters/DR_00_male_grey_sweater.blend --python scripts/03_solve_grasps.py

# 对已有渲染目录单独执行后处理（YOLO/COCO/ISP）
python3 scripts/05_postprocess.py outputs/latest/v7_full_12 --min-vis 0.15 --isp

# 对已有目录单独执行混合选择性 AI 精修（仅衣物与头发，锁定商品/手/鞋）
CUDA_VISIBLE_DEVICES=0 python3 scripts/07_ai_refine.py outputs/latest/v7_showcase \
  --backend diffusers --scope clothes_hair_only --denoise 0.52 \
  --lora-path models/real_cooler_sdxl_lora_v2 --lora-scale 0.84 --cctv-finish --osd
```

---

## 5. 环境依赖

- **Blender 5.3.0** + 官方扩展 **MPFB2**（及 5 套 CC0 资产包：`makehuman_system_assets`、`skins01`、`hands01`、`shirts01`、`pants01`）
- **Python 3.10+**：`numpy`、`Pillow`、`opencv-python`
- **AI 精修（可选，16–24GB VRAM）**：`torch`、`diffusers`、`transformers`、`accelerate`、`peft`
