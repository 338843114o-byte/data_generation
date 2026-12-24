"""Domain Randomization batch generator for MPFB2 characters in the vending scene.

Generates N diverse customer base .blend files (varying gender, age, height, build,
skin tone, hand/palm/finger anatomy targets, top/bottom clothes & colors, and hair),
all sharing the exact same MPFB_Rig 'default' skeleton & natural right-arm grab pose,
ready to run with grip_solve_v3_mpfb.py and synth_gen_mpfb.py.

Usage (PowerShell):
  $env:DR_ARGS = '{"count": 4, "seed": 42, "out_dir": "C:\\path\\to\\dr_bases"}'
  python randomize_mpfb_characters.py
"""
import os
import sys
import json
import random
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
BASE_VENDING_BLEND = r"C:\Users\一天\Desktop\数据生成\3D\Vending_材质版_货架包装商品_新增3款_右货柜摄像头_柜角外视版_手握可乐.blend"
BUILD_SCRIPT = os.path.join(SCRIPT_DIR, "01_build_character.py")

ARGS = json.loads(os.environ.get("DR_ARGS", "{}"))
COUNT = int(ARGS.get("count", 3))
SEED = int(ARGS.get("seed", 20261224))
OUT_DIR = ARGS.get("out_dir", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "dr_characters")))
os.makedirs(OUT_DIR, exist_ok=True)

MALE_SKINS = ["Young asian male", "Middleage asian male", "Young caucasian male", "Young african male"]
FEMALE_SKINS = ["Young asian female", "Middleage asian female", "Young caucasian female", "Young african female"]
TOPS = [
    "Toigo fisherman sweater",
    "Toigo basic tucked t-shirt",
    "Namuhekam male polo shirt",
]
BOTTOMS = ["Toigo wool pants", "Cortu cargo pants"]
SHOES = ["Shoes01", "Shoes03", "Shoes04"]
HAIRS_M = ["Short01", "Short02", "Short03", "Short04"]
HAIRS_F = ["Bob01", "Bob02", "Long01", "Ponytail01"]

TOP_PALETTE = [
    [0.68, 0.70, 0.72],  # light grey (reference-like)
    [0.18, 0.20, 0.24],  # charcoal
    [0.24, 0.34, 0.48],  # navy blue
    [0.52, 0.48, 0.42],  # khaki/beige
    [0.32, 0.42, 0.34],  # olive green
    [0.72, 0.72, 0.70],  # off-white
]
BOTTOM_PALETTE = [
    [0.14, 0.15, 0.17],  # dark charcoal
    [0.20, 0.25, 0.34],  # denim blue
    [0.36, 0.32, 0.26],  # khaki
]


def sample_character_cfg(rng, idx):
    is_male = rng.random() < 0.6
    gender = rng.uniform(0.85, 1.0) if is_male else rng.uniform(0.0, 0.15)
    skin = rng.choice(MALE_SKINS if is_male else FEMALE_SKINS)
    asian = 0.85 if "asian" in skin.lower() else 0.10
    african = 0.85 if "african" in skin.lower() else 0.0
    caucasian = max(0.0, 1.0 - asian - african)

    out_blend = os.path.join(OUT_DIR, f"Vending_MPFB2_DR_{idx:02d}.blend")
    return {
        "out_blend": out_blend,
        "gender": round(gender, 3),
        "age": round(rng.uniform(0.28, 0.62), 3),
        "muscle": round(rng.uniform(0.35, 0.68), 3),
        "weight": round(rng.uniform(0.35, 0.62), 3),
        "height": round(rng.uniform(0.55, 0.82), 3),
        "asian": round(asian, 2),
        "caucasian": round(caucasian, 2),
        "african": round(african, 2),
        "skin": skin,
        "thenar": round(rng.uniform(0.40, 0.80), 2),
        "hypothenar": round(rng.uniform(0.35, 0.75), 2),
        "fingers_corr": round(rng.uniform(0.35, 0.70), 2),
        "top": rng.choice(TOPS),
        "top_color": rng.choice(TOP_PALETTE),
        "bottom": rng.choice(BOTTOMS),
        "bottom_color": rng.choice(BOTTOM_PALETTE),
        "shoes": rng.choice(SHOES),
        "hair": rng.choice(HAIRS_M if is_male else HAIRS_F),
        "yaw_deg": round(rng.uniform(146.0, 154.0), 1),
        "wrist_ext_deg": round(rng.uniform(14.0, 22.0), 1),
        "wrist_ulnar_deg": round(rng.uniform(4.0, 10.0), 1),
    }


def main():
    rng = random.Random(SEED)
    manifest = []
    for i in range(COUNT):
        cfg = sample_character_cfg(rng, i)
        env = os.environ.copy()
        env["MPFB_ARGS"] = json.dumps(cfg, ensure_ascii=False)
        print(f"[{i+1}/{COUNT}] Building {os.path.basename(cfg['out_blend'])} ({cfg['skin']}, {cfg['top']})...")
        subprocess.run(
            [BLENDER_EXE, "-b", BASE_VENDING_BLEND, "--python", BUILD_SCRIPT],
            env=env,
            check=True,
        )
        manifest.append(cfg)
    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Done! Generated {COUNT} randomized MPFB2 character scenes -> {OUT_DIR}")


if __name__ == "__main__":
    main()

