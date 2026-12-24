"""Domain Randomization batch builder for East Asian MPFB2 characters in the vending scene.

Builds all curated East Asian customer .blend scenes defined in configs/dr_characters_asian.json
(strictly East Asian skin tones: Young/Middleage asian male/female, varying gender, sleeves,
clothing styles/colors, and hair) into assets/dr_characters/, keeping exact anatomical hand-build
consistency with configs/sku_grips_v5.json (male) and configs/sku_grips_v5_female.json (female).

Usage (PowerShell):
  python 02_randomize_characters.py
  # Optional custom roster or output directory via DR_ARGS JSON:
  $env:DR_ARGS = '{"roster": ".../dr_characters_asian.json", "out_dir": ".../assets/dr_characters", "solve_missing_grips": true}'
  python 02_randomize_characters.py
"""
import os
import sys
import json
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
BASE_VENDING_BLEND = r"C:\Users\一天\Desktop\数据生成\3D\Vending_材质版_货架包装商品_新增3款_右货柜摄像头_柜角外视版_手握可乐.blend"
BUILD_SCRIPT = os.path.join(SCRIPT_DIR, "01_build_character.py")
SOLVE_SCRIPT = os.path.join(SCRIPT_DIR, "03_solve_grasps.py")

ARGS = json.loads(os.environ.get("DR_ARGS", "{}"))
ROSTER_PATH = ARGS.get("roster", os.path.join(ROOT_DIR, "configs", "dr_characters_asian.json"))
OUT_DIR = ARGS.get("out_dir", os.path.join(ROOT_DIR, "assets", "dr_characters"))
SOLVE_MISSING = bool(ARGS.get("solve_missing_grips", False))
ONLY_IDS = set(ARGS.get("only_ids", []))
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    roster = json.load(open(ROSTER_PATH, encoding="utf-8"))
    chars = roster["characters"]
    if ONLY_IDS:
        chars = [c for c in chars if c["id"] in ONLY_IDS]

    manifest = []
    solved_grips_done = set()

    for i, c in enumerate(chars):
        cid = c["id"]
        out_blend = os.path.join(OUT_DIR, f"{cid}.blend")
        grips_abs = os.path.abspath(os.path.join(ROOT_DIR, c["grips_rel"]))

        build_cfg = dict(c)
        build_cfg["out_blend"] = out_blend
        env = os.environ.copy()
        env["MPFB_ARGS"] = json.dumps(build_cfg, ensure_ascii=False)
        print(f"[{i+1}/{len(chars)}] Building {cid}.blend (skin={c['skin']}, top={c['top']})...", flush=True)
        subprocess.run(
            [BLENDER_EXE, "-b", BASE_VENDING_BLEND, "--python", BUILD_SCRIPT],
            env=env,
            check=True,
        )

        # Optionally auto-solve missing grip library for a new anatomical build group (e.g. female hand)
        if SOLVE_MISSING and (not os.path.exists(grips_abs)) and (grips_abs not in solved_grips_done):
            print(f"  -> Solving dedicated v5 multi-mode grips for build '{c['build_group']}' -> {grips_abs}", flush=True)
            s_env = os.environ.copy()
            s_env["SIM5_ARGS"] = json.dumps({"out": grips_abs, "iters": int(ARGS.get("solve_iters", 3))}, ensure_ascii=False)
            subprocess.run(
                [BLENDER_EXE, "-b", out_blend, "--python", SOLVE_SCRIPT],
                env=s_env,
                check=True,
            )
            solved_grips_done.add(grips_abs)

        entry = dict(c)
        entry["blend_path"] = out_blend
        entry["grips_path"] = grips_abs
        manifest.append(entry)

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"roster": os.path.basename(ROSTER_PATH), "characters": manifest}, f, ensure_ascii=False, indent=2)
    print(f"Done! Built {len(manifest)} East Asian MPFB2 character scenes -> {OUT_DIR}")
    print(f"Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    main()
