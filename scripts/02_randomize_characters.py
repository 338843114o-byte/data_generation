"""Domain Randomization batch builder for East Asian MPFB2 characters (Windows & Linux compatible).

Builds all curated East Asian customer .blend scenes defined in configs/dr_characters_asian.json
(strictly East Asian skin tones: Young/Middleage asian male/female, varying gender, sleeves,
clothing styles/colors, and hair) into assets/dr_characters/, keeping exact anatomical hand-build
consistency with configs/sku_grips_v5.json (male) and configs/sku_grips_v5_female.json (female).

100% self-contained: defaults to building directly on top of the repo's own
`assets/Vending_MPFB2_人物底座.blend` (cleanly replacing the base character per DR variant).

Usage (Linux / Windows):
  python scripts/02_randomize_characters.py
  python scripts/02_randomize_characters.py --blender /opt/blender/blender
"""
import os
import sys
import json
import glob
import shutil
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BUILD_SCRIPT = os.path.join(SCRIPT_DIR, "01_build_character.py")
SOLVE_SCRIPT = os.path.join(SCRIPT_DIR, "03_solve_grasps.py")
DEFAULT_BASE_BLEND = os.path.join(ROOT_DIR, "assets", "Vending_MPFB2_人物底座.blend")


def find_blender_exe(cli_path=None):
    """Locate Blender 5.3+ executable across Linux and Windows."""
    cands = []
    if cli_path:
        cands.append(cli_path)
    if os.environ.get("BLENDER_EXE"):
        cands.append(os.environ["BLENDER_EXE"])
    w = shutil.which("blender")
    if w:
        cands.append(w)
    if os.name == "nt":
        cands.extend([
            r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        ])
    else:
        cands.extend([
            "/opt/blender/blender",
            "/usr/local/bin/blender",
            "/usr/bin/blender",
        ])
        cands.extend(sorted(glob.glob(os.path.expanduser("~/blender*/blender")), reverse=True))
        cands.extend(sorted(glob.glob("/opt/blender*/blender"), reverse=True))
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Blender executable not found! Pass --blender /path/to/blender or set env BLENDER_EXE."
    )


def parse_args():
    env_args = json.loads(os.environ.get("DR_ARGS", "{}"))
    ap = argparse.ArgumentParser(description="Build 6 East Asian MPFB2 DR character scenes (Linux/Windows)")
    ap.add_argument("--blender", default=env_args.get("blender", None), help="Path to Blender 5.3 executable")
    ap.add_argument(
        "--base-blend",
        default=env_args.get("base_blend", os.environ.get("BASE_VENDING_BLEND", DEFAULT_BASE_BLEND)),
        help="Base vending scene .blend (defaults to repo's self-contained assets/Vending_MPFB2_人物底座.blend)",
    )
    ap.add_argument(
        "--roster",
        default=env_args.get("roster", os.path.join(ROOT_DIR, "configs", "dr_characters_asian.json")),
        help="Path to character roster JSON",
    )
    ap.add_argument(
        "--out-dir",
        default=env_args.get("out_dir", os.path.join(ROOT_DIR, "assets", "dr_characters")),
        help="Output directory for DR .blend scenes",
    )
    ap.add_argument("--only-ids", default=",".join(env_args.get("only_ids", [])), help="Optional comma-separated character IDs")
    ap.add_argument("--solve-missing-grips", action="store_true", default=bool(env_args.get("solve_missing_grips", False)))
    ap.add_argument("--solve-iters", type=int, default=int(env_args.get("solve_iters", 3)))
    return ap.parse_args()


def main():
    args = parse_args()
    blender_exe = find_blender_exe(args.blender)
    if not os.path.exists(args.base_blend):
        raise FileNotFoundError(
            f"Base blend not found: {args.base_blend}\n"
            "Make sure Git LFS pulled assets/Vending_MPFB2_人物底座.blend (`git lfs pull`)."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    roster = json.load(open(args.roster, encoding="utf-8"))
    chars = roster["characters"]
    only_ids = set(x.strip() for x in args.only_ids.split(",") if x.strip())
    if only_ids:
        chars = [c for c in chars if c["id"] in only_ids]

    print(f"Blender    : {blender_exe}")
    print(f"Base blend : {args.base_blend}")
    print(f"Building {len(chars)} East Asian characters -> {args.out_dir}", flush=True)

    solved_grips_done = set()
    for i, c in enumerate(chars):
        cid = c["id"]
        out_blend = os.path.join(args.out_dir, f"{cid}.blend")
        grips_abs = os.path.abspath(os.path.join(ROOT_DIR, c["grips_rel"]))

        build_cfg = dict(c)
        build_cfg["out_blend"] = out_blend
        env = os.environ.copy()
        env["MPFB_ARGS"] = json.dumps(build_cfg, ensure_ascii=False)
        print(f"[{i+1}/{len(chars)}] Building {cid}.blend (skin={c['skin']}, top={c['top']})...", flush=True)
        subprocess.run(
            [blender_exe, "-b", args.base_blend, "--python", BUILD_SCRIPT],
            env=env,
            check=True,
        )

        if args.solve_missing_grips and (not os.path.exists(grips_abs)) and (grips_abs not in solved_grips_done):
            print(f"  -> Solving dedicated v5 multi-mode grips for build '{c['build_group']}' -> {grips_abs}", flush=True)
            s_env = os.environ.copy()
            s_env["SIM5_ARGS"] = json.dumps({"out": grips_abs, "iters": args.solve_iters}, ensure_ascii=False)
            subprocess.run(
                [blender_exe, "-b", out_blend, "--python", SOLVE_SCRIPT],
                env=s_env,
                check=True,
            )
            solved_grips_done.add(grips_abs)

    # Always write full manifest covering all existing roster .blend files
    manifest = []
    for c in roster["characters"]:
        out_blend = os.path.join(args.out_dir, f"{c['id']}.blend")
        grips_abs = os.path.abspath(os.path.join(ROOT_DIR, c["grips_rel"]))
        if os.path.exists(out_blend):
            entry = dict(c)
            entry["blend_rel"] = os.path.relpath(out_blend, ROOT_DIR).replace("\\", "/")
            entry["blend_path"] = out_blend
            entry["grips_path"] = grips_abs
            manifest.append(entry)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"roster": os.path.basename(args.roster), "characters": manifest}, f, ensure_ascii=False, indent=2)
    print(f"Done! Manifest ({len(manifest)} characters) saved -> {manifest_path}")


if __name__ == "__main__":
    main()
