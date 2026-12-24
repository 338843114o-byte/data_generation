"""Multi-Character East Asian Synthetic Dataset Orchestrator (Step 2A).

Splits N total samples across all characters in assets/dr_characters/manifest.json,
invokes Blender 5.3 + 04_generate_dataset.py once per character (paired with its exact
anatomical grip library: male or female), merges all metadata seamlessly into one
unified dataset, and runs 05_postprocess.py to export YOLO, COCO, masks, depth, & ISP.

Usage (PowerShell):
  python 04b_batch_multi_character.py --n 60 --out "C:\...\output_multi" --engine EEVEE --samples 20 --isp
"""
import os
import sys
import json
import time
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
GEN_SCRIPT = os.path.join(SCRIPT_DIR, "04_generate_dataset.py")
POST_SCRIPT = os.path.join(SCRIPT_DIR, "05_postprocess.py")
DEFAULT_MANIFEST = os.path.join(ROOT_DIR, "assets", "dr_characters", "manifest.json")


def parse_args():
    ap = argparse.ArgumentParser(description="Multi-character East Asian synthetic dataset generator")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path to dr_characters/manifest.json")
    ap.add_argument("--n", type=int, default=36, help="Total number of samples across all characters")
    ap.add_argument("--seed", type=int, default=20261224, help="Base random seed")
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output_multi_char"), help="Output dataset directory")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"], help="Blender render engine (default: CYCLES GPU OptiX for server)")
    ap.add_argument("--samples", type=int, default=64, help="Render samples per frame (Cycles server: 64-128, EEVEE preview: 16-24)")
    ap.add_argument("--res-x", type=int, default=1920, help="Render width")
    ap.add_argument("--res-y", type=int, default=1080, help="Render height")
    ap.add_argument("--empty-ratio", type=float, default=0.12, help="Empty-hand hard negative ratio")
    ap.add_argument("--min-vis", type=float, default=0.15, help="Post-process heavy occlusion threshold")
    ap.add_argument("--isp", action="store_true", help="Also generate camera-ISP degraded images in images_isp/")
    ap.add_argument("--no-depth", action="store_true", help="Disable 16-bit ControlNet depth export")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw Workbench mask folders")
    ap.add_argument("--skus", default="", help="Optional comma-separated subset of SKU names")
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.manifest):
        raise FileNotFoundError(
            f"Character manifest not found: {args.manifest}\n"
            "Run `python scripts/02_randomize_characters.py` first to build the East Asian character scenes."
        )
    mf = json.load(open(args.manifest, encoding="utf-8"))
    chars = mf["characters"]
    assert len(chars) > 0, "No characters found in manifest!"

    os.makedirs(args.out, exist_ok=True)
    t_all = time.time()

    # Distribute N samples evenly across characters
    base_k = args.n // len(chars)
    rem = args.n % len(chars)
    counts = [base_k + (1 if i < rem else 0) for i in range(len(chars))]

    part_meta_paths = []
    cur_idx = 0
    sku_list = [s.strip() for s in args.skus.split(",") if s.strip()] if args.skus else None

    for ci, (c, k) in enumerate(zip(chars, counts)):
        if k <= 0:
            continue
        blend_path = c["blend_path"]
        grips_path = c["grips_path"]
        if not os.path.exists(blend_path):
            raise FileNotFoundError(f"Character blend missing: {blend_path}")
        if not os.path.exists(grips_path):
            raise FileNotFoundError(f"Grips JSON missing for {c['id']}: {grips_path}")

        part_meta = os.path.join(args.out, f"_samples_raw_part_{ci:02d}.json")
        part_meta_paths.append(part_meta)

        synth_cfg = {
            "n": k,
            "start_idx": cur_idx,
            "character_id": c["id"],
            "raw_meta_out": part_meta,
            "seed": args.seed + ci * 10007,
            "out": args.out,
            "grips": grips_path,
            "engine": args.engine,
            "samples": args.samples,
            "res_x": args.res_x,
            "res_y": args.res_y,
            "empty_hand_ratio": args.empty_ratio,
            "export_depth": not args.no_depth,
        }
        if sku_list:
            synth_cfg["skus"] = sku_list

        env = os.environ.copy()
        env["SYNTH_ARGS"] = json.dumps(synth_cfg, ensure_ascii=False)
        print(f"\n=== [{ci+1}/{len(chars)}] Rendering {k} samples with {c['id']} (start_idx={cur_idx}) ===", flush=True)
        subprocess.run(
            [BLENDER_EXE, "-b", blend_path, "--python", GEN_SCRIPT],
            env=env,
            check=True,
        )
        cur_idx += k

    # Merge all partial samples_raw files into unified samples_raw.json
    merged = None
    all_samples = []
    char_summary = []
    for p in part_meta_paths:
        part = json.load(open(p, encoding="utf-8"))
        if merged is None:
            merged = dict(part)
            merged["meta"] = dict(part["meta"])
        all_samples.extend(part["samples"])
        os.remove(p)

    all_samples.sort(key=lambda s: s["sample_id"])
    for c, k in zip(chars, counts):
        if k > 0:
            char_summary.append({"id": c["id"], "skin": c["skin"], "top": c["top"], "samples": k})

    merged["meta"]["seed"] = args.seed
    merged["meta"]["multi_character"] = True
    merged["meta"]["characters"] = char_summary
    merged["samples"] = all_samples

    with open(os.path.join(args.out, "samples_raw.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(merged["meta"], f, ensure_ascii=False, indent=1)

    # Run post-processing (YOLO, COCO, visibility ratio, preview grid, optional ISP)
    post_cmd = [sys.executable, POST_SCRIPT, args.out, "--min-vis", str(args.min_vis)]
    if args.isp:
        post_cmd.append("--isp")
    if args.keep_raw:
        post_cmd.append("--keep-raw")
    print("\n=== Running 05_postprocess.py ===", flush=True)
    subprocess.run(post_cmd, check=True)
    print(f"\nMULTI-CHARACTER BATCH DONE ({len(all_samples)} samples across {len(char_summary)} East Asian characters in {time.time()-t_all:.1f}s) -> {args.out}")


if __name__ == "__main__":
    main()
