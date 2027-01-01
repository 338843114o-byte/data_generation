"""Multi-Character East Asian Synthetic Dataset Orchestrator (Windows & Linux RTX 4090 Ready).

Splits N total samples across all characters in assets/dr_characters/manifest.json,
invokes Blender 5.3 + 04_generate_dataset.py once per character (paired with its exact
anatomical grip library: male or female), merges all metadata seamlessly into one
unified dataset, and runs 05_postprocess.py to export YOLO, COCO, masks, depth, & ISP.

Usage (Linux / Windows):
  python scripts/04b_batch_multi_character.py --n 500 --out output_server_500 --engine CYCLES --samples 64 --isp
  # Multi-GPU shard example (e.g. GPU 0 & GPU 1 in parallel):
  python scripts/04b_batch_multi_character.py --n 250 --seed 1001 --gpu-id 0 --out output_gpu0
  python scripts/04b_batch_multi_character.py --n 250 --seed 2002 --gpu-id 1 --out output_gpu1
"""
import os
import sys
import json
import glob
import time
import shutil
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
GEN_SCRIPT = os.path.join(SCRIPT_DIR, "04_generate_dataset.py")
POST_SCRIPT = os.path.join(SCRIPT_DIR, "05_postprocess.py")
DEFAULT_MANIFEST = os.path.join(ROOT_DIR, "assets", "dr_characters", "manifest.json")
DEFAULT_SINGLE_BLEND = os.path.join(ROOT_DIR, "assets", "Vending_MPFB2_人物底座.blend")
DEFAULT_SINGLE_GRIPS = os.path.join(ROOT_DIR, "configs", "sku_grips_v5.json")


def find_blender_exe(cli_path=None):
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
        cands.extend(["/opt/blender/blender", "/usr/local/bin/blender", "/usr/bin/blender"])
        cands.extend(sorted(glob.glob(os.path.expanduser("~/blender*/blender")), reverse=True))
        cands.extend(sorted(glob.glob("/opt/blender*/blender"), reverse=True))
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "Blender executable not found! Pass --blender /path/to/blender or set env BLENDER_EXE."
    )


def parse_args():
    ap = argparse.ArgumentParser(description="Multi-character East Asian synthetic dataset generator (Linux/Windows)")
    ap.add_argument("--blender", default=None, help="Path to Blender 5.3 executable (auto-detected if omitted)")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path to dr_characters/manifest.json")
    ap.add_argument("--single-base", action="store_true", help="Fallback: render using only assets/Vending_MPFB2_人物底座.blend (no MPFB2 install needed)")
    ap.add_argument("--gpu-id", default="", help="Optional GPU index (sets CUDA_VISIBLE_DEVICES for multi-GPU runs)")
    ap.add_argument("--n", type=int, default=36, help="Total number of samples across all characters")
    ap.add_argument("--seed", type=int, default=20261224, help="Base random seed")
    ap.add_argument("--out", default=os.path.join(ROOT_DIR, "output_multi_char"), help="Output dataset directory")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"], help="Blender render engine (default: CYCLES GPU OptiX)")
    ap.add_argument("--samples", type=int, default=64, help="Render samples per frame (Cycles server: 64-128, EEVEE preview: 16-24)")
    ap.add_argument("--res-x", type=int, default=1920, help="Render width")
    ap.add_argument("--res-y", type=int, default=1080, help="Render height")
    ap.add_argument("--empty-ratio", type=float, default=0.12, help="Empty-hand hard negative ratio")
    ap.add_argument("--left-hand-ratio", type=float, default=0.45, help="True 3D Left-Hand grasp ratio (un-mirrored text, default 0.45)")
    ap.add_argument("--motion-blur-prob", type=float, default=-1.0, help="3D motion blur probability (-1 = auto: 0.25 in Cycles, 0 in EEVEE)")
    ap.add_argument("--wrist-acc-prob", type=float, default=0.45, help="Wrist accessory probability (watch/smartband/hairtie)")
    ap.add_argument("--phone-prob", type=float, default=0.0, help="Free-hand smartphone probability (default 0.0: disabled)")
    ap.add_argument("--winter-sleeve-prob", type=float, default=0.0, help="Thickened winter sleeve Solidify+Sheen probability (default 0.0)")
    ap.add_argument("--mirror-prob", type=float, default=0.0, help="Horizontal mirror probability in postprocess (default 0.0: flips packaging text)")
    ap.add_argument("--fisheye-prob", type=float, default=0.0, help="Synchronized zero-drift OpenCV barrel distortion probability in postprocess")
    ap.add_argument("--fisheye-k1", type=float, default=0.18, help="Max OpenCV barrel distortion k1 strength")
    ap.add_argument("--min-vis", type=float, default=0.15, help="Post-process heavy occlusion threshold")
    ap.add_argument("--isp", action="store_true", help="Also generate camera-ISP degraded images in images_isp/")
    ap.add_argument("--osd", action="store_true", help="Overlay authentic CCTV timestamp & CAM label in images_isp/")
    ap.add_argument("--no-depth", action="store_true", help="Disable 16-bit ControlNet depth export")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw Workbench mask folders")
    ap.add_argument("--skus", default="", help="Optional comma-separated subset of SKU names")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed character parts whose _samples_raw_part_XX.json exists")
    return ap.parse_args()


def _resolve_path(c, key_path, key_rel):
    p = c.get(key_path)
    if p and os.path.exists(p):
        return p
    rel = c.get(key_rel)
    if rel:
        p2 = os.path.abspath(os.path.join(ROOT_DIR, rel))
        if os.path.exists(p2):
            return p2
    return p or ""


def main():
    args = parse_args()
    blender_exe = find_blender_exe(args.blender)

    if args.single_base:
        chars = [{
            "id": "Vending_MPFB2_Base",
            "skin": "Young asian male",
            "top": "Toigo fisherman sweater",
            "blend_path": DEFAULT_SINGLE_BLEND,
            "grips_path": DEFAULT_SINGLE_GRIPS,
        }]
    else:
        if not os.path.exists(args.manifest):
            raise FileNotFoundError(
                f"Character manifest not found: {args.manifest}\n"
                "Run `python scripts/02_randomize_characters.py` first (or pass `--single-base` to test with the default base blend)."
            )
        mf = json.load(open(args.manifest, encoding="utf-8"))
        chars = mf["characters"]
    assert len(chars) > 0, "No characters found!"

    os.makedirs(args.out, exist_ok=True)
    t_all = time.time()

    base_k = args.n // len(chars)
    rem = args.n % len(chars)
    counts = [base_k + (1 if i < rem else 0) for i in range(len(chars))]

    part_meta_paths = []
    cur_idx = 0
    sku_list = [s.strip() for s in args.skus.split(",") if s.strip()] if args.skus else None

    for ci, (c, k) in enumerate(zip(chars, counts)):
        if k <= 0:
            continue
        blend_path = _resolve_path(c, "blend_path", "blend_rel")
        grips_path = _resolve_path(c, "grips_path", "grips_rel")
        if not os.path.exists(blend_path):
            raise FileNotFoundError(f"Character blend missing: {blend_path}")
        if not os.path.exists(grips_path):
            raise FileNotFoundError(f"Grips JSON missing for {c['id']}: {grips_path}")

        part_meta = os.path.join(args.out, f"_samples_raw_part_{ci:02d}.json")
        part_meta_paths.append(part_meta)
        if args.resume and os.path.isfile(part_meta):
            print(f"\n=== [{ci+1}/{len(chars)}] Resuming: skipping completed {c['id']} ({part_meta}) ===", flush=True)
            cur_idx += k
            continue

        synth_cfg = {
            "n": k,
            "start_idx": cur_idx,
            "character_id": c["id"],
            "raw_meta_out": part_meta,
            "seed": args.seed + ci * 10007,
            "out": os.path.abspath(args.out),
            "grips": grips_path,
            "engine": args.engine,
            "samples": args.samples,
            "res_x": args.res_x,
            "res_y": args.res_y,
            "empty_hand_ratio": args.empty_ratio,
            "left_hand_ratio": args.left_hand_ratio,
            "wrist_acc_prob": args.wrist_acc_prob,
            "phone_prob": args.phone_prob,
            "winter_sleeve_prob": args.winter_sleeve_prob,
            "export_depth": not args.no_depth,
        }
        if args.motion_blur_prob >= 0.0:
            synth_cfg["motion_blur_prob"] = args.motion_blur_prob
        if sku_list:
            synth_cfg["skus"] = sku_list

        env = os.environ.copy()
        env["SYNTH_ARGS"] = json.dumps(synth_cfg, ensure_ascii=False)
        if args.gpu_id != "":
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

        print(f"\n=== [{ci+1}/{len(chars)}] Rendering {k} samples with {c['id']} (start_idx={cur_idx}, GPU={args.gpu_id or 'default'}) ===", flush=True)
        subprocess.run(
            [blender_exe, "-b", blend_path, "--python-exit-code", "1", "--python", GEN_SCRIPT],
            env=env,
            check=True,
        )
        cur_idx += k

    merged = None
    all_samples = []
    char_summary = []
    for p in part_meta_paths:
        part = json.load(open(p, encoding="utf-8"))
        if merged is None:
            merged = dict(part)
            merged["meta"] = dict(part["meta"])
        all_samples.extend(part["samples"])

    all_samples.sort(key=lambda s: s["sample_id"])
    for c, k in zip(chars, counts):
        if k > 0:
            char_summary.append({"id": c["id"], "skin": c["skin"], "top": c["top"], "samples": k})

    merged["meta"]["seed"] = args.seed
    merged["meta"]["multi_character"] = (len(char_summary) > 1)
    merged["meta"]["characters"] = char_summary
    merged["samples"] = all_samples

    with open(os.path.join(args.out, "samples_raw.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(merged["meta"], f, ensure_ascii=False, indent=1)
    for p in part_meta_paths:
        if os.path.isfile(p):
            os.remove(p)

    post_cmd = [sys.executable, POST_SCRIPT, args.out, "--min-vis", str(args.min_vis)]
    if args.mirror_prob > 0.0:
        post_cmd.extend(["--mirror-prob", str(args.mirror_prob)])
    if args.fisheye_prob > 0.0:
        post_cmd.extend(["--fisheye-prob", str(args.fisheye_prob), "--fisheye-k1", str(args.fisheye_k1)])
    if args.isp:
        post_cmd.append("--isp")
    if args.osd:
        post_cmd.append("--osd")
    if args.keep_raw:
        post_cmd.append("--keep-raw")
    print("\n=== Running 05_postprocess.py ===", flush=True)
    subprocess.run(post_cmd, check=True)
    print(f"\nMULTI-CHARACTER BATCH DONE ({len(all_samples)} samples across {len(char_summary)} characters in {time.time()-t_all:.1f}s) -> {args.out}")


if __name__ == "__main__":
    main()
