"""Post-process Workbench object-ID masks into clean instance masks, visible + amodal bboxes,
visibility ratios, YOLO labels, COCO annotations, empty-hand negatives, and optional camera ISP degradation.

Run with system Python (numpy + Pillow):
  python 05_postprocess.py <out_dir> [--min-vis 0.15] [--isp]
"""
import os
import sys
import json
import shutil
import colorsys
import argparse
import io
import random
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter

DEFAULT_OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output_dataset"))


def parse_args():
    ap = argparse.ArgumentParser(description="Post-process MPFB2 v5 synthetic dataset")
    ap.add_argument("out_dir", nargs="?", default=DEFAULT_OUT, help="Dataset output directory")
    ap.add_argument("--min-vis", type=float, default=0.15, help="Visibility ratio threshold below which held item is flagged heavily occluded")
    ap.add_argument("--isp", action="store_true", help="Also generate realistic camera-ISP degraded images in images_isp/ (exposure/noise/blur/JPEG)")
    ap.add_argument("--osd", action="store_true", help="Overlay authentic surveillance CCTV timestamp & CAM label on images_isp/")
    ap.add_argument("--mirror-prob", type=float, default=0.0, help="Probability [0..1] to horizontally mirror image, mask, depth & bboxes (default 0.0: flips packaging text; prefer 3D symmetry for SKU OCR)")
    ap.add_argument("--fisheye-prob", type=float, default=0.0, help="Probability [0..1] to apply synchronized zero-drift OpenCV barrel distortion to RGB, Depth & Masks")
    ap.add_argument("--fisheye-k1", type=float, default=0.18, help="Max barrel distortion strength k1 (>0 pulls corners in / bulges center; e.g. 0.12-0.25)")
    ap.add_argument("--keep-raw", action="store_true", help="Keep raw Workbench mask folders for debugging")
    return ap.parse_args()


def build_barrel_distortion_maps(W, H, k1):
    """Build synchronized OpenCV barrel-distortion remap tables with zero black borders.

    Uses cv2.initUndistortRectifyMap so RGB/Depth (INTER_LINEAR) and Instance/Amodal Masks
    (INTER_NEAREST) warp with identical pixel-exact geometry (zero GT drift!).
    For a pinhole source image, k1 > 0 samples farther outward at the edges, producing realistic
    wide-angle surveillance barrel distortion; zooming K slightly keeps all corners valid.
    """
    f = float(max(W, H)) * 0.85
    cx, cy = W * 0.5, H * 0.5
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Compute corner normalized radius so we can zoom slightly and avoid any black edge fill
    rn_corner = float(np.hypot((W * 0.5) / f, (H * 0.5) / f))
    scale_valid = 1.0 + float(k1) * (rn_corner ** 2)
    K_new = np.array([[f * scale_valid, 0.0, cx], [0.0, f * scale_valid, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([float(k1), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K_new, (W, H), cv2.CV_32FC1)
    return map1, map2


def apply_cctv_osd_watermark(rgb, rng):
    """Add authentic subtle Chinese vending CCTV timestamp & camera label (matches 3000sku_seg/)."""
    H, W = rgb.shape[:2]
    out = rgb.copy()
    day = rng.randint(15, 28)
    hr = rng.randint(7, 22)
    mn = rng.randint(0, 59)
    sc_v = rng.randint(0, 59)
    ts = f"2026-10-{day:02d} {hr:02d}:{mn:02d}:{sc_v:02d}"
    cam_lbl = rng.choice(["CAM01", "AI CAM", "IP Camera"])
    scale = max(0.55, W / 1920.0 * 0.92)
    thick = max(1, int(round(scale * 2.0)))
    pad_x = int(round(W * 0.018))
    pad_y_top = int(round(H * 0.052))
    pad_y_bot = int(round(H * 0.962))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for text, org in ((ts, (pad_x, pad_y_top)), (cam_lbl, (pad_x, pad_y_bot))):
        cv2.putText(out, text, org, font, scale, (18, 18, 20), thick + 2, cv2.LINE_AA)
        cv2.putText(out, text, org, font, scale, (232, 235, 238), thick, cv2.LINE_AA)
    return out


def apply_camera_isp(pil_im, rng, add_osd=False):
    """Calibrated surveillance CCTV ISP matched quantitatively to pose/ & train_split1/ real camera statistics:
      - Wide-angle M12 lens effective optical MTF (0.72-0.84x) + classic IPC edge sharpen
      - Visible dusty dome-lens LED veiling glare / halation & subtle asymmetric dome smudge haze
      - Luminance-dependent CMOS shot/read luma grain + 4x dark-shadow chroma blotching
      - Mild surveillance WB tint, muted CCTV saturation, natural corner vignette
      - Authentic low-bitrate RTSP/H.264 stream compression (YUV 4:2:0 + JPEG Q 52-66)
    """
    arr = np.asarray(pil_im.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    np_rng = np.random.default_rng(rng.randint(0, 1 << 30))

    # 1. Wide-angle cheap M12 surveillance lens optical MTF + classic IPC unsharp edge crispness
    mtf_scale = rng.uniform(0.72, 0.84)
    mw, mh = max(32, int(round(W * mtf_scale))), max(32, int(round(H * mtf_scale)))
    arr_mtf = cv2.resize(
        cv2.resize(arr, (mw, mh), interpolation=cv2.INTER_AREA),
        (W, H), interpolation=cv2.INTER_LINEAR,
    )
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W * 0.5) / (W * 0.56)) ** 2 + ((yy - H * 0.5) / (H * 0.56)) ** 2
    soft_outer = cv2.GaussianBlur(arr_mtf, (0, 0), sigmaX=rng.uniform(1.0, 1.65))
    outer_w = np.clip((r2 - 0.12) * 0.65, 0.0, 0.62)[:, :, None]
    arr = arr_mtf * (1.0 - outer_w) + soft_outer * outer_w
    usm_blur = cv2.GaussianBlur(arr, (0, 0), sigmaX=rng.uniform(1.15, 1.55))
    arr = np.clip(arr + rng.uniform(0.32, 0.52) * (arr - usm_blur), 0.0, 255.0)

    # 2. Visible dusty dome-lens LED veiling glare / halation + subtle asymmetric dome smudge haze
    hi = np.clip((arr - 185.0) / 70.0, 0.0, 1.0)
    if hi.max() > 0.02:
        veiling_mid = cv2.GaussianBlur(hi, (0, 0), sigmaX=rng.uniform(28.0, 48.0))
        veiling_wide = cv2.GaussianBlur(hi, (0, 0), sigmaX=rng.uniform(90.0, 150.0))
        veil_str = rng.uniform(42.0, 72.0)
        veil_tint = np.array([0.96, 0.99, 1.05], dtype=np.float32)[None, None, :]
        arr = np.clip(arr + (0.45 * veiling_mid + 0.55 * veiling_wide) * veil_str * veil_tint, 0.0, 255.0)

    sx = rng.uniform(0.15, 0.85) * W
    sy = rng.uniform(0.08, 0.55) * H
    sr = rng.uniform(0.28, 0.48) * W
    smudge_g = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sr * sr))).astype(np.float32)[:, :, None]
    smudge_lift = rng.uniform(7.0, 15.0) * smudge_g
    black_lift = rng.uniform(5.0, 11.0)
    arr = np.clip(arr * (1.0 - (black_lift + smudge_lift) / 255.0) + black_lift + smudge_lift, 0.0, 255.0)

    # 3. Surveillance white-balance drift, muted CCTV saturation & natural wide-angle vignette
    arr[:, :, 0] *= rng.uniform(0.95, 1.04)
    arr[:, :, 1] *= rng.uniform(0.98, 1.02)
    arr[:, :, 2] *= rng.uniform(0.94, 1.05)
    arr = np.clip(arr, 0.0, 255.0)
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.80, 0.92), 0, 255)
    arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    vig = np.clip(1.0 - rng.uniform(0.16, 0.26) * r2, 0.68, 1.0)[:, :, None]
    arr *= vig

    # 4. Physical luminance-dependent CMOS shot/read grain + subtle dark-light row read-noise banding
    luma_n = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    dark_w = np.clip((1.0 - luma_n) ** 1.35, 0.0, 1.0)
    sigma_map = (rng.uniform(4.2, 6.8) * (0.52 + 1.35 * dark_w))[:, :, None]
    gw, gh = max(2, int(round(W * 0.65))), max(2, int(round(H * 0.65)))
    coarse_n = cv2.resize(np_rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
    fine_n = np_rng.normal(0.0, 1.0, (H, W, 1)).astype(np.float32)
    luma_grain = (0.55 * coarse_n + 0.45 * fine_n) * sigma_map
    rgb_grain = np_rng.normal(0.0, 1.0, (H, W, 3)).astype(np.float32) * sigma_map * 0.42
    row_band = np_rng.normal(0.0, rng.uniform(0.7, 1.4), (H, 1, 1)).astype(np.float32) * dark_w[:, :, None]
    arr = np.clip(arr + luma_grain + rgb_grain + row_band, 0, 255).astype(np.uint8)

    # 5. YUV 4:2:0 chroma subsampling + 5x dark-shadow chroma blotching + H.264/JPEG compression (Q 52-66)
    ycrcb = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cw, ch = max(2, W // 2), max(2, H // 2)
    bw, bh = max(2, W // 5), max(2, H // 5)
    blotch_amp = rng.uniform(4.8, 8.2)
    for ch_idx in (1, 2):
        up = cv2.resize(cv2.resize(ycrcb[:, :, ch_idx], (cw, ch), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        blotch = cv2.resize(np_rng.normal(0.0, blotch_amp, (bh, bw)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * dark_w
        ycrcb[:, :, ch_idx] = np.clip(up + blotch, 0.0, 255.0)
    rgb_420 = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2RGB)

    if add_osd:
        rgb_420 = apply_cctv_osd_watermark(rgb_420, rng)

    buf = io.BytesIO()
    Image.fromarray(rgb_420, mode="RGB").save(buf, format="JPEG", quality=rng.randint(52, 66))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    args = parse_args()
    OUT = args.out_dir
    raw = json.load(open(os.path.join(OUT, "samples_raw.json"), encoding="utf-8"))
    meta = raw["meta"]
    palette = raw["palette"]
    sku_catalog = raw["sku_catalog"]
    classes = raw["classes"]
    W, H = meta["resolution"]

    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "annotations"), exist_ok=True)
    if args.isp:
        os.makedirs(os.path.join(OUT, "images_isp"), exist_ok=True)

    def id_to_color(pid):
        if str(pid) not in palette:
            return (255, 0, 255)
        if palette[str(pid)]["type"] == "person":
            return (0, 200, 255)
        h = (pid * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.95)
        return (int(r * 255), int(g * 255), int(b * 255))

    COLOR_LUT = np.zeros((256, 3), dtype=np.uint8)
    for pid in range(1, 256):
        COLOR_LUT[pid] = id_to_color(pid)

    coco = {
        "info": {"description": "MPFB2 v5 Vending Synthetic Dataset (multi-mode grasps + IK trajectory + negatives)", "version": "5.0"},
        "images": [],
        "annotations": [],
        "categories": [],
    }
    for s in sku_catalog:
        coco["categories"].append({"id": s["id"] + 1, "name": s["name"], "supercategory": "product"})
    coco["categories"].append({"id": len(sku_catalog) + 1, "name": "person", "supercategory": "person"})
    cat_id_by_class_idx = {i: i + 1 for i in range(len(classes))}

    ann_id = 1
    merged_samples = []
    heavily_occluded_count = 0
    empty_count = 0
    mirrored_count = 0
    fisheye_count = 0

    for s in raw["samples"]:
        i = s["sample_id"]
        is_empty = bool(s.get("is_empty_hand", False)) or (s.get("selected") is None)
        if is_empty:
            empty_count += 1
        do_mirror = (args.mirror_prob > 0.0 and random.Random(s["seed"] + 54321).random() < args.mirror_prob)
        if do_mirror:
            mirrored_count += 1
        fe_rng = random.Random(s["seed"] + 77777)
        do_fisheye = (args.fisheye_prob > 0.0 and args.fisheye_k1 > 1e-4 and fe_rng.random() < args.fisheye_prob)
        fisheye_k1_used = round(fe_rng.uniform(args.fisheye_k1 * 0.5, args.fisheye_k1), 4) if do_fisheye else 0.0
        fe_maps = build_barrel_distortion_maps(W, H, fisheye_k1_used) if do_fisheye else None
        if do_fisheye:
            fisheye_count += 1

        raw_path = os.path.join(OUT, s["mask_raw"])
        im = np.array(Image.open(raw_path).convert("RGBA"))
        assert im.shape[0] == H and im.shape[1] == W, im.shape
        opaque = im[:, :, 3] > 128
        raw_ids = np.where(opaque, im[:, :, 0], 0).astype(np.uint8)
        store_bg_mask = (raw_ids == 200).astype(np.uint8) * 255
        # Extract pixel-exact semantic sub-masks (100=skin/acc, 101=shoes, 102=clothes, 103=hair)
        clothes_mask = (raw_ids == 102).astype(np.uint8) * 255
        hair_mask = (raw_ids == 103).astype(np.uint8) * 255
        clothes_hair_mask = ((raw_ids == 102) | (raw_ids == 103)).astype(np.uint8) * 255
        skin_shoe_mask = ((raw_ids == 100) | (raw_ids == 101)).astype(np.uint8) * 255
        # Merge all person sub-IDs (100..103) back to canonical PERSON_ID=100 for YOLO/COCO/Instance GT!
        ids = np.where(raw_ids == 200, 0, np.where((raw_ids >= 100) & (raw_ids <= 103), 100, raw_ids)).astype(np.uint8)
        if do_mirror:
            ids = np.fliplr(ids)
            store_bg_mask = np.fliplr(store_bg_mask)
            clothes_mask = np.fliplr(clothes_mask)
            hair_mask = np.fliplr(hair_mask)
            clothes_hair_mask = np.fliplr(clothes_hair_mask)
            skin_shoe_mask = np.fliplr(skin_shoe_mask)
            rgb_path = os.path.join(OUT, s["rgb"])
            if os.path.exists(rgb_path):
                Image.open(rgb_path).transpose(Image.FLIP_LEFT_RIGHT).save(rgb_path)
            if s.get("depth"):
                d_path = os.path.join(OUT, s["depth"])
                if os.path.exists(d_path):
                    Image.open(d_path).transpose(Image.FLIP_LEFT_RIGHT).save(d_path)
        if do_fisheye:
            map1, map2 = fe_maps
            ids = cv2.remap(ids, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            store_bg_mask = cv2.remap(store_bg_mask, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            clothes_mask = cv2.remap(clothes_mask, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            hair_mask = cv2.remap(hair_mask, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            clothes_hair_mask = cv2.remap(clothes_hair_mask, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            skin_shoe_mask = cv2.remap(skin_shoe_mask, map1, map2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            rgb_path = os.path.join(OUT, s["rgb"])
            if os.path.exists(rgb_path):
                rgb_arr = np.asarray(Image.open(rgb_path).convert("RGB"))
                rgb_warp = cv2.remap(rgb_arr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                Image.fromarray(rgb_warp, mode="RGB").save(rgb_path)
            if s.get("depth"):
                d_path = os.path.join(OUT, s["depth"])
                if os.path.exists(d_path):
                    d_arr = cv2.imdecode(np.fromfile(d_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    if d_arr is not None:
                        d_warp = cv2.remap(d_arr, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        cv2.imencode(".png", d_warp)[1].tofile(d_path)

        Image.fromarray(ids, mode="L").save(os.path.join(OUT, "masks", f"instance_{i:04d}.png"))
        Image.fromarray(COLOR_LUT[ids], mode="RGB").save(os.path.join(OUT, "masks", f"color_{i:04d}.png"))
        if (store_bg_mask > 0).any():
            Image.fromarray(store_bg_mask, mode="L").save(os.path.join(OUT, "masks", f"store_bg_{i:04d}.png"))
        if (clothes_mask > 0).any():
            Image.fromarray(clothes_mask, mode="L").save(os.path.join(OUT, "masks", f"clothes_{i:04d}.png"))
        if (hair_mask > 0).any():
            Image.fromarray(hair_mask, mode="L").save(os.path.join(OUT, "masks", f"hair_{i:04d}.png"))
        if (clothes_hair_mask > 0).any():
            Image.fromarray(clothes_hair_mask, mode="L").save(os.path.join(OUT, "masks", f"clothes_hair_{i:04d}.png"))
        if (skin_shoe_mask > 0).any():
            Image.fromarray(skin_shoe_mask, mode="L").save(os.path.join(OUT, "masks", f"skin_shoe_{i:04d}.png"))

        # Decode amodal held-only mask if available (for exact visibility ratio & amodal bbox!)
        held_amodal_area = None
        held_amodal_bbox = None
        if (not is_empty) and s.get("mask_amodal_raw"):
            am_path = os.path.join(OUT, s["mask_amodal_raw"])
            if os.path.exists(am_path):
                am_im = np.array(Image.open(am_path).convert("RGBA"))
                am_mask = (am_im[:, :, 3] > 128) & (am_im[:, :, 0] == s["selected"]["palette_id"])
                if do_mirror:
                    am_mask = np.fliplr(am_mask)
                if do_fisheye:
                    map1, map2 = fe_maps
                    am_mask = cv2.remap(
                        am_mask.astype(np.uint8), map1, map2,
                        interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                    ) > 0
                if am_mask.any():
                    arows, acols = np.where(am_mask)
                    ax0, ax1 = int(acols.min()), int(acols.max())
                    ay0, ay1 = int(arows.min()), int(arows.max())
                    held_amodal_area = int(len(arows))
                    held_amodal_bbox = [ax0, ay0, ax1 - ax0 + 1, ay1 - ay0 + 1]

        held_pid = None if is_empty else s["selected"]["palette_id"]
        bbox_list = []
        held_vis_ratio = None
        held_heavily_occluded = False

        for pid in np.unique(ids):
            pid = int(pid)
            if pid == 0 or str(pid) not in palette:
                continue
            rows, cols = np.where(ids == pid)
            x0, x1 = int(cols.min()), int(cols.max())
            y0, y1 = int(rows.min()), int(rows.max())
            w = x1 - x0 + 1
            h = y1 - y0 + 1
            area = int(len(rows))
            p = palette[str(pid)]
            cls_name = "person" if p["type"] == "person" else p["sku"]
            cls_idx = classes.index(cls_name)
            is_held = (held_pid is not None and p["type"] == "product" and pid == held_pid)

            entry = {
                "palette_id": pid,
                "name": p["name"],
                "sku": p["sku"],
                "type": p["type"],
                "class_index": cls_idx,
                "category_id": cat_id_by_class_idx[cls_idx],
                "bbox_xywh": [x0, y0, w, h],
                "area": area,
                "is_held": bool(is_held),
            }
            attrs = {
                "instance_name": p["name"],
                "palette_id": pid,
                "is_held": bool(is_held),
            }
            if is_held and held_amodal_area:
                vis_ratio = min(1.0, area / float(held_amodal_area))
                held_vis_ratio = round(vis_ratio, 4)
                held_heavily_occluded = (vis_ratio < args.min_vis)
                if held_heavily_occluded:
                    heavily_occluded_count += 1
                entry["amodal_area"] = held_amodal_area
                entry["amodal_bbox_xywh"] = held_amodal_bbox
                entry["visibility_ratio"] = held_vis_ratio
                entry["is_heavily_occluded"] = held_heavily_occluded
                attrs["visibility_ratio"] = held_vis_ratio
                attrs["amodal_bbox"] = held_amodal_bbox
                attrs["is_heavily_occluded"] = held_heavily_occluded

            bbox_list.append(entry)
            coco["annotations"].append({
                "id": ann_id,
                "image_id": i + 1,
                "category_id": cat_id_by_class_idx[cls_idx],
                "bbox": [x0, y0, w, h],
                "area": area,
                "iscrowd": 0,
                "attributes": attrs,
            })
            ann_id += 1

        # Handle case where held item was 100% occluded (0 visible pixels!)
        if (not is_empty) and held_amodal_area and held_vis_ratio is None:
            held_vis_ratio = 0.0
            held_heavily_occluded = True
            heavily_occluded_count += 1

        bbox_list.sort(key=lambda b: b["palette_id"])
        yolo_lines = []
        for b in bbox_list:
            x0, y0, w, h = b["bbox_xywh"]
            yolo_lines.append(f"{b['class_index']} {(x0 + w / 2) / W:.6f} {(y0 + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        with open(os.path.join(OUT, "labels", f"yolo_{i:04d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + "\n")

        if args.isp:
            rgb_im = Image.open(os.path.join(OUT, s["rgb"])).convert("RGB")
            isp_im = apply_camera_isp(rgb_im, random.Random(s["seed"] + 9999), add_osd=args.osd)
            isp_im.save(os.path.join(OUT, "images_isp", f"rgb_{i:04d}.png"))

        coco["images"].append({
            "id": i + 1,
            "file_name": s["rgb"],
            "width": W,
            "height": H,
            "sample_id": i,
            "seed": s["seed"],
            "is_empty_hand": is_empty,
            "is_mirrored": do_mirror,
            "fisheye_k1": fisheye_k1_used,
            "held_visibility_ratio": held_vis_ratio,
        })

        s2 = dict(s)
        s2.pop("mask_raw", None)
        s2.pop("mask_amodal_raw", None)
        s2["is_mirrored"] = do_mirror
        s2["fisheye_k1"] = fisheye_k1_used
        s2["mask_instance"] = f"masks/instance_{i:04d}.png"
        s2["mask_color"] = f"masks/color_{i:04d}.png"
        s2["label_yolo"] = f"labels/yolo_{i:04d}.txt"
        s2["held_visibility_ratio"] = held_vis_ratio
        s2["held_heavily_occluded"] = held_heavily_occluded
        s2["bboxes"] = bbox_list
        merged_samples.append(s2)

    with open(os.path.join(OUT, "annotations", "coco.json"), "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(classes) + "\n")
    merged = {
        "meta": meta,
        "summary": {
            "total_samples": len(merged_samples),
            "empty_hand_negatives": empty_count,
            "mirrored_samples": mirrored_count,
            "mirror_prob": args.mirror_prob,
            "fisheye_samples": fisheye_count,
            "fisheye_prob": args.fisheye_prob,
            "heavily_occluded_held": heavily_occluded_count,
            "min_vis_threshold": args.min_vis,
        },
        "classes": classes,
        "palette": palette,
        "sku_catalog": sku_catalog,
        "samples": merged_samples,
    }
    with open(os.path.join(OUT, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)

    # Contact sheet
    cols_n = 3
    cell = (640, 360)
    rows_n = max(1, (len(merged_samples) + cols_n - 1) // cols_n)
    sheet = Image.new("RGB", (cell[0] * cols_n, cell[1] * rows_n), (20, 20, 20))
    for k, s in enumerate(merged_samples):
        im = Image.open(os.path.join(OUT, s["rgb"])).convert("RGB").resize(cell, Image.LANCZOS)
        sheet.paste(im, ((k % cols_n) * cell[0], (k // cols_n) * cell[1]))
    sheet.save(os.path.join(OUT, "preview_grid.png"))

    if not args.keep_raw:
        for p in [os.path.join(OUT, "samples_raw.json")]:
            if os.path.exists(p):
                os.remove(p)
        for d in [os.path.join(OUT, "_raw_masks"), os.path.join(OUT, "_raw_amodal")]:
            if os.path.isdir(d):
                shutil.rmtree(d)

    print(
        f"POST DONE: samples={len(merged_samples)} (empty_neg={empty_count}, heavily_occluded={heavily_occluded_count}), "
        f"annotations={len(coco['annotations'])}, categories={len(coco['categories'])}"
    )
    for s in merged_samples:
        if s["is_empty_hand"]:
            print(f"  sample {s['sample_id']:02d}: EMPTY_HAND (negative)  shelf_hidden={s.get('shelf_hidden_count', 0)}")
        else:
            sel = s["selected"]
            hb = next((b for b in s["bboxes"] if b["is_held"]), None)
            area_s = hb["area"] if hb else 0
            print(
                f"  sample {s['sample_id']:02d}: {sel['sku']} [{s['grip']['mode']}] "
                f"vis={s['held_visibility_ratio']} area={area_s}px occ={s['held_heavily_occluded']}"
            )


if __name__ == "__main__":
    main()
