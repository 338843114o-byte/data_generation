"""Server-Grade Mask-Protected Dual-ControlNet AI Sim2Real Refiner (Phase 3 / Step 2B).

Refines 3D-rendered customer hand/arm/clothing/store environment into candid surveillance
footage while STRICTLY LOCKING all 3D product pixels (palette_id in 1..99) so packaging text,
logos, colors, and YOLO/COCO ground-truth masks & bounding boxes remain 100% intact.

Phase 3 Server Upgrades:
  - Dual-ControlNet Conditioning: 16-bit Depth (0.80) + Auto-Extracted Bilateral Canny (0.48)
  - 3-Zone Gradient Protection & Blending:
      * Zone 0 (Product Core, eroded 2px)              : 100% pixel-locked (exact_err=0.0000)
      * Zone 1 (Hand-Product Contact Band, 10px ring)  : Conservative blend (natural AO shadow)
      * Zone 2 (Person Skin/Clothes & Store Env)       : Full Sim2Real photorealistic texture
  - Final Surveillance CCTV Codec Alignment: LAB tone match + CMOS grain + YUV 4:2:0 + JPEG

Supported Backends (--backend):
  1. diffusers     : Direct PyTorch HuggingFace SDXL + Multi-ControlNet (Depth + Canny) on GPU server
  2. comfyui       : ComfyUI GPU server using configs/comfyui_sim2real_depth_inpaint.json (Dual-CN)
  3. a1111         : Automatic1111 / Forge WebUI API (/sdapi/v1/img2img + Dual ControlNet)
  4. external_dir  : Apply strict 3-zone product lock + CCTV finish onto externally AI-refined images
  5. local_photofx : Zero-GPU offline photometric Sim2Real baseline for instant local testing
"""
import os
import sys
import io
import json
import time
import uuid
import base64
import argparse
import urllib.request
import urllib.parse
import numpy as np
import cv2
from PIL import Image, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_COMFY_WF = os.path.join(ROOT_DIR, "configs", "comfyui_sim2real_depth_inpaint.json")

DEFAULT_PROMPT = (
    "real_cooler_cctv, candid top-down security CCTV photo, white fridge shelves at the top, "
    "real East Asian customer with natural messy black hair strands, wrinkled everyday casual jacket or shirt and dark trousers, "
    "realistic human skin pores, dim convenience store floor, authentic camera grain"
)
DEFAULT_NEG_PROMPT = (
    "3d render, cgi, smooth clay, plastic skin, rubber hair, swim cap, helmet, bodysuit, left door, double door, "
    "extra bottle, extra snack, phone, receipt, floating wire, mutated shoes, extra fingers, deformed hand, cartoon, watermark"
)

BG_NEG_PROMPT = (
    "person, customer, human, shoes, feet, legs, hands, arms, clothes, left door, double door, glass door frame, "
    "bottle, snack, box, plastic bag, white tag, paper, clutter, floating wire, cartoon, watermark, garbled text"
)

HAND_REFINE_PROMPT = (
    "real_cooler_cctv, photorealistic East Asian human hand and fingers, natural skin pores, "
    "subtle veins and knuckles, realistic fingernails, exact finger pose, natural ambient lighting, authentic CCTV grain"
)
HAND_NEG_PROMPT = (
    "3d render, cgi, plastic skin, wax hand, extra fingers, missing fingers, fused fingers, deformed fingers, "
    "shifted fingers, clipping, extra object, extra bottle, extra carton, extra snack, plastic wrapper, sticker, "
    "holding two items, watermark, garbled text"
)
CLOTHES_HAIR_PROMPT = (
    "real_cooler_cctv, candid top-down security CCTV photo, realistic wrinkled everyday clothing with natural fabric weave, "
    "seams and authentic cloth creases, casual cotton jacket knit sweater shirt and dark trousers, "
    "dim overhead convenience store lighting, authentic camera grain"
)
CLOTHES_HAIR_NEG_PROMPT = (
    "3d render, cgi, smooth clay, plastic fabric, shiny latex, bodysuit, hair, fur, wig, rubber hair, swim cap, helmet, "
    "bare skin, extra hands, extra fingers, extra legs, extra shoes, distorted logo, text, watermark, cartoon"
)
HAIR_ONLY_PROMPT = (
    "real_cooler_cctv, candid top-down security CCTV photo, natural dark black East Asian hair seen from above, "
    "soft natural black hair strands and subtle crown parting, dark straight hair flowing naturally, "
    "dim overhead convenience store lighting, authentic surveillance camera grain"
)
HAIR_ONLY_NEG_PROMPT = (
    "baseball cap, cap brim, visor, hat, beanie, hoodie, backpack, logo, text, "
    "jacket, vest, sweater, fabric, clothes, grey hair, silver hair, wig, fur, "
    "face, eyes, nose, forehead, helmet, swim cap, rubber hair, plastic, cartoon, watermark"
)

BG_SCENE_PROMPTS = [
    "real_cooler_cctv, top-down CCTV view of worn matte grey concrete floor outside vending fridge, subtle scuff marks and realistic ambient shadow, dim convenience store",
    "real_cooler_cctv, top-down CCTV view of slightly scuffed beige ceramic store floor tiles outside vending cooler, soft ambient lighting, realistic shadows",
    "real_cooler_cctv, top-down CCTV view of dark grey terrazzo supermarket floor outside vending fridge, subtle reflections and natural wear, dim corridor light",
    "real_cooler_cctv, top-down CCTV view of weathered grey epoxy shop floor outside vending cooler, natural light spill and realistic shadows, authentic security camera",
    "real_cooler_cctv, top-down CCTV view of matte off-white mall floor tiles with subtle grout dirt outside vending fridge, moody store lighting",
    "real_cooler_cctv, top-down CCTV view of dark outdoor concrete pavement outside vending cooler, subtle dust and ambient shadow, authentic surveillance camera",
]


def parse_args():
    ap = argparse.ArgumentParser(description="Phase 3 Server-Grade Dual-CN Mask-Protected AI Sim2Real Refiner")
    ap.add_argument("dataset_dir", help="Dataset directory produced by 04_generate_dataset + 05_postprocess")
    ap.add_argument(
        "--backend",
        default="diffusers",
        choices=["diffusers", "flux", "comfyui", "a1111", "external_dir", "local_photofx"],
        help="Refinement backend (diffusers=SDXL Dual-CN, flux=FLUX.1-dev-bnb-4bit + Depth ControlNet)",
    )
    ap.add_argument("--flux-model", default="diffusers/FLUX.1-dev-bnb-4bit", help="FLUX.1-dev diffusers repo/path")
    ap.add_argument("--flux-controlnet-depth", default="jasperai/Flux.1-dev-Controlnet-Depth", help="FLUX Depth ControlNet repo/path")
    ap.add_argument("--flux-guidance", type=float, default=3.5, help="FLUX guidance scale (recommended 3.0-4.0)")
    ap.add_argument(
        "--scope",
        default="clothes_hair_only",
        choices=["clothes_hair_only", "person_only", "person_and_bg"],
        help="Editable region: clothes_hair_only (default safe hybrid: ONLY clothes & hair refined; products/hands/shoes/floor 100%% locked!), person_only, or person_and_bg",
    )
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI or A1111 server URL")
    ap.add_argument("--workflow", default=DEFAULT_COMFY_WF, help="ComfyUI API workflow JSON path")
    ap.add_argument("--sdxl-model", default="RunDiffusion/Juggernaut-XL-v9", help="SDXL model ID/path for diffusers")
    ap.add_argument("--controlnet-depth", default="diffusers/controlnet-depth-sdxl-1.0", help="Depth ControlNet model")
    ap.add_argument("--controlnet-canny", default="diffusers/controlnet-canny-sdxl-1.0", help="Canny ControlNet model")
    ap.add_argument("--no-canny", action="store_true", help="Disable Canny ControlNet (use Depth only)")
    ap.add_argument("--lora-path", default="", help="Optional path/repo ID to a trained Real-Cooler SDXL LoRA (.safetensors or dir)")
    ap.add_argument("--lora-scale", type=float, default=0.84, help="LoRA adapter weight (recommended 0.78-0.86)")
    ap.add_argument("--external-dir", default="", help="Folder containing externally AI-refined rgb_XXXX.png files")
    ap.add_argument("--out-subdir", default="images_ai", help="Subdirectory under dataset_dir for refined outputs")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="Positive Sim2Real prompt (<70 tokens)")
    ap.add_argument("--neg-prompt", default=DEFAULT_NEG_PROMPT, help="Negative prompt")
    ap.add_argument("--denoise", type=float, default=0.52, help="AI realism denoise for clothes (recommended 0.50-0.55)")
    ap.add_argument("--hair-denoise", type=float, default=0.56, help="Full-frame CCTV hair pass denoise (recommended 0.54-0.58)")
    ap.add_argument("--hair-depth-strength", type=float, default=0.56, help="Full-frame CCTV hair pass Depth ControlNet strength")
    ap.add_argument("--hair-canny-strength", type=float, default=0.25, help="Full-frame CCTV hair pass outer-contour Canny strength")
    ap.add_argument(
        "--hand-mode",
        default="3d_photometric",
        choices=["3d_photometric", "ai_exact", "unified"],
        help="Hand preservation mode: 3d_photometric (fingertip-only seamless lock), unified (pure Pass 2A), or ai_exact",
    )
    ap.add_argument("--hand-denoise", type=float, default=0.26, help="Pass 2B denoise when --hand-mode ai_exact")
    ap.add_argument("--bg-denoise", type=float, default=0.62, help="Pass 1 exterior store floor denoise (0.58-0.66)")
    ap.add_argument("--bg-depth-strength", type=float, default=0.52, help="Pass 1 perspective Depth strength for exterior floor")
    ap.add_argument("--no-zone-decoupled", action="store_true", help="Disable zone-decoupled bg+person refinement")
    ap.add_argument("--depth-strength", type=float, default=0.60, help="Pass 2 ControlNet Depth strength")
    ap.add_argument("--canny-strength", type=float, default=0.36, help="Pass 2 ControlNet Canny strength")
    ap.add_argument("--steps", type=int, default=28, help="Diffusion sampling steps")
    ap.add_argument("--cfg", type=float, default=5.5, help="Classifier-free guidance scale")
    ap.add_argument("--feather-px", type=float, default=2.0, help="Gaussian feather radius (px) at product-lock rim")
    ap.add_argument("--contact-band-px", type=int, default=10, help="Hand-product contact transition band width (px)")
    ap.add_argument("--contact-ai-weight", type=float, default=0.25, help="Conservative AI blend weight inside contact band")
    ap.add_argument("--mask-dilate-px", type=int, default=3, help="Expand person_only edit mask outward (never into products)")
    ap.add_argument("--color-match", type=float, default=0.35, help="LAB boundary tone matching factor (0=off)")
    ap.add_argument("--cctv-finish", action="store_true", help="Apply final CCTV codec finish (CMOS grain + YUV 4:2:0 + JPEG)")
    ap.add_argument("--osd", action="store_true", help="Overlay authentic subtle CCTV timestamp + CAM01/AI CAM OSD watermark")
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of samples to process (0=all)")
    ap.add_argument("--ids", default="", help="Optional comma-separated sample IDs (e.g. 0,1,4)")
    ap.add_argument("--report-out", default="", help="Optional custom output path for refine_report.json (for multi-GPU sharding)")
    ap.add_argument("--save-masks", action="store_true", help="Save edit/protect/zone/canny maps into _ai_masks/")
    ap.add_argument("--compare", action="store_true", help="Save side-by-side audit strips into ai_compare/")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# 1. Canny Extraction, 3-Zone Semantic Masks & Product-Lock Compositing
# ---------------------------------------------------------------------------
def extract_canny_edges(orig_rgb, low_thresh=80, high_thresh=180):
    """Extract clean bilateral-filtered Canny edges locking fingers, bottles & sleeve folds."""
    gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)
    return cv2.Canny(smooth, low_thresh, high_thresh)


def load_or_estimate_clothes_hair_masks(ds, sid, orig_rgb, inst_ids, person_mask):
    """Load pixel-exact clothes (102), hair (103), clothes_hair, and skin_shoe (100+101) masks from 05_postprocess.py."""
    H, W = inst_ids.shape[:2]

    def _load_bin(fname):
        p = os.path.join(ds, "masks", fname)
        if not os.path.exists(p):
            return None
        arr = np.asarray(Image.open(p).convert("L"))
        if arr.shape != (H, W):
            arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_NEAREST)
        return ((arr > 127) & (person_mask > 0)).astype(np.uint8) * 255

    cl = _load_bin(f"clothes_{sid:04d}.png")
    hr = _load_bin(f"hair_{sid:04d}.png")
    ch = _load_bin(f"clothes_hair_{sid:04d}.png")
    ss = _load_bin(f"skin_shoe_{sid:04d}.png")

    if cl is not None or hr is not None:
        cl = cl if cl is not None else np.zeros((H, W), dtype=np.uint8)
        hr = hr if hr is not None else np.zeros((H, W), dtype=np.uint8)
        ch = np.maximum(cl, hr)
        if ss is None:
            ss = np.where((person_mask > 0) & (ch == 0), 255, 0).astype(np.uint8)
        return cl, hr, ch, ss

    if ch is not None:
        if ss is None:
            ss = np.where((person_mask > 0) & (ch == 0), 255, 0).astype(np.uint8)
        return ch.copy(), np.zeros((H, W), dtype=np.uint8), ch, ss

    # Fallback for older datasets without semantic sub-masks: exclude bare skin + bottom 12% shoe strip
    pers_bool = person_mask > 0
    if not pers_bool.any():
        z = np.zeros((H, W), dtype=np.uint8)
        return z, z, z, z
    R = orig_rgb[:, :, 0].astype(np.int16)
    G = orig_rgb[:, :, 1].astype(np.int16)
    B = orig_rgb[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2YCrCb)
    skin = (
        pers_bool & (R > 42) & (R > G + 10) & (R > B + 20) &
        (ycrcb[:, :, 1] >= 138) & (ycrcb[:, :, 1] <= 176) &
        (ycrcb[:, :, 2] >= 75) & (ycrcb[:, :, 2] <= 122) &
        (hsv[:, :, 1] >= 35)
    ).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    skin = cv2.morphologyEx(cv2.morphologyEx(skin, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k9)
    ys, _ = np.where(pers_bool)
    y_shoe_cut = int(ys.min() + 0.88 * max(1, ys.max() - ys.min()))
    shoe_est = np.zeros((H, W), dtype=np.uint8)
    shoe_est[y_shoe_cut:, :] = person_mask[y_shoe_cut:, :]
    ss = np.maximum(skin, shoe_est)
    ss[~pers_bool] = 0
    ch = np.where(pers_bool & (ss == 0), 255, 0).astype(np.uint8)
    return ch.copy(), np.zeros((H, W), dtype=np.uint8), ch, ss


def build_three_zone_masks(
    instance_ids, scope="clothes_hair_only", dilate_px=3, contact_band_px=10,
    person_id=100, clothes_mask=None, hair_mask=None, clothes_hair_mask=None, skin_shoe_mask=None,
):
    """Build exact 3-zone uint8 masks:
      - product       : ALL shelf + held products (1 <= id < person_id) — Zone 0 ALWAYS 100% LOCKED
      - person        : Customer hand, arm, wrist accessory, clothes, hair (id == person_id)
      - contact_band  : Zone 1 hand-product boundary ring (dilate(product, 10px) & person)
      - clothes       : Strictly guarded clothes-only mask (ID=102, disjoint from hair/skin/shoes/products)
      - hair          : Strictly guarded hair-only mask (ID=103, disjoint from skin/shoes/products)
      - edit          : Editable region passed to AI inpainting (strictly disjoint from product!)
      - protect       : Pixels restored from 3D render after AI refinement
    """
    product_mask = ((instance_ids >= 1) & (instance_ids < person_id)).astype(np.uint8) * 255
    person_mask = (instance_ids == person_id).astype(np.uint8) * 255

    k_cb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * contact_band_px + 1, 2 * contact_band_px + 1))
    prod_dil = cv2.dilate(product_mask, k_cb, iterations=1)
    contact_band = ((prod_dil > 0) & (person_mask > 0)).astype(np.uint8) * 255

    cl_safe = np.zeros_like(person_mask)
    hr_safe = np.zeros_like(person_mask)

    if scope == "clothes_hair_only":
        # STRICT HYBRID LOCK: ONLY clothes & hair are editable!
        # Products, bare hands/fingers/wrists, shoes/feet, cabinet/doors, AND 2K PBR store floor are 100% BIT-LOCKED!
        k_prod_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        prod_guard = cv2.dilate(product_mask, k_prod_guard, iterations=1) > 0
        ss_guard_cl = (
            cv2.dilate(skin_shoe_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 0
            if (skin_shoe_mask is not None and (skin_shoe_mask > 0).any())
            else np.zeros_like(prod_guard)
        )
        ss_guard_hr = (
            cv2.dilate(skin_shoe_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1) > 0
            if (skin_shoe_mask is not None and (skin_shoe_mask > 0).any())
            else np.zeros_like(prod_guard)
        )

        if hair_mask is not None and (hair_mask > 0).any():
            hr_safe = hair_mask.copy()
            hr_safe[(person_mask == 0) | prod_guard | ss_guard_hr] = 0
        if clothes_mask is not None and (clothes_mask > 0).any():
            cl_safe = clothes_mask.copy()
            cl_safe[(person_mask == 0) | prod_guard | ss_guard_cl | (hr_safe > 0)] = 0
        elif clothes_hair_mask is not None:
            cl_safe = clothes_hair_mask.copy()
            cl_safe[(person_mask == 0) | prod_guard | ss_guard_cl | (hr_safe > 0)] = 0
        else:
            cl_safe = person_mask.copy()
            cl_safe[prod_guard | ss_guard_cl | (hr_safe > 0)] = 0

        edit = np.maximum(cl_safe, hr_safe)
        protect = 255 - edit
    elif scope == "person_only":
        edit = person_mask.copy()
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            edit = cv2.dilate(edit, k, iterations=1)
        edit[product_mask > 0] = 0
        protect = 255 - edit
    else:
        protect = product_mask.copy()
        edit = 255 - protect

    return {
        "product": product_mask,
        "person": person_mask,
        "contact_band": contact_band,
        "clothes": cl_safe,
        "hair": hr_safe,
        "edit": edit,
        "protect": protect,
        "clothes_hair": clothes_hair_mask if clothes_hair_mask is not None else np.zeros_like(person_mask),
        "skin_shoe": skin_shoe_mask if skin_shoe_mask is not None else np.zeros_like(person_mask),
    }


def match_lab_boundary(src_rgb, ref_rgb, protect_mask, strength=0.35):
    """Subtly harmonize exposure/warmth of locked product pixels toward AI-refined surround."""
    if strength <= 1e-4 or (protect_mask > 0).sum() < 50:
        return src_rgb
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    ring = cv2.dilate(protect_mask, k, iterations=1)
    ring[protect_mask > 0] = 0
    if (ring > 0).sum() < 100:
        return src_rgb

    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        delta_mean = float(np.mean(ref_lab[:, :, ch][ring > 0]) - np.mean(src_lab[:, :, ch][ring > 0]))
        max_shift = 14.0 if ch == 0 else 6.0
        delta_mean = max(-max_shift, min(max_shift, delta_mean))
        out_lab[:, :, ch] = np.clip(src_lab[:, :, ch] + strength * delta_mean, 0.0, 255.0)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def match_lab_interior(ai_rgb, orig_rgb, region_mask, strength=0.55):
    """Align AI-generated region's average LAB luminance & tint back to Cycles physical lighting inside region_mask.
    Preserves 100% of AI local creases/fabric weave/hair strands while eliminating brightness steps at cuffs/collars!
    """
    m = region_mask > 0
    if strength <= 1e-4 or int(m.sum()) < 100:
        return ai_rgb
    ai_lab = cv2.cvtColor(ai_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = ai_lab.copy()
    for ch in range(3):
        delta = float(np.mean(orig_lab[:, :, ch][m]) - np.mean(ai_lab[:, :, ch][m]))
        max_shift = 18.0 if ch == 0 else 8.0
        delta = max(-max_shift, min(max_shift, delta))
        out_lab[:, :, ch] = np.clip(ai_lab[:, :, ch] + strength * delta, 0.0, 255.0)
    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def composite_three_zone(orig_rgb, ai_rgb, masks, feather_px=2.0, color_match=0.35, contact_ai_weight=0.65, scope="person_and_bg"):
    """3-Zone Gradient Composite:
      - clothes_hair_only : 100% BIT-EXACT lock on ALL pixels outside edit_mask (products, hands, shoes, 2K PBR floor, cabinet)!
                            AI fabric/hair texture is LAB-harmonized to Cycles physical lighting and blended strictly inside edit_mask.
      - person_and_bg     : Zone 0 product lock + Zone 1 hand-product contact band + Zone 2 full Sim2Real.
    """
    H, W = orig_rgb.shape[:2]
    if ai_rgb.shape[:2] != (H, W):
        ai_rgb = cv2.resize(ai_rgb, (W, H), interpolation=cv2.INTER_LANCZOS4)

    protect_u8 = masks["protect"]
    prod_u8 = masks["product"]
    cb_u8 = masks["contact_band"]

    if scope == "clothes_hair_only":
        edit_u8 = masks["edit"]
        cl_u8 = masks.get("clothes")
        hr_u8 = masks.get("hair")
        if (edit_u8 > 0).sum() < 50:
            comp = orig_rgb.copy()
        else:
            # Harmonize clothes and hair INDEPENDENTLY so dark hair never shifts bright clothing (and vice-versa)!
            ai_harm = ai_rgb.copy()
            if cl_u8 is not None and (cl_u8 > 0).sum() >= 100 and hr_u8 is not None and (hr_u8 > 0).sum() >= 100:
                cl_h = match_lab_interior(ai_rgb, orig_rgb, cl_u8, strength=max(0.55, float(color_match)))
                hr_h = match_lab_interior(ai_rgb, orig_rgb, hr_u8, strength=0.22)
                ai_harm = np.where((cl_u8 > 0)[:, :, None], cl_h, ai_harm)
                ai_harm = np.where((hr_u8 > 0)[:, :, None], hr_h, ai_harm)
            else:
                ai_harm = match_lab_interior(ai_rgb, orig_rgb, edit_u8, strength=max(0.55, float(color_match)))
            # Tight inward-only feather (zero bleed outside edit_mask -> 0.0000 change on hands/shoes/floor/products!)
            k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            inner_core = cv2.erode(edit_u8, k_in, iterations=1).astype(np.float32) / 255.0
            ksize = max(3, int(round(max(1.5, feather_px) * 3)) | 1)
            soft = cv2.GaussianBlur(edit_u8.astype(np.float32) / 255.0, (ksize, ksize), sigmaX=max(1.2, feather_px * 0.75))
            alpha_ai = np.where(edit_u8 > 0, np.maximum(inner_core, soft), 0.0)
            alpha3 = np.clip(alpha_ai, 0.0, 1.0)[:, :, None]
            comp = np.clip(ai_harm.astype(np.float32) * alpha3 + orig_rgb.astype(np.float32) * (1.0 - alpha3), 0, 255).astype(np.uint8)

        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        prod_inner = cv2.erode(prod_u8, k_in, iterations=1) > 0
        skin_shoe_u8 = masks.get("skin_shoe")
        ss_err = 0.0
        if skin_shoe_u8 is not None and (skin_shoe_u8 > 0).any():
            ss_err = float(np.abs(comp[skin_shoe_u8 > 0].astype(np.float32) - orig_rgb[skin_shoe_u8 > 0].astype(np.float32)).mean())
        if prod_inner.sum() > 0:
            diff_orig = np.abs(comp[prod_inner].astype(np.float32) - orig_rgb[prod_inner].astype(np.float32))
            metrics = {
                "product_inner_px": int(prod_inner.sum()),
                "clothes_hair_px": int((edit_u8 > 0).sum()),
                "contact_band_px": int((cb_u8 > 0).sum()),
                "lock_exact_err_vs_harm": round(float(diff_orig.mean()), 4),
                "skin_shoe_exact_err": round(ss_err, 4),
                "tone_shift_vs_raw_l1": 0.0,
            }
        else:
            metrics = {
                "product_inner_px": 0, "clothes_hair_px": int((edit_u8 > 0).sum()),
                "contact_band_px": int((cb_u8 > 0).sum()), "lock_exact_err_vs_harm": 0.0,
                "skin_shoe_exact_err": round(ss_err, 4), "tone_shift_vs_raw_l1": 0.0,
            }
        return comp, metrics

    orig_harm = match_lab_boundary(orig_rgb, ai_rgb, protect_u8, strength=color_match)

    # Base product-lock alpha (1.0 inside locked product core, feathered 1-2px at outer rim)
    alpha_orig = protect_u8.astype(np.float32) / 255.0
    if feather_px > 0.1:
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        core = cv2.erode(protect_u8, k_erode, iterations=1).astype(np.float32) / 255.0
        ksize = max(3, int(round(feather_px * 3)) | 1)
        blurred = cv2.GaussianBlur(alpha_orig, (ksize, ksize), sigmaX=feather_px, sigmaY=feather_px)
        alpha_orig = np.maximum(core, blurred)
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        outer_lim = cv2.dilate(protect_u8, k_out, iterations=1) > 0
        alpha_orig = np.where(outer_lim, alpha_orig, 0.0)

    # Blend Zone 1 contact band conservatively so fingertip-bottle contact shadow stays crisp & natural
    if (cb_u8 > 0).any() and contact_ai_weight < 0.99:
        cb_f = cv2.GaussianBlur(cb_u8.astype(np.float32) / 255.0, (9, 9), sigmaX=2.5)
        alpha_cb = cb_f * (1.0 - float(contact_ai_weight))
        alpha_orig = np.maximum(alpha_orig, alpha_cb)

    alpha3 = np.clip(alpha_orig, 0.0, 1.0)[:, :, None]
    comp = np.clip(orig_harm.astype(np.float32) * alpha3 + ai_rgb.astype(np.float32) * (1.0 - alpha3), 0, 255).astype(np.uint8)

    # Verify bit-exact lock inside eroded product interior (2px inset)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    prod_inner = cv2.erode(prod_u8, k_in, iterations=1) > 0
    if prod_inner.sum() > 0:
        diff_orig = np.abs(comp[prod_inner].astype(np.float32) - orig_rgb[prod_inner].astype(np.float32))
        diff_harm = np.abs(comp[prod_inner].astype(np.float32) - orig_harm[prod_inner].astype(np.float32))
        metrics = {
            "product_inner_px": int(prod_inner.sum()),
            "contact_band_px": int((cb_u8 > 0).sum()),
            "lock_exact_err_vs_harm": round(float(diff_harm.mean()), 4),
            "tone_shift_vs_raw_l1": round(float(diff_orig.mean()), 2),
        }
    else:
        metrics = {"product_inner_px": 0, "contact_band_px": int((cb_u8 > 0).sum()), "lock_exact_err_vs_harm": 0.0, "tone_shift_vs_raw_l1": 0.0}
    return comp, metrics


def build_person_subzones(orig_rgb, inst_ids, person_mask, depth_u8, held_pid=None):
    """Split person_mask into ultra-tight anatomical hand+contact zones (0.5%-2.5% of frame):
      - active_hand : Strict skin + immediate 26px touch strictly on the grasping hand (NEVER clothes/torso/legs!)
      - hand_merge  : active_hand + exact contact_pocket (gap between fingers & held product) + compact empty hand
                      -> ZERO torso/legs/shoes/background spillover -> ZERO white halos!
      - torso_zone  : 100% of clothes, torso, legs, hair, shoes (person_mask minus active_hand)
    """
    H, W = inst_ids.shape[:2]
    pers_bool = person_mask > 0
    if not pers_bool.any():
        z = np.zeros((H, W), dtype=np.uint8)
        return z, z, z

    # 1. Strict East Asian bare-skin detector strictly inside person_mask (NEVER matches grey/blue/black/striped clothes!)
    R = orig_rgb[:, :, 0].astype(np.int16)
    G = orig_rgb[:, :, 1].astype(np.int16)
    B = orig_rgb[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2HSV)
    ycrcb = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2YCrCb)
    skin_raw = (
        pers_bool & (R > 42) & (R > G + 10) & (R > B + 20) &
        (ycrcb[:, :, 1] >= 138) & (ycrcb[:, :, 1] <= 176) &
        (ycrcb[:, :, 2] >= 75) & (ycrcb[:, :, 2] <= 122) &
        (hsv[:, :, 1] >= 35)
    ).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    skin = cv2.morphologyEx(cv2.morphologyEx(skin_raw, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k9)
    skin[~pers_bool] = 0

    # 2. Active hand: scaled to actual product size (55-115px), strictly skin + 26px immediate contact on person_mask
    held_m = None
    active_hand = np.zeros((H, W), dtype=np.uint8)
    if held_pid is not None and (inst_ids == held_pid).any():
        held_m = (inst_ids == held_pid).astype(np.uint8) * 255
        ys, xs = np.where(held_m > 0)
        prod_sz = max(int(xs.max() - xs.min()), int(ys.max() - ys.min()))
        hand_rad = max(55, min(115, int(round(prod_sz * 0.65 * H / 1080.0))))
        touch_rad = max(16, int(round(26 * H / 1080.0)))
        dist_h = cv2.distanceTransform(255 - held_m, cv2.DIST_L2, 3)
        active_hand = np.where(((dist_h <= hand_rad) & (skin > 0)) | ((dist_h <= touch_rad) & pers_bool), 255, 0).astype(np.uint8)
    elif depth_u8 is not None:
        p_vals = depth_u8[pers_bool]
        thr = float(np.percentile(p_vals, 78.0))
        active_hand = np.where((depth_u8 >= thr) & (skin > 0), 255, 0).astype(np.uint8)

    # 3. Tight contact_pocket EXCLUSIVELY between held product & active hand + compact empty hand (or distal tip of bare arm)
    all_hands = active_hand.copy()
    area_scale = (H * W) / float(1920 * 1080)
    pers_ys, pers_xs = np.where(pers_bool)
    body_cx = float(pers_xs.mean()) if len(pers_xs) else W * 0.5
    body_cy = float(pers_ys.mean()) if len(pers_ys) else H * 0.5
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    for c in range(1, n_cc):
        area = stats[c, cv2.CC_STAT_AREA]
        if int(90 * area_scale) <= area <= int(14000 * area_scale):
            comp = (labels == c).astype(np.uint8) * 255
            all_hands = np.maximum(all_hands, comp)
        elif area > int(14000 * area_scale):
            # Short-sleeve bare arm (e.g. T-shirt/polo): isolate ONLY the distal hand (~115px around farthest fingertip from torso!)
            comp_mask = (labels == c)
            if (comp_mask & (active_hand > 0)).sum() < int(300 * area_scale):
                cy_arr, cx_arr = np.where(comp_mask)
                d2 = (cx_arr - body_cx) ** 2 + (cy_arr - body_cy) ** 2
                far_i = int(np.argmax(d2))
                fx, fy = float(cx_arr[far_i]), float(cy_arr[far_i])
                tip_r = max(65, int(round(115 * H / 1080.0)))
                yy, xx = np.ogrid[:H, :W]
                free_hand = comp_mask & (((xx - fx) ** 2 + (yy - fy) ** 2) <= tip_r * tip_r)
                all_hands[free_hand] = 255

    k35 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    contact_pocket = np.zeros((H, W), dtype=np.uint8)
    if held_m is not None:
        contact_pocket = cv2.bitwise_and(cv2.dilate(held_m, k35, iterations=1), cv2.dilate(active_hand, k35, iterations=1))
    # Also guard small cupped palm interior of empty free hand (prevents Pass 2A white strap/ramen hallucination!)
    empty_hands = np.where((all_hands > 0) & (active_hand == 0), 255, 0).astype(np.uint8)
    if (empty_hands > 0).any():
        k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        empty_pocket = cv2.dilate(empty_hands, k25, iterations=1)
        empty_pocket[pers_bool] = 0
        contact_pocket = np.maximum(contact_pocket, empty_pocket)

    # hand_merge combines exact hands + contact_pocket (strictly excluding products)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hand_merge = np.maximum(cv2.dilate(all_hands, k7, iterations=1), contact_pocket)
    torso_zone = np.where(pers_bool & (all_hands == 0), 255, 0).astype(np.uint8)
    return all_hands, hand_merge, torso_zone


def load_or_estimate_store_bg_mask(ds, sid, inst_ids, depth_u8, masks):
    """Load pixel-exact Store_* exterior background mask exported by 05_postprocess.py (or estimate from far depth)."""
    H, W = inst_ids.shape[:2]
    p = os.path.join(ds, "masks", f"store_bg_{sid:04d}.png")
    if os.path.exists(p):
        bg = np.asarray(Image.open(p).convert("L"))
        if bg.shape != (H, W):
            bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_NEAREST)
        bg = (bg > 127).astype(np.uint8) * 255
    elif depth_u8 is not None:
        bg = ((depth_u8 < 125) & (masks["product"] == 0) & (masks["person"] == 0)).astype(np.uint8) * 255
    else:
        bg = np.zeros((H, W), dtype=np.uint8)
    # Strictly protect products + 4px rim around person so Pass 1 never eats into fingers or products!
    k_prot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    forbid = cv2.dilate(((masks["product"] > 0) | (masks["person"] > 0)).astype(np.uint8) * 255, k_prot, iterations=1)
    bg[forbid > 0] = 0
    return bg


def apply_cctv_osd_watermark(rgb, seed=0):
    """Add authentic subtle Chinese vending CCTV timestamp & camera label (matches train_split1/)."""
    rng = np.random.default_rng(seed)
    H, W = rgb.shape[:2]
    out = rgb.copy()
    day = int(rng.integers(15, 29))
    hr = int(rng.integers(7, 23))
    mn = int(rng.integers(0, 60))
    sc_v = int(rng.integers(0, 60))
    ts = f"2026-10-{day:02d} {hr:02d}:{mn:02d}:{sc_v:02d}"
    cam_lbl = str(rng.choice(["CAM01", "AI CAM", "IP Camera"]))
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


def apply_cctv_codec_finish(rgb, seed=0):
    """Align final image with authentic convenience-store surveillance CCTV hardware (matched to pose/ & train_split1/):
      - Real cheap M12 dome-lens optical MTF softness (0.72-0.84x effective sensor resolution) + classic IPC edge sharpen
      - Visible dusty dome-lens LED veiling glare / milky halation & subtle uneven lens-smudge haze (zero CG sterility!)
      - Visible luminance-dependent CMOS shot/read grain + 4x dark-shadow chroma blotching
      - Mild surveillance WB tint, muted CCTV saturation, natural wide-angle corner vignette
      - Authentic low-bitrate RTSP/H.264 stream compression (YUV 4:2:0 + JPEG Q 50-66)
    Zero geometric shift (0.00 px) — 100% YOLO/COCO/Mask aligned & SKU packaging text stays clearly legible!
    """
    rng = np.random.default_rng(seed)
    H, W = rgb.shape[:2]
    arr = rgb.astype(np.float32)

    # 1. Wide-angle cheap M12 surveillance lens effective optical MTF (0.72-0.84x downsample-upsample)
    #    Breaks hyper-clean 1080p Cycles CG micro-sharpness while keeping 100% readable SKU logos!
    mtf_scale = float(rng.uniform(0.72, 0.84))
    mw, mh = max(32, int(round(W * mtf_scale))), max(32, int(round(H * mtf_scale)))
    arr_mtf = cv2.resize(
        cv2.resize(arr, (mw, mh), interpolation=cv2.INTER_AREA),
        (W, H), interpolation=cv2.INTER_LINEAR,
    )
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W * 0.5) / (W * 0.56)) ** 2 + ((yy - H * 0.5) / (H * 0.56)) ** 2
    # Slightly softer toward wide-angle corners, crisper in central hero zone
    soft_outer = cv2.GaussianBlur(arr_mtf, (0, 0), sigmaX=float(rng.uniform(1.0, 1.65)))
    outer_w = np.clip((r2 - 0.12) * 0.65, 0.0, 0.62)[:, :, None]
    arr = arr_mtf * (1.0 - outer_w) + soft_outer * outer_w

    # Classic HiSilicon/Hikvision IPC in-camera edge sharpening on soft M12 optics
    usm_blur = cv2.GaussianBlur(arr, (0, 0), sigmaX=float(rng.uniform(1.15, 1.55)))
    usm_amt = float(rng.uniform(0.32, 0.52))
    arr = np.clip(arr + usm_amt * (arr - usm_blur), 0.0, 255.0)

    # 2. Visible dusty dome-lens LED veiling glare / halation + subtle asymmetric dome smudge haze
    hi = np.clip((arr - 185.0) / 70.0, 0.0, 1.0)
    if hi.max() > 0.02:
        veiling_mid = cv2.GaussianBlur(hi, (0, 0), sigmaX=float(rng.uniform(28.0, 48.0)))
        veiling_wide = cv2.GaussianBlur(hi, (0, 0), sigmaX=float(rng.uniform(90.0, 150.0)))
        veil_str = float(rng.uniform(42.0, 72.0))
        # Cool-milky dusty lens scatter (matches pose/1000154013 upper LED haze!)
        veil_tint = np.array([0.96, 0.99, 1.05], dtype=np.float32)[None, None, :]
        arr = np.clip(arr + (0.45 * veiling_mid + 0.55 * veiling_wide) * veil_str * veil_tint, 0.0, 255.0)

    # Subtle uneven plastic dome dust/condensation patch (gentle low-freq milky lift in one side/quadrant)
    sx = float(rng.uniform(0.15, 0.85)) * W
    sy = float(rng.uniform(0.08, 0.55)) * H
    sr = float(rng.uniform(0.28, 0.48)) * W
    smudge_g = np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sr * sr))).astype(np.float32)[:, :, None]
    smudge_lift = float(rng.uniform(7.0, 15.0)) * smudge_g
    black_lift = float(rng.uniform(5.0, 11.0))
    arr = np.clip(arr * (1.0 - (black_lift + smudge_lift) / 255.0) + black_lift + smudge_lift, 0.0, 255.0)

    # 3. Surveillance white-balance drift, slightly muted CCTV color & natural wide-angle vignette
    arr[:, :, 0] *= float(rng.uniform(0.95, 1.04))
    arr[:, :, 1] *= float(rng.uniform(0.98, 1.02))
    arr[:, :, 2] *= float(rng.uniform(0.94, 1.05))
    arr = np.clip(arr, 0.0, 255.0)
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.80, 0.92)), 0.0, 255.0)
    arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    vig_str = float(rng.uniform(0.16, 0.26))
    vig = np.clip(1.0 - vig_str * r2, 0.68, 1.0)[:, :, None]
    arr *= vig

    # 4. Visible luminance-dependent CMOS shot/read grain + faint horizontal CMOS rolling-band texture
    luma_n = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    dark_w = np.clip((1.0 - luma_n) ** 1.35, 0.0, 1.0)
    base_sigma = float(rng.uniform(4.2, 6.8))
    sigma_map = (base_sigma * (0.52 + 1.35 * dark_w))[:, :, None]
    # Slightly coarser 2px sensor grain (matches low-light IPC ISP denoising residue!)
    gw, gh = max(2, int(round(W * 0.65))), max(2, int(round(H * 0.65)))
    coarse_n = cv2.resize(rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
    fine_n = rng.normal(0.0, 1.0, (H, W, 1)).astype(np.float32)
    luma_grain = (0.55 * coarse_n + 0.45 * fine_n) * sigma_map
    rgb_grain = rng.normal(0.0, 1.0, (H, W, 3)).astype(np.float32) * sigma_map * 0.42
    # Very subtle dim-light CMOS horizontal row read-noise banding (<=1.5px luma)
    row_band = rng.normal(0.0, float(rng.uniform(0.7, 1.4)), (H, 1, 1)).astype(np.float32) * dark_w[:, :, None]
    noisy = np.clip(arr + luma_grain + rgb_grain + row_band, 0.0, 255.0).astype(np.uint8)

    # 5. YUV 4:2:0 chroma subsampling + visible 4x dark-shadow chroma blotching (classic dim-store IPC!)
    ycrcb = cv2.cvtColor(noisy, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cw, ch = max(2, W // 2), max(2, H // 2)
    bw, bh = max(2, W // 5), max(2, H // 5)
    chroma_blotch_amp = float(rng.uniform(4.8, 8.2))
    for ch_idx in (1, 2):
        sub = cv2.resize(ycrcb[:, :, ch_idx], (cw, ch), interpolation=cv2.INTER_AREA)
        up = cv2.resize(sub, (W, H), interpolation=cv2.INTER_LINEAR)
        blotch_lo = rng.normal(0.0, chroma_blotch_amp, (bh, bw)).astype(np.float32)
        blotch = cv2.resize(blotch_lo, (W, H), interpolation=cv2.INTER_LINEAR) * dark_w
        ycrcb[:, :, ch_idx] = np.clip(up + blotch, 0.0, 255.0)
    rgb_420 = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2RGB)

    # 6. Authentic low-bitrate RTSP/H.264 surveillance stream compression (Quality 52-66)
    q = int(rng.integers(52, 67))
    buf = io.BytesIO()
    Image.fromarray(rgb_420, mode="RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


# ---------------------------------------------------------------------------
# 2. Refinement Backends (Diffusers Dual-CN / ComfyUI Dual-CN / A1111 / External / Local)
# ---------------------------------------------------------------------------
def _png_bytes(arr_rgb_or_l):
    buf = io.BytesIO()
    Image.fromarray(arr_rgb_or_l).save(buf, format="PNG")
    return buf.getvalue()


def refine_local_photofx(orig_rgb, depth_u16, masks, seed=0):
    """Zero-GPU offline photometric Sim2Real baseline for local verification."""
    rng = np.random.default_rng(seed)
    out = orig_rgb.astype(np.float32)
    H, W = out.shape[:2]

    edit_f = cv2.GaussianBlur(masks["edit"].astype(np.float32) / 255.0, (9, 9), 2.5)[:, :, None]
    person_f = cv2.GaussianBlur(masks["person"].astype(np.float32) / 255.0, (7, 7), 2.0)[:, :, None]
    cb_f = cv2.GaussianBlur(masks["contact_band"].astype(np.float32) / 255.0, (9, 9), 2.5)[:, :, None]

    # Local micro-contrast (CLAHE on L channel)
    lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(12, 12))
    lab_enh = lab.copy()
    lab_enh[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb_enh = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2RGB).astype(np.float32)
    out = out * (1.0 - 0.30 * edit_f) + rgb_enh * (0.30 * edit_f)

    # Subtle warm skin subsurface & pore texture + gentle contact-band micro-shadow darkening
    warm_gain = np.array([1.025, 1.002, 0.968], dtype=np.float32)[None, None, :]
    pore_noise = rng.normal(0.0, 2.0, (H, W, 1)).astype(np.float32)
    out = out * (1.0 - person_f) + np.clip(out * warm_gain + pore_noise, 0, 255) * person_f
    out = out * (1.0 - 0.06 * cb_f)  # subtle contact AO along finger-product seam

    # Mild wide-angle CCTV lens vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W * 0.5) / (W * 0.62)) ** 2 + ((yy - H * 0.5) / (H * 0.62)) ** 2
    vig = np.clip(1.0 - 0.13 * r2, 0.82, 1.0)[:, :, None]
    out = out * (1.0 - edit_f * (1.0 - vig))
    return np.clip(out, 0, 255).astype(np.uint8)


def refine_external_dir(sample_id, external_dir):
    candidates = [
        os.path.join(external_dir, f"rgb_{sample_id:04d}.png"),
        os.path.join(external_dir, f"rgb_{sample_id:04d}.jpg"),
        os.path.join(external_dir, f"{sample_id:04d}.png"),
        os.path.join(external_dir, f"{sample_id:04d}.jpg"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert("RGB"))
    raise FileNotFoundError(f"No external refined image found for sample {sample_id:04d} in {external_dir}")


def refine_a1111(orig_rgb, depth_u8, canny_u8, edit_mask, args, seed):
    b64_img = base64.b64encode(_png_bytes(orig_rgb)).decode("ascii")
    b64_mask = base64.b64encode(_png_bytes(edit_mask)).decode("ascii")
    H, W = orig_rgb.shape[:2]
    cn_units = []
    if depth_u8 is not None:
        cn_units.append({
            "enabled": True, "module": "none", "model": "diffusers_xl_depth_mid",
            "weight": args.depth_strength, "image": base64.b64encode(_png_bytes(depth_u8)).decode("ascii"),
            "control_mode": "Balanced",
        })
    if (not args.no_canny) and canny_u8 is not None:
        cn_units.append({
            "enabled": True, "module": "none", "model": "diffusers_xl_canny_mid",
            "weight": args.canny_strength, "image": base64.b64encode(_png_bytes(canny_u8)).decode("ascii"),
            "control_mode": "Balanced",
        })
    payload = {
        "init_images": [b64_img], "mask": b64_mask, "mask_blur": 4,
        "inpainting_fill": 1, "inpaint_full_res": False,
        "prompt": args.prompt, "negative_prompt": args.neg_prompt,
        "denoising_strength": args.denoise, "steps": args.steps, "cfg_scale": args.cfg,
        "seed": seed, "width": W, "height": H,
    }
    if cn_units:
        payload["alwayson_scripts"] = {"controlnet": {"args": cn_units}}
    req = urllib.request.Request(
        args.server.rstrip("/") + "/sdapi/v1/img2img",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    raw = base64.b64decode(res["images"][0].split(",")[-1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _comfy_upload_png(server, filename, png_bytes):
    boundary = "----AntigravityComfy" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        server.rstrip("/") + "/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]


def refine_comfyui(orig_rgb, depth_u8, canny_u8, edit_mask, args, seed, sample_id):
    wf = json.load(open(args.workflow, encoding="utf-8"))
    rgb_name = _comfy_upload_png(args.server, f"sim_rgb_{sample_id:04d}.png", _png_bytes(orig_rgb))
    mask_name = _comfy_upload_png(args.server, f"sim_mask_{sample_id:04d}.png", _png_bytes(edit_mask))
    depth_name = _comfy_upload_png(
        args.server, f"sim_depth_{sample_id:04d}.png",
        _png_bytes(depth_u8 if depth_u8 is not None else np.zeros(orig_rgb.shape[:2], dtype=np.uint8)),
    )
    canny_name = _comfy_upload_png(
        args.server, f"sim_canny_{sample_id:04d}.png",
        _png_bytes(canny_u8 if canny_u8 is not None else np.zeros(orig_rgb.shape[:2], dtype=np.uint8)),
    )

    for nid, node in wf.items():
        title = node.get("_meta", {}).get("title", "")
        inputs = node.get("inputs", {})
        if title == "Input_RGB":
            inputs["image"] = rgb_name
        elif title == "Input_Depth":
            inputs["image"] = depth_name
        elif title == "Input_Canny":
            inputs["image"] = canny_name
        elif title == "Input_EditMask":
            inputs["image"] = mask_name
        elif title == "Positive_Prompt":
            inputs["text"] = args.prompt
        elif title == "Negative_Prompt":
            inputs["text"] = args.neg_prompt
        elif title == "ControlNet_Depth_Apply":
            inputs["strength"] = args.depth_strength
        elif title == "ControlNet_Canny_Apply":
            inputs["strength"] = 0.0 if args.no_canny else args.canny_strength
        elif title == "KSampler_Sim2Real":
            inputs["seed"] = int(seed)
            inputs["steps"] = int(args.steps)
            inputs["cfg"] = float(args.cfg)
            inputs["denoise"] = float(args.denoise)

    client_id = uuid.uuid4().hex
    req = urllib.request.Request(
        args.server.rstrip("/") + "/prompt",
        data=json.dumps({"prompt": wf, "client_id": client_id}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]

    hist_url = args.server.rstrip("/") + f"/history/{prompt_id}"
    for _ in range(300):
        time.sleep(1.0)
        with urllib.request.urlopen(hist_url, timeout=30) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if prompt_id in hist:
            outputs = hist[prompt_id].get("outputs", {})
            for out_node in outputs.values():
                if "images" in out_node and out_node["images"]:
                    im_info = out_node["images"][0]
                    qs = urllib.parse.urlencode({
                        "filename": im_info["filename"],
                        "subfolder": im_info.get("subfolder", ""),
                        "type": im_info.get("type", "output"),
                    })
                    with urllib.request.urlopen(args.server.rstrip("/") + f"/view?{qs}", timeout=60) as ir:
                        return np.asarray(Image.open(io.BytesIO(ir.read())).convert("RGB"))
            raise RuntimeError(f"ComfyUI finished prompt {prompt_id} with no output images.")
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out.")


_DIFFUSERS_PIPE = None


def _ensure_diffusers_pipe(args):
    """Lazy-load SDXL + Multi-ControlNet (Depth + Canny) + optional Real-Cooler LoRA once per process."""
    global _DIFFUSERS_PIPE
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline, DPMSolverMultistepScheduler

    use_canny = (not args.no_canny)
    if _DIFFUSERS_PIPE is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif torch.cuda.is_available():
            dtype = torch.float16
        else:
            dtype = torch.float32

        def _load_cn(model_id):
            try:
                return ControlNetModel.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)
            except Exception:
                return ControlNetModel.from_pretrained(model_id, torch_dtype=dtype)

        cn_depth = _load_cn(args.controlnet_depth)
        if use_canny:
            cn_canny = _load_cn(args.controlnet_canny)
            cns = [cn_depth, cn_canny]
        else:
            cns = cn_depth

        load_kwargs = dict(controlnet=cns, torch_dtype=dtype, use_safetensors=True)
        pipe = None
        for lfo in (True, False):
            for var in (("fp16", None) if dtype != torch.float32 else (None,)):
                kw = dict(load_kwargs, local_files_only=lfo)
                if var is not None:
                    kw["variant"] = var
                try:
                    pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(args.sdxl_model, **kw)
                    break
                except Exception:
                    continue
            if pipe is not None:
                break
        if pipe is None:
            raise RuntimeError(f"Failed to load SDXL model: {args.sdxl_model}")

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        if args.lora_path:
            if not os.path.exists(args.lora_path):
                print(f"[WARN] LoRA path not found locally ({args.lora_path}); attempting HuggingFace load...")
            pipe.load_lora_weights(args.lora_path)
            if hasattr(pipe, "fuse_lora"):
                pipe.fuse_lora(lora_scale=float(args.lora_scale))
            print(f"[Sim2Real] Loaded Real-Cooler LoRA: {args.lora_path} (scale={args.lora_scale})")
        if torch.cuda.is_available():
            pipe.to("cuda")
            if dtype == torch.float16 and hasattr(pipe, "vae"):
                pipe.vae.to(torch.float32)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
        _DIFFUSERS_PIPE = pipe
    return _DIFFUSERS_PIPE


def _run_diffusers_pass(pipe, init_rgb, depth_u8, canny_u8, edit_mask, prompt, neg_prompt, denoise, depth_s, canny_s, steps, cfg, seed, use_canny=True, target_max_w=1280, force_min_w=0):
    import torch
    H, W = init_rgb.shape[:2]
    w_target = min(W, int(target_max_w))
    if force_min_w > 0:
        w_target = max(w_target, int(force_min_w))
    w_sd = (w_target // 8) * 8
    h_sd = (int(round(w_sd * H / float(W))) // 8) * 8

    im_pil = Image.fromarray(init_rgb).resize((w_sd, h_sd), Image.LANCZOS)
    mask_pil = Image.fromarray(edit_mask, mode="L").resize((w_sd, h_sd), Image.NEAREST)
    d_arr = depth_u8 if depth_u8 is not None else np.zeros((H, W), dtype=np.uint8)
    depth_pil = Image.fromarray(np.stack([d_arr, d_arr, d_arr], axis=-1)).resize((w_sd, h_sd), Image.LANCZOS)

    if use_canny:
        c_arr = canny_u8 if canny_u8 is not None else extract_canny_edges(init_rgb)
        canny_pil = Image.fromarray(np.stack([c_arr, c_arr, c_arr], axis=-1)).resize((w_sd, h_sd), Image.LANCZOS)
        ctrl_imgs = [depth_pil, canny_pil]
        ctrl_scales = [float(depth_s), float(canny_s)]
    else:
        ctrl_imgs = depth_pil
        ctrl_scales = float(depth_s)

    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(seed))
    out_pil = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        image=im_pil,
        mask_image=mask_pil,
        control_image=ctrl_imgs,
        strength=float(denoise),
        controlnet_conditioning_scale=ctrl_scales,
        num_inference_steps=int(steps),
        guidance_scale=float(cfg),
        generator=gen,
    ).images[0]
    return np.asarray(out_pil.resize((W, H), Image.LANCZOS).convert("RGB"))


def refine_diffusers(orig_rgb, depth_u8, canny_u8, masks, args, seed, store_bg_mask=None, hand_zone=None, hand_protect_p2=None, torso_zone=None):
    """Run v10.2 Coherent Dual-Pass + Seamless LAB-Matched Hand-Lock SDXL + Real-Cooler LoRA:
      - Pass 1  (Exterior Store BG, denoise=0.78): Replaces empty 3D tiles with real dim shop floor/boxes/shelves.
      - Pass 2A (FULL-FRAME Rich Realism Pass, denoise=0.54, NO inpaint hole!):
                Produces 100% seamless global lighting, rich clothes, real hair, shoes & glass reflections with ZERO white halos!
      - Pass 2B (FULL-FRAME Exact-Anatomy Pass on SAME stage1_rgb, hand_denoise=0.26, Depth=0.90, Canny=0.78):
                Produces razor-sharp <1px-locked fingers, zero clipping & zero hallucinated cartons/snacks!
      - Merge   (LAB-Harmonized Smooth Blend of Pass 2B -> Pass 2A strictly on hand_merge_mask):
                Zero halos, 100% rich v10 environment/clothes, AND 100% zero-clipping hand-product interaction!
    """
    pipe = _ensure_diffusers_pipe(args)
    use_canny = (not args.no_canny)

    if args.scope == "clothes_hair_only":
        # --- DECOUPLED HYBRID MODE: Pass A (Clothes ONLY) + Pass B (High-Res Local-Crop Hair ONLY) ---
        # Skips Pass 1 floor repaint entirely -> 0% chance of extra legs/feet/hands/doors!
        # Separating clothes vs hair eliminates SDXL confusing draped Long01 hair for a dark vest/jacket!
        H, W = orig_rgb.shape[:2]
        cl_m = masks.get("clothes", masks["edit"])
        hr_m = masks.get("hair", np.zeros((H, W), dtype=np.uint8))
        out_rgb = orig_rgb.copy()

        # --- PASS A: Clothes ONLY (pure garment prompt, excludes hair/skin/shoes/products/floor) ---
        if (cl_m > 0).sum() >= 150:
            k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            sdxl_cl_mask = cv2.dilate(cl_m, k_pad, iterations=1)
            sdxl_cl_mask[masks["product"] > 0] = 0
            if (hr_m > 0).any():
                sdxl_cl_mask[hr_m > 0] = 0

            canny_cl = canny_u8.astype(np.float32).copy()
            k_sil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            sil_cl = (cv2.morphologyEx(cl_m, cv2.MORPH_GRADIENT, k_sil) > 0)
            int_cl = (cl_m > 0) & (~sil_cl)
            canny_cl[int_cl] *= 0.10
            canny_cl[sil_cl] *= 0.68
            canny_cl_u8 = np.clip(canny_cl, 0, 255).astype(np.uint8)

            prompt_cl = CLOTHES_HAIR_PROMPT if args.prompt == DEFAULT_PROMPT else args.prompt
            neg_cl = CLOTHES_HAIR_NEG_PROMPT if args.neg_prompt == DEFAULT_NEG_PROMPT else args.neg_prompt
            cl_gen = _run_diffusers_pass(
                pipe, orig_rgb, depth_u8, canny_cl_u8, sdxl_cl_mask,
                prompt=prompt_cl, neg_prompt=neg_cl,
                denoise=float(args.denoise), depth_s=float(args.depth_strength), canny_s=float(args.canny_strength),
                steps=int(args.steps), cfg=float(args.cfg),
                seed=int(seed), use_canny=use_canny,
            )
            # Keep Pass A strictly inside cl_m so Pass B sees exact crisp surrounding clothes + locked skin/floor!
            cl_sel = (cl_m > 0)[:, :, None]
            out_rgb = np.where(cl_sel, cl_gen, out_rgb)

        # --- PASS B: Full-Frame Native-CCTV Hair Pass (triggered ONLY when hair is visible!) ---
        # Runs at the EXACT SAME full-frame 1280x720 CCTV scale & full Real-Cooler LoRA v2 weight as Pass A
        # so hair texture scale, grain, dark East Asian color, and overhead lighting match 100% natively!
        # Separating hair_mask + hair-only prompt prevents SDXL from ever mistaking draped dark hair for a vest/jacket.
        if (hr_m > 0).sum() >= 600:
            hr_bool = hr_m > 0
            hr_init_rgb = out_rgb.copy()
            # Only apply a very subtle shadow floor lift (+6..+10) if 3D hair is crushed pitch-black (luma < 36)
            # — NEVER wash out dark black hair into grey/silver!
            mean_luma = float(hr_init_rgb[hr_bool].mean()) if hr_bool.any() else 50.0
            if mean_luma < 36.0:
                add_l = min(10.0, 38.0 - mean_luma)
                lifted = np.clip(hr_init_rgb.astype(np.float32) + add_l, 0, 255).astype(np.uint8)
                hr_init_rgb = np.where(hr_bool[:, :, None], lifted, hr_init_rgb)

            # Smooth faceted 3D hair-card ridges inside depth map while keeping exact head/shoulder context
            depth_hr = depth_u8.copy() if depth_u8 is not None else None
            if depth_hr is not None:
                d_smooth = cv2.GaussianBlur(depth_hr, (21, 21), 6.0)
                depth_hr = np.where(hr_bool, d_smooth, depth_hr)

            # Zero interior Canny inside hair & soften hairline contour so 3D hairline never forces a hard cap brim!
            canny_hr = extract_canny_edges(hr_init_rgb).astype(np.float32)
            k_sil_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            sil_h = (cv2.morphologyEx(hr_m, cv2.MORPH_GRADIENT, k_sil_h) > 0)
            canny_hr[hr_bool & (~sil_h)] = 0.0
            canny_hr[sil_h] *= 0.25
            canny_hr_u8 = np.clip(canny_hr, 0, 255).astype(np.uint8)

            # Edge-clipped small dark hair strip (e.g. bottom edge hairline): give SDXL slightly more freedom
            # while keeping full-frame 1280x720 CCTV scale & full LoRA 0.84 so it renders natural black hair, not a cap!
            ys_h, _ = np.where(hr_bool)
            bh_h = int(ys_h.max() - ys_h.min() + 1) if len(ys_h) else H
            is_edge_strip = (len(ys_h) > 0) and (int(ys_h.max()) >= H - 4) and (bh_h < int(0.28 * H))
            hr_den = min(0.68, float(args.hair_denoise) + (0.08 if is_edge_strip else 0.0))
            hr_dep = max(0.38, float(args.hair_depth_strength) - (0.14 if is_edge_strip else 0.0))
            hr_can = float(args.hair_canny_strength) * (0.5 if is_edge_strip else 1.0)

            k_pad_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            sdxl_hr_mask = cv2.dilate(hr_m, k_pad_h, iterations=1)
            sdxl_hr_mask[masks["product"] > 0] = 0

            hr_gen = _run_diffusers_pass(
                pipe, hr_init_rgb, depth_hr, canny_hr_u8, sdxl_hr_mask,
                prompt=HAIR_ONLY_PROMPT, neg_prompt=HAIR_ONLY_NEG_PROMPT,
                denoise=hr_den,
                depth_s=hr_dep,
                canny_s=hr_can,
                steps=int(args.steps), cfg=float(args.cfg) + (0.5 if is_edge_strip else 0.0),
                seed=int(seed) + 31337, use_canny=use_canny,
            )
            out_rgb = np.where(hr_bool[:, :, None], hr_gen, out_rgb)

        return out_rgb

    do_decoupled = (not args.no_zone_decoupled) and (args.scope == "person_and_bg")

    stage1_rgb = orig_rgb
    if do_decoupled and store_bg_mask is not None and (store_bg_mask > 0).sum() > 2500:
        # --- PASS 1: High-denoise exterior store background hallucination (erases fake 3D tile grid!) ---
        bg_prompt = BG_SCENE_PROMPTS[int(seed) % len(BG_SCENE_PROMPTS)]
        canny_p1 = canny_u8.copy()
        canny_p1[store_bg_mask > 0] = 0
        depth_p1 = depth_u8.copy() if depth_u8 is not None else None
        if depth_p1 is not None:
            # Fill foreground with floor median depth BEFORE blurring so bottles/hands NEVER bleed phantom depth bumps onto floor!
            bg_vals = depth_p1[store_bg_mask > 0]
            floor_med = int(np.median(bg_vals)) if len(bg_vals) > 0 else 80
            d_floor_only = np.where(store_bg_mask > 0, depth_p1, floor_med).astype(np.uint8)
            d_blur = cv2.GaussianBlur(d_floor_only, (61, 61), 18.0)
            depth_p1 = np.where(store_bg_mask > 0, d_blur, depth_p1)

        bg_gen = _run_diffusers_pass(
            pipe, orig_rgb, depth_p1, canny_p1, store_bg_mask,
            prompt=bg_prompt, neg_prompt=BG_NEG_PROMPT,
            denoise=float(args.bg_denoise), depth_s=float(args.bg_depth_strength), canny_s=0.18,
            steps=max(22, int(args.steps) - 4), cfg=float(args.cfg) + 0.5,
            seed=int(seed) + 1337, use_canny=use_canny,
        )
        bg_alpha = cv2.GaussianBlur(store_bg_mask.astype(np.float32) / 255.0, (11, 11), 3.0)[:, :, None]
        stage1_rgb = np.clip(
            bg_gen.astype(np.float32) * bg_alpha + orig_rgb.astype(np.float32) * (1.0 - bg_alpha),
            0, 255,
        ).astype(np.uint8)

    # --- PASS 2A: FULL-FRAME Clean Unified Realism Pass ---
    # Keep outer body silhouette contour (0.68) so limbs/shoes NEVER mutate, while dropping INTERIOR 3D polygon
    # stripes on torso/hair to 0.12 so SDXL + LoRA v2 transforms plastic hair caps & smooth clay shirts into REAL hair & fabric!
    canny_p2 = extract_canny_edges(stage1_rgb).astype(np.float32)
    if do_decoupled:
        if torso_zone is not None and (torso_zone > 0).any():
            k_sil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            sil = (cv2.morphologyEx(masks["person"], cv2.MORPH_GRADIENT, k_sil) > 0) & (torso_zone > 0)
            interior = (torso_zone > 0) & (~sil)
            canny_p2[interior] = canny_p2[interior] * 0.12
            canny_p2[sil] = np.maximum(canny_p2[sil] * 0.68, canny_u8.astype(np.float32)[sil] * 0.65)
        if store_bg_mask is not None and (store_bg_mask > 0).any():
            canny_p2[store_bg_mask > 0] *= 0.28
        if hand_zone is not None and (hand_zone > 0).any():
            canny_p2[hand_zone > 0] = canny_u8.astype(np.float32)[hand_zone > 0]
    canny_p2_u8 = np.clip(canny_p2, 0, 255).astype(np.uint8)

    rich_rgb = _run_diffusers_pass(
        pipe, stage1_rgb, depth_u8, canny_p2_u8, masks["edit"],
        prompt=args.prompt, neg_prompt=args.neg_prompt,
        denoise=float(args.denoise), depth_s=float(args.depth_strength), canny_s=float(args.canny_strength),
        steps=int(args.steps), cfg=float(args.cfg),
        seed=int(seed), use_canny=use_canny,
    )

    hmode = getattr(args, "hand_mode", "3d_photometric")
    if hmode == "unified" or not (do_decoupled and hand_protect_p2 is not None and (hand_protect_p2 > 0).any()):
        return rich_rgb

    if hmode == "3d_photometric":
        # --- v10.6 SEAMLESS FINGERTIP-ONLY PHOTOMETRIC LOCK (ZERO mid-forearm seam, ZERO mist puff!) ---
        # Because Pass 2A runs at clean denoise=0.38 + Depth=0.80 + Canny=0.52, arms/shoes/clothes/gaps are ALREADY clean!
        # We ONLY softly restore crisp 1080p 3D Cycles finger/nail detail right on the fingertips (wide soft 21px feather
        # into the back of the hand -> ZERO visible seam on bare forearms/wrists!).
        hand_only = (hand_zone > 0).astype(np.uint8) * 255 if hand_zone is not None else np.zeros(orig_rgb.shape[:2], dtype=np.uint8)
        hand_only[masks["product"] > 0] = 0
        out = rich_rgb.copy()
        if (hand_only > 0).sum() > 30:
            hand_harm = match_lab_boundary(orig_rgb, rich_rgb, hand_only, strength=0.92)
            # Subtle fingertip-weighted blend (max 0.62, wide 29px feather -> photographic skin + crisp nails + ZERO arm seam!)
            a_hand = cv2.GaussianBlur(hand_only.astype(np.float32) / 255.0, (29, 29), 8.5)
            a_hand = np.where(masks["person"] > 0, a_hand * 0.62, 0.0)[:, :, None]
            out = np.clip(hand_harm.astype(np.float32) * a_hand + out.astype(np.float32) * (1.0 - a_hand), 0, 255).astype(np.uint8)
        return out

    if float(args.hand_denoise) <= 0.02:
        return rich_rgb

    # --- Optional Pass 2B (--hand-mode ai_exact): FULL-FRAME low-denoise pass ---
    # Runs coherently over full edit_mask (no cutout seams!) so fingers stay <1px exact & floor matches stage1_rgb!
    canny_exact = extract_canny_edges(stage1_rgb)
    if hand_protect_p2 is not None:
        canny_exact[hand_protect_p2 > 0] = canny_u8[hand_protect_p2 > 0]
    exact_rgb = _run_diffusers_pass(
        pipe, stage1_rgb, depth_u8, canny_exact, masks["edit"],
        prompt=HAND_REFINE_PROMPT, neg_prompt=HAND_NEG_PROMPT,
        denoise=float(args.hand_denoise), depth_s=0.90, canny_s=0.78,
        steps=max(24, int(args.steps)), cfg=5.0,
        seed=int(seed) + 7777, use_canny=use_canny,
    )

    # --- SEAMLESS LAB-MATCHED MERGE: blend exact_rgb into rich_rgb strictly inside hand_merge_mask ---
    merge_m = hand_protect_p2.copy()
    merge_m[masks["product"] > 0] = 0
    if (merge_m > 0).sum() < 100:
        return rich_rgb

    # Match exact_rgb's LAB brightness & warmth to rich_rgb's surrounding ring -> ZERO bright border/halo!
    exact_harm = match_lab_boundary(exact_rgb, rich_rgb, merge_m, strength=0.85)
    alpha_h = cv2.GaussianBlur(merge_m.astype(np.float32) / 255.0, (19, 19), 5.5)[:, :, None]
    merged = np.clip(
        exact_harm.astype(np.float32) * alpha_h + rich_rgb.astype(np.float32) * (1.0 - alpha_h),
        0, 255,
    ).astype(np.uint8)
    return merged


_FLUX_PIPE = None


def _ensure_flux_pipe(args):
    """Lazy-load FLUX.1-dev-bnb-4bit + Depth ControlNet + optional Real-Cooler FLUX LoRA (24GB 4090 safe)."""
    global _FLUX_PIPE
    import torch
    from diffusers import FluxControlNetModel, FluxControlNetInpaintPipeline

    if _FLUX_PIPE is None:
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        try:
            cn_depth = FluxControlNetModel.from_pretrained(args.flux_controlnet_depth, torch_dtype=dtype, local_files_only=True)
        except Exception:
            cn_depth = FluxControlNetModel.from_pretrained(args.flux_controlnet_depth, torch_dtype=dtype)

        try:
            pipe = FluxControlNetInpaintPipeline.from_pretrained(
                args.flux_model, controlnet=cn_depth, torch_dtype=dtype, local_files_only=True
            )
        except Exception:
            pipe = FluxControlNetInpaintPipeline.from_pretrained(
                args.flux_model, controlnet=cn_depth, torch_dtype=dtype
            )

        if args.lora_path:
            pipe.load_lora_weights(args.lora_path)
            # Never call fuse_lora() on 4-bit NF4 weights — pass scale cleanly via joint_attention_kwargs!
            print(f"[Sim2Real/FLUX] Loaded Real-Cooler FLUX LoRA: {args.lora_path} (scale={args.lora_scale})")
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
        _FLUX_PIPE = pipe
    return _FLUX_PIPE


def _run_flux_pass(pipe, init_rgb, depth_u8, edit_mask, prompt, denoise, depth_s, steps, guidance, lora_scale, seed, has_lora=False):
    import torch
    H, W = init_rgb.shape[:2]
    w_fl = (min(W, 1280) // 16) * 16
    h_fl = (int(round(w_fl * H / float(W))) // 16) * 16

    im_pil = Image.fromarray(init_rgb).resize((w_fl, h_fl), Image.LANCZOS)
    mask_pil = Image.fromarray(edit_mask, mode="L").resize((w_fl, h_fl), Image.NEAREST)
    d_arr = depth_u8 if depth_u8 is not None else np.zeros((H, W), dtype=np.uint8)
    depth_pil = Image.fromarray(np.stack([d_arr, d_arr, d_arr], axis=-1)).resize((w_fl, h_fl), Image.LANCZOS)

    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(seed))
    kw = dict(
        prompt=prompt,
        image=im_pil,
        mask_image=mask_pil,
        control_image=depth_pil,
        height=h_fl,
        width=w_fl,
        strength=float(denoise),
        controlnet_conditioning_scale=float(depth_s),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=gen,
    )
    if has_lora:
        kw["joint_attention_kwargs"] = {"scale": float(lora_scale)}
    out_pil = pipe(**kw).images[0]
    return np.asarray(out_pil.resize((W, H), Image.LANCZOS).convert("RGB"))


def refine_flux(orig_rgb, depth_u8, masks, args, seed, store_bg_mask=None, hand_zone=None):
    """Run 2-pass Zone-Decoupled FLUX.1-dev + Depth ControlNet + Real-Cooler FLUX LoRA + 3D Photometric Hand Lock."""
    pipe = _ensure_flux_pipe(args)
    do_decoupled = (not args.no_zone_decoupled) and (args.scope == "person_and_bg")
    has_lora = bool(args.lora_path)
    g_scale = float(args.flux_guidance)

    stage1_rgb = orig_rgb
    if do_decoupled and store_bg_mask is not None and (store_bg_mask > 0).sum() > 2500:
        bg_prompt = BG_SCENE_PROMPTS[int(seed) % len(BG_SCENE_PROMPTS)]
        depth_p1 = depth_u8.copy() if depth_u8 is not None else None
        if depth_p1 is not None:
            # Fill foreground with floor median depth BEFORE blurring so bottles/hands NEVER bleed phantom depth bumps onto floor!
            bg_vals = depth_p1[store_bg_mask > 0]
            floor_med = int(np.median(bg_vals)) if len(bg_vals) > 0 else 80
            d_floor_only = np.where(store_bg_mask > 0, depth_p1, floor_med).astype(np.uint8)
            d_blur = cv2.GaussianBlur(d_floor_only, (61, 61), 18.0)
            depth_p1 = np.where(store_bg_mask > 0, d_blur, depth_p1)
        bg_gen = _run_flux_pass(
            pipe, orig_rgb, depth_p1, store_bg_mask,
            prompt=bg_prompt, denoise=min(0.62, float(args.bg_denoise)), depth_s=float(args.bg_depth_strength),
            steps=max(20, int(args.steps) - 4), guidance=g_scale,
            lora_scale=float(args.lora_scale) * 0.60, seed=int(seed) + 1337, has_lora=has_lora,
        )
        bg_alpha = cv2.GaussianBlur(store_bg_mask.astype(np.float32) / 255.0, (11, 11), 3.0)[:, :, None]
        stage1_rgb = np.clip(
            bg_gen.astype(np.float32) * bg_alpha + orig_rgb.astype(np.float32) * (1.0 - bg_alpha),
            0, 255,
        ).astype(np.uint8)

    # Full-frame coherent FLUX Depth pass (16-ch VAE + MMDiT preserves top-down human anatomy & clothes cleanly!)
    rich_rgb = _run_flux_pass(
        pipe, stage1_rgb, depth_u8, masks["edit"],
        prompt=args.prompt, denoise=float(args.denoise), depth_s=float(args.depth_strength),
        steps=int(args.steps), guidance=g_scale,
        lora_scale=float(args.lora_scale), seed=int(seed), has_lora=has_lora,
    )

    hmode = getattr(args, "hand_mode", "3d_photometric")
    if hmode == "3d_photometric" and hand_zone is not None and (hand_zone > 0).sum() > 30:
        hand_only = (hand_zone > 0).astype(np.uint8) * 255
        hand_only[masks["product"] > 0] = 0
        hand_harm = match_lab_boundary(orig_rgb, rich_rgb, hand_only, strength=0.92)
        a_hand = cv2.GaussianBlur(hand_only.astype(np.float32) / 255.0, (29, 29), 8.5)
        a_hand = np.where(masks["person"] > 0, a_hand * 0.58, 0.0)[:, :, None]
        return np.clip(hand_harm.astype(np.float32) * a_hand + rich_rgb.astype(np.float32) * (1.0 - a_hand), 0, 255).astype(np.uint8)
    return rich_rgb


# ---------------------------------------------------------------------------
# 3. 4-Panel Comparison Strip Builder & Main Loop
# ---------------------------------------------------------------------------
def build_compare_strip(orig_rgb, canny_u8, masks, comp_rgb, label_text):
    """Build 4-panel visual audit strip: [Base | Canny Control | 3-Zone Mask | Final Output]."""
    H, W = orig_rgb.shape[:2]
    tw, th = 480, int(round(480 * H / float(W)))

    overlay = orig_rgb.astype(np.float32) * 0.55
    prod = masks["product"] > 0
    pers = masks["person"] > 0
    cb = masks["contact_band"] > 0
    overlay[prod] = overlay[prod] * 0.45 + np.array([35, 225, 95], dtype=np.float32) * 0.55
    overlay[pers] = overlay[pers] * 0.45 + np.array([255, 85, 60], dtype=np.float32) * 0.55
    overlay[cb] = overlay[cb] * 0.35 + np.array([255, 220, 40], dtype=np.float32) * 0.65  # Yellow = Contact Band
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    canny_rgb = np.stack([canny_u8, canny_u8, canny_u8], axis=-1)

    panels = [
        (orig_rgb, f"1. 3D Cycles Base ({label_text})"),
        (canny_rgb, "2. Auto Canny Edge ControlNet"),
        (overlay, "3. 3-Zone Mask (Green=Lock, Yellow=Contact, Red=Hand)"),
        (comp_rgb, "4. Phase 3 Sim2Real Output"),
    ]
    strip = Image.new("RGB", (tw * 4, th), (18, 18, 20))
    draw = ImageDraw.Draw(strip)
    for k, (arr, title) in enumerate(panels):
        x = k * tw
        strip.paste(Image.fromarray(arr).resize((tw, th), Image.LANCZOS), (x, 0))
        draw.rectangle([x, 0, x + 405, 22], fill=(14, 14, 18))
        draw.text((x + 6, 4), title, fill=(245, 245, 245))
    return strip


def main():
    args = parse_args()
    ds = args.dataset_dir
    samples_json = os.path.join(ds, "samples.json")
    if not os.path.exists(samples_json):
        raise FileNotFoundError(f"samples.json not found in {ds}. Run 05_postprocess.py first.")

    data = json.load(open(samples_json, encoding="utf-8"))
    samples = data["samples"]

    if args.ids:
        want = set(int(x.strip()) for x in args.ids.split(",") if x.strip())
        samples = [s for s in samples if s["sample_id"] in want]
    if args.limit > 0:
        samples = samples[: args.limit]

    out_dir = os.path.join(ds, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)
    if args.save_masks:
        os.makedirs(os.path.join(ds, "_ai_masks"), exist_ok=True)
    if args.compare:
        os.makedirs(os.path.join(ds, "ai_compare"), exist_ok=True)

    report = []
    t_all = time.time()

    for idx_i, s in enumerate(samples):
        sid = s["sample_id"]
        t0 = time.time()
        rgb_path = os.path.join(ds, s["rgb"])
        mask_path = os.path.join(ds, s["mask_instance"])
        depth_rel = s.get("depth")
        depth_path = os.path.join(ds, depth_rel) if depth_rel else None

        orig_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        inst_ids = np.asarray(Image.open(mask_path))
        depth_u16 = None
        depth_u8 = None
        if depth_path and os.path.exists(depth_path):
            d_raw = cv2.imdecode(np.fromfile(depth_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if d_raw is not None:
                depth_u16 = d_raw
                depth_u8 = (d_raw >> 8).astype(np.uint8) if d_raw.dtype == np.uint16 else d_raw

        canny_u8 = extract_canny_edges(orig_rgb)
        person_mask_raw = (inst_ids == 100).astype(np.uint8) * 255
        clothes_mask, hair_mask, clothes_hair_mask, skin_shoe_mask = load_or_estimate_clothes_hair_masks(
            ds, sid, orig_rgb, inst_ids, person_mask_raw
        )
        masks = build_three_zone_masks(
            inst_ids, scope=args.scope, dilate_px=args.mask_dilate_px,
            contact_band_px=args.contact_band_px, person_id=100,
            clothes_mask=clothes_mask, hair_mask=hair_mask,
            clothes_hair_mask=clothes_hair_mask, skin_shoe_mask=skin_shoe_mask,
        )
        held_pid = s["selected"]["palette_id"] if s.get("selected") else None
        hand_zone, hand_protect_p2, torso_zone = build_person_subzones(orig_rgb, inst_ids, masks["person"], depth_u8, held_pid=held_pid)
        store_bg_mask = load_or_estimate_store_bg_mask(ds, sid, inst_ids, depth_u8, masks)
        if args.save_masks:
            Image.fromarray(masks["edit"], mode="L").save(os.path.join(ds, "_ai_masks", f"edit_{sid:04d}.png"))
            Image.fromarray(masks["protect"], mode="L").save(os.path.join(ds, "_ai_masks", f"protect_{sid:04d}.png"))
            Image.fromarray(masks["contact_band"], mode="L").save(os.path.join(ds, "_ai_masks", f"contact_{sid:04d}.png"))
            Image.fromarray(canny_u8, mode="L").save(os.path.join(ds, "_ai_masks", f"canny_{sid:04d}.png"))
            Image.fromarray(store_bg_mask, mode="L").save(os.path.join(ds, "_ai_masks", f"store_bg_{sid:04d}.png"))
            Image.fromarray(hand_zone, mode="L").save(os.path.join(ds, "_ai_masks", f"hand_{sid:04d}.png"))
            Image.fromarray(hand_protect_p2, mode="L").save(os.path.join(ds, "_ai_masks", f"hand_protect_{sid:04d}.png"))

        if args.backend == "local_photofx":
            ai_raw = refine_local_photofx(orig_rgb, depth_u16, masks, seed=s["seed"])
        elif args.backend == "external_dir":
            ai_raw = refine_external_dir(sid, args.external_dir)
        elif args.backend == "a1111":
            ai_raw = refine_a1111(orig_rgb, depth_u8, canny_u8, masks["edit"], args, seed=s["seed"])
        elif args.backend == "diffusers":
            ai_raw = refine_diffusers(
                orig_rgb, depth_u8, canny_u8, masks, args, seed=s["seed"],
                store_bg_mask=store_bg_mask, hand_zone=hand_zone, hand_protect_p2=hand_protect_p2, torso_zone=torso_zone,
            )
        elif args.backend == "flux":
            ai_raw = refine_flux(
                orig_rgb, depth_u8, masks, args, seed=s["seed"],
                store_bg_mask=store_bg_mask, hand_zone=hand_zone,
            )
        elif args.backend == "comfyui":
            ai_raw = refine_comfyui(orig_rgb, depth_u8, canny_u8, masks["edit"], args, seed=s["seed"], sample_id=sid)
        else:
            raise ValueError(args.backend)

        comp_rgb, metrics = composite_three_zone(
            orig_rgb, ai_raw, masks,
            feather_px=args.feather_px,
            color_match=args.color_match,
            contact_ai_weight=args.contact_ai_weight,
            scope=args.scope,
        )
        if args.cctv_finish:
            comp_rgb = apply_cctv_codec_finish(comp_rgb, seed=s["seed"] + 4242)
        if args.osd:
            comp_rgb = apply_cctv_osd_watermark(comp_rgb, seed=s["seed"] + 9191)

        out_path = os.path.join(out_dir, f"rgb_{sid:04d}.png")
        Image.fromarray(comp_rgb, mode="RGB").save(out_path)

        if args.compare:
            strip = build_compare_strip(orig_rgb, canny_u8, masks, comp_rgb, f"id={sid:04d}")
            strip.save(os.path.join(ds, "ai_compare", f"compare_{sid:04d}.png"))

        rec = {"sample_id": sid, "backend": args.backend, "scope": args.scope, "out": f"{args.out_subdir}/rgb_{sid:04d}.png", **metrics}
        report.append(rec)
        print(
            f"[{idx_i+1}/{len(samples)}] id={sid:04d} ({args.backend}/{args.scope}) "
            f"prod_lock_px={metrics['product_inner_px']} contact_px={metrics['contact_band_px']} "
            f"exact_err={metrics['lock_exact_err_vs_harm']:.4f} ({time.time()-t0:.2f}s)"
        )

    rep_path = args.report_out if args.report_out else os.path.join(out_dir, "refine_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": args.backend, "scope": args.scope, "dual_controlnet": not args.no_canny,
                "feather_px": args.feather_px, "contact_band_px": args.contact_band_px,
                "cctv_finish": args.cctv_finish, "samples": report,
            },
            f, ensure_ascii=False, indent=2,
        )
    print(f"PHASE 3 REFINE DONE ({len(report)} samples in {time.time()-t_all:.1f}s) -> {out_dir}")


if __name__ == "__main__":
    main()
