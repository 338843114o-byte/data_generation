"""Mask-Protected AI Sim2Real Refiner for MPFB2 v5 Vending Synthetic Datasets (Step 2B).

Refines 3D-rendered customer hand/arm/clothing/background into photorealistic surveillance
footage while STRICTLY LOCKING all 3D product pixels (palette_id in 1..99) so packaging text,
logos, colors, and YOLO/COCO ground-truth masks & bounding boxes remain 100% intact.

Supported Backends (--backend):
  1. comfyui       : Local or SSH-tunneled ComfyUI GPU server (SDXL + ControlNet Depth + Mask)
                     using configs/comfyui_sim2real_depth_inpaint.json
  2. a1111         : Automatic1111 / Forge WebUI API (/sdapi/v1/img2img + ControlNet Depth)
  3. diffusers     : Direct PyTorch HuggingFace Diffusers on any CUDA GPU server (e.g. A800/4090)
                     using SDXL + ControlNet Depth + Masked Inpaint (no ComfyUI/WebUI needed!)
  4. external_dir  : Apply strict product-pixel lock + feathered boundary harmonization onto
                     externally AI-refined images (e.g. cloud API / Flux / remote GPU)
  5. local_photofx : Zero-GPU offline photometric Sim2Real baseline (skin warmth, micro-texture,
                     lens vignette, contact-edge AO, CMOS ISP) for instant local pipeline testing

Usage (PowerShell):
  # A. With ComfyUI on GPU server (e.g. via ssh -L 8188:127.0.0.1:8188 gpu_host):
  python 07_ai_refine.py <dataset_dir> --backend comfyui --server http://127.0.0.1:8188 --denoise 0.38

  # B. With A1111 / Forge WebUI:
  python 07_ai_refine.py <dataset_dir> --backend a1111 --server http://127.0.0.1:7860 --denoise 0.38

  # C. Apply strict product-pixel lock to externally AI-refined images:
  python 07_ai_refine.py <dataset_dir> --backend external_dir --external-dir <ai_raw_dir> --compare

  # D. Offline photometric test (no GPU server required):
  python 07_ai_refine.py <dataset_dir> --backend local_photofx --compare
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
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_COMFY_WF = os.path.join(ROOT_DIR, "configs", "comfyui_sim2real_depth_inpaint.json")

DEFAULT_PROMPT = (
    "realistic top-down surveillance camera photograph inside an unmanned convenience store "
    "vending fridge, natural East Asian customer hand and arm with realistic skin pores, subtle "
    "knuckle creases, natural fingernails, realistic fabric weave on sleeve, authentic retail "
    "floor reflections, soft LED cabinet illumination, candid CCTV color grading, sharp focus"
)
DEFAULT_NEG_PROMPT = (
    "3d render, cgi, plastic skin, doll hand, smooth wax skin, extra fingers, deformed hand, "
    "cartoon, anime, blurry, overexposed, watermark, text distortion"
)


def parse_args():
    ap = argparse.ArgumentParser(description="Mask-Protected AI Sim2Real Refiner (Step 2B)")
    ap.add_argument("dataset_dir", help="Dataset directory produced by 04_generate_dataset + 05_postprocess")
    ap.add_argument(
        "--backend",
        default="comfyui",
        choices=["comfyui", "a1111", "diffusers", "external_dir", "local_photofx"],
        help="Refinement backend",
    )
    ap.add_argument(
        "--sdxl-model",
        default="RunDiffusion/Juggernaut-XL-v9",
        help="HuggingFace model ID or local path for --backend diffusers",
    )
    ap.add_argument(
        "--controlnet-model",
        default="diffusers/controlnet-depth-sdxl-1.0",
        help="HuggingFace ControlNet Depth model ID for --backend diffusers",
    )
    ap.add_argument(
        "--scope",
        default="person_and_bg",
        choices=["person_only", "person_and_bg"],
        help="Editable region: person_only (hand/arm/clothes only) or person_and_bg (person + floor/bg; products always locked!)",
    )
    ap.add_argument("--server", default="http://127.0.0.1:8188", help="ComfyUI or A1111 server URL")
    ap.add_argument("--workflow", default=DEFAULT_COMFY_WF, help="ComfyUI API workflow JSON path")
    ap.add_argument("--external-dir", default="", help="Folder containing externally AI-refined rgb_XXXX.png files")
    ap.add_argument("--out-subdir", default="images_ai", help="Subdirectory under dataset_dir for refined outputs")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="Positive Sim2Real prompt")
    ap.add_argument("--neg-prompt", default=DEFAULT_NEG_PROMPT, help="Negative prompt")
    ap.add_argument("--denoise", type=float, default=0.38, help="AI denoise strength (recommended 0.32-0.45)")
    ap.add_argument("--depth-strength", type=float, default=0.80, help="ControlNet Depth conditioning strength")
    ap.add_argument("--steps", type=int, default=24, help="Diffusion sampling steps")
    ap.add_argument("--cfg", type=float, default=5.5, help="Classifier-free guidance scale")
    ap.add_argument("--feather-px", type=float, default=2.0, help="Gaussian feather radius (px) at product-lock rim")
    ap.add_argument("--mask-dilate-px", type=int, default=3, help="Expand editable person mask slightly outward (never into products)")
    ap.add_argument("--color-match", type=float, default=0.35, help="LAB boundary tone matching factor (0=off, 0.35=subtle)")
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of samples to process (0=all)")
    ap.add_argument("--ids", default="", help="Optional comma-separated sample IDs (e.g. 0,1,4)")
    ap.add_argument("--save-masks", action="store_true", help="Save binary edit/protect masks into _ai_masks/")
    ap.add_argument("--compare", action="store_true", help="Save side-by-side Before/Mask/After strips into ai_compare/")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# 1. Semantic Mask Construction & Strict Product-Pixel Lock Compositing
# ---------------------------------------------------------------------------
def build_masks(instance_ids, scope="person_and_bg", dilate_px=3, person_id=100):
    """Build exact binary uint8 masks (0 or 255):
      - product_mask : ALL shelf + held products (1 <= id < person_id) — ALWAYS 100% LOCKED
      - person_mask  : Customer hand, arm, clothes, hair (id == person_id)
      - edit_mask    : Editable region passed to AI inpainting (strictly disjoint from product_mask!)
      - protect_mask : Pixels restored verbatim from 3D render after AI refinement
    """
    product_mask = ((instance_ids >= 1) & (instance_ids < person_id)).astype(np.uint8) * 255
    person_mask = (instance_ids == person_id).astype(np.uint8) * 255

    if scope == "person_only":
        edit = person_mask.copy()
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            edit = cv2.dilate(edit, k, iterations=1)
        # Strictly subtract all product pixels so product silhouettes & text are never touched
        edit[product_mask > 0] = 0
        protect = 255 - edit
    else:
        # person_and_bg: edit everything except locked products (1..99)
        protect = product_mask.copy()
        edit = 255 - protect

    return {
        "product": product_mask,
        "person": person_mask,
        "edit": edit,
        "protect": protect,
    }


def match_lab_boundary(src_rgb, ref_rgb, protect_mask, strength=0.35):
    """Subtly harmonize exposure/warmth of locked product pixels toward the AI-refined surround
    (only along luminance/tint statistics, never blurring text or geometry)."""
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
        s_ring = src_lab[:, :, ch][ring > 0]
        r_ring = ref_lab[:, :, ch][ring > 0]
        delta_mean = float(np.mean(r_ring) - np.mean(s_ring))
        # Clamp shift so product colors stay true to real packaging
        max_shift = 14.0 if ch == 0 else 6.0
        delta_mean = max(-max_shift, min(max_shift, delta_mean))
        out_lab[:, :, ch] = np.clip(src_lab[:, :, ch] + strength * delta_mean, 0.0, 255.0)

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def composite_product_lock(orig_rgb, ai_rgb, masks, feather_px=2.0, color_match=0.35):
    """Strict Product-Pixel Lock composite:
      - Keeps 100% crisp 3D product interior pixels (zero hallucinated text!)
      - Feathers only a thin 1.5-2.0px rim around product boundary for natural anti-aliased integration
      - Computes quantitative product-fidelity metrics (PSNR / mean abs diff inside product interior)
    """
    H, W = orig_rgb.shape[:2]
    if ai_rgb.shape[:2] != (H, W):
        ai_rgb = cv2.resize(ai_rgb, (W, H), interpolation=cv2.INTER_LANCZOS4)

    protect_u8 = masks["protect"]
    prod_u8 = masks["product"]

    # Softly harmonize locked region lighting to match AI surround (keeps text 100% sharp)
    orig_harm = match_lab_boundary(orig_rgb, ai_rgb, protect_u8, strength=color_match)

    # Erode protect mask by 1px before feathering so alpha stays 1.0 across product interior
    alpha = (protect_u8.astype(np.float32) / 255.0)
    if feather_px > 0.1:
        k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        core = cv2.erode(protect_u8, k_erode, iterations=1).astype(np.float32) / 255.0
        ksize = max(3, int(round(feather_px * 3)) | 1)
        blurred = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=feather_px, sigmaY=feather_px)
        # Preserve core=1.0 strictly inside products, feather only the 1-2px outer transition
        alpha = np.maximum(core, blurred)
        # Outside a 3px band of protect_u8, force pure AI pixels
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        outer_lim = cv2.dilate(protect_u8, k_out, iterations=1) > 0
        alpha = np.where(outer_lim, alpha, 0.0)

    alpha3 = alpha[:, :, None]
    comp = np.clip(orig_harm.astype(np.float32) * alpha3 + ai_rgb.astype(np.float32) * (1.0 - alpha3), 0, 255).astype(np.uint8)

    # Audit product interior fidelity vs raw 3D render
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    prod_inner = cv2.erode(prod_u8, k_in, iterations=1) > 0
    if prod_inner.sum() > 0:
        diff_orig = np.abs(comp[prod_inner].astype(np.float32) - orig_rgb[prod_inner].astype(np.float32))
        diff_harm = np.abs(comp[prod_inner].astype(np.float32) - orig_harm[prod_inner].astype(np.float32))
        metrics = {
            "product_inner_px": int(prod_inner.sum()),
            "lock_exact_err_vs_harm": round(float(diff_harm.mean()), 4),
            "tone_shift_vs_raw_l1": round(float(diff_orig.mean()), 2),
        }
    else:
        metrics = {"product_inner_px": 0, "lock_exact_err_vs_harm": 0.0, "tone_shift_vs_raw_l1": 0.0}

    return comp, metrics


# ---------------------------------------------------------------------------
# 2. Refinement Backends
# ---------------------------------------------------------------------------
def _png_bytes(arr_rgb_or_l):
    buf = io.BytesIO()
    Image.fromarray(arr_rgb_or_l).save(buf, format="PNG")
    return buf.getvalue()


def refine_local_photofx(orig_rgb, depth_u16, masks, seed=0):
    """Zero-GPU offline photometric Sim2Real baseline:
      - Enhances person skin micro-texture, warm subsurface cast, subtle sleeve fabric contrast
      - Adds natural surveillance camera optical bloom/vignette & subtle CMOS grain
      - Demonstrates and verifies the exact Mask-Protected Product-Pixel Lock pipeline locally
    """
    rng = np.random.default_rng(seed)
    out = orig_rgb.astype(np.float32)
    H, W = out.shape[:2]

    # 1. Subtle micro-texture & warm filmic contrast on editable region
    edit_f = cv2.GaussianBlur(masks["edit"].astype(np.float32) / 255.0, (9, 9), 2.5)[:, :, None]
    person_f = cv2.GaussianBlur(masks["person"].astype(np.float32) / 255.0, (7, 7), 2.0)[:, :, None]

    # Local detail contrast (CLAHE on L channel for realistic skin/fabric micro-contrast)
    lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(12, 12))
    lab_enh = lab.copy()
    lab_enh[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb_enh = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2RGB).astype(np.float32)
    out = out * (1.0 - 0.35 * edit_f) + rgb_enh * (0.35 * edit_f)

    # Subtle realistic warm subsurface tint + fine skin-pore high-frequency grain on person
    warm_gain = np.array([1.03, 1.005, 0.965], dtype=np.float32)[None, None, :]
    pore_noise = rng.normal(0.0, 2.2, (H, W, 1)).astype(np.float32)
    out = out * (1.0 - person_f) + np.clip(out * warm_gain + pore_noise, 0, 255) * person_f

    # Subtle wide-angle CCTV lens vignette + soft highlight bloom
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W * 0.5) / (W * 0.62)) ** 2 + ((yy - H * 0.5) / (H * 0.62)) ** 2
    vig = np.clip(1.0 - 0.14 * r2, 0.80, 1.0)[:, :, None]
    out = out * (1.0 - edit_f * (1.0 - vig))

    # Mild CCTV sensor noise
    out = np.clip(out + rng.normal(0.0, 1.8, out.shape).astype(np.float32), 0, 255).astype(np.uint8)
    return out


def refine_external_dir(sample_id, external_dir):
    """Load externally AI-refined image matching sample_id (rgb_XXXX.png / XXXX.png)."""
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


def refine_a1111(orig_rgb, depth_u8, edit_mask, args, seed):
    """Call Automatic1111 / Forge WebUI /sdapi/v1/img2img with Mask + ControlNet Depth."""
    b64_img = base64.b64encode(_png_bytes(orig_rgb)).decode("ascii")
    b64_mask = base64.b64encode(_png_bytes(edit_mask)).decode("ascii")
    H, W = orig_rgb.shape[:2]
    payload = {
        "init_images": [b64_img],
        "mask": b64_mask,
        "mask_blur": 4,
        "inpainting_fill": 1,  # original
        "inpaint_full_res": False,
        "prompt": args.prompt,
        "negative_prompt": args.neg_prompt,
        "denoising_strength": args.denoise,
        "steps": args.steps,
        "cfg_scale": args.cfg,
        "seed": seed,
        "width": W,
        "height": H,
    }
    if depth_u8 is not None:
        b64_depth = base64.b64encode(_png_bytes(depth_u8)).decode("ascii")
        payload["alwayson_scripts"] = {
            "controlnet": {
                "args": [
                    {
                        "enabled": True,
                        "module": "none",
                        "model": "diffusers_xl_depth_mid",
                        "weight": args.depth_strength,
                        "image": b64_depth,
                        "control_mode": "Balanced",
                    }
                ]
            }
        }
    url = args.server.rstrip("/") + "/sdapi/v1/img2img"
    req = urllib.request.Request(
        url,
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


def refine_comfyui(orig_rgb, depth_u8, edit_mask, args, seed, sample_id):
    """Queue SDXL + ControlNet Depth + Masked Inpaint workflow on ComfyUI server."""
    wf = json.load(open(args.workflow, encoding="utf-8"))
    rgb_name = _comfy_upload_png(args.server, f"sim_rgb_{sample_id:04d}.png", _png_bytes(orig_rgb))
    mask_name = _comfy_upload_png(args.server, f"sim_mask_{sample_id:04d}.png", _png_bytes(edit_mask))
    depth_name = _comfy_upload_png(
        args.server,
        f"sim_depth_{sample_id:04d}.png",
        _png_bytes(depth_u8 if depth_u8 is not None else np.zeros(orig_rgb.shape[:2], dtype=np.uint8)),
    )

    # Patch standard workflow template node inputs by _meta.title or node id
    for nid, node in wf.items():
        title = node.get("_meta", {}).get("title", "")
        inputs = node.get("inputs", {})
        if title == "Input_RGB":
            inputs["image"] = rgb_name
        elif title == "Input_Depth":
            inputs["image"] = depth_name
        elif title == "Input_EditMask":
            inputs["image"] = mask_name
        elif title == "Positive_Prompt":
            inputs["text"] = args.prompt
        elif title == "Negative_Prompt":
            inputs["text"] = args.neg_prompt
        elif title == "ControlNet_Depth_Apply":
            inputs["strength"] = args.depth_strength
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

    # Poll /history/{prompt_id}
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


def refine_diffusers(orig_rgb, depth_u8, edit_mask, args, seed):
    """Run SDXL + ControlNet Depth + Masked Inpaint directly via PyTorch Diffusers (for A800/4090 GPU servers)."""
    global _DIFFUSERS_PIPE
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetInpaintPipeline, DPMSolverMultistepScheduler

    if _DIFFUSERS_PIPE is None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        cn = ControlNetModel.from_pretrained(args.controlnet_model, torch_dtype=dtype)
        pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
            args.sdxl_model,
            controlnet=cn,
            torch_dtype=dtype,
            use_safetensors=True,
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        if torch.cuda.is_available():
            pipe.to("cuda")
        _DIFFUSERS_PIPE = pipe

    H, W = orig_rgb.shape[:2]
    # SDXL prefers multiples of 8; keep 16:9 native aspect around 1024-1280px
    w_sd = (min(W, 1280) // 8) * 8
    h_sd = (int(round(w_sd * H / float(W))) // 8) * 8

    im_pil = Image.fromarray(orig_rgb).resize((w_sd, h_sd), Image.LANCZOS)
    mask_pil = Image.fromarray(edit_mask, mode="L").resize((w_sd, h_sd), Image.NEAREST)
    d_arr = depth_u8 if depth_u8 is not None else np.zeros((H, W), dtype=np.uint8)
    depth_pil = Image.fromarray(np.stack([d_arr, d_arr, d_arr], axis=-1)).resize((w_sd, h_sd), Image.LANCZOS)

    gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(int(seed))
    out_pil = _DIFFUSERS_PIPE(
        prompt=args.prompt,
        negative_prompt=args.neg_prompt,
        image=im_pil,
        mask_image=mask_pil,
        control_image=depth_pil,
        strength=float(args.denoise),
        controlnet_conditioning_scale=float(args.depth_strength),
        num_inference_steps=int(args.steps),
        guidance_scale=float(args.cfg),
        generator=gen,
    ).images[0]
    return np.asarray(out_pil.resize((W, H), Image.LANCZOS).convert("RGB"))


# ---------------------------------------------------------------------------
# 3. Comparison Strip Builder & Main Loop
# ---------------------------------------------------------------------------
def build_compare_strip(orig_rgb, masks, comp_rgb, label_text):
    """Build 3-panel visual audit strip: [3D Base | Protection Mask Overlay | Mask-Protected Sim2Real]."""
    H, W = orig_rgb.shape[:2]
    tw, th = 640, int(round(640 * H / float(W)))

    # Visualize mask overlay: Red = Editable (person/bg), Green = 100% Locked Products
    overlay = orig_rgb.astype(np.float32) * 0.55
    prod = masks["product"] > 0
    pers = masks["person"] > 0
    overlay[prod] = overlay[prod] * 0.5 + np.array([30, 220, 90], dtype=np.float32) * 0.5
    overlay[pers] = overlay[pers] * 0.5 + np.array([255, 85, 60], dtype=np.float32) * 0.5
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    p1 = Image.fromarray(orig_rgb).resize((tw, th), Image.LANCZOS)
    p2 = Image.fromarray(overlay).resize((tw, th), Image.LANCZOS)
    p3 = Image.fromarray(comp_rgb).resize((tw, th), Image.LANCZOS)

    strip = Image.new("RGB", (tw * 3, th), (18, 18, 20))
    strip.paste(p1, (0, 0))
    strip.paste(p2, (tw, 0))
    strip.paste(p3, (tw * 2, 0))
    draw = ImageDraw.Draw(strip)
    titles = [
        f"1. 3D Base ({label_text})",
        "2. Mask Lock (Green=Locked Products, Red=Person)",
        "3. Mask-Protected Sim2Real Output",
    ]
    for k, title in enumerate(titles):
        x = k * tw
        draw.rectangle([x, 0, x + 360, 24], fill=(15, 15, 18))
        draw.text((x + 8, 5), title, fill=(245, 245, 245))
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

        masks = build_masks(inst_ids, scope=args.scope, dilate_px=args.mask_dilate_px, person_id=100)
        if args.save_masks:
            Image.fromarray(masks["edit"], mode="L").save(os.path.join(ds, "_ai_masks", f"edit_{sid:04d}.png"))
            Image.fromarray(masks["protect"], mode="L").save(os.path.join(ds, "_ai_masks", f"protect_{sid:04d}.png"))

        if args.backend == "local_photofx":
            ai_raw = refine_local_photofx(orig_rgb, depth_u16, masks, seed=s["seed"])
        elif args.backend == "external_dir":
            ai_raw = refine_external_dir(sid, args.external_dir)
        elif args.backend == "a1111":
            ai_raw = refine_a1111(orig_rgb, depth_u8, masks["edit"], args, seed=s["seed"])
        elif args.backend == "diffusers":
            ai_raw = refine_diffusers(orig_rgb, depth_u8, masks["edit"], args, seed=s["seed"])
        elif args.backend == "comfyui":
            ai_raw = refine_comfyui(orig_rgb, depth_u8, masks["edit"], args, seed=s["seed"], sample_id=sid)
        else:
            raise ValueError(args.backend)

        comp_rgb, metrics = composite_product_lock(
            orig_rgb, ai_raw, masks, feather_px=args.feather_px, color_match=args.color_match
        )
        out_path = os.path.join(out_dir, f"rgb_{sid:04d}.png")
        Image.fromarray(comp_rgb, mode="RGB").save(out_path)

        if args.compare:
            sku_lbl = "EMPTY" if s.get("is_empty_hand") else s["selected"]["sku"]
            strip = build_compare_strip(orig_rgb, masks, comp_rgb, f"id={sid:04d} {sku_lbl}")
            strip.save(os.path.join(ds, "ai_compare", f"compare_{sid:04d}.png"))

        rec = {"sample_id": sid, "backend": args.backend, "scope": args.scope, "out": f"{args.out_subdir}/rgb_{sid:04d}.png", **metrics}
        report.append(rec)
        print(
            f"[{idx_i+1}/{len(samples)}] id={sid:04d} ({args.backend}/{args.scope}) "
            f"prod_lock_px={metrics['product_inner_px']} exact_err={metrics['lock_exact_err_vs_harm']:.4f} "
            f"tone_shift={metrics['tone_shift_vs_raw_l1']:.2f} ({time.time()-t0:.2f}s)"
        )

    rep_path = os.path.join(out_dir, "refine_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(
            {"backend": args.backend, "scope": args.scope, "feather_px": args.feather_px, "color_match": args.color_match, "samples": report},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"STEP 2B REFINE DONE ({len(report)} samples in {time.time()-t_all:.1f}s) -> {out_dir}")


if __name__ == "__main__":
    main()
