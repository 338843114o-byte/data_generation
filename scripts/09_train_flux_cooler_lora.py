"""Train a Real-Cooler FLUX.1-dev QLoRA on real unmanned-vending CCTV images (24GB RTX 4090 safe).

Features:
  - Smart clip-balanced dataset assembly across train_split15 + train_split1 + pose (MD5 dedup + per-clip cap)
  - Optional offline Qwen2.5-VL-7B-Instruct per-clip auto-captioning (1 sentence: outfit, floor, lighting, orientation)
  - 2-Phase Memory-Safe Training (~12-14 GB peak VRAM on RTX 4090):
      Phase A: Pre-encode all 16-ch FLUX latents (1024x576) + T5-XXL/CLIP prompt embeddings to CPU RAM, then free VAE & text encoders!
      Phase B: Train rank-16 bf16 QLoRA on diffusers/FLUX.1-dev-bnb-4bit with Rectified Flow Matching + logit-normal timesteps + AdamW8bit!
  - Saves standard diffusers FLUX LoRA (`pytorch_lora_weights.safetensors`) directly loadable by 07_ai_refine.py --backend flux.
"""
import os
import sys
import gc
import json
import math
import time
import glob
import random
import hashlib
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_OUT = os.path.join(ROOT_DIR, "models", "real_cooler_flux_lora")

DEFAULT_REAL_DIRS = [
    os.path.join(ROOT_DIR, "3000sku_seg", "train_split15", "images"),
    os.path.join(ROOT_DIR, "train_split1", "images"),
    os.path.join(ROOT_DIR, "pose"),
]


def parse_args():
    ap = argparse.ArgumentParser(description="Train Real-Cooler FLUX.1-dev QLoRA on real vending CCTV footage")
    ap.add_argument("--real-dirs", nargs="+", default=DEFAULT_REAL_DIRS, help="Directories of real CCTV images")
    ap.add_argument("--max-per-clip", type=int, default=2, help="Max frames per video clip to avoid burst overfitting")
    ap.add_argument("--max-images", type=int, default=960, help="Optional cap on total training images (0=all)")
    ap.add_argument("--base-model", default="diffusers/FLUX.1-dev-bnb-4bit", help="Base FLUX.1-dev diffusers repo/path")
    ap.add_argument("--out-dir", default=DEFAULT_OUT, help="Output directory for FLUX LoRA weights")
    ap.add_argument("--width", type=int, default=1024, help="Training width (multiple of 16)")
    ap.add_argument("--height", type=int, default=576, help="Training height (multiple of 16)")
    ap.add_argument("--steps", type=int, default=800, help="Total optimizer steps")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (eff batch = grad_accum)")
    ap.add_argument("--lr", type=float, default=1.5e-4, help="AdamW8bit learning rate")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (default 16)")
    ap.add_argument("--alpha", type=int, default=16, help="LoRA alpha (default 16)")
    ap.add_argument("--guidance-val", type=float, default=1.0, help="Embedded guidance value during FLUX-dev training")
    ap.add_argument("--trigger", default="real_cooler_cctv", help="Trigger token")
    ap.add_argument("--vlm-caption", action="store_true", help="Auto-caption each unique clip using local Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Local VLM repo for auto-captioning")
    ap.add_argument("--caption-only", action="store_true", help="Only build captions.json and exit")
    ap.add_argument("--seed", type=int, default=20261227)
    return ap.parse_args()


def collect_balanced_images(dirs, max_per_clip=2, max_images=960, seed=42):
    """Collect deduplicated real CCTV images, capped at max_per_clip frames per clip for scene diversity."""
    rng = random.Random(seed)
    seen_md5 = set()
    by_clip = defaultdict(list)

    for d in dirs:
        if not os.path.isdir(d):
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for p in sorted(glob.glob(os.path.join(d, ext))):
                if "_delete_" in p:
                    continue
                with open(p, "rb") as f:
                    h = hashlib.md5(f.read()).hexdigest()
                if h in seen_md5:
                    continue
                seen_md5.add(h)
                bn = os.path.basename(p)
                parts = bn.split("__")
                clip_id = parts[1] if len(parts) >= 2 else bn
                by_clip[clip_id].append(p)

    selected = []
    clip_keys = sorted(by_clip.keys())
    for cid in clip_keys:
        frames = sorted(by_clip[cid])
        if len(frames) <= max_per_clip:
            chosen = frames
        else:
            # Evenly spread across the clip for maximum pose variety
            idxs = np.linspace(0, len(frames) - 1, max_per_clip).round().astype(int)
            chosen = [frames[i] for i in sorted(set(idxs))]
        for p in chosen:
            selected.append((p, cid))

    rng.shuffle(selected)
    if max_images > 0 and len(selected) > max_images:
        selected = selected[:max_images]
    print(f"[Dataset] Collected {len(selected)} balanced images across {len(clip_keys)} unique clips (cap={max_per_clip}/clip).")
    return selected


def heuristic_caption(img_path, trigger="real_cooler_cctv"):
    """Fast zero-VRAM photometric caption describing orientation, lighting contrast & color tone."""
    im = Image.open(img_path).convert("RGB").resize((160, 90), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    top_luma = float(arr[:35].mean())
    bot_luma = float(arr[55:].mean())
    mean_luma = float(arr.mean())
    orient = "white fridge shelves at top and customer below" if top_luma >= bot_luma else "white fridge shelves at bottom and customer above"
    light = "dim low-light store exterior" if mean_luma < 90 else ("brightly lit store" if mean_luma > 135 else "moderate ambient store lighting")
    return (
        f"{trigger}, candid top-down security CCTV photo inside an unmanned vending fridge, "
        f"{orient}, East Asian customer in casual everyday clothes reaching with one hand, "
        f"cool white LED fridge glare, {light}, realistic camera grain"
    )


def build_vlm_captions(selected, out_json, vlm_model="Qwen/Qwen2.5-VL-7B-Instruct", trigger="real_cooler_cctv"):
    """Auto-caption one representative frame per unique clip with local Qwen2.5-VL-7B-Instruct (~2-3 min on 4090)."""
    existing = {}
    if os.path.exists(out_json):
        try:
            existing = json.load(open(out_json, encoding="utf-8"))
        except Exception:
            existing = {}

    # Group by clip_id so we only run VLM once per unique clip (~480 clips instead of 1000+ frames!)
    clip_rep = {}
    for p, cid in selected:
        if cid not in clip_rep:
            clip_rep[cid] = p

    todo_cids = [cid for cid in clip_rep if cid not in existing]
    print(f"[VLM Caption] {len(clip_rep)} unique clips ({len(existing)} cached, {len(todo_cids)} to caption).")
    if not todo_cids:
        return {p: existing[cid] for p, cid in selected}

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(vlm_model, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        vlm_model, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model.eval()
    prompt_txt = (
        "Describe this top-down vending fridge security CCTV photo in ONE concise English sentence (25-40 words). "
        "State: (1) whether the white fridge shelves are at the top or bottom, (2) the customer's clothing color/style and hair, "
        "(3) the store floor type/color and any background objects, and (4) lighting brightness. Do NOT mention brand names or text."
    )

    with torch.inference_mode():
        for idx, cid in enumerate(todo_cids):
            img_p = clip_rep[cid]
            im = Image.open(img_p).convert("RGB").resize((512, 288), Image.LANCZOS)
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[im], return_tensors="pt").to("cuda")
            gen_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            out_ids = gen_ids[0][inputs.input_ids.shape[1]:]
            desc = processor.decode(out_ids, skip_special_tokens=True).strip().replace("\n", " ")
            existing[cid] = f"{trigger}, {desc}"
            if (idx + 1) % 50 == 0 or (idx + 1) == len(todo_cids):
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump(existing, f, ensure_ascii=False, indent=2)
                print(f"  [VLM {idx+1}/{len(todo_cids)}] ({time.time()-t0:.1f}s) sample: {existing[cid][:115]}...")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return {p: existing[cid] for p, cid in selected}


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    selected = collect_balanced_images(args.real_dirs, max_per_clip=args.max_per_clip, max_images=args.max_images, seed=args.seed)
    assert len(selected) >= 20, f"Too few images found: {len(selected)}"

    cap_json = os.path.join(args.out_dir, "captions.json")
    if args.vlm_caption:
        cap_by_path = build_vlm_captions(selected, cap_json, vlm_model=args.vlm_model, trigger=args.trigger)
    else:
        if os.path.exists(cap_json):
            clip_caps = json.load(open(cap_json, encoding="utf-8"))
            cap_by_path = {p: clip_caps.get(cid, heuristic_caption(p, args.trigger)) for p, cid in selected}
        else:
            cap_by_path = {p: heuristic_caption(p, args.trigger) for p, _cid in selected}

    if args.caption_only:
        print(f"[DONE] Captions saved to {cap_json}")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16

    from diffusers import FluxPipeline, AutoencoderKL, FluxTransformer2DModel
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    import bitsandbytes as bnb

    # ------------------------------------------------------------------
    # PHASE A1: Encode all training images with FLUX 16-ch VAE -> CPU RAM
    # ------------------------------------------------------------------
    t0 = time.time()
    print(f"[Phase A1] Loading FLUX VAE from {args.base_model} & caching {len(selected)} latents ({args.width}x{args.height})...")
    vae = AutoencoderKL.from_pretrained(args.base_model, subfolder="vae", torch_dtype=dtype, local_files_only=True).to(device)
    vae.eval()
    vae_scale = float(vae.config.scaling_factor)
    vae_shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)

    cached_latents = []
    cached_captions = []
    with torch.inference_mode():
        for i, (img_p, _cid) in enumerate(selected):
            im = Image.open(img_p).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
            arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
            x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
            lat = vae.encode(x).latent_dist.sample()
            lat = (lat - vae_shift) * vae_scale
            cached_latents.append(lat.squeeze(0).cpu())
            cached_captions.append(cap_by_path[img_p])
            if (i + 1) % 200 == 0 or (i + 1) == len(selected):
                print(f"  Encoded {i+1}/{len(selected)} latents ({time.time()-t0:.1f}s)")

    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE A2: Encode all unique captions with CLIP + T5-XXL -> CPU RAM
    # ------------------------------------------------------------------
    t1 = time.time()
    unique_caps = sorted(set(cached_captions))
    print(f"[Phase A2] Encoding {len(unique_caps)} unique captions with CLIP + T5-XXL...")
    tok1 = CLIPTokenizer.from_pretrained(args.base_model, subfolder="tokenizer", local_files_only=True)
    te1 = CLIPTextModel.from_pretrained(args.base_model, subfolder="text_encoder", torch_dtype=dtype, local_files_only=True).to(device)
    te1.eval()
    tok2 = T5TokenizerFast.from_pretrained(args.base_model, subfolder="tokenizer_2", local_files_only=True)
    te2 = T5EncoderModel.from_pretrained(args.base_model, subfolder="text_encoder_2", torch_dtype=dtype, local_files_only=True).to(device)
    te2.eval()

    cap_embeds = {}
    with torch.inference_mode():
        bs = 16
        for s_i in range(0, len(unique_caps), bs):
            batch_txt = unique_caps[s_i:s_i + bs]
            in1 = tok1(batch_txt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").to(device)
            pooled = te1(in1.input_ids, output_hidden_states=False).pooler_output.to(dtype=dtype).cpu()

            in2 = tok2(batch_txt, padding="max_length", max_length=128, truncation=True, return_tensors="pt").to(device)
            seq = te2(in2.input_ids, output_hidden_states=False)[0].to(dtype=dtype).cpu()
            for j, txt in enumerate(batch_txt):
                cap_embeds[txt] = (seq[j], pooled[j])

    del te1, te2, tok1, tok2
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Phase A2] Encoded {len(unique_caps)} captions in {time.time()-t1:.1f}s (VRAM freed!).")

    # ------------------------------------------------------------------
    # PHASE B: Train FLUX.1-dev-bnb-4bit QLoRA (Rectified Flow Matching)
    # ------------------------------------------------------------------
    print(f"[Phase B] Loading 4-bit FLUX Transformer from {args.base_model}...")
    transformer = FluxTransformer2DModel.from_pretrained(
        args.base_model, subfolder="transformer", torch_dtype=dtype, local_files_only=True
    )
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        init_lora_weights="gaussian",
        target_modules=[
            "to_q", "to_k", "to_v", "to_out.0",
            "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        ],
    )
    transformer = get_peft_model(transformer, lora_cfg)
    transformer.to(device)
    transformer.train()

    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    print(f"[Phase B] Attached FLUX QLoRA rank={args.rank} alpha={args.alpha}: {n_train/1e6:.2f}M trainable params.")

    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2)
    warmup = min(50, max(10, args.steps // 12))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Precompute static 2D rotary IDs for latent resolution (H/8, W/8 -> packed H/16, W/16)
    c_lat, h_lat, w_lat = cached_latents[0].shape
    img_ids = FluxPipeline._prepare_latent_image_ids(1, h_lat // 2, w_lat // 2, device, dtype)
    seq_len = cap_embeds[unique_caps[0]][0].shape[0]
    txt_ids = torch.zeros(seq_len, 3, device=device, dtype=dtype)
    guidance_vec = torch.full((1,), float(args.guidance_val), device=device, dtype=dtype)

    n_data = len(cached_latents)
    t_train = time.time()
    ema_loss = None
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for _ in range(args.grad_accum):
            idx = random.randrange(n_data)
            z0 = cached_latents[idx].unsqueeze(0).to(device=device, dtype=dtype)
            enc_hs, pooled_p = cap_embeds[cached_captions[idx]]
            enc_hs = enc_hs.unsqueeze(0).to(device=device, dtype=dtype)
            pooled_p = pooled_p.unsqueeze(0).to(device=device, dtype=dtype)

            # Rectified Flow Matching with logit-normal timestep density (official FLUX training objective)
            noise = torch.randn_like(z0)
            u = torch.sigmoid(torch.randn((1,), device=device, dtype=torch.float32))
            u = u.clamp(0.02, 0.98)
            sigma = u.view(1, 1, 1, 1).to(dtype)
            zt = (1.0 - sigma) * z0 + sigma * noise

            packed_zt = FluxPipeline._pack_latents(zt, 1, c_lat, h_lat, w_lat)
            pred = transformer(
                hidden_states=packed_zt,
                timestep=u.to(dtype),
                guidance=guidance_vec,
                pooled_projections=pooled_p,
                encoder_hidden_states=enc_hs,
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]

            target = FluxPipeline._pack_latents(noise - z0, 1, c_lat, h_lat, w_lat)
            loss = F.mse_loss(pred.float(), target.float(), reduction="mean") / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        ema_loss = step_loss if ema_loss is None else (0.95 * ema_loss + 0.05 * step_loss)
        if step % 50 == 0 or step == 1 or step == args.steps:
            elap = time.time() - t_train
            cur_lr = scheduler.get_last_lr()[0]
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"[Step {step:4d}/{args.steps}] loss={step_loss:.4f} ema={ema_loss:.4f} lr={cur_lr:.2e} vram={mem_gb:.1f}GB ({elap:.1f}s)")

    # Save standard diffusers FLUX LoRA weights (strip PEFT prefix & convert to diffusers transformer.* keys!)
    from diffusers.utils import convert_state_dict_to_diffusers
    raw_sd = get_peft_model_state_dict(transformer)
    clean_sd = {k[len("base_model.model."):] if k.startswith("base_model.model.") else k: v for k, v in raw_sd.items()}
    lora_state = convert_state_dict_to_diffusers(clean_sd)
    FluxPipeline.save_lora_weights(args.out_dir, transformer_lora_layers=lora_state)

    meta = {
        "base_model": args.base_model,
        "trigger": args.trigger,
        "num_images": n_data,
        "num_unique_captions": len(unique_caps),
        "vlm_captioned": bool(args.vlm_caption),
        "resolution": [args.width, args.height],
        "steps": args.steps,
        "grad_accum": args.grad_accum,
        "rank": args.rank,
        "alpha": args.alpha,
        "final_loss_ema": round(float(ema_loss), 5),
        "train_seconds": round(time.time() - t_train, 1),
    }
    with open(os.path.join(args.out_dir, "lora_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"REAL-COOLER FLUX LORA SAVED -> {args.out_dir} ({time.time()-t_train:.1f}s)")


if __name__ == "__main__":
    main()
