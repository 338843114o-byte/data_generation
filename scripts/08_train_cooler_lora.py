"""Train a lightweight Real-Cooler SDXL UNet LoRA on real vending-cabinet CCTV photos.

Trains strictly on authentic real-camera images (e.g. train_split1/images/ + pose/) so
07_ai_refine.py can transform 3D rendered customers (hair, skin, hands, clothing folds)
and store background into authentic surveillance camera footage while 3-zone masks keep
all 3D product logos & bounding boxes 100% pixel-locked.

Memory-efficient design (~11-13 GB VRAM on RTX 4090):
  1) Pre-encodes all real CCTV images into VAE latents (1024x576, 16:9) & caches on CPU,
     then frees VAE & both CLIP text encoders from GPU VRAM!
  2) Trains pure UNet LoRA (rank=16, bf16 + gradient checkpointing + cosine LR) in ~5-7 min.
  3) Saves standard Diffusers LoRA weights (`pytorch_lora_weights.safetensors`) directly
     loadable by `07_ai_refine.py --lora-path models/real_cooler_sdxl_lora`.

Usage:
  CUDA_VISIBLE_DEVICES=7 /home/data_manager/.venvs/data_gen_sdxl/bin/python \
    scripts/08_train_cooler_lora.py \
    --data-dirs train_split1/images pose \
    --out-dir models/real_cooler_sdxl_lora \
    --steps 550 --rank 16
"""
import os
import sys
import glob
import math
import time
import json
import random
import hashlib
import gc
from collections import defaultdict
import argparse
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel, StableDiffusionXLPipeline
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
from peft import LoraConfig, get_peft_model_state_dict


TRIGGER = "real_cooler_cctv"
CAPTIONS = [
    f"{TRIGGER}, candid top-down surveillance CCTV photo inside an unmanned vending fridge, real East Asian customer hand and arm reaching in, natural hair and wrinkled casual clothes, cool LED glare, authentic camera grain",
    f"{TRIGGER}, wide-angle overhead security camera footage of a convenience store beverage cooler, real person grabbing a drink or snack, natural skin texture and fabric folds, realistic shadows and sensor noise",
    f"{TRIGGER}, authentic unmanned retail cabinet CCTV frame, customer leaning over open glass fridge door, real clothing creases, natural fingers and hair, slight highlight bloom and compression grain",
]


DEFAULT_DATA_DIRS = [
    "3000sku_seg/train_split1/images",
    "3000sku_seg/train_split2/images",
    "3000sku_seg/train_split15/images",
    "3000sku_seg/train_split16/images",
    "pose",
]


def parse_args():
    ap = argparse.ArgumentParser(description="Train Real-Cooler SDXL UNet LoRA on real CCTV frames")
    ap.add_argument("--model", default="RunDiffusion/Juggernaut-XL-v9", help="Base SDXL model ID/path")
    ap.add_argument("--data-dirs", nargs="+", default=DEFAULT_DATA_DIRS, help="Real CCTV image directories")
    ap.add_argument("--out-dir", default="models/real_cooler_sdxl_lora_v2", help="Output directory for LoRA weights")
    ap.add_argument("--captions-json", default="models/real_cooler_sdxl_lora_v2/captions.json", help="Shared per-clip VLM captions JSON")
    ap.add_argument("--vlm-caption", action="store_true", help="Auto-caption any uncaptioned clips with local Qwen2.5-VL-7B")
    ap.add_argument("--max-per-clip", type=int, default=2, help="Max frames per video clip for balanced diversity (0=unlimited)")
    ap.add_argument("--width", type=int, default=1024, help="Training width (multiple of 64)")
    ap.add_argument("--height", type=int, default=576, help="Training height (multiple of 64, 16:9 CCTV)")
    ap.add_argument("--rank", type=int, default=16, help="LoRA rank (default 16)")
    ap.add_argument("--alpha", type=int, default=16, help="LoRA alpha (default 16)")
    ap.add_argument("--steps", type=int, default=1200, help="Total optimizer steps")
    ap.add_argument("--batch-size", type=int, default=2, help="Batch size per step")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    ap.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
    ap.add_argument("--seed", type=int, default=20261227, help="Random seed")
    ap.add_argument("--max-images", type=int, default=0, help="Optional cap on training images (0=all)")
    return ap.parse_args()


def collect_images(dirs, max_per_clip=2, max_images=0, seed=42):
    """Collect MD5-deduplicated real CCTV images balanced across unique video clips."""
    rng = random.Random(seed)
    seen_md5 = set()
    by_clip = defaultdict(list)
    for d in dirs:
        if not os.path.isdir(d):
            print(f"[WARN] Skipping missing dir: {d}", flush=True)
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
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
                cid = parts[1].rsplit(".", 1)[0] if len(parts) >= 2 else bn.rsplit(".", 1)[0]
                by_clip[cid].append(p)

    selected = []
    for cid in sorted(by_clip.keys()):
        frames = sorted(by_clip[cid])
        if max_per_clip > 0 and len(frames) > max_per_clip:
            idxs = np.linspace(0, len(frames) - 1, max_per_clip).round().astype(int)
            frames = [frames[i] for i in sorted(set(idxs))]
        for p in frames:
            selected.append((p, cid))
    rng.shuffle(selected)
    if max_images > 0 and len(selected) > max_images:
        selected = selected[:max_images]
    print(f"Collected {len(selected)} balanced real CCTV images across {len(by_clip)} unique clips (cap={max_per_clip}/clip).", flush=True)
    return selected


def ensure_vlm_captions(selected, cap_json, run_vlm=False):
    """Load/extend per-clip Qwen2.5-VL captions (reusing existing cache!)."""
    existing = {}
    if cap_json and os.path.exists(cap_json):
        try:
            existing = json.load(open(cap_json, encoding="utf-8"))
        except Exception:
            existing = {}

    clip_rep = {}
    for p, cid in selected:
        if cid not in clip_rep:
            clip_rep[cid] = p
    todo = [cid for cid in clip_rep if cid not in existing]
    print(f"[Captions] {len(clip_rep)} clips ({len(clip_rep)-len(todo)} cached, {len(todo)} uncaptioned).", flush=True)

    if run_vlm and todo:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        t0 = time.time()
        vlm_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        processor = AutoProcessor.from_pretrained(vlm_id, local_files_only=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_id, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
        model.eval()
        prompt_txt = (
            "Describe this top-down vending fridge security CCTV photo in ONE concise English sentence (22-35 words). "
            "State: (1) whether the white fridge shelves are at the top or bottom, (2) the customer's clothing color/style and hair, "
            "(3) the store floor type/color, and (4) lighting brightness. Do NOT mention brand names, text, or watermarks."
        )
        os.makedirs(os.path.dirname(os.path.abspath(cap_json)), exist_ok=True)
        with torch.inference_mode():
            for idx, cid in enumerate(todo):
                im = Image.open(clip_rep[cid]).convert("RGB").resize((512, 288), Image.LANCZOS)
                msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]}]
                text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[im], return_tensors="pt").to("cuda")
                gen_ids = model.generate(**inputs, max_new_tokens=56, do_sample=False)
                out_ids = gen_ids[0][inputs.input_ids.shape[1]:]
                desc = processor.decode(out_ids, skip_special_tokens=True).strip().replace("\n", " ")
                existing[cid] = f"{TRIGGER}, {desc}"
                if (idx + 1) % 60 == 0 or (idx + 1) == len(todo):
                    with open(cap_json, "w", encoding="utf-8") as f:
                        json.dump(existing, f, ensure_ascii=False, indent=2)
                    print(f"  [VLM {idx+1}/{len(todo)}] ({time.time()-t0:.1f}s) {existing[cid][:110]}...", flush=True)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    return [existing.get(cid, CAPTIONS[i % len(CAPTIONS)]) for i, (_p, cid) in enumerate(selected)]


def center_crop_resize(im, target_w, target_h):
    w, h = im.size
    target_ar = target_w / float(target_h)
    cur_ar = w / float(h)
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        x0 = (w - new_w) // 2
        im = im.crop((x0, 0, x0 + new_w, h))
    elif cur_ar < target_ar:
        new_h = int(round(w / target_ar))
        y0 = (h - new_h) // 2
        im = im.crop((0, y0, w, y0 + new_h))
    return im.resize((target_w, target_h), Image.LANCZOS)


def encode_prompt_sdxl(prompts, tok1, tok2, te1, te2, device):
    pe_list = []
    for tok, te in ((tok1, te1), (tok2, te2)):
        ids = tok(
            prompts, padding="max_length", max_length=tok.model_max_length,
            truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        out = te(ids, output_hidden_states=True)
        pooled = out[0]
        pe = out.hidden_states[-2]
        pe_list.append(pe)
    prompt_embeds = torch.cat(pe_list, dim=-1)
    return prompt_embeds, pooled


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device={device}, dtype={dtype}, model={args.model}", flush=True)

    selected = collect_images(args.data_dirs, max_per_clip=args.max_per_clip, max_images=args.max_images, seed=args.seed)
    assert len(selected) >= 10, f"Too few images found ({len(selected)}) in {args.data_dirs}"
    img_captions = ensure_vlm_captions(selected, args.captions_json, run_vlm=args.vlm_caption)
    img_paths = [p for p, _cid in selected]

    # 1. Load cached SDXL pipeline components cleanly (handles fp16/standard safetensors automatically!)
    print("Loading cached SDXL components...", flush=True)
    pipe = None
    for lfo in (True, False):
        for var in ("fp16", None):
            kw = dict(torch_dtype=dtype, use_safetensors=True, local_files_only=lfo)
            if var is not None:
                kw["variant"] = var
            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(args.model, **kw)
                break
            except Exception:
                continue
        if pipe is not None:
            break
    if pipe is None:
        raise RuntimeError(f"Failed to load SDXL model: {args.model}")

    tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
    te1, te2 = pipe.text_encoder.to(device), pipe.text_encoder_2.to(device)
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    del pipe

    # Encode all unique captions with SDXL dual text encoders, then free VRAM
    unique_caps = sorted(set(img_captions))
    cap_to_idx = {c: i for i, c in enumerate(unique_caps)}
    print(f"Encoding {len(unique_caps)} unique captions with SDXL dual CLIP encoders...", flush=True)
    te1.eval(); te2.eval()
    pe_chunks, po_chunks = [], []
    with torch.no_grad():
        for s_i in range(0, len(unique_caps), 32):
            pe_b, po_b = encode_prompt_sdxl(unique_caps[s_i:s_i + 32], tok1, tok2, te1, te2, device)
            pe_chunks.append(pe_b.to(dtype=dtype).cpu())
            po_chunks.append(po_b.to(dtype=dtype).cpu())
    cap_embeds = torch.cat(pe_chunks, dim=0)
    cap_pooled = torch.cat(po_chunks, dim=0)
    del te1, te2, tok1, tok2
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Pre-encode all real CCTV images into VAE latents (cached in RAM)
    print(f"Pre-encoding {len(img_paths)} images into VAE latents ({args.width}x{args.height})...", flush=True)
    t_enc = time.time()
    vae.to(device, dtype=torch.float32)
    vae.eval()
    latents_cache = []
    valid_cap_idxs = []
    batch_imgs = []
    for i, p in enumerate(img_paths):
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        im_r = center_crop_resize(im, args.width, args.height)
        arr = (np.asarray(im_r, dtype=np.float32) / 127.5) - 1.0
        batch_imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
        valid_cap_idxs.append(cap_to_idx[img_captions[i]])
        if len(batch_imgs) == 8:
            x = torch.stack(batch_imgs, dim=0).to(device, dtype=torch.float32)
            with torch.no_grad():
                lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
            latents_cache.append(lat.to(dtype=dtype).cpu())
            batch_imgs = []
    if batch_imgs:
        x = torch.stack(batch_imgs, dim=0).to(device, dtype=torch.float32)
        with torch.no_grad():
            lat = vae.encode(x).latent_dist.sample() * vae.config.scaling_factor
        latents_cache.append(lat.to(dtype=dtype).cpu())
        batch_imgs = []
    latents_all = torch.cat(latents_cache, dim=0)
    cap_idx_tensor = torch.tensor(valid_cap_idxs, dtype=torch.long)
    assert latents_all.shape[0] == cap_idx_tensor.shape[0]
    print(f"Cached {latents_all.shape[0]} latents {tuple(latents_all.shape)} in {time.time()-t_enc:.1f}s.", flush=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Attach PEFT LoRA to UNet (attention + projection layers for rich texture/lighting/grain style transfer)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    unet.to(device, dtype=dtype)

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"],
    )
    unet.add_adapter(lora_cfg)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    for p in trainable:
        p.data = p.data.to(torch.float32)  # master weights in fp32 for rock-solid AdamW stability
    print(f"Attached SDXL UNet LoRA (rank={args.rank}, trainable params={sum(p.numel() for p in trainable)/1e6:.2f}M).", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)

    # Pre-build SDXL micro-conditioning time_ids: [orig_h, orig_w, crop_y, crop_x, target_h, target_w]
    time_ids_1 = torch.tensor([[args.height, args.width, 0, 0, args.height, args.width]], device=device, dtype=dtype)

    n_data = latents_all.shape[0]
    warmup = max(20, int(args.steps * 0.08))
    t0 = time.time()
    loss_ema = None
    unet.train()

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup:
            lr_now = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / float(max(1, args.steps - warmup))
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            idxs = torch.randint(0, n_data, (args.batch_size,))
            lat = latents_all[idxs].to(device, dtype=dtype)
            # Subtle offset noise (0.04) helps SDXL match real CCTV deep dark shadows & bright LED highlights!
            noise = torch.randn_like(lat) + 0.04 * torch.randn((lat.shape[0], lat.shape[1], 1, 1), device=device, dtype=dtype)
            bsz = lat.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noisy_lat = noise_scheduler.add_noise(lat, noise, timesteps)

            c_idxs = cap_idx_tensor[idxs]
            enc_hs = cap_embeds[c_idxs].to(device, dtype=dtype)
            add_cond = {
                "text_embeds": cap_pooled[c_idxs].to(device, dtype=dtype),
                "time_ids": time_ids_1.expand(bsz, -1),
            }

            with torch.amp.autocast("cuda", dtype=dtype):
                pred = unet(noisy_lat, timesteps, encoder_hidden_states=enc_hs, added_cond_kwargs=add_cond).sample
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(lat, noise, timesteps)
                else:
                    raise ValueError(noise_scheduler.config.prediction_type)
                # Min-SNR-gamma=5 weighting for sharp high-freq texture (hair, cloth folds, skin pores, CCTV grain!)
                alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)[timesteps]
                snr = alphas_cumprod / (1.0 - alphas_cumprod)
                snr_w = torch.clamp(snr, max=5.0) / snr
                mse = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 2, 3))
                loss = (mse * snr_w).mean() / float(args.grad_accum)

            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        loss_ema = step_loss if loss_ema is None else (0.92 * loss_ema + 0.08 * step_loss)

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.time() - t0
            eta = elapsed / step * (args.steps - step)
            print(f"[step {step:4d}/{args.steps}] loss={step_loss:.4f} ema={loss_ema:.4f} lr={lr_now:.2e} elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)

    # 4. Save standard Diffusers LoRA weights directly loadable by pipe.load_lora_weights()
    os.makedirs(args.out_dir, exist_ok=True)
    unet_lora_state = get_peft_model_state_dict(unet)
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=args.out_dir,
        unet_lora_layers=unet_lora_state,
        safe_serialization=True,
    )
    meta = {
        "base_model": args.model,
        "trigger": TRIGGER,
        "num_images": int(n_data),
        "data_dirs": args.data_dirs,
        "resolution": [args.width, args.height],
        "rank": args.rank,
        "alpha": args.alpha,
        "steps": args.steps,
        "final_loss_ema": round(float(loss_ema), 5),
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "lora_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"SAVED Real-Cooler SDXL LoRA -> {args.out_dir} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
