"""Train a small LoRA from an image folder containing same-name .txt captions."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from PIL import Image, ImageOps
from transformers import CLIPTextModel, CLIPTokenizer

from lora import add_lora, merge_lora, save_lora, set_layer


PROJECT = Path(__file__).resolve().parents[1]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def image_pairs(data_dir, limit):
    pairs = []
    for path in sorted(data_dir.iterdir()):
        caption_path = path.with_suffix(".txt")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and caption_path.is_file():
            caption = caption_path.read_text(encoding="utf-8-sig").strip()
            if not caption:
                raise ValueError(f"Empty caption: {caption_path}")
            pairs.append((path, caption))
    pairs = pairs[:limit]
    if not pairs:
        raise ValueError(f"No image/caption pairs in {data_dir}")
    return pairs


def load_component(cls, model_dir, subfolder, device, dtype):
    model = cls.from_pretrained(
        str(model_dir), subfolder=subfolder, torch_dtype=dtype,
        local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True,
    )
    return model.requires_grad_(False).eval().to(device)


@torch.no_grad()
def encode_dataset(pairs, model_dir, size, device, dtype):
    # Encode text and images separately so both encoders can leave memory before training.
    tokenizer = CLIPTokenizer.from_pretrained(
        str(model_dir), subfolder="tokenizer", local_files_only=True
    )
    text_encoder = load_component(CLIPTextModel, model_dir, "text_encoder", device, dtype)
    text_features = []
    for _, caption in pairs:
        tokens = tokenizer(
            caption, max_length=tokenizer.model_max_length, truncation=True,
            padding="max_length", return_tensors="pt",
        )
        text_features.append(text_encoder(tokens.input_ids.to(device))[0].cpu())
    del text_encoder

    vae = load_component(AutoencoderKL, model_dir, "vae", device, dtype)
    latents = []
    for index, (path, _) in enumerate(pairs, 1):
        with Image.open(path) as source:
            image = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"), size, Image.Resampling.LANCZOS
            )
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).unsqueeze(0)
        pixels = pixels.to(device, dtype=dtype) / 127.5 - 1
        latent = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
        latents.append(latent.cpu())
        if index % 10 == 0 or index == len(pairs):
            print(f"Encoded {index}/{len(pairs)} images", flush=True)
    return list(zip(latents, text_features))


@torch.no_grad()
def verify_lora(unet, adapters, scheduler, example, args, device, dtype):
    for name, adapter in adapters.items():
        set_layer(unet, name, adapter.base)
    unet.eval()

    example_latent, text = example
    text = text.to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    noise = torch.randn(example_latent.shape, generator=rng, device=device, dtype=dtype)

    def denoise():
        infer = DDIMScheduler.from_config(scheduler.config)
        infer.set_timesteps(4, device=device)
        latent = noise.clone()
        for step in infer.timesteps:
            noise_prediction = unet(latent, step, encoder_hidden_states=text).sample
            latent = infer.step(noise_prediction, step, latent).prev_sample
        return latent.cpu()

    original = denoise()
    loaded = merge_lora(unet, args.output)
    adapted = denoise()
    difference = (adapted.float() - original.float()).abs().mean().item()
    if not torch.isfinite(adapted).all().item() or not difference > 0:
        raise RuntimeError("Reloaded LoRA did not produce a finite, different result")

    del text, noise
    if device.type == "cuda":
        unet.to("cpu")
    vae = load_component(AutoencoderKL, args.model, "vae", device, dtype)
    for label, latent in (("before", original), ("after", adapted)):
        pixels = vae.decode(latent.to(device) / vae.config.scaling_factor).sample
        pixels = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        preview = args.output.with_name(f"{args.output.stem}_{label}.png")
        Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(preview)
    print(f"Reloaded {loaded} adapters; same-seed latent difference: {difference:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=PROJECT / "models")
    parser.add_argument("--data", type=Path, default=PROJECT / "dataset" / "v2" / "images")
    parser.add_argument("--output", type=Path, default=PROJECT / "output" / "v2"  / "anime_lora.safetensors")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=DTYPES)
    parser.add_argument("--verify", action="store_true", help="reload LoRA and render before/after images")
    args = parser.parse_args()

    if min(args.width, args.height) < 64 or args.width % 8 or args.height % 8:
        parser.error("width and height must be multiples of 8 and at least 64")
    if args.rank < 1 or args.steps < 1 or args.lr <= 0 or (args.max_images is not None and args.max_images < 1):
        parser.error("rank, steps, lr and max-images must be positive")
    if args.output.suffix.lower() != ".safetensors" or args.output.exists():
        parser.error("Choose a new .safetensors output path")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.device == "cpu" and args.dtype == "fp16":
        parser.error("CPU mode uses fp32 or bf16")

    device = torch.device(args.device)
    dtype = DTYPES[args.dtype or ("fp16" if args.device == "cuda" else "fp32")]
    if device.type == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    sampling_rng = random.Random(args.seed)
    pairs = image_pairs(args.data, args.max_images)
    print(f"{len(pairs)} pairs; {args.width}x{args.height}; {device}; {dtype}", flush=True)
    examples = encode_dataset(pairs, args.model, (args.width, args.height), device, dtype)

    unet = load_component(UNet2DConditionModel, args.model, "unet", device, dtype)
    unet.train()
    unet.enable_gradient_checkpointing()
    adapters = add_lora(unet, args.rank)
    optimizer = torch.optim.AdamW((p for p in unet.parameters() if p.requires_grad), lr=args.lr)
    noise_scheduler = DDPMScheduler.from_pretrained(
        str(args.model), subfolder="scheduler", local_files_only=True
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    updated = False
    for step in range(1, args.steps + 1):
        clean, text = sampling_rng.choice(examples)
        clean, text = clean.to(device), text.to(device)
        noise = torch.randn_like(clean)
        timestep = torch.randint(noise_scheduler.config.num_train_timesteps, (1,), device=device)
        noisy = noise_scheduler.add_noise(clean, noise, timestep)
        if noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif noise_scheduler.config.prediction_type == "v_prediction":
            target = noise_scheduler.get_velocity(clean, noise, timestep)
        else:
            raise ValueError(f"Unsupported target: {noise_scheduler.config.prediction_type}")

        optimizer.zero_grad(set_to_none=True)
        predicted = unet(noisy, timestep, encoder_hidden_states=text).sample
        loss = F.mse_loss(predicted.float(), target.float())
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step}")
        before_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        updated |= scaler.get_scale() >= before_scale
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}  loss={loss.item():.5f}", flush=True)
    if not updated or not any(torch.count_nonzero(layer.up.weight).item() for layer in adapters.values()):
        raise RuntimeError("No adapter weights changed")
    save_lora(adapters, args.output)
    print(f"Saved {len(adapters)} adapters to {args.output}", flush=True)
    if args.verify:
        verify_lora(unet, adapters, noise_scheduler, examples[0], args, device, dtype)


if __name__ == "__main__":
    main()

