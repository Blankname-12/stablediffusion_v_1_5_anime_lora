"""Generate a pair of images with and without LoRA using the same seed."""

from datetime import datetime
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

from lora import merge_lora


# 每次出图改这里 / Edit these settings before running.
PROMPT = "anime illustration, 1girl, white hair, cat ears, golden eyes, black turtleneck sweater, half body, side sitting pose, warm desk lamp light, blurred wooden bookshelf background, detailed fur"
NEGATIVE_PROMPT = "blurry, watermark, signature"
SEED = 2026
WIDTH, HEIGHT = 512, 768
STEPS = 25
CFG = 7.5
LORA_STRENGTH = 1.0

PROJECT = Path(__file__).resolve().parents[1]
LORA_PATH = PROJECT / "output" / "v2" / "anime_lora.safetensors"


def generate(pipe):
    return pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=STEPS,
        guidance_scale=CFG,
        generator=torch.Generator(device="cpu").manual_seed(SEED),
    ).images[0]


def main():
    if not LORA_PATH.is_file():
        raise FileNotFoundError(LORA_PATH)
    use_cuda = torch.cuda.is_available()
    pipe = StableDiffusionPipeline.from_pretrained(
        str(PROJECT / "models"),
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        local_files_only=True,
    )
    if use_cuda:
        pipe.enable_model_cpu_offload()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = PROJECT / "output" / "lora_compare" / stamp
    output.mkdir(parents=True)
    generate(pipe).save(output / "before.png")
    merge_lora(pipe.unet, LORA_PATH, LORA_STRENGTH)
    generate(pipe).save(output / "after.png")
    print(f"Saved before.png and after.png to {output}")


if __name__ == "__main__":
    main()

