"""Download the SD 1.5 Diffusers model used by this project."""

import argparse
from pathlib import Path
from urllib.request import urlretrieve


SOURCES = {
    "huggingface": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/",
    "modelscope": "https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/resolve/master/",
}

FILES = (
    "model_index.json",
    "feature_extractor/preprocessor_config.json",
    "safety_checker/config.json",
    "safety_checker/model.safetensors",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def download(source, directory):
    for name in FILES:
        target = directory / name
        if target.is_file():
            print(f"Already exists: {name}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        print(f"Downloading: {name}", flush=True)
        urlretrieve(SOURCES[source] + name, partial)
        partial.replace(target)
    print(f"Model ready at {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES, help="Download provider")
    args = parser.parse_args()
    download(args.source, Path(__file__).resolve().parents[1] / "models")

