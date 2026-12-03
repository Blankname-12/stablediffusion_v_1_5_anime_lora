# Stable Diffusion LoRA Training / Stable Diffusion LoRA 后训练

A small Python project for LoRA training and inference with Stable Diffusion 1.5.  
一个用 Python 实现的 Stable Diffusion 1.5 LoRA 后训练项目，包含训练和出图。

## Anime girl comparisons / 二次元动漫少女对比

Left: SD 1.5 without LoRA. Right: SD 1.5 with LoRA.  
每张拼图左边无 LoRA，右边有 LoRA。

| Pink-haired girl / 粉发少女 | Winter scarf / 冬日围巾 |
| --- | --- |
| ![Pink-haired girl, before and after LoRA](examples/v3/pink-haired-character.png) | ![Winter scarf, before and after LoRA](examples/v3/winter-scarf.png) |

| Headphone artist / 耳机少女 | Magic academy / 魔法学院少女 |
| --- | --- |
| ![Headphone artist, before and after LoRA](examples/v3/headphone-artist.png) | ![Magic academy, before and after LoRA](examples/v3/magic-academy.png) |

[Prompts and seeds / 完整提示词和种子](examples/v3/README.md)


## Download the model / 下载底模

Run **one** command from the project root. The downloader uses the Python standard library.  
在项目根目录任选**一条**命令。下载脚本只用 Python 标准库。

```shell
python scripts/download_model.py huggingface
```

```shell
python scripts/download_model.py modelscope
```

The script downloads about 5.5 GB into `models/`, preserves the Diffusers layout, and skips existing files.  
脚本会把约 5.5 GB 的模型文件放到 `models/` 对应的子目录，已有文件会跳过。

Model sources / 模型来源  
[Hugging Face](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)

## Train a LoRA / 训练 LoRA

With Conda installed, create and activate the training environment.  
装好 Conda 后，创建并激活训练环境。

```shell
conda env create -f environment.yml
conda activate sd_lora
```

Put each image and its same-name caption in `dataset/v1/images/`, for example `001.png` and `001.txt`.  
把训练图片和同名描述放进 `dataset/v1/images/`，例如 `001.png` 和 `001.txt`。

```shell
python scripts/train_lora.py
```

The default output is `output/anime_lora.safetensors`. Pass a different `--output` for another run.  
默认保存到 `output/anime_lora.safetensors`。再次训练时用 `--output` 指定新文件名。

## Project layout / 项目目录

| Path / 路径 | Purpose / 用途 |
| --- | --- |
| `models/` | SD 1.5 weights and configuration / 底模权重和配置 |
| `dataset/v1/images/` | Training images and captions / 训练图片和标注 |
| `scripts/` | Model download, training and inference / 模型下载、训练和出图 |
| `output/` | LoRA files and previews / LoRA 权重与预览图 |

To generate with a trained LoRA, pass its path as `lora_path` when creating `SD` in `scripts/app.py`.  
要用训练好的 LoRA 出图，在 `scripts/app.py` 创建 `SD` 时传入 `lora_path`。


## Version 1 / 第一版

The first snapshot contains 160 image-caption pairs in dataset/v1/images/, the source prompts in dataset/v1/prompts/, and the trained LoRA in output/v1/anime_lora.safetensors.  
第一版包含 dataset/v1/images/ 里的 160 组成对图片和标注、dataset/v1/prompts/ 里的出图清单，以及 output/v1/anime_lora.safetensors 里的训练权重。

Run the comparison script to generate a pair of images with the same prompt and seed. Edit the prompt at the top of the script.  
运行对比脚本，用同一提示词和种子生成挂载前后的图片。提示词可以在脚本顶部改。

~~~shell
python scripts/app_lora.py
~~~
## Version 2 / 第二版

Version 2 reuses the 160 v1 images and adds the same **anime illustration** prefix to each training caption. Its LoRA is available at output/v2/anime_lora.safetensors.  
第二版沿用 v1 的 160 张图，在每份训练标注开头加入 **anime illustration**。权重保存在 output/v2/anime_lora.safetensors。

To train another LoRA from the v2 dataset, choose a new output filename.  
用 v2 数据再训一份 LoRA 时，请指定一个新的输出文件名。

~~~shell
python scripts/train_lora.py --data dataset/v2/images --output output/my_lora.safetensors
~~~

