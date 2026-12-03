"""Generate the SD training dataset with the local Qwen-Image 2.1 ComfyUI graph."""

import argparse
import copy
import json
import struct
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[1]
WORKFLOW = Path(r"E:\WorkSpace\MinimaxH3\runtime\user\default\workflows\Qwen-2.1-image低显存方案.json")
SIZES = {
    "半身人像": (512, 768),
    "全身立绘": (512, 768),
    "场景插画": (768, 512),
    "静物特写": (512, 512),
}
NEGATIVE_PROMPT = "low quality, worst quality, blurry, watermark, text, signature, deformed, extra fingers, bad anatomy"
VARIANTS = 4
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The IDs are from the saved editor graph. The second entry lists its API widgets.
NODES = {
    "2": ("UNETLoader", ("unet_name", "weight_dtype")),
    "4": ("TextEncodeQwenImage21", ("prompt", "negative_prompt", "resolution")),
    "5": ("CLIPLoader", ("clip_name", "type", "device")),
    "6": ("VAELoader", ("vae_name",)),
    "9": ("LoraLoaderModelOnly", ("lora_name", "strength_model")),
    "11": ("VAEDecode", ()),
    "12": ("SaveImageAdvanced", ("filename_prefix", "format", "format.bit_depth",
                                 "format.input_color_space", "format.channels")),
    "19": ("EmptyLatentImage", ("width", "height", "batch_size")),
    "36": ("ManualSigmas", ("sigmas",)),
    "37": ("SamplerCustomAdvanced", ()),
    "38": ("RandomNoise", ("noise_seed",)),
    "42": ("CFGGuider", ("cfg",)),
    "45": ("KSamplerSelect", ("sampler_name",)),
}


def make_api_graph(path):
    editor = json.loads(path.read_text(encoding="utf-8-sig"))
    nodes = {str(node["id"]): node for node in editor["nodes"]}
    graph = {}
    for node_id, (class_type, widgets) in NODES.items():
        node = nodes.get(node_id)
        if not node or node["type"] != class_type or node.get("mode", 0) != 0:
            raise ValueError(f"画布节点 #{node_id} 应为已启用的 {class_type}。检查 --workflow。")
        values = node.get("widgets_values") or []
        if len(values) < len(widgets):
            raise ValueError(f"画布节点 #{node_id} 的参数布局有变化。")
        graph[node_id] = {"class_type": class_type, "inputs": dict(zip(widgets, values))}

    # The canvas uses a bypassed ModelSamplingSD3 between LoRA and CFGGuider.
    # Resolve it like the editor. Omit the ref image and resolution selector.
    links = {link[0]: link for link in editor["links"]}
    if nodes.get("10", {}).get("mode") != 4:
        raise ValueError("画布的 #10 ModelSamplingSD3 旁路状态变了，请核对 --workflow。")
    for link in links.values():
        _, source, slot, target, target_slot, _ = link
        if str(target) not in graph:
            continue
        name = nodes[str(target)]["inputs"][target_slot]["name"]
        if (target, name) in {(4, "images.image_1"), (19, "width"), (19, "height")}:
            continue
        if source == 10:
            _, source, slot, *_ = links[nodes["10"]["inputs"][0]["link"]]
        if str(source) not in graph:
            raise ValueError(f"画布出现未支持的连线 #{source} → #{target} ({name})。")
        graph[str(target)]["inputs"][name] = [str(source), slot]
    return graph


def read_records(path):
    records = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                number, seed = row["id"], row["seed_base"]
                if type(number) is not int or number < 1 or number in seen:
                    raise ValueError("id 必须是唯一正整数")
                if type(seed) is not int or not 0 <= seed < 2**64 - VARIANTS + 1:
                    raise ValueError("seed_base 及全部变体必须在 uint64 范围内")
                if row["category"] not in SIZES:
                    raise ValueError("无法为该 category 匹配分辨率")
                for field in ("cn_prompt", "caption"):
                    if not isinstance(row[field], str) or not row[field].strip():
                        raise ValueError(f"{field} 必须是非空文本")
                variations = row.get("variations", [])
                if not isinstance(variations, list) or any(
                    not isinstance(value, str) or not value.strip() for value in variations
                ):
                    raise ValueError("variations 必须是非空文本组成的列表")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name} 第 {line_number} 行：{error}") from error
            seen.add(number)
            records.append(row)
    if not records:
        raise ValueError(f"{path} 没有可生成的记录。")
    return records


def png_size(header):
    if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError("文件不是有效的 PNG。")
    return struct.unpack(">II", header[16:24])


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ComfyClient:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def request(self, route, payload=None):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        try:
            with urlopen(Request(self.base_url + route, data=data, headers=headers), timeout=45) as response:
                return response.read()
        except HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ComfyUI {route} 返回 HTTP {error.code}：{body}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"ComfyUI {route} 连接失败：{error}") from error

    def generate(self, graph, timeout):
        prompt_id = json.loads(self.request("/prompt", {"prompt": graph}))["prompt_id"]
        print(f"  ComfyUI 任务 {prompt_id}", flush=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            history = json.loads(self.request(f"/history/{prompt_id}")).get(prompt_id)
            if history is not None:
                status = history.get("status", {})
                if status.get("status_str") == "error":
                    for event, record in reversed(status.get("messages", [])):
                        if event in {"execution_error", "execution_interrupted"}:
                            raise RuntimeError(f"任务 {prompt_id}：{record.get('exception_message', event)}")
                    raise RuntimeError(f"任务 {prompt_id} 执行失败。")
                images = history.get("outputs", {}).get("12", {}).get("images", [])
                if len(images) == 1:
                    image = images[0]
                    query = urlencode({key: image[key] for key in ("filename", "subfolder", "type")})
                    return self.request(f"/view?{query}")
                if status.get("completed"):
                    raise RuntimeError(f"任务 {prompt_id} 完成，但 #12 没有返回一张 PNG。")
            time.sleep(2)
        raise TimeoutError(f"等待任务 {prompt_id} 超时。它可能仍在队列中，请先在 ComfyUI 查看。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--workflow", type=Path, default=WORKFLOW)
    parser.add_argument("--prompts", type=Path, default=PROJECT / "dataset/v1/prompts/prompts_anime.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "dataset/images")
    parser.add_argument("--limit", type=int, help="最多新增多少张图，方便先跑小批量")
    parser.add_argument("--timeout", type=float, default=900, help="每个任务最大等待秒数")
    parser.add_argument("--dry-run", action="store_true", help="校验并显示计划")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1 or args.timeout <= 0:
        parser.error("--limit 和 --timeout 必须大于 0。")

    template = make_api_graph(args.workflow)
    rows = read_records(args.prompts)
    total = len(rows) * VARIANTS
    planned, skipped = 0, 0
    client = ComfyClient(args.server)
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        width, height = SIZES[row["category"]]
        for variant in range(VARIANTS):
            if args.limit is not None and planned >= args.limit:
                break
            stem = f"qwen_anime_{row['id']:03d}_{variant + 1:02d}"
            image_path = args.output_dir / f"{stem}.png"
            caption_path = args.output_dir / f"{stem}.txt"
            caption = row["caption"].strip()
            if caption_path.exists() and caption_path.read_text(encoding="utf-8-sig").strip() != caption:
                raise ValueError(f"已有标注与提示词清单不同：{caption_path}。请保留人工标签并用另一输出目录。")
            if image_path.exists():
                with image_path.open("rb") as image:
                    if png_size(image.read(24)) != (width, height):
                        raise ValueError(f"已有图片尺寸与计划不同：{image_path}")
                if not caption_path.exists() and not args.dry_run:
                    atomic_write(caption_path, (caption + "\n").encode("utf-8"))
                skipped += 1
                continue

            seed = row["seed_base"] + variant
            prompt = row["cn_prompt"].strip()
            variations = row.get("variations", [])
            if variant and variations:
                hint = variations[(variant - 1) % len(variations)]
                prompt += f"\n变化要求：{hint}。只选一种自然呈现，保持原描述的主体与画风。"
            planned += 1
            print(f"[{planned}] {stem} {row['category']} {width}×{height} seed={seed}", flush=True)
            if args.dry_run:
                continue
            graph = copy.deepcopy(template)
            graph["4"]["inputs"].update(prompt=prompt, negative_prompt=NEGATIVE_PROMPT)
            graph["19"]["inputs"].update(width=width, height=height, batch_size=1)
            graph["38"]["inputs"]["noise_seed"] = seed
            graph["12"]["inputs"]["filename_prefix"] = f"dataset_qwen_2_1/{stem}"
            png = client.generate(graph, args.timeout)
            if png_size(png[:24]) != (width, height):
                raise ValueError(f"ComfyUI 实际出图尺寸不符：{stem}，得到 {png_size(png[:24])}。")
            atomic_write(image_path, png)
            if not caption_path.exists():
                atomic_write(caption_path, (caption + "\n").encode("utf-8"))

    action = "计划新增" if args.dry_run else "本次生成"
    print(f"清单共 {total} 张，已有 {skipped} 张，{action} {planned} 张。目录：{args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, RuntimeError, OSError) as error:
        sys.exit(f"批量生成中止：{error}")

