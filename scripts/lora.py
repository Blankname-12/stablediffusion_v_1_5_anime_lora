"""Small UNet LoRA adapters, saved in the lora_unet safetensors format."""

from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.down = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.up = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.normal_(self.down.weight, std=1 / rank)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        # Keep adapter weights and their gradients in float32.
        delta = self.up(self.down(x.float()))
        return self.base(x) + delta.to(x.dtype)


def set_layer(model, name, layer):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, layer)


def add_lora(unet, rank):
    if rank < 1:
        raise ValueError("rank must be positive")
    adapters = {}
    for name, linear in list(unet.named_modules()):
        if isinstance(linear, nn.Linear) and name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0")):
            if rank > min(linear.in_features, linear.out_features):
                raise ValueError(f"rank is too large for {name}")
            adapter = LoRALinear(linear, rank)
            set_layer(unet, name, adapter)
            adapters[name] = adapter
    if not adapters:
        raise ValueError("No UNet attention projections found")
    return adapters


def key_for(name):
    return "lora_unet_" + name.replace(".", "_")


def save_lora(adapters, path: Path):
    weights = {}
    for name, adapter in adapters.items():
        key = key_for(name)
        weights[key + ".lora_down.weight"] = adapter.down.weight.detach().cpu()
        weights[key + ".lora_up.weight"] = adapter.up.weight.detach().cpu()
        weights[key + ".alpha"] = torch.tensor(float(adapter.down.out_features))
    if not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError("LoRA contains non-finite weights")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".safetensors.tmp")
    try:
        save_file(weights, str(temporary))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def merge_lora(unet, path: Path, strength=1.0):
    """Apply a saved LoRA to a fresh UNet in memory."""
    state = load_file(str(path))
    layers = {key_for(name): layer for name, layer in unet.named_modules()
              if isinstance(layer, nn.Linear)}
    suffix = ".lora_down.weight"
    patches = []
    for key, down in state.items():
        if not key.endswith(suffix):
            continue
        base = key[:-len(suffix)]
        layer = layers.get(base)
        up = state.get(base + ".lora_up.weight")
        if (layer is None or up is None or down.ndim != 2 or up.ndim != 2
                or down.shape[0] == 0
                or down.shape[1] != layer.in_features
                or up.shape != (layer.out_features, down.shape[0])):
            raise ValueError(f"Incompatible LoRA tensors: {base}")
        alpha = state.get(base + ".alpha")
        scale = float(alpha.item()) / down.shape[0] if alpha is not None else 1.0
        patches.append((layer, up, down, strength * scale))
    if not patches:
        raise ValueError("No applicable LoRA weights found")
    for layer, up, down, scale in patches:
        device = layer.weight.device
        delta = up.float().to(device) @ down.float().to(device)
        layer.weight.add_(delta.mul_(scale).to(layer.weight.dtype))
    return len(patches)

