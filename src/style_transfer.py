"""Neural Style Transfer (Gatys et al., 2015) using pre-trained VGG19."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import models

TASK_DIR = Path(__file__).resolve().parent.parent

# ImageNet channel normalization constants used by torchvision VGG19
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Mapping from VGG19 features layer indices to standard Gatys et al. layer names
VGG19_LAYER_MAP: Dict[str, str] = {
    "0": "conv1_1",
    "5": "conv2_1",
    "10": "conv3_1",
    "19": "conv4_1",
    "21": "conv4_2",
    "28": "conv5_1",
}

DEFAULT_CONTENT_LAYERS = ("conv4_2",)
DEFAULT_STYLE_LAYERS = ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")


def load_image_tensor(path: Path, max_size: int = 320, device: torch.device | None = None) -> torch.Tensor:
    """Load an RGB image, resize preserving aspect ratio, and return (1, 3, H, W) in [0, 1]."""
    img = Image.open(path).convert("RGB")
    scale = max_size / max(img.width, img.height)
    if scale < 1.0 or max(img.width, img.height) != max_size:
        new_w = max(8, int(round(img.width * scale)))
        new_h = max(8, int(round(img.height * scale)))
        img = img.resize((new_w, new_h), Image.LANCZOS)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def match_size_tensor(path: Path, target_hw: Tuple[int, int], device: torch.device | None = None) -> torch.Tensor:
    """Load an RGB image resized to exact (H, W) in [0, 1]."""
    img = Image.open(path).convert("RGB").resize((target_hw[1], target_hw[0]), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) or (3, H, W) tensor in [0, 1] to an RGB PIL image."""
    t = tensor.detach().cpu().clamp(0.0, 1.0)
    if t.dim() == 4:
        t = t.squeeze(0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def gram_matrix(feature_map: torch.Tensor) -> torch.Tensor:
    """Compute normalized Gram matrix G = (F @ F^T) / (C * H * W) for style correlation."""
    b, c, h, w = feature_map.shape
    features = feature_map.view(b * c, h * w)
    gram = torch.mm(features, features.t())
    return gram / float(b * c * h * w)


def total_variation_loss(img: torch.Tensor) -> torch.Tensor:
    """Compute isotropic-style L1 total variation penalty to suppress pixel noise."""
    dh = torch.mean(torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]))
    dw = torch.mean(torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]))
    return dh + dw


class VGG19FeatureExtractor(nn.Module):
    """Frozen pre-trained VGG19 extracting content and style activation maps."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg19(weights=weights).features.eval()
        # Trim unused layers after conv5_1 (index 28) for faster forward passes.
        self.slices = nn.ModuleDict()
        for idx, layer in enumerate(vgg[:29]):
            if isinstance(layer, nn.ReLU):
                layer = nn.ReLU(inplace=False)
            self.slices[str(idx)] = layer

        for param in self.parameters():
            param.requires_grad_(False)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Normalize input image in [0, 1] and return named conv activation maps."""
        out = (x - self.mean) / self.std
        features: Dict[str, torch.Tensor] = {}
        for idx_str, layer in self.slices.items():
            out = layer(out)
            if idx_str in VGG19_LAYER_MAP:
                features[VGG19_LAYER_MAP[idx_str]] = out
        return features


def run_style_transfer(
    content_path: Path,
    style_path: Path,
    output_path: Path,
    max_size: int = 320,
    steps: int = 250,
    lr: float = 0.03,
    content_weight: float = 1.0,
    style_weight: float = 1e5,
    tv_weight: float = 10.0,
    snapshot_steps: Tuple[int, ...] = (0, 75, 150, 250),
) -> Dict[str, object]:
    """Optimize a stylized image balancing content structure and style Gram textures."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    content_img = load_image_tensor(content_path, max_size=max_size, device=device)
    _, _, h, w = content_img.shape
    style_img = match_size_tensor(style_path, (h, w), device=device)

    extractor = VGG19FeatureExtractor(pretrained=True).to(device)

    with torch.no_grad():
        content_targets = {
            layer: feat.detach()
            for layer, feat in extractor(content_img).items()
            if layer in DEFAULT_CONTENT_LAYERS
        }
        style_targets = {
            layer: gram_matrix(feat).detach()
            for layer, feat in extractor(style_img).items()
            if layer in DEFAULT_STYLE_LAYERS
        }

    # Initialize from content image for fast, stable structural convergence.
    target = content_img.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([target], lr=lr)

    snapshots: Dict[int, Image.Image] = {}
    if 0 in snapshot_steps:
        snapshots[0] = tensor_to_pil(target)

    history: List[Dict[str, float]] = []
    t0 = time.time()

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        with torch.no_grad():
            target.clamp_(0.0, 1.0)

        feats = extractor(target)
        c_loss = sum(F.mse_loss(feats[l], content_targets[l]) for l in DEFAULT_CONTENT_LAYERS)
        s_loss = sum(
            F.mse_loss(gram_matrix(feats[l]), style_targets[l])
            for l in DEFAULT_STYLE_LAYERS
        ) / len(DEFAULT_STYLE_LAYERS)
        tv_l = total_variation_loss(target)

        total_loss = content_weight * c_loss + style_weight * s_loss + tv_weight * tv_l
        total_loss.backward()
        optimizer.step()

        with torch.no_grad():
            target.clamp_(0.0, 1.0)

        if step in snapshot_steps:
            snapshots[step] = tensor_to_pil(target)

        if step == 1 or step % 50 == 0 or step == steps:
            rec = {
                "step": step,
                "total_loss": round(float(total_loss.item()), 4),
                "content_loss": round(float(c_loss.item()), 4),
                "style_loss": round(float(s_loss.item()), 6),
                "tv_loss": round(float(tv_l.item()), 4),
            }
            history.append(rec)
            print(
                f"[Step {step:03d}/{steps}] total={rec['total_loss']:.2f} | "
                f"content={rec['content_loss']:.4f} | style={rec['style_loss']:.6f} | "
                f"tv={rec['tv_loss']:.4f}",
                flush=True,
            )

    elapsed = round(time.time() - t0, 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_pil = tensor_to_pil(target)
    final_pil.save(output_path)

    return {
        "content_path": str(content_path.name),
        "style_path": str(style_path.name),
        "output_path": str(output_path.name),
        "resolution": [w, h],
        "steps": steps,
        "lr": lr,
        "content_weight": content_weight,
        "style_weight": style_weight,
        "tv_weight": tv_weight,
        "seconds": elapsed,
        "final_losses": history[-1],
        "history": history,
        "snapshots": snapshots,
        "content_pil": tensor_to_pil(content_img),
        "style_pil": tensor_to_pil(style_img),
        "final_pil": final_pil,
    }


def make_comparison_row(
    images: List[Image.Image],
    titles: List[str],
    padding: int = 12,
) -> Image.Image:
    """Arrange uniform-height PIL images horizontally with crisp top labels."""
    w, h = images[0].size
    header_h = 28
    canvas = Image.new(
        "RGB",
        (len(images) * w + (len(images) + 1) * padding, h + header_h + 2 * padding),
        color=(18, 22, 30),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, (img, title) in enumerate(zip(images, titles)):
        x = padding + idx * (w + padding)
        draw.text((x + 4, 8), title, fill=(235, 240, 248), font=font)
        canvas.paste(img.resize((w, h), Image.LANCZOS), (x, header_h + padding))
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply VGG19 Neural Style Transfer.")
    parser.add_argument("--content", type=Path, default=TASK_DIR / "data" / "content" / "observatory_mountain.png")
    parser.add_argument("--style", type=Path, default=TASK_DIR / "data" / "style" / "starry_swirl_impasto.png")
    parser.add_argument("--output", type=Path, default=TASK_DIR / "outputs" / "stylized_output.png")
    parser.add_argument("--max-size", type=int, default=320)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e5)
    parser.add_argument("--tv-weight", type=float, default=10.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_style_transfer(
        content_path=args.content,
        style_path=args.style,
        output_path=args.output,
        max_size=args.max_size,
        steps=args.steps,
        lr=args.lr,
        content_weight=args.content_weight,
        style_weight=args.style_weight,
        tv_weight=args.tv_weight,
    )
