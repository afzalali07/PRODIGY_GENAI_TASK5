"""Prepare sample content scenes and vivid painterly style images for Task 5."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

TASK_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_TASK2 = TASK_DIR.parent / "Task 2" / "outputs"


def create_starry_impasto_style(out_path: Path, size: int = 384, seed: int = 42) -> None:
    """Paint a swirling Post-Impressionist cobalt & gold impasto brush-stroke style canvas."""
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (18, 34, 88))
    draw = ImageDraw.Draw(img)

    # Flowing sky bands
    for y in range(0, size, 4):
        t = y / size
        col = (
            int(16 + 24 * math.sin(t * math.pi)),
            int(38 + 52 * (1.0 - t)),
            int(96 + 74 * math.sin(t * 2.5 + 0.4)),
        )
        draw.rectangle([0, y, size, y + 4], fill=col)

    # Swirling concentric eddies
    swirl_centers = [(int(size * 0.35), int(size * 0.42)), (int(size * 0.72), int(size * 0.58))]
    palette = [
        (42, 92, 178),
        (78, 148, 212),
        (245, 204, 68),
        (252, 232, 128),
        (32, 134, 156),
        (24, 52, 124),
    ]
    for cx, cy in swirl_centers:
        for r in range(18, int(size * 0.46), 10):
            steps = max(16, int(r * 0.55))
            for k in range(steps):
                a0 = (2 * math.pi * k) / steps + rng.uniform(-0.08, 0.08)
                a1 = a0 + 0.32
                x0 = cx + int(r * math.cos(a0))
                y0 = cy + int(r * math.sin(a0))
                x1 = cx + int((r + 4) * math.cos(a1))
                y1 = cy + int((r + 4) * math.sin(a1))
                stroke_col = palette[(r // 10 + k) % len(palette)]
                draw.line([(x0, y0), (x1, y1)], fill=stroke_col, width=rng.randint(5, 9))

    # Radiant golden stars & crescent highlights
    stars = [(int(size * 0.18), int(size * 0.22), 26), (int(size * 0.82), int(size * 0.20), 32), (int(size * 0.54), int(size * 0.18), 20)]
    for sx, sy, sr in stars:
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(248, 198, 56))
        draw.ellipse([sx - sr // 2, sy - sr // 2, sx + sr // 2, sy + sr // 2], fill=(255, 244, 176))

    # Expressive directional brushstrokes across the canvas
    for _ in range(360):
        x = rng.randint(0, size - 1)
        y = rng.randint(0, size - 1)
        angle = 0.5 * math.sin(x * 0.025) + 0.4 * math.cos(y * 0.025)
        length = rng.randint(14, 30)
        x2 = x + int(length * math.cos(angle))
        y2 = y + int(length * math.sin(angle))
        col = rng.choice(palette)
        draw.line([(x, y), (x2, y2)], fill=col, width=rng.randint(3, 6))

    img = img.filter(ImageFilter.SMOOTH_MORE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def create_stained_glass_style(out_path: Path, size: int = 384, seed: int = 99) -> None:
    """Create a bold cubist stained-glass mosaic style image with rich chromatic contrast."""
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (28, 24, 32))
    draw = ImageDraw.Draw(img)

    palette = [
        (214, 58, 48),   # Crimson
        (242, 166, 38),  # Amber gold
        (34, 146, 134),  # Teal emerald
        (46, 88, 184),   # Cobalt blue
        (168, 62, 142),  # Magenta violet
        (244, 218, 118), # Warm cream
        (228, 108, 44),  # Tangerine
    ]

    grid = 7
    cell = size // grid
    pts = []
    for gy in range(grid + 1):
        row = []
        for gx in range(grid + 1):
            px = gx * cell + (0 if gx in (0, grid) else rng.randint(-cell // 3, cell // 3))
            py = gy * cell + (0 if gy in (0, grid) else rng.randint(-cell // 3, cell // 3))
            row.append((max(0, min(size, px)), max(0, min(size, py))))
        pts.append(row)

    for gy in range(grid):
        for gx in range(grid):
            p00 = pts[gy][gx]
            p10 = pts[gy][gx + 1]
            p11 = pts[gy + 1][gx + 1]
            p01 = pts[gy + 1][gx]
            if (gx + gy) % 2 == 0:
                tris = [[p00, p10, p11], [p00, p11, p01]]
            else:
                tris = [[p00, p10, p01], [p10, p11, p01]]
            for tri in tris:
                draw.polygon(tri, fill=rng.choice(palette), outline=(22, 20, 26))
                # Thick lead-line outline
                draw.line([tri[0], tri[1], tri[2], tri[0]], fill=(22, 20, 26), width=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def prepare_all_assets(data_dir: Path = TASK_DIR / "data") -> None:
    """Populate content and style directories for Task 5 experiments."""
    content_dir = data_dir / "content"
    style_dir = data_dir / "style"
    content_dir.mkdir(parents=True, exist_ok=True)
    style_dir.mkdir(parents=True, exist_ok=True)

    obs_src = WORKSPACE_TASK2 / "observatory_sunset.png"
    lgt_src = WORKSPACE_TASK2 / "aspect_1x1.png"

    obs_dst = content_dir / "observatory_mountain.png"
    lgt_dst = content_dir / "harbor_lighthouse.png"

    if obs_src.exists() and not obs_dst.exists():
        shutil.copy2(obs_src, obs_dst)
    if lgt_src.exists() and not lgt_dst.exists():
        shutil.copy2(lgt_src, lgt_dst)

    create_starry_impasto_style(style_dir / "starry_swirl_impasto.png")
    create_stained_glass_style(style_dir / "cubist_stained_glass.png")
    print(f"Prepared content & style assets in {data_dir}")


if __name__ == "__main__":
    prepare_all_assets()
