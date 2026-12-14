"""Run Neural Style Transfer experiments and export visual comparison grids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from PIL import Image

from prepare_styles import prepare_all_assets
from style_transfer import make_comparison_row, run_style_transfer

TASK_DIR = Path(__file__).resolve().parent.parent


def stack_rows(rows: List[Image.Image], padding: int = 10) -> Image.Image:
    """Stack horizontal comparison strips vertically into one summary sheet."""
    max_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + (len(rows) - 1) * padding
    canvas = Image.new("RGB", (max_w, total_h), color=(18, 22, 30))
    y = 0
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height + padding
    return canvas


def main(args: argparse.Namespace) -> None:
    prepare_all_assets(TASK_DIR / "data")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairings = [
        {
            "name": "observatory_x_starry_impasto",
            "content": TASK_DIR / "data" / "content" / "observatory_mountain.png",
            "style": TASK_DIR / "data" / "style" / "starry_swirl_impasto.png",
            "output": args.out_dir / "stylized_observatory.png",
            "style_weight": args.style_weight,
        },
        {
            "name": "lighthouse_x_stained_glass",
            "content": TASK_DIR / "data" / "content" / "harbor_lighthouse.png",
            "style": TASK_DIR / "data" / "style" / "cubist_stained_glass.png",
            "output": args.out_dir / "stylized_lighthouse.png",
            "style_weight": args.style_weight,
        },
    ]

    comparison_rows: List[Image.Image] = []
    progression_rows: List[Image.Image] = []
    metrics_records: List[Dict[str, object]] = []

    snap_steps = (0, 60, 140, args.steps)
    for pair in pairings:
        print(f"\n=== Running Style Transfer: {pair['name']} ===", flush=True)
        res = run_style_transfer(
            content_path=pair["content"],
            style_path=pair["style"],
            output_path=pair["output"],
            max_size=args.max_size,
            steps=args.steps,
            lr=args.lr,
            content_weight=args.content_weight,
            style_weight=float(pair["style_weight"]),
            tv_weight=args.tv_weight,
            snapshot_steps=snap_steps,
        )

        comparison_rows.append(
            make_comparison_row(
                [res["content_pil"], res["style_pil"], res["final_pil"]],
                [
                    f"Content ({pair['content'].stem})",
                    f"Style ({pair['style'].stem})",
                    f"Stylized Output ({args.steps} steps)",
                ],
            )
        )

        prog_imgs = [res["snapshots"][s] for s in snap_steps]
        prog_titles = [f"Step {s}" for s in snap_steps]
        progression_rows.append(make_comparison_row(prog_imgs, prog_titles))

        metrics_records.append(
            {
                "name": pair["name"],
                "content": res["content_path"],
                "style": res["style_path"],
                "output": res["output_path"],
                "resolution": res["resolution"],
                "steps": res["steps"],
                "lr": res["lr"],
                "content_weight": res["content_weight"],
                "style_weight": res["style_weight"],
                "tv_weight": res["tv_weight"],
                "seconds": res["seconds"],
                "final_losses": res["final_losses"],
                "history": res["history"],
            }
        )

    stack_rows(comparison_rows).save(args.out_dir / "style_transfer_comparison.png")
    stack_rows(progression_rows).save(args.out_dir / "style_transfer_progression.png")

    metrics_path = args.out_dir / "style_transfer_metrics.json"
    metrics_path.write_text(json.dumps({"experiments": metrics_records}, indent=2), encoding="utf-8")
    print(f"\nSaved comparison grids & metrics to: {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Task 5 Neural Style Transfer experiments.")
    parser.add_argument("--out-dir", type=Path, default=TASK_DIR / "outputs")
    parser.add_argument("--max-size", type=int, default=288)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e5)
    parser.add_argument("--tv-weight", type=float, default=10.0)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
