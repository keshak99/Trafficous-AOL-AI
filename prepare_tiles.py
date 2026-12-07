"""
prepare_tiles.py
Cut tile images from full-size labeled screenshots so the CNN has
many small samples to train on.

Usage:
  python prepare_tiles.py --src_dir screenshots --out_dir data --tile 64 --stride 32

src_dir layout:
  screenshots/
    3-way/      ← full screenshots labeled 3-way
    4-way/
    no-intersection/

Output:
  data/
    3-way/      ← many 64×64 tiles cut from each screenshot
    4-way/
    no-intersection/
"""

import argparse
import os
from pathlib import Path
from PIL import Image

CLASS_NAMES = ["3-way", "4-way", "no-intersection"]

def cut_tiles(src_dir: str, out_dir: str, tile_size: int, stride: int):
    total = 0
    for cls in CLASS_NAMES:
        in_cls  = Path(src_dir) / cls
        out_cls = Path(out_dir) / cls
        out_cls.mkdir(parents=True, exist_ok=True)

        if not in_cls.is_dir():
            print(f"[skip] {in_cls} not found")
            continue

        for img_path in sorted(in_cls.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            img  = Image.open(img_path).convert("RGB")
            W, H = img.size
            idx  = 0
            y    = 0
            while y + tile_size <= H:
                x = 0
                while x + tile_size <= W:
                    tile = img.crop((x, y, x + tile_size, y + tile_size))
                    out_name = f"{img_path.stem}_{idx:04d}.png"
                    tile.save(out_cls / out_name)
                    idx += 1
                    total += 1
                    x += stride
                y += stride
            print(f"  {cls}/{img_path.name}: {idx} tiles")

    print(f"\nTotal tiles: {total}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir",   default="screenshots")
    parser.add_argument("--out_dir",   default="data")
    parser.add_argument("--tile",      type=int, default=64)
    parser.add_argument("--stride",    type=int, default=32)
    args = parser.parse_args()
    cut_tiles(args.src_dir, args.out_dir, args.tile, args.stride)
