"""Visual check of the 1946 augmentation: [RGB | grey | augmented x2 | real 1946 (+2025 outlines)] per tile.

Usage: python 09_hist_previews.py [--n 12] [--tiles ID ...]   -> data/hist1946_previews/{tile_id}.png
"""
import argparse

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw

from common import get_logger, load_config, p
from hist_augment import HistAugment, tone_table
from hist_stats import to_gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--tiles", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "hist_previews")
    out = cfg["_root"] / "data/hist1946_previews"
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(p(cfg, "index_csv"))
    aug = HistAugment(tone_table(p(cfg, "tiles"), idx.tile_id[idx.split == "train"]))
    rng = np.random.default_rng(0)

    ids = args.tiles or list(idx.sample(args.n, random_state=0).tile_id)
    for tid in ids:
        d = p(cfg, "tiles") / tid
        rgb = rasterio.open(d / "image.tif").read()
        h = rasterio.open(d / "hist1946.tif").read(1)
        b = rasterio.open(d / "boundary.tif").read(1).astype(bool)
        h_ol = np.stack([h] * 3, -1)
        h_ol[b] = (255, 255, 0)
        g3 = lambda a: np.stack([np.clip(a, 0, 255).astype(np.uint8)] * 3, -1)
        panels = [rgb.transpose(1, 2, 0), g3(to_gray(rgb)), g3(aug(rgb, rng)), g3(aug(rgb, rng)), g3(h), h_ol]
        names = ["modern RGB", "grey (BT.601)", "augmented #1", "augmented #2", "real 1946", "1946 + 2025 outlines"]
        s = rgb.shape[1]
        canvas = Image.new("RGB", (len(panels) * (s + 8), s + 22), "white")
        dr = ImageDraw.Draw(canvas)
        for i, (a, n) in enumerate(zip(panels, names)):
            canvas.paste(Image.fromarray(a), (i * (s + 8), 22))
            dr.text((i * (s + 8) + 4, 5), f"{n}   {tid}" if i == 0 else n, fill="black")
        canvas.save(out / f"{tid}.png")
    log.info("wrote %d previews to %s", len(ids), out)


if __name__ == "__main__":
    main()
