"""Greyscale version of every modern tile: data/tiles/{tile_id}/image_gray.tif (1 band, uint8, same grid).

Luminance with ITU-R BT.601 weights (0.299 R + 0.587 G + 0.114 B). The RGB image.tif is kept: the training
augmentation (hist_augment.py) re-derives grey from RGB with randomised channel weights, to cover the unknown
spectral response of the 1946 film; this fixed version is for evaluation and inspection.
Resumable (skips existing files).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio

from common import get_logger, load_config, p
from hist_stats import to_gray


def convert(d):
    out = d / "image_gray.tif"
    if out.exists():
        return
    with rasterio.open(d / "image.tif") as src:
        g = np.clip(np.round(to_gray(src.read())), 0, 255).astype(np.uint8)
        prof = src.profile
    prof.update(count=1, photometric="MINISBLACK")
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(g, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "make_gray")
    dirs = [d for d in sorted(p(cfg, "tiles").iterdir()) if (d / "meta.json").exists()]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(convert, dirs))
    log.info("greyscale written for %d tiles", len(dirs))


if __name__ == "__main__":
    main()
