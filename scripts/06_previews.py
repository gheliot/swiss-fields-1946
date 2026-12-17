"""Alignment check PNGs: [image | image + instance colours + outlines | semantic classes].

Usage: python 06_previews.py [--tiles ID ...]   (default: every tile with meta.json, capped by --max)
"""
import argparse
import json

import numpy as np
import rasterio
from PIL import Image, ImageDraw

from common import get_logger, load_config, p

SEM_COLORS = {0: (60, 60, 60), 1: (80, 200, 60), 2: (230, 40, 200), 255: (255, 255, 255)}


def render(tile_dir):
    rd = lambda n: rasterio.open(tile_dir / n).read()
    img = rd("image.tif").transpose(1, 2, 0).astype(np.float32)
    inst, sem, bnd = rd("instance.tif")[0], rd("semantic.tif")[0], rd("boundary.tif")[0].astype(bool)
    meta = json.loads((tile_dir / "meta.json").read_text())

    rng = np.random.default_rng(0)
    pal = rng.integers(40, 255, (inst.max() + 1, 3)).astype(np.float32)
    ov = img.copy()
    m = inst > 0
    ov[m] = 0.55 * img[m] + 0.45 * pal[inst[m]]
    ov[bnd] = (255, 255, 0)
    ov[sem == 255] = 0.5 * ov[sem == 255] + 0.5 * 255

    sc = np.zeros_like(img)
    for k, c in SEM_COLORS.items():
        sc[sem == k] = c
    sc[bnd] = (0, 0, 0)

    h, w = inst.shape
    canvas = Image.new("RGB", (3 * w + 20, h + 28), "white")
    for i, a in enumerate([img, ov, sc]):
        canvas.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (i * (w + 10), 28))
    txt = (f"{meta['tile_id']} {meta['canton']}  flight {meta['flight_years']}  label {meta['label_year']}  "
           f"gap {meta['year_gap']}  field {meta['field_frac']:.0%} hedge {meta['hedge_frac']:.1%} "
           f"nodata {meta['nodata_frac']:.0%}  n_inst {meta['n_instances']}   "
           f"[semantic: green=field magenta=hedge grey=ignore white=nodata]")
    ImageDraw.Draw(canvas).text((4, 8), txt, fill="black")
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--max", type=int, default=50)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "previews")
    root, out = p(cfg, "tiles"), p(cfg, "previews")
    out.mkdir(parents=True, exist_ok=True)
    ids = args.tiles or sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())[: args.max]
    for tid in ids:
        try:
            render(root / tid).save(out / f"{tid}.png")
        except Exception as e:
            log.error("FAILED %s: %r", tid, e)
    log.info("wrote %d previews to %s", len(ids), out)


if __name__ == "__main__":
    main()
