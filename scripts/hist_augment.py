"""Make a modern RGB tile look like SWISSIMAGE HIST 1946 (random, for training augmentation).

Calibrated on the 4000 paired tiles (modern 1 m vs 1946 1 m, same footprint), see hist_stats.py:
- resolution: 1946 carries ~1 m detail, no rescaling; at most light blur (best spectral fit: none,
  sigma 0.4-0.6 px almost as good)  -> blur sigma ~ U(0, blur_max) with probability p_blur
- grain: best fit = Gaussian noise std ~8 DN, spatially correlated (gaussian sigma ~0.5 px); per-tile
  noise varies a lot (Immerkaer sigma IQR 4.7-8.8)              -> std ~ U(grain_std), corr ~ U(grain_corr)
- tone: 1946 is brighter with lifted blacks (median p1 61 vs 23, p99 217 vs 179), similar contrast
                                    -> linear stretch of the image's p1/p99 onto a (p1, p99) pair drawn
                                       from real 1946 tiles at *train-split locations only*
                                       (tone_table(); 1946 is otherwise reserved for checking results), then gamma
- film spectral response unknown    -> RGB->grey weights drawn from a Dirichlet around BT.601 luma
- exposure differs between overlapping 1946 photos -> smooth multiplicative illumination field
- WMTS delivers JPEG                -> JPEG re-compression

Usage:
    aug = HistAugment(tone_table(tiles_dir, train_tile_ids))
    grey = aug(rgb_chw_uint8, rng)          # HxW uint8
Training feeds np.repeat(grey[None], 3, 0) to DINOv2 (3 identical channels, like the 1946 layer itself).
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

from hist_stats import LUMA

DEFAULTS = dict(
    luma_concentration=20.0,     # Dirichlet concentration around BT.601 weights (higher = closer to luma)
    gamma=(0.8, 1.25),
    p_blur=0.3, blur_max=0.8,
    grain_std=(5.0, 13.0), grain_corr=(0.3, 0.8),
    illum_amp=(0.0, 0.12), illum_cells=4,
    jpeg_quality=(85, 96),       # lower qualities wipe out the grain the 1946 tiles do keep
)


def tone_table(tiles_dir, tile_ids):
    """(n, 2) array of real 1946 per-tile (p1, p99), from the hist1946.json of the given tiles."""
    rows = [json.loads((Path(tiles_dir) / t / "hist1946.json").read_text()) for t in tile_ids]
    return np.array([[r["p1"], r["p99"]] for r in rows if r["valid_frac"] > 0.99], np.float32)


class HistAugment:
    def __init__(self, tone, **params):
        self.tone = np.asarray(tone, np.float32)    # (n_tiles, 2): real 1946 per-tile p1, p99
        self.p = {**DEFAULTS, **params}

    def __call__(self, rgb, rng):
        p = self.p
        w = rng.dirichlet(LUMA * p["luma_concentration"])
        g = np.tensordot(w.astype(np.float32), rgb.astype(np.float32), axes=1)

        # tone: map this image's p1/p99 onto a real 1946 tile's p1/p99, then gamma
        lo, hi = np.percentile(g, [1, 99])
        t_lo, t_hi = self.tone[rng.integers(len(self.tone))]
        g = (g - lo) / max(hi - lo, 1.0)
        g = np.clip(g, 0, None) ** rng.uniform(*p["gamma"])
        g = t_lo + g * (t_hi - t_lo)

        # exposure variation: smooth multiplicative field
        amp = rng.uniform(*p["illum_amp"])
        if amp > 0:
            c = p["illum_cells"]
            field = zoom(rng.uniform(-1, 1, (c, c)), g.shape[0] / c, order=3)[: g.shape[0], : g.shape[1]]
            g = g * (1 + amp * field)

        if rng.random() < p["p_blur"]:
            g = gaussian_filter(g, rng.uniform(0, p["blur_max"]))

        n = rng.standard_normal(g.shape).astype(np.float32)
        n = gaussian_filter(n, rng.uniform(*p["grain_corr"]))
        g = g + n / n.std() * rng.uniform(*p["grain_std"])

        g = np.clip(np.round(g), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(g).save(buf, "JPEG", quality=int(rng.integers(*p["jpeg_quality"])))
        return np.array(Image.open(buf))
