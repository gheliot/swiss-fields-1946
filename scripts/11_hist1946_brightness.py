"""Mean, median and std of the brightness (8-bit grey value): real 1946 tiles vs modified modern tiles.

  python scripts/11_hist1946_brightness.py

1946      = hist1946.tif
modified  = modern image.tif after the 1946-style augmentation, exactly as the model sees it in hist_fixed mode
            (HistAugment with the train-split tone table, seeded by tile id; train-time hist_aug draws the same
            augmentation with a fresh seed each epoch)
Prints pooled stats (all pixels of all tiles) and per-tile stats; writes data/brightness/tiles.csv.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from hist_augment import HistAugment, tone_table  # noqa: E402

OUT = ROOT / "data/brightness"


def stats(h):
    """Mean, median, std from a 256-bin histogram of grey values."""
    v = np.arange(256)
    n = h.sum()
    mean = (h * v).sum() / n
    median = int(np.searchsorted(np.cumsum(h) / n, 0.5))
    std = np.sqrt((h * (v - mean) ** 2).sum() / n)
    return dict(mean=mean, median=median, std=std)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ROOT / "data/index.csv")
    tiles = ROOT / "data/tiles"
    aug = HistAugment(tone_table(tiles, idx.loc[idx.split == "train", "tile_id"]))
    rows, pooled = [], {"1946": np.zeros(256), "modified": np.zeros(256)}
    for i, r in enumerate(idx.itertuples()):
        imgs = {"1946": rasterio.open(tiles / r.tile_id / "hist1946.tif").read(1),
                "modified": aug(rasterio.open(tiles / r.tile_id / "image.tif").read(),
                                np.random.default_rng(zlib.crc32(r.tile_id.encode())))}
        row = dict(tile_id=r.tile_id, split=r.split)
        for k, a in imgs.items():
            h = np.bincount(a.ravel(), minlength=256).astype(np.float64)
            pooled[k] += h
            row.update({f"{k}_{s}": v for s, v in stats(h).items()})
        rows.append(row)
        if i % 500 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tiles.csv", index=False)
    print("pooled pixels:")
    print(pd.DataFrame({k: stats(h) for k, h in pooled.items()}).round(2).to_string())
    cols = [f"{k}_{s}" for s in ("mean", "median", "std") for k in ("1946", "modified")]
    print("per tile:")
    print(df[cols].describe().round(2).to_string())
    print("per tile, by split (average):")
    print(df.groupby("split")[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
