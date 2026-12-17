"""Per-tile image statistics of modern grey, HistAugment and real 1946 tiles (for the report's boxplot figure).

  python image_stats.py [--workers 32]

For every one of the 4000 tiles, three images of the same footprint:
  grey       modern BT.601 greyscale (data/tiles/<id>/image_gray.tif)
  histaug    HistAugment of the modern RGB tile, seeded by tile id exactly as the fixed val/test input (hist_fixed)
  1946       SWISSIMAGE HIST 1946 (hist1946.tif)
Statistics (scripts/hist_stats.py): mean grey level, 1st / 99th percentile (black / white level), Immerkaer noise
sigma (grain), and for grey and histaug the RMSE between their log10 radial power spectrum and the one of the
1946 twin (how far the texture / sharpness is from 1946, 0 = identical spectrum).
Writes output/image_stats.csv (one row per tile and image type).
"""
import argparse
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import rasterio

from train_instance import HERE, ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from hist_augment import HistAugment, tone_table  # noqa: E402
from hist_stats import intensity_stats, noise_sigma, radial_spectrum  # noqa: E402

AUG = None


def init():
    global AUG
    from fields_data import read_index
    AUG = HistAugment(tone_table(ROOT / "data/tiles", read_index(ROOT, "train").tile_id))


def log_spec(img):
    f, p = radial_spectrum(img)
    return np.log10(p[1:] + 1e-12)          # drop the DC bin


def one(row):
    tid, split = row
    d = ROOT / "data/tiles" / tid
    rgb = rasterio.open(d / "image.tif").read()
    imgs = {"grey": rasterio.open(d / "image_gray.tif").read(1),
            "histaug": AUG(rgb, np.random.default_rng(zlib.crc32(tid.encode()))),
            "1946": rasterio.open(d / "hist1946.tif").read(1)}
    ref = log_spec(imgs["1946"])
    out = []
    for k, im in imgs.items():
        s = intensity_stats(im)
        r = dict(tile_id=tid, split=split, image=k, mean=s["mean"], p1=s["p1"], p99=s["p99"], noise=noise_sigma(im))
        if k != "1946":
            r["spec_rmse"] = float(np.sqrt(np.mean((log_spec(im) - ref) ** 2)))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    idx = pd.read_csv(ROOT / "data/index.csv")
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init) as ex:
        for r in ex.map(one, zip(idx.tile_id, idx.split), chunksize=16):
            rows += r
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "output/image_stats.csv", index=False)
    print(df.groupby("image")[["mean", "p1", "p99", "noise", "spec_rmse"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
