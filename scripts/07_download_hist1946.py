"""1946 twin of every tile: SWISSIMAGE HIST 1946 (B/W, 1 m) cropped to the exact tile footprint.

Source: swisstopo WMTS layer ch.swisstopo.swissimage-product_1946, matrix set 2056_25, level 25 = 1 m/px,
256 px JPEG tiles, origin (2420000, 1350000). Our tile corners are whole metres, so the 1 m pixel grids
coincide and the crop is exact (no resampling). The layer is greyscale stored as 3 identical channels;
we keep one. Missing WMTS tiles (outside the 1946 coverage) are written as masked pixels (GDAL mask band).

Writes data/tiles/{tile_id}/hist1946.tif (+ hist1946.json with coverage stats; written last -> resumable).
Usage: python 07_download_hist1946.py [--limit N] [--tiles ID ...]
"""
import argparse
import io
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import rasterio
import requests
from PIL import Image
from rasterio.transform import from_origin

from common import _session, get_logger, load_config, p


def fetch_wmts(col, row, cfg):
    h = cfg["hist1946"]
    url = h["url"].format(col=col, row=row)
    d = cfg["download"]
    for attempt in range(d["retries"]):
        try:
            r = _session.get(url, timeout=d["timeout_s"])
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))[..., 0]
            raise requests.HTTPError(f"HTTP {r.status_code}")
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == d["retries"] - 1:
                raise
            time.sleep(d["backoff_s"] * 2 ** attempt)


def build(row, cfg):
    h, t = cfg["hist1946"], cfg["tiling"]
    out = p(cfg, "tiles") / row.tile_id
    if (out / "hist1946.json").exists():
        return "skipped"
    ox, oy, ts = h["origin"][0], h["origin"][1], h["tile_px"]
    size = t["tile_size_px"]
    # pixel offsets of the tile inside the WMTS level-25 grid (1 m pixels)
    px0, py0 = int(round(row.minx - ox)), int(round(oy - row.maxy))
    c0, r0 = px0 // ts, py0 // ts
    c1, r1 = (px0 + size - 1) // ts, (py0 + size - 1) // ts
    mosaic = np.zeros(((r1 - r0 + 1) * ts, (c1 - c0 + 1) * ts), np.uint8)
    valid = np.zeros_like(mosaic, bool)
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            a = fetch_wmts(c, r, cfg)
            if a is not None:
                sl = np.s_[(r - r0) * ts:(r - r0 + 1) * ts, (c - c0) * ts:(c - c0 + 1) * ts]
                mosaic[sl], valid[sl] = a, True
    ys, xs = py0 - r0 * ts, px0 - c0 * ts
    img = mosaic[ys:ys + size, xs:xs + size]
    msk = valid[ys:ys + size, xs:xs + size]

    transform = from_origin(row.minx, row.maxy, t["resolution_m"], t["resolution_m"])
    prof = dict(driver="GTiff", width=size, height=size, count=1, dtype="uint8", crs=cfg["crs"],
                transform=transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(out / "hist1946.tif", "w", **prof) as dst:
            dst.write(img, 1)
            dst.write_mask(msk.astype(np.uint8) * 255)
    v = img[msk]
    meta = dict(valid_frac=round(float(msk.mean()), 4),
                mean=round(float(v.mean()), 2) if v.size else None,
                std=round(float(v.std()), 2) if v.size else None,
                p1=int(np.percentile(v, 1)) if v.size else None, p99=int(np.percentile(v, 99)) if v.size else None,
                wmts_tiles=[c1 - c0 + 1, r1 - r0 + 1])
    (out / "hist1946.json").write_text(json.dumps(meta))
    return "ok" if msk.all() else "partial" if msk.any() else "empty"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tiles", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "hist1946")
    tiles = pd.read_csv(p(cfg, "sampled")).sort_values("sample_order")
    tiles = tiles[[(p(cfg, "tiles") / t / "meta.json").exists() for t in tiles.tile_id]]
    if args.tiles:
        tiles = tiles[tiles.tile_id.isin(args.tiles)]
    if args.limit:
        tiles = tiles.head(args.limit)

    status = Counter()
    with ThreadPoolExecutor(cfg["download"]["max_workers"]) as ex:
        futs = {ex.submit(build, r, cfg): r.tile_id for r in tiles.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                status[f.result()] += 1
            except Exception as e:
                status["failed"] += 1
                log.error("FAILED %s: %r", futs[f], e)
            if i % 200 == 0:
                log.info("%d/%d %s", i, len(tiles), dict(status))
    log.info("done %d tiles: %s", len(tiles), dict(status))


if __name__ == "__main__":
    main()
