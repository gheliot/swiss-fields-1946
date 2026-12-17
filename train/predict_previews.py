"""Segment ~15 test tiles with a trained model, on the real 1946 image and on today's greyscale image.

  python predict_previews.py --ckpt output/dinov2_base_hist/best.pt --n 15 [--out DIR] [--tiles ID ...]

Writes to DIR (default <run>/segmented_1946/):
  {tile_id}.png          row 1: 1946 image | predicted fields on 1946 | predicted instances (random colours)
                         row 2: modern grey | predicted fields on modern | 2025 reference parcels (labels)
  {tile_id}_1946_pred.tif   predicted instance map on 1946 (uint16, LV95 georeferenced, 0 = no field)
  predictions.csv        per tile: number of predicted fields/hedges on 1946 and on modern
  README.txt             how to read the images
Tiles are drawn from the test split, spread over cantons and tile types (fixed seed).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from PIL import Image, ImageDraw

from fields_data import read_index, to_pixel_values
from fields_post import postprocess
from train_instance import cfg_classes, load_model

ROOT = Path(__file__).resolve().parent.parent

README = """Segmented fields — visual check of the model on 1946 imagery
==============================================================
Model: {ckpt} (epoch {epoch}; trained on modern SWISSIMAGE tiles turned into 1946-style greyscale only).
Tiles: {n} tiles from the TEST split (never seen in training), 512 m x 512 m at 1 m/px, LV95.

Each PNG has two rows:
  Row 1 (1946)   left: SWISSIMAGE HIST 1946 input
                 middle: predicted parcels on the 1946 image (yellow outlines; green = field, magenta = hedge)
                 right: predicted instances, one random colour per parcel
  Row 2 (today)  left: modern image converted to greyscale (same place)
                 middle: predicted parcels on the modern image
                 right: 2025 reference parcels from the agricultural land-use data (what the model was trained to find)
The 2025 reference parcels are NOT the truth for 1946: the landscape changed (land consolidation, building).
Row 2 tells you how good the model is where we know the answer; row 1 is the actual 1946 result.

{tile_id}_1946_pred.tif: predicted parcels on 1946 as a georeferenced instance map (0 = no parcel) for QGIS.
"""


def paint_instances(inst, seed=0):
    pal = np.random.default_rng(seed).integers(40, 255, (int(inst.max()) + 1, 3)).astype(np.uint8)
    pal[0] = 0
    return pal[inst]


def outline(inst):
    b = np.zeros(inst.shape, bool)
    b[:, :-1] |= inst[:, :-1] != inst[:, 1:]
    b[:-1, :] |= inst[:-1, :] != inst[1:, :]
    return b


def overlay(grey, inst, info):
    rgb = np.stack([grey] * 3, -1).astype(np.float32)
    cls = np.zeros(int(inst.max()) + 1, np.int64) - 1
    for d in info:
        cls[d["id"]] = d["class_id"]
    c = cls[inst]
    rgb[c == 0] = 0.7 * rgb[c == 0] + 0.3 * np.array([60, 200, 60])
    rgb[c == 1] = 0.5 * rgb[c == 1] + 0.5 * np.array([230, 40, 200])
    rgb[outline(inst) & (inst > 0)] = (255, 230, 0)
    return rgb.clip(0, 255).astype(np.uint8)


def pick_tiles(n, seed=0, exclude=()):
    idx = read_index(ROOT, "test")
    idx = idx[~idx.tile_id.isin(set(exclude))]
    low = idx[idx.tile_type == "low_field"].sample(min(2, n), random_state=seed)
    rest = idx[idx.tile_type == "field"]
    per = rest.groupby("canton", group_keys=False).apply(
        lambda g: g.sample(min(len(g), max(1, round((n - len(low)) * len(g) / len(rest)))), random_state=seed))
    return list(pd.concat([per, low]).tile_id)[:n]


@torch.no_grad()
def predict(model, grey, device, size, coarse=None):
    out = model(pixel_values=to_pixel_values(grey, size)[None].to(device))
    return postprocess(out.class_queries_logits[0], out.masks_queries_logits[0], grey.shape[0], coarse=coarse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--tiles", nargs="*")
    ap.add_argument("--out")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    size = ck["config"]["image_size"]
    coarse = cfg_classes(ck["config"])["coarse"]
    out = Path(args.out) if args.out else Path(args.ckpt).parent / "segmented_1946"
    out.mkdir(parents=True, exist_ok=True)
    tiles = args.tiles or pick_tiles(args.n)
    idx = read_index(ROOT).set_index("tile_id")

    rows = []
    for tid in tiles:
        d = ROOT / "data/tiles" / tid
        src46 = rasterio.open(d / "hist1946.tif")
        h = src46.read(1)
        g = rasterio.open(d / "image_gray.tif").read(1)
        gt = rasterio.open(d / "instance.tif").read(1)
        sem = rasterio.open(d / "semantic.tif").read(1)
        p46, i46 = predict(model, h, device, size, coarse)
        pm, im = predict(model, g, device, size, coarse)
        gt_info = [dict(id=int(k), class_id=int(sem[gt == k][0]) - 1) for k in np.unique(gt) if k > 0]

        s = h.shape[0]
        panels = [[np.stack([h] * 3, -1), overlay(h, p46, i46), paint_instances(p46)],
                  [np.stack([g] * 3, -1), overlay(g, pm, im), overlay(g, gt, gt_info)]]
        titles = [["1946 input", f"1946 prediction ({len(i46)} parcels)", "1946 predicted instances"],
                  ["today (grey)", f"today prediction ({len(im)} parcels)", f"2025 reference parcels ({len(gt_info)})"]]
        canvas = Image.new("RGB", (3 * s + 16, 2 * (s + 20) + 4), "white")
        dr = ImageDraw.Draw(canvas)
        for r in range(2):
            for c in range(3):
                x, y = c * (s + 8), r * (s + 22)
                canvas.paste(Image.fromarray(panels[r][c]), (x, y + 18))
                dr.text((x + 3, y + 4), titles[r][c] + (f"   {tid} ({idx.canton[tid]})" if r == c == 0 else ""),
                        fill="black")
        canvas.save(out / f"{tid}.png")

        prof = src46.profile
        prof.update(dtype="uint16", count=1, nodata=0, photometric="MINISBLACK")
        prof.pop("photometric", None)
        with rasterio.open(out / f"{tid}_1946_pred.tif", "w", **prof) as dst:
            dst.write(p46, 1)
        rows.append(dict(tile_id=tid, canton=idx.canton[tid], tile_type=idx.tile_type[tid],
                         fields_1946=sum(d["class_id"] == 0 for d in i46), hedges_1946=sum(d["class_id"] == 1 for d in i46),
                         fields_today=sum(d["class_id"] == 0 for d in im), hedges_today=sum(d["class_id"] == 1 for d in im),
                         reference_2025=len(gt_info)))
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    (out / "README.txt").write_text(README.format(ckpt=Path(args.ckpt).name, epoch=ck["epoch"], n=len(tiles),
                                                  tile_id="{tile_id}"))
    print(f"wrote {len(tiles)} tiles to {out}")


if __name__ == "__main__":
    main()
