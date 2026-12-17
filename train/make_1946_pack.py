"""Annotation pack: 10 fresh test tiles of 1946 with the model's prediction, to be hand-corrected into reference masks.

  python make_1946_pack.py --ckpt output/dinov2_base_hist/best.pt [--n 10] [--out ../data/hist1946_gt]

Tiles: test split, excluding the tiles already shown in <run>/segmented_1946/, spread over cantons + 2 low_field.
Per tile: {tid}_1946.png / .tif (input), {tid}_pred.png (model prediction in the mask format = file to correct),
{tid}_overlay.png, {tid}_ref2025.png; plus README.md (the mask spec) and tiles.csv.
Existing {tid}_mask.png files (the corrected masks) are never touched.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from PIL import Image

from fields_data import read_index
from mask_png import instances_to_rgb
from predict_previews import outline, overlay, pick_tiles, predict
from train_instance import ROOT, cfg_classes, load_model

README = """# 1946 reference masks: what we need

{n} tiles of the 1946 aerial mosaic (SWISSIMAGE HIST 1946), each 512 m x 512 m at 1 m/px (512 x 512 pixels), from the
**test** split (the model never saw these places during training). For each tile we need one hand-corrected
mask of the agricultural parcels **as they were in 1946**. The masks are used to measure how well the
models work on real 1946 images (`train/eval_1946.py`).

## Files per tile

| file | what it is |
|---|---|
| `<tile>_1946.png` | the 1946 image (what you look at) |
| `<tile>_1946.tif` | the same image, georeferenced (LV95), if you prefer QGIS |
| `<tile>_pred.png` | **the model's prediction, already in the mask format: start from this file** |
| `<tile>_overlay.png` | the prediction outlined in yellow on the 1946 image (green = field, magenta = hedge), for quick viewing |
| `<tile>_ref2025.png` | the 2025 declared parcels on today's image. Context only: the landscape changed a lot (land consolidation, building), so this is **not** the answer for 1946 |
| **`<tile>_mask.png`** | **what you produce** |

## The mask format (`<tile>_mask.png`)

- PNG, **512 x 512 pixels, RGB**, pixel-aligned with `<tile>_1946.png` (no crop, no resize, no rotation).
- Flat colours only. **Turn off antialiasing / soft brushes / feathering**: every pixel must be exactly one of the colours below.
- Colours:

| colour | RGB | meaning |
|---|---|---|
| black | `0, 0, 0` | not a field and not a hedge (buildings, roads, farmyards, forest, orchards, water, ...) |
| magenta | `255, 0, 255` | hedge / field grove (linear woody strip between fields). Each separate (touching) magenta blob counts as one hedge |
| white | `255, 255, 255` | **uncertain**: you cannot tell. These pixels are left out of the evaluation, so use this instead of guessing |
| any other colour | anything else | **one field parcel**. Use a different colour for every parcel of the tile. Two parcels must never share a colour, even if they don't touch |

Regions smaller than 10 pixels are treated as paint strays and ignored.

## What counts as one parcel in 1946

- A parcel is a **cultivated unit you can see**: an area with a uniform crop / tone / texture / furrow direction,
  bounded by a visible change (different crop or tone, path, ditch, hedge, furrow direction).
- Two adjacent areas with **no visible line between them** (e.g. meadow next to meadow) are **one** parcel.
- Narrow strips are parcels too: 1946 fields are often long and thin (before land consolidation). Separate them when
  the boundary is visible.
- Meadows and pastures count as fields. Orchards (rows of trees), vineyards, forest, gardens next to houses and
  farmyards are black.
- Parcels are cut at the tile edge; just paint the part inside the tile.

## How to do it

1. Copy `<tile>_pred.png` to `<tile>_mask.png`.
2. Open it in a paint program (GIMP, Krita, Photoshop...), with `<tile>_1946.png` as a layer underneath (set the
   mask layer to ~50 % opacity while you work; export at 100 %).
3. Correct: delete false parcels (paint black), merge parcels (paint one with the other's colour), split parcels
   (paint part of it in a new colour), draw missed parcels (new colour), fix boundaries.
4. Export as PNG, RGB, 512 x 512, with the name `<tile>_mask.png` in this folder.

Use the pencil tool (hard edge) and the bucket fill with threshold 0. In GIMP: Image > Mode > RGB, then
File > Export As > PNG.

Check: `python train/eval_1946.py --ckpt <checkpoint>` reads all `*_mask.png` files present here and reports
dropped stray regions.

## Tiles

{table}

Prediction made with `{ckpt}` (epoch {epoch}).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "data/hist1946_gt"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    coarse = cfg_classes(ck["config"])["coarse"]
    size = ck["config"]["image_size"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    shown = Path(args.ckpt).parent / "segmented_1946/predictions.csv"
    exclude = list(pd.read_csv(shown).tile_id) if shown.exists() else []
    tiles = pick_tiles(args.n, seed=args.seed, exclude=exclude)
    assert len(tiles) == args.n, f"picked {len(tiles)} tiles, wanted {args.n}"
    idx = read_index(ROOT).set_index("tile_id")

    rows = []
    for tid in tiles:
        d = ROOT / "data/tiles" / tid
        h = rasterio.open(d / "hist1946.tif").read(1)
        g = rasterio.open(d / "image_gray.tif").read(1)
        gt = rasterio.open(d / "instance.tif").read(1)
        sem = rasterio.open(d / "semantic.tif").read(1)
        pred, info = predict(model, h, device, size, coarse)
        Image.fromarray(h).save(out / f"{tid}_1946.png")
        shutil.copy(d / "hist1946.tif", out / f"{tid}_1946.tif")
        Image.fromarray(instances_to_rgb(pred, info)).save(out / f"{tid}_pred.png")
        Image.fromarray(overlay(h, pred, info)).save(out / f"{tid}_overlay.png")
        gt_info = [dict(id=int(k), class_id=int(sem[gt == k][0]) - 1) for k in np.unique(gt) if k > 0]
        ref = overlay(g, gt, gt_info)
        Image.fromarray(ref).save(out / f"{tid}_ref2025.png")
        rows.append(dict(tile_id=tid, canton=idx.canton[tid], tile_type=idx.tile_type[tid],
                         pred_fields=sum(x["class_id"] == 0 for x in info),
                         pred_hedges=sum(x["class_id"] == 1 for x in info),
                         mask_done=(out / f"{tid}_mask.png").exists()))
    df = pd.DataFrame(rows)
    df.to_csv(out / "tiles.csv", index=False)
    table = "| tile | canton | type | predicted fields | predicted hedges |\n|---|---|---|---|---|\n" + "\n".join(
        f"| `{r.tile_id}` | {r.canton} | {r.tile_type} | {r.pred_fields} | {r.pred_hedges} |" for r in df.itertuples())
    (out / "README.md").write_text(README.format(n=len(tiles), table=table, ckpt=args.ckpt, epoch=ck["epoch"]))
    print(df.to_string())


if __name__ == "__main__":
    main()
