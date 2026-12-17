# 1946 reference masks: what we need

10 tiles of the 1946 aerial mosaic (SWISSIMAGE HIST 1946), each 512 m x 512 m at 1 m/px (512 x 512 pixels), from the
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

| tile | canton | type | predicted fields | predicted hedges |
|---|---|---|---|---|
| `2646912_1259952` | AG | field | 47 | 2 |
| `2653568_1254832` | AG | field | 63 | 4 |
| `2584960_1136048` | BE | field | 14 | 0 |
| `2620800_1167792` | BE | field | 43 | 4 |
| `2620800_1161136` | BE | field | 17 | 0 |
| `2621824_1213872` | BE | field | 39 | 1 |
| `2592128_1191856` | FR | field | 48 | 0 |
| `2701184_1270704` | ZH | field | 42 | 1 |
| `2585984_1138608` | BE | low_field | 12 | 0 |
| `2612096_1156528` | BE | low_field | 18 | 0 |

Prediction made with `output/dinov2_base_hist/best.pt` (epoch 20).
