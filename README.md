# Segmenting 1946 Swiss agricultural parcels with a model trained only on modern imagery

Code for our EPFL CS-433 (Machine Learning) project 2 / ML4Science report (`Final_Report/report.tex`).
We train an instance-segmentation model (frozen DINOv2 + Mask2Former, one field parcel = one instance) on modern
SWISSIMAGE orthophotos labelled with the farmers' declared parcels (LWB Nutzungsflächen), and apply it to the 1946
black-and-white aerial mosaic SWISSIMAGE HIST, for which no labels exist. The key component is **HistAugment**, a
calibrated augmentation that turns modern RGB tiles into random "1946-looking" greyscale images during training.

## Quick start: check the results without training

[`demo.ipynb`](demo.ipynb) (run from the repository root after the Setup below; ~1 min on a CPU, saved with its
outputs) uses only files in this repository: it loads the final model from `checkpoints/`, reproduces its scores on
the 10 hand-corrected 1946 tiles (default and val-tuned post-processing), recomputes Table II with the bootstrap
CIs from the cached per-tile IoU matrices, and shows HistAugment next to a real 1946 tile. The first run downloads
the frozen DINOv2 / Mask2Former weights from the HuggingFace Hub.

## Repository layout

| path | content |
|---|---|
| `config.yaml`, `label_mapping.yaml`, `lnf8_mapping.yaml` | dataset configuration and LWB code -> class mappings |
| `scripts/01-10_*.py` | dataset pipeline: download labels/imagery/1946 tiles, sample, rasterize, split (all automatic) |
| `scripts/hist_augment.py`, `hist_stats.py` | HistAugment (1946-style augmentation) and its calibration statistics |
| `scripts/11_*.py`, `12_*.py` | brightness check and DDColor colorization side experiments |
| `train/model.py` | frozen DINOv2 + adapter + Mask2Former (HuggingFace) |
| `train/fields_data.py`, `fields_post.py` | dataset / input modes, post-processing, metrics (F1, PQ, field IoU) |
| `train/train_instance.py` | training loop (+ curriculum sampler); `difficulty.py` curriculum scores |
| `train/eval_*.py`, `iou_curve.py`, `report_stats.py`, `report_figures.py` | evaluation, bootstrap CIs, report figures |
| `train/tune_postproc.py` | grid search of the post-processing hyper-parameters on val |
| `train/image_stats.py` | per-tile grey level / black & white level / grain of modern grey, HistAugment and 1946 (boxplot figure) |
| `train/run_*.sh` | one launcher per experiment (train -> evaluate) |
| `train/output/<run>/` | config, per-epoch metrics, logs and evaluation JSON/CSV of every run in the report |
| `demo.ipynb`, `data/demo/` | quick reproduction notebook; one modern tile and the train-split 1946 tone table it needs |
| `data/hist1946_gt/` | **our 10 hand-corrected 1946 reference masks** (+ annotation guide `README.md`) |
| `data/index.csv`, `summary.md`, `difficulty.csv` | tile index with split, dataset summary, curriculum scores |
| `Final_Report/` | report source and figures |

## Setup

```bash
conda create -n swissfields python=3.11 && conda activate swissfields
pip install -r requirements.txt
export PY=python            # all launchers use $PY
```
Pretrained weights (`facebook/dinov2-base`, `facebook/mask2former-swin-small-coco-instance`) are downloaded from the
HuggingFace Hub on first use. One GPU with >= 12 GB is enough (we used Quadro RTX 8000, ~1 s/step, ~3.5 h per run).

## Reproducing the report

1. **Dataset** (~4.5 GB, ~1.5 h, downloads only public swisstopo / geodienste.ch data; see "How to run" below):
   `scripts/01` ... `05` (or `bash run_full.sh` after 01-03), then `07_download_hist1946.py`, `08_make_gray.py`,
   `10_build_lnf8.py`. The sampling, split and subsets are seeded; `data/index.csv` in the repo is the exact split we used.
2. **Training + evaluation** (from `train/`, `GPU=<id>`; each launcher trains, then scores `best.pt` on test and 1946):

   | report name | command |
   |---|---|
   | **final model (HistAugment)** | `RUN=dinov2_base_hist bash run_train.sh` |
   | final model, second seed (run-to-run noise) | `RUN=seed1 EXTRA="seed=1" bash run_train.sh` |
   | grey only (ablation, no HistAugment) | `bash run_gray.sh` |
   | 8 land-use classes | `RUN=lnf8 EXTRA="class_scheme=lnf8" bash run_train.sh` |
   | curriculum (metadata) | `python difficulty.py` then `RUN=cur_meta EXTRA="curriculum=difficulty curriculum_score=difficulty epochs=15" bash run_train.sh` |
   | curriculum (error) | `python eval_split.py --ckpt output/dinov2_base_hist/best.pt --split train --subset train_3000 --per-tile`, `python difficulty.py --add-error output/dinov2_base_hist/eval_train_hist_fixed_tiles.csv`, then `RUN=cur_error EXTRA="curriculum=difficulty curriculum_score=baseline_error epochs=15" bash run_train.sh` |
   | RGB model (colour side experiment) | `bash run_rgb.sh` then `bash run_rgb_eval.sh` |

   Hyper-parameters are the defaults in `train/train_instance.py` (`DEFAULTS`) and are stored in every
   `output/<run>/config.json`. Model selection: epoch with the best validation F1. The four post-processing
   hyper-parameters (`fields_post.postprocess`: score / mask threshold, overlap rule, minimum area) default to
   0.5 / 0.5 / 0.8 / 10 for every run in Table II; `python tune_postproc.py` grid-searches them on val for the final
   model (~15 min, -> `output/dinov2_base_hist/postproc_grid.csv`, `postproc_tuned.json` with the selected setting
   and its test / 1946 scores).
3. **Tables and figures**: `python iou_curve.py --runs gray dinov2_base_hist seed1 lnf8 cur_error cur_meta`
   (PQ/F1 vs IoU threshold, caches per-tile IoU matrices), `python report_stats.py --runs gray dinov2_base_hist seed1 lnf8 cur_meta cur_error` (Table II with paired bootstrap
   CIs -> `output/report_stats.csv`), `python image_stats.py` (~5 min on 24 CPU workers, -> `output/image_stats.csv`), `python tune_postproc.py`, then
   `python report_figures.py` (-> `Final_Report/figures/`),
   `python eval_test_colorized.py` (inference-time colorization and score-threshold check), `python compare_runs.py`.

Pre-trained weights of the final model: `checkpoints/dinov2_base_hist_best.pt` (trainable weights only; load with
`train_instance.load_model`). Example: `python eval_1946.py --ckpt ../checkpoints/dinov2_base_hist_best.pt`.

## External code, models and data

HuggingFace `transformers` (Mask2Former implementation), DINOv2 (Oquab et al., 2023, `facebook/dinov2-base`),
Mask2Former (Cheng et al., 2022, COCO-instance Swin-S checkpoint), DDColor (Kang et al., 2023,
`git clone https://github.com/piddnad/DDColor external/DDColor`, colorization side experiment only); data from swisstopo and the cantons (see "Data sources").

# Dataset pipeline (details)

Environment: see Setup. Everything is driven by
[config.yaml](config.yaml); every script takes `--config` and is resumable (finished files/tiles are skipped,
failures are logged to `data/logs/*.log` and the run continues).

```bash
cd scripts
$PY 01_download_labels.py        # per-canton GeoPackages -> data/raw/labels/ (+ cantons.csv availability)
$PY 02_download_boundaries.py    # swissBOUNDARIES3D cantons -> data/raw/cantons.gpkg
$PY 03_sample_tiles.py           # score 512 m grid tiles, sample spread-out -> data/candidates.gpkg, sampled_tiles.csv
$PY 04_build_tiles.py --pilot    # pilot: first 20 tiles of pilot.canton   (drop --pilot for all sampled tiles)
$PY 05_split_index.py            # split, nested subsets -> data/index.gpkg, index.csv, summary.md
$PY 06_previews.py               # overlay PNGs -> data/pilot_previews/
```

## Outputs

`data/tiles/{tile_id}/` — `tile_id` = `{minx}_{miny}` of the tile in LV95 metres.

| file | content |
|---|---|
| `image.tif` | RGB uint8, 512 x 512, 1 m, EPSG:2056 |
| `instance.tif` | uint16, one ID per field or hedge polygon, 0 = none |
| `semantic.tif` | uint8: 0 = ignore/background, 1 = field, 2 = hedge, 255 = no data |
| `boundary.tif` | uint8, 1 px instance boundaries (pixel whose right/lower neighbour has another instance ID) |
| `meta.json` | flight/label years, class fractions, SWISSIMAGE items used, and the instance table (`id` -> `class_id`, `lnf_code`, `nutzung`, `t_id` of the source polygon, pixel area) |

`semantic` 0 vs 255: 0 means "known not to be field/hedge": covered by an `ignore` land-use polygon *or*
by no polygon at all inside a canton whose labels we have (roads, buildings, forest, water...).
255 means "unknown": outside the cantons with available labels (other canton without open data, abroad),
or no imagery. Instances are never assigned inside 255 areas.

`data/index.gpkg` / `index.csv` — one row per built tile: bbox, canton, tile type (`field` / `low_field`), flight year(s), label year, year gap,
class percentages, instance counts, spatial block, split (`train`/`val`/`test`/`buffer`), nested subset
flags `train_500` ⊂ `train_1500` ⊂ `train_3000`, and file paths (relative to this directory).
`data/summary.md` — counts per canton/split, class coverage, year-gap distribution, disk usage.

## Pipeline details

- **Grid**: 512 m tiles with corners at `grid_origin + k * 512 m` (LV95). Candidate tiles need ≥ 50 % `field`
  and ≥ 95 % area inside labelled cantons (screened on an 8 m raster); a tile belongs to the canton of its centre.
  Labels from neighbouring cantons are used where a tile crosses a border.
- **Low-field tiles (negatives)**: 12 % of the sample are tiles with < 50 % field that lie inside farmland
  (≥ 25 % field over the surrounding 5 x 5 tiles = 2.5 km): towns, villages, industrial areas, forest edges,
  valleys. They teach the model to leave non-farmland empty (e.g. urban lawns, parks, clearings), since all
  other tiles are field-dominated. The neighbourhood rule keeps out open lake and high-alpine tiles.
  `tile_type` = `field` / `low_field` in the index.
- **Sampling**: each pool is ordered round-robin over 10 km cells (random order within and across cells), then
  the two pools are interleaved so that every prefix holds 12 % low-field tiles; the first `max_tiles_total`
  (4000) are kept. Any prefix is spread over the whole area, so nested subsets keep the same mix.
- **Imagery**: per tile, the SWISSIMAGE 10 cm items (1 km COGs) are found via the STAC API. One flight year is
  used for the whole tile when all its 1 km cells share one (closest to the label year, ties -> newer);
  otherwise each cell uses its closest year and the tile is flagged `mixed_flight_years`. Pixels are read from
  the COG's internal 0.2 m overview with HTTP range requests (no 10 cm file is ever downloaded or stored)
  and averaged 5 x 5 to 1 m. Checked against an exact 10 x 10 mean of the 10 cm pixels: mean abs. difference
  ≈ 1.2–1.5 DN (pixel std ≈ 22–29), i.e. JPEG-noise level. ~4–5 MB transferred per tile.
- **Rasterization**: polygons burnt at pixel centres, largest first so smaller overlapping polygons win.
  Overlay polygons (`ist_ueberlagernd`) are not rasterized.
- **Split**: 10 km blocks assigned to train/val/test (80/10/10 by tile count); optional `holdout_canton`.
  Train tiles touching a val/test tile are moved to `buffer` and not used.

## 1946 imagery and greyscale / "1946-style" training images

```bash
$PY 07_download_hist1946.py   # 1946 twin of every tile -> data/tiles/{id}/hist1946.tif (+ hist1946.json)
$PY 08_make_gray.py           # modern greyscale        -> data/tiles/{id}/image_gray.tif
$PY 09_hist_previews.py       # RGB | grey | augmented x2 | real 1946 -> data/hist1946_previews/
```

- **Source**: SWISSIMAGE HIST 1946 is not on the STAC API; it is served by the swisstopo WMTS layer
  `ch.swisstopo.swissimage-product_1946` (matrix set 2056_25, level 25 = 1 m/px, 256 px JPEG tiles, greyscale stored
  as 3 identical channels). Its 1 m pixel grid coincides with our tile grid, so each tile is an exact crop
  (no resampling). All 4000 tiles are fully covered. ~0.2 MB per tile.
- **Resolution**: measured on the 4000 tile pairs with radial power spectra. The 1946 mosaic is *not* blurrier than
  modern imagery at 1 m: it has as much mid-frequency detail and *more* fine-scale energy, which is film grain
  (Immerkaer noise σ median 7.0 vs 4.5 DN, very variable between tiles). Fitting blur + grain to the spectrum gives
  best blur σ = 0 px (0.4–0.6 px almost as good). → **no rescaling**: train and infer at 1 m / 512 px.
- **Tone**: 1946 tiles are brighter with lifted blacks (median p1/p99 61/218 vs 23/178 for modern grey), similar
  contrast (std 32 vs 33).
- **Geometric offset** vs modern imagery (phase correlation of edge maps, confident matches only): typically
  4–8 m, ≤ ~11 m. Irrelevant for training (1946 has no labels), relevant when overlaying 1946 results on modern maps.
- **`image_gray.tif`**: BT.601 luminance of the modern RGB, for evaluation/inspection.
- **Training augmentation** ([scripts/hist_augment.py](scripts/hist_augment.py), `HistAugment`): RGB -> grey with
  random channel weights (unknown film spectral response), tone mapped onto a real 1946 tile's p1/p99
  of a *train-split location* (`tone_table()`; no statistic from val/test locations enters training) + gamma,
  smooth exposure field, optional light blur, correlated grain, JPEG. 1946 pixels are never used for training.
  Validated on 300 tiles against their real 1946 twins:

  | | spectrum RMSE vs 1946 (log10) | noise σ median [IQR] | mean | std | p1 | p99 |
  |---|---|---|---|---|---|---|
  | modern grey | 0.236 | 4.45 [3.9–5.2] | 99.8 | 32.8 | 22.8 | 178.1 |
  | augmented | 0.086 | 7.41 [5.3–10.0] | 136.3 | 35.0 | 56.5 | 220.0 |
  | real 1946 | 0 | 7.01 [4.7–8.7] | 140.0 | 32.4 | 61.0 | 218.0 |

  Not imitated: mosaic artefacts of the 1946 layer (blown-out white/black blobs, thin seam lines between photos).

## Training (instance mode) and 1946 check

Code in [train/](train/): frozen DINOv2-base + adapter + Mask2Former head (COCO-instance init, 100 queries), built
with `create_segmentation_model()` from `mask2former-anybackbone`. Classes: field, hedge (+ Mask2Former "no
object"). Training input is **modern imagery only**, converted on the fly to random 1946-style greyscale
(`HistAugment`) + flips/rotations; 512 px tiles resized to 518 (37 x 14 px DINOv2 patches). Validation on the val
split with a fixed (per-tile seeded) augmentation; metrics: instance F1 at IoU 0.5, mean matched IoU, field pixel IoU.

```bash
cd train
GPU=0 bash run_train.sh   # train, evaluate, then segment 15 test tiles
# outputs: output/dinov2_base_hist/{train.log, metrics.jsonl, best.pt, last.pt, segmented_1946/}
```

`segmented_1946/` holds, for 15 test tiles, the 1946 image with predicted parcels, the same model on today's
greyscale image, and the 2025 reference parcels (see its README.txt), plus georeferenced 1946 predictions.

### Evaluation, class schemes, curriculum

- Every epoch is evaluated on val **and** on a fixed train probe (first 400 train_3000 tiles, same fixed augmentation)
  -> `val_*` / `train_*` in `metrics.jsonl`. After training, `run_train.sh` evaluates `best.pt` on **test**
  (`eval_split.py`, own masks and `--target fields`) and on the hand-corrected **1946** masks (`eval_1946.py`).
  `compare_runs.py` tabulates all runs.
- `class_scheme=lnf8`: 8 land-use groups instead of field/hedge ([lnf8_mapping.yaml](lnf8_mapping.yaml): arable land
  incl. Kunstwiesen, permanent meadows, permanent pastures, vineyards, fruit orchards, other perennial crops, protected
  crops, litter meadows; hedges are background). Masks built by `scripts/10_build_lnf8.py` ->
  `instance_lnf8.tif`, `semantic_lnf8.tif`, `lnf8.json` per tile (field polygons pixel-identical to `instance.tif`).
  Post-processing scores a query by the summed probability of all classes of its coarse group. Because the target
  differs from field/hedge, runs are compared with `eval_split.py --target fields` (field_hedge masks without hedges,
  predictions of arable/meadow/pasture/litter classes only).
- `curriculum=difficulty`: epoch e trains on the easiest `min(1, 0.3 + 0.7 e / 12)` share of the train tiles
  (`train/difficulty.py` -> `data/difficulty.csv`: mean percentile rank of instance count, share of small (< 2000 px)
  and of thin instances; low_field tiles fixed at 0.5).
- 1946 reference masks: `train/make_1946_pack.py` -> `data/hist1946_gt/` (10 fresh test tiles, model prediction as the
  starting point, mask format in its README.md).

## Label code mapping

Defined in [label_mapping.yaml](label_mapping.yaml) on the `lnf_code` attribute (160 codes present, all mapped).

| group | codes |
|---|---|
| field (1) | 501–598 open arable land (incl. fallows, field margins), 601–698 temporary/permanent meadows and pastures (except below), 851 litter meadows |
| hedge (2) | 852, 857, 858 hedges, field and riparian groves |
| ignore (0) | 618/625 wooded pastures, 621–623 summering-area meadows, 701–798 vineyards/orchards/permanent crops, 801–849 greenhouses, 897–911 forest/unproductive/other, 930–936 summering, 998 |
| overlay (not rasterized) | 921–928 single trees / orchard trees, 950–951 strip programmes (drawn on top of fields) |

## Data sources and attribution

- **Labels**: Landwirtschaftliche Bewirtschaftung: Nutzungsflächen (MGDM ID 153.1), cantonal data via
  [geodienste.ch](https://geodienste.ch/services/lwb_nutzungsflaechen) (STAC: `https://geodienste.ch/stac/collections/lwb_nutzungsflaechen`).
  © the respective cantons; cantonal terms of use apply ("Freie Nutzung. Quellenangabe ist Pflicht").
- **Imagery**: SWISSIMAGE 10 cm, © swisstopo, via `https://data.geo.admin.ch/api/stac/v1`
  (collection `ch.swisstopo.swissimage-dop10`). Open Government Data, attribution required.
- **Canton boundaries**: swissBOUNDARIES3D, © swisstopo (`ch.swisstopo.swissboundaries3d`, release 2026-01).
- **1946 imagery**: SWISSIMAGE HIST 1946, © swisstopo, via WMTS (`ch.swisstopo.swissimage-product_1946`).

## Known caveats

- **Availability**: VD, NE, NW, OW and TI labels need approval ("Freigabe erforderlich", HTTP 401 for download
  and filtered out of the WFS/OGC API). VD was replaced by AG and LU as training cantons. BS is contained in BL.
- **One label year per canton** (2025; GL/GR 2026), while the newest imagery depends on the swisstopo flight cycle
  (pilot tiles in FR: 2023 or 2024, i.e. `year_gap` 1–2 years): crop rotations, new hedges and re-parcelling in between are label noise.
- **Labels are declared management units, not visible boundaries**: adjacent parcels with the same crop can
  be invisible in the image, one parcel can contain several visible crops, and polygons may include farmyards.
- **Hedge polygons include their mandatory herbaceous/buffer strip** and can be newly planted, so they are wider
  than (or absent from) the visible woody vegetation.
- **Undeclared farmland** (not in the direct-payment system) has no polygon and becomes semantic 0 (background),
  i.e. a false negative for `field`.
- Thin field-group strips (559 field margins, 572 beneficial-insect strips, a few metres wide) become small,
  elongated instances at 1 m.
- Flight year is taken from the STAC item ID (`swissimage-dop10_{year}_{E}-{N}`); no exact acquisition date.
