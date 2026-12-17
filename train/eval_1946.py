"""Evaluate a checkpoint on the hand-corrected 1946 tiles (data/hist1946_gt/{tile_id}_mask.png).

  python eval_1946.py --ckpt output/dinov2_base_hist/best.pt [--gt-dir ../data/hist1946_gt]

Tiles without a *_mask.png yet are skipped. "Uncertain" (white) pixels are removed from both the reference and the
prediction before matching. For a model without a hedge class (lnf8), reference hedges count as background.
Writes <run>/eval_1946.json and eval_1946_tiles.csv.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import rasterio
import torch

from fields_post import Metrics
from mask_png import read_mask
from predict_previews import predict
from train_instance import ROOT, cfg_classes, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gt-dir", default=str(ROOT / "data/hist1946_gt"))
    args = ap.parse_args()
    masks = sorted(Path(args.gt_dir).glob("*_mask.png"))
    if not masks:
        print(f"no *_mask.png in {args.gt_dir} yet, nothing to evaluate")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    coarse = cfg_classes(ck["config"])["coarse"]
    m = Metrics(per_tile=True)
    for p in masks:
        tid = p.name[:-len("_mask.png")]
        gt, sem, warns = read_mask(p)
        for w in warns:
            print(f"{tid}: {w}")
        h = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif").read(1)
        pred, info = predict(model, h, device, ck["config"]["image_size"], coarse)
        pred[sem == 255] = 0
        if 1 not in coarse:     # scheme without a hedge class (lnf8): hedges are background
            gt[sem == 2] = 0
            sem[sem == 2] = 0
        m.add(gt, sem, pred, info, tile_id=tid)
    res = m.result()
    res.pop("class_acc")   # no fine labels on 1946
    res.update(ckpt=str(args.ckpt), epoch=ck["epoch"], n_tiles=len(masks))
    run = Path(args.ckpt).parent
    (run / "eval_1946.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(m.tiles).to_csv(run / "eval_1946_tiles.csv", index=False)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
