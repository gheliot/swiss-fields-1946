"""Colorization side experiment: evaluate a checkpoint on the hand-corrected 1946 tiles, with the 1946 input either
colorized (data/hist1946_color/{tile_id}.tif, scripts/12_colorize_1946.py) or plain grey (3 identical channels).

  python eval_1946_color.py --ckpt output/rgb/best.pt --input color|grey

Same masks, post-processing and metrics as eval_1946.py. Writes <run>/eval_1946_{input}.json and ..._tiles.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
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
    ap.add_argument("--input", required=True, choices=["color", "grey"])
    ap.add_argument("--gt-dir", default=str(ROOT / "data/hist1946_gt"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    coarse = cfg_classes(ck["config"])["coarse"]
    m = Metrics(per_tile=True)
    masks = sorted(Path(args.gt_dir).glob("*_mask.png"))
    for p in masks:
        tid = p.name[:-len("_mask.png")]
        gt, sem, _ = read_mask(p)
        if args.input == "color":
            img = np.moveaxis(rasterio.open(ROOT / "data/hist1946_color" / f"{tid}.tif").read(), 0, -1)
        else:
            img = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif").read(1)
        pred, info = predict(model, img, device, ck["config"]["image_size"], coarse)
        pred[sem == 255] = 0
        if 1 not in coarse:
            gt[sem == 2] = 0
            sem[sem == 2] = 0
        m.add(gt, sem, pred, info, tile_id=tid)
    res = m.result()
    res.pop("class_acc")
    res.update(ckpt=str(args.ckpt), epoch=ck["epoch"], input=args.input, n_tiles=len(masks))
    run = Path(args.ckpt).parent
    (run / f"eval_1946_{args.input}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(m.tiles).to_csv(run / f"eval_1946_{args.input}_tiles.csv", index=False)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
