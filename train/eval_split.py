"""Evaluate a checkpoint on a split (same metrics and post-processing as training).

  python eval_split.py --ckpt output/dinov2_base_hist/best.pt --split test [--mode hist_fixed] [--target own] [--per-tile]

--target own     the run's own reference masks (field+hedge, or the 8 lnf groups)
--target fields  same reference for every class scheme: field_hedge masks without hedges, predictions of field-like
                 classes only (train_instance.fields_only) -- use this to compare runs with different class schemes
Writes <run>/eval_{split}_{mode}[_fields].json (+ ..._tiles.csv with --per-tile: tp/fp/fn/F1 per tile).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from fields_data import FieldsDataset, class_table, collate
from train_instance import ROOT, cfg_classes, evaluate, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--mode", default="hist_fixed", choices=["hist_fixed", "gray", "rgb"])
    ap.add_argument("--target", default="own", choices=["own", "fields"])
    ap.add_argument("--subset", help="e.g. train_3000 (default: whole split)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--per-tile", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    classes = cfg_classes(ck["config"])
    ds = FieldsDataset(ROOT, args.split, args.mode, subset=args.subset, size=ck["config"]["image_size"],
                       limit=args.limit, classes=classes if args.target == "own" else class_table(ROOT))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=args.num_workers)
    res, m = evaluate(model, dl, device, classes, per_tile=True, target=args.target)
    res.update(ckpt=str(args.ckpt), epoch=ck["epoch"], split=args.split, mode=args.mode, target=args.target,
               subset=args.subset, n_tiles=len(ds))
    run = Path(args.ckpt).parent
    stem = f"eval_{args.split}_{args.mode}" + ("_fields" if args.target == "fields" else "")
    (run / f"{stem}.json").write_text(json.dumps(res, indent=2))
    if args.per_tile:
        pd.DataFrame(m.tiles).to_csv(run / f"{stem}_tiles.csv", index=False)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
