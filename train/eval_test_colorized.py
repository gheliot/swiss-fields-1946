"""Colorization side experiment, at scale: does colorizing the input at inference time help the grey-trained model?

  python eval_test_colorized.py [--ckpt output/dinov2_base_hist/best.pt] [--split test]

Each test tile is the usual hist_fixed input (modern image turned 1946-style grey, seeded by tile, exactly as in
eval_split.py). It is scored (a) as grey and (b) after DDColor colorization (same colorizer as
scripts/12_colorize_1946.py; colorized tiles cached in data/colorized_{split}/). To check whether colorizing does
more than make the model more cautious, grey is also scored with stricter query-score thresholds (default 0.5).
Targets: own (field+hedge) and fields (field-only), as in eval_split.py. PQ = F1 x mean matched IoU (IoU > 0.5).
Writes <run>/eval_{split}_colorized.json and prints a table.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch

from fields_data import FieldsDataset, class_table, to_pixel_values
from fields_post import Metrics, postprocess
from train_instance import ROOT, cfg_classes, fields_only, load_model

sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module  # noqa: E402

colorize_mod = import_module("12_colorize_1946")

THRS = [0.5, 0.6, 0.7, 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="output/dinov2_base_hist/best.pt")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.ckpt, device)
    classes = cfg_classes(ck["config"])
    size = ck["config"]["image_size"]
    ds = FieldsDataset(ROOT, args.split, "hist_fixed", size=size, classes=class_table(ROOT))
    cache = ROOT / f"data/colorized_{args.split}"
    cache.mkdir(parents=True, exist_ok=True)
    pipe = None
    variants = [("grey", t) for t in THRS] + [("colorized", 0.5)]
    mets = {(v, t, tgt): Metrics() for v, t in variants for tgt in ("own", "fields")}
    for n, tid in enumerate(ds.index.tile_id):
        grey = ds.load_input(tid, np.random.default_rng(zlib.crc32(tid.encode())))
        cf = cache / f"{tid}.png"
        if cf.exists():
            col = cv2.cvtColor(cv2.imread(str(cf)), cv2.COLOR_BGR2RGB)
        else:
            if pipe is None:
                pipe = colorize_mod.load("ddcolor_modelscope", torch.device(device))
            bgr = pipe.process(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
            cv2.imwrite(str(cf), bgr)
            col = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = rasterio.open(ROOT / "data/tiles" / tid / "instance.tif").read(1)
        sem = rasterio.open(ROOT / "data/tiles" / tid / "semantic.tif").read(1)
        outs = {}
        with torch.no_grad():
            for name, img in [("grey", grey), ("colorized", col)]:
                outs[name] = model(pixel_values=to_pixel_values(img, size)[None].to(device))
        for v, t in variants:
            o = outs[v]
            pred, info = postprocess(o.class_queries_logits[0], o.masks_queries_logits[0], gt.shape[0],
                                     score_thr=t, coarse=classes["coarse"])
            mets[(v, t, "own")].add(gt, sem, pred, info)
            g2, s2, p2, i2 = fields_only(gt, sem, pred, info, classes["field_like"])
            mets[(v, t, "fields")].add(g2, s2, p2, i2)
        if n % 50 == 0:
            print(n, flush=True)
    rows = []
    for (v, t, tgt), m in mets.items():
        r = m.result()
        rows.append(dict(input=v, score_thr=t, target=tgt, pq=r["f1"] * r["matched_iou"], **r))
    out = Path(args.ckpt).parent / f"eval_{args.split}_colorized.json"
    out.write_text(json.dumps(dict(ckpt=args.ckpt, split=args.split, n_tiles=len(ds), rows=rows), indent=2))
    print(f"{'input':10s} {'thr':>4s} {'target':7s} {'PQ':>6s} {'F1':>6s} {'P':>6s} {'R':>6s} {'mIoU':>6s} {'TP':>5s} {'FP':>5s} {'FN':>5s}")
    for r in rows:
        print(f"{r['input']:10s} {r['score_thr']:4.1f} {r['target']:7s} {r['pq']:6.4f} {r['f1']:6.4f} {r['precision']:6.4f} "
              f"{r['recall']:6.4f} {r['matched_iou']:6.4f} {r['tp']:5d} {r['fp']:5d} {r['fn']:5d}")


if __name__ == "__main__":
    main()
