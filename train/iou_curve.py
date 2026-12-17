"""Instance F1 / PQ / SQ as a function of the matching IoU threshold (default 0.40 ... 0.80, step 0.05).

  python iou_curve.py [--runs dinov2_base_hist lnf8 cur_error cur_meta] [--sets test 1946] [--recompute]

Inference runs once per (run, set); the per-tile GT x prediction IoU matrices are cached in
<run>/iou_mats_{set}.pkl, so changing the thresholds only re-does the (cheap) matching.
  test  = test split, field-only target (same as eval_split.py --target fields, comparable across class schemes)
  1946  = hand-corrected 1946 masks (same as eval_1946.py)
Matching: one-to-one, maximising total IoU (Hungarian) among pairs with IoU > t. For t >= 0.5 this is identical to
the existing F1@0.5 (matches are unique); below 0.5 a GT field could otherwise match several predictions.
Pooled over tiles: RQ = F1 = TP / (TP + FP/2 + FN/2), SQ = mean IoU of the TPs, PQ = SQ * RQ.
Writes output/iou_curve.csv and output/iou_curve.png.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from fields_data import FieldsDataset, class_table, collate
from fields_post import postprocess
from mask_png import read_mask
from predict_previews import predict
from train_instance import HERE, ROOT, cfg_classes, fields_only, load_model


def iou_matrix(gt, pred):
    g_ids = np.unique(gt)
    g_ids = g_ids[g_ids > 0]
    p_ids = np.unique(pred)
    p_ids = p_ids[p_ids > 0]
    if len(g_ids) == 0 or len(p_ids) == 0:
        return np.zeros((len(g_ids), len(p_ids)), np.float32)
    gmax, pmax = int(gt.max()) + 1, int(pred.max()) + 1
    inter = np.bincount(gt.astype(np.int64).ravel() * pmax + pred.astype(np.int64).ravel(),
                        minlength=gmax * pmax).reshape(gmax, pmax)
    ga, pa = inter.sum(1), inter.sum(0)
    iou = inter / np.maximum(ga[:, None] + pa[None, :] - inter, 1)
    return iou[np.ix_(g_ids, p_ids)].astype(np.float32)


@torch.no_grad()
def mats_test(model, ck, device, bs=8, workers=8):
    classes = cfg_classes(ck["config"])
    ds = FieldsDataset(ROOT, "test", "hist_fixed", size=ck["config"]["image_size"], classes=class_table(ROOT))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=workers)
    mats = []
    for b in dl:
        out = model(pixel_values=b["pixel_values"].to(device))
        for i in range(len(b["tile_ids"])):
            pred, info = postprocess(out.class_queries_logits[i], out.masks_queries_logits[i],
                                     b["instance"][i].shape[0], coarse=classes["coarse"])
            gt, sem, pred, info = fields_only(b["instance"][i], b["semantic"][i], pred, info, classes["field_like"])
            mats.append(iou_matrix(gt, pred))
    return mats


@torch.no_grad()
def mats_1946(model, ck, device):
    coarse = cfg_classes(ck["config"])["coarse"]
    mats = []
    for p in sorted((ROOT / "data/hist1946_gt").glob("*_mask.png")):
        tid = p.name[:-len("_mask.png")]
        gt, sem, _ = read_mask(p)
        h = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif").read(1)
        pred, _ = predict(model, h, device, ck["config"]["image_size"], coarse)
        pred[sem == 255] = 0
        if 1 not in coarse:
            gt[sem == 2] = 0
        mats.append(iou_matrix(gt, pred))
    return mats


def scores(mats, t):
    tp = fp = fn = 0
    iou_sum = 0.0
    for m in mats:
        g, p = m.shape
        if g and p:
            w = np.where(m > t, m, 0)
            r, c = linear_sum_assignment(w, maximize=True)
            ok = w[r, c] > t
            n, iou_sum = int(ok.sum()), iou_sum + float(w[r, c][ok].sum())
        else:
            n = 0
        tp, fp, fn = tp + n, fp + p - n, fn + g - n
    rq = tp / max(tp + 0.5 * fp + 0.5 * fn, 1e-9)
    sq = iou_sum / max(tp, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=rq, sq=sq, pq=sq * rq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["dinov2_base_hist", "lnf8", "cur_error", "cur_meta"])
    ap.add_argument("--sets", nargs="*", default=["test", "1946"], choices=["test", "1946"])
    ap.add_argument("--thr", nargs=3, type=float, default=[0.40, 0.80, 0.05], metavar=("START", "STOP", "STEP"))
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    thrs = np.round(np.arange(args.thr[0], args.thr[1] + 1e-6, args.thr[2]), 3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for run in args.runs:
        rdir = HERE / "output" / run
        model = ck = None
        for s in args.sets:
            cache = rdir / f"iou_mats_{s}.pkl"
            if cache.exists() and not args.recompute:
                mats = pickle.loads(cache.read_bytes())
            else:
                if model is None:
                    model, ck = load_model(rdir / "best.pt", device)
                mats = mats_test(model, ck, device) if s == "test" else mats_1946(model, ck, device)
                cache.write_bytes(pickle.dumps(mats))
            for t in thrs:
                rows.append(dict(run=run, set=s, iou_thr=t, n_tiles=len(mats), **scores(mats, t)))
            r = next(x for x in rows if x["run"] == run and x["set"] == s and x["iou_thr"] == 0.5)
            print(f"{run:18s} {s:5s} F1@0.5={r['f1']:.4f} PQ@0.5={r['pq']:.4f}", flush=True)
        del model
    df = pd.DataFrame(rows)
    out = HERE / "output"
    df.to_csv(out / "iou_curve.csv", index=False)
    plot(df, out / "iou_curve.png")
    print(df.pivot_table(index=["set", "run"], columns="iou_thr", values="pq").round(3).to_string())


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = list(dict.fromkeys(df["set"]))
    fig, axes = plt.subplots(2, len(sets), figsize=(5.5 * len(sets), 8), squeeze=False, sharex=True)
    colors = dict(zip(dict.fromkeys(df["run"]), ["#2a6fdb", "#e0782f", "#2f9e6b", "#b54fa8", "#777777", "#c9a227"]))
    for j, s in enumerate(sets):
        for i, (metric, name) in enumerate([("pq", "Panoptic quality (PQ)"), ("f1", "Instance F1 (= RQ)")]):
            ax = axes[i, j]
            for run, d in df[df["set"] == s].groupby("run", sort=False):
                ax.plot(d["iou_thr"], d[metric], "o-", color=colors[run], label=run, ms=4)
            ax.axvline(0.5, color="#999", lw=0.8, ls="--")
            ax.set_title(f"{name} - {'test (field-only target)' if s == 'test' else '1946 hand-corrected'}",
                         fontsize=10)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("IoU matching threshold")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
