"""Grid search of the post-processing hyper-parameters on VAL, then a check of the selected setting on test and 1946.

  python tune_postproc.py [--run dinov2_base_hist] [--B 5000]

Post-processing (fields_post.postprocess) has four hyper-parameters, fixed at 0.5 / 0.5 / 0.8 / 10 during training:
  score_thr     keep queries with class score > score_thr
  mask_thr      a pixel belongs to a query only if its mask probability > mask_thr
  overlap_keep  drop a query that keeps < overlap_keep of its own mask after overlaps are resolved
  min_area      drop a query with < min_area pixels
The model is run once per tile; for every (score_thr, mask_thr) the per-query areas and the GT x query intersection
counts are computed, and every (overlap_keep, min_area) is then a column selection (a dropped query's pixels stay
background, exactly as in postprocess). The full grid is scored on val (field-only target, 1946-style input), the
setting with the best pooled val PQ is selected, and only that setting and the default are evaluated on test
(field-only target) and on the 1946 masks, with a paired tile-bootstrap CI of the PQ difference.
Writes output/<run>/postproc_grid.csv (every setting, val) and output/<run>/postproc_tuned.json.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fields_data import FieldsDataset, class_table, collate, to_pixel_values
from mask_png import read_mask
from report_stats import pooled
from train_instance import HERE, ROOT, cfg_classes, load_model

GRID = dict(score_thr=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98], mask_thr=[0.3, 0.4, 0.5, 0.6, 0.7],
            overlap_keep=[0.5, 0.6, 0.7, 0.8, 0.9], min_area=[10, 50, 100, 200, 400])
DEFAULT = dict(score_thr=0.5, mask_thr=0.5, overlap_keep=0.8, min_area=10)
CONFIGS = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


@torch.no_grad()
def tile_stats(class_logits, mask_logits, gt, valid, field_only):
    """-> (n_configs, 4) array: tp, fp, fn, sum of matched IoUs at IoU 0.5, for every setting in CONFIGS.
    gt: (S, S) int64 instance map on the device; valid: bool map of scored pixels or None (1946 "uncertain")."""
    size = gt.shape[0]
    probs = class_logits.float().softmax(-1)[:, :-1]
    scores, labels = probs.max(-1)
    m_all = F.interpolate(mask_logits[None].float(), size=(size, size), mode="bilinear",
                          align_corners=False)[0].sigmoid()
    g_ids = torch.unique(gt)
    g_ids = g_ids[g_ids > 0]
    n_gt, gmax = len(g_ids), int(gt.max()) + 1
    out = np.zeros((len(CONFIGS), 4))
    res = {}
    for st, mt in itertools.product(GRID["score_thr"], GRID["mask_thr"]):
        keep = (scores > st).nonzero()[:, 0]
        k = len(keep)
        if k == 0:
            res[st, mt] = None
            continue
        m, s, lab = m_all[keep], scores[keep], labels[keep]
        owner = (s[:, None, None] * m).argmax(0)
        own = m > mt
        a_own = own.sum((1, 2))
        lbl = torch.where(own.gather(0, owner[None])[0], owner + 1, 0)
        a_fin = torch.bincount(lbl.ravel(), minlength=k + 1)[1:]
        if valid is not None:
            lbl = torch.where(valid, lbl, 0)
        inter = torch.bincount(gt.ravel() * (k + 1) + lbl.ravel(), minlength=gmax * (k + 1)).reshape(gmax, k + 1)
        ga, pa = inter.sum(1), inter.sum(0)
        iou = (inter / (ga[:, None] + pa[None, :] - inter).clamp(min=1))[g_ids][:, 1:]
        present = pa[1:] > 0
        if field_only:
            present &= lab == 0
        res[st, mt] = (a_own, a_fin, present, iou)
    for i, c in enumerate(CONFIGS):
        r = res[c["score_thr"], c["mask_thr"]]
        if r is None:
            out[i] = (0, 0, n_gt, 0.0)
            continue
        a_own, a_fin, present, iou = r
        ok = present & (a_own > 0) & (a_fin >= c["min_area"]) & (a_fin >= c["overlap_keep"] * a_own)
        sub = iou[:, ok]
        hit = sub > 0.5
        tp = int(hit.any(1).sum())
        out[i] = (tp, int(ok.sum()) - tp, n_gt - tp, float(sub[hit].sum()))
    return out


@torch.no_grad()
def split_stats(model, ck, device, split, bs=8, workers=8):
    """Field-only target (hedges removed from the reference, hedge predictions dropped), 1946-style input."""
    ds = FieldsDataset(ROOT, split, "hist_fixed", size=ck["config"]["image_size"], classes=class_table(ROOT))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=workers)
    rows = []
    for b in dl:
        out = model(pixel_values=b["pixel_values"].to(device))
        for i in range(len(b["tile_ids"])):
            gt = torch.as_tensor(b["instance"][i].astype(np.int64), device=device)
            gt[torch.as_tensor(b["semantic"][i] == 2, device=device)] = 0
            rows.append(tile_stats(out.class_queries_logits[i], out.masks_queries_logits[i], gt, None, True))
    return np.stack(rows, 1)          # (n_configs, n_tiles, 4)


@torch.no_grad()
def stats_1946(model, ck, device):
    """Same scoring as eval_1946.py: field + hedge, class-agnostic, "uncertain" pixels removed from the prediction."""
    rows = []
    for p in sorted((ROOT / "data/hist1946_gt").glob("*_mask.png")):
        tid = p.name[:-len("_mask.png")]
        gt, sem, _ = read_mask(p)
        h = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif").read(1)
        out = model(pixel_values=to_pixel_values(h, ck["config"]["image_size"])[None].to(device))
        rows.append(tile_stats(out.class_queries_logits[0], out.masks_queries_logits[0],
                               torch.as_tensor(gt.astype(np.int64), device=device),
                               torch.as_tensor(sem != 255, device=device), False))
    return np.stack(rows, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dinov2_base_hist")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rdir = HERE / "output" / args.run
    model, ck = load_model(rdir / "best.pt", device)
    assert cfg_classes(ck["config"])["coarse"] == [0, 1], "field_hedge runs only"

    val = split_stats(model, ck, device, "val")
    grid = pd.DataFrame(CONFIGS)
    for k, v in pooled(val).items():
        grid[k] = v
    grid.sort_values("pq", ascending=False).to_csv(rdir / "postproc_grid.csv", index=False)
    i_def = CONFIGS.index(DEFAULT)
    i_best = int(grid["pq"].idxmax())
    print(f"val: default PQ {grid.pq[i_def]:.4f}, best PQ {grid.pq[i_best]:.4f} with {CONFIGS[i_best]}")
    print("best 10 on val:\n" + grid.sort_values("pq", ascending=False).head(10).round(4).to_string(index=False))
    # one-at-a-time sensitivity around the default (for the report)
    for k in GRID:
        sel = grid[np.all([grid[o] == DEFAULT[o] for o in GRID if o != k], 0)]
        print(f"val PQ vs {k}: " + ", ".join(f"{x}: {p:.4f}" for x, p in zip(sel[k], sel["pq"])))

    result = dict(run=args.run, grid=GRID, default=DEFAULT, selected=CONFIGS[i_best], n_settings=len(CONFIGS),
                  val={"default": {k: float(v) for k, v in grid.iloc[i_def][list(pooled(val))].items()},
                       "selected": {k: float(v) for k, v in grid.iloc[i_best][list(pooled(val))].items()}})
    rng = np.random.default_rng(args.seed)
    for name, a in [("test", split_stats(model, ck, device, "test")), ("1946", stats_1946(model, ck, device))]:
        d, b = a[i_def], a[i_best]
        idx = rng.integers(0, d.shape[0], (args.B, d.shape[0]))
        diff = pooled(b[idx])["pq"] - pooled(d[idx])["pq"]
        result[name] = {"default": {k: float(v) for k, v in pooled(d).items()},
                        "selected": {k: float(v) for k, v in pooled(b).items()},
                        "dpq": float(pooled(b)["pq"] - pooled(d)["pq"]),
                        "dpq_ci": [float(x) for x in np.percentile(diff, [2.5, 97.5])]}
        print(f"{name}: PQ default {result[name]['default']['pq']:.4f} -> selected "
              f"{result[name]['selected']['pq']:.4f}  dPQ {result[name]['dpq']:+.4f} "
              f"[{result[name]['dpq_ci'][0]:+.4f}, {result[name]['dpq_ci'][1]:+.4f}]")
    (rdir / "postproc_tuned.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
