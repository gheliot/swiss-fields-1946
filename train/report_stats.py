"""Numbers for the report: PQ / F1 / P / R / SQ at IoU 0.5 per run, with paired tile-bootstrap 95 % CIs of the
difference to a reference run, on the test split (field-only target, 1946-style input) and on the 1946 masks.

  python report_stats.py [--runs gray dinov2_base_hist lnf8 cur_meta cur_error] [--ref dinov2_base_hist] [--B 5000]

Reads the per-tile IoU matrices cached by iou_curve.py (<run>/iou_mats_{test,1946}.pkl; run iou_curve.py first).
Bootstrap: B resamples of the tiles with replacement, the same resample for every run (paired), metrics pooled over
the resampled tiles. Val metrics (F1, matched IoU at the best epoch) come from metrics.jsonl.
Writes output/report_stats.csv and prints a table.
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from train_instance import HERE


def per_tile(mats, t=0.5):
    """(n_tiles, 4) array: tp, fp, fn, sum of matched IoUs. For t >= 0.5 matches are unique (no assignment needed)."""
    rows = []
    for m in mats:
        g, p = m.shape
        hit = m > t
        tp = int(hit.any(1).sum()) if g and p else 0
        rows.append((tp, p - tp, g - tp, float(m[hit].sum()) if g and p else 0.0))
    return np.array(rows, np.float64)


def pooled(a):
    """a: (..., n_tiles, 4) -> dict of arrays (pooled over tiles)."""
    tp, fp, fn, s = (a[..., i].sum(-1) for i in range(4))
    f1 = tp / np.maximum(tp + 0.5 * fp + 0.5 * fn, 1e-9)
    sq = s / np.maximum(tp, 1)
    return dict(pq=sq * f1, f1=f1, precision=tp / np.maximum(tp + fp, 1), recall=tp / np.maximum(tp + fn, 1), sq=sq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["gray", "dinov2_base_hist", "lnf8", "cur_meta", "cur_error"])
    ap.add_argument("--ref", default="dinov2_base_hist")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = []
    for s in ["test", "1946"]:
        tiles = {r: per_tile(pickle.loads((HERE / "output" / r / f"iou_mats_{s}.pkl").read_bytes())) for r in args.runs}
        n = len(tiles[args.ref])
        idx = np.random.default_rng(args.seed).integers(0, n, (args.B, n))
        boot_ref = pooled(tiles[args.ref][idx])
        for r in args.runs:
            point = pooled(tiles[r])
            boot = pooled(tiles[r][idx])
            row = dict(set=s, run=r, n_tiles=n, **{k: float(v) for k, v in point.items()})
            for k in ["pq", "f1"]:
                d = boot[k] - boot_ref[k]
                row[f"d{k}"] = float(point[k] - pooled(tiles[args.ref])[k])
                row[f"d{k}_lo"], row[f"d{k}_hi"] = (float(x) for x in np.percentile(d, [2.5, 97.5]))
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(x) for x in np.percentile(boot[k], [2.5, 97.5]))
            rows.append(row)
    for r in args.runs:
        recs = [json.loads(line) for line in (HERE / "output" / r / "metrics.jsonl").read_text().splitlines()]
        best = max(recs, key=lambda x: x.get("val_f1", -1))
        rows.append(dict(set="val", run=r, n_tiles=415, f1=best["val_f1"], sq=best["val_matched_iou"],
                         pq=best["val_f1"] * best["val_matched_iou"], precision=best["val_precision"],
                         recall=best["val_recall"], best_epoch=best["epoch"], epochs=len(recs)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "output/report_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
