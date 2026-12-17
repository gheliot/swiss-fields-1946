"""Per-tile difficulty score for the curriculum -> data/difficulty.csv (all built tiles).

difficulty = mean of the percentile ranks (over field tiles) of
  n_instances   number of field/hedge instances in the tile
  small_frac    share of instances < SMALL_PX pixels
  thin_frac     share of thin instances: area / bounding-box area < THIN_FILL or bounding-box short side < THIN_SIDE px
low_field tiles (negatives: few parcels, mostly town / forest) are a different task, not an easy one -> fixed 0.5.

Second score, baseline_error = 1 - per-tile F1 of a trained run (eval_split.py --per-tile on train_3000): what that
model actually finds hard (curriculum_score=baseline_error). Tiles the run did not score get NaN.

  python difficulty.py [--check RUN_TILES_CSV] [--add-error RUN_TILES_CSV]
--check: Spearman correlation of the score with a run's per-tile F1.
--add-error: (re)write the baseline_error column from that per-tile csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import rasterio
from scipy import ndimage

from fields_data import read_index
from train_instance import ROOT

SMALL_PX, THIN_FILL, THIN_SIDE = 2000, 0.3, 15


def tile_stats(tid):
    inst = rasterio.open(ROOT / "data/tiles" / tid / "instance.tif").read(1)
    n = small = thin = 0
    for k, sl in enumerate(ndimage.find_objects(inst), 1):
        if sl is None:
            continue
        a = int((inst[sl] == k).sum())
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        n += 1
        small += a < SMALL_PX
        thin += a / (h * w) < THIN_FILL or min(h, w) < THIN_SIDE
    return dict(tile_id=tid, n_instances=n, small_frac=small / max(n, 1), thin_frac=thin / max(n, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", help="per-tile csv from eval_split.py --per-tile")
    ap.add_argument("--add-error", help="per-tile csv from eval_split.py --per-tile -> baseline_error column")
    args = ap.parse_args()
    out = ROOT / "data/difficulty.csv"
    if not out.exists():
        idx = read_index(ROOT)
        with ProcessPoolExecutor(16) as ex:
            df = pd.DataFrame(list(ex.map(tile_stats, idx.tile_id, chunksize=20)))
        df = df.merge(idx[["tile_id", "tile_type", "split"]], on="tile_id")
        field = df.tile_type == "field"
        ranks = df.loc[field, ["n_instances", "small_frac", "thin_frac"]].rank(pct=True)
        df["difficulty"] = 0.5
        df.loc[field, "difficulty"] = ranks.mean(1)
        df.to_csv(out, index=False)
        print(f"wrote {out}")
    df = pd.read_csv(out)
    if args.add_error:
        f1 = pd.read_csv(args.add_error).set_index("tile_id").f1
        df["baseline_error"] = 1 - df.tile_id.map(f1)
        df.to_csv(out, index=False)
        print(f"baseline_error from {args.add_error}: {df.baseline_error.notna().sum()} tiles")
    print(df.groupby("tile_type")[["n_instances", "small_frac", "thin_frac", "difficulty"]].describe().T.to_string())
    if args.check:
        t = pd.read_csv(args.check).merge(df, on="tile_id")
        t = t[t.tile_type == "field"]
        print(f"\nSpearman vs per-tile F1 ({len(t)} field tiles):")
        for c in ["difficulty", "n_instances", "small_frac", "thin_frac"]:
            print(f"  {c:12s} rho = {t[c].corr(t.f1, method='spearman'):+.3f}")


if __name__ == "__main__":
    main()
