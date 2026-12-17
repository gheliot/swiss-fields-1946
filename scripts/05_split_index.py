"""Steps 8-10: spatial-block split, nested train subsets, index (gpkg + csv) and summary.

Split is computed over *all* sampled tiles (so a tile's split doesn't depend on which tiles are built yet):
tiles are grouped into block_km x block_km blocks (by tile centre); blocks are shuffled and assigned greedily
to the split furthest below its target fraction (by tile count). `holdout_canton` sends a whole canton to test.
With `drop_border_train_tiles`, train tiles sharing an edge/corner with a val/test tile become split=buffer
(so no train tile directly touches an evaluation tile).

Subsets: built train tiles in sample_order (round-robin over 10 km cells, so already spread) -> the first
500 / 1500 / 3000 are nested by construction.
"""
import argparse
import json
import subprocess

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from common import get_logger, load_config, p


def assign_splits(s, cfg):
    sc = cfg["split"]
    bm = sc["block_km"] * 1000
    cx, cy = (s.minx + s.maxx) / 2, (s.miny + s.maxy) / 2
    s["block_id"] = (cx // bm).astype(int).astype(str) + "_" + (cy // bm).astype(int).astype(str)
    s["split"] = None
    if sc.get("holdout_canton"):
        s.loc[s.canton == sc["holdout_canton"], "split"] = "test"
    rest = s[s.split.isna()]
    rng = np.random.default_rng(sc["seed"])
    blocks = rest.groupby("block_id").size()
    blocks = blocks.loc[rng.permutation(blocks.index.values)]
    target = sc["fractions"]
    total = blocks.sum()
    have = {k: 0 for k in target}
    block_split = {}
    for b, n in blocks.items():
        k = max(target, key=lambda k: target[k] - have[k] / total)
        block_split[b] = k
        have[k] += n
    s.loc[s.split.isna(), "split"] = rest.block_id.map(block_split)

    if sc.get("drop_border_train_tiles", True):
        size = (s.maxx - s.minx).iloc[0]
        key = lambda x, y: (int(round(x / size)), int(round(y / size)))
        evals = {key(x, y) for x, y, sp in zip(s.minx, s.miny, s.split) if sp != "train"}
        touch = [sp == "train" and any(key(x + dx * size, y + dy * size) in evals
                                       for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                 for x, y, sp in zip(s.minx, s.miny, s.split)]
        s.loc[touch, "split"] = "buffer"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "split_index")
    root = cfg["_root"]
    tiles_dir = p(cfg, "tiles")

    s = assign_splits(pd.read_csv(p(cfg, "sampled")), cfg)
    log.info("split over all sampled tiles: %s", s.split.value_counts().to_dict())

    rows = []
    for r in s.itertuples():
        mf = tiles_dir / r.tile_id / "meta.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        rel = lambda n: str((tiles_dir / r.tile_id / n).relative_to(root))
        rows.append(dict(
            tile_id=r.tile_id, minx=r.minx, miny=r.miny, maxx=r.maxx, maxy=r.maxy, canton=r.canton,
            tile_type=r.tile_type,
            flight_year=m["flight_year"], flight_years=",".join(map(str, m["flight_years"])),
            mixed_flight_years=m["mixed_flight_years"], label_year=m["label_year"], year_gap=m["year_gap"],
            field_pct=round(100 * m["field_frac"], 2), hedge_pct=round(100 * m["hedge_frac"], 2),
            ignore_pct=round(100 * m["ignore_frac"], 2), nodata_pct=round(100 * m["nodata_frac"], 2),
            n_instances=m["n_instances"], n_field=m["n_field"], n_hedge=m["n_hedge"],
            block_id=r.block_id, split=r.split, sample_order=r.sample_order,
            image_path=rel("image.tif"), instance_path=rel("instance.tif"), semantic_path=rel("semantic.tif"),
            boundary_path=rel("boundary.tif"), meta_path=rel("meta.json")))
    idx = pd.DataFrame(rows)
    if idx.empty:
        raise SystemExit("no built tiles")

    train = idx[idx.split == "train"].sort_values("sample_order")
    for n in cfg["subsets"]["sizes"]:
        idx[f"train_{n}"] = idx.tile_id.isin(set(train.tile_id.head(n)))
        if len(train) < n:
            log.warning("only %d built train tiles, subset train_%d is incomplete", len(train), n)

    idx.to_csv(p(cfg, "index_csv"), index=False)
    g = gpd.GeoDataFrame(idx, geometry=[box(*b) for b in idx[["minx", "miny", "maxx", "maxy"]].values],
                         crs=cfg["crs"])
    g.to_file(p(cfg, "index_gpkg"), driver="GPKG")
    write_summary(idx, s, cfg, log)


def write_summary(idx, s, cfg, log):
    du = lambda path: subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split("\t")[0]
    L = ["# Dataset summary", "",
         f"Built tiles: **{len(idx)}** of {len(s)} sampled.", "",
         "## Tiles per canton and split (built)", "",
         pd.crosstab(idx.canton, idx.split, margins=True).to_markdown(), "",
         "## Split over all sampled tiles (planned)", "",
         pd.crosstab(s.canton, s.split, margins=True).to_markdown(), "",
         "## Tile type per split (planned)", "",
         pd.crosstab(s.tile_type, s.split, margins=True).to_markdown(), "",
         "## Nested train subsets", ""]
    L += [f"- train_{n}: {int(idx[f'train_{n}'].sum())} tiles, "
          f"{idx[idx[f'train_{n}']].canton.value_counts().to_dict()}, "
          f"{idx[idx[f'train_{n}']].tile_type.value_counts().to_dict()}" for n in cfg["subsets"]["sizes"]]
    L += ["", "## Class coverage (% of pixels, mean over tiles)", "",
          idx.groupby(["split", "tile_type"])[["field_pct", "hedge_pct", "ignore_pct", "nodata_pct"]]
          .mean().round(2).to_markdown(),
          "", f"Instances per tile: mean {idx.n_instances.mean():.1f}, median {idx.n_instances.median():.0f}, "
          f"max {idx.n_instances.max()}; hedge instances in {(idx.n_hedge > 0).mean():.0%} of tiles.", "",
          "## Year gap (label year - flight year)", "",
          idx.year_gap.value_counts().sort_index().rename("tiles").to_markdown(), "",
          f"Flight years: {idx.flight_year.value_counts().sort_index().to_dict()}; "
          f"tiles with mixed flight years: {int(idx.mixed_flight_years.sum())}", "",
          "## Disk usage", "",
          f"- tiles: {du(p(cfg, 'tiles'))}", f"- raw labels: {du(p(cfg, 'raw_labels'))}",
          f"- whole data/: {du(cfg['_root'] / 'data')}", ""]
    p(cfg, "summary").write_text("\n".join(L))
    log.info("wrote %s", p(cfg, "summary"))


if __name__ == "__main__":
    main()
