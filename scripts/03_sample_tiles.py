"""Step 4: score every 512 m grid tile in the training cantons and sample a spread-out subset.

For each training canton, `field` polygons (from all canton files, so cross-border areas count) and the
labelled-canton coverage are rasterized at `screen_res_m`; per-tile fractions come from block sums.
A tile belongs to the canton containing its centre. Two pools are written to candidates.gpkg:
  tile_type=field      field fraction >= min_field_fraction
  tile_type=low_field  field fraction below that, but inside farmland (mean field fraction of the surrounding
                       low_field.neighbourhood_tiles^2 tiles >= low_field.min_neighbourhood_field_fraction):
                       towns, villages, forest edges, i.e. scenes the model must learn to leave empty.
Both need >= min_labelled_fraction. Each pool is ordered round-robin over `sample_cell_km` cells (random order
within and across cells), then the pools are interleaved so every prefix holds `low_field.fraction` low-field
tiles. sampled_tiles.csv keeps that order (nested subsets are prefixes of it).
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

from common import get_logger, load_config, p
from labels import LabelReader, labelled_cantons


def score_canton(canton, cantons, reader, cfg, log):
    t = cfg["tiling"]
    size = t["tile_size_px"] * t["resolution_m"]
    ox, oy = t["grid_origin"]
    r = t["screen_res_m"]
    k = int(size / r)

    geom = cantons.loc[cantons.canton == canton, "geometry"].iloc[0]
    minx, miny, maxx, maxy = geom.bounds
    x0 = ox + np.floor((minx - ox) / size) * size
    y0 = oy + np.floor((miny - oy) / size) * size
    nx = int(np.ceil((maxx - x0) / size))
    ny = int(np.ceil((maxy - y0) / size))
    bbox = (x0, y0, x0 + nx * size, y0 + ny * size)
    tr = from_origin(x0, bbox[3], r, r)
    shape = (ny * k, nx * k)

    labels = reader.read(bbox)
    fields = labels.geometry[labels.group == "field"]
    log.info("%s: %d label polygons in bbox, %d field, grid %dx%d tiles", canton, len(labels), len(fields), nx, ny)
    fmask = rasterize(((g, 1) for g in fields), out_shape=shape, transform=tr, dtype="uint8")
    covered = cantons[cantons.canton.isin(labelled_cantons(cfg))].geometry
    cmask = rasterize(((g, 1) for g in covered), out_shape=shape, transform=tr, dtype="uint8")

    def frac(m):   # rows go north -> south
        return m.reshape(ny, k, nx, k).mean(axis=(1, 3))

    ff, lf = frac(fmask), frac(cmask)
    lo = t["low_field"]
    nf = box_mean(ff, lo["neighbourhood_tiles"])
    rows = []
    for j in range(ny):
        ty = bbox[3] - (j + 1) * size          # tile lower edge
        for i in range(nx):
            if lf[j, i] < t["min_labelled_fraction"]:
                continue
            if ff[j, i] >= t["min_field_fraction"]:
                kind = "field"
            elif nf[j, i] >= lo["min_neighbourhood_field_fraction"]:
                kind = "low_field"
            else:
                continue
            tx = x0 + i * size
            rows.append(dict(tile_id=f"{int(tx)}_{int(ty)}", minx=tx, miny=ty, maxx=tx + size, maxy=ty + size,
                             tile_type=kind, screen_field_frac=round(float(ff[j, i]), 4),
                             screen_neigh_field_frac=round(float(nf[j, i]), 4),
                             screen_labelled_frac=round(float(lf[j, i]), 4)))
    df = pd.DataFrame(rows)
    g = gpd.GeoDataFrame(df, geometry=[box(*b) for b in df[["minx", "miny", "maxx", "maxy"]].values],
                         crs="EPSG:2056")
    # assign to the canton containing the tile centre; keep only this canton's tiles
    centres = gpd.GeoDataFrame(geometry=g.geometry.centroid, crs="EPSG:2056")
    hit = gpd.sjoin(centres, cantons[["canton", "geometry"]], predicate="within", how="left")
    g["canton"] = hit.groupby(level=0).canton.first()
    g = g[g.canton == canton]
    log.info("%s: candidate tiles %s", canton, g.tile_type.value_counts().to_dict())
    return g


def box_mean(a, n):
    """Mean over the n x n window centred on each cell (window clipped at the array edge)."""
    r = n // 2
    pad = lambda x: np.pad(x, r, constant_values=0)
    c = pad(a).cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = lambda c: c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    cnt = np.pad(np.ones_like(a), r).cumsum(0).cumsum(1)
    cnt = np.pad(cnt, ((1, 0), (1, 0)))
    return s(c) / s(cnt)


def interleave(pos, neg, neg_frac, n_total):
    """Merge two ordered pools so that every prefix holds ~neg_frac of `neg`."""
    n_neg = min(len(neg), int(round(n_total * neg_frac)))
    n_pos = min(len(pos), n_total - n_neg)
    pos, neg = pos.head(n_pos).copy(), neg.head(n_neg).copy()
    pos["_k"] = (np.arange(n_pos) + 0.5) / max(n_pos, 1)
    neg["_k"] = (np.arange(n_neg) + 0.5) / max(n_neg, 1)
    out = pd.concat([pos, neg]).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
    out["sample_order"] = np.arange(len(out))
    return out


def round_robin(g, cell_m, seed):
    rng = np.random.default_rng(seed)
    g = g.copy()
    g["sample_cell"] = ((g.minx // cell_m).astype(int).astype(str) + "_" + (g.miny // cell_m).astype(int).astype(str))
    g["_r"] = rng.random(len(g))
    g["rank_in_cell"] = g.sort_values("_r").groupby("sample_cell").cumcount()
    cell_order = {c: rng.random() for c in g.sample_cell.unique()}
    g["_c"] = g.sample_cell.map(cell_order)
    g = g.sort_values(["rank_in_cell", "_c"]).drop(columns=["_r", "_c"]).reset_index(drop=True)
    g["sample_order"] = np.arange(len(g))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "sample_tiles")
    t = cfg["tiling"]

    cantons = gpd.read_file(p(cfg, "boundaries"))
    reader = LabelReader(cfg)
    missing = [c for c in t["train_cantons"] if c not in reader.files]
    if missing:
        raise SystemExit(f"no labels for training cantons {missing}")

    cand = pd.concat([score_canton(c, cantons, reader, cfg, log) for c in t["train_cantons"]], ignore_index=True)
    cand = gpd.GeoDataFrame(cand, crs="EPSG:2056")
    cell_m = t["sample_cell_km"] * 1000
    pos = round_robin(cand[cand.tile_type == "field"], cell_m, t["seed"])
    neg = round_robin(cand[cand.tile_type == "low_field"], cell_m, t["seed"] + 1)
    pd.concat([pos, neg]).drop(columns="sample_order").to_file(p(cfg, "candidates"), driver="GPKG")

    sampled = interleave(pos, neg, t["low_field"]["fraction"], t["max_tiles_total"])
    sampled.drop(columns="geometry").to_csv(p(cfg, "sampled"), index=False)
    log.info("candidates: %s", pd.crosstab(cand.canton, cand.tile_type).to_dict())
    log.info("sampled %d tiles: %s, from %d cells", len(sampled),
             pd.crosstab(sampled.canton, sampled.tile_type).to_dict(), sampled.sample_cell.nunique())


if __name__ == "__main__":
    main()
