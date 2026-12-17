"""Step 10: 8-group land-use instance masks (lnf8_mapping.yaml) for every built tile, next to the original masks.

Per tile writes data/tiles/{id}/
  instance_lnf8.tif  uint16, one ID per polygon of the 8 groups, 0 = none
  semantic_lnf8.tif  uint8, 0 = background, 1..8 = group, 255 = no data (copied from semantic.tif)
  lnf8.json          instance table (id, group, group_name, lnf_code, nutzung, t_id, area_px) + check
Polygons are read and burnt exactly like 04_build_tiles.py (all non-overlay polygons, largest first), so instances
of field codes are pixel-identical to instance.tif; `check.field_px_mismatch` counts pixels where that is violated.
Resumable: tiles with lnf8.json are skipped (--force to redo).
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import rasterize
from shapely.geometry import box

from common import get_logger, load_config, p
from labels import LabelReader

_ctx = {}


def load_groups(path):
    m = yaml.safe_load(open(path))["groups"]
    code2group, names = {}, {}
    for g, spec in m.items():
        names[int(g)] = spec["name"]
        for c in spec.get("codes", []):
            code2group[c] = int(g)
        for lo, hi in spec.get("ranges", []):
            for c in range(lo, hi + 1):
                code2group[c] = int(g)
    return code2group, names


def init(cfg_path):
    cfg = load_config(cfg_path)
    _ctx.update(cfg=cfg, reader=LabelReader(cfg))
    _ctx["code2group"], _ctx["names"] = load_groups(cfg["_root"] / "lnf8_mapping.yaml")


def build(tid, force=False):
    cfg, code2group, names = _ctx["cfg"], _ctx["code2group"], _ctx["names"]
    d = p(cfg, "tiles") / tid
    if (d / "lnf8.json").exists() and not force:
        return "skipped"
    src = rasterio.open(d / "semantic.tif")
    old_sem, transform, size = src.read(1), src.transform, src.width
    old_inst = rasterio.open(d / "instance.tif").read(1)
    bbox = tuple(src.bounds)

    labels = _ctx["reader"].read(bbox)
    labels = labels[labels.intersects(box(*bbox))]
    labels = labels.assign(_area=labels.geometry.area).sort_values("_area", ascending=False).reset_index(drop=True)
    poly = rasterize(((g, i + 1) for i, g in enumerate(labels.geometry)), out_shape=(size, size),
                     transform=transform, dtype="uint32") if len(labels) else np.zeros((size, size), np.uint32)
    nodata = old_sem == 255
    poly[nodata] = 0

    grp = np.array([0] + [code2group.get(int(c), 0) for c in labels.lnf_code], np.uint8)
    present, counts = np.unique(poly[poly > 0], return_counts=True)
    lut = np.zeros(len(labels) + 1, np.uint16)
    instances = []
    for pid, cnt in zip(present, counts):
        g = int(grp[pid])
        if g == 0:
            continue
        row = labels.iloc[pid - 1]
        iid = len(instances) + 1
        lut[pid] = iid
        instances.append(dict(id=iid, group=g, group_name=names[g], lnf_code=int(row.lnf_code), nutzung=row.nutzung,
                              t_id=int(row.t_id), area_px=int(cnt)))
    inst = lut[poly]
    sem = grp[poly]
    sem[nodata] = 255

    # field pixels of the original masks must be instances of groups 1-3 / 8 here
    old_field = (old_inst > 0) & (old_sem == 1)
    mismatch = int((old_field & ~np.isin(sem, [1, 2, 3, 8])).sum())

    prof = src.profile
    prof.update(dtype="uint16", nodata=None)
    with rasterio.open(d / "instance_lnf8.tif", "w", **prof) as dst:
        dst.write(inst, 1)
    prof.update(dtype="uint8", nodata=255)
    with rasterio.open(d / "semantic_lnf8.tif", "w", **prof) as dst:
        dst.write(sem, 1)
    n_by_group = Counter(names[i["group"]] for i in instances)
    (d / "lnf8.json").write_text(json.dumps(dict(tile_id=tid, n_instances=len(instances), n_by_group=n_by_group,
                                                 check=dict(field_px_mismatch=mismatch), instances=instances),
                                            ensure_ascii=False, indent=1))
    return "ok" if mismatch == 0 else "mismatch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "build_lnf8")
    tiles = list(pd.read_csv(p(cfg, "index_csv")).sort_values("sample_order").tile_id)
    if args.limit:
        tiles = tiles[:args.limit]
    status = Counter()
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.config,)) as ex:
        futs = {ex.submit(build, t, args.force): t for t in tiles}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                status[r] += 1
                if r == "mismatch":
                    log.warning("field pixel mismatch in %s", futs[f])
            except Exception as e:
                status["failed"] += 1
                log.error("FAILED %s: %r", futs[f], e)
            if i % 200 == 0:
                log.info("%d/%d %s", i, len(tiles), dict(status))
    log.info("done %d tiles: %s", len(tiles), dict(status))


if __name__ == "__main__":
    main()
