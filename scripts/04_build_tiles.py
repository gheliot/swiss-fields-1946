"""Steps 5-7: imagery + year matching + label rasters for each sampled tile.

Per tile, writes data/tiles/{tile_id}/:
  image.tif     RGB uint8, 1 m, LV95. Read from the 0.2 m internal overview of the 10 cm SWISSIMAGE COG
                over HTTP (windowed range requests, nothing stored on disk), then 5x5 block mean.
  instance.tif  uint16, one ID per field/hedge polygon, 0 = none
  semantic.tif  uint8, 0 = ignore/background, 1 = field, 2 = hedge, 255 = no data
                (outside the labelled cantons, or no imagery)
  boundary.tif  uint8, 1 where a pixel's right or lower neighbour has a different instance ID
  meta.json     tile stats, flight/label years, and the instance table (id -> class, lnf_code, t_id).
                Written last: a tile with meta.json is done (resumable).

Usage: python 04_build_tiles.py [--pilot] [--limit N]
"""
import argparse
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.prepared import prep

from common import get_logger, http_get, load_config, p
from labelmap import SEMANTIC
from labels import LabelReader, labelled_cantons

GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="FALSE")
TO_WGS84 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
CLASS_NAMES = {1: "field", 2: "hedge"}


# ---------------------------------------------------------------- imagery lookup
class ImageryIndex:
    """1 km cell 'E-N' -> {flight_year: 10 cm COG href}, from the swisstopo STAC, cached on disk."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.path = p(cfg, "imagery_cache")
        self.cells = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.lock = threading.Lock()

    def lookup(self, bbox):
        km = self.cfg["imagery"]["item_size_m"]
        keys = [f"{e // 1000}-{n // 1000}"
                for e in range(int(bbox[0]) // km * km, int(np.ceil(bbox[2] / km)) * km, km)
                for n in range(int(bbox[1]) // km * km, int(np.ceil(bbox[3] / km)) * km, km)]
        if any(k not in self.cells for k in keys):
            self._query(bbox, keys)
        return {k: self.cells[k] for k in keys}

    def _query(self, bbox, keys):
        icfg = self.cfg["imagery"]
        lo = TO_WGS84.transform(bbox[0] + 1, bbox[1] + 1)
        hi = TO_WGS84.transform(bbox[2] - 1, bbox[3] - 1)
        url = (f"{icfg['stac_api']}/collections/{icfg['collection']}/items"
               f"?bbox={min(lo[0], hi[0])},{min(lo[1], hi[1])},{max(lo[0], hi[0])},{max(lo[1], hi[1])}&limit=100")
        found = {}
        while url:
            d = http_get(url, self.cfg).json()
            for f in d["features"]:
                # id: swissimage-dop10_{year}_{E}-{N}
                _, year, cell = f["id"].split("_")
                href = next(a["href"] for a in f["assets"].values() if a.get("gsd") == icfg["asset_gsd"])
                found.setdefault(cell, {})[int(year)] = href
            url = next((l["href"] for l in d.get("links", []) if l["rel"] == "next"), None)
        with self.lock:
            for k in keys:
                self.cells[k] = {str(y): h for y, h in found.get(k, {}).items()}

    def save(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cells))


def choose_year(cells, label_year):
    """One flight year for the whole tile if possible (no seams), closest to label_year (ties -> later)."""
    years = [set(map(int, c)) for c in cells.values() if c]
    if not years:
        return None, {}
    key = lambda y: (abs(y - label_year), -y)
    common = set.intersection(*years)
    if common:
        y = min(common, key=key)
        return y, {k: y for k, c in cells.items() if c}
    return None, {k: min(map(int, c), key=key) for k, c in cells.items() if c}


def read_image(bbox, cells, chosen, cfg):
    """Mosaic the 0.2 m overview windows of all cells, then block-average to the output resolution."""
    icfg, t = cfg["imagery"], cfg["tiling"]
    r = icfg["overview_res_m"]
    f = int(round(t["resolution_m"] / r))
    n = t["tile_size_px"] * f
    canvas = np.zeros((3, n, n), np.uint8)
    valid = np.zeros((n, n), bool)
    with rasterio.Env(**GDAL_ENV):
        for k, year in chosen.items():
            href = cells[k][str(year)]
            with rasterio.open(href, overview_level=icfg["overview_level"]) as src:
                assert abs(src.res[0] - r) < 1e-6, f"unexpected overview res {src.res} for {href}"
                ib = src.bounds
                ob = (max(bbox[0], ib.left), max(bbox[1], ib.bottom), min(bbox[2], ib.right), min(bbox[3], ib.top))
                if ob[0] >= ob[2] or ob[1] >= ob[3]:
                    continue
                a = src.read(window=from_bounds(*ob, src.transform).round_offsets().round_lengths())
                c0 = int(round((ob[0] - bbox[0]) / r))
                r0 = int(round((bbox[3] - ob[3]) / r))
                canvas[:, r0:r0 + a.shape[1], c0:c0 + a.shape[2]] = a
                valid[r0:r0 + a.shape[1], c0:c0 + a.shape[2]] = True
    m = t["tile_size_px"]
    img = canvas.reshape(3, m, f, m, f).mean(axis=(2, 4))
    img_valid = valid.reshape(m, f, m, f).all(axis=(1, 3))
    return np.round(img).astype(np.uint8), img_valid


# ---------------------------------------------------------------- labels
def rasterize_labels(labels, coverage, img_valid, transform, size):
    """Polygons are burnt largest-first so smaller polygons nested in / overlapping larger ones win."""
    labels = labels.assign(_area=labels.geometry.area).sort_values("_area", ascending=False).reset_index(drop=True)
    poly = rasterize(((g, i + 1) for i, g in enumerate(labels.geometry)), out_shape=(size, size),
                     transform=transform, dtype="uint32") if len(labels) else np.zeros((size, size), np.uint32)

    group_sem = np.array([0] + [SEMANTIC[g] for g in labels.group], np.uint8)
    semantic = group_sem[poly]
    nodata = ~img_valid
    if coverage is not None:
        cov = rasterize([(coverage, 1)], out_shape=(size, size), transform=transform, dtype="uint8") \
            if not coverage.is_empty else np.zeros((size, size), np.uint8)
        nodata |= cov == 0
    semantic[nodata] = 255

    # instance IDs 1..n for field/hedge polygons that are visible in the tile
    poly[nodata] = 0
    present, counts = np.unique(poly[poly > 0], return_counts=True)
    lut = np.zeros(len(labels) + 1, np.uint16)
    instances = []
    for pid, cnt in zip(present, counts):
        row = labels.iloc[pid - 1]
        if row.group not in ("field", "hedge"):
            continue
        iid = len(instances) + 1
        lut[pid] = iid
        instances.append(dict(id=iid, class_id=SEMANTIC[row.group], class_name=row.group,
                              lnf_code=int(row.lnf_code), nutzung=row.nutzung, t_id=int(row.t_id),
                              src_canton=row.src_canton, area_px=int(cnt)))
    instance = lut[poly]

    b = np.zeros_like(instance, dtype=np.uint8)
    dx = instance[:, :-1] != instance[:, 1:]
    dy = instance[:-1, :] != instance[1:, :]
    b[:, :-1] |= dx & (np.maximum(instance[:, :-1], instance[:, 1:]) > 0)
    b[:-1, :] |= dy & (np.maximum(instance[:-1, :], instance[1:, :]) > 0)
    return instance, semantic, b, instances


def write_tif(path, arr, transform, nodata=None):
    arr = arr if arr.ndim == 3 else arr[None]
    prof = dict(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0], dtype=arr.dtype,
                crs="EPSG:2056", transform=transform, compress="deflate", tiled=True, blockxsize=256,
                blockysize=256, nodata=nodata)
    if arr.shape[0] == 3:
        prof["photometric"] = "RGB"
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)


# ---------------------------------------------------------------- per tile
def build_tile(row, ctx):
    cfg, reader, imgidx, coverage = ctx["cfg"], ctx["reader"], ctx["imgidx"], ctx["coverage"]
    t = cfg["tiling"]
    out = p(cfg, "tiles") / row.tile_id
    if (out / "meta.json").exists():
        return "skipped"
    size = t["tile_size_px"]
    bbox = (row.minx, row.miny, row.maxx, row.maxy)
    transform = from_origin(row.minx, row.maxy, t["resolution_m"], t["resolution_m"])

    labels = reader.read(bbox)
    labels = labels[labels.intersects(box(*bbox))]
    label_years = Counter(labels.bezugsjahr.dropna().astype(int))
    label_year = label_years.most_common(1)[0][0] if label_years else None

    cells = imgidx.lookup(bbox)
    year, chosen = choose_year(cells, label_year or 2025)
    if not chosen:
        raise RuntimeError("no SWISSIMAGE item covers this tile")
    img, img_valid = read_image(bbox, cells, chosen, cfg)

    tile_box = box(*bbox)
    cov = coverage.intersection(tile_box) if not ctx["coverage_prep"].contains(tile_box) else None
    instance, semantic, boundary, instances = rasterize_labels(labels, cov, img_valid, transform, size)

    out.mkdir(parents=True, exist_ok=True)
    write_tif(out / "image.tif", img, transform)
    write_tif(out / "instance.tif", instance, transform)
    write_tif(out / "semantic.tif", semantic, transform, nodata=255)
    write_tif(out / "boundary.tif", boundary, transform)

    flight_years = sorted(set(chosen.values()))
    n = size * size
    meta = dict(tile_id=row.tile_id, bbox=list(bbox), canton=row.canton, tile_type=row.tile_type,
                flight_year=year if year is not None else min(flight_years),
                flight_years=flight_years, mixed_flight_years=year is None,
                imagery_items={k: cells[k][str(y)].rsplit("/", 1)[1] for k, y in chosen.items()},
                label_year=label_year, label_years=dict(label_years),
                year_gap=(label_year - (year if year is not None else min(flight_years))) if label_year else None,
                field_frac=round(float((semantic == 1).sum() / n), 4),
                hedge_frac=round(float((semantic == 2).sum() / n), 4),
                ignore_frac=round(float((semantic == 0).sum() / n), 4),
                nodata_frac=round(float((semantic == 255).sum() / n), 4),
                n_instances=len(instances), n_field=sum(i["class_id"] == 1 for i in instances),
                n_hedge=sum(i["class_id"] == 2 for i in instances),
                sample_order=int(row.sample_order), sample_cell=row.sample_cell,
                instances=instances)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--pilot", action="store_true", help="only the first pilot.n_tiles tiles of pilot.canton")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "build_tiles")

    tiles = pd.read_csv(p(cfg, "sampled")).sort_values("sample_order")
    if args.pilot:
        tiles = tiles[tiles.canton == cfg["pilot"]["canton"]].head(cfg["pilot"]["n_tiles"])
    if args.limit:
        tiles = tiles.head(args.limit)

    cantons = gpd.read_file(p(cfg, "boundaries"))
    coverage = unary_union(cantons[cantons.canton.isin(labelled_cantons(cfg))].geometry.values)
    ctx = dict(cfg=cfg, reader=LabelReader(cfg), imgidx=ImageryIndex(cfg), coverage=coverage,
               coverage_prep=prep(coverage))

    status = Counter()
    with ThreadPoolExecutor(cfg["imagery"]["max_workers"]) as ex:
        futs = {ex.submit(build_tile, r, ctx): r.tile_id for r in tiles.itertuples()}
        for i, f in enumerate(as_completed(futs), 1):
            tid = futs[f]
            try:
                status[f.result()] += 1
            except Exception as e:
                status["failed"] += 1
                log.error("FAILED %s: %r", tid, e)
            if i % 50 == 0:
                ctx["imgidx"].save()
                log.info("%d/%d %s", i, len(tiles), dict(status))
    ctx["imgidx"].save()
    log.info("done %d tiles: %s", len(tiles), dict(status))


if __name__ == "__main__":
    main()
