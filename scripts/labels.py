"""Read LWB label polygons (any bbox, across canton files) with their training group attached."""
import geopandas as gpd
import pandas as pd
import pyogrio

from common import p
from labelmap import LabelMap

COLUMNS = ["t_id", "bezugsjahr", "lnf_code", "nutzung", "ist_ueberlagernd", "kanton"]


def canton_gpkgs(cfg):
    return {f.parts[-3]: f for f in sorted(p(cfg, "raw_labels").glob("*/geopackage/*.gpkg"))}


def labelled_cantons(cfg):
    """Cantons whose labels we have. BS data is contained in the BL file (per geodienste.ch)."""
    have = set(canton_gpkgs(cfg))
    if "BL" in have:
        have.add("BS")
    return sorted(have)


def gpkg_bounds(path):
    return pyogrio.read_info(path)["total_bounds"]


class LabelReader:
    def __init__(self, cfg):
        self.bounds = {c: gpkg_bounds(f) for c, f in canton_gpkgs(cfg).items()}
        # empty files (e.g. BS, whose data lives in BL) have no bounds
        self.files = {c: f for c, f in canton_gpkgs(cfg).items() if self.bounds[c] is not None}
        self.lm = LabelMap(cfg["_root"] / cfg["paths"]["label_mapping"])

    def read(self, bbox, keep_overlay=False):
        """All label polygons intersecting bbox=(minx, miny, maxx, maxy), with `group` column."""
        parts = []
        for c, f in self.files.items():
            b = self.bounds[c]
            if b[0] > bbox[2] or b[2] < bbox[0] or b[1] > bbox[3] or b[3] < bbox[1]:
                continue
            g = pyogrio.read_dataframe(f, columns=COLUMNS, bbox=tuple(bbox))
            if len(g):
                g["src_canton"] = c
                parts.append(g)
        if not parts:
            return gpd.GeoDataFrame(columns=COLUMNS + ["src_canton", "group", "geometry"],
                                    geometry="geometry", crs="EPSG:2056")
        g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:2056")
        g["group"] = g.lnf_code.map(self.lm.group)
        if not keep_overlay:
            g = g[g.group != "overlay"]
        return g.reset_index(drop=True)
