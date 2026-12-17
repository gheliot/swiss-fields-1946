"""Step 1b: download swissBOUNDARIES3D canton polygons (swisstopo) and write data/raw/cantons.gpkg.

Used for (a) assigning tiles to cantons, (b) the semantic `no data` (255) mask: everything outside the
cantons whose labels we actually have is unknown, not background.
"""
import argparse
import zipfile

import geopandas as gpd
import pyogrio

from common import download_file, get_logger, http_get, load_config, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "download_boundaries")
    bcfg = cfg["boundaries"]
    out = p(cfg, "boundaries")
    if out.exists():
        log.info("exists: %s", out)
        return

    item = http_get(f"{cfg['imagery']['stac_api']}/collections/{bcfg['collection']}/items/{bcfg['item']}", cfg).json()
    href = next(a["href"] for a in item["assets"].values() if "geopackage" in a.get("type", ""))
    raw = cfg["_root"] / "data/raw/boundaries"
    zpath = download_file(href, raw / href.rsplit("/", 1)[1], cfg)
    with zipfile.ZipFile(zpath) as z:
        gpkg = next(n for n in z.namelist() if n.endswith(".gpkg"))
        z.extract(gpkg, raw)
    src = raw / gpkg
    layer = next(n for n, _ in pyogrio.list_layers(src) if "kantonsgebiet" in n.lower())
    g = gpd.read_file(src, layer=layer)
    log.info("layer %s columns %s", layer, list(g.columns))
    g = g[[bcfg["canton_number_field"], "geometry"]].rename(columns={bcfg["canton_number_field"]: "kt_nr"})
    g["canton"] = g.kt_nr.map(CANTON_CODES)
    # 3D -> 2D, one (multi)polygon per canton
    g = g.dissolve("canton", as_index=False)[["canton", "geometry"]]
    g["geometry"] = g.geometry.force_2d()
    g.to_file(out, driver="GPKG")
    log.info("wrote %s (%d cantons)", out, len(g))


# official BFS canton numbers
CANTON_CODES = {1: "ZH", 2: "BE", 3: "LU", 4: "UR", 5: "SZ", 6: "OW", 7: "NW", 8: "GL", 9: "ZG", 10: "FR",
                11: "SO", 12: "BS", 13: "BL", 14: "SH", 15: "AR", 16: "AI", 17: "SG", 18: "GR", 19: "AG",
                20: "TG", 21: "TI", 22: "VD", 23: "VS", 24: "NE", 25: "GE", 26: "JU"}

if __name__ == "__main__":
    main()
