"""Step 1: download per-canton LWB Nutzungsflächen GeoPackages from geodienste.ch STAC.

Writes data/raw/labels/{CANTON}/*.gpkg and data/raw/labels/cantons.csv (availability + model version).
Resumable: existing zips are skipped.
"""
import argparse
import csv
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import download_file, get_logger, http_get, load_config, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = get_logger(cfg, "download_labels")
    out = p(cfg, "raw_labels")
    out.mkdir(parents=True, exist_ok=True)

    items = http_get(cfg["labels"]["stac_items"], cfg).json()["features"]
    want = cfg["labels"]["download_cantons"]
    jobs, rows = [], []
    for it in items:
        model, canton = it["id"].rsplit("-", 1)
        if want != "all" and canton not in want:
            continue
        a = it["assets"].get(cfg["labels"]["asset_key"])
        rows.append(dict(canton=canton, model=model, updated=it["properties"]["datetime"],
                         available=a is not None, size_bytes=(a or {}).get("file:size")))
        if a:
            jobs.append((canton, a["href"]))

    def work(canton, url):
        zpath = download_file(url, out / canton / url.rsplit("/", 1)[1], cfg)
        with zipfile.ZipFile(zpath) as z:
            for n in z.namelist():
                if n.endswith(".gpkg") and not (out / canton / n).exists():
                    z.extract(n, out / canton)
        return canton

    with ThreadPoolExecutor(cfg["download"]["max_workers"]) as ex:
        futs = {ex.submit(work, c, u): c for c, u in jobs}
        for f in as_completed(futs):
            try:
                log.info("ok %s", f.result())
            except Exception as e:
                log.error("FAILED %s: %s", futs[f], e)

    with open(out / "cantons.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["canton"]))
    log.info("%d cantons listed, %d downloadable", len(rows), len(jobs))


if __name__ == "__main__":
    main()
