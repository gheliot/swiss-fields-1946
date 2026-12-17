"""Shared helpers: config loading, logging, HTTP with retries/backoff."""
import logging
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = path.resolve().parent
    return cfg


def p(cfg, key):
    """Resolve a path from cfg['paths'] relative to the config directory."""
    return cfg["_root"] / cfg["paths"][key]


def get_logger(cfg, name):
    log_dir = p(cfg, "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.StreamHandler(), logging.FileHandler(log_dir / f"{name}.log")):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger


_session = requests.Session()
_session.headers["User-Agent"] = "swiss-fields-dataset/0.1 (EPFL research)"


def http_get(url, cfg, stream=False, **kw):
    d = cfg["download"]
    for attempt in range(d["retries"]):
        try:
            r = _session.get(url, timeout=d["timeout_s"], stream=stream, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if attempt == d["retries"] - 1:
                raise
            time.sleep(d["backoff_s"] * 2 ** attempt)


def download_file(url, dest, cfg):
    """Download to dest atomically (via .part). Skips if dest exists."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    r = http_get(url, cfg, stream=True)
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest
