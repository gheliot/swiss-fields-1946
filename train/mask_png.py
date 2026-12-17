"""Colour-PNG instance masks for the hand-corrected 1946 tiles (format spec: data/hist1946_gt/README.md).

  black   (0, 0, 0)       no field / no hedge
  white   (255, 255, 255) uncertain -> ignored in evaluation (semantic 255)
  magenta (255, 0, 255)   hedge; every 8-connected component is one hedge instance
  any other colour        one field parcel per colour
"""
import numpy as np
from PIL import Image
from scipy import ndimage

BLACK, WHITE, HEDGE = (0, 0, 0), (255, 255, 255), (255, 0, 255)
MIN_PX = 10      # colour regions smaller than this are paint strays -> background (reported)


def palette(n, seed=0):
    """n distinct field colours, away from black / white / magenta."""
    rng = np.random.default_rng(seed)
    cols, seen = [], {BLACK, WHITE, HEDGE}
    while len(cols) < n:
        c = tuple(int(v) for v in rng.integers(30, 226, 3))
        if c not in seen:
            seen.add(c)
            cols.append(c)
    return cols


def instances_to_rgb(inst, info, seed=0):
    """Instance map + postprocess info (class_id 0 field / 1 hedge) -> HxWx3 uint8 in the mask format."""
    rgb = np.zeros(inst.shape + (3,), np.uint8)
    cols = iter(palette(len(info), seed))
    for d in info:
        rgb[inst == d["id"]] = HEDGE if d["class_id"] == 1 else next(cols)
    return rgb


def rgb_to_instances(rgb):
    """HxWx3 uint8 -> (instance uint16, semantic uint8 [0 bg, 1 field, 2 hedge, 255 ignore], warnings)."""
    rgb = np.asarray(rgb)[..., :3].astype(np.int64)
    key = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    k = lambda c: (c[0] << 16) | (c[1] << 8) | c[2]  # noqa: E731
    inst = np.zeros(key.shape, np.uint16)
    sem = np.zeros(key.shape, np.uint8)
    sem[key == k(WHITE)] = 255
    warnings, n = [], 0
    hedge_cc, nh = ndimage.label(key == k(HEDGE), structure=np.ones((3, 3)))
    regions = [(hedge_cc == i, 2) for i in range(1, nh + 1)]
    for c in np.unique(key):
        if c in (k(BLACK), k(WHITE), k(HEDGE)):
            continue
        regions.append((key == c, 1))
    for m, cls in regions:
        if m.sum() < MIN_PX:
            warnings.append(f"{'hedge' if cls == 2 else 'field'} region of {int(m.sum())} px dropped")
            continue
        n += 1
        inst[m] = n
        sem[m] = cls
    return inst, sem, warnings


def read_mask(path):
    return rgb_to_instances(np.array(Image.open(path).convert("RGB")))
