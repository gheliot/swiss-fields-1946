"""Dataset for instance-mode Mask2Former training on the swiss-fields tiles.

Each sample: one 512 px tile resized to `size` (518 = 37 DINOv2 patches of 14 px), as 3 identical grey channels,
ImageNet-normalised; targets = one binary mask + one class per field/hedge instance (Mask2Former format).

Input modes:
  hist_aug   modern RGB -> random 1946-style grey (HistAugment) + random flips/90° rotations   [training]
  hist_fixed same augmentation but seeded by tile, so val is identical every epoch             [validation]
  gray       modern BT.601 grey (image_gray.tif)                                              [validation, ablation]
  gray_aug   modern BT.601 grey + random flips/90° rotations, no HistAugment                [training, ablation]
  hist1946   real 1946 image (hist1946.tif) -- for checking results only, never for training
  rgb_aug    modern RGB as-is (image.tif) + random flips/90° rotations    [training, colorization side experiment]
  rgb        modern RGB as-is, no augmentation                           [validation]
  (RGB modes feed the 3 real colour channels instead of 3 identical grey ones.)
Pixels marked 255 (no data, ~0.01 %) are treated as background: Mask2Former's loss has no ignore region.

Class schemes (class_table()):
  field_hedge  2 classes (field, hedge), from the semantic raster                                   [default]
  lnf8         8 land-use groups (lnf8_mapping.yaml: arable, meadows, pastures, vineyards, orchards, other perennial,
               protected crops, litter meadows; no hedges), from instance_lnf8.tif / semantic_lnf8.tif / lnf8.json
               (scripts/10_build_lnf8.py). The semantic map returned is binary (1 = any group) so field IoU = parcel IoU.
`coarse` maps every class to field (0) / hedge (1) for the metrics; `field_like` lists the classes that correspond to
the field group of label_mapping.yaml (for comparing schemes on the same field-only target).
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from hist_augment import HistAugment, tone_table  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
AUG_MODES = ("hist_aug", "rgb_aug", "gray_aug")   # random input + random flips/rotations (training modes)

def class_table(root, scheme="field_hedge"):
    """-> dict(scheme, names, coarse, field_like, suffix); JSON-serialisable, stored in the checkpoint config."""
    if scheme == "field_hedge":
        return dict(scheme=scheme, names=["field", "hedge"], coarse=[0, 1], field_like=[0], suffix="")
    assert scheme == "lnf8", scheme
    groups = yaml.safe_load((Path(root) / "lnf8_mapping.yaml").read_text())["groups"]
    names = [groups[g]["name"] for g in sorted(groups)]
    field_like = [i for i, n in enumerate(names)
                  if n in ("arable_land", "permanent_meadows", "permanent_pastures", "litter_meadows")]
    return dict(scheme=scheme, names=names, coarse=[0] * len(names), field_like=field_like, suffix="_lnf8")


def read_index(root, split=None, subset=None):
    idx = pd.read_csv(Path(root) / "data/index.csv")
    if split:
        idx = idx[idx.split == split]
    if subset:
        idx = idx[idx[subset]]
    return idx.sort_values("sample_order").reset_index(drop=True)


def to_pixel_values(grey, size):
    """HxW grey or HxWx3 RGB uint8 -> (3, size, size) normalised float tensor."""
    t = torch.from_numpy(np.ascontiguousarray(grey)).float().div(255)
    t = t[None, None] if t.ndim == 2 else t.permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0]
    return (t.expand(3, -1, -1) - MEAN) / STD


class FieldsDataset(Dataset):
    def __init__(self, root, split, mode, subset=None, size=518, tone_split="train", limit=None, classes=None):
        self.root = Path(root)
        self.classes = classes or class_table(root)
        self.tiles_dir = self.root / "data/tiles"
        self.index = read_index(root, split, subset)
        if limit:
            self.index = self.index.head(limit)
        self.mode, self.size = mode, size
        if mode.startswith("hist_"):
            tone_ids = read_index(root, tone_split).tile_id
            self.aug = HistAugment(tone_table(self.tiles_dir, tone_ids))

    def __len__(self):
        return len(self.index)

    def load_input(self, tid, rng):
        d = self.tiles_dir / tid
        if self.mode in ("hist_aug", "hist_fixed"):
            return self.aug(rasterio.open(d / "image.tif").read(), rng)
        if self.mode in ("gray", "gray_aug"):
            return rasterio.open(d / "image_gray.tif").read(1)
        if self.mode == "hist1946":
            return rasterio.open(d / "hist1946.tif").read(1)
        if self.mode in ("rgb", "rgb_aug"):
            return np.moveaxis(rasterio.open(d / "image.tif").read(), 0, -1)   # HxWx3
        raise ValueError(self.mode)

    def instance_classes(self, tid, inst, sem, ids):
        """{instance id: model class id}."""
        if self.classes["scheme"] == "field_hedge":
            # class of each instance = semantic value under it (1 field, 2 hedge) -> 0 / 1
            return {int(k): int(np.bincount(sem[inst == k], minlength=3)[1:3].argmax()) for k in ids}
        groups = {d["id"]: d["group"] for d in json.loads((self.tiles_dir / tid / "lnf8.json").read_text())["instances"]}
        return {int(k): groups[int(k)] - 1 for k in ids}

    def __getitem__(self, i):
        tid = self.index.tile_id[i]
        if self.mode in AUG_MODES:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(zlib.crc32(tid.encode()))
        grey = self.load_input(tid, rng)
        sfx = self.classes["suffix"]
        inst = rasterio.open(self.tiles_dir / tid / f"instance{sfx}.tif").read(1)
        sem = rasterio.open(self.tiles_dir / tid / f"semantic{sfx}.tif").read(1)

        if self.mode in AUG_MODES:       # aerial tiles: orientation-free
            k = int(rng.integers(4))
            grey, inst, sem = (np.rot90(a, k) for a in (grey, inst, sem))
            if rng.random() < 0.5:
                grey, inst, sem = (a[:, ::-1] for a in (grey, inst, sem))

        ids = np.unique(inst)
        ids = ids[ids > 0]
        gt_cls = self.instance_classes(tid, inst, sem, ids)
        if sfx:
            sem = np.where((sem > 0) & (sem < 255), 1, sem).astype(np.uint8)
        masks, classes = [], []
        if len(ids):
            m = torch.from_numpy(np.stack([inst == k for k in ids]).astype(np.float32))
            m = F.interpolate(m[None], size=(self.size, self.size), mode="nearest")[0]
            keep = m.flatten(1).sum(1) > 0
            masks = m[keep]
            cls = torch.tensor([gt_cls[k] for k in ids])
            classes = cls[keep]
        else:
            masks = torch.zeros((0, self.size, self.size))
            classes = torch.zeros((0,), dtype=torch.long)

        return dict(pixel_values=to_pixel_values(grey, self.size), mask_labels=masks,
                    class_labels=classes.long(), tile_id=tid, grey=np.ascontiguousarray(grey), gt_cls=gt_cls,
                    instance=np.ascontiguousarray(inst), semantic=np.ascontiguousarray(sem))


def collate(batch):
    return dict(pixel_values=torch.stack([b["pixel_values"] for b in batch]),
                mask_labels=[b["mask_labels"] for b in batch],
                class_labels=[b["class_labels"] for b in batch],
                tile_ids=[b["tile_id"] for b in batch],
                gt_cls=[b["gt_cls"] for b in batch],
                grey=[b["grey"] for b in batch],
                instance=[b["instance"] for b in batch],
                semantic=[b["semantic"] for b in batch])
