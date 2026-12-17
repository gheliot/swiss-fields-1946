"""Colorization side experiment: colorize the hand-annotated 1946 tiles with an off-the-shelf colorizer (DDColor,
piddnad/ddcolor_modelscope, trained on natural photos -- not aerial imagery).

  python scripts/12_colorize_1946.py [--model ddcolor_modelscope]

DDColor predicts only the colour (Lab a/b) and keeps the input lightness L, so the grey structure of the 1946 image
is unchanged. Code: external/DDColor (git clone of github.com/piddnad/DDColor).
Writes data/hist1946_color/{tile_id}.tif (RGB uint8, same grid as hist1946.tif) and a side-by-side preview PNG.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/DDColor"))
from ddcolor import ColorizationPipeline, DDColor  # noqa: E402


def load(name, device):
    from huggingface_hub import PyTorchModelHubMixin

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    return ColorizationPipeline(DDColorHF.from_pretrained(f"piddnad/{name}").to(device), input_size=512, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ddcolor_modelscope")
    ap.add_argument("--gt-dir", default=str(ROOT / "data/hist1946_gt"))
    args = ap.parse_args()
    out = ROOT / "data/hist1946_color"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = load(args.model, device)
    tids = [p.name[:-len("_mask.png")] for p in sorted(Path(args.gt_dir).glob("*_mask.png"))]
    previews = []
    for tid in tids:
        src = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif")
        g = src.read(1)
        bgr = pipe.process(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prof = src.profile | dict(count=3, dtype="uint8", photometric="RGB")
        with rasterio.open(out / f"{tid}.tif", "w", **prof) as dst:
            dst.write(np.moveaxis(rgb, -1, 0))
        modern = np.moveaxis(rasterio.open(ROOT / "data/tiles" / tid / "image.tif").read(), 0, -1)
        previews.append(np.concatenate([np.stack([g] * 3, -1), rgb, modern], 1))
        print(tid, "colour mean RGB", rgb.reshape(-1, 3).mean(0).round(1), flush=True)
    Image.fromarray(np.concatenate(previews, 0)).resize((768, 256 * len(previews))).save(
        out / "preview_1946_colorized_modern.jpg", quality=90)


if __name__ == "__main__":
    main()
