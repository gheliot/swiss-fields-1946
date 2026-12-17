"""Figures for the report -> Final_Report/figures/*.pdf

  python report_figures.py [--only data stats curves iou 1946 gt_all] [--device cuda]

data    modern RGB | 2025 label instances | two HistAugment samples | real 1946 twin (one train tile), with a
        second row zooming into a 128 m x 128 m window at full 1 m resolution
stats   boxplots of per-tile grey level / black level / white level / grain for modern grey, HistAugment and 1946
        (reads output/image_stats.csv; run image_stats.py first), KS distance to 1946 in each panel
curves  instance F1 per epoch on the train probe and on val (diagnosing under/over-fitting)
iou     PQ vs IoU matching threshold, test (1946-style input, field-only target) and 1946 (reads output/iou_curve.csv)
1946    1946 image | hand-corrected reference | prediction of each run (reads the runs' best.pt)
gt_all  all 10 hand-corrected 1946 tiles: image | reference | final model with the val-tuned post-processing
        (reads output/dinov2_base_hist/postproc_tuned.json; run tune_postproc.py first)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from train_instance import HERE, ROOT  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "Final_Report/figures"
DATA_TILE = "2589568_1204656"
ZOOM = (128, 128, 128)          # row, column, size (px = m) of the zoom window in fig_data: roads and field edges present in both years
GT_TILES = ["2653568_1254832"]
RUNS = {"gray": "Grey only (no HistAugment)", "dinov2_base_hist": "HistAugment (ours)",
        "lnf8": "+ 8 land-use classes", "cur_meta": "+ curriculum (metadata)", "cur_error": "+ curriculum (error)"}
COLORS = {"gray": "#777777", "dinov2_base_hist": "#2a6fdb", "lnf8": "#e0782f", "cur_meta": "#2f9e6b",
          "cur_error": "#b54fa8"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def paint_instances(inst, sem=None, seed=0):
    """Instance map -> RGB, one random colour per instance, hedges (sem == 2) magenta, background black."""
    rng = np.random.default_rng(seed)
    lut = rng.uniform(0.25, 1.0, (int(inst.max()) + 1, 3))
    lut[0] = 0
    rgb = lut[inst]
    if sem is not None:
        rgb[sem == 2] = (1, 0, 1)
        rgb[sem == 255] = (1, 1, 1)
    return rgb


def panels(axes, imgs, titles):
    for ax, im, t in zip(axes, imgs, titles):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255 if im.dtype == np.uint8 else None,
                  interpolation="nearest")
        ax.set_title(t, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])


def fig_data():
    from hist_augment import HistAugment, tone_table
    from fields_data import read_index
    d = ROOT / "data/tiles" / DATA_TILE
    rgb = rasterio.open(d / "image.tif").read()
    inst = rasterio.open(d / "instance.tif").read(1)
    sem = rasterio.open(d / "semantic.tif").read(1)
    h46 = rasterio.open(d / "hist1946.tif").read(1)
    aug = HistAugment(tone_table(ROOT / "data/tiles", read_index(ROOT, "train").tile_id))
    a1, a2 = (aug(rgb, np.random.default_rng(s)) for s in (1, 2))
    imgs = [np.moveaxis(rgb, 0, -1), paint_instances(inst, sem), a1, a2, h46]
    fig, ax = plt.subplots(2, 5, figsize=(7.2, 3.3))
    panels(ax[0], imgs, ["(a) modern RGB (2024)", "(b) LWB label instances", "(c) HistAugment #1",
                         "(d) HistAugment #2", "(e) real 1946 (not used)"])
    r, c, n = ZOOM
    panels(ax[1], [im[r:r + n, c:c + n] for im in imgs], ["zoom, 1 px = 1 m"] + [""] * (len(imgs) - 1))
    from matplotlib.patches import Rectangle
    for a in ax[0]:
        a.add_patch(Rectangle((c, r), n, n, fill=False, ec="#ffd400", lw=0.9))
    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.4)
    fig.savefig(OUT / "fig_data.pdf", dpi=300)


def fig_stats():
    """Per-tile statistics over all 4000 tiles: modern grey vs HistAugment (fixed, tile-seeded) vs real 1946."""
    from scipy.stats import ks_2samp
    df = pd.read_csv(HERE / "output/image_stats.csv")
    kinds = [("grey", "modern\ngrey", "#999999"), ("histaug", "Hist-\nAugment", "#2a6fdb"), ("1946", "real\n1946", "#333333")]
    cols = [("mean", "(a) mean grey level"), ("p1", "(b) black level (p1)"), ("p99", "(c) white level (p99)"),
            ("noise", "(d) grain: noise $\\sigma$")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for ax, (c, t) in zip(axes, cols):
        data = [df[df.image == k][c].values for k, _, _ in kinds]
        bp = ax.boxplot(data, widths=0.6, showfliers=False, whis=(5, 95), patch_artist=True,
                        medianprops=dict(color="black", lw=1))
        for b, (_, _, col) in zip(bp["boxes"], kinds):
            b.set(facecolor=col, alpha=0.45, lw=0.7)
        ax.set_xticks([1, 2, 3], [lab for _, lab, _ in kinds])
        d_grey, d_aug = (ks_2samp(data[i], data[2]).statistic for i in (0, 1))
        ax.set_title(f"{t}\nKS to 1946: grey {d_grey:.2f}, HA {d_aug:.2f}", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("grey level (0-255)")
    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(OUT / "fig_stats.pdf")


def fig_gt_all(device):
    """All hand-corrected 1946 tiles, two per row: 1946 image | reference | final model (val-tuned post-processing)."""
    import json
    import torch
    from fields_data import to_pixel_values
    from fields_post import match_instances, postprocess
    from mask_png import read_mask
    from train_instance import load_model
    sel = json.loads((HERE / "output/dinov2_base_hist/postproc_tuned.json").read_text())["selected"]
    model, ck = load_model(HERE / "output/dinov2_base_hist/best.pt", device)
    idx = pd.read_csv(ROOT / "data/index.csv").set_index("tile_id")
    masks = sorted((ROOT / "data/hist1946_gt").glob("*_mask.png"))
    nrow = (len(masks) + 1) // 2
    fig, axes = plt.subplots(nrow, 6, figsize=(7.2, 1.3 * nrow + 0.1), squeeze=False)
    for i, p in enumerate(masks):
        tid = p.name[:-len("_mask.png")]
        gt, sem, _ = read_mask(p)
        h = rasterio.open(ROOT / "data/tiles" / tid / "hist1946.tif").read(1)
        with torch.no_grad():
            out = model(pixel_values=to_pixel_values(h, ck["config"]["image_size"])[None].to(device))
            pred, _ = postprocess(out.class_queries_logits[0], out.masks_queries_logits[0], h.shape[0], **sel)
        pred[sem == 255] = 0
        tp, fp, fn, _, _ = match_instances(gt, pred)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ax = axes[i // 2, 3 * (i % 2):3 * (i % 2) + 3]
        panels(ax, [h, paint_instances(gt, sem), paint_instances(pred, seed=1)],
               [f"{tid} ({idx.canton[tid]})", f"reference ({tp + fn} parcels)", f"model, F1 {f1:.2f}"])
        for a in ax:
            a.title.set_fontsize(6)
    for a in axes.ravel()[len(masks) * 3:]:
        a.axis("off")
    fig.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.4)
    fig.savefig(OUT / "fig_gt_all.pdf", dpi=250)


def fig_curves():
    """val (solid) and train-probe (dashed) F1 per epoch. The final run predates the train probe: its F1 on all 3000
    training tiles at the selected epoch (eval_train_hist_fixed.json) is drawn as a marker instead."""
    import json
    fig, ax = plt.subplots(1, 1, figsize=(3.4, 3.0))
    for run in ["dinov2_base_hist", "lnf8", "gray"]:
        f = HERE / "output" / run / "metrics.jsonl"
        if not f.exists():
            continue
        m = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines()])
        ep = m.epoch + 1
        ax.plot(ep, m.val_f1, "-", color=COLORS[run], lw=1.1, label=f"{RUNS[run]}: val")
        if "train_f1" in m:
            ax.plot(ep, m.train_f1, "--", color=COLORS[run], lw=0.9, label=f"{RUNS[run]}: train probe")
    tr = HERE / "output/dinov2_base_hist/eval_train_hist_fixed.json"
    if tr.exists():
        r = json.loads(tr.read_text())
        ax.plot(r["epoch"] + 1, r["f1"], "v", color=COLORS["dinov2_base_hist"], ms=5,
                label=f"{RUNS['dinov2_base_hist']}: all train tiles")
    ax.set_xlabel("epoch")
    ax.set_ylabel("instance F1 @ IoU 0.5")
    ax.grid(alpha=0.3)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.2, rect=(0, 0.2, 1, 1))
    fig.savefig(OUT / "fig_curves.pdf")


def fig_iou():
    df = pd.read_csv(HERE / "output/iou_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.4), sharey=True)
    for ax, s, t in zip(axes, ["test", "1946"], ["test, 1946-style (389 tiles)", "real 1946 (10 tiles)"]):
        for run, lab in RUNS.items():
            d = df[(df.run == run) & (df.set == s)]
            if len(d):
                ax.plot(d.iou_thr, d.pq, "o-", ms=2, lw=1, color=COLORS[run], label=lab)
        ax.axvline(0.5, color="#999", lw=0.6, ls="--")
        ax.set_title(t)
        ax.set_xlabel("IoU matching threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("PQ")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=6)
    fig.tight_layout(pad=0.2, w_pad=0.4, rect=(0, 0.2, 1, 1))
    fig.savefig(OUT / "fig_iou.pdf")


def fig_1946(device):
    import torch
    from mask_png import read_mask
    from predict_previews import predict
    from train_instance import cfg_classes, load_model
    runs = [r for r in ["gray", "dinov2_base_hist"] if (HERE / "output" / r / "best.pt").exists()]
    preds = {}
    for r in runs:
        model, ck = load_model(HERE / "output" / r / "best.pt", device)
        coarse = cfg_classes(ck["config"])["coarse"]
        for t in GT_TILES:
            h = rasterio.open(ROOT / "data/tiles" / t / "hist1946.tif").read(1)
            with torch.no_grad():
                preds[r, t] = predict(model, h, device, ck["config"]["image_size"], coarse)[0]
        del model
    fig, axes = plt.subplots(len(GT_TILES), 2 + len(runs), figsize=(7.2, 1.85 * len(GT_TILES) + 0.2), squeeze=False)
    for i, t in enumerate(GT_TILES):
        gt, sem, _ = read_mask(ROOT / "data/hist1946_gt" / f"{t}_mask.png")
        h = rasterio.open(ROOT / "data/tiles" / t / "hist1946.tif").read(1)
        imgs = [h, paint_instances(gt, sem)] + [paint_instances(preds[r, t], seed=1) for r in runs]
        titles = ["(a) 1946 image", "(b) hand-corrected reference"] + [f"({'cdef'[k]}) {RUNS[r]}"
                                                                         for k, r in enumerate(runs)]
        panels(axes[i], imgs, titles if i == 0 else [""] * len(imgs))
    fig.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.3)
    fig.savefig(OUT / "fig_1946.pdf", dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["data", "stats", "curves", "iou", "1946", "gt_all"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        {"data": fig_data, "stats": fig_stats, "curves": fig_curves, "iou": fig_iou,
         "1946": lambda: fig_1946(args.device), "gt_all": lambda: fig_gt_all(args.device)}[name]()
        print("done", name)


if __name__ == "__main__":
    main()
