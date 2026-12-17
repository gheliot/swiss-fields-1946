"""Instance-mode training: frozen DINOv2 + adapter + Mask2Former head (field / hedge instances).

Model: model.create_segmentation_model(); the dataset/loop/metrics here are instance-mode
(the repo's train_segmentation.py is semantic-only). Training input = modern tiles turned into random 1946-style
greyscale (HistAugment); 1946 images themselves are never used for training.

  python train_instance.py --config configs/dinov2_base_hist.json

Outputs in <output_dir>/: train.log, metrics.jsonl (per epoch), last.pt and best.pt (trainable weights only;
rebuild with load_model()), config.json.

Every epoch is evaluated on val and on a fixed train probe (first `train_probe` tiles of the train subset, same fixed
augmentation as val) -> val_* / train_* keys in metrics.jsonl. Test is evaluated afterwards by eval_split.py.

class_scheme: field_hedge (default) or lnf8 (8 land-use groups, see fields_data.class_table).
curriculum: none (default) or difficulty -- epoch e trains on the easiest f(e) = min(1, f0 + (1 - f0) e / E_full)
share of the tiles, ranked by the `curriculum_score` column of data/difficulty.csv (see difficulty.py); each epoch
still has len(train) samples.
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, Sampler
from transformers import get_scheduler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from model import create_segmentation_model  # noqa: E402

from fields_data import FieldsDataset, class_table, collate  # noqa: E402
from fields_post import Metrics, postprocess  # noqa: E402

DEFAULTS = dict(
    output_dir="output/dinov2_base_hist",
    backbone_name="facebook/dinov2-base",
    mask2former_base="facebook/mask2former-swin-small-coco-instance",
    expected_channels=[96, 192, 384, 768],
    train_subset="train_3000",
    train_mode="hist_aug",
    val_mode="hist_fixed",
    val_limit=None,
    train_probe=400,
    class_scheme="field_hedge",
    curriculum="none",
    curriculum_f0=0.3,
    curriculum_full_epoch=12,
    curriculum_score="difficulty",   # column of data/difficulty.csv: difficulty (metadata) or baseline_error
    image_size=518,
    epochs=30,
    batch_size=8,
    lr=1e-4,
    weight_decay=0.05,
    warmup_steps=200,
    num_workers=8,
    eval_every=1,
    seed=0,
    max_steps=None,          # smoke tests
)


def build_model(cfg):
    names = cfg_classes(cfg)["names"]
    return create_segmentation_model(
        label2id={n: i for i, n in enumerate(names)}, id2label=dict(enumerate(names)), backbone_name=cfg["backbone_name"],
        expected_channels=cfg["expected_channels"], mask2former_base=cfg["mask2former_base"],
        freeze_backbone=True)


def cfg_classes(cfg):
    """Class table of a run; checkpoints from before class schemes are field/hedge."""
    return cfg.get("classes") or class_table(ROOT)


class CurriculumSampler(Sampler):
    """Each epoch: `n` indices drawn (concatenated permutations, no duplicates within one pass) from the easiest
    f(epoch) share of `order` (dataset indices sorted easy -> hard). Call set_epoch() before each epoch."""

    def __init__(self, order, n, f0, full_epoch, seed=0):
        self.order, self.n, self.f0, self.full_epoch, self.seed = list(order), n, f0, full_epoch, seed
        self.epoch = 0

    def frac(self, epoch):
        return min(1.0, self.f0 + (1 - self.f0) * epoch / max(self.full_epoch, 1))

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        pool = torch.tensor(self.order[:max(1, math.ceil(self.frac(self.epoch) * len(self.order)))])
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        reps = math.ceil(self.n / len(pool))
        idx = torch.cat([pool[torch.randperm(len(pool), generator=g)] for _ in range(reps)])[:self.n]
        return iter(idx.tolist())


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    names |= {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(ck["config"])
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected, unexpected
    return model.to(device).eval(), ck


def fields_only(gt, sem, pred, info, field_like):
    """Same target for every class scheme: field_hedge reference without hedges, predictions of field-like classes."""
    gt, sem = gt.copy(), sem.copy()
    gt[sem == 2] = 0
    sem[sem == 2] = 0
    info = [d for d in info if d["fine_id"] in field_like]
    pred = np.where(np.isin(pred, [d["id"] for d in info]), pred, 0).astype(pred.dtype)
    return gt, sem, pred, info


@torch.no_grad()
def evaluate(model, loader, device, classes, per_tile=False, target="own"):
    """-> metrics dict (and the Metrics object, whose .tiles has per-tile rows if per_tile).
    target "own": the run's own reference masks; "fields": see fields_only() (loader must use field_hedge masks)."""
    model.eval()
    m = Metrics(per_tile=per_tile)
    for b in loader:
        out = model(pixel_values=b["pixel_values"].to(device))
        for i in range(len(b["tile_ids"])):
            pred, info = postprocess(out.class_queries_logits[i], out.masks_queries_logits[i], b["instance"][i].shape[0],
                                     coarse=classes["coarse"])
            gt, sem, gt_cls = b["instance"][i], b["semantic"][i], b["gt_cls"][i]
            if target == "fields":
                gt, sem, pred, info = fields_only(gt, sem, pred, info, classes["field_like"])
                gt_cls = None
            m.add(gt, sem, pred, info, gt_cls=gt_cls, tile_id=b["tile_ids"][i])
    model.train()
    res = m.result()
    if target == "fields":
        res.pop("class_acc")
    return (res, m) if per_tile else res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--override", nargs="*", default=[], help="key=value (JSON-parsed)")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v) if v[:1] in "[{0123456789-tfn" else v
    out = Path(cfg["output_dir"])
    if not out.is_absolute():
        out = HERE / out
    out.mkdir(parents=True, exist_ok=True)
    cfg["classes"] = class_table(ROOT, cfg["class_scheme"])
    classes = cfg["classes"]
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "train.log")])
    log = logging.getLogger("train")
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and os.environ.get("MAX_GPU_MEM_FRACTION"):
        # shared GPU: fail ourselves rather than starve the other tenants
        torch.cuda.set_per_process_memory_fraction(float(os.environ["MAX_GPU_MEM_FRACTION"]))

    train_ds = FieldsDataset(ROOT, "train", cfg["train_mode"], subset=cfg["train_subset"], size=cfg["image_size"],
                             classes=classes)
    val_ds = FieldsDataset(ROOT, "val", cfg["val_mode"], size=cfg["image_size"], limit=cfg["val_limit"], classes=classes)
    probe_ds = FieldsDataset(ROOT, "train", cfg["val_mode"], subset=cfg["train_subset"], size=cfg["image_size"],
                             limit=cfg["train_probe"], classes=classes)
    log.info("train %d tiles (%s, %s), val %d tiles (%s), train probe %d, device %s, classes %s (%d)", len(train_ds),
             cfg["train_subset"], cfg["train_mode"], len(val_ds), cfg["val_mode"], len(probe_ds), device,
             cfg["class_scheme"], len(classes["names"]))
    common = dict(collate_fn=collate, num_workers=cfg["num_workers"], persistent_workers=cfg["num_workers"] > 0)
    sampler = None
    if cfg["curriculum"] == "difficulty":
        diff = pd.read_csv(ROOT / "data/difficulty.csv").set_index("tile_id")[cfg["curriculum_score"]]
        diff = diff.reindex(train_ds.index.tile_id)
        assert diff.notna().all(), f"{diff.isna().sum()} train tiles without {cfg['curriculum_score']}"
        order = sorted(range(len(train_ds)), key=lambda i: diff.iloc[i])
        sampler = CurriculumSampler(order, len(train_ds), cfg["curriculum_f0"], cfg["curriculum_full_epoch"], cfg["seed"])
    else:
        assert cfg["curriculum"] == "none", cfg["curriculum"]
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=sampler is None, sampler=sampler,
                          drop_last=True, **common)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, **common)
    probe_dl = DataLoader(probe_ds, batch_size=cfg["batch_size"], shuffle=False, **common)

    model = build_model(cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    log.info("trainable params %.1fM / total %.1fM", sum(p.numel() for p in params) / 1e6,
             sum(p.numel() for p in model.parameters()) / 1e6)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["max_steps"] or cfg["epochs"] * len(train_dl)
    sched = get_scheduler("polynomial", opt, num_warmup_steps=min(cfg["warmup_steps"], total // 10),
                          num_training_steps=total)

    step, best = 0, -1.0
    epochs = math.ceil(total / len(train_dl))
    for epoch in range(epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
            log.info("curriculum epoch %d: easiest %.0f %% of %d tiles", epoch, 100 * sampler.frac(epoch), len(train_ds))
        t0, run = time.time(), []
        for b in train_dl:
            outp = model(pixel_values=b["pixel_values"].to(device),
                         mask_labels=[m.to(device) for m in b["mask_labels"]],
                         class_labels=[c.to(device) for c in b["class_labels"]])
            outp.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run.append(outp.loss.item())
            step += 1
            if step % 50 == 0:
                log.info("epoch %d step %d/%d loss %.4f lr %.2e %.2fs/step", epoch, step, total,
                         sum(run[-50:]) / len(run[-50:]), sched.get_last_lr()[0], (time.time() - t0) / len(run))
            if step >= total:
                break
        rec = dict(epoch=epoch, step=step, train_loss=sum(run) / len(run), epoch_min=(time.time() - t0) / 60)
        if sampler is not None:
            rec["curriculum_frac"] = sampler.frac(epoch)
        if (epoch + 1) % cfg["eval_every"] == 0 or step >= total:
            rec.update({f"val_{k}": v for k, v in evaluate(model, val_dl, device, classes).items()})
            rec.update({f"train_{k}": v for k, v in evaluate(model, probe_dl, device, classes).items()})
        log.info("EPOCH %s", json.dumps(rec))
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        ck = dict(config=cfg, epoch=epoch, step=step, metrics=rec, state=trainable_state(model))
        torch.save(ck, out / "last.pt")
        if rec.get("val_f1", -1) > best:
            best = rec["val_f1"]
            torch.save(ck, out / "best.pt")
            log.info("new best val_f1 %.4f at epoch %d", best, epoch)
        if step >= total:
            break
    log.info("TRAINING DONE best val_f1 %.4f", best)


if __name__ == "__main__":
    main()
