"""Mask2Former outputs -> non-overlapping instance map, and simple instance metrics.

Post-processing (panoptic-style, per image):
  score_q = max class prob over {field, hedge} (no-object excluded); keep queries with score > score_thr;
  every pixel goes to the kept query maximising score_q * sigmoid(mask_q), if that query's mask prob > mask_thr;
  a query whose surviving area is < overlap_keep of its own (mask > mask_thr) area, or < min_area px, is dropped.
With a fine class scheme (`coarse` = class -> field 0 / hedge 1), score_q is the summed probability of the fine
classes of the best coarse class, `class_id` is that coarse class and `fine_id` the most likely fine class, so the
metrics stay comparable across schemes. For field_hedge, coarse = [0, 1] gives exactly the plain max.
"""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def postprocess(class_logits, mask_logits, out_size, score_thr=0.5, mask_thr=0.5, overlap_keep=0.8, min_area=10,
                coarse=None):
    probs = class_logits.softmax(-1)[:, :-1]
    fine_labels = probs.argmax(-1)
    if coarse:
        # score = summed probability of all fine classes of the best coarse class (field / hedge)
        onehot = F.one_hot(torch.tensor(coarse, device=probs.device), 2).to(probs.dtype)
        probs = probs @ onehot
    scores, labels = probs.max(-1)
    keep = scores > score_thr
    inst = np.zeros((out_size, out_size), np.uint16)
    info = []
    if keep.sum() == 0:
        return inst, info
    m = F.interpolate(mask_logits[keep][None].float(), size=(out_size, out_size), mode="bilinear",
                      align_corners=False)[0].sigmoid()
    s, lab, fine_lab = scores[keep], labels[keep], fine_labels[keep]
    weighted = s[:, None, None] * m
    owner = weighted.argmax(0)
    for q in range(len(s)):
        own = (m[q] > mask_thr)
        final = own & (owner == q)
        a_own, a_fin = int(own.sum()), int(final.sum())
        if a_fin < min_area or a_own == 0 or a_fin / a_own < overlap_keep:
            continue
        iid = len(info) + 1
        inst[final.cpu().numpy()] = iid
        info.append(dict(id=iid, class_id=int(lab[q]), fine_id=int(fine_lab[q]), score=float(s[q]), area_px=a_fin))
    return inst, info


def match_instances(gt, pred, iou_thr=0.5):
    """Class-agnostic instance matching on two instance maps -> (tp, fp, fn, matched IoUs, matched (gt, pred) ids)."""
    g_ids = np.unique(gt)
    g_ids = g_ids[g_ids > 0]
    p_ids = np.unique(pred)
    p_ids = p_ids[p_ids > 0]
    if len(g_ids) == 0 or len(p_ids) == 0:
        return 0, len(p_ids), len(g_ids), [], []
    gmax, pmax = int(gt.max()) + 1, int(pred.max()) + 1
    inter = np.bincount(gt.astype(np.int64).ravel() * pmax + pred.ravel(), minlength=gmax * pmax).reshape(gmax, pmax)
    ga, pa = inter.sum(1), inter.sum(0)
    iou = inter / np.maximum(ga[:, None] + pa[None, :] - inter, 1)
    iou = iou[np.ix_(g_ids, p_ids)]
    # IoU > 0.5 matches are unique by construction
    hits = iou > iou_thr
    tp = int(hits.any(1).sum())
    gi, pi = np.nonzero(hits)
    return tp, len(p_ids) - tp, len(g_ids) - tp, list(iou[hits]), list(zip(g_ids[gi], p_ids[pi]))


class Metrics:
    """Accumulates instance F1@0.5 (field+hedge, class-agnostic), mean matched IoU, and field pixel IoU.
    With `gt_cls` ({gt id: model class}) also the class accuracy of matched instances (fine classes if any).
    `per_tile=True` keeps one row per add() call (tile_id, tp, fp, fn, f1) in self.tiles."""

    def __init__(self, per_tile=False):
        self.tp = self.fp = self.fn = 0
        self.ious = []
        self.inter = self.union = 0
        self.cls_ok = self.cls_n = 0
        self.tiles = [] if per_tile else None

    def add(self, gt_inst, gt_sem, pred_inst, pred_info, gt_cls=None, tile_id=None):
        tp, fp, fn, ious, pairs = match_instances(gt_inst, pred_inst)
        self.tp, self.fp, self.fn = self.tp + tp, self.fp + fp, self.fn + fn
        self.ious += ious
        if self.tiles is not None:
            self.tiles.append(dict(tile_id=tile_id, tp=tp, fp=fp, fn=fn, f1=2 * tp / max(2 * tp + fp + fn, 1)))
        if gt_cls is not None:
            fine = {d["id"]: d.get("fine_id", d["class_id"]) for d in pred_info}
            for g, q in pairs:
                self.cls_ok += int(gt_cls[int(g)] == fine[int(q)])
                self.cls_n += 1
        field_ids = [d["id"] for d in pred_info if d["class_id"] == 0]
        pf = np.isin(pred_inst, field_ids)
        gf = gt_sem == 1
        valid = gt_sem != 255
        self.inter += int((pf & gf & valid).sum())
        self.union += int(((pf | gf) & valid).sum())

    def result(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        return dict(f1=2 * p * r / max(p + r, 1e-9), precision=p, recall=r,
                    matched_iou=float(np.mean(self.ious)) if self.ious else 0.0,
                    field_iou=self.inter / max(self.union, 1), tp=self.tp, fp=self.fp, fn=self.fn,
                    class_acc=self.cls_ok / max(self.cls_n, 1))
