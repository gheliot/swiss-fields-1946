"""Frozen DINOv2 backbone + 1x1-conv adapter + Mask2Former head (HuggingFace transformers).

Minimal, self-contained version of the backbone-swap used in this project (adapted from our lab-internal
`mask2former-anybackbone` code, DINOv2 path only). Module names are kept identical, so the checkpoints in
train/output/*/best.pt load unchanged.

Architecture
  1. DINOv2 ViT-B/14 (`facebook/dinov2-base`, frozen). Input 518 x 518 -> 37 x 37 patch tokens of 768 channels.
  2. Patch tokens of 4 evenly spaced transformer layers (0-indexed 2, 5, 8, 11) are reshaped to 37 x 37 maps.
  3. Adapter: one 1x1 conv per map, 768 -> [96, 192, 384, 768] channels: the channel widths the Mask2Former pixel
     decoder of a Swin-S checkpoint expects (all four maps keep DINOv2's single 37 x 37 resolution).
  4. Mask2Former pixel decoder + transformer decoder (100 queries) initialised from
     `facebook/mask2former-swin-small-coco-instance`; the class head is re-initialised for our classes.
Trainable: adapter + pixel decoder + transformer decoder + heads (21.0 M of 107.6 M parameters).
"""
import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoModelForUniversalSegmentation
from transformers.modeling_outputs import BackboneOutput

log = logging.getLogger(__name__)


def derive_layers_to_extract(num_hidden_layers: int, n: int = 4) -> List[int]:
    """n evenly spaced layers (0-indexed): round(L k / n) - 1, k = 1..n. L = 12 -> [2, 5, 8, 11]."""
    return [int(round(num_hidden_layers * k / n)) - 1 for k in range(1, n + 1)]


class Adapter(nn.Module):
    """One 1x1 convolution per extracted layer: hidden_size -> out_channels[i]."""

    def __init__(self, in_channels: int, out_channels: List[int]):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, c, kernel_size=1) for c in out_channels])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        return [proj(f) for proj, f in zip(self.projections, features)]


class ViTAdapterBackbone(nn.Module):
    """HF ViT (DINOv2) as a Mask2Former backbone: per-layer patch-token maps -> Adapter -> feature_maps."""

    def __init__(self, backbone_name: str, out_channels: List[int], layers_to_extract: Optional[List[int]] = None):
        super().__init__()
        self.model = AutoModel.from_pretrained(backbone_name)
        cfg = self.model.config
        self.backbone_name = backbone_name
        self.num_hidden_layers = cfg.num_hidden_layers
        self.layers_to_extract = list(layers_to_extract or derive_layers_to_extract(cfg.num_hidden_layers,
                                                                                    len(out_channels)))
        self.adapter = Adapter(cfg.hidden_size, out_channels)
        self.channels = list(out_channels)

    def forward(self, x: torch.Tensor) -> BackboneOutput:
        b, _, h, w = x.shape
        cfg = self.model.config
        ph, pw = h // cfg.patch_size, w // cfg.patch_size
        out = self.model(pixel_values=x, output_hidden_states=True, return_dict=True)
        n_prefix = 1 + getattr(cfg, "num_register_tokens", 0)          # CLS (+ register) tokens
        feats = [out.hidden_states[i + 1][:, n_prefix:, :].permute(0, 2, 1).reshape(b, cfg.hidden_size, ph, pw)
                 for i in self.layers_to_extract]                     # hidden_states[0] = embeddings
        return BackboneOutput(feature_maps=tuple(self.adapter(feats)), hidden_states=tuple(out.hidden_states),
                              attentions=out.attentions)


def create_segmentation_model(label2id: Dict[str, int], id2label: Dict[int, str],
                              backbone_name: str = "facebook/dinov2-base",
                              expected_channels: List[int] = (96, 192, 384, 768),
                              mask2former_base: str = "facebook/mask2former-swin-small-coco-instance",
                              freeze_backbone: bool = True):
    """Mask2Former from `mask2former_base` with its Swin encoder replaced by a (frozen) DINOv2 + Adapter."""
    model = AutoModelForUniversalSegmentation.from_pretrained(
        mask2former_base, label2id=label2id, id2label=id2label, ignore_mismatched_sizes=True)
    backbone = ViTAdapterBackbone(backbone_name, list(expected_channels))
    model.model.pixel_level_module.encoder = backbone
    if freeze_backbone:
        for p in backbone.model.parameters():
            p.requires_grad = False
    log.info("Mask2Former (%s) with backbone %s, layers %s, frozen=%s", mask2former_base, backbone_name,
             backbone.layers_to_extract, freeze_backbone)
    return model
