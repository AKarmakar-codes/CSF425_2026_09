"""Unified Compact Re-Engineered Mask2Former Model (`PCB-Mask2Former-v2`).

Supports both Question 1 (25-class semantic segmentation) and Question 2 (instance
segmentation) from a single checkpoint at 14,393,720 params <= 19.504M (E_i = 1.1000x).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import NUM_CLASSES
from src.models.backbone import build_backbone
from src.models.pixel_decoder import build_pixel_decoder
from src.models.transformer_decoder import HaloMaskedTransformerDecoder


class CompactMask2Former(nn.Module):
    """Unified Compact Mask2Former for PCB Zero-Shot Semantic & Instance Segmentation."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        num_queries: int = 200,
        hidden_dim: int = 192,
        num_layers: int = 6,
        dim_feedforward: int = 768,
        backbone_name: str = "convnext_pico",
        pixel_decoder_type: str = "bifpn_context",
        pretrained_backbone: bool = True,
        use_detail_stem: bool = True,
        use_halo: bool = True,
        use_two_stage: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.backbone_name = backbone_name
        self.pixel_decoder_type = pixel_decoder_type
        self.use_detail_stem = use_detail_stem
        self.use_halo = use_halo
        self.use_two_stage = use_two_stage

        self.backbone = build_backbone(
            name=backbone_name,
            pretrained=pretrained_backbone,
            use_detail_stem=use_detail_stem,
        )
        self.pixel_decoder = build_pixel_decoder(
            pixel_decoder_type=pixel_decoder_type,
            in_channels=self.backbone.out_channels,
            hidden_dim=hidden_dim,
            mask_dim=hidden_dim,
        )
        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.transformer_decoder = HaloMaskedTransformerDecoder(
            num_classes=num_classes,
            num_queries=num_queries,
            d_model=hidden_dim,
            nheads=nheads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            use_halo=use_halo,
            use_two_stage=use_two_stage,
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            "architecture": "pcb_mask2former_v2",
            "backbone_name": self.backbone_name,
            "pixel_decoder_type": self.pixel_decoder_type,
            "num_classes": self.num_classes,
            "num_queries": self.num_queries,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "use_detail_stem": self.use_detail_stem,
            "use_halo": self.use_halo,
            "use_two_stage": self.use_two_stage,
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "params_total": total,
            "params_inference": total,
            "params_trainable": trainable,
        }

    def forward(self, images: torch.Tensor) -> List[Dict[str, torch.Tensor]]:
        features = self.backbone(images)
        mask_features, multi_scale_features = self.pixel_decoder(features)
        return self.transformer_decoder(mask_features, multi_scale_features)

    @staticmethod
    def semantic_probs_from_outputs(
        pred_logits: torch.Tensor,
        pred_masks: torch.Tensor,
        out_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Compute calibrated [0, 1]-bounded 25-class pixel scores from Mask2Former outputs.

        Mask2Former semantic aggregation S_c = sum_q P_q(c) * sigma(M_q). Overlapping
        queries are normalized where their foreground sum exceeds 1.0 so scores stay
        properly bounded in [0, 1] for threshold calibration.
        """
        probs = F.softmax(pred_logits.float(), dim=-1)  # (B, Q, C+1), idx 0 is no-obj
        class_probs = probs[:, :, 1:]  # (B, Q, 25)
        masks_up = F.interpolate(
            pred_masks.float(), size=out_hw, mode="bilinear", align_corners=False
        ).sigmoid()
        sem = torch.einsum("bqc,bqhw->bchw", class_probs, masks_up)
        fg_sum = sem.sum(dim=1, keepdim=True).clamp(min=1.0)
        return sem / fg_sum

    def predict_semantic(
        self,
        images: torch.Tensor,
        score_thresh: float = 0.25,
        class_thresholds: Optional[Dict[int, float]] = None,
    ) -> torch.Tensor:
        """Predict uint8/long semantic map (B, H, W) in 0..25."""
        outputs = self.forward(images)
        final = outputs[-1]
        H, W = images.shape[-2:]
        sem_probs = self.semantic_probs_from_outputs(final["pred_logits"], final["pred_masks"], (H, W))
        max_prob, max_cls = sem_probs.max(dim=1)
        pred_sem = max_cls + 1
        if class_thresholds:
            for cid in range(1, self.num_classes + 1):
                t = float(class_thresholds.get(cid, score_thresh))
                pred_sem[(pred_sem == cid) & (max_prob < t)] = 0
        else:
            pred_sem[max_prob < score_thresh] = 0
        return pred_sem

    def predict_instance(
        self,
        images: torch.Tensor,
        score_thresh: float = 0.25,
        mask_thresh: float = 0.50,
        class_thresholds: Optional[Dict[int, float]] = None,
    ) -> List[List[Dict[str, Any]]]:
        """Predict scored per-instance dictionaries for Q2."""
        outputs = self.forward(images)
        final = outputs[-1]
        logits = final["pred_logits"].float()
        masks = final["pred_masks"].float()
        B = logits.shape[0]
        H, W = images.shape[-2:]

        probs = F.softmax(logits, dim=-1)
        fg_scores, fg_ids = probs[:, :, 1:].max(dim=-1)  # (B, Q)
        fg_ids = fg_ids + 1
        masks_up = F.interpolate(masks, size=(H, W), mode="bilinear", align_corners=False).sigmoid()

        batch_out: List[List[Dict[str, Any]]] = []
        for b in range(B):
            insts: List[Dict[str, Any]] = []
            for q in range(self.num_queries):
                cid = int(fg_ids[b, q].item())
                score = float(fg_scores[b, q].item())
                thr = float(class_thresholds.get(cid, score_thresh)) if class_thresholds else score_thresh
                if score < thr:
                    continue
                bin_mask = (masks_up[b, q] >= mask_thresh).cpu().numpy().astype(bool)
                area = int(bin_mask.sum())
                if area < 4:
                    continue
                ys, xs = np.where(bin_mask)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                insts.append({
                    "category_id": cid,
                    "score": score,
                    "bbox": [x1, y1, x2, y2],
                    "crop_mask": bin_mask[y1:y2, x1:x2],
                    "area": area,
                })
            batch_out.append(insts)
        return batch_out


def build_student_model(config: Optional[Dict[str, Any]] = None, **overrides: Any) -> CompactMask2Former:
    cfg = dict(config or {})
    cfg.update(overrides)
    return CompactMask2Former(
        num_classes=int(cfg.get("num_classes", NUM_CLASSES)),
        num_queries=int(cfg.get("num_queries", 200)),
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        num_layers=int(cfg.get("num_layers", 6)),
        dim_feedforward=int(cfg.get("dim_feedforward", int(cfg.get("hidden_dim", 192)) * 4)),
        backbone_name=str(cfg.get("backbone_name", "convnext_pico")),
        pixel_decoder_type=str(cfg.get("pixel_decoder_type", "bifpn_context")),
        pretrained_backbone=bool(cfg.get("pretrained_backbone", True)),
        use_detail_stem=bool(cfg.get("use_detail_stem", True)),
        use_halo=bool(cfg.get("use_halo", True)),
        use_two_stage=bool(cfg.get("use_two_stage", True)),
    )
