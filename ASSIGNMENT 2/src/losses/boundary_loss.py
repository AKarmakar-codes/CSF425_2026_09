"""Localized Laplacian Boundary Loss for Sharp Passives Separation.

Computes Laplacian edge magnitude alignment ONLY inside a local +-4px band around
each matched component GT mask (at 1/4 resolution) and excludes `ignore=255` pixels.
Prevents tiny 0402 component edges from being diluted across empty tile background.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizedLaplacianBoundaryLoss(nn.Module):
    """True multi-scale (1/4 fine + 1/8 coarse) local-ROI Laplacian boundary edge loss."""

    def __init__(self, roi_dilate_kernel: int = 9):
        super().__init__()
        self.roi_dilate_kernel = roi_dilate_kernel
        self.roi_pad = roi_dilate_kernel // 2
        laplacian_kernel = torch.tensor(
            [[0.0, 1.0, 0.0],
             [1.0, -4.0, 1.0],
             [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("kernel", laplacian_kernel)

    def _single_scale_loss(
        self,
        p: torch.Tensor,
        t: torch.Tensor,
        valid: Optional[torch.Tensor],
        roi_k: int,
    ) -> torch.Tensor:
        pred_edges = F.conv2d(p, self.kernel, padding=1).abs().clamp(0.0, 1.0)
        tgt_edges = F.conv2d(t, self.kernel, padding=1).abs().clamp(0.0, 1.0)

        roi = F.max_pool2d(t, kernel_size=roi_k, stride=1, padding=roi_k // 2)
        if valid is not None:
            roi = roi * valid

        roi_area = roi.sum(dim=(-2, -1)).clamp(min=1.0)
        p_e = pred_edges * roi
        t_e = tgt_edges * roi

        inter = (p_e * t_e).sum(dim=(-2, -1))
        union = p_e.sum(dim=(-2, -1)) + t_e.sum(dim=(-2, -1)) + 1e-4
        edge_dice = 1.0 - (2.0 * inter / union)
        smooth_l1 = F.smooth_l1_loss(p_e, t_e, reduction="none").sum(dim=(-2, -1)) / roi_area
        return (edge_dice + smooth_l1).mean()

    def forward(
        self,
        pred_probs: torch.Tensor,
        target_masks: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_probs: (N, H4, W4) predicted mask probabilities in [0, 1].
            target_masks: (N, H4, W4) GT binary masks in {0, 1}.
            valid_mask: Optional (N, H4, W4) bool/float tensor (1 where != IGNORE_ID).
        """
        if pred_probs.numel() == 0:
            return pred_probs.sum() * 0.0

        p = pred_probs.float().unsqueeze(1)
        t = target_masks.float().unsqueeze(1)
        v = valid_mask.float().unsqueeze(1) if valid_mask is not None else None

        loss_fine = self._single_scale_loss(p, t, v, roi_k=self.roi_dilate_kernel)

        # Coarse 1/8 scale reinforces IC/connector boundaries without diluting tiny passive edges
        if min(p.shape[-2], p.shape[-1]) >= 8:
            p2 = F.avg_pool2d(p, kernel_size=2, stride=2)
            t2 = F.avg_pool2d(t, kernel_size=2, stride=2)
            v2 = (F.avg_pool2d(v, kernel_size=2, stride=2) >= 0.5).float() if v is not None else None
            coarse_k = max(3, (self.roi_dilate_kernel // 2) | 1)
            loss_coarse = self._single_scale_loss(p2, t2, v2, roi_k=coarse_k)
            return 0.7 * loss_fine + 0.3 * loss_coarse

        return loss_fine
