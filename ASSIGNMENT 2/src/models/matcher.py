"""Point-Sampled Hungarian Bipartite Matcher for Mask2Former.

Matches Q predicted queries against M ground-truth instances per image using:
- Linear classification probability cost: -w_cls * P_q(c_gt)
- Point-sampled BCE focal/CE mask cost (ensures tiny component points are included!)
- Point-sampled Dice mask cost

Memory footprint is O(Q * M) over K=12544 PointRend-sampled points instead of Q * M * 65536.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.models.point_ops import get_uncertain_point_coords_with_randomness, point_sample


class HungarianMatcher(nn.Module):
    """Memory-efficient PointRend-Sampled Hungarian Bipartite Matcher."""

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_mask: float = 5.0,
        cost_dice: float = 5.0,
        num_points: int = 12544,
        bias_fg: bool = True,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.num_points = num_points
        self.bias_fg = bias_fg

    @torch.no_grad()
    def _sample_image_points(
        self,
        pred_masks_b: torch.Tensor,
        tgt_masks: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build (1, P, 2) shared points: 75% PointRend uncertain contours/tiny-FG + 25% random."""
        device = tgt_masks.device
        if not self.bias_fg:
            return torch.rand(self.num_points, 2, device=device, dtype=torch.float32).unsqueeze(0)

        # Closest-to-boundary magnitude across all queries -> uncertainty peaks where any query logit ~ 0
        min_abs = pred_masks_b.abs().min(dim=0, keepdim=True)[0].unsqueeze(0)  # (1, 1, H4, W4)
        # Prioritize tiny components (area <= 64 px at 1/4) when total GT foreground exceeds sparse threshold
        tgt_areas = tgt_masks.flatten(1).sum(dim=1)
        small_mask = (tgt_areas > 0) & (tgt_areas <= 64.0)
        gt_union = (tgt_masks.sum(dim=0, keepdim=True) > 0.5).float().unsqueeze(0)
        small_union = (tgt_masks[small_mask].sum(dim=0, keepdim=True) > 0.5).float().unsqueeze(0) if small_mask.any() else None
        if valid_mask is not None:
            v_4d = valid_mask.view(1, 1, *valid_mask.shape)
            gt_union = gt_union * v_4d.float()
            if small_union is not None:
                small_union = small_union * v_4d.float()
            min_abs = torch.where(v_4d, min_abs, min_abs + 20.0)

        pts = get_uncertain_point_coords_with_randomness(
            min_abs,
            num_points=self.num_points,
            oversample_ratio=3,
            importance_sample_ratio=0.75,
            gt_masks=gt_union,
        )
        if small_union is not None and (small_union > 0.5).any():
            H4, W4 = tgt_masks.shape[-2:]
            yx = torch.nonzero(small_union[0, 0] > 0.5, as_tuple=False)
            max_inj = max(1, min(256, pts.shape[1] // 8))
            if yx.shape[0] > max_inj:
                yx = yx[torch.randperm(yx.shape[0], device=device)[:max_inj]]
            fg_coords = torch.stack([
                ((yx[:, 1].float() + 0.5) / float(W4)).clamp(0.0, 1.0),
                ((yx[:, 0].float() + 0.5) / float(H4)).clamp(0.0, 1.0),
            ], dim=-1)
            k_fg = min(fg_coords.shape[0], pts.shape[1])
            pts[0, :k_fg] = fg_coords[:k_fg]
        return pts

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_masks: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        valid_masks: Optional[torch.Tensor] = None,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        B, Q, _ = pred_logits.shape
        pred_logits = pred_logits.float()
        pred_masks = pred_masks.float()
        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for b in range(B):
            tgt_labels = targets[b]["labels"]
            tgt_masks = targets[b]["masks"].float()
            M = len(tgt_labels)
            if M == 0:
                indices.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)))
                continue

            out_prob = pred_logits[b].softmax(-1)  # (Q, C+1)
            cost_class = -out_prob[:, tgt_labels]  # (Q, M)

            v_b = valid_masks[b] if valid_masks is not None else None
            pts = self._sample_image_points(pred_masks[b], tgt_masks, v_b)  # (1, P, 2)

            out_pts = point_sample(
                pred_masks[b].unsqueeze(1), pts.expand(Q, -1, -1), align_corners=False
            ).squeeze(1)  # (Q, P)
            tgt_pts = point_sample(
                tgt_masks.unsqueeze(1), pts.expand(M, -1, -1), align_corners=False
            ).squeeze(1)  # (M, P)

            if v_b is not None:
                v_pts = point_sample(v_b.float().view(1, 1, *v_b.shape), pts, align_corners=False).squeeze() > 0.5
                if v_pts.any():
                    out_pts = out_pts[:, v_pts]
                    tgt_pts = tgt_pts[:, v_pts]

            cost_mask = self._batch_sigmoid_ce_cost(out_pts, tgt_pts)
            cost_dice = self._batch_dice_cost(out_pts, tgt_pts)

            C = self.cost_class * cost_class + self.cost_mask * cost_mask + self.cost_dice * cost_dice
            C = torch.nan_to_num(C, nan=1e4, posinf=1e4, neginf=-1e4)
            row_ind, col_ind = linear_sum_assignment(C.cpu().numpy())
            indices.append((torch.as_tensor(row_ind, dtype=torch.long), torch.as_tensor(col_ind, dtype=torch.long)))

        return indices

    @staticmethod
    def _batch_sigmoid_ce_cost(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        hw = max(1, inputs.shape[1])
        pos = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
        neg = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction="none")
        return (torch.einsum("qp,mp->qm", pos, targets) + torch.einsum("qp,mp->qm", neg, 1.0 - targets)) / hw

    @staticmethod
    def _batch_dice_cost(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = inputs.sigmoid()
        num = 2.0 * torch.einsum("qp,mp->qm", probs, targets)
        den = probs.sum(dim=-1)[:, None] + targets.sum(dim=-1)[None, :] + 1e-4
        return 1.0 - num / den
