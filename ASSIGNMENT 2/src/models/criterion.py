"""Mask2Former Training Criterion with PointRend Sampling, Ignore-255 Masking, & Decoupled Losses."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.constants import IGNORE_ID
from src.losses.boundary_loss import LocalizedLaplacianBoundaryLoss
from src.losses.seesaw_loss import DecoupledClassificationLoss
from src.models.matcher import HungarianMatcher
from src.models.point_ops import get_uncertain_point_coords_with_randomness, point_sample


class SetCriterion(nn.Module):
    """Combined Mask2Former training loss across all auxiliary + final decoder layers."""

    def __init__(
        self,
        num_classes: int = 25,
        matcher: Optional[HungarianMatcher] = None,
        cls_loss_mode: str = "seesaw_fg",
        weight_class: float = 2.0,
        weight_mask: float = 5.0,
        weight_dice: float = 5.0,
        weight_boundary: float = 1.0,
        weight_enc: float = 1.0,
        no_object_weight: float = 0.1,
        use_pointrend: bool = True,
        num_points: int = 12544,
        ignore_index: int = IGNORE_ID,
        fg_priors: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher or HungarianMatcher(
            cost_class=weight_class,
            cost_mask=weight_mask,
            cost_dice=weight_dice,
            num_points=min(num_points, 4096),
            bias_fg=use_pointrend,
        )
        self.weight_class = weight_class
        self.weight_mask = weight_mask
        self.weight_dice = weight_dice
        self.weight_boundary = weight_boundary
        self.weight_enc = weight_enc
        self.use_pointrend = use_pointrend
        self.num_points = num_points
        self.ignore_index = ignore_index

        self.cls_loss = DecoupledClassificationLoss(
            num_classes=num_classes,
            mode=cls_loss_mode,
            no_object_weight=no_object_weight,
            fg_priors=fg_priors,
        )
        self.boundary_loss = LocalizedLaplacianBoundaryLoss()

    def forward(
        self,
        outputs: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
        semantic_gt: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = outputs[0]["pred_logits"].device
        H4, W4 = outputs[0]["pred_masks"].shape[-2:]

        # Build 1/4-resolution non-ignore validity mask: mark valid if ANY pixel in the 4x4 block is valid
        valid_masks = None
        if semantic_gt is not None:
            is_valid = (semantic_gt != self.ignore_index).float().unsqueeze(1)
            sh = max(1, semantic_gt.shape[-2] // H4)
            sw = max(1, semantic_gt.shape[-1] // W4)
            if sh * H4 == semantic_gt.shape[-2] and sw * W4 == semantic_gt.shape[-1] and (sh > 1 or sw > 1):
                valid_masks = F.max_pool2d(is_valid, kernel_size=(sh, sw), stride=(sh, sw)).squeeze(1) > 0.5
            else:
                valid_masks = F.interpolate(is_valid, size=(H4, W4), mode="nearest").squeeze(1) > 0.5

        total_cls = torch.tensor(0.0, device=device)
        total_mask = torch.tensor(0.0, device=device)
        total_dice = torch.tensor(0.0, device=device)
        total_bnd = torch.tensor(0.0, device=device)

        n_layers = len(outputs)
        for l_idx, layer_out in enumerate(outputs):
            pred_logits = layer_out["pred_logits"].float()
            pred_masks = layer_out["pred_masks"].float()
            # Slightly lower weight (0.5) on initial M_0 pre-decoder prediction
            layer_w = 0.5 if (l_idx == 0 and n_layers > 1) else 1.0

            indices = self.matcher(pred_logits, pred_masks, targets, valid_masks=valid_masks)
            is_final = (l_idx == n_layers - 1)
            lc = self._loss_class(pred_logits, targets, indices, update_stats=is_final)
            lm, ld, lb = self._loss_masks(pred_masks, targets, indices, valid_masks=valid_masks)

            total_cls = total_cls + layer_w * lc
            total_mask = total_mask + layer_w * lm
            total_dice = total_dice + layer_w * ld
            total_bnd = total_bnd + layer_w * lb

        norm_div = (n_layers - 0.5) if n_layers > 1 else 1.0
        total_cls = total_cls / norm_div
        total_mask = total_mask / norm_div
        total_dice = total_dice / norm_div
        total_bnd = total_bnd / norm_div

        enc_levels = outputs[0].get("enc_logits_levels")
        if enc_levels is not None:
            if self.weight_enc > 0.0:
                loss_enc = self._loss_encoder_dense(enc_levels, targets, (H4, W4), semantic_gt)
            else:
                loss_enc = sum(lvl.sum() * 0.0 for lvl in enc_levels)
        else:
            loss_enc = torch.tensor(0.0, device=device)

        loss_total = (
            self.weight_class * total_cls
            + self.weight_mask * total_mask
            + self.weight_dice * total_dice
            + self.weight_boundary * total_bnd
            + self.weight_enc * loss_enc
        )
        return {
            "loss_total": loss_total,
            "loss_class": total_cls,
            "loss_mask": total_mask,
            "loss_dice": total_dice,
            "loss_boundary": total_bnd,
            "loss_enc": loss_enc,
        }

    def _loss_encoder_dense(
        self,
        enc_logits_levels: List[torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
        h4_w4: Tuple[int, int],
        semantic_gt: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Penalty-reduced CenterNet/CornerNet Gaussian focal loss on encoder levels [p3, p4, p5]."""
        H4, W4 = h4_w4
        device = enc_logits_levels[0].device
        B = enc_logits_levels[0].shape[0]
        n_lvl = len(enc_logits_levels)
        shapes = [t.shape[-2:] for t in enc_logits_levels]
        tgt_hms = [torch.zeros((B, self.num_classes, H_l, W_l), device=device, dtype=torch.float32) for H_l, W_l in shapes]

        grid_y = torch.arange(H4, device=device, dtype=torch.float32).view(1, H4, 1)
        grid_x = torch.arange(W4, device=device, dtype=torch.float32).view(1, 1, W4)
        total_pos = 0

        for b in range(B):
            tgt_labels = targets[b]["labels"]
            tgt_masks = targets[b]["masks"]
            if len(tgt_labels) == 0:
                continue
            m_f = (tgt_masks > 0.5).float()
            areas4 = m_f.sum(dim=(-2, -1))
            keep = (tgt_labels >= 1) & (tgt_labels <= self.num_classes) & (areas4 >= 1.0)
            if not keep.any():
                continue
            m_f = m_f[keep]
            lbls = tgt_labels[keep]
            areas4 = areas4[keep]
            M = m_f.shape[0]

            cy = (m_f * grid_y).sum(dim=(-2, -1)) / areas4
            cx = (m_f * grid_x).sum(dim=(-2, -1)) / areas4
            iy = cy.round().long().clamp(0, H4 - 1)
            ix = cx.round().long().clamp(0, W4 - 1)
            inside = m_f[torch.arange(M, device=device), iy, ix] > 0.5

            row_any = m_f.amax(dim=-1) > 0.5
            col_any = m_f.amax(dim=-2) > 0.5
            h_span = row_any.float().sum(dim=-1).clamp(min=1.0)
            w_span = col_any.float().sum(dim=-1).clamp(min=1.0)

            lbl_cpu = lbls.cpu().tolist()
            area_cpu = areas4.cpu().tolist()
            cy_cpu = cy.cpu().tolist()
            cx_cpu = cx.cpu().tolist()
            h_cpu = h_span.cpu().tolist()
            w_cpu = w_span.cpu().tolist()
            in_cpu = inside.cpu().tolist()

            for i in range(M):
                if not in_cpu[i]:
                    pts_yx = torch.nonzero(m_f[i] > 0.5, as_tuple=False)
                    if len(pts_yx) == 0:
                        continue
                    d2 = (pts_yx[:, 0].float() - cy_cpu[i]) ** 2 + (pts_yx[:, 1].float() - cx_cpu[i]) ** 2
                    best = pts_yx[int(d2.argmin().item())]
                    cy_i, cx_i = float(best[0].item()), float(best[1].item())
                else:
                    cy_i, cx_i = cy_cpu[i], cx_cpu[i]

                yc_n = (cy_i + 0.5) / H4
                xc_n = (cx_i + 0.5) / W4
                sqrt_full = math.sqrt(area_cpu[i] * 16.0)
                if sqrt_full < 56.0:
                    lvl = 0
                elif sqrt_full < 144.0:
                    lvl = min(1, n_lvl - 1)
                else:
                    lvl = n_lvl - 1

                H_l, W_l = shapes[lvl]
                gy = min(H_l - 1, max(0, int(yc_n * H_l)))
                gx = min(W_l - 1, max(0, int(xc_n * W_l)))
                scale_factor = float(H_l) / float(H4)
                sz_l = max(h_cpu[i], w_cpu[i]) * scale_factor
                sigma = max(0.75, min(1.8, 0.35 * sz_l))
                r = min(3, max(1, int(math.ceil(2.0 * sigma))))

                y0, y1 = max(0, gy - r), min(H_l, gy + r + 1)
                x0, x1 = max(0, gx - r), min(W_l, gx + r + 1)
                yy = torch.arange(y0, y1, device=device, dtype=torch.float32) - float(gy)
                xx = torch.arange(x0, x1, device=device, dtype=torch.float32) - float(gx)
                g = torch.exp(-(yy[:, None] ** 2 + xx[None, :] ** 2) / (2.0 * sigma * sigma)).clamp(max=0.95)
                g[gy - y0, gx - x0] = 1.0
                c_idx = int(lbl_cpu[i]) - 1
                tgt_hms[lvl][b, c_idx, y0:y1, x0:x1] = torch.maximum(
                    tgt_hms[lvl][b, c_idx, y0:y1, x0:x1], g
                )
                total_pos += 1

        is_valid_full = (semantic_gt != self.ignore_index).float().unsqueeze(1) if semantic_gt is not None else None
        loss_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
        for lvl, (logits_l, tgt_l) in enumerate(zip(enc_logits_levels, tgt_hms)):
            lf = logits_l.float()
            p = torch.sigmoid(lf)
            pos_mask = (tgt_l >= 0.9999).float()
            neg_mask = 1.0 - pos_mask
            pos_bce = F.binary_cross_entropy_with_logits(lf, torch.ones_like(lf), reduction="none")
            neg_bce = F.binary_cross_entropy_with_logits(lf, torch.zeros_like(lf), reduction="none")
            pos_loss = pos_bce * ((1.0 - p) ** 2) * pos_mask
            neg_loss = neg_bce * (p ** 2) * ((1.0 - tgt_l).clamp(min=0.0) ** 4) * neg_mask
            px_loss = pos_loss + neg_loss
            if is_valid_full is not None:
                H_l, W_l = tgt_l.shape[-2:]
                sh = max(1, is_valid_full.shape[-2] // H_l)
                sw = max(1, is_valid_full.shape[-1] // W_l)
                if sh * H_l == is_valid_full.shape[-2] and sw * W_l == is_valid_full.shape[-1] and (sh > 1 or sw > 1):
                    val_l = (F.max_pool2d(is_valid_full, kernel_size=(sh, sw), stride=(sh, sw)) > 0.5).float()
                else:
                    val_l = (F.interpolate(is_valid_full, size=(H_l, W_l), mode="nearest") > 0.5).float()
                # Guarantee a 1px watershed ignore seam never suppresses a real GT object centroid peak
                has_peak = (tgt_l.amax(dim=1, keepdim=True) >= 0.9999).float()
                val_l = torch.maximum(val_l, has_peak)
                px_loss = px_loss * val_l
            loss_sum = loss_sum + px_loss.sum()

        return loss_sum / float(max(1, total_pos))

    def _loss_class(
        self,
        pred_logits: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        update_stats: bool = True,
    ) -> torch.Tensor:
        B, Q, _ = pred_logits.shape
        device = pred_logits.device
        tgt_classes = torch.zeros(B * Q, dtype=torch.long, device=device)
        for b, (q_idx, gt_idx) in enumerate(indices):
            if len(q_idx) > 0:
                tgt_classes[b * Q + q_idx] = targets[b]["labels"][gt_idx]
        return self.cls_loss(pred_logits.reshape(B * Q, -1), tgt_classes, update_stats=update_stats)

    def _loss_masks(
        self,
        pred_masks: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        valid_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pred_masks.device
        all_pred, all_tgt, batch_ids = [], [], []
        for b, (q_idx, gt_idx) in enumerate(indices):
            if len(q_idx) == 0:
                continue
            all_pred.append(pred_masks[b][q_idx])
            all_tgt.append(targets[b]["masks"][gt_idx].float())
            if valid_masks is not None:
                batch_ids.extend([b] * len(q_idx))

        if not all_pred:
            # Keep mask head and mask_features_out attached to autograd under DDP on M==0 empty batches
            zero = pred_masks.sum() * 0.0
            return zero, zero, zero

        pred_cat = torch.cat(all_pred, dim=0).float()  # (M_tot, H4, W4)
        tgt_cat = torch.cat(all_tgt, dim=0).float()
        val_cat = (valid_masks[torch.tensor(batch_ids, dtype=torch.long, device=device)] | (tgt_cat > 0.5)) if valid_masks is not None else None

        # Only checkpoint _loss_masks_core on extreme >180-object batches (>12M elems) instead of every normal PCB tile
        if self.training and torch.is_grad_enabled() and pred_cat.numel() >= 12_000_000:
            return grad_checkpoint(
                self._loss_masks_core, pred_cat, tgt_cat, val_cat,
                use_reentrant=False, preserve_rng_state=True,
            )
        return self._loss_masks_core(pred_cat, tgt_cat, val_cat)

    def _loss_masks_core(
        self,
        pred_cat: torch.Tensor,
        tgt_cat: torch.Tensor,
        val_cat: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pred_cat.device
        # 1. PointRend importance-sampled BCE loss (or full-map BCE if disabled)
        if self.use_pointrend:
            pts = get_uncertain_point_coords_with_randomness(
                pred_cat.unsqueeze(1),
                num_points=self.num_points,
                oversample_ratio=3,
                importance_sample_ratio=0.75,
                gt_masks=tgt_cat.unsqueeze(1),
            )
            p_pts = point_sample(pred_cat.unsqueeze(1), pts, align_corners=False).squeeze(1)
            t_pts = point_sample(tgt_cat.unsqueeze(1), pts, align_corners=False).squeeze(1)
            bce_pts = F.binary_cross_entropy_with_logits(p_pts, t_pts, reduction="none")
            if val_cat is not None:
                v_pts = (point_sample(val_cat.float().unsqueeze(1), pts, align_corners=False).squeeze(1) > 0.5).float()
                loss_mask = (bce_pts * v_pts).sum() / v_pts.sum().clamp(min=1.0)
            else:
                loss_mask = bce_pts.mean()
        else:
            bce_map = F.binary_cross_entropy_with_logits(pred_cat, tgt_cat, reduction="none")
            if val_cat is not None:
                vf = val_cat.float()
                loss_mask = (bce_map * vf).sum() / vf.sum().clamp(min=1.0)
            else:
                loss_mask = bce_map.mean()

        # 2. Exact mask Dice on valid (non-ignore) 1/4 pixels
        probs = pred_cat.sigmoid()
        if val_cat is not None:
            vf = val_cat.float()
            p_m = probs * vf
            t_m = tgt_cat * vf
        else:
            p_m = probs
            t_m = tgt_cat
        num = 2.0 * (p_m * t_m).sum(dim=(-2, -1))
        den = p_m.sum(dim=(-2, -1)) + t_m.sum(dim=(-2, -1)) + 1e-4
        loss_dice = (1.0 - num / den).mean()

        # 3. Multi-Scale (1/4 + 1/8) Localized Laplacian Boundary Loss
        if self.weight_boundary > 0.0:
            loss_bnd = self.boundary_loss(probs, tgt_cat, valid_mask=val_cat)
        else:
            loss_bnd = torch.tensor(0.0, device=device)

        return loss_mask, loss_dice, loss_bnd
