"""Decoupled Long-Tail Classification Losses for Mask2Former.

Fixes the critical `no-object` (class 0) poisoning defect where unmatched
queries (~90% of slots) dominated running Seesaw counts and crushed penalties
on hallucinated components.

Supports three clean modes for Test E2 / Ablation comparison:
- "ce":         Weighted Cross-Entropy (no_object_weight=0.1). Baseline for Run 1.
- "seesaw_fg":  Foreground-only Seesaw scaling over classes 1..25 with decoupled
                fixed weight on class 0 (no-object).
- "logit_adj":  Bayes-optimal Logit-Adjusted Cross-Entropy over classes 1..25
                (Menon et al., ICLR 2021) with decoupled fixed weight on class 0.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeesawLoss(nn.Module):
    """Foreground-only Seesaw Loss keeping class 0 (no-object) unpoisoned."""

    def __init__(
        self,
        num_classes: int = 25,
        p: float = 0.8,
        q: float = 1.5,
        eps: float = 1e-4,
        no_object_weight: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.p = p
        self.q = q
        self.eps = eps
        self.no_object_weight = no_object_weight
        # Track ONLY foreground classes 1..num_classes (index 0 unused/ignored)
        self.register_buffer("fg_counts", torch.ones(num_classes + 1, dtype=torch.float32))

    @torch.no_grad()
    def update_fg_counts(self, targets: torch.Tensor) -> None:
        fg = targets[(targets >= 1) & (targets <= self.num_classes)]
        if fg.numel() > 0:
            cnt = torch.bincount(fg, minlength=self.num_classes + 1).float()
            self.fg_counts[1:] += cnt[1:]

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        update_stats: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            logits: (N, C + 1) raw class logits (index 0 = no-object).
            targets: (N,) integer targets in 0..C.
        """
        valid = (targets >= 0) & (targets <= self.num_classes)
        if not valid.any():
            return logits.sum() * 0.0

        logits = logits[valid].float()
        targets = targets[valid]
        if update_stats and self.training:
            self.update_fg_counts(targets)

        is_fg = targets > 0
        fg_logits = logits[is_fg]
        fg_targets = targets[is_fg]
        bg_logits = logits[~is_fg]
        bg_targets = targets[~is_fg]

        # 1. Background / no-object queries: pure unweighted softmax loss scaled by no_object_weight
        loss_bg = (
            F.cross_entropy(bg_logits, bg_targets, reduction="sum") * self.no_object_weight
            if bg_targets.numel() > 0
            else logits.sum() * 0.0
        )

        # 2. Foreground queries: apply Seesaw mitigation/compensation ONLY among classes 1..C
        if fg_targets.numel() > 0:
            probs = F.softmax(fg_logits, dim=-1)
            tgt_prob = probs.gather(1, fg_targets.unsqueeze(1))

            n_i = self.fg_counts[fg_targets].unsqueeze(1)  # (N_fg, 1)
            n_j = self.fg_counts.unsqueeze(0)              # (1, C+1)
            ratio = (n_j / (n_i + self.eps)).clamp(max=1.0)
            mitigation = ratio.pow(self.p)
            mitigation[:, 0] = 1.0  # Keep no-object logit completely unscaled!

            prob_ratio = (probs / (tgt_prob + self.eps)).clamp(min=1.0)
            compensation = prob_ratio.pow(self.q)
            compensation[:, 0] = 1.0

            seesaw_w = (mitigation * compensation).clamp(min=1e-2, max=50.0)
            one_hot = F.one_hot(fg_targets, num_classes=self.num_classes + 1).bool()
            seesaw_w[one_hot] = 1.0

            scaled_fg_logits = fg_logits + seesaw_w.detach().log()
            loss_fg = F.cross_entropy(scaled_fg_logits, fg_targets, reduction="sum")
        else:
            loss_fg = logits.sum() * 0.0

        denom = float(fg_targets.numel()) + self.no_object_weight * float(bg_targets.numel())
        return (loss_fg + loss_bg) / max(1.0, denom)


class DecoupledClassificationLoss(nn.Module):
    """Unified classification criterion supporting 'ce', 'seesaw_fg', and 'logit_adj'."""

    def __init__(
        self,
        num_classes: int = 25,
        mode: str = "seesaw_fg",
        no_object_weight: float = 0.1,
        logit_adj_tau: float = 0.5,
        seesaw_p: float = 0.8,
        seesaw_q: float = 1.5,
        fg_priors: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.mode = mode.lower()
        self.no_object_weight = no_object_weight
        self.logit_adj_tau = logit_adj_tau

        cls_weights = torch.ones(num_classes + 1, dtype=torch.float32)
        cls_weights[0] = no_object_weight
        self.register_buffer("cls_weights", cls_weights)

        if self.mode == "seesaw_fg":
            self.seesaw = SeesawLoss(
                num_classes=num_classes, p=seesaw_p, q=seesaw_q, no_object_weight=no_object_weight
            )
        else:
            self.seesaw = None

        # Foreground class prior probabilities over classes 1..C (updated dynamically if not given)
        if fg_priors is not None:
            pri = fg_priors.float().clamp(min=1e-6)
            pri = pri / pri.sum()
            self.register_buffer("fg_counts", pri * 10000.0)
            self.fixed_priors = True
        else:
            self.register_buffer("fg_counts", torch.ones(num_classes, dtype=torch.float32))
            self.fixed_priors = False

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        update_stats: bool = True,
    ) -> torch.Tensor:
        valid = (targets >= 0) & (targets <= self.num_classes)
        if not valid.any():
            return logits.sum() * 0.0
        logits = logits[valid].float()
        targets = targets[valid]

        if self.mode == "ce":
            return F.cross_entropy(logits, targets, weight=self.cls_weights.to(logits.device))

        if self.mode == "seesaw_fg":
            assert self.seesaw is not None
            return self.seesaw(logits, targets, update_stats=update_stats)

        if self.mode == "logit_adj":
            if update_stats and self.training and not self.fixed_priors:
                fg = targets[targets > 0] - 1
                if fg.numel() > 0:
                    self.fg_counts += torch.bincount(fg, minlength=self.num_classes).float()

            is_fg = targets > 0
            fg_logits = logits[is_fg]
            fg_targets = targets[is_fg]
            bg_logits = logits[~is_fg]
            bg_targets = targets[~is_fg]

            loss_bg = (
                F.cross_entropy(bg_logits, bg_targets, reduction="sum") * self.no_object_weight
                if bg_targets.numel() > 0
                else logits.sum() * 0.0
            )
            if fg_targets.numel() > 0:
                pi = (self.fg_counts / self.fg_counts.sum().clamp(min=1.0)).clamp(min=1e-6)
                adj = torch.zeros(self.num_classes + 1, device=logits.device, dtype=logits.dtype)
                adj[1:] = self.logit_adj_tau * pi.log()
                loss_fg = F.cross_entropy(fg_logits + adj.unsqueeze(0), fg_targets, reduction="sum")
            else:
                loss_fg = logits.sum() * 0.0
            denom = float(fg_targets.numel()) + self.no_object_weight * float(bg_targets.numel())
            return (loss_fg + loss_bg) / max(1.0, denom)

        raise ValueError(f"Unknown classification loss mode: {self.mode}")
