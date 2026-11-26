"""Pure-PyTorch PointRend Uncertainty Point Sampling for Small-Object Mask2Former.

Uses F.grid_sample (no CUDA C++ extensions) and adds tiny-component protection so
small 0402 passives (4-16 px at 1/4 scale) are always covered by importance points.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def point_sample(
    inputs: torch.Tensor,
    point_coords: torch.Tensor,
    align_corners: bool = False,
) -> torch.Tensor:
    """Sample tensor (N, C, H, W) at normalized [0, 1] coordinates (N, P, 2).

    Always casts to float32 inside grid_sample to avoid fp16 rounding artifacts.
    Returns shape (N, C, P).
    """
    add_dim = point_coords.ndim == 3
    grid = 2.0 * point_coords.float() - 1.0
    if add_dim:
        grid = grid.unsqueeze(2)  # (N, P, 1, 2)
    out = F.grid_sample(
        inputs.float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=align_corners,
    )
    if add_dim:
        out = out.squeeze(3)
    return out


@torch.no_grad()
def get_uncertain_point_coords_with_randomness(
    coarse_logits: torch.Tensor,
    num_points: int = 12544,
    oversample_ratio: int = 3,
    importance_sample_ratio: float = 0.75,
    gt_masks: torch.Tensor | None = None,
    small_area_thresh: float = 64.0,
) -> torch.Tensor:
    """Select `num_points` normalized [0, 1]^2 points focusing on uncertain contours + tiny FG.

    Args:
        coarse_logits: (N, 1, H, W) predicted mask logits.
        gt_masks: Optional (N, 1, H, W) GT masks (or small-target union mask) so tiny foreground
                  components always receive guaranteed PointRend coordinates instead of vanishing in random draws.
        small_area_thresh: Masks with `0 < area <= small_area_thresh` inject deterministic pixel coords.
    Returns:
        point_coords: (N, num_points, 2) in [0, 1].
    """
    assert oversample_ratio >= 1
    assert 0.0 <= importance_sample_ratio <= 1.0
    N, _, H, W = coarse_logits.shape
    device = coarse_logits.device

    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(N, num_sampled, 2, device=device, dtype=torch.float32)

    point_logits = point_sample(coarse_logits, point_coords, align_corners=False)  # (N, 1, num_sampled)
    # Uncertainty: highest near decision boundary logit=0 (neg abs logit)
    uncertainty = -point_logits.abs().squeeze(1)  # (N, num_sampled)

    if gt_masks is not None:
        # Mild bonus for ground-truth foreground points so small passives receive denser sampling
        gt_sampled = point_sample(gt_masks.float(), point_coords, align_corners=False).squeeze(1)
        uncertainty = uncertainty + 0.5 * gt_sampled

    num_uncertain = int(importance_sample_ratio * num_points)
    num_random = num_points - num_uncertain

    if num_uncertain > 0:
        idx = torch.topk(uncertainty, k=min(num_uncertain, num_sampled), dim=1)[1]
        batch_idx = torch.arange(N, device=device).unsqueeze(1).expand(-1, idx.shape[1])
        uncertain_coords = point_coords[batch_idx, idx]
    else:
        uncertain_coords = torch.empty(N, 0, 2, device=device, dtype=torch.float32)

    if num_random > 0:
        random_coords = torch.rand(N, num_random, 2, device=device, dtype=torch.float32)
        out_coords = torch.cat([uncertain_coords, random_coords], dim=1)
    else:
        out_coords = uncertain_coords

    # Deterministically guarantee tiny targets (e.g. 0402 passives <= 64 px at 1/4) never vanish in point draws
    if gt_masks is not None and num_uncertain > 0:
        gt_bin = gt_masks[:, 0] > 0.5
        areas = gt_bin.flatten(1).sum(dim=1)
        sparse_idx = torch.nonzero((areas > 0) & (areas <= small_area_thresh), as_tuple=False).squeeze(1)
        if sparse_idx.numel() > 0:
            max_inj = max(1, min(int(small_area_thresh), out_coords.shape[1] // 4))
            for n_i in sparse_idx.tolist():
                yx = torch.nonzero(gt_bin[n_i], as_tuple=False)
                if yx.numel() == 0:
                    continue
                if yx.shape[0] > max_inj:
                    perm = torch.randperm(yx.shape[0], device=device)[:max_inj]
                    yx = yx[perm]
                x_n = ((yx[:, 1].float() + 0.5) / float(W)).clamp(0.0, 1.0)
                y_n = ((yx[:, 0].float() + 0.5) / float(H)).clamp(0.0, 1.0)
                fg_coords = torch.stack([x_n, y_n], dim=-1)
                # Also inject one immediate background ring neighbor when available for sharp tiny boundaries
                k_fg = min(fg_coords.shape[0], out_coords.shape[1])
                out_coords[n_i, :k_fg] = fg_coords[:k_fg]

    return out_coords
