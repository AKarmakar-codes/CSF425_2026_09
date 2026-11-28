"""Standalone Instance Segmentation Inference (Question 2 — Zero Local Module Imports).

Conforms strictly to `DL_CSF425_Assignment-II.pdf` Sections 5, 6, 7, 8:
- 100% independent single-file runner: imports ONLY stdlib & installed third-party packages
  (`torch`, `numpy`, `cv2`, `PIL`). Zero imports from `src/` or sibling files.
- Exact `PCB-Mask2Former-v2` construction from `ckpt["model_config"]` (`strict=True`).
- Board-mask clipped candidate masks, cross-tile class-aware Mask-IoU (>0.50) + containment (>0.70)
  NMS with non-border completeness priority, area-descending Painter's rendering outputting pure
  `(0,0,0)` `<board_id>_black_masks.png` + annotated `<board_id>_instances.png` with outlines & IDs.
- Q2(c) Multi-Instance Mask-Conditioned Grad-CAM (`pixel_decoder.mask_features_out`):
  exports `<board_id>_gradcam.png` + up to 5 `<board_id>_gradcam_01..05.png` diverse instances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES: Tuple[str, ...] = (
    "R", "C", "U", "Q", "J", "L", "RA", "D", "RN", "TP",
    "IC", "P", "CR", "M", "BTN", "FB", "CRA", "SW", "T", "F",
    "V", "LED", "S", "QA", "JP",
)
NUM_CLASSES = 25
P_MAX_CEILING = 23_600_000

DISPLAY_RGB: np.ndarray = np.array([
    [229, 57, 53],   [30, 136, 229],  [0, 172, 193],   [142, 36, 170],  [251, 140, 0],
    [67, 160, 71],   [109, 76, 65],   [216, 27, 96],   [57, 73, 171],   [192, 202, 51],
    [0, 137, 123],   [255, 179, 0],   [94, 53, 177],   [3, 155, 229],   [117, 117, 117],
    [253, 216, 59],  [33, 33, 33],    [126, 87, 194],  [244, 81, 30],   [46, 125, 50],
    [40, 53, 147],   [124, 179, 66],  [84, 110, 122],  [194, 24, 91],   [249, 168, 37],
], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Self-Contained Model Definitions (Exact Match to Training Architecture)
# ---------------------------------------------------------------------------

def _gn_groups(ch: int) -> int:
    for g in (32, 24, 16, 8, 4, 2):
        if ch % g == 0:
            return g
    return 1


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * ((x - u) / torch.sqrt(s + self.eps)) + self.bias[:, None, None]


class ConvNeXtMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = ConvNeXtMLP(dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-6)
        self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = x
        x = self.conv_dw(x).permute(0, 2, 3, 1)
        x = self.gamma * self.mlp(self.norm(x))
        return sc + x.permute(0, 3, 1, 2)


class ConvNeXtStage(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, depth: int, downsample: bool):
        super().__init__()
        self.downsample = (
            nn.Sequential(LayerNorm2d(in_chs), nn.Conv2d(in_chs, out_chs, 2, stride=2))
            if downsample else nn.Identity()
        )
        self.blocks = nn.Sequential(*[ConvNeXtBlock(out_chs) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.downsample(x))


class ConvNeXtPicoBackbone(nn.Module):
    def __init__(self, use_detail_stem: bool = True):
        super().__init__()
        depths, dims = (2, 2, 6, 2), (64, 128, 256, 512)
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4), LayerNorm2d(dims[0]))
        self.stages = nn.ModuleList([
            ConvNeXtStage(dims[0] if i == 0 else dims[i - 1], dims[i], depths[i], downsample=(i > 0))
            for i in range(4)
        ])
        self.detail_stem = (
            nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
            ) if use_detail_stem else None
        )
        self.out_channels = {"res2": 64, "res3": 128, "res4": 256, "res5": 512}
        if use_detail_stem:
            self.out_channels["detail"] = 64

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.detail_stem is not None:
            out["detail"] = self.detail_stem(x)
        f = self.stem(x)
        out["res2"] = self.stages[0](f)
        out["res3"] = self.stages[1](out["res2"])
        out["res4"] = self.stages[2](out["res3"])
        out["res5"] = self.stages[3](out["res4"])
        return out


class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats: int, temperature: float = 10000.0):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        n = self.num_pos_feats // 4
        dim_t = self.temperature ** (2 * (torch.arange(n, device=x.device, dtype=torch.float32) // 2) / max(1, n))
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 2.0 * math.pi, H, device=x.device, dtype=torch.float32),
            torch.linspace(0.0, 2.0 * math.pi, W, device=x.device, dtype=torch.float32),
            indexing="ij",
        )
        pos_y, pos_x = yy[..., None] / dim_t, xx[..., None] / dim_t
        pe = torch.cat((pos_y.sin(), pos_y.cos(), pos_x.sin(), pos_x.cos()), dim=-1)
        return pe.permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1).to(x.dtype)


class SepConvGN(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.gn = nn.GroupNorm(_gn_groups(ch), ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.pw(self.dw(x))))


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.fc2(self.act(self.fc1(F.adaptive_avg_pool2d(x, 1)))))


class BiFPNLevel(nn.Module):
    def __init__(self, ch: int, n_inputs: int = 2):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))
        self.conv = SepConvGN(ch)
        self.se = SEBlock(ch)

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.weights)
        w = w / (w.sum() + 1e-4)
        return self.se(self.conv(sum(w[i] * xs[i] for i in range(len(xs)))))


class CoarseContextBlock(nn.Module):
    def __init__(self, d_model: int, nheads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nheads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

    def forward(self, x_flat: torch.Tensor, pos_flat: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x_flat)
        qk = h + pos_flat
        x_flat = x_flat + self.attn(qk, qk, h, need_weights=False)[0]
        return x_flat + self.mlp(self.norm2(x_flat))


class BiFPNContextPixelDecoder(nn.Module):
    def __init__(self, in_channels: Dict[str, int], hidden_dim: int = 192, mask_dim: int = 192, num_context_layers: int = 2):
        super().__init__()
        g = _gn_groups(hidden_dim)
        self.lat_c2 = nn.Sequential(nn.Conv2d(in_channels["res2"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c3 = nn.Sequential(nn.Conv2d(in_channels["res3"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c4 = nn.Sequential(nn.Conv2d(in_channels["res4"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c5 = nn.Sequential(nn.Conv2d(in_channels["res5"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.has_detail = "detail" in in_channels
        self.lat_detail = (
            nn.Sequential(nn.Conv2d(in_channels["detail"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
            if self.has_detail else None
        )
        self.pe_2d = PositionEmbeddingSine2D(hidden_dim)
        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.p5_context = nn.ModuleList([CoarseContextBlock(hidden_dim, nheads=nheads) for _ in range(num_context_layers)])
        self.td_p4 = BiFPNLevel(hidden_dim, 2)
        self.td_p3 = BiFPNLevel(hidden_dim, 2)
        self.td_p2 = BiFPNLevel(hidden_dim, 3 if self.has_detail else 2)
        self.bu_p3 = BiFPNLevel(hidden_dim, 3)
        self.bu_p4 = BiFPNLevel(hidden_dim, 3)
        self.bu_p5 = BiFPNLevel(hidden_dim, 2)
        self.mask_features_out = nn.Sequential(
            nn.Conv2d(hidden_dim, mask_dim, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(mask_dim), mask_dim),
            nn.GELU(),
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        p2_in, p3_in = self.lat_c2(features["res2"]), self.lat_c3(features["res3"])
        p4_in, p5_in = self.lat_c4(features["res4"]), self.lat_c5(features["res5"])
        B, C, H5, W5 = p5_in.shape
        pos5 = self.pe_2d(p5_in).flatten(2).transpose(1, 2)
        x5 = p5_in.flatten(2).transpose(1, 2)
        for blk in self.p5_context:
            x5 = blk(x5, pos5)
        p5_ctx = x5.transpose(1, 2).reshape(B, C, H5, W5)

        p4_td = self.td_p4(p4_in, F.interpolate(p5_ctx, size=p4_in.shape[-2:], mode="bilinear", align_corners=False))
        p3_td = self.td_p3(p3_in, F.interpolate(p4_td, size=p3_in.shape[-2:], mode="bilinear", align_corners=False))
        p3_up = F.interpolate(p3_td, size=p2_in.shape[-2:], mode="bilinear", align_corners=False)
        if self.lat_detail is not None and "detail" in features:
            p2_out = self.td_p2(p2_in, p3_up, self.lat_detail(features["detail"]))
        else:
            p2_out = self.td_p2(p2_in, p3_up)

        p3_out = self.bu_p3(p3_in, p3_td, F.interpolate(p2_out, size=p3_in.shape[-2:], mode="bilinear", align_corners=False))
        p4_out = self.bu_p4(p4_in, p4_td, F.interpolate(p3_out, size=p4_in.shape[-2:], mode="bilinear", align_corners=False))
        p5_out = self.bu_p5(p5_ctx, F.interpolate(p4_out, size=p5_in.shape[-2:], mode="bilinear", align_corners=False))
        return self.mask_features_out(p2_out), [p3_out, p4_out, p5_out]


class PurePyTorchMSDeformAttn(nn.Module):
    def __init__(self, d_model: int = 192, n_levels: int = 2, n_heads: int = 8, n_points: int = 4):
        super().__init__()
        self.d_model, self.n_levels, self.n_heads, self.n_points = d_model, n_levels, n_heads, n_points
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, query, reference_points, input_flatten, spatial_shapes):
        B, Lq, _ = query.shape
        hd = self.d_model // self.n_heads
        value = self.value_proj(input_flatten).view(B, -1, self.n_heads, hd)
        offsets = self.sampling_offsets(query).view(B, Lq, self.n_heads, self.n_levels, self.n_points, 2)
        attn = F.softmax(
            self.attention_weights(query).view(B, Lq, self.n_heads, self.n_levels * self.n_points).float(), dim=-1
        ).to(value.dtype).view(B, Lq, self.n_heads, self.n_levels, self.n_points)
        norm = torch.tensor([[w, h] for (h, w) in spatial_shapes], dtype=query.dtype, device=query.device)
        grids = 2.0 * (reference_points[:, :, None, :, None, :] + offsets / norm[None, None, None, :, None, :]) - 1.0
        sampled_list, st = [], 0
        for lvl, (H_l, W_l) in enumerate(spatial_shapes):
            en = st + H_l * W_l
            vl = value[:, st:en].permute(0, 2, 3, 1).reshape(B * self.n_heads, hd, H_l, W_l)
            gl = grids[:, :, :, lvl].permute(0, 2, 1, 3, 4).reshape(B * self.n_heads, Lq, self.n_points, 2)
            sp = F.grid_sample(vl.float(), gl.float(), mode="bilinear", padding_mode="zeros", align_corners=False).to(query.dtype)
            sampled_list.append(sp.view(B, self.n_heads, hd, Lq, self.n_points).permute(0, 3, 1, 2, 4))
            st = en
        out = (torch.stack(sampled_list, dim=4) * attn.unsqueeze(3)).sum(dim=(-2, -1)).reshape(B, Lq, self.d_model)
        return self.output_proj(out)


class MSDeformEncLayer(nn.Module):
    def __init__(self, d_model: int, n_levels: int, nheads: int = 8, n_points: int = 4, d_ffn: int = 512):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.deform_attn = PurePyTorchMSDeformAttn(d_model, n_levels=n_levels, n_heads=nheads, n_points=n_points)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.GELU(), nn.Linear(d_ffn, d_model))

    def forward(self, src, pos, ref_pts, spatial_shapes):
        h = self.norm1(src)
        src = src + self.deform_attn(h + pos, ref_pts, h, spatial_shapes)
        return src + self.ffn(self.norm2(src))


class MSDeformablePyTorchPixelDecoder(nn.Module):
    def __init__(self, in_channels: Dict[str, int], hidden_dim: int = 192, mask_dim: int = 192, num_layers: int = 4, encode_levels: Sequence[str] = ("res4", "res5")):
        super().__init__()
        self.hidden_dim, self.encode_levels = hidden_dim, tuple(encode_levels)
        n_lvl = len(self.encode_levels)
        g = _gn_groups(hidden_dim)
        self.lat_c2 = nn.Sequential(nn.Conv2d(in_channels["res2"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c3 = nn.Sequential(nn.Conv2d(in_channels["res3"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c4 = nn.Sequential(nn.Conv2d(in_channels["res4"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c5 = nn.Sequential(nn.Conv2d(in_channels["res5"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.has_detail = "detail" in in_channels
        self.lat_detail = nn.Sequential(nn.Conv2d(in_channels["detail"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim)) if self.has_detail else None
        self.pe_2d = PositionEmbeddingSine2D(hidden_dim)
        self.level_embed = nn.Parameter(torch.zeros(n_lvl, hidden_dim))
        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.enc_layers = nn.ModuleList([MSDeformEncLayer(hidden_dim, n_lvl, nheads=nheads, d_ffn=hidden_dim * 3) for _ in range(num_layers)])
        self.smooth_p3 = SepConvGN(hidden_dim)
        self.smooth_p2 = BiFPNLevel(hidden_dim, 3 if self.has_detail else 2)
        self.mask_features_out = nn.Sequential(
            nn.Conv2d(hidden_dim, mask_dim, 3, padding=1, bias=False), nn.GroupNorm(_gn_groups(mask_dim), mask_dim), nn.GELU()
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        proj = {k: getattr(self, f"lat_c{k[-1]}")(features[k]) for k in ("res2", "res3", "res4", "res5")}
        srcs, poss, shapes = [], [], []
        for lvl, name in enumerate(self.encode_levels):
            f = proj[name]
            shapes.append(f.shape[-2:])
            srcs.append(f.flatten(2).transpose(1, 2))
            poss.append(self.pe_2d(f).flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1))
        src_flat, pos_flat = torch.cat(srcs, dim=1), torch.cat(poss, dim=1)
        ref_pts = torch.cat([
            torch.stack(torch.meshgrid(
                (torch.arange(H_l, device=src_flat.device, dtype=src_flat.dtype) + 0.5) / H_l,
                (torch.arange(W_l, device=src_flat.device, dtype=src_flat.dtype) + 0.5) / W_l, indexing="ij"
            )[::-1], dim=-1).reshape(-1, 2)
            for (H_l, W_l) in shapes
        ], dim=0).unsqueeze(0).unsqueeze(2).expand(src_flat.shape[0], -1, len(shapes), -1)
        for layer in self.enc_layers:
            src_flat = layer(src_flat, pos_flat, ref_pts, shapes)
        st = 0
        for name, (H_l, W_l) in zip(self.encode_levels, shapes):
            en = st + H_l * W_l
            proj[name] = src_flat[:, st:en].transpose(1, 2).reshape(-1, self.hidden_dim, H_l, W_l)
            st = en
        p5_out, p4_out = proj["res5"], proj["res4"]
        p3_out = proj["res3"] if "res3" in self.encode_levels else self.smooth_p3(proj["res3"] + F.interpolate(p4_out, size=proj["res3"].shape[-2:], mode="bilinear", align_corners=False))
        p3_up = F.interpolate(p3_out, size=proj["res2"].shape[-2:], mode="bilinear", align_corners=False)
        p2_out = self.smooth_p2(proj["res2"], p3_up, self.lat_detail(features["detail"])) if (self.lat_detail is not None and "detail" in features) else self.smooth_p2(proj["res2"], p3_up)
        return self.mask_features_out(p2_out), [p3_out, p4_out, p5_out]


class DualBranchMaskedCrossAttention(nn.Module):
    def __init__(self, d_model: int = 192, nheads: int = 8, use_halo: bool = True):
        super().__init__()
        self.nheads, self.head_dim, self.use_halo = nheads, d_model // nheads, use_halo
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        if use_halo:
            self.q_halo_proj = nn.Linear(d_model, d_model)
            self.out_halo_proj = nn.Linear(d_model, d_model)
            self.halo_gate = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _attend(q_h, k_h, v_h, allow):
        B, H, Q, Dh = q_h.shape
        with torch.amp.autocast(q_h.device.type, enabled=False):
            scores = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1)) * (Dh ** -0.5)
            if allow is not None:
                has_any = allow.any(dim=-1, keepdim=True)
                safe = torch.where(has_any, allow, torch.ones_like(allow))
                scores = scores.masked_fill(~safe.unsqueeze(1), -1e9)
            attn = F.softmax(scores, dim=-1).to(v_h.dtype)
        return torch.matmul(attn, v_h).transpose(1, 2).contiguous().view(B, Q, H * Dh)

    def forward(self, query, query_pos, key_feats, val_feats, allow_tight=None, allow_halo=None):
        B, Q, _ = query.shape
        HW = key_feats.shape[1]
        k = self.k_proj(key_feats).view(B, HW, self.nheads, self.head_dim).transpose(1, 2)
        v = self.v_proj(val_feats).view(B, HW, self.nheads, self.head_dim).transpose(1, 2)
        q_in = query + query_pos
        seg = self.out_proj(self._attend(self.q_proj(q_in).view(B, Q, self.nheads, self.head_dim).transpose(1, 2), k, v, allow_tight))
        cls_delta = None
        if self.use_halo:
            qh = self.q_halo_proj(q_in).view(B, Q, self.nheads, self.head_dim).transpose(1, 2)
            cls_delta = torch.tanh(self.halo_gate) * self.out_halo_proj(self._attend(qh, k, v, allow_halo if allow_halo is not None else allow_tight))
        return seg, cls_delta


class Mask2FormerDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 192, nheads: int = 8, dim_feedforward: int = 768, use_halo: bool = True):
        super().__init__()
        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = DualBranchMaskedCrossAttention(d_model, nheads=nheads, use_halo=use_halo)
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nheads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Identity(), nn.Linear(dim_feedforward, d_model), nn.Identity())

    def forward(self, query, query_pos, feat_map, pos_map, prev_prob, halo_kernel: int = 3):
        H, W = feat_map.shape[-2:]
        ff = feat_map.flatten(2).transpose(1, 2)
        kf = ff + pos_map.flatten(2).transpose(1, 2)
        allow_tight, allow_halo = None, None
        if prev_prob is not None:
            m = F.interpolate(prev_prob.detach().float(), size=(H, W), mode="bilinear", align_corners=False)
            allow_tight = (m > 0.5).flatten(2)
            if self.cross_attn.use_halo and halo_kernel > 1:
                allow_halo = (F.max_pool2d(m, halo_kernel, 1, halo_kernel // 2) > 0.5).flatten(2)
        seg, cls_delta = self.cross_attn(self.norm_ca(query), query_pos, kf, ff, allow_tight, allow_halo)
        query = query + seg
        q_sa = self.norm_sa(query)
        qk = q_sa + query_pos
        query = query + self.self_attn(qk, qk, q_sa, need_weights=False)[0]
        return query + self.ffn(self.norm_ffn(query)), cls_delta


class HaloMaskedTransformerDecoder(nn.Module):
    def __init__(self, num_classes=25, num_queries=200, d_model=192, nheads=8, num_layers=6, dim_feedforward=768, use_halo=True, use_two_stage=True):
        super().__init__()
        self.num_classes, self.num_queries, self.d_model, self.use_two_stage = num_classes, num_queries, d_model, use_two_stage
        self.query_feat = nn.Embedding(num_queries, d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.pe_2d = PositionEmbeddingSine2D(d_model)
        if use_two_stage:
            self.enc_norm = nn.LayerNorm(d_model)
            self.enc_level_embed = nn.Parameter(torch.zeros(3, d_model))
            self.enc_cls_head = nn.Linear(d_model, num_classes)
            self.enc_feat_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
            self.enc_pos_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
        self.layers = nn.ModuleList([Mask2FormerDecoderLayer(d_model, nheads, dim_feedforward, use_halo=use_halo) for _ in range(num_layers)])
        self.decoder_norm = nn.LayerNorm(d_model)
        self.class_head = nn.Linear(d_model, num_classes + 1)
        self.mask_embed_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model), nn.ReLU(inplace=True), nn.Linear(d_model, d_model))
        self.scale_halo_kernels = (3, 3, 1)

    def _select_two_stage_queries(self, multi_scale: List[torch.Tensor], pos_maps: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = multi_scale[0].shape[0]
        feats_l, pos_l, ranks_l = [], [], []
        for li, (fmap, pmap) in enumerate(zip(multi_scale, pos_maps)):
            _, C, H_l, W_l = fmap.shape
            le = self.enc_level_embed[li % self.enc_level_embed.shape[0]].view(1, C, 1, 1)
            fn = self.enc_norm((fmap + le).flatten(2).transpose(1, 2))
            sc = self.enc_cls_head(fn).transpose(1, 2).reshape(B, self.num_classes, H_l, W_l).detach().float().sigmoid().max(dim=1, keepdim=True)[0]
            pk = sc >= (F.max_pool2d(sc, kernel_size=3, stride=1, padding=1) - 1e-6)
            rk = torch.where(pk, sc, sc * 0.25 - 1.0)
            feats_l.append(fn)
            pos_l.append(pmap.flatten(2).transpose(1, 2))
            ranks_l.append(rk.flatten(1))
        fa, pa, ra = torch.cat(feats_l, dim=1), torch.cat(pos_l, dim=1), torch.cat(ranks_l, dim=1)
        k = min(self.num_queries, ra.shape[1])
        _, ti = torch.topk(ra, k=k, dim=1, sorted=True)
        ie = ti.unsqueeze(-1).expand(-1, -1, self.d_model)
        sf, sp = torch.gather(fa, 1, ie), torch.gather(pa, 1, ie)
        if k < self.num_queries:
            sf = F.pad(sf, (0, 0, 0, self.num_queries - k))
            sp = F.pad(sp, (0, 0, 0, self.num_queries - k))
        return self.query_feat.weight.unsqueeze(0).expand(B, -1, -1) + self.enc_feat_proj(sf), self.enc_pos_proj(sp) + self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)

    def _heads(self, query, mask_features, cls_delta=None):
        qn = self.decoder_norm(query)
        qc = qn if cls_delta is None else self.decoder_norm(query + cls_delta)
        return self.class_head(qc), torch.einsum("bqd,bdhw->bqhw", self.mask_embed_head(qn), mask_features)

    def forward(self, mask_features: torch.Tensor, multi_scale: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B = mask_features.shape[0]
        pos_maps = [self.pe_2d(f) for f in multi_scale]
        if self.use_two_stage:
            q, qpos = self._select_two_stage_queries(multi_scale, pos_maps)
        else:
            q = self.query_feat.weight.unsqueeze(0).expand(B, -1, -1)
            qpos = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        logits, masks = self._heads(q, mask_features, None)
        cur_prob = masks.sigmoid()
        n_s = len(multi_scale)
        for li, layer in enumerate(self.layers):
            si = (n_s - 1) - (li % n_s)
            q, cdelta = layer(q, qpos, multi_scale[si], pos_maps[si], cur_prob, self.scale_halo_kernels[si])
            logits, masks = self._heads(q, mask_features, cdelta)
            cur_prob = masks.sigmoid()
        return logits, masks


class CompactMask2Former(nn.Module):
    def __init__(self, num_classes=25, num_queries=200, hidden_dim=192, num_layers=6, dim_feedforward=768, backbone_name="convnext_pico", pixel_decoder_type="bifpn_context", use_detail_stem=True, use_halo=True, use_two_stage=True, **_):
        super().__init__()
        if backbone_name != "convnext_pico":
            raise ValueError(f"Unsupported backbone_name in standalone runner: {backbone_name}")
        self.backbone = ConvNeXtPicoBackbone(use_detail_stem=use_detail_stem)
        if pixel_decoder_type == "bifpn_context":
            self.pixel_decoder = BiFPNContextPixelDecoder(self.backbone.out_channels, hidden_dim=hidden_dim, mask_dim=hidden_dim)
        elif pixel_decoder_type == "msdeform_pytorch":
            self.pixel_decoder = MSDeformablePyTorchPixelDecoder(self.backbone.out_channels, hidden_dim=hidden_dim, mask_dim=hidden_dim, encode_levels=("res4", "res5"))
        else:
            self.pixel_decoder = MSDeformablePyTorchPixelDecoder(self.backbone.out_channels, hidden_dim=hidden_dim, mask_dim=hidden_dim, encode_levels=("res3", "res4", "res5"))
        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.transformer_decoder = HaloMaskedTransformerDecoder(num_classes, num_queries, hidden_dim, nheads, num_layers, dim_feedforward, use_halo=use_halo, use_two_stage=use_two_stage)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mf, ms = self.pixel_decoder(self.backbone(images))
        return self.transformer_decoder(mf, ms)


def build_standalone_model(cfg: Dict[str, Any]) -> CompactMask2Former:
    return CompactMask2Former(**{k: v for k, v in cfg.items() if k != "architecture" and k != "pretrained_backbone"})


# ---------------------------------------------------------------------------
# Studio Table Mask, Tiling & Multi-Instance Grad-CAM
# ---------------------------------------------------------------------------

def detect_board_mask(rgb: np.ndarray) -> np.ndarray:
    """Suppress studio table pixels outside the physical PCB contour cleanly."""
    h, w = rgb.shape[:2]
    try:
        scale = max(1, max(h, w) // 512)
        small = rgb[::scale, ::scale]
        sh, sw = small.shape[:2]
        b = max(3, int(min(sh, sw) * 0.03))
        border_px = np.concatenate([
            small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
            small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3),
        ], axis=0)
        bg_med = np.median(border_px, axis=0).astype(np.float32)
        b_dist = np.linalg.norm(border_px.astype(np.float32) - bg_med[None, :], axis=1)
        bg_mad = float(np.median(b_dist))
        if bg_mad > 25.0:
            return np.ones((h, w), dtype=bool)

        color_dist = np.linalg.norm(small.astype(np.float32) - bg_med[None, None, :], axis=2)
        thr = max(22.0, min(40.0, 3.0 * max(bg_mad, 6.0)))
        dist_bin = (color_dist > thr).astype(np.uint8)
        dist_clean = cv2.morphologyEx(dist_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ff = (dist_clean == 0).astype(np.uint8)
        mask_ff = np.zeros((sh + 2, sw + 2), np.uint8)
        for y in (0, sh - 1):
            for x in range(0, sw, max(1, sw // 16)):
                if ff[y, x] == 1 and mask_ff[y + 1, x + 1] == 0:
                    cv2.floodFill(ff, mask_ff, (x, y), 2)
        for x in (0, sw - 1):
            for y in range(0, sh, max(1, sh // 16)):
                if ff[y, x] == 1 and mask_ff[y + 1, x + 1] == 0:
                    cv2.floodFill(ff, mask_ff, (x, y), 2)

        fg = (ff != 2).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            largest = max(cnts, key=cv2.contourArea)
            mask_s = np.zeros((sh, sw), dtype=np.uint8)
            cv2.drawContours(mask_s, [largest], -1, 255, thickness=-1)
            mask_s = cv2.dilate(mask_s, np.ones((5, 5), np.uint8), iterations=1)
            mask = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if 0.08 < mask.mean() < 0.90:
                return mask
    except Exception:
        pass
    return np.ones((h, w), dtype=bool)


def tile_starts(n: int, t: int, s: int) -> List[int]:
    if n <= t:
        return [0]
    res = list(range(0, n - t + 1, s))
    if res[-1] != n - t:
        res.append(n - t)
    return res


def compute_instance_gradcam(
    model: CompactMask2Former,
    rgb_tile: np.ndarray,
    device: torch.device,
    target_class: int,
    query_idx: int,
) -> Tuple[np.ndarray, float]:
    """Mask-conditioned Grad-CAM (Q2c): d(P_q(c*) * sum sigma(M_q)) / d(mask_features_out)."""
    H, W = rgb_tile.shape[:2]
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    ten = ((torch.from_numpy(rgb_tile.transpose(2, 0, 1)).unsqueeze(0).to(device).float() / 255.0) - mean) / std
    ten.requires_grad_(True)

    cap: Dict[str, torch.Tensor] = {}
    def _cam_hook(_m, _inp, out):
        cap["feat"] = out
        out.register_hook(lambda g: cap.update({"grad": g}))

    handle = model.pixel_decoder.mask_features_out.register_forward_hook(_cam_hook)
    model.zero_grad(set_to_none=True)
    logits, masks = model(ten)
    prob_c = logits[0, query_idx].softmax(dim=-1)[target_class]
    score = prob_c * masks[0, query_idx].sigmoid().sum()
    target_scalar = float(score.item())
    score.backward()
    handle.remove()

    feat, grad = cap["feat"], cap["grad"]
    wts = grad.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((wts * feat).sum(dim=1, keepdim=True))
    cam_np = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False).squeeze().detach().cpu().numpy()
    mn, mx = float(cam_np.min()), float(cam_np.max())
    norm_cam = (cam_np - mn) / (mx - mn + 1e-8) if mx > mn else np.zeros((H, W), dtype=np.float32)
    return norm_cam, target_scalar


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone Instance Segmentation Inference (Q2)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--tile-size", type=int, default=1024)
    p.add_argument("--stride", type=int, default=768)
    p.add_argument("--no-suppress-background", action="store_true")
    p.add_argument("--gradcam", action="store_true")
    p.add_argument(
        "--min-gradcam",
        type=int,
        default=5,
        help="Require >= N instance Grad-CAMs per qualifying board when --gradcam is enabled (0 disables)",
    )
    p.add_argument(
        "--min-gradcam-boards",
        type=int,
        default=None,
        help="Require >= M boards meeting --min-gradcam when --gradcam is enabled (default: 3 for directory input, 1 for single file; 0 disables)",
    )
    args = p.parse_args()

    t_start = time.time()
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if dev_str == "cuda":
        dev_str = "cuda:0"
    device = torch.device(dev_str)
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    cfg = ckpt.get("model_config")
    if not cfg:
        raise ValueError("Checkpoint missing `model_config` dict for standalone loading.")
    model = build_standalone_model(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    p_inf = sum(param.numel() for param in model.parameters())
    if p_inf > P_MAX_CEILING:
        raise ValueError(f"Parameter ceiling violated: {p_inf:,} > {P_MAX_CEILING:,}")

    meta = ckpt.get("metadata", {})
    default_tau = float(meta.get("instance_threshold", meta.get("threshold", 0.25)) if args.threshold is None else args.threshold)
    cls_taus = None if args.threshold is not None else meta.get("instance_class_thresholds")

    src = Path(args.images)
    if not src.exists():
        raise FileNotFoundError(f"Input image/directory not found: {src}")
    img_files = [src] if src.is_file() else sorted(
        x for x in src.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    if not img_files:
        raise FileNotFoundError(f"No images (.jpg/.jpeg/.png/.bmp) found under: {src}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    leg = Image.new("RGB", (360, 25 * 24 + 10), (255, 255, 255))
    draw = ImageDraw.Draw(leg)
    for i, (nm, col) in enumerate(zip(CLASSES, DISPLAY_RGB.tolist())):
        draw.rectangle((6, i * 24 + 4, 26, i * 24 + 22), fill=tuple(map(int, col)))
        draw.text((34, i * 24 + 6), f"{i + 1}: {nm}", fill=(0, 0, 0))
    leg.save(out_dir / "class_legend.png")

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tested_boards = []
    qualifying_gradcam_boards = 0

    for img_file in img_files:
        stem = img_file.stem
        rgb = np.asarray(Image.open(img_file).convert("RGB"))
        h, w = rgb.shape[:2]
        tested_boards.append({"board_id": stem, "image_dimensions": [h, w]})
        bmask = np.ones((h, w), dtype=bool) if args.no_suppress_background else detect_board_mask(rgb)

        candidates: List[Dict[str, Any]] = []
        for y in tile_starts(h, args.tile_size, args.stride):
            for x in tile_starts(w, args.tile_size, args.stride):
                crop = rgb[y : min(y + args.tile_size, h), x : min(x + args.tile_size, w)]
                ch, cw = crop.shape[:2]
                pad = np.full((args.tile_size, args.tile_size, 3), 114, dtype=np.uint8)
                pad[:ch, :cw] = crop
                ten = torch.from_numpy(((pad.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(device)

                with torch.inference_mode():
                    logits, masks = model(ten)
                    probs = logits[0].softmax(dim=-1)[:, 1:26]
                    masks_up = F.interpolate(masks[0:1], size=(args.tile_size, args.tile_size), mode="bilinear", align_corners=False)[0].sigmoid()
                    cls_ids = probs.argmax(dim=-1)
                    confs = probs.max(dim=-1).values

                tile_bmask = bmask[y : y + ch, x : x + cw]
                masks_np = masks_up[:, :ch, :cw].cpu().numpy()
                for q in range(len(cls_ids)):
                    cid = int(cls_ids[q]) + 1
                    sc = float(confs[q])
                    thr = float(cls_taus.get(str(cid), default_tau)) if cls_taus else default_tau
                    if sc < thr:
                        continue
                    bm = (masks_np[q] >= 0.50) & tile_bmask
                    area = int(bm.sum())
                    if area < 4:
                        continue
                    ys, xs = np.where(bm)
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                    gx1, gy1, gx2, gy2 = x + x1, y + y1, x + x2, y + y2
                    touches_edge = (
                        (x > 0 and x1 == 0)
                        or (y > 0 and y1 == 0)
                        or (x + cw < w and x2 == cw)
                        or (y + ch < h and y2 == ch)
                    )
                    candidates.append({
                        "category_id": cid, "class_code": CLASSES[cid - 1], "score": sc,
                        "bbox": [gx1, gy1, gx2, gy2], "crop_mask": bm[y1:y2, x1:x2], "area": area,
                        "touches_edge": touches_edge,
                        "tile_x": x, "tile_y": y, "query_idx": q, "tile_pad": pad,
                    })

        # Cross-tile class-aware Mask-IoU (>0.50) & containment (>0.70) NMS with complete-tile preference
        candidates.sort(key=lambda z: z["score"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for cand in candidates:
            dup = False
            replace_idx: Optional[int] = None
            cb, cm = cand["bbox"], cand["crop_mask"]
            for idx_p, prev in enumerate(kept):
                if cand["category_id"] != prev["category_id"]:
                    continue
                pb, pm = prev["bbox"], prev["crop_mask"]
                ix1, iy1 = max(cb[0], pb[0]), max(cb[1], pb[1])
                ix2, iy2 = min(cb[2], pb[2]), min(cb[3], pb[3])
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = int(np.logical_and(
                    cm[iy1 - cb[1] : iy2 - cb[1], ix1 - cb[0] : ix2 - cb[0]],
                    pm[iy1 - pb[1] : iy2 - pb[1], ix1 - pb[0] : ix2 - pb[0]],
                ).sum())
                if inter == 0:
                    continue
                union = cand["area"] + prev["area"] - inter
                iou = inter / union if union > 0 else 0.0
                contain = inter / min(cand["area"], prev["area"])
                if iou > 0.50 or contain > 0.70:
                    if (
                        replace_idx is None
                        and prev["touches_edge"]
                        and not cand["touches_edge"]
                        and cand["area"] > prev["area"]
                    ):
                        replace_idx = idx_p
                    else:
                        dup = True
                        replace_idx = None
                        break
            if replace_idx is not None and not dup:
                kept[replace_idx] = cand
            elif not dup:
                kept.append(cand)

        # Painter's rendering: largest components first, small passives on top
        # `_black_masks.png` stays pure (0,0,0) + canonical DISPLAY_RGB; `_instances.png` adds outlines & IDs
        kept.sort(key=lambda z: z["area"], reverse=True)
        inst_id_map = np.zeros((h, w), dtype=np.uint16)
        black = np.zeros_like(rgb)
        inst_vis = np.zeros_like(rgb)
        exported = []

        for iid, inst in enumerate(kept, 1):
            x1, y1, x2, y2 = inst["bbox"]
            cm, cid = inst["crop_mask"], inst["category_id"]
            inst_id_map[y1:y2, x1:x2][cm] = iid
            black[y1:y2, x1:x2][cm] = DISPLAY_RGB[cid - 1]
            inst_vis[y1:y2, x1:x2][cm] = DISPLAY_RGB[cid - 1]
            cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(inst_vis[y1:y2, x1:x2], cnts, -1, (255, 255, 255), thickness=1)
            if (x2 - x1) >= 18 and (y2 - y1) >= 14:
                cv2.putText(
                    inst_vis, str(iid), ((x1 + x2) // 2 - 6, (y1 + y2) // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA,
                )
            inst["instance_id"] = iid
            exported.append({
                "instance_id": iid, "category_id": cid, "class_code": inst["class_code"],
                "score": round(float(inst["score"]), 4), "bbox": [x1, y1, x2, y2], "area": int(inst["area"]),
            })

        Image.fromarray(rgb).save(out_dir / f"{stem}_rgb.png")
        Image.fromarray(black).save(out_dir / f"{stem}_black_masks.png")
        Image.fromarray(inst_vis).save(out_dir / f"{stem}_instances.png")
        Image.fromarray(inst_id_map).save(out_dir / f"{stem}_instance_ids.png")

        valid = inst_id_map > 0
        overlay = (0.50 * rgb.astype(np.float32) + 0.50 * black.astype(np.float32)).clip(0, 255).astype(np.uint8)
        overlay[~valid] = rgb[~valid]
        Image.fromarray(overlay).save(out_dir / f"{stem}_overlay.png")

        gradcam_logs = []
        if args.gradcam and kept:
            chosen, seen_cls, chosen_ids = [], set(), set()
            by_sc = sorted(kept, key=lambda z: z["score"], reverse=True)
            for cand in by_sc:
                if cand["category_id"] not in seen_cls:
                    chosen.append(cand)
                    chosen_ids.add(id(cand))
                    seen_cls.add(cand["category_id"])
                if len(chosen) >= 5:
                    break
            for cand in by_sc:
                if len(chosen) >= 5:
                    break
                if id(cand) not in chosen_ids:
                    chosen.append(cand)
                    chosen_ids.add(id(cand))

            for g_i, c_inst in enumerate(chosen, 1):
                cam, y_inst = compute_instance_gradcam(model, c_inst["tile_pad"], device, c_inst["category_id"], c_inst["query_idx"])
                gx, gy = c_inst["tile_x"], c_inst["tile_y"]
                gh, gw = min(args.tile_size, h - gy), min(args.tile_size, w - gx)
                hmap = cv2.cvtColor(cv2.applyColorMap((cam[:gh, :gw] * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
                gvis = rgb.copy()
                gvis[gy : gy + gh, gx : gx + gw] = (
                    0.5 * rgb[gy : gy + gh, gx : gx + gw].astype(np.float32) + 0.5 * hmap.astype(np.float32)
                ).clip(0, 255).astype(np.uint8)
                bx1, by1, bx2, by2 = c_inst["bbox"]
                cv2.rectangle(gvis, (bx1, by1), (bx2 - 1, by2 - 1), (255, 255, 255), 2)
                if g_i == 1:
                    Image.fromarray(gvis).save(out_dir / f"{stem}_gradcam.png")
                Image.fromarray(gvis).save(out_dir / f"{stem}_gradcam_{g_i:02d}.png")
                gradcam_logs.append({
                    "file": f"{stem}_gradcam_{g_i:02d}.png",
                    "instance_id": c_inst["instance_id"],
                    "query_idx": c_inst["query_idx"],
                    "class_code": c_inst["class_code"],
                    "confidence": round(float(c_inst["score"]), 4),
                    "target_score": round(float(y_inst), 4),
                    "hooked_layer": "pixel_decoder.mask_features_out",
                    "score_function": "P_q(c*) * sum(sigmoid(M_q))",
                })

        gradcam_warn = None
        board_gradcam_met = False
        if args.gradcam:
            req_per_board = args.min_gradcam if args.min_gradcam > 0 else 5
            board_gradcam_met = len(gradcam_logs) >= req_per_board
            if board_gradcam_met:
                qualifying_gradcam_boards += 1
            else:
                gradcam_warn = f"Generated {len(gradcam_logs)}/{req_per_board} instance Grad-CAMs on {stem}."
                print(f"[WARN] {gradcam_warn}")

        per_cls_cnt = {c: 0 for c in CLASSES}
        per_cls_confs: Dict[str, List[float]] = {c: [] for c in CLASSES}
        for rec in exported:
            per_cls_cnt[rec["class_code"]] += 1
            per_cls_confs[rec["class_code"]].append(rec["score"])
        per_cls_mean_conf = {c: (round(float(np.mean(v)), 4) if v else 0.0) for c, v in per_cls_confs.items()}

        (out_dir / f"{stem}_instances.json").write_text(json.dumps({
            "board_id": stem,
            "total_instances": len(exported),
            "per_class_counts": per_cls_cnt,
            "per_class_mean_confidence": per_cls_mean_conf,
            "gradcam_count": len(gradcam_logs),
            "gradcam_target_met": board_gradcam_met,
            "gradcam_warning": gradcam_warn,
            "gradcam_targets": gradcam_logs,
            "instances": exported,
            "threshold": default_tau,
            "class_thresholds_used": cls_taus is not None,
        }, indent=2))
        print(f"Processed instance: {stem} ({w}x{h}) -> {len(exported)} instances")

    req_boards = 0
    gradcam_req_met = True
    if args.gradcam:
        if args.min_gradcam_boards is not None:
            req_boards = max(0, int(args.min_gradcam_boards))
        elif args.min_gradcam > 0:
            req_boards = 3 if src.is_dir() else 1
        gradcam_req_met = (args.min_gradcam <= 0 or req_boards <= 0 or qualifying_gradcam_boards >= req_boards)
        if not gradcam_req_met:
            raise RuntimeError(
                f"Q2(c) Grad-CAM check failed: only {qualifying_gradcam_boards}/{req_boards} boards produced "
                f">= {args.min_gradcam} instance Grad-CAMs (evaluated {len(img_files)} boards)."
            )

    runtime_sec = round(time.time() - t_start, 3)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 1) if device.type == "cuda" else 0.0
    (out_dir / "run_manifest.json").write_text(json.dumps({
        "task": "instance",
        "tested_boards": tested_boards,
        "model_sha256": sha,
        "params_total": int(ckpt.get("params_total", p_inf)),
        "params_inference": p_inf,
        "params_trainable": int(ckpt.get("params_trainable", p_inf)),
        "runtime_sec": runtime_sec,
        "ms_per_board": round(1000.0 * runtime_sec / max(1, len(tested_boards)), 2),
        "peak_vram_mb": peak_vram_mb,
        "threshold": default_tau,
        "gradcam_enabled": bool(args.gradcam),
        "gradcam_min_per_board_required": int(args.min_gradcam) if args.gradcam else 0,
        "gradcam_min_boards_required": int(req_boards),
        "gradcam_boards_meeting_target": int(qualifying_gradcam_boards),
        "gradcam_requirement_met": bool(gradcam_req_met),
        "command": sys.argv,
        "device": dev_str,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "started_unix": t_start,
        "finished_unix": time.time(),
        "target_labels_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
