"""Pure-PyTorch Multi-Scale Pixel Decoders for PCB-Mask2Former-v2.

Zero custom CUDA/C++ extensions required (guaranteed fresh-env reproducibility).
Provides two empirically benchmarkable options in Stage E1:
1. BiFPNContextPixelDecoder ("bifpn_context", default exam-safe):
   - Lateral projections from 1/4, 1/8, 1/16, 1/32 -> hidden_dim (192).
   - 2-layer Pre-LN Transformer Self-Attention on 1/32 (1024 tokens at 1024x1024)
     with 2D sinusoidal PE for global board layout awareness.
   - 2-pass Depthwise-Separable BiFPN + Squeeze-and-Excitation channel attention
     for crisp small-component reconstruction down to 1/4 `mask_features`.
2. MSDeformablePyTorchPixelDecoder ("msdeform_pytorch"):
   - Pure-PyTorch Multi-Scale Deformable Attention via F.grid_sample over
     selected scales (e.g. ["res4", "res5"] or ["res3", "res4", "res5"]) +
     top-down FPN lateral fusion to 1/4 `mask_features`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def gn_groups(channels: int) -> int:
    for g in (32, 24, 16, 8, 4, 2):
        if channels % g == 0:
            return g
    return 1


class PositionEmbeddingSine2D(nn.Module):
    """2D sinusoidal spatial positional encoding normalized to [0, 2*pi]."""

    def __init__(self, num_pos_feats: int, temperature: float = 10000.0):
        super().__init__()
        if num_pos_feats % 4 != 0:
            raise ValueError(f"Embedding dim must be divisible by 4, got {num_pos_feats}")
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x (B, C, H, W) -> Returns (B, num_pos_feats, H, W)."""
        B, _, H, W = x.shape
        n = self.num_pos_feats // 4
        device = x.device
        dtype = torch.float32

        dim_t = torch.arange(n, device=device, dtype=dtype)
        dim_t = self.temperature ** (2 * (dim_t // 2) / max(1, n))

        y_embed = torch.linspace(0.0, 2.0 * math.pi, H, device=device, dtype=dtype)
        x_embed = torch.linspace(0.0, 2.0 * math.pi, W, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y_embed, x_embed, indexing="ij")  # (H, W)

        pos_y = yy[..., None] / dim_t
        pos_x = xx[..., None] / dim_t
        pe = torch.cat(
            (pos_y.sin(), pos_y.cos(), pos_x.sin(), pos_x.cos()), dim=-1
        )  # (H, W, D)
        pe = pe.permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        return pe.to(x.dtype)


class SepConvGN(nn.Module):
    """Depthwise-separable 3x3 Conv + GroupNorm + GELU."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(gn_groups(channels), channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.pw(self.dw(x))))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w


class BiFPNLevel(nn.Module):
    """2-input and 3-input Fast Normalized BiFPN block."""

    def __init__(self, channels: int, n_inputs: int = 2):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))
        self.conv = SepConvGN(channels)
        self.se = SEBlock(channels)

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        w = F.relu(self.weights)
        w = w / (w.sum() + 1e-4)
        fused = sum(w[i] * xs[i] for i in range(len(xs)))
        return self.se(self.conv(fused))


class CoarseContextBlock(nn.Module):
    """Pre-LN Self-Attention Transformer block on 1/32 p5 map with 2D PE."""

    def __init__(self, d_model: int, nheads: int = 8, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nheads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        ff = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.GELU(),
            nn.Linear(ff, d_model),
        )

    def forward(self, x_flat: torch.Tensor, pos_flat: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x_flat)
        qk = h + pos_flat
        x_flat = x_flat + self.attn(qk, qk, h, need_weights=False)[0]
        x_flat = x_flat + self.mlp(self.norm2(x_flat))
        return x_flat


class BiFPNContextPixelDecoder(nn.Module):
    """BiFPN + Coarse-Scale Context + High-Res 1/4 Mask Feature Fusion."""

    def __init__(
        self,
        in_channels: Dict[str, int],
        hidden_dim: int = 192,
        mask_dim: int = 192,
        num_context_layers: int = 2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_dim = mask_dim
        g = gn_groups(hidden_dim)

        # Lateral 1x1 projections
        self.lat_c2 = nn.Sequential(nn.Conv2d(in_channels["res2"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c3 = nn.Sequential(nn.Conv2d(in_channels["res3"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c4 = nn.Sequential(nn.Conv2d(in_channels["res4"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c5 = nn.Sequential(nn.Conv2d(in_channels["res5"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))

        self.has_detail = "detail" in in_channels
        if self.has_detail:
            self.lat_detail = nn.Sequential(
                nn.Conv2d(in_channels["detail"], hidden_dim, 1, bias=False),
                nn.GroupNorm(g, hidden_dim),
            )
        else:
            self.lat_detail = None

        # Global board layout self-attention on 1/32 p5
        self.pe_2d = PositionEmbeddingSine2D(hidden_dim)
        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.p5_context = nn.ModuleList([
            CoarseContextBlock(hidden_dim, nheads=nheads) for _ in range(num_context_layers)
        ])

        # Pass 1 top-down (p5 -> p4 -> p3 -> p2)
        self.td_p4 = BiFPNLevel(hidden_dim, n_inputs=2)
        self.td_p3 = BiFPNLevel(hidden_dim, n_inputs=2)
        self.td_p2 = BiFPNLevel(hidden_dim, n_inputs=3 if self.has_detail else 2)

        # Pass 2 bottom-up (p2 -> p3 -> p4 -> p5) with cross-scale skip
        self.bu_p3 = BiFPNLevel(hidden_dim, n_inputs=3)
        self.bu_p4 = BiFPNLevel(hidden_dim, n_inputs=3)
        self.bu_p5 = BiFPNLevel(hidden_dim, n_inputs=2)

        # Final 1/4 high-res mask projection (Grad-CAM hook point: mask_features_out)
        self.mask_features_out = nn.Sequential(
            nn.Conv2d(hidden_dim, mask_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(mask_dim), mask_dim),
            nn.GELU(),
        )
        self.last_mask_features: torch.Tensor | None = None

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        p2_in = self.lat_c2(features["res2"])  # 1/4
        p3_in = self.lat_c3(features["res3"])  # 1/8
        p4_in = self.lat_c4(features["res4"])  # 1/16
        p5_in = self.lat_c5(features["res5"])  # 1/32

        # Coarse-scale global Transformer self-attention on p5 (32x32)
        B, C, H5, W5 = p5_in.shape
        pos5 = self.pe_2d(p5_in).flatten(2).transpose(1, 2)  # (B, H5*W5, C)
        x5 = p5_in.flatten(2).transpose(1, 2)
        for blk in self.p5_context:
            x5 = blk(x5, pos5)
        p5_ctx = x5.transpose(1, 2).reshape(B, C, H5, W5)

        # Top-down pass
        p4_td = self.td_p4(p4_in, F.interpolate(p5_ctx, size=p4_in.shape[-2:], mode="bilinear", align_corners=False))
        p3_td = self.td_p3(p3_in, F.interpolate(p4_td, size=p3_in.shape[-2:], mode="bilinear", align_corners=False))
        p3_up = F.interpolate(p3_td, size=p2_in.shape[-2:], mode="bilinear", align_corners=False)
        if self.lat_detail is not None and "detail" in features:
            d_feat = self.lat_detail(features["detail"])
            p2_out = self.td_p2(p2_in, p3_up, d_feat)
        else:
            p2_out = self.td_p2(p2_in, p3_up)

        # Bottom-up pass
        p3_out = self.bu_p3(p3_in, p3_td, F.interpolate(p2_out, size=p3_in.shape[-2:], mode="bilinear", align_corners=False))
        p4_out = self.bu_p4(p4_in, p4_td, F.interpolate(p3_out, size=p4_in.shape[-2:], mode="bilinear", align_corners=False))
        p5_out = self.bu_p5(p5_ctx, F.interpolate(p4_out, size=p5_in.shape[-2:], mode="bilinear", align_corners=False))

        mask_features = self.mask_features_out(p2_out)
        self.last_mask_features = mask_features
        return mask_features, [p3_out, p4_out, p5_out]


# ---------------------------------------------------------------------------
# Option B: Pure-PyTorch Multi-Scale Deformable Attention (via F.grid_sample)
# ---------------------------------------------------------------------------

class PurePyTorchMSDeformAttn(nn.Module):
    """100% Pure-PyTorch MSDeformAttn using bilinear F.grid_sample (no CUDA C++ compile)."""

    def __init__(self, d_model: int = 192, n_levels: int = 2, n_heads: int = 8, n_points: int = 4):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points

        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.n_heads, 1, 1, 2)
        grid_init = grid_init.repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= (i + 1)
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid_init.view(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        input_flatten: torch.Tensor,
        spatial_shapes: List[Tuple[int, int]],
    ) -> torch.Tensor:
        """
        Args:
            query: (B, Lq, C)
            reference_points: (B, Lq, n_levels, 2) in [0, 1] (x, y)
            input_flatten: (B, sum(H_l*W_l), C)
            spatial_shapes: list of (H_l, W_l)
        """
        B, Lq, _ = query.shape
        head_dim = self.d_model // self.n_heads

        value = self.value_proj(input_flatten).view(B, -1, self.n_heads, head_dim)
        offsets = self.sampling_offsets(query).view(B, Lq, self.n_heads, self.n_levels, self.n_points, 2)
        attn = self.attention_weights(query).view(B, Lq, self.n_heads, self.n_levels * self.n_points)
        attn = F.softmax(attn.float(), dim=-1).to(value.dtype).view(B, Lq, self.n_heads, self.n_levels, self.n_points)

        offset_norm = torch.tensor(
            [[w, h] for (h, w) in spatial_shapes], dtype=query.dtype, device=query.device
        )  # (n_levels, 2)
        locs = reference_points[:, :, None, :, None, :] + offsets / offset_norm[None, None, None, :, None, :]
        sampling_grids = 2.0 * locs - 1.0  # [-1, 1] for grid_sample

        sampled_list = []
        start = 0
        for lvl, (H_l, W_l) in enumerate(spatial_shapes):
            end = start + H_l * W_l
            val_lvl = value[:, start:end].permute(0, 2, 3, 1).reshape(B * self.n_heads, head_dim, H_l, W_l)
            grid_lvl = sampling_grids[:, :, :, lvl].permute(0, 2, 1, 3, 4).reshape(
                B * self.n_heads, Lq, self.n_points, 2
            )
            # float32 grid_sample avoids half-precision precision artifacts
            sampled = F.grid_sample(
                val_lvl.float(), grid_lvl.float(), mode="bilinear", padding_mode="zeros", align_corners=False
            ).to(query.dtype)
            # (B*nheads, head_dim, Lq, n_points) -> (B, Lq, nheads, head_dim, n_points)
            sampled = sampled.view(B, self.n_heads, head_dim, Lq, self.n_points).permute(0, 3, 1, 2, 4)
            sampled_list.append(sampled)
            start = end

        stacked = torch.stack(sampled_list, dim=4)  # (B, Lq, nheads, head_dim, n_levels, n_points)
        out = (stacked * attn.unsqueeze(3)).sum(dim=(-2, -1)).reshape(B, Lq, self.d_model)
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
        src = src + self.ffn(self.norm2(src))
        return src


class MSDeformablePyTorchPixelDecoder(nn.Module):
    """Pure-PyTorch Multi-Scale Deformable Encoder + FPN/BiFPN High-Res Fusion."""

    def __init__(
        self,
        in_channels: Dict[str, int],
        hidden_dim: int = 192,
        mask_dim: int = 192,
        num_layers: int = 4,
        encode_levels: Sequence[str] = ("res4", "res5"),
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_dim = mask_dim
        self.encode_levels = tuple(encode_levels)
        n_levels = len(self.encode_levels)
        g = gn_groups(hidden_dim)

        self.lat_c2 = nn.Sequential(nn.Conv2d(in_channels["res2"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c3 = nn.Sequential(nn.Conv2d(in_channels["res3"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c4 = nn.Sequential(nn.Conv2d(in_channels["res4"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        self.lat_c5 = nn.Sequential(nn.Conv2d(in_channels["res5"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))

        self.has_detail = "detail" in in_channels
        if self.has_detail:
            self.lat_detail = nn.Sequential(nn.Conv2d(in_channels["detail"], hidden_dim, 1, bias=False), nn.GroupNorm(g, hidden_dim))
        else:
            self.lat_detail = None

        self.pe_2d = PositionEmbeddingSine2D(hidden_dim)
        self.level_embed = nn.Parameter(torch.zeros(n_levels, hidden_dim))
        nn.init.normal_(self.level_embed, std=0.02)

        nheads = 8 if hidden_dim % 8 == 0 else 4
        self.enc_layers = nn.ModuleList([
            MSDeformEncLayer(hidden_dim, n_levels=n_levels, nheads=nheads, n_points=4, d_ffn=hidden_dim * 3)
            for _ in range(num_layers)
        ])

        self.smooth_p3 = SepConvGN(hidden_dim)
        self.smooth_p2 = BiFPNLevel(hidden_dim, n_inputs=3 if self.has_detail else 2)
        self.mask_features_out = nn.Sequential(
            nn.Conv2d(hidden_dim, mask_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(mask_dim), mask_dim),
            nn.GELU(),
        )
        self.last_mask_features: torch.Tensor | None = None

    @staticmethod
    def _get_reference_points(spatial_shapes: List[Tuple[int, int]], device, dtype) -> torch.Tensor:
        ref_list = []
        for H_l, W_l in spatial_shapes:
            y = (torch.arange(H_l, device=device, dtype=dtype) + 0.5) / H_l
            x = (torch.arange(W_l, device=device, dtype=dtype) + 0.5) / W_l
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            ref_list.append(torch.stack([xx, yy], dim=-1).reshape(-1, 2))
        all_pts = torch.cat(ref_list, dim=0)  # (L_sum, 2)
        return all_pts.unsqueeze(0).unsqueeze(2).repeat(1, 1, len(spatial_shapes), 1)

    def forward(self, features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        proj = {
            "res2": self.lat_c2(features["res2"]),
            "res3": self.lat_c3(features["res3"]),
            "res4": self.lat_c4(features["res4"]),
            "res5": self.lat_c5(features["res5"]),
        }

        srcs, poss, shapes = [], [], []
        for lvl, name in enumerate(self.encode_levels):
            f = proj[name]
            _, _, H_l, W_l = f.shape
            shapes.append((H_l, W_l))
            srcs.append(f.flatten(2).transpose(1, 2))
            p = self.pe_2d(f).flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1)
            poss.append(p)

        src_flat = torch.cat(srcs, dim=1)
        pos_flat = torch.cat(poss, dim=1)
        ref_pts = self._get_reference_points(shapes, src_flat.device, src_flat.dtype).expand(src_flat.shape[0], -1, -1, -1)

        for layer in self.enc_layers:
            src_flat = layer(src_flat, pos_flat, ref_pts, shapes)

        # Unpack encoded maps
        start = 0
        for name, (H_l, W_l) in zip(self.encode_levels, shapes):
            end = start + H_l * W_l
            proj[name] = src_flat[:, start:end].transpose(1, 2).reshape(-1, self.hidden_dim, H_l, W_l)
            start = end

        p5_out = proj["res5"]
        p4_out = proj["res4"]
        if "res3" in self.encode_levels:
            p3_out = proj["res3"]
        else:
            p3_out = self.smooth_p3(proj["res3"] + F.interpolate(p4_out, size=proj["res3"].shape[-2:], mode="bilinear", align_corners=False))

        p3_up = F.interpolate(p3_out, size=proj["res2"].shape[-2:], mode="bilinear", align_corners=False)
        if self.lat_detail is not None and "detail" in features:
            p2_out = self.smooth_p2(proj["res2"], p3_up, self.lat_detail(features["detail"]))
        else:
            p2_out = self.smooth_p2(proj["res2"], p3_up)

        mask_features = self.mask_features_out(p2_out)
        self.last_mask_features = mask_features
        return mask_features, [p3_out, p4_out, p5_out]


def build_pixel_decoder(
    pixel_decoder_type: str,
    in_channels: Dict[str, int],
    hidden_dim: int = 192,
    mask_dim: int = 192,
) -> nn.Module:
    kind = pixel_decoder_type.lower()
    if kind == "bifpn_context":
        return BiFPNContextPixelDecoder(in_channels, hidden_dim=hidden_dim, mask_dim=mask_dim, num_context_layers=2)
    if kind == "msdeform_pytorch":
        return MSDeformablePyTorchPixelDecoder(
            in_channels, hidden_dim=hidden_dim, mask_dim=mask_dim, num_layers=4, encode_levels=("res4", "res5")
        )
    if kind == "msdeform_pytorch_3lvl":
        return MSDeformablePyTorchPixelDecoder(
            in_channels, hidden_dim=hidden_dim, mask_dim=mask_dim, num_layers=4, encode_levels=("res3", "res4", "res5")
        )
    raise ValueError(f"Unsupported pixel_decoder_type: {pixel_decoder_type}")
