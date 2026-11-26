"""Backbone Feature Extractor for PCB-Mask2Former-v2.

Implements:
- ConvNeXtPicoBackbone: Self-contained pure-PyTorch ConvNeXt-Pico (~8.53M params,
  7x7 depthwise kernels for silkscreen & component texture context) + optional
  overlapping 1/2 -> 1/4 edge detail stem (~19K params) to protect tiny 0402 passives.

Because ConvNeXtPicoBackbone is written purely in PyTorch nn modules matching timm's
state_dict schema, trained checkpoints load cleanly in standalone inference scripts
with ZERO dependency on `timm` or internet access.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for (N, C, H, W) feature maps."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * rand


class ConvNeXtMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ConvNeXtBlock(nn.Module):
    """ConvNeXt residual block with 7x7 depthwise conv matching timm layout."""

    def __init__(self, dim: int, drop_path: float = 0.0, layer_scale_init: float = 1e-6):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = ConvNeXtMLP(dim, mlp_ratio=4.0)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)  # (N, H, W, C)
        x = self.norm(x)
        x = self.mlp(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, C, H, W)
        return shortcut + self.drop_path(x)


class ConvNeXtStage(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        depth: int,
        downsample: bool,
        drop_probs: Tuple[float, ...],
    ):
        super().__init__()
        if downsample:
            self.downsample = nn.Sequential(
                LayerNorm2d(in_chs, eps=1e-6),
                nn.Conv2d(in_chs, out_chs, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(*[
            ConvNeXtBlock(out_chs, drop_path=drop_probs[i])
            for i in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.blocks(x)
        return x


class ConvNeXtPicoBackbone(nn.Module):
    """Self-contained ConvNeXt-Pico multi-scale backbone (~8.53M params).

    Outputs multi-scale dict:
        - "res2": (B,  64, H/4,  W/4)  (+ optional overlapping 3x3 detail stem fusion)
        - "res3": (B, 128, H/8,  W/8)
        - "res4": (B, 256, H/16, W/16)
        - "res5": (B, 512, H/32, W/32)
        - "detail": (B, 64, H/4, W/4)  (if use_detail_stem=True)
    """

    def __init__(
        self,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
        use_detail_stem: bool = True,
    ):
        super().__init__()
        depths = (2, 2, 6, 2)
        dims = (64, 128, 256, 512)

        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6),
        )

        dp_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        stages = []
        cur = 0
        for s_idx in range(4):
            in_chs = dims[0] if s_idx == 0 else dims[s_idx - 1]
            stage = ConvNeXtStage(
                in_chs=in_chs,
                out_chs=dims[s_idx],
                depth=depths[s_idx],
                downsample=(s_idx > 0),
                drop_probs=tuple(dp_rates[cur : cur + depths[s_idx]]),
            )
            stages.append(stage)
            cur += depths[s_idx]
        self.stages = nn.ModuleList(stages)

        self.use_detail_stem = use_detail_stem
        if use_detail_stem:
            # Lightweight overlapping 3x3 stem preserving crisp edges on 4-12px 0402 passives
            self.detail_stem = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
        else:
            self.detail_stem = None

        self.out_channels: Dict[str, int] = {
            "res2": 64,
            "res3": 128,
            "res4": 256,
            "res5": 512,
        }
        if use_detail_stem:
            self.out_channels["detail"] = 64

        self.pretrained_loaded: bool = False
        self.pretrained_variant: str | None = None
        self.pretrained_tensors_matched: str = "0/0"
        if pretrained:
            self._load_pretrained_timm()

    def _load_pretrained_timm(self) -> None:
        """Load ImageNet-1K pretrained weights from timm during training only."""
        try:
            import timm
        except ImportError:
            print("[Backbone] Warning: `timm` not installed; ConvNeXt-Pico initialized from scratch.")
            return

        src_model = None
        loaded_variant = None

        local_candidates = []
        env_w = os.environ.get("A2_PRETRAINED_CONVNEXT")
        if env_w:
            local_candidates.append(Path(env_w))
        repo_base = Path(__file__).resolve().parents[2]
        local_candidates.extend([
            repo_base / ".cache" / "convnext_pico.d1_in1k.safetensors",
            repo_base / "weights" / "convnext_pico_d1_in1k.safetensors",
        ])
        for cand in local_candidates:
            if cand.is_file():
                try:
                    src_model = timm.create_model(
                        "convnext_pico.d1_in1k", pretrained=False, checkpoint_path=str(cand)
                    )
                    loaded_variant = f"convnext_pico.d1_in1k (local:{cand.name})"
                    print(f"[Backbone] Loaded ImageNet-1K weights locally from `{cand}`.")
                    break
                except Exception as exc:
                    print(f"[Backbone] Warning: local `{cand}` load failed ({exc}); trying timm hub.")

        if src_model is None:
            for variant in ("convnext_pico.d1_in1k", "convnext_pico"):
                try:
                    src_model = timm.create_model(variant, pretrained=True)
                    loaded_variant = variant
                    print(f"[Backbone] Loaded ImageNet-1K weights via timm `{variant}`.")
                    break
                except Exception:
                    continue

        if src_model is None:
            print("[Backbone] Warning: Could not download/load timm ConvNeXt-Pico weights; using random init.")
            return

        src_sd = src_model.state_dict()
        dst_sd = self.state_dict()
        matched = 0
        reshaped = 0
        skipped = []
        for k, v in dst_sd.items():
            if k.startswith("detail_stem."):
                continue
            src_t = src_sd.get(k)
            if src_t is not None and src_t.shape == v.shape:
                dst_sd[k] = src_t.clone()
                matched += 1
            elif src_t is not None and src_t.numel() == v.numel():
                # timm ConvNeXt variants with conv_mlp=True store pointwise fc1/fc2 as 4D (out, in, 1, 1)
                dst_sd[k] = src_t.reshape(v.shape).clone()
                matched += 1
                reshaped += 1
            else:
                skipped.append((k, tuple(v.shape), None if src_t is None else tuple(src_t.shape)))
        self.load_state_dict(dst_sd)
        expected = sum(1 for k in dst_sd if not k.startswith("detail_stem."))
        self.pretrained_loaded = (expected > 0 and matched >= max(1, int(0.95 * expected)))
        self.pretrained_variant = loaded_variant
        self.pretrained_tensors_matched = f"{matched}/{expected}"
        print(
            f"[Backbone] Transferred {self.pretrained_tensors_matched} ConvNeXt-Pico tensors cleanly "
            f"(reshaped={reshaped})."
        )
        if skipped:
            print(f"[Backbone] Unmatched keys ({len(skipped)}): {skipped[:5]}")

    def freeze_early_stages(self, freeze: bool = True) -> None:
        """Optionally freeze stem + stage 0 during early warmup epochs."""
        for p in self.stem.parameters():
            p.requires_grad = not freeze
        for p in self.stages[0].parameters():
            p.requires_grad = not freeze

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.detail_stem is not None:
            out["detail"] = self.detail_stem(x)

        feat = self.stem(x)
        c2 = self.stages[0](feat)
        c3 = self.stages[1](c2)
        c4 = self.stages[2](c3)
        c5 = self.stages[3](c4)

        out["res2"] = c2
        out["res3"] = c3
        out["res4"] = c4
        out["res5"] = c5
        return out


def build_backbone(
    name: str = "convnext_pico",
    pretrained: bool = True,
    use_detail_stem: bool = True,
) -> nn.Module:
    name_l = name.lower()
    if name_l == "convnext_pico":
        return ConvNeXtPicoBackbone(pretrained=pretrained, use_detail_stem=use_detail_stem)
    raise ValueError(f"Unsupported backbone: {name}. Standardized architecture uses 'convnext_pico'.")
