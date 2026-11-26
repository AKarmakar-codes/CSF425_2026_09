"""Corrected Mask2Former Transformer Decoder with Scale-Aware Dual-Branch Silkscreen Halo.

Fixes every defect verified in the prior implementation:
1. Proper Pre-LN Mask2Former order: Masked Cross-Attn -> Self-Attn -> FFN.
2. Initial mask prediction M_0 before Layer 0 + coarse-to-fine scale order [1/32 -> 1/16 -> 1/8].
3. 2D sinusoidal positional embeddings added to image keys (k = feat + pos_2d).
4. Detached attention masks with mandatory empty-row unblocking guard (never collapses
   into uniform unmasked softmax when tiny 0402 masks downsample below 0.5).
5. Float32 softmax precision inside cross-attention (prevents fp16 -1e9 overflow NaNs).
6. True Dual-Branch Cross-Attention (when use_halo=True):
   - Segmentation stream uses strictly tight un-dilated M_{l-1} -> clean mask refinement.
   - Classification silkscreen context stream shares visual K/V projections and reads a
     scale-calibrated halo ONLY on fine feature levels (k=3 at 1/8 & 1/16, k=1 at 1/32),
     feeding class_head via a gated residual WITHOUT blurring mask embeddings.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from src.models.pixel_decoder import PositionEmbeddingSine2D


class DualBranchMaskedCrossAttention(nn.Module):
    """Pre-LN Masked Cross-Attention with optional scale-calibrated Dual-Branch Halo."""

    def __init__(self, d_model: int = 192, nheads: int = 8, use_halo: bool = True):
        super().__init__()
        if d_model % nheads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nheads={nheads}")
        self.d_model = d_model
        self.nheads = nheads
        self.head_dim = d_model // nheads
        self.use_halo = use_halo

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        if use_halo:
            # Separate query + output projections for silkscreen halo readout, sharing K/V
            self.q_halo_proj = nn.Linear(d_model, d_model)
            self.out_halo_proj = nn.Linear(d_model, d_model)
            self.halo_gate = nn.Parameter(torch.tensor(0.1))  # small nonzero init for immediate gradient flow

    @staticmethod
    def _attend(
        q_heads: torch.Tensor,
        k_heads: torch.Tensor,
        v_heads: torch.Tensor,
        allow_bool_flat: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute scaled dot-product attention in true fp32 stability (bypassing AMP fp16 downcast)."""
        B, H, Q, D_h = q_heads.shape
        with torch.amp.autocast(q_heads.device.type, enabled=False):
            scores = torch.matmul(q_heads.float(), k_heads.float().transpose(-2, -1)) * (D_h ** -0.5)

            if allow_bool_flat is not None:
                # allow_bool_flat: (B, Q, HW) True where token is permitted
                has_any = allow_bool_flat.any(dim=-1, keepdim=True)
                safe_allow = torch.where(has_any, allow_bool_flat, torch.ones_like(allow_bool_flat))
                scores = scores.masked_fill(~safe_allow.unsqueeze(1), -1e9)

            attn = F.softmax(scores, dim=-1).to(v_heads.dtype)
        out = torch.matmul(attn, v_heads).transpose(1, 2).contiguous().view(B, Q, H * D_h)
        return out

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        key_feats: torch.Tensor,
        val_feats: torch.Tensor,
        allow_tight: Optional[torch.Tensor] = None,
        allow_halo: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            query: (B, Q, C) pre-normed query features
            query_pos: (B, Q, C) query positional embeddings
            key_feats: (B, HW, C) image features + 2D spatial PE
            val_feats: (B, HW, C) image features
            allow_tight: (B, Q, HW) boolean mask from un-dilated M_{l-1}
            allow_halo:  (B, Q, HW) boolean mask from scale-aware dilated M_{l-1}
        Returns:
            seg_out: (B, Q, C) tight mask cross-attention update
            cls_halo_out: (B, Q, C) or None silkscreen classification residual
        """
        B, Q, _ = query.shape
        HW = key_feats.shape[1]

        k = self.k_proj(key_feats).view(B, HW, self.nheads, self.head_dim).transpose(1, 2)
        v = self.v_proj(val_feats).view(B, HW, self.nheads, self.head_dim).transpose(1, 2)

        q_in = query + query_pos
        q_seg = self.q_proj(q_in).view(B, Q, self.nheads, self.head_dim).transpose(1, 2)
        seg_out = self.out_proj(self._attend(q_seg, k, v, allow_tight))

        cls_halo_out = None
        if self.use_halo:
            q_halo = self.q_halo_proj(q_in).view(B, Q, self.nheads, self.head_dim).transpose(1, 2)
            halo_raw = self._attend(q_halo, k, v, allow_halo if allow_halo is not None else allow_tight)
            cls_halo_out = torch.tanh(self.halo_gate) * self.out_halo_proj(halo_raw)

        return seg_out, cls_halo_out


class Mask2FormerDecoderLayer(nn.Module):
    """Single Pre-LN Mask2Former Decoder Layer: Masked Cross-Attn -> Self-Attn -> FFN."""

    def __init__(
        self,
        d_model: int = 192,
        nheads: int = 8,
        dim_feedforward: int = 768,
        dropout: float = 0.0,
        use_halo: bool = True,
    ):
        super().__init__()
        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = DualBranchMaskedCrossAttention(d_model, nheads=nheads, use_halo=use_halo)

        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _build_masks(
        prev_mask_prob: torch.Tensor,
        target_hw: Tuple[int, int],
        halo_kernel: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Downsample detached mask and compute tight + scale-calibrated halo boolean masks."""
        H, W = target_hw
        m = F.interpolate(prev_mask_prob.detach().float(), size=(H, W), mode="bilinear", align_corners=False)
        allow_tight = (m > 0.5).flatten(2)  # (B, Q, HW)
        allow_halo = None
        if halo_kernel > 1:
            pad = halo_kernel // 2
            m_dil = F.max_pool2d(m, kernel_size=halo_kernel, stride=1, padding=pad)
            allow_halo = (m_dil > 0.5).flatten(2)
        return allow_tight, allow_halo

    def forward(
        self,
        query: torch.Tensor,
        query_pos: torch.Tensor,
        feature_map: torch.Tensor,
        pos_map: torch.Tensor,
        prev_mask_prob: Optional[torch.Tensor],
        halo_kernel: int = 3,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, C, H, W = feature_map.shape
        feat_flat = feature_map.flatten(2).transpose(1, 2)  # (B, HW, C)
        key_flat = feat_flat + pos_map.flatten(2).transpose(1, 2)

        allow_tight, allow_halo = (None, None)
        if prev_mask_prob is not None:
            allow_tight, allow_halo = self._build_masks(
                prev_mask_prob, (H, W), halo_kernel if self.cross_attn.use_halo else 1
            )

        # 1. Pre-LN Masked Cross-Attention FIRST (with separate silkscreen halo readout)
        q_norm = self.norm_ca(query)
        seg_delta, cls_halo_delta = self.cross_attn(
            q_norm, query_pos, key_flat, feat_flat, allow_tight=allow_tight, allow_halo=allow_halo
        )
        query = query + seg_delta

        # 2. Pre-LN Query Self-Attention SECOND
        q_sa = self.norm_sa(query)
        qk_sa = q_sa + query_pos
        query = query + self.self_attn(qk_sa, qk_sa, q_sa, need_weights=False)[0]

        # 3. Pre-LN Feed-Forward Network THIRD
        query = query + self.ffn(self.norm_ffn(query))

        return query, cls_halo_delta


class HaloMaskedTransformerDecoder(nn.Module):
    """6-layer Mask2Former Decoder with Two-Stage Spatial Query Init & Dual-Branch Halo."""

    def __init__(
        self,
        num_classes: int = 25,
        num_queries: int = 200,
        d_model: int = 192,
        nheads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 768,
        use_halo: bool = True,
        use_two_stage: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model
        self.num_layers = num_layers
        self.use_halo = use_halo
        self.use_two_stage = use_two_stage

        self.query_feat = nn.Embedding(num_queries, d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.pe_2d = PositionEmbeddingSine2D(d_model)

        if use_two_stage:
            # Mask DINO / DINO Mixed Query Selection on multi-scale encoder outputs [p3, p4, p5]
            self.enc_norm = nn.LayerNorm(d_model)
            self.enc_level_embed = nn.Parameter(torch.zeros(3, d_model))
            nn.init.normal_(self.enc_level_embed, std=0.02)
            self.enc_cls_head = nn.Linear(d_model, num_classes)
            nn.init.constant_(self.enc_cls_head.bias, -4.595)  # Focal prior p=0.01
            self.enc_feat_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))
            self.enc_pos_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model))

        self.layers = nn.ModuleList([
            Mask2FormerDecoderLayer(
                d_model=d_model,
                nheads=nheads,
                dim_feedforward=dim_feedforward,
                use_halo=use_halo,
            )
            for _ in range(num_layers)
        ])

        self.decoder_norm = nn.LayerNorm(d_model)
        self.class_head = nn.Linear(d_model, num_classes + 1)  # 0=no-object, 1..25=PCB classes
        self.mask_embed_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        # Scale-aware halo kernels corresponding to [p3 (1/8), p4 (1/16), p5 (1/32)]
        self.scale_halo_kernels = (3, 3, 1)

    def _select_two_stage_queries(
        self,
        multi_scale_features: List[torch.Tensor],
        pos_maps: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Score dense encoder levels and initialize top-K queries via Mixed Query Selection."""
        feats_list, pos_list, ranks_list, enc_logits_levels = [], [], [], []
        B = multi_scale_features[0].shape[0]
        for lvl_idx, (feat_map, pos_map) in enumerate(zip(multi_scale_features, pos_maps)):
            _, C, H_l, W_l = feat_map.shape
            lvl_e = self.enc_level_embed[lvl_idx % self.enc_level_embed.shape[0]].view(1, C, 1, 1)
            f_norm = self.enc_norm((feat_map + lvl_e).flatten(2).transpose(1, 2))  # (B, HW, C)
            logits_flat = self.enc_cls_head(f_norm)  # (B, HW, num_classes)
            logits_2d = logits_flat.transpose(1, 2).reshape(B, self.num_classes, H_l, W_l)
            enc_logits_levels.append(logits_2d)

            # 3x3 spatial peak promotion prevents large ICs from saturating top-K slots over SMDs
            score_2d = logits_2d.detach().float().sigmoid().max(dim=1, keepdim=True)[0]
            is_peak = score_2d >= (F.max_pool2d(score_2d, kernel_size=3, stride=1, padding=1) - 1e-6)
            rank_2d = torch.where(is_peak, score_2d, score_2d * 0.25 - 1.0)

            feats_list.append(f_norm)
            pos_list.append(pos_map.flatten(2).transpose(1, 2))
            ranks_list.append(rank_2d.flatten(1))

        feats_all = torch.cat(feats_list, dim=1)
        pos_all = torch.cat(pos_list, dim=1)
        ranks_all = torch.cat(ranks_list, dim=1)

        k = min(self.num_queries, ranks_all.shape[1])
        _, topk_idx = torch.topk(ranks_all, k=k, dim=1, sorted=True)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        sel_feat = torch.gather(feats_all, 1, idx_exp)
        sel_pos = torch.gather(pos_all, 1, idx_exp)
        if k < self.num_queries:
            pad_len = self.num_queries - k
            sel_feat = F.pad(sel_feat, (0, 0, 0, pad_len))
            sel_pos = F.pad(sel_pos, (0, 0, 0, pad_len))

        query = self.query_feat.weight.unsqueeze(0).expand(B, -1, -1) + self.enc_feat_proj(sel_feat)
        query_pos = self.enc_pos_proj(sel_pos) + self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        return query, query_pos, enc_logits_levels

    def _predict_heads(
        self,
        query: torch.Tensor,
        mask_features: torch.Tensor,
        cls_halo_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_norm = self.decoder_norm(query)
        q_cls = q_norm if cls_halo_delta is None else self.decoder_norm(query + cls_halo_delta)
        pred_logits = self.class_head(q_cls)
        mask_embed = self.mask_embed_head(q_norm)
        pred_masks = torch.einsum("bqd,bdhw->bqhw", mask_embed, mask_features)
        return pred_logits, pred_masks, pred_masks.sigmoid()

    def forward(
        self,
        mask_features: torch.Tensor,
        multi_scale_features: List[torch.Tensor],
    ) -> List[Dict[str, torch.Tensor]]:
        """Forward pass computing M_0 + L refined predictions coarse-to-fine."""
        B = mask_features.shape[0]
        pos_maps = [self.pe_2d(f) for f in multi_scale_features]

        enc_logits_levels: Optional[List[torch.Tensor]] = None
        if self.use_two_stage:
            query, query_pos, enc_logits_levels = self._select_two_stage_queries(
                multi_scale_features, pos_maps
            )
        else:
            query = self.query_feat.weight.unsqueeze(0).expand(B, -1, -1)
            query_pos = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)

        outputs: List[Dict[str, torch.Tensor]] = []
        logits_0, masks_0, cur_prob = self._predict_heads(query, mask_features, None)
        out0: Dict[str, Any] = {"pred_logits": logits_0, "pred_masks": masks_0}
        if enc_logits_levels is not None:
            out0["enc_logits_levels"] = enc_logits_levels
        outputs.append(out0)

        n_scales = len(multi_scale_features)
        for layer_idx, layer in enumerate(self.layers):
            scale_idx = (n_scales - 1) - (layer_idx % n_scales)
            feat_map = multi_scale_features[scale_idx]
            pos_map = pos_maps[scale_idx]
            halo_k = self.scale_halo_kernels[scale_idx] if scale_idx < len(self.scale_halo_kernels) else 1

            # Checkpoint only high-token p3 layers (HW >= 16384; 200 MiB/branch) to keep VRAM ~6 GB without p4 recompute
            if self.training and torch.is_grad_enabled() and feat_map.shape[-2] * feat_map.shape[-1] >= 16384:
                query, cls_halo_delta = grad_checkpoint(
                    layer, query, query_pos, feat_map, pos_map, cur_prob, halo_k,
                    use_reentrant=False,
                )
            else:
                query, cls_halo_delta = layer(
                    query, query_pos, feat_map, pos_map, prev_mask_prob=cur_prob, halo_kernel=halo_k
                )
            logits_l, masks_l, cur_prob = self._predict_heads(query, mask_features, cls_halo_delta)
            outputs.append({"pred_logits": logits_l, "pred_masks": masks_l})

        return outputs
