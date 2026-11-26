"""Training Driver for PCB-Mask2Former-v2 (Sanity Overfit, Ablations E2 & Main Suite E3).

Supports:
- Single-source YAML defaults (`config.yml` via `--config`) + mandatory zero-shot tile verification.
- Stage E1 `--sanity-overfit`: fits 4 static tiles for 75 epochs to prove zero bugs.
- Ablation Suite:
  * Run 1: Standard Mask2Former Baseline (no halo, CE cls, no PointRend/Boundary).
  * Run 2: Static-Query Re-Engineered Bundle (Halo + Seesaw_fg + PointRend + Multi-Scale Boundary,
           without Two-Stage Query Init / loss_enc).
  * Run 3: Full Re-Engineered PCB-Mask2Former-v2 (ConvNeXt-Pico + BiFPNContext +
           Two-Stage Spatial Query Init + Dual-Branch Scale-Aware Halo +
           Decoupled Seesaw/Logit-Adj + PointRend + Multi-Scale Boundary).
- Model EMA weights, linear warmup + cosine annealing, AMP, exact source-val C1 & C2 tracking.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, validate_source_only_tiles
from src.constants import CLASSES, NUM_CLASSES, compute_efficiency_multiplier
from src.evaluation.diagnostic_metrics import (
    SemanticAccumulator,
    compute_dataset_instance_metrics,
    extract_fullres_gt_instances,
)
from src.models.criterion import SetCriterion
from src.models.mask2former import CompactMask2Former
from src.semantic.dataset import PCBTileDataset, build_repeat_factor_sampler, collate_fn


class ModelEMA:
    """Exponential Moving Average of model parameters & buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                v.copy_(src)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_fg_priors(records: List[Dict[str, Any]]) -> torch.Tensor:
    counts = np.ones(NUM_CLASSES, dtype=np.float64)
    for rec in records:
        for obj in rec.get("objects", []):
            cid = int(obj.get("category_id", 0))
            if 1 <= cid <= NUM_CLASSES:
                counts[cid - 1] += 1.0
    priors = counts / counts.sum()
    return torch.tensor(priors, dtype=torch.float32)


def build_optimizer(
    model: nn.Module,
    lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> optim.Optimizer:
    no_decay_terms = ("bias", "norm", "gn", "gamma", "level_embed", "query_", "halo_gate")
    groups = [
        {"params": [], "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": [], "lr": backbone_lr, "weight_decay": 0.0},
        {"params": [], "lr": lr, "weight_decay": weight_decay},
        {"params": [], "lr": lr, "weight_decay": 0.0},
    ]
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        is_nd = p.ndim < 2 or any(tok in name.lower() for tok in no_decay_terms)
        idx = (0 if is_bb else 2) + (1 if is_nd else 0)
        groups[idx]["params"].append(p)
    return optim.AdamW([g for g in groups if g["params"]])


def make_lr_lambda(warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.01):
    def lr_fn(ep_zero_based: int) -> float:
        ep = ep_zero_based + 1
        if warmup_epochs > 0 and ep <= warmup_epochs:
            return float(ep) / float(max(1, warmup_epochs))
        prog = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    return lr_fn


def train_one_epoch(
    model: CompactMask2Former,
    criterion: SetCriterion,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    scaler: Optional[Any],
    use_amp: bool,
    grad_clip: float,
    grad_accum_steps: int,
    epoch: int,
    ema: Optional[ModelEMA] = None,
    print_freq: int = 50,
    max_steps: int = 0,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {}
    n_steps = 0
    total_loader = len(loader)
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    amp_dev = "cuda" if device.type == "cuda" else "cpu"

    for step, batch in enumerate(loader):
        images = batch["images"].to(device, non_blocking=True)
        semantics = batch["semantics"].to(device, non_blocking=True)
        targets = [
            {"labels": t["labels"].to(device), "masks": t["masks"].to(device)}
            for t in batch["targets"]
        ]

        with torch.amp.autocast(amp_dev, enabled=use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, targets, semantic_gt=semantics)
            loss_scaled = loss_dict["loss_total"] / grad_accum_steps

        if scaler is not None and use_amp:
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        is_update = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == total_loader)
        if is_update:
            if scaler is not None and use_amp:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        for k, v in loss_dict.items():
            totals[k] = totals.get(k, 0.0) + float(v.item())
        n_steps += 1

        if (step + 1) % print_freq == 0 or (step + 1) == total_loader:
            dt = time.time() - t0
            print(
                f"  [Ep {epoch:3d} | {step+1:4d}/{total_loader}] "
                f"tot={loss_dict['loss_total'].item():.4f} "
                f"(cls={loss_dict['loss_class'].item():.3f} msk={loss_dict['loss_mask'].item():.3f} "
                f"dice={loss_dict['loss_dice'].item():.3f} bnd={loss_dict['loss_boundary'].item():.3f} "
                f"enc={loss_dict['loss_enc'].item():.3f}) "
                f"| {dt:.1f}s",
                flush=True,
            )

        if max_steps > 0 and n_steps >= max_steps:
            break

    return {k: v / max(1, n_steps) for k, v in totals.items()}


@torch.no_grad()
def validate(
    model: CompactMask2Former,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.25,
    eval_instances: bool = True,
    criterion: Optional[SetCriterion] = None,
) -> Dict[str, Any]:
    model.eval()
    crit_was_train = False
    if criterion is not None:
        crit_was_train = criterion.training
        criterion.eval()

    sem_acc = SemanticAccumulator()
    preds_all: List[List[Dict[str, Any]]] = []
    gts_all: List[List[Dict[str, Any]]] = []
    val_losses: List[float] = []
    ds = loader.dataset if hasattr(loader.dataset, "records") else None

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        semantics = batch["semantics"].to(device, non_blocking=True)
        H, W = semantics.shape[-2:]

        outputs = model(images)
        if criterion is not None:
            targets_dev = [
                {"labels": t["labels"].to(device), "masks": t["masks"].to(device)}
                for t in batch["targets"]
            ]
            loss_dict = criterion(outputs, targets_dev, semantic_gt=semantics)
            val_losses.append(float(loss_dict["loss_total"].item()))

        final = outputs[-1]
        sem_probs = model.semantic_probs_from_outputs(final["pred_logits"], final["pred_masks"], (H, W))
        max_p, max_c = sem_probs.max(dim=1)
        pred_sem = max_c + 1
        pred_sem[max_p < score_thresh] = 0

        gt_np = semantics.cpu().numpy()
        pr_np = pred_sem.cpu().numpy()
        for b in range(images.shape[0]):
            sem_acc.update(pr_np[b], gt_np[b])

        if eval_instances:
            logits = final["pred_logits"].float()
            masks = final["pred_masks"].float()
            probs = torch.softmax(logits, dim=-1)
            fg_sc, fg_id = probs[:, :, 1:].max(dim=-1)
            fg_id = fg_id + 1
            masks_up = torch.nn.functional.interpolate(masks, size=(H, W), mode="bilinear", align_corners=False).sigmoid()

            rec_indices = batch.get("record_indices", [])
            for b in range(images.shape[0]):
                b_preds: List[Dict[str, Any]] = []
                # Keep floor 0.05 so COCO AP50 ranked curve sees full recall spectrum
                for q in range(logits.shape[1]):
                    sc = float(fg_sc[b, q].item())
                    if sc < 0.05:
                        continue
                    bm = (masks_up[b, q] >= 0.50).cpu().numpy().astype(bool)
                    area = int(bm.sum())
                    if area < 4:
                        continue
                    ys, xs = np.where(bm)
                    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                    b_preds.append({
                        "category_id": int(fg_id[b, q].item()),
                        "score": sc,
                        "bbox": [x1, y1, x2, y2],
                        "crop_mask": bm[y1:y2, x1:x2],
                        "area": area,
                    })
                preds_all.append(b_preds)

                # Prefer exact full-res GT instances when dataset provides instance maps
                b_gts: List[Dict[str, Any]] = []
                used_fullres = False
                if ds is not None and b < len(rec_indices):
                    rec = ds.records[int(rec_indices[b])]
                    inst_rel = rec.get("instance_map", "")
                    if inst_rel and rec.get("objects") is not None:
                        inst_path = ds.tiles_dir / inst_rel
                        if inst_path.is_file():
                            gt_inst = np.array(Image.open(inst_path), dtype=np.uint16)
                            if gt_inst.shape == (H, W):
                                b_gts = extract_fullres_gt_instances(gt_inst, rec["objects"])
                                used_fullres = True

                if not used_fullres:
                    tgt_labels = batch["targets"][b]["labels"].numpy()
                    tgt_masks_4 = batch["targets"][b]["masks"].numpy()
                    for gi in range(len(tgt_labels)):
                        gm = torch.nn.functional.interpolate(
                            torch.from_numpy(tgt_masks_4[gi : gi + 1]).unsqueeze(0).float(),
                            size=(H, W),
                            mode="nearest",
                        )[0, 0].numpy() > 0.5
                        area = int(gm.sum())
                        if area < 4:
                            continue
                        ys, xs = np.where(gm)
                        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                        b_gts.append({
                            "category_id": int(tgt_labels[gi]),
                            "bbox": [x1, y1, x2, y2],
                            "crop_mask": gm[y1:y2, x1:x2],
                            "area": area,
                        })
                gts_all.append(b_gts)

    if criterion is not None:
        criterion.train(crit_was_train)

    sem_res = sem_acc.compute()
    out: Dict[str, Any] = {
        "macro_f1": sem_res["macro_f1"],
        "mIoU": sem_res["mIoU"],
        "utility_C1": sem_res["utility_C1"],
        "macro_f1_all_seen": sem_res["macro_f1_all_seen"],
        "mIoU_all_seen": sem_res["mIoU_all_seen"],
        "utility_C1_all_seen": sem_res["utility_C1_all_seen"],
        "hallucinated_absent_pixels": sem_res["hallucinated_absent_pixels"],
        "supported_classes": sem_res["supported_classes"],
    }
    if val_losses:
        out["loss_total"] = round(float(np.mean(val_losses)), 5)
    if eval_instances and gts_all:
        inst_res = compute_dataset_instance_metrics(preds_all, gts_all, score_thresh=score_thresh)
        out.update({
            "f1_iou50": inst_res["f1_iou50"],
            "AP50": inst_res["AP50"],
            "mAP50_95": inst_res["mAP50_95"],
            "utility_C2": inst_res["utility_C2"],
            # Penalize absent-class hallucinations during model selection via utility_C1_all_seen
            "utility_joint": round(0.5 * (out["utility_C1_all_seen"] + inst_res["utility_C2"]), 4),
        })
    return out


def run_sanity_overfit(args: argparse.Namespace, device: torch.device, cfg: Dict[str, Any]) -> None:
    """Stage E1 Mandatory Bug Gate: overfit 4 static tiles for 75 epochs to prove matcher/loss/decoder health."""
    validate_source_only_tiles(args.tiles_dir, cfg=cfg, allow_unverified=args.allow_unverified_tiles)
    bs = min(4, args.batch_size)
    tr_cfg = cfg.get("training", {})
    m_cfg = cfg.get("model", {})
    num_points = int(tr_cfg.get("num_points", 12544))
    decoder_layers = int(m_cfg.get("decoder_layers", 6))
    dim_ffn = int(m_cfg.get("dim_feedforward", args.hidden_dim * 4))
    print(f"\n=== [Stage E1] Running 4-Tile Micro-Batch Overfit Verification (batch_size={bs}, 75 epochs) ===")
    ds = PCBTileDataset(
        Path(args.tiles_dir), split="train", max_instances=args.num_queries,
        augment=False, crop_size=args.crop_size, limit=4,
    )
    loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate_fn)
    model = CompactMask2Former(
        num_classes=NUM_CLASSES, num_queries=args.num_queries, hidden_dim=args.hidden_dim,
        num_layers=decoder_layers, dim_feedforward=dim_ffn, backbone_name=args.backbone,
        pixel_decoder_type=args.pixel_decoder, pretrained_backbone=args.pretrained,
        use_detail_stem=bool(m_cfg.get("use_detail_stem", True)),
        use_halo=not args.no_halo,
        use_two_stage=not args.no_two_stage,
    ).to(device)
    if args.pretrained and not args.allow_random_init and not getattr(model.backbone, "pretrained_loaded", False):
        raise RuntimeError(
            "Pretrained ConvNeXt-Pico weights failed to load from `timm`. "
            "Install/enable network access or pass `--no-pretrained` / `--allow-random-init` explicitly."
        )
    criterion = SetCriterion(
        cls_loss_mode=args.cls_loss, weight_boundary=args.boundary_weight,
        weight_enc=args.weight_enc,
        use_pointrend=not args.no_pointrend, num_points=num_points,
    ).to(device)
    optimizer = build_optimizer(model, lr=args.lr * 2.0, backbone_lr=args.lr * 0.5, weight_decay=0.0)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    first_loss, last_loss = None, None
    for ep in range(1, 76):
        losses = train_one_epoch(
            model, criterion, loader, optimizer, device, scaler, use_amp,
            grad_clip=1.0, grad_accum_steps=1, epoch=ep, print_freq=999,
        )
        if first_loss is None:
            first_loss = losses["loss_total"]
        last_loss = losses["loss_total"]
        if ep % 15 == 0 or ep == 1:
            val_m = validate(model, loader, device, score_thresh=0.25, eval_instances=(ep % 30 == 0 or ep == 75))
            print(f"  [Overfit Ep {ep:2d}] loss={last_loss:.4f} | val_m={val_m}")

    print(f"\nOverfit Result: initial_loss={first_loss:.4f} -> final_loss={last_loss:.4f}")
    assert last_loss < first_loss * 0.35, "Overfit gate FAILED: loss did not converge!"
    print("STAGE E1 SANITY OVERFIT GATE: PASS")


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(REPO_ROOT / "config.yml"))
    pre_args, _ = pre.parse_known_args()
    cfg = load_config(pre_args.config)
    m_cfg = cfg.get("model", {})
    d_cfg = cfg.get("data", {})
    t_cfg = cfg.get("training", {})
    p_cfg = cfg.get("project", {})

    p = argparse.ArgumentParser(description="Train PCB-Mask2Former-v2 (Ablations & Main Runs)")
    p.add_argument("--config", default=str(REPO_ROOT / "config.yml"), help="YAML configuration file")
    p.add_argument("--tiles-dir", default="data/prepared_tiles_v2")
    p.add_argument("--allow-unverified-tiles", action="store_true",
                   help="Skip manifest domain/leakage enforcement (synthetic unit tests only)")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--run", type=int, default=3, choices=[1, 2, 3],
                   help="1=Vanilla Mask2Former, 2=Static-Query Re-Engineered Bundle, 3=Full Winner (Two-Stage + loss_enc)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--backbone", default=str(m_cfg.get("backbone_name", "convnext_pico")), choices=["convnext_pico"])
    p.add_argument("--pixel-decoder", default=str(m_cfg.get("pixel_decoder_type", "bifpn_context")),
                   choices=["bifpn_context", "msdeform_pytorch", "msdeform_pytorch_3lvl"])
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--num-queries", type=int, default=int(m_cfg.get("num_queries", 200)))
    p.add_argument("--cls-loss", default=None, choices=["ce", "seesaw_fg", "logit_adj"])
    p.add_argument("--no-halo", action="store_true")
    p.add_argument("--no-two-stage", action="store_true")
    p.add_argument("--no-pointrend", action="store_true")
    p.add_argument("--boundary-weight", type=float, default=None)
    p.add_argument("--weight-enc", type=float, default=1.0)
    p.add_argument("--crop-size", type=int, default=int(d_cfg.get("tile_size", 1024)))
    p.add_argument("--epochs", type=int, default=int(t_cfg.get("epochs", 80)))
    p.add_argument("--warmup-epochs", type=int, default=int(t_cfg.get("warmup_epochs", 4)))
    p.add_argument("--freeze-stem-epochs", type=int, default=int(t_cfg.get("freeze_stem_epochs", 3)))
    p.add_argument("--batch-size", type=int, default=int(t_cfg.get("batch_size", 2)))
    p.add_argument("--effective-batch-size", type=int, default=int(t_cfg.get("effective_batch_size", 8)))
    p.add_argument("--lr", type=float, default=float(t_cfg.get("learning_rate", 1.5e-4)))
    p.add_argument("--backbone-lr", type=float, default=float(t_cfg.get("backbone_learning_rate", 3e-5)))
    p.add_argument("--weight-decay", type=float, default=float(t_cfg.get("weight_decay", 0.05)))
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=float(t_cfg.get("ema_decay", 0.999)))
    p.add_argument("--no-repeat-sampler", action="store_true")
    p.add_argument("--inst-val-freq", type=int, default=5)
    p.add_argument("--val-thresh", type=float, default=0.25)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", action="store_false", dest="amp")
    p.add_argument("--no-pretrained", action="store_false", dest="pretrained", default=True)
    p.add_argument("--allow-random-init", action="store_true", help="Allow training from scratch if timm pretrained weights fail to load")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--print-freq", type=int, default=100)
    p.add_argument("--seed", type=int, default=int(p_cfg.get("seed", 42)))
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", default=None)
    p.add_argument("--sanity-overfit", action="store_true")
    args = p.parse_args()

    cfg_hidden = int(m_cfg.get("hidden_dim", 192))
    cfg_cls = str(t_cfg.get("cls_loss", "seesaw_fg"))
    cfg_bnd = float(t_cfg.get("boundary_loss_weight", 1.0))
    cfg_pointrend = bool(t_cfg.get("use_pointrend", True))
    cfg_halo = bool(m_cfg.get("use_halo", True))
    cfg_two_stage = bool(m_cfg.get("use_two_stage", True))
    num_points = int(t_cfg.get("num_points", 12544))
    repeat_thresh = float(t_cfg.get("repeat_thresh", 0.015))
    max_repeat = float(t_cfg.get("max_repeat", 3.0))
    decoder_layers = int(m_cfg.get("decoder_layers", 6))

    # Apply structured ablation presets unless explicitly overridden on CLI
    if args.run == 1:
        args.hidden_dim = args.hidden_dim or cfg_hidden
        args.cls_loss = args.cls_loss or "ce"
        args.no_two_stage = True
        args.no_halo = True
        args.no_pointrend = True
        args.boundary_weight = 0.0 if args.boundary_weight is None else args.boundary_weight
        run_name = args.run_name or "run1_vanilla"
    elif args.run == 2:
        args.hidden_dim = args.hidden_dim or cfg_hidden
        args.cls_loss = args.cls_loss or cfg_cls
        args.no_two_stage = True  # Disables Two-Stage query selection & loss_enc together
        if not cfg_pointrend:
            args.no_pointrend = True
        if not cfg_halo:
            args.no_halo = True
        args.boundary_weight = cfg_bnd if args.boundary_weight is None else args.boundary_weight
        run_name = args.run_name or "run2_ablate_static_query"
    else:
        args.hidden_dim = args.hidden_dim or cfg_hidden
        args.cls_loss = args.cls_loss or cfg_cls
        if not cfg_two_stage:
            args.no_two_stage = True
        if not cfg_halo:
            args.no_halo = True
        if not cfg_pointrend:
            args.no_pointrend = True
        args.boundary_weight = cfg_bnd if args.boundary_weight is None else args.boundary_weight
        run_name = args.run_name or "run3_full"

    set_seed(args.seed)
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)

    if args.sanity_overfit:
        run_sanity_overfit(args, device, cfg)
        return

    validate_source_only_tiles(args.tiles_dir, cfg=cfg, allow_unverified=args.allow_unverified_tiles)

    tiles_dir = Path(args.tiles_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grad_accum = max(1, args.effective_batch_size // args.batch_size)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_ds = PCBTileDataset(
        tiles_dir, split="train", max_instances=args.num_queries,
        augment=True, crop_size=args.crop_size,
    )
    val_ds = PCBTileDataset(
        tiles_dir, split="val", max_instances=0,
        augment=False, crop_size=int(d_cfg.get("tile_size", 1024)),
    )

    if args.no_repeat_sampler:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, collate_fn=collate_fn, pin_memory=True,
        )
    else:
        sampler = build_repeat_factor_sampler(
            train_ds.records, repeat_thresh=repeat_thresh, max_repeat=max_repeat
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.workers, collate_fn=collate_fn, pin_memory=True,
        )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn, pin_memory=True,
    )

    will_resume = bool(args.resume and (args.resume == "auto" or Path(args.resume).is_file()))
    load_pretrained_now = args.pretrained and not will_resume
    dim_ffn = int(m_cfg.get("dim_feedforward", args.hidden_dim * 4))
    model = CompactMask2Former(
        num_classes=NUM_CLASSES, num_queries=args.num_queries, hidden_dim=args.hidden_dim,
        num_layers=decoder_layers, dim_feedforward=dim_ffn, backbone_name=args.backbone,
        pixel_decoder_type=args.pixel_decoder, pretrained_backbone=load_pretrained_now,
        use_detail_stem=bool(m_cfg.get("use_detail_stem", True)),
        use_halo=not args.no_halo,
        use_two_stage=not args.no_two_stage,
    ).to(device)
    if load_pretrained_now and not args.allow_random_init and not getattr(model.backbone, "pretrained_loaded", False):
        raise RuntimeError(
            "Pretrained ConvNeXt-Pico weights failed to load from `timm`. "
            "Install `timm` / enable weight download or pass `--no-pretrained` / `--allow-random-init`."
        )

    fg_priors = compute_fg_priors(train_ds.records)
    criterion = SetCriterion(
        cls_loss_mode=args.cls_loss, weight_boundary=args.boundary_weight,
        weight_enc=args.weight_enc,
        use_pointrend=not args.no_pointrend, num_points=num_points, fg_priors=fg_priors,
    ).to(device)

    optimizer = build_optimizer(model, lr=args.lr, backbone_lr=args.backbone_lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(args.warmup_epochs, args.epochs))
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    p_inf = model.count_parameters()["params_inference"]
    e_i = compute_efficiency_multiplier(p_inf)
    print(f"\n=== Training {run_name.upper()} on {device} ===")
    print(f"Config: {model.get_config()}")
    print(f"ClsLoss={args.cls_loss} | PointRend={not args.no_pointrend} | BndWt={args.boundary_weight}")
    print(f"Params: {p_inf:,} | E_i={e_i:.4f}x | EffBatch={args.batch_size * grad_accum}")

    best_utility = -1.0
    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_ckpt = out_dir / f"best_{run_name}.ckpt"
    latest_ckpt = out_dir / f"latest_{run_name}.ckpt"
    hist_path = out_dir / f"{run_name}_history.json"

    if args.resume == "auto":
        args.resume = str(latest_ckpt) if latest_ckpt.is_file() else (str(best_ckpt) if best_ckpt.is_file() else None)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if ema is not None and "ema_state_dict" in ck:
            ema.ema.load_state_dict(ck["ema_state_dict"])
        if "optimizer_state" in ck:
            optimizer.load_state_dict(ck["optimizer_state"])
        if "scheduler_state" in ck:
            scheduler.load_state_dict(ck["scheduler_state"])
        if "criterion_state" in ck:
            criterion.load_state_dict(ck["criterion_state"], strict=False)
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_utility = float(ck.get("best_utility", -1.0))
        history = [h for h in ck.get("history", []) if h.get("epoch", 0) < start_epoch]
        print(f"Resumed {run_name} at epoch {start_epoch} (best_utility={best_utility:.4f}).")

    for epoch in range(start_epoch, args.epochs + 1):
        if hasattr(model.backbone, "freeze_early_stages"):
            model.backbone.freeze_early_stages(freeze=(epoch <= args.freeze_stem_epochs))

        t0 = time.time()
        tr_losses = train_one_epoch(
            model, criterion, train_loader, optimizer, device, scaler, use_amp,
            grad_clip=args.grad_clip, grad_accum_steps=grad_accum, epoch=epoch,
            ema=ema, print_freq=args.print_freq,
        )
        scheduler.step()

        eval_model = ema.ema if ema is not None else model
        do_inst = (epoch % args.inst_val_freq == 0) or (epoch == args.epochs) or (epoch == 1)
        val_metrics = validate(
            eval_model, val_loader, device,
            score_thresh=args.val_thresh, eval_instances=do_inst, criterion=criterion,
        )
        elapsed = time.time() - t0

        score_u = val_metrics.get("utility_joint")
        is_better = score_u is not None and float(score_u) > best_utility
        if is_better:
            best_utility = float(score_u)
        log_row = {
            "epoch": epoch,
            "lr": round(optimizer.param_groups[2]["lr"], 8),
            **{f"train_{k}": round(v, 5) for k, v in tr_losses.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(log_row)
        hist_path.write_text(json.dumps(history, indent=2))

        ckpt_payload = {
            "epoch": epoch,
            "run_id": args.run,
            "run_name": run_name,
            "model_config": model.get_config(),
            "params_inference": p_inf,
            "efficiency_E_i": e_i,
            "state_dict": eval_model.state_dict(),
            "raw_state_dict": model.state_dict(),
            "ema_state_dict": ema.ema.state_dict() if ema is not None else None,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "criterion_state": criterion.state_dict(),
            "val_metrics": val_metrics,
            "best_utility": best_utility,
            "history": history,
            "metadata": {
                "threshold": args.val_thresh,
                "instance_threshold": args.val_thresh,
                "seed": args.seed,
                "cls_loss": args.cls_loss,
                "use_pointrend": not args.no_pointrend,
                "boundary_weight": args.boundary_weight,
                "pretrained_loaded": getattr(model.backbone, "pretrained_loaded", False),
                "pretrained_variant": getattr(model.backbone, "pretrained_variant", None),
                "pretrained_tensors_matched": getattr(model.backbone, "pretrained_tensors_matched", "0/0"),
            },
        }
        torch.save(ckpt_payload, latest_ckpt)
        if is_better:
            torch.save(ckpt_payload, best_ckpt)

        inst_str = (
            f" | F1_inst={val_metrics['f1_iou50']:.4f} AP50={val_metrics['AP50']:.4f} Joint={val_metrics['utility_joint']:.4f}"
            if do_inst and "f1_iou50" in val_metrics else ""
        )
        print(
            f"[Epoch {epoch:3d}/{args.epochs}] loss={tr_losses['loss_total']:.4f} | "
            f"F1_sem={val_metrics['macro_f1']:.4f} mIoU={val_metrics['mIoU']:.4f} C1={val_metrics['utility_C1']:.4f}"
            f"{inst_str} | {elapsed:.0f}s"
        )

    best_data = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    stats_out = {
        "run_id": args.run,
        "run_name": run_name,
        "model_config": model.get_config(),
        "params_inference": p_inf,
        "efficiency_E_i": e_i,
        "best_epoch": best_data["epoch"],
        "best_utility": best_utility,
        "val_metrics": best_data["val_metrics"],
        "checkpoint": str(best_ckpt),
        "history": str(hist_path),
    }
    (out_dir / f"{run_name}_stats.json").write_text(json.dumps(stats_out, indent=2))
    print(f"\nTraining Finished ({run_name}) -> Best Utility {best_utility:.4f} @ Ep {best_data['epoch']}")


if __name__ == "__main__":
    main()
