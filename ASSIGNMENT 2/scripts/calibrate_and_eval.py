"""Source-Validation Threshold Sweep & Full Q1/Q2 Evaluation Script.

Sweeps tau in [0.05..1.00] strictly on source validation split, computes real measured
semantic (C1, F1, mIoU) & instance (C2, F1@0.5, AP50, mAP50:95) metrics + per-class curves,
writes `semantic_stats.json` / `instance_stats.json`, and bakes calibrated thresholds into
`checkpoints/best_semantic.ckpt` and `checkpoints/best_instance.ckpt`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, source_tiles_fingerprint, validate_source_only_tiles
from src.constants import CLASSES, NUM_CLASSES, compute_efficiency_multiplier
from src.evaluation.diagnostic_metrics import (
    SemanticAccumulator,
    calibrate_shrinkage_thresholds,
    compute_dataset_instance_metrics,
    extract_fullres_gt_instances,
    extract_model_instance_preds,
    pack_crop_mask,
)
from src.models.criterion import SetCriterion
from src.models.mask2former import build_student_model
from src.semantic.dataset import PCBTileDataset, collate_fn


def _atomic_write_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(contents)
    os.replace(tmp_path, path)


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _eval_sem_per_class_vector(
    sem_accs: Dict[float, SemanticAccumulator],
    taus: List[float],
    cls_thresholds: Dict[str, float],
    default_tau: float,
) -> Dict[str, Any]:
    """Evaluate exact confusion counts for per-class thresholds aligned to `taus`."""
    per_class: Dict[str, Dict[str, Any]] = {}
    p_sup, r_sup, f1_sup, iou_sup = [], [], [], []
    f1_seen, iou_seen = [], []
    halluc_px = 0
    for cid, cname in enumerate(CLASSES, 1):
        t_raw = float(cls_thresholds.get(str(cid), default_tau))
        t_g = min(taus, key=lambda x: abs(x - t_raw))
        conf = sem_accs[t_g].conf
        tp = int(conf[cid, cid])
        fp = int(conf[:, cid].sum() - tp)
        fn = int(conf[cid, :].sum() - tp)
        gt_pix = tp + fn
        pred_pix = tp + fp
        p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
        if gt_pix > 0:
            p_sup.append(p)
            r_sup.append(r)
            f1_sup.append(f1)
            iou_sup.append(iou)
        elif fp > 0:
            halluc_px += fp
        if gt_pix > 0 or pred_pix > 0:
            f1_seen.append(f1)
            iou_seen.append(iou)
        per_class[cname] = {
            "category_id": cid,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "gt_pixels": gt_pix,
            "pred_pixels": pred_pix,
        }
    mp = float(np.mean(p_sup)) if p_sup else 0.0
    mr = float(np.mean(r_sup)) if r_sup else 0.0
    mf1 = float(np.mean(f1_sup)) if f1_sup else 0.0
    miou = float(np.mean(iou_sup)) if iou_sup else 0.0
    mf1_seen = float(np.mean(f1_seen)) if f1_seen else 0.0
    miou_seen = float(np.mean(iou_seen)) if iou_seen else 0.0
    return {
        "macro_precision": round(mp, 4),
        "macro_recall": round(mr, 4),
        "macro_f1": round(mf1, 4),
        "mIoU": round(miou, 4),
        "utility_C1": round(0.75 * mf1 + 0.25 * miou, 4),
        "macro_f1_all_seen": round(mf1_seen, 4),
        "mIoU_all_seen": round(miou_seen, 4),
        "utility_C1_all_seen": round(0.75 * mf1_seen + 0.25 * miou_seen, 4),
        "hallucinated_absent_pixels": halluc_px,
        "supported_classes": len(f1_sup),
        "per_class": per_class,
    }


def main() -> None:
    cfg = load_config() if (REPO_ROOT / "config.yml").is_file() else {}
    tr_cfg = cfg.get("training", {})
    inf_cfg = cfg.get("inference", {})

    p = argparse.ArgumentParser(description="Calibrate thresholds on source val & export stats JSON")
    p.add_argument("--config", default=str(REPO_ROOT / "config.yml"))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tiles-dir", default="data/prepared_tiles_v2")
    p.add_argument("--out-sem-ckpt", default="checkpoints/best_semantic.ckpt")
    p.add_argument("--out-inst-ckpt", default="checkpoints/best_instance.ckpt")
    p.add_argument("--stats-dir", default=".")
    p.add_argument("--out-run-stats", default=None, help="Optional single-run summary JSON path")
    p.add_argument("--stats-only", action="store_true", help="Evaluate & write run summary without overwriting winner checkpoints/stats")
    p.add_argument("--allow-unverified-tiles", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=int(tr_cfg.get("batch_size", 2)))
    args = p.parse_args()

    if Path(args.config).is_file():
        cfg = load_config(args.config)
        tr_cfg = cfg.get("training", {})
        inf_cfg = cfg.get("inference", {})
    validate_source_only_tiles(args.tiles_dir, cfg=cfg, allow_unverified=args.allow_unverified_tiles)
    tiles_fingerprint = (
        source_tiles_fingerprint(args.tiles_dir)
        if (Path(args.tiles_dir) / "manifest.json").is_file()
        else None
    )

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not args.allow_unverified_tiles and ckpt.get("source_tiles_fingerprint") != tiles_fingerprint:
        raise RuntimeError(
            "Checkpoint source-tile fingerprint does not match the supplied tiles. "
            "Use the exact prepared_tiles_v2 records used for training."
        )
    model = build_student_model(ckpt["model_config"], pretrained_backbone=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    meta_ck = ckpt.get("metadata", {})
    num_points = int(tr_cfg.get("num_points", 12544))
    mask_thresh = float(inf_cfg.get("mask_threshold", 0.50))
    crop_size = int(cfg.get("data", {}).get("tile_size", 1024))
    criterion = SetCriterion(
        cls_loss_mode=str(meta_ck.get("cls_loss", tr_cfg.get("cls_loss", "seesaw_fg"))),
        weight_boundary=float(meta_ck.get("boundary_weight", tr_cfg.get("boundary_loss_weight", 1.0))),
        use_pointrend=bool(meta_ck.get("use_pointrend", tr_cfg.get("use_pointrend", True))),
        num_points=num_points,
    ).to(device).eval()
    if "criterion_state" in ckpt:
        criterion.load_state_dict(ckpt["criterion_state"], strict=False)

    val_ds = PCBTileDataset(
        Path(args.tiles_dir), split="val", max_instances=0, augment=False, crop_size=crop_size
    )
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    t_min = float(tr_cfg.get("threshold_sweep_min", 0.05))
    t_max = float(tr_cfg.get("threshold_sweep_max", 1.00))
    t_step = float(tr_cfg.get("threshold_sweep_step", 0.05))
    n_steps = max(1, int(round((t_max - t_min) / t_step)) + 1)
    taus = [round(t_min + i * t_step, 2) for i in range(n_steps) if round(t_min + i * t_step, 2) <= t_max + 1e-6]
    sem_accs = {t: SemanticAccumulator() for t in taus}
    preds_all: List[List[Dict[str, Any]]] = []
    gts_all: List[List[Dict[str, Any]]] = []
    val_losses: List[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    forward_sec = 0.0
    n_tiles = 0
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            semantics = batch["semantics"].to(device, non_blocking=True)
            targets_dev = [
                {"labels": t["labels"].to(device, non_blocking=True), "masks": t["masks"].to(device, non_blocking=True)}
                for t in batch["targets"]
            ]
            H, W = semantics.shape[-2:]
            with torch.amp.autocast(amp_dev, enabled=use_amp):
                if use_amp:
                    torch.cuda.synchronize(device)
                t_inf0 = time.perf_counter()
                outputs = model(images)
                out = outputs[-1]
                sem_probs = model.semantic_probs_from_outputs(out["pred_logits"], out["pred_masks"], (H, W))
                if use_amp:
                    torch.cuda.synchronize(device)
                forward_sec += time.perf_counter() - t_inf0
                n_tiles += int(images.shape[0])
                loss_dict = criterion(outputs, targets_dev, semantic_gt=semantics)
                val_losses.append(float(loss_dict["loss_total"].item()))

                max_p, max_c = sem_probs.max(dim=1)
            gt_np = semantics.cpu().numpy()
            mp_np = max_p.cpu().numpy()
            mc_np = max_c.to(torch.uint8).cpu().numpy()

            for t in taus:
                pr = mc_np + 1
                pr[mp_np < t] = 0
                for b in range(images.shape[0]):
                    sem_accs[t].update(pr[b], gt_np[b])

            logits = out["pred_logits"].float()
            masks = out["pred_masks"].float()
            rec_indices = batch.get("record_indices", [])
            for b in range(images.shape[0]):
                preds_all.append(
                    extract_model_instance_preds(
                        logits[b], masks[b], (H, W),
                        score_floor=0.05, mask_thresh=mask_thresh, max_keep=200, compress_masks=True,
                    )
                )

                rec = val_ds.records[int(rec_indices[b])]
                inst_rel = rec.get("instance_map", "")
                inst_path = (val_ds.tiles_dir / inst_rel) if inst_rel else None
                if inst_path is not None and inst_path.is_file() and rec.get("objects") is not None:
                    gt_inst = np.array(Image.open(inst_path), dtype=np.uint16)
                    b_gts = extract_fullres_gt_instances(gt_inst, rec["objects"], compress_masks=True)
                else:
                    tl = batch["targets"][b]["labels"].numpy()
                    tm4 = batch["targets"][b]["masks"].numpy()
                    b_gts = []
                    for gi in range(len(tl)):
                        gm = torch.nn.functional.interpolate(
                            torch.from_numpy(tm4[gi : gi + 1]).unsqueeze(0).float(), size=(H, W), mode="nearest"
                        )[0, 0].numpy() > 0.5
                        area = int(gm.sum())
                        if area < 4:
                            continue
                        ys, xs = np.where(gm)
                        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                        b_gts.append({
                            "category_id": int(tl[gi]), "bbox": [x1, y1, x2, y2],
                            "crop_mask_z": pack_crop_mask(gm[y1:y2, x1:x2]), "area": area,
                        })
                gts_all.append(b_gts)

    runtime = round(time.time() - t0, 2)
    inference_ms_per_tile = round(1000.0 * forward_sec / max(1, n_tiles), 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 1) if device.type == "cuda" else 0.0
    val_loss_mean = round(float(np.mean(val_losses)), 5) if val_losses else None

    sem_sweep = []
    sem_cls_best: Dict[int, tuple] = {}
    for t in taus:
        res = sem_accs[t].compute()
        sem_sweep.append({
            "threshold": t,
            "macro_precision": res["macro_precision"],
            "macro_recall": res["macro_recall"],
            "macro_f1": res["macro_f1"],
            "mIoU": res["mIoU"],
            "utility_C1": res["utility_C1"],
            "macro_f1_all_seen": res["macro_f1_all_seen"],
            "utility_C1_all_seen": res["utility_C1_all_seen"],
            "hallucinated_absent_pixels": res["hallucinated_absent_pixels"],
            "per_class_prf": {
                c: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1"]}
                for c, v in res["per_class"].items()
                if v["gt_pixels"] > 0
            },
        })
        for cid, cname in enumerate(CLASSES, 1):
            cinfo = res["per_class"][cname]
            if cinfo["gt_pixels"] > 0:
                prev = sem_cls_best.get(cid, (0, t, -1.0))
                if cinfo["f1"] > prev[2]:
                    sem_cls_best[cid] = (cinfo["gt_pixels"] // 100, t, cinfo["f1"])

    # Optimize thresholds by utility_C1_all_seen so absent-class hallucinations cannot inflate selection
    best_sem_row = max(sem_sweep, key=lambda r: r["utility_C1_all_seen"])
    tau_sem = best_sem_row["threshold"]
    sem_scalar = sem_accs[tau_sem].compute()
    raw_sem_taus = calibrate_shrinkage_thresholds(sem_cls_best, tau_sem, prior_strength=50.0)
    snapped_sem_taus = {k: round(min(taus, key=lambda x: abs(x - float(v))), 2) for k, v in raw_sem_taus.items()}
    sem_cal = _eval_sem_per_class_vector(sem_accs, taus, snapped_sem_taus, tau_sem)
    if sem_cal["utility_C1_all_seen"] >= sem_scalar["utility_C1_all_seen"]:
        sem_class_thresholds: Dict[str, float] | None = snapped_sem_taus
        sem_full = sem_cal
    else:
        sem_class_thresholds = None
        sem_full = sem_scalar

    inst_sweep = []
    inst_cls_best: Dict[int, tuple] = {}
    for t in taus:
        ir = compute_dataset_instance_metrics(preds_all, gts_all, score_thresh=t)
        inst_sweep.append({
            "threshold": t,
            "precision": ir["precision"],
            "recall": ir["recall"],
            "f1_iou50": ir["f1_iou50"],
            "AP50": ir["AP50"],
            "mAP50_95": ir["mAP50_95"],
            "utility_C2": ir["utility_C2"],
            "matched_mean_iou": ir["matched_mean_iou"],
            "matched_mean_dice": ir["matched_mean_dice"],
            "per_class_prf": {
                c: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1"]}
                for c, v in ir["per_class_f1"].items()
                if (v["tp"] + v["fn"]) > 0
            },
        })
        for cid, cname in enumerate(CLASSES, 1):
            cinfo = ir["per_class_f1"].get(cname)
            if not cinfo:
                continue
            sup = int(cinfo["tp"] + cinfo["fn"])
            if sup > 0:
                prev = inst_cls_best.get(cid, (0, t, -1.0))
                if cinfo["f1"] > prev[2]:
                    inst_cls_best[cid] = (sup, t, cinfo["f1"])

    best_inst_row = max(inst_sweep, key=lambda r: r["utility_C2"])
    tau_inst = best_inst_row["threshold"]
    inst_scalar = compute_dataset_instance_metrics(preds_all, gts_all, score_thresh=tau_inst)
    raw_inst_taus = calibrate_shrinkage_thresholds(inst_cls_best, tau_inst, prior_strength=15.0)
    inst_cal = compute_dataset_instance_metrics(preds_all, gts_all, score_thresh=tau_inst, class_thresholds=raw_inst_taus)
    if inst_cal["utility_C2"] >= inst_scalar["utility_C2"]:
        inst_class_thresholds: Dict[str, float] | None = raw_inst_taus
        inst_full = inst_cal
    else:
        inst_class_thresholds = None
        inst_full = inst_scalar

    p_counts = model.count_parameters()
    p_tot = p_counts["params_total"]
    p_inf = p_counts["params_inference"]
    p_trn = p_counts["params_trainable"]
    e_i = compute_efficiency_multiplier(p_inf)

    if args.out_run_stats:
        run_summary = {
            "run_id": ckpt.get("run_id", 3),
            "run_name": ckpt.get("run_name", "run3_full"),
            "calibrated": True,
            "source_tiles_fingerprint": tiles_fingerprint,
            "code_revision": ckpt.get("code_revision"),
            "instance_validation_provenance": (
                "Graph-F provisional connected-component/watershed instances plus Graph-W accepted SAM estimated masks; "
                "source validation scores measure agreement with these prepared labels, not human-verified instance polygons."
            ),
            "model_config": model.get_config(),
            "params_total": p_tot,
            "params_inference": p_inf,
            "params_trainable": p_trn,
            "runtime_sec": runtime,
            "inference_ms_per_tile": inference_ms_per_tile,
            "peak_vram_mb": peak_vram_mb,
            "efficiency_E_i": round(e_i, 4),
            "best_epoch": ckpt.get("epoch", 0),
            "checkpoint": str(args.checkpoint),
            "val_loss": val_loss_mean,
            "val_metrics": {
                "macro_precision": sem_full.get("macro_precision"),
                "macro_recall": sem_full.get("macro_recall"),
                "macro_f1": sem_full["macro_f1"],
                "mIoU": sem_full["mIoU"],
                "utility_C1": sem_full["utility_C1"],
                "macro_f1_all_seen": sem_full["macro_f1_all_seen"],
                "utility_C1_all_seen": sem_full["utility_C1_all_seen"],
                "hallucinated_absent_pixels": sem_full["hallucinated_absent_pixels"],
                "precision": inst_full["precision"],
                "recall": inst_full["recall"],
                "f1_iou50": inst_full["f1_iou50"],
                "AP50": inst_full["AP50"],
                "mAP50_95": inst_full["mAP50_95"],
                "utility_C2": inst_full["utility_C2"],
                "matched_mean_iou": inst_full["matched_mean_iou"],
                "matched_mean_dice": inst_full["matched_mean_dice"],
                "utility_joint": round(0.5 * (sem_full["utility_C1_all_seen"] + inst_full["utility_C2"]), 4),
            },
            "semantic_threshold": tau_sem,
            "instance_threshold": tau_inst,
            "history": ckpt.get("history", []),
        }
        _atomic_write_text(Path(args.out_run_stats), json.dumps(run_summary, indent=2))

    if args.stats_only:
        print(f"[Stats-Only] Semantic C1={sem_full['utility_C1']:.4f} @ {tau_sem} | Instance C2={inst_full['utility_C2']:.4f} @ {tau_inst}")
        return

    # Export clean inference-only checkpoints (strips optimizer tensors, embeds calibrated thresholds!)
    for target_path, _task_tau in ((args.out_sem_ckpt, tau_sem), (args.out_inst_ckpt, tau_inst)):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": ckpt.get("epoch", 0),
            "run_id": ckpt.get("run_id", 3),
            "run_name": ckpt.get("run_name", "run3_full"),
            "model_config": model.get_config(),
            "params_total": p_tot,
            "params_inference": p_inf,
            "params_trainable": p_trn,
            "efficiency_E_i": e_i,
            "state_dict": model.state_dict(),
            "source_tiles_fingerprint": tiles_fingerprint,
            "code_revision": ckpt.get("code_revision"),
            "training_protocol": ckpt.get("training_protocol"),
            "val_metrics": sem_full if target_path == args.out_sem_ckpt else inst_full,
            "metadata": {
                "threshold": tau_sem,
                "class_thresholds": sem_class_thresholds,
                "instance_threshold": tau_inst,
                "instance_class_thresholds": inst_class_thresholds,
                "seed": ckpt.get("metadata", {}).get("seed", 42),
            },
        }
        _atomic_torch_save(payload, Path(target_path))

    # Write real measured semantic_stats.json & instance_stats.json
    sem_per_class_rows = [{"class_code": k, **v} for k, v in sem_full["per_class"].items()]
    sem_stats = {
        "run_id": ckpt.get("run_name", "run3_full"),
        "run_name": ckpt.get("run_name", "run3_full"),
        "source_tiles_fingerprint": tiles_fingerprint,
        "code_revision": ckpt.get("code_revision"),
        "task": "semantic",
        "seed": ckpt.get("metadata", {}).get("seed", 42),
        "train_loss": ckpt.get("history", [{}])[-1].get("train_loss_total") if ckpt.get("history") else None,
        "val_loss": val_loss_mean,
        "val_metrics": {
            "macro_precision": sem_full.get("macro_precision"),
            "macro_recall": sem_full.get("macro_recall"),
            "macro_f1": sem_full["macro_f1"],
            "mIoU": sem_full["mIoU"],
            "utility_C1": sem_full["utility_C1"],
            "macro_f1_all_seen": sem_full["macro_f1_all_seen"],
            "mIoU_all_seen": sem_full["mIoU_all_seen"],
            "utility_C1_all_seen": sem_full["utility_C1_all_seen"],
            "hallucinated_absent_pixels": sem_full["hallucinated_absent_pixels"],
            "threshold_sweep": sem_sweep,
            "per_class": sem_per_class_rows,
        },
        "params_total": p_tot,
        "params_inference": p_inf,
        "params_trainable": p_trn,
        "runtime": runtime,
        "inference_ms_per_tile": inference_ms_per_tile,
        "peak_vram_mb": peak_vram_mb,
        "data_source": "official Graph-F + Graph-W source domain, physical-board stratified val",
        "threshold": tau_sem,
        "class_thresholds": sem_class_thresholds,
        "checkpoint": args.out_sem_ckpt,
        "efficiency_multiplier_E_i": round(e_i, 4),
        "data_volume_decay_A_i": 1.0,
        "utility_U1": round(sem_full["utility_C1"] * e_i, 4),
        "teacher_version": None,
        "pseudo_metrics": None,
    }
    stats_dir = Path(args.stats_dir)
    stats_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(stats_dir / "semantic_stats.json", json.dumps(sem_stats, indent=2))

    inst_per_class_rows = [
        {"class_code": c, "ap50": inst_full["per_class_ap50"].get(c, 0.0), **inst_full["per_class_f1"].get(c, {})}
        for c in CLASSES if c in inst_full["per_class_f1"] or c in inst_full["per_class_ap50"]
    ]
    inst_stats = {
        "run_id": ckpt.get("run_name", "run3_full"),
        "run_name": ckpt.get("run_name", "run3_full"),
        "source_tiles_fingerprint": tiles_fingerprint,
        "code_revision": ckpt.get("code_revision"),
        "instance_validation_provenance": (
            "Graph-F provisional connected-component/watershed instances plus Graph-W accepted SAM estimated masks; "
            "source validation scores measure agreement with these prepared labels, not human-verified instance polygons."
        ),
        "task": "instance",
        "seed": ckpt.get("metadata", {}).get("seed", 42),
        "train_loss": ckpt.get("history", [{}])[-1].get("train_loss_total") if ckpt.get("history") else None,
        "val_loss": val_loss_mean,
        "val_metrics": {
            "precision": inst_full["precision"],
            "recall": inst_full["recall"],
            "f1_iou50": inst_full["f1_iou50"],
            "AP50": inst_full["AP50"],
            "mAP50_95": inst_full["mAP50_95"],
            "utility_C2": inst_full["utility_C2"],
            "matched_mean_iou": inst_full["matched_mean_iou"],
            "matched_mean_dice": inst_full["matched_mean_dice"],
            "threshold_sweep": inst_sweep,
            "per_class": inst_per_class_rows,
        },
        "params_total": p_tot,
        "params_inference": p_inf,
        "params_trainable": p_trn,
        "runtime": runtime,
        "inference_ms_per_tile": inference_ms_per_tile,
        "peak_vram_mb": peak_vram_mb,
        "data_source": "official Graph-F + Graph-W source domain, physical-board stratified val",
        "threshold": tau_inst,
        "instance_class_thresholds": inst_class_thresholds,
        "checkpoint": args.out_inst_ckpt,
        "efficiency_multiplier_E_i": round(e_i, 4),
        "data_volume_decay_A_i": 1.0,
        "utility_U2": round(inst_full["utility_C2"] * e_i, 4),
        "teacher_version": None,
        "pseudo_metrics": None,
    }
    _atomic_write_text(stats_dir / "instance_stats.json", json.dumps(inst_stats, indent=2))

    print(f"Calibrated Semantic @ tau={tau_sem} -> F1={sem_full['macro_f1']:.4f}, mIoU={sem_full['mIoU']:.4f}, C1={sem_full['utility_C1']:.4f}")
    print(f"Calibrated Instance @ tau={tau_inst} -> F1={inst_full['f1_iou50']:.4f}, AP50={inst_full['AP50']:.4f}, C2={inst_full['utility_C2']:.4f}")


if __name__ == "__main__":
    main()
