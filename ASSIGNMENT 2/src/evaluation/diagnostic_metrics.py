"""Exact Rubric Q1 Semantic & Q2 Instance Evaluators + Threshold Calibration.

Conforms strictly to `DL_CSF425_Assignment-II.pdf` Section 6:
- Semantic: Per-class P/R/F1/IoU excluding IGNORE_ID=255; background (0) contributes
  to false positives; C1 = 0.75 * macro_F1 + 0.25 * mIoU.
- Instance: Class-aware maximum-IoU one-to-one Hungarian matching at IoU >= 0.50 for F1_inst,
  plus true dataset-wide ranked Precision-Recall integral AP50 & mAP50:95;
  C2 = 0.75 * F1_inst + 0.25 * AP50.
- Shrinkage-smoothed per-class threshold calibration (source validation ONLY).
"""
from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.constants import CLASSES, IGNORE_ID, NUM_CLASSES


def pack_crop_mask(mask: np.ndarray) -> bytes:
    """Losslessly bit-pack & zlib-compress a cropped bool mask (~100x smaller RAM)."""
    m_bool = np.ascontiguousarray(mask, dtype=bool)
    return zlib.compress(np.packbits(m_bool.ravel()).tobytes(), level=1)


def unpack_crop_mask(zbytes: bytes, h: int, w: int) -> np.ndarray:
    """Decode compressed packed bits back into a (h, w) bool mask."""
    raw = np.frombuffer(zlib.decompress(zbytes), dtype=np.uint8)
    bits = np.unpackbits(raw, count=h * w)
    return bits.reshape(h, w).astype(bool)


def _get_crop_mask(inst: Dict[str, Any]) -> Optional[np.ndarray]:
    cm = inst.get("crop_mask")
    if cm is not None:
        return cm
    cz = inst.get("crop_mask_z")
    if cz is not None:
        x1, y1, x2, y2 = inst["bbox"]
        return unpack_crop_mask(cz, y2 - y1, x2 - x1)
    return None


@torch.no_grad()
def extract_model_instance_preds(
    logits_b: torch.Tensor,
    masks_b: torch.Tensor,
    out_hw: Tuple[int, int],
    score_floor: float = 0.05,
    mask_thresh: float = 0.50,
    max_keep: int = 150,
    compress_masks: bool = True,
) -> List[Dict[str, Any]]:
    """Extract low-RAM instance predictions from one image by filtering queries before upsampling."""
    H, W = out_hw
    probs = torch.softmax(logits_b.float(), dim=-1)
    fg_sc, fg_id = probs[:, 1:].max(dim=-1)
    fg_id = fg_id + 1

    keep_q = torch.nonzero(fg_sc >= score_floor, as_tuple=False).squeeze(1)
    if keep_q.numel() == 0:
        return []
    if max_keep > 0 and keep_q.numel() > max_keep:
        top_idx = torch.topk(fg_sc[keep_q], k=max_keep, sorted=False).indices
        keep_q = keep_q[top_idx]

    m_sel = masks_b[keep_q].float().unsqueeze(0)
    m_up = torch.nn.functional.interpolate(m_sel, size=(H, W), mode="bilinear", align_corners=False)[0].sigmoid()
    bin_up = m_up >= mask_thresh
    areas = bin_up.flatten(1).sum(dim=1)
    valid_idx = torch.nonzero(areas >= 4, as_tuple=False).squeeze(1)
    if valid_idx.numel() == 0:
        return []

    preds: List[Dict[str, Any]] = []
    sc_cpu = fg_sc[keep_q].detach().cpu().tolist()
    cid_cpu = fg_id[keep_q].detach().cpu().tolist()
    areas_cpu = areas.detach().cpu().tolist()

    for idx_i in valid_idx.tolist():
        bm_t = bin_up[idx_i]
        rows = torch.nonzero(bm_t.any(dim=1), as_tuple=False).squeeze(1)
        cols = torch.nonzero(bm_t.any(dim=0), as_tuple=False).squeeze(1)
        y1, y2 = int(rows[0].item()), int(rows[-1].item()) + 1
        x1, x2 = int(cols[0].item()), int(cols[-1].item()) + 1
        crop_np = bm_t[y1:y2, x1:x2].detach().cpu().numpy().astype(bool)
        rec: Dict[str, Any] = {
            "category_id": int(cid_cpu[idx_i]),
            "score": float(sc_cpu[idx_i]),
            "bbox": [x1, y1, x2, y2],
            "area": int(areas_cpu[idx_i]),
        }
        if compress_masks:
            rec["crop_mask_z"] = pack_crop_mask(crop_np)
        else:
            rec["crop_mask"] = crop_np
        preds.append(rec)
    return preds


class SemanticAccumulator:
    """Streaming vectorized confusion matrix over (0=bg, 1..25=classes), ignoring 255."""

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_id: int = IGNORE_ID):
        self.num_classes = num_classes
        self.ignore_id = ignore_id
        self.K = num_classes + 1
        self.conf = np.zeros((self.K, self.K), dtype=np.int64)

    def update(self, pred_sem: np.ndarray, target_sem: np.ndarray) -> None:
        valid = target_sem != self.ignore_id
        if not np.any(valid):
            return
        idx = target_sem[valid].astype(np.int64) * self.K + pred_sem[valid].astype(np.int64)
        self.conf += np.bincount(idx, minlength=self.K * self.K).reshape(self.K, self.K)

    def compute(self) -> Dict[str, Any]:
        per_class: Dict[str, Dict[str, Any]] = {}
        f1_supported, iou_supported = [], []
        p_supported, r_supported = [], []
        f1_seen_or_gt, iou_seen_or_gt = [], []
        hallucinated_absent_px = 0

        for c in range(1, self.num_classes + 1):
            tp = int(self.conf[c, c])
            fp = int(self.conf[:, c].sum() - tp)
            fn = int(self.conf[c, :].sum() - tp)
            gt_pix = tp + fn
            pred_pix = tp + fp

            p = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            r = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
            iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0

            if gt_pix > 0:
                p_supported.append(p)
                r_supported.append(r)
                f1_supported.append(f1)
                iou_supported.append(iou)
            elif fp > 0:
                hallucinated_absent_px += fp

            if gt_pix > 0 or pred_pix > 0:
                f1_seen_or_gt.append(f1)
                iou_seen_or_gt.append(iou)

            per_class[CLASSES[c - 1]] = {
                "category_id": c,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "iou": round(iou, 4),
                "gt_pixels": gt_pix,
                "pred_pixels": pred_pix,
            }

        macro_p = float(np.mean(p_supported)) if p_supported else 0.0
        macro_r = float(np.mean(r_supported)) if r_supported else 0.0
        macro_f1 = float(np.mean(f1_supported)) if f1_supported else 0.0
        macro_iou = float(np.mean(iou_supported)) if iou_supported else 0.0
        macro_f1_seen = float(np.mean(f1_seen_or_gt)) if f1_seen_or_gt else 0.0
        macro_iou_seen = float(np.mean(iou_seen_or_gt)) if iou_seen_or_gt else 0.0

        return {
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "mIoU": round(macro_iou, 4),
            "utility_C1": round(0.75 * macro_f1 + 0.25 * macro_iou, 4),
            "macro_f1_all_seen": round(macro_f1_seen, 4),
            "mIoU_all_seen": round(macro_iou_seen, 4),
            "utility_C1_all_seen": round(0.75 * macro_f1_seen + 0.25 * macro_iou_seen, 4),
            "hallucinated_absent_pixels": hallucinated_absent_px,
            "supported_classes": len(f1_supported),
            "per_class": per_class,
        }


def compute_semantic_metrics(
    pred_sem: np.ndarray,
    target_sem: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_id: int = IGNORE_ID,
) -> Dict[str, Any]:
    acc = SemanticAccumulator(num_classes=num_classes, ignore_id=ignore_id)
    acc.update(pred_sem, target_sem)
    return acc.compute()


def _bbox_cropped_iou(inst_a: Dict[str, Any], inst_b: Dict[str, Any]) -> float:
    ax1, ay1, ax2, ay2 = inst_a["bbox"]
    bx1, by1, bx2, by2 = inst_b["bbox"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    ca = _get_crop_mask(inst_a)
    cb = _get_crop_mask(inst_b)
    if ca is not None and cb is not None:
        sa = ca[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1]
        sb = cb[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1]
        inter = int(np.logical_and(sa, sb).sum())
    else:
        inter = int((ix2 - ix1) * (iy2 - iy1))
    if inter == 0:
        return 0.0
    aa = int(inst_a.get("area", (ax2 - ax1) * (ay2 - ay1)))
    ab = int(inst_b.get("area", (bx2 - bx1) * (by2 - by1)))
    union = aa + ab - inter
    return float(inter / union) if union > 0 else 0.0


def _compute_voc_coco_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Exact monotone precision envelope area integration (standard COCO AP)."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # 101-point COCO interpolation
    r_grid = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in r_grid:
        idx = np.searchsorted(mrec, r, side="left")
        # take max precision for recalls >= r
        p_val = float(mpre[idx:].max()) if idx < mpre.size else 0.0
        ap += p_val
    return float(ap / 101.0)


def extract_fullres_gt_instances(
    inst_map: np.ndarray,
    objects: List[Dict[str, Any]],
    min_area: int = 4,
    compress_masks: bool = True,
) -> List[Dict[str, Any]]:
    """Extract canonical full-resolution GT instance crops from uint16 instance map & tile metadata."""
    gts: List[Dict[str, Any]] = []
    for obj in objects:
        uid = int(obj.get("instance_id", 0))
        cid = int(obj.get("category_id", 0))
        bbox = obj.get("bbox")
        if uid <= 0 or not (1 <= cid <= NUM_CLASSES) or not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop_m = inst_map[y1:y2, x1:x2] == uid
        area = int(crop_m.sum())
        if area >= min_area:
            rec: Dict[str, Any] = {
                "category_id": cid,
                "bbox": [x1, y1, x2, y2],
                "area": area,
            }
            if compress_masks:
                rec["crop_mask_z"] = pack_crop_mask(crop_m)
            else:
                rec["crop_mask"] = crop_m
            gts.append(rec)
    return gts


def compute_dataset_instance_metrics(
    preds_by_image: List[List[Dict[str, Any]]],
    gts_by_image: List[List[Dict[str, Any]]],
    score_thresh: float = 0.25,
    iou_thresholds: Optional[List[float]] = None,
    class_thresholds: Optional[Dict[Any, float]] = None,
) -> Dict[str, Any]:
    """Evaluate exact Q2 metrics over a list of images.

    1. At `score_thresh`: performs maximum-IoU Hungarian one-to-one matching per (image, class)
       requiring IoU >= 0.50 -> computes global TP/FP/FN, F1_inst, and matched mean IoU.
    2. Across all predictions ranked descending by `score`: computes true dataset-wide
       ranked COCO 101-point AP50 and mAP50:95.
    """
    if iou_thresholds is None:
        iou_thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    n_imgs = len(gts_by_image)
    assert len(preds_by_image) == n_imgs

    # 1. Precompute (image_idx, class_id) IoU matrices once across all predictions & GTs
    per_img_cls_ious: Dict[Tuple[int, int], np.ndarray] = {}
    all_preds_flat: Dict[int, List[Tuple[float, int, int]]] = {c: [] for c in range(1, NUM_CLASSES + 1)}
    gt_counts_per_cls: Dict[int, int] = {c: 0 for c in range(1, NUM_CLASSES + 1)}
    per_img_cls_preds: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    per_img_cls_gts: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    for img_i in range(n_imgs):
        p_cls: Dict[int, List[Dict[str, Any]]] = {}
        g_cls: Dict[int, List[Dict[str, Any]]] = {}
        for p in preds_by_image[img_i]:
            p_cls.setdefault(int(p["category_id"]), []).append(p)
        for g in gts_by_image[img_i]:
            g_cls.setdefault(int(g["category_id"]), []).append(g)

        for c in set(p_cls.keys()) | set(g_cls.keys()):
            if not (1 <= c <= NUM_CLASSES):
                continue
            ps = sorted(p_cls.get(c, []), key=lambda x: x.get("score", 0.0), reverse=True)
            gs = g_cls.get(c, [])
            per_img_cls_preds[(img_i, c)] = ps
            per_img_cls_gts[(img_i, c)] = gs
            gt_counts_per_cls[c] += len(gs)

            for local_pi, po in enumerate(ps):
                all_preds_flat[c].append((float(po.get("score", 0.0)), img_i, local_pi))

            if ps and gs:
                ps_dec = [_get_crop_mask(po) for po in ps]
                gs_dec = [_get_crop_mask(go) for go in gs]
                mat = np.zeros((len(ps), len(gs)), dtype=np.float32)
                for pi, po in enumerate(ps):
                    ax1, ay1, ax2, ay2 = po["bbox"]
                    ca = ps_dec[pi]
                    aa = int(po.get("area", (ax2 - ax1) * (ay2 - ay1)))
                    for gi, go in enumerate(gs):
                        bx1, by1, bx2, by2 = go["bbox"]
                        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                        if ix2 <= ix1 or iy2 <= iy1:
                            continue
                        cb = gs_dec[gi]
                        if ca is not None and cb is not None:
                            inter = int(np.logical_and(
                                ca[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1],
                                cb[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1],
                            ).sum())
                        else:
                            inter = int((ix2 - ix1) * (iy2 - iy1))
                        if inter > 0:
                            ab = int(go.get("area", (bx2 - bx1) * (by2 - by1)))
                            union = aa + ab - inter
                            mat[pi, gi] = float(inter / union) if union > 0 else 0.0
                per_img_cls_ious[(img_i, c)] = mat

    # 2. Maximum-IoU 1-to-1 Hungarian Matching at score_thresh and IoU >= 0.50 -> F1_inst
    tot_tp = 0
    tot_fp = 0
    tot_fn = 0
    matched_ious: List[float] = []
    cls_stats: Dict[str, Dict[str, Any]] = {}

    for c in range(1, NUM_CLASSES + 1):
        c_tp, c_fp, c_fn = 0, 0, 0
        c_thr = float(
            class_thresholds.get(c, class_thresholds.get(str(c), score_thresh))
        ) if class_thresholds else score_thresh
        for img_i in range(n_imgs):
            ps_all = per_img_cls_preds.get((img_i, c), [])
            gs = per_img_cls_gts.get((img_i, c), [])
            keep_idx = [i for i, p in enumerate(ps_all) if float(p.get("score", 0.0)) >= c_thr]

            if not keep_idx or not gs:
                c_fp += len(keep_idx)
                c_fn += len(gs)
                continue

            sub_iou = per_img_cls_ious[(img_i, c)][keep_idx, :]  # (K, G)
            row_ind, col_ind = linear_sum_assignment(-sub_iou)
            matched_k = 0
            for r_i, g_i in zip(row_ind, col_ind):
                val = float(sub_iou[r_i, g_i])
                if val >= 0.50:
                    matched_k += 1
                    matched_ious.append(val)
            c_tp += matched_k
            c_fp += len(keep_idx) - matched_k
            c_fn += len(gs) - matched_k

        tot_tp += c_tp
        tot_fp += c_fp
        tot_fn += c_fn
        if c_tp + c_fp + c_fn > 0:
            p_c = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
            r_c = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
            f1_c = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) > 0 else 0.0
            cls_stats[CLASSES[c - 1]] = {
                "tp": c_tp, "fp": c_fp, "fn": c_fn,
                "precision": round(p_c, 4), "recall": round(r_c, 4), "f1": round(f1_c, 4),
            }

    p_inst = (tot_tp / (tot_tp + tot_fp)) if (tot_tp + tot_fp) > 0 else 0.0
    r_inst = (tot_tp / (tot_tp + tot_fn)) if (tot_tp + tot_fn) > 0 else 0.0
    f1_inst = (2.0 * tot_tp / (2.0 * tot_tp + tot_fp + tot_fn)) if (2 * tot_tp + tot_fp + tot_fn) > 0 else 0.0
    mean_matched_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    mean_matched_dice = float(np.mean([2.0 * v / (1.0 + v) for v in matched_ious])) if matched_ious else 0.0

    # 3. Ranked COCO AP50 & mAP50:95 across full score spectrum
    ap_by_thr: Dict[float, List[float]] = {t: [] for t in iou_thresholds}
    ap50_per_class: Dict[str, float] = {}

    for c in range(1, NUM_CLASSES + 1):
        n_gt = gt_counts_per_cls[c]
        if n_gt == 0:
            continue
        ranked = sorted(all_preds_flat[c], key=lambda x: x[0], reverse=True)
        if not ranked:
            for t in iou_thresholds:
                ap_by_thr[t].append(0.0)
            ap50_per_class[CLASSES[c - 1]] = 0.0
            continue

        for t in iou_thresholds:
            matched_flags: Dict[int, np.ndarray] = {
                img_i: np.zeros(len(per_img_cls_gts.get((img_i, c), [])), dtype=bool)
                for img_i in range(n_imgs)
            }
            tp_arr = np.zeros(len(ranked), dtype=np.float32)
            fp_arr = np.zeros(len(ranked), dtype=np.float32)

            for r_idx, (_sc, img_i, pi) in enumerate(ranked):
                gs = per_img_cls_gts.get((img_i, c), [])
                if not gs:
                    fp_arr[r_idx] = 1.0
                    continue
                iou_row = per_img_cls_ious[(img_i, c)][pi]
                order_g = np.argsort(-iou_row)
                hit = False
                for g_i in order_g:
                    if iou_row[g_i] < t:
                        break
                    if not matched_flags[img_i][g_i]:
                        matched_flags[img_i][g_i] = True
                        hit = True
                        break
                if hit:
                    tp_arr[r_idx] = 1.0
                else:
                    fp_arr[r_idx] = 1.0

            tp_cum = np.cumsum(tp_arr)
            fp_cum = np.cumsum(fp_arr)
            recs = tp_cum / float(n_gt)
            precs = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
            ap = _compute_voc_coco_ap(recs, precs)
            ap_by_thr[t].append(ap)
            if abs(t - 0.50) < 1e-6:
                ap50_per_class[CLASSES[c - 1]] = round(ap, 4)

    ap50 = float(np.mean(ap_by_thr[0.50])) if ap_by_thr[0.50] else 0.0
    map50_95 = float(np.mean([np.mean(ap_by_thr[t]) for t in iou_thresholds if ap_by_thr[t]])) if any(ap_by_thr.values()) else 0.0
    utility_c2 = 0.75 * f1_inst + 0.25 * ap50

    return {
        "score_threshold": score_thresh,
        "precision": round(p_inst, 4),
        "recall": round(r_inst, 4),
        "f1_iou50": round(f1_inst, 4),
        "AP50": round(ap50, 4),
        "mAP50_95": round(map50_95, 4),
        "utility_C2": round(utility_c2, 4),
        "matched_mean_iou": round(mean_matched_iou, 4),
        "matched_mean_dice": round(mean_matched_dice, 4),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "per_class_f1": cls_stats,
        "per_class_ap50": ap50_per_class,
    }


def calibrate_shrinkage_thresholds(
    conf_probs_by_class: Dict[int, Tuple[int, float, float]],
    global_thresh: float,
    prior_strength: float = 30.0,
) -> Dict[str, float]:
    """Shrink per-class threshold smoothly toward global_thresh when class support is tiny."""
    out: Dict[str, float] = {}
    for cid in range(1, NUM_CLASSES + 1):
        support, best_tau, _ = conf_probs_by_class.get(cid, (0, global_thresh, 0.0))
        alpha = float(support) / (float(support) + prior_strength)
        tau_c = alpha * best_tau + (1.0 - alpha) * global_thresh
        out[str(cid)] = round(float(np.clip(tau_c, 0.05, 0.95)), 3)
    return out
