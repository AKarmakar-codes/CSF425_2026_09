"""Instance Geometry Post-Processing: Cross-Tile Mask-NMS & Painter's Canvas Rendering."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.constants import CLASSES, DISPLAY_RGB, NUM_CLASSES


def apply_instance_nms(
    candidates: List[Dict[str, Any]],
    iou_threshold: float = 0.50,
    containment_threshold: float = 0.70,
) -> List[Dict[str, Any]]:
    """Class-aware Mask-IoU and containment suppression across overlapping sliding-window tiles."""
    if len(candidates) <= 1:
        return candidates

    ordered = sorted(candidates, key=lambda x: x.get("score", 0.0), reverse=True)
    kept: List[Dict[str, Any]] = []

    for cand in ordered:
        duplicate = False
        c_cid = cand["category_id"]
        cx1, cy1, cx2, cy2 = cand["bbox"]
        cm = cand.get("crop_mask")
        c_area = max(1, int(cand.get("area", cm.sum() if cm is not None else 0)))

        for prev in kept:
            if c_cid != prev["category_id"]:
                continue
            px1, py1, px2, py2 = prev["bbox"]
            ix1, iy1 = max(cx1, px1), max(cy1, py1)
            ix2, iy2 = min(cx2, px2), min(cy2, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            pm = prev.get("crop_mask")
            p_area = max(1, int(prev.get("area", pm.sum() if pm is not None else 0)))
            if cm is not None and pm is not None:
                c_sub = cm[iy1 - cy1 : iy2 - cy1, ix1 - cx1 : ix2 - cx1]
                p_sub = pm[iy1 - py1 : iy2 - py1, ix1 - px1 : ix2 - px1]
                inter = int(np.logical_and(c_sub, p_sub).sum())
            else:
                inter = int((ix2 - ix1) * (iy2 - iy1))

            if inter == 0:
                continue
            union = c_area + p_area - inter
            iou = float(inter / union) if union > 0 else 0.0
            contain = float(inter / min(c_area, p_area))
            if iou > iou_threshold or contain > containment_threshold:
                duplicate = True
                break

        if not duplicate:
            kept.append(cand)

    return kept


def render_non_overlapping_instances(
    instances: List[Dict[str, Any]],
    image_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Render kept instances onto pure-black RGB canvas & uint16 ID map (Painter's algorithm)."""
    h, w = image_shape
    sorted_insts = sorted(instances, key=lambda x: x["area"], reverse=True)
    inst_id_map = np.zeros((h, w), dtype=np.uint16)
    black_canvas = np.zeros((h, w, 3), dtype=np.uint8)
    exported: List[Dict[str, Any]] = []

    for inst_num, inst in enumerate(sorted_insts, 1):
        x1, y1, x2, y2 = inst["bbox"]
        cm = inst["crop_mask"]
        cid = int(inst["category_id"])
        color = DISPLAY_RGB[cid - 1]

        inst_id_map[y1:y2, x1:x2][cm] = inst_num
        black_canvas[y1:y2, x1:x2][cm] = color
        exported.append({
            "instance_id": int(inst_num),
            "category_id": cid,
            "class_code": CLASSES[cid - 1] if 1 <= cid <= NUM_CLASSES else "UNK",
            "score": round(float(inst["score"]), 4),
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "area": int(inst["area"]),
        })

    return black_canvas, inst_id_map, exported
