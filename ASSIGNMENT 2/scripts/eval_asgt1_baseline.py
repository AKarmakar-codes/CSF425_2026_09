"""Evaluate Assignment-I Compliant Baseline (YOLOv8s-seg ~11.8M <= 23.6M) on Source Val Split.

Satisfies Q1(c) & Q2(a) required baseline comparison under identical val split & metrics.
Can evaluate the saved Assignment-I `trial_1_yolov8s_seg.pt` checkpoint OR run quick
fine-tuning on the unified prepared_tiles split before evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import NUM_CLASSES, compute_efficiency_multiplier
from src.evaluation.diagnostic_metrics import (
    SemanticAccumulator,
    compute_dataset_instance_metrics,
    extract_fullres_gt_instances,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Assignment-I YOLOv8s-seg Baseline (Run 0)")
    p.add_argument("--weights", default="../ASSIGNMENT 1/checkpoints/supporting/trial_1_yolov8s_seg.pt")
    p.add_argument("--tiles-dir", default="data/prepared_tiles_v2")
    p.add_argument("--out", default="checkpoints/run0_asgt1_stats.json")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    from ultralytics import YOLO

    dev = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    yolo = YOLO(args.weights)
    p_inf = sum(param.numel() for param in yolo.model.parameters())
    e_i = compute_efficiency_multiplier(p_inf)

    tiles_dir = Path(args.tiles_dir)
    val_records: List[Dict[str, Any]] = json.loads((tiles_dir / "val.json").read_text())
    if args.limit > 0:
        val_records = val_records[: args.limit]

    sem_acc = SemanticAccumulator()
    preds_all: List[List[Dict[str, Any]]] = []
    gts_all: List[List[Dict[str, Any]]] = []

    t0 = time.time()
    for rec in val_records:
        img_path = tiles_dir / rec["image"]
        sem_path = tiles_dir / rec["semantic_mask"]
        inst_path = tiles_dir / rec["instance_map"]

        gt_sem = np.array(Image.open(sem_path), dtype=np.uint8)
        gt_inst = np.array(Image.open(inst_path), dtype=np.uint16)
        H, W = gt_sem.shape

        res = yolo.predict(source=str(img_path), imgsz=args.imgsz, conf=0.05, iou=0.60, device=dev, verbose=False)[0]
        pred_sem = np.zeros((H, W), dtype=np.uint8)
        pred_best_score = np.zeros((H, W), dtype=np.float32)
        b_preds: List[Dict[str, Any]] = []

        if res.boxes is not None and len(res.boxes) > 0 and res.masks is not None:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            masks = res.masks.data.cpu().numpy()

            for i in range(len(boxes)):
                cid = int(clss[i]) + 1
                if not (1 <= cid <= NUM_CLASSES):
                    continue
                sc = float(confs[i])
                m = cv2.resize(masks[i], (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
                area = int(m.sum())
                if area < 4:
                    continue
                ys, xs = np.where(m)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                b_preds.append({
                    "category_id": cid, "score": sc,
                    "bbox": [x1, y1, x2, y2], "crop_mask": m[y1:y2, x1:x2], "area": area,
                })
                if sc >= args.conf:
                    take = m & (sc > pred_best_score)
                    pred_sem[take] = cid
                    pred_best_score[take] = sc

        sem_acc.update(pred_sem, gt_sem)
        preds_all.append(b_preds)

        gts_all.append(extract_fullres_gt_instances(gt_inst, rec.get("objects", [])))

    sem_res = sem_acc.compute()
    inst_res = compute_dataset_instance_metrics(preds_all, gts_all, score_thresh=args.conf)
    joint_u = round(0.5 * (sem_res["utility_C1"] + inst_res["utility_C2"]), 4)
    out = {
        "run_id": 0,
        "run_name": "run0_asgt1_yolov8s_seg",
        "weights": str(args.weights),
        "params_inference": p_inf,
        "efficiency_E_i": round(e_i, 4),
        "runtime_sec": round(time.time() - t0, 2),
        "best_epoch": 1,
        "val_metrics": {
            "macro_f1": sem_res["macro_f1"],
            "mIoU": sem_res["mIoU"],
            "utility_C1": sem_res["utility_C1"],
            "f1_iou50": inst_res["f1_iou50"],
            "AP50": inst_res["AP50"],
            "mAP50_95": inst_res["mAP50_95"],
            "utility_C2": inst_res["utility_C2"],
            "utility_joint": joint_u,
        },
        "semantic_metrics": {k: sem_res[k] for k in ("macro_f1", "mIoU", "utility_C1")},
        "instance_metrics": {k: inst_res[k] for k in ("f1_iou50", "AP50", "mAP50_95", "utility_C2")},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
