"""Offline Teacher Diagnostic Pseudo-Labeler on Public DSLR Samples (Rules T1-T4).

Strictly for offline diagnostic visualization and relative sanity reporting.
NEVER use generated outputs to train student weights or tune thresholds.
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

from src.constants import CLASSES, DISPLAY_RGB, SOURCE_RGB
from src.instance.prepare_instance import apply_instance_nms


def detect_board_mask_rgb(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = max(1, max(h, w) // 512)
    small = rgb[::scale, ::scale]
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    _, s_th = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, v_th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    comb = cv2.bitwise_or(s_th, v_th)
    closed = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.ones((h, w), dtype=bool)
    mask_s = np.zeros(small.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask_s, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=-1)
    mask = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask if 0.05 < mask.mean() < 0.99 else np.ones((h, w), dtype=bool)


def init_sam(ckpt_path: str, device: str):
    p = Path(ckpt_path)
    if not p.is_file():
        return None
    from segment_anything import SamPredictor, sam_model_registry
    sd = torch.load(p, map_location="cpu")
    dim = sd["image_encoder.patch_embed.proj.weight"].shape[0]
    mtype = {1280: "vit_h", 1024: "vit_l", 768: "vit_b"}.get(dim, "vit_b")
    sam = sam_model_registry[mtype](checkpoint=str(p)).to(device).eval()
    return SamPredictor(sam)


def main() -> None:
    p = argparse.ArgumentParser(description="Run Auxiliary Diagnostic Teacher (YOLOv8l-seg + SAM) on public DSLR samples")
    p.add_argument("--image", required=True)
    p.add_argument("--yolo-ckpt", default="checkpoints/teacher_yolov8l_seg.pt")
    p.add_argument("--sam-ckpt", default="checkpoints/sam_vit_b.pth")
    p.add_argument("--out", default="results/teacher_pseudo_labels")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--mask-nms", type=float, default=0.50)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    from ultralytics import YOLO
    dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    yolo = YOLO(args.yolo_ckpt)
    sam = init_sam(args.sam_ckpt, dev)

    in_p = Path(args.image)
    files = [in_p] if in_p.is_file() else sorted(list(in_p.glob("*.jpg")) + list(in_p.glob("*.png")))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = []
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        bmask = detect_board_mask_rgb(rgb)
        if sam is not None:
            sam.set_image(rgb)

        step, tsize = 768, 1024
        ys = sorted(set(list(range(0, max(1, h - tsize + 1), step)) + [max(0, h - tsize)]))
        xs = sorted(set(list(range(0, max(1, w - tsize + 1), step)) + [max(0, w - tsize)]))

        cands: List[Dict[str, Any]] = []
        for y in ys:
            for x in xs:
                crop = rgb[y : min(y + tsize, h), x : min(x + tsize, w)]
                res = yolo.predict(source=crop, conf=args.conf, imgsz=tsize, device=dev, verbose=False)[0]
                if res.boxes is None:
                    continue
                for bi in range(len(res.boxes)):
                    bx1, by1, bx2, by2 = res.boxes.xyxy[bi].cpu().numpy()
                    gx1, gy1 = max(0, int(x + bx1)), max(0, int(y + by1))
                    gx2, gy2 = min(w, int(x + bx2)), min(h, int(y + by2))
                    if gx2 - gx1 < 4 or gy2 - gy1 < 4 or not bmask[(gy1 + gy2) // 2, (gx1 + gx2) // 2]:
                        continue
                    cid = int(res.boxes.cls[bi].item()) + 1
                    sc = float(res.boxes.conf[bi].item())
                    if sam is not None:
                        b_t = torch.tensor([[gx1, gy1, gx2, gy2]], dtype=torch.float, device=dev)
                        tb = sam.transform.apply_boxes_torch(b_t, (h, w))
                        with torch.no_grad():
                            ms, _, _ = sam.predict_torch(point_coords=None, point_labels=None, boxes=tb, multimask_output=False)
                        cm = (ms[0, 0, gy1:gy2, gx1:gx2] > sam.model.mask_threshold).cpu().numpy().astype(bool)
                    elif res.masks is not None:
                        full_m = cv2.resize(res.masks.data[bi].cpu().numpy(), (crop.shape[1], crop.shape[0])) > 0.5
                        cm = full_m[max(0, gy1 - y) : gy2 - y, max(0, gx1 - x) : gx2 - x]
                    else:
                        cm = np.ones((gy2 - gy1, gx2 - gx1), dtype=bool)
                    cm = cm & bmask[gy1:gy2, gx1:gx2]
                    if cm.sum() >= 4:
                        cands.append({
                            "category_id": cid, "class_code": CLASSES[cid - 1], "score": sc,
                            "bbox": [gx1, gy1, gx2, gy2], "crop_mask": cm, "area": int(cm.sum()),
                        })

        kept = sorted(
            apply_instance_nms(cands, iou_threshold=args.mask_nms, containment_threshold=0.70),
            key=lambda z: z["area"],
            reverse=True,
        )
        sem_src = np.zeros((h, w, 3), dtype=np.uint8)
        disp = np.zeros((h, w, 3), dtype=np.uint8)
        inst_json = []
        for iid, inst in enumerate(kept, 1):
            x1, y1, x2, y2 = inst["bbox"]
            cm, cid = inst["crop_mask"], inst["category_id"]
            sem_src[y1:y2, x1:x2][cm] = SOURCE_RGB[cid - 1]
            disp[y1:y2, x1:x2][cm] = DISPLAY_RGB[cid - 1]
            inst_json.append({
                "instance_id": iid, "category_id": cid, "class_code": inst["class_code"],
                "bbox": inst["bbox"], "area": inst["area"], "score": round(inst["score"], 4),
            })
        Image.fromarray(sem_src).save(out_dir / f"{f.stem}_teacher_semantic.png")
        ov = cv2.addWeighted(rgb, 0.5, disp, 0.5, 0.0)
        ov[disp.sum(2) == 0] = rgb[disp.sum(2) == 0]
        Image.fromarray(ov).save(out_dir / f"{f.stem}_teacher_overlay.png")
        (out_dir / f"{f.stem}_teacher_instances.json").write_text(json.dumps({
            "teacher_version": "yolov8l_sam_diagnostic_v1", "board": f.stem, "instances": inst_json,
        }, indent=2))
        recs.append({"board": f.stem, "instances": len(inst_json)})

    (out_dir / "teacher_manifest.json").write_text(json.dumps({
        "teacher_version": "yolov8l_sam_diagnostic_v1", "records": recs,
        "note": "Auxiliary non-graded YOLOv8 diagnostic reference; never used in student training.",
    }, indent=2))
    print(f"Offline teacher outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
