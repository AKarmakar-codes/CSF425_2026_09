"""Export prepared source tiles to Ultralytics YOLO segmentation format (Rule T1)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import CLASSES, NUM_CLASSES


def mask_to_norm_poly(mask: np.ndarray) -> List[float]:
    h, w = mask.shape[:2]
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    largest = max(cnts, key=cv2.contourArea)
    if len(largest) < 3:
        return []
    approx = cv2.approxPolyDP(largest, 0.004 * cv2.arcLength(largest, True), True)
    pts = (approx if len(approx) >= 3 else largest).reshape(-1, 2)
    out: List[float] = []
    for x, y in pts:
        out.extend([round(float(x) / w, 6), round(float(y) / h, 6)])
    return out


def export_split(tiles_dir: Path, split: str, out_dir: Path, copy_imgs: bool = False) -> int:
    meta_file = tiles_dir / f"{split}.json"
    if not meta_file.is_file():
        return 0
    records = json.loads(meta_file.read_text())
    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for rec in records:
        img_rel = rec.get("image") or f"images/{split}/{rec.get('image_filename', '')}"
        src_img = tiles_dir / img_rel
        if not src_img.is_file():
            continue
        dst_img = img_out / src_img.name
        if not dst_img.exists():
            if copy_imgs:
                shutil.copy2(src_img, dst_img)
            else:
                try:
                    os.symlink(src_img.resolve(), dst_img)
                except OSError:
                    shutil.copy2(src_img, dst_img)

        inst_rel = rec.get("instance_map", "")
        inst_map = cv2.imread(str(tiles_dir / inst_rel), cv2.IMREAD_UNCHANGED) if inst_rel else None
        lines: List[str] = []
        for obj in rec.get("objects", []):
            cid = int(obj.get("category_id", 0))
            if not (1 <= cid <= NUM_CLASSES):
                continue
            uid = obj.get("instance_id")
            poly = mask_to_norm_poly(inst_map == uid) if (inst_map is not None and uid) else []
            if len(poly) < 6 and "bbox" in obj:
                x1, y1, x2, y2 = [float(v) / 1024.0 for v in obj["bbox"]]
                poly = [x1, y1, x2, y1, x2, y2, x1, y2]
            if len(poly) >= 6:
                lines.append(f"{cid - 1} " + " ".join(f"{v:.6f}" for v in poly))

        (lbl_out / f"{src_img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description="Export prepared tiles to YOLO segmentation format")
    p.add_argument("--tiles-dir", default="data/prepared_tiles_v2")
    p.add_argument("--out-dir", default="data/yolo_dataset")
    p.add_argument("--copy", action="store_true")
    args = p.parse_args()

    tiles_dir = Path(args.tiles_dir)
    out_dir = Path(args.out_dir)
    n_tr = export_split(tiles_dir, "train", out_dir, copy_imgs=args.copy)
    n_va = export_split(tiles_dir, "val", out_dir, copy_imgs=args.copy)

    yaml_lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    (out_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n")
    print(f"YOLO dataset exported ({out_dir}): train={n_tr}, val={n_va}")


if __name__ == "__main__":
    main()
