"""Fine-tune Non-Graded Auxiliary Diagnostic Teacher (YOLOv8l-seg) on 25 Source Classes (Rule T1).

Note: Strictly an auxiliary YOLOv8 diagnostic model, separate from the instructor's blinded YOLO26-L reference.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Train Auxiliary Diagnostic Teacher YOLOv8l-seg on Source Tiles (Rule T1)")
    p.add_argument("--data", default="data/yolo_dataset/dataset.yaml")
    p.add_argument("--model", default="yolov8l-seg.pt")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--device", default="0")
    p.add_argument("--out-ckpt", default="checkpoints/teacher_yolov8l_seg.pt")
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project="runs/train_teacher",
        name="yolo_pcb25",
        workers=4,
        save=True,
        exist_ok=True,
    )
    best_pt = Path("runs/train_teacher/yolo_pcb25/weights/best.pt")
    if best_pt.is_file():
        Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, args.out_ckpt)
        print(f"Exported offline teacher weights -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
