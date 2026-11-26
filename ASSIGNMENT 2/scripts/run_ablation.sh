#!/usr/bin/env bash
# run_ablation.sh — Stage E3 Controlled Ablation Suite (Runs 0..3) + Calibration
set -e

TILES_DIR="${TILES_DIR:-data/prepared_tiles_v2}"
EPOCHS="${EPOCHS:-80}"
BATCH="${BATCH:-2}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
DEVICE="${DEVICE:-auto}"
BACKBONE="${BACKBONE:-convnext_pico}"
PIXEL_DECODER="${PIXEL_DECODER:-bifpn_context}"
ASGT1_WEIGHTS="${ASGT1_WEIGHTS:-}"
ALLOW_SKIP_RUN0="${ALLOW_SKIP_RUN0:-0}"
WITH_SINGLE_FACTOR="${WITH_SINGLE_FACTOR:-0}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --tiles-dir)           TILES_DIR="$2";       shift 2 ;;
        --epochs)              EPOCHS="$2";          shift 2 ;;
        --batch-size)          BATCH="$2";           shift 2 ;;
        --effective-batch)     EFFECTIVE_BATCH="$2"; shift 2 ;;
        --device)              DEVICE="$2";          shift 2 ;;
        --backbone)            BACKBONE="$2";        shift 2 ;;
        --pixel-decoder)       PIXEL_DECODER="$2";   shift 2 ;;
        --asgt1-weights)       ASGT1_WEIGHTS="$2";   shift 2 ;;
        --allow-skip-run0)     ALLOW_SKIP_RUN0=1;    shift ;;
        --with-single-factor)  WITH_SINGLE_FACTOR=1; shift ;;
        *) echo "Unknown arg: $1"; shift ;;
    esac
done

PYTHON="${PYTHON:-python3}"
REPO_ROOT="$(dirname "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")"
cd "$REPO_ROOT"

if [ -z "$ASGT1_WEIGHTS" ]; then
    for cand in \
        "../ASSIGNMENT 1/checkpoints/supporting/trial_1_yolov8s_seg.pt" \
        "checkpoints/trial_1_yolov8s_seg.pt" \
        "weights/trial_1_yolov8s_seg.pt"
    do
        if [ -f "$cand" ]; then
            ASGT1_WEIGHTS="$cand"
            break
        fi
    done
fi

COMMON=(
    --tiles-dir "$TILES_DIR"
    --batch-size "$BATCH"
    --effective-batch-size "$EFFECTIVE_BATCH"
    --device "$DEVICE"
    --backbone "$BACKBONE"
    --pixel-decoder "$PIXEL_DECODER"
)

echo "=== [Run 0/3] Ported Assignment-I Baseline (YOLOv8s-seg <= 23.6M) ==="
if [ -n "$ASGT1_WEIGHTS" ] && [ -f "$ASGT1_WEIGHTS" ]; then
    if ! $PYTHON scripts/eval_asgt1_baseline.py \
        --weights "$ASGT1_WEIGHTS" \
        --tiles-dir "$TILES_DIR" \
        --out checkpoints/run0_asgt1_stats.json \
        --device "$DEVICE"; then
        if [ "$ALLOW_SKIP_RUN0" = "1" ]; then
            echo "[WARN] Run 0 baseline evaluation failed; continuing because --allow-skip-run0 was set."
        else
            echo "ERROR: Run 0 Assignment-I baseline evaluation failed (pass --allow-skip-run0 to override)." >&2
            exit 1
        fi
    fi
else
    if [ "$ALLOW_SKIP_RUN0" = "1" ]; then
        echo "[WARN] Assignment-I baseline weights not found; skipping Run 0 (--allow-skip-run0 enabled)."
    else
        echo "ERROR: Assignment-I baseline weights ('trial_1_yolov8s_seg.pt') not found." >&2
        echo "Checked '../ASSIGNMENT 1/checkpoints/supporting/trial_1_yolov8s_seg.pt', 'checkpoints/', and 'weights/'." >&2
        echo "Pass '--asgt1-weights PATH' or explicitly pass '--allow-skip-run0' to skip Run 0." >&2
        exit 1
    fi
fi

echo "=== [Run 1/3] Standard Static Mask2Former Baseline ==="
$PYTHON scripts/train_student.py --run 1 --epochs "$EPOCHS" "${COMMON[@]}"
$PYTHON scripts/calibrate_and_eval.py \
    --checkpoint checkpoints/best_run1_vanilla.ckpt \
    --tiles-dir "$TILES_DIR" \
    --device "$DEVICE" \
    --stats-only \
    --out-run-stats checkpoints/run1_vanilla_stats.json

echo "=== [Run 2/3] Re-Engineered Bundle (Static Query: Halo + Seesaw_fg + PointRend + Boundary) ==="
$PYTHON scripts/train_student.py --run 2 --epochs "$EPOCHS" "${COMMON[@]}"
$PYTHON scripts/calibrate_and_eval.py \
    --checkpoint checkpoints/best_run2_ablate_static_query.ckpt \
    --tiles-dir "$TILES_DIR" \
    --device "$DEVICE" \
    --stats-only \
    --out-run-stats checkpoints/run2_ablate_static_query_stats.json

if [ "$WITH_SINGLE_FACTOR" = "1" ]; then
    echo "=== [Stage E2] Optional Single-Factor Controlled Isolations (vs Run 2/3) ==="
    for spec in \
        "run2b_no_halo:--run 2 --no-halo" \
        "run2c_ce:--run 2 --cls-loss ce" \
        "run2d_no_bnd:--run 2 --boundary-weight 0.0" \
        "run2e_no_pointrend:--run 2 --no-pointrend"
    do
        RNAME="${spec%%:*}"
        RFLAGS="${spec#*:}"
        $PYTHON scripts/train_student.py $RFLAGS --run-name "$RNAME" --epochs "$EPOCHS" "${COMMON[@]}"
        $PYTHON scripts/calibrate_and_eval.py \
            --checkpoint "checkpoints/best_${RNAME}.ckpt" \
            --tiles-dir "$TILES_DIR" \
            --device "$DEVICE" \
            --stats-only \
            --out-run-stats "checkpoints/${RNAME}_stats.json"
    done
fi

echo "=== [Run 3/3] Full PCB-Mask2Former-v2 (+ Two-Stage Spatial Query Init & loss_enc) ==="
$PYTHON scripts/train_student.py --run 3 --epochs "$EPOCHS" "${COMMON[@]}"
$PYTHON scripts/calibrate_and_eval.py \
    --checkpoint checkpoints/best_run3_full.ckpt \
    --tiles-dir "$TILES_DIR" \
    --device "$DEVICE" \
    --stats-only \
    --out-run-stats checkpoints/run3_full_stats.json

WINNER_CKPT=$($PYTHON - <<'EOF'
import json
from pathlib import Path
cands = [
    ("checkpoints/run1_vanilla_stats.json", "checkpoints/best_run1_vanilla.ckpt"),
    ("checkpoints/run2_ablate_static_query_stats.json", "checkpoints/best_run2_ablate_static_query.ckpt"),
    ("checkpoints/run3_full_stats.json", "checkpoints/best_run3_full.ckpt"),
]
best_u, best_c = -1.0, "checkpoints/best_run3_full.ckpt"
for sp, cp in cands:
    if Path(sp).is_file() and Path(cp).is_file():
        u = float(json.loads(Path(sp).read_text())["val_metrics"]["utility_joint"])
        if u > best_u:
            best_u, best_c = u, cp
print(best_c)
EOF
)
echo "=== Source-Val Calibration & Final Winner Export ($WINNER_CKPT) ==="
$PYTHON scripts/calibrate_and_eval.py \
    --checkpoint "$WINNER_CKPT" \
    --tiles-dir "$TILES_DIR" \
    --device "$DEVICE"

$PYTHON scripts/export_step4_winner.py --verify-only
$PYTHON scripts/plot_results.py
echo "=== Ablation Suite Complete ==="
