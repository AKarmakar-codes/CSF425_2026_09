#!/usr/bin/env bash
#SBATCH --job-name=pcb_m2f_all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=hpc_%x_%j.log

# hpc_train_all.sh — Single end-to-end HPC pipeline:
#   1) Stage E0 tile prep (data/prepared_tiles_v2, skipped if already prepared)
#   2) Smoke check (+ optional Stage E1 overfit gate)
#   3) Run 1 (Vanilla static-query control)
#   4) Run 2 (Static-query Halo + Seesaw + PointRend + Boundary)
#   5) Run 3 (Run 2 + Two-Stage query initialization and encoder loss)
#   6) Source-val winner selection + Threshold Sweep Calibration (0.05..1.00) + Export Verify
#   7) Publication plots (loss, val curves, threshold sweeps, per-class F1, ablation tradeoff)
#   8) Standalone Q1 semantic & Q2 instance DSLR inference + Grad-CAM + deliverables tarball
#
# Usage (Slurm):
#   sbatch scripts/hpc_train_all.sh
#   sbatch --partition=<gpu_part> --gres=gpu:2 --cpus-per-task=16 --mem=64G --time=36:00:00 scripts/hpc_train_all.sh
# Usage (Direct / interactive GPU node / PBS):
#   bash scripts/hpc_train_all.sh --epochs 80 --batch-size 2

set -euo pipefail

resolve_repo_root() {
    local cands=()
    [ -n "${A2_REPO_DIR:-}" ] && cands+=("$A2_REPO_DIR")
    if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
        cands+=("$SLURM_SUBMIT_DIR" "$SLURM_SUBMIT_DIR/ASSIGNMENT 2")
    fi
    if [ -n "${PBS_O_WORKDIR:-}" ]; then
        cands+=("$PBS_O_WORKDIR" "$PBS_O_WORKDIR/ASSIGNMENT 2")
    fi
    local script_dir
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    cands+=("$(cd "$script_dir/.." && pwd)" "$PWD" "$PWD/ASSIGNMENT 2")
    for c in "${cands[@]}"; do
        if [ -f "$c/config.yml" ] && [ -f "$c/scripts/train_student.py" ]; then
            (cd "$c" && pwd)
            return 0
        fi
    done
    return 1
}

REPO_ROOT="$(resolve_repo_root)" || {
    echo "ERROR: Could not locate ASSIGNMENT 2 directory (expected config.yml & scripts/train_student.py)." >&2
    exit 1
}
cd "$REPO_ROOT"

# Resolve Python interpreter reliably even in non-interactive Slurm shells
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python3" ]; then
        PYTHON="${CONDA_PREFIX}/bin/python3"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python3" ]; then
        PYTHON="${VIRTUAL_ENV}/bin/python3"
    elif [ -x "$REPO_ROOT/.venv/bin/python3" ]; then
        PYTHON="$REPO_ROOT/.venv/bin/python3"
    elif [ -f "$REPO_ROOT/.cache/hpc_python" ] && [ -x "$(cat "$REPO_ROOT/.cache/hpc_python")" ]; then
        PYTHON="$(cat "$REPO_ROOT/.cache/hpc_python")"
    else
        PYTHON="$(command -v python3)"
    fi
fi

EPOCHS="${EPOCHS:-80}"
BATCH="${BATCH:-2}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
DEVICE="${DEVICE:-auto}"
CROP_SIZE="${CROP_SIZE:-}"
WORKERS="${WORKERS:-}"
TILES_DIR="${TILES_DIR:-data/prepared_tiles_v2}"
HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_DIR="${GRAPHPCB_DIR:-auto}"
DSLR_DIR="${DSLR_DIR:-data/pcb_dslr_samples}"
OUT_DIR="${OUT_DIR:-checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-results}"
STATS_DIR="${STATS_DIR:-.}"
ARCHIVE_PATH="${ARCHIVE_PATH:-$REPO_ROOT/hpc_final_deliverables.tar.gz}"
WITH_OVERFIT="${WITH_OVERFIT:-0}"
FORCE_PREP="${FORCE_PREP:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
PRETRAINED="${PRETRAINED:-1}"
AMP_ENABLED="${AMP_ENABLED:-1}"
ALLOW_UNVERIFIED="${ALLOW_UNVERIFIED:-0}"
MIN_GRADCAM="${MIN_GRADCAM:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs)                 EPOCHS="$2";          shift 2 ;;
        --batch-size)             BATCH="$2";           shift 2 ;;
        --effective-batch)        EFFECTIVE_BATCH="$2"; shift 2 ;;
        --device)                 DEVICE="$2";          shift 2 ;;
        --crop-size)              CROP_SIZE="$2";       shift 2 ;;
        --workers)                WORKERS="$2";         shift 2 ;;
        --tiles-dir)              TILES_DIR="$2";       shift 2 ;;
        --handoff)                HANDOFF_DIR="$2";     shift 2 ;;
        --graphpcb)               GRAPHPCB_DIR="$2";    shift 2 ;;
        --dslr-dir)               DSLR_DIR="$2";        shift 2 ;;
        --out-dir)                OUT_DIR="$2";         shift 2 ;;
        --results-dir)            RESULTS_DIR="$2";     shift 2 ;;
        --stats-dir)              STATS_DIR="$2";       shift 2 ;;
        --archive)                ARCHIVE_PATH="$2";    shift 2 ;;
        --with-overfit)           WITH_OVERFIT=1;       shift ;;
        --force-prep)             FORCE_PREP=1;         shift ;;
        --force-retrain)          FORCE_RETRAIN=1;      shift ;;
        --no-pretrained)          PRETRAINED=0;         shift ;;
        --no-amp)                 AMP_ENABLED=0;        shift ;;
        --allow-unverified-tiles) ALLOW_UNVERIFIED=1;   shift ;;
        --min-gradcam)            MIN_GRADCAM="$2";     shift 2 ;;
        -h|--help)
            echo "Usage: [sbatch] scripts/hpc_train_all.sh [--epochs 80] [--batch-size 2] [--effective-batch 8] [--tiles-dir DIR] [--handoff DIR] [--graphpcb DIR] [--dslr-dir DIR] [--with-overfit] [--force-prep] [--force-retrain]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

export PYTHON
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.cache/hf}"
export TORCH_HOME="${TORCH_HOME:-$REPO_ROOT/.cache/torch}"
export TIMM_CACHE_DIR="${TIMM_CACHE_DIR:-$HF_HOME}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_ROOT/.cache/mpl}"
export ULTRALYTICS_CONFIG_DIR="${ULTRALYTICS_CONFIG_DIR:-$REPO_ROOT/.cache/ultralytics}"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" "$OUT_DIR" "$RESULTS_DIR"

# Auto-enable HuggingFace offline mode on air-gapped compute nodes when weights are already cached
if [ -d "$HF_HOME/hub" ] && ls "$HF_HOME/hub" 2>/dev/null | grep -qi "convnext_pico"; then
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TIMM_USE_HF_OFFLINE="${TIMM_USE_HF_OFFLINE:-1}"
fi

if [ "$DEVICE" = "cpu" ]; then
    NGPUS=0
else
    NGPUS="$("$PYTHON" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
fi
if [ "$NGPUS" -eq 0 ] && [ "$DEVICE" = "auto" ]; then
    echo "ERROR: No CUDA GPU is visible in this job. Refusing to start the 1024px training suite on CPU." >&2
    exit 2
fi

TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 4)}"
if [ -z "$WORKERS" ]; then
    if [ "$NGPUS" -gt 0 ]; then
        WORKERS=$(( TOTAL_CPUS / NGPUS ))
        [ "$WORKERS" -lt 2 ] && WORKERS=2
        [ "$WORKERS" -gt 6 ] && WORKERS=6
    else
        WORKERS=2
    fi
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( TOTAL_CPUS > 1 ? (TOTAL_CPUS / (NGPUS > 0 ? NGPUS : 1)) : 1 ))}"
[ "$OMP_NUM_THREADS" -lt 1 ] && OMP_NUM_THREADS=1

echo "============================================================"
echo "HPC Single-Job Pipeline Start: $(date)"
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID:-${PBS_JOBID:-local}}"
echo "Repo: $REPO_ROOT"
echo "Python: $PYTHON"
echo "Allocated GPUs: $NGPUS | CPUs: $TOTAL_CPUS | Workers/rank: $WORKERS | OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "HF_HOME=$HF_HOME | HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}"
echo "Config: epochs=$EPOCHS batch=$BATCH effective_batch=$EFFECTIVE_BATCH tiles=$TILES_DIR"
echo "============================================================"

"$PYTHON" - <<'EOF'
import torch
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name} ({p.total_memory / 1024**3:.1f} GiB)")
else:
    print("  Running on CPU")
EOF

# 1. Stage E0: Source Tile Preparation (idempotent unless --force-prep)
if [ "$FORCE_PREP" = "1" ] || [ ! -f "$TILES_DIR/manifest.json" ] || [ ! -f "$TILES_DIR/train.json" ] || [ ! -f "$TILES_DIR/val.json" ]; then
    echo ""
    echo "=== [Step 1/7] Building Stratified 1024x1024 Source Tiles ==="
    bash "$REPO_ROOT/scripts/run_step1_kaggle.sh" \
        --handoff "$HANDOFF_DIR" \
        --graphpcb "$GRAPHPCB_DIR" \
        --out "$TILES_DIR"
else
    echo ""
    echo "=== [Step 1/7] Reusing Existing Source Tiles at $TILES_DIR ==="
fi

# 2. Smoke Check & Optional Stage E1 Gate
echo ""
echo "=== [Step 2/7] Smoke Check & Budget Audit ==="
if [ "$NGPUS" -gt 0 ] && [ -z "$CROP_SIZE" ]; then
    "$PYTHON" "$REPO_ROOT/scripts/smoke_check.py" --img-size 256 --profile-1024
else
    "$PYTHON" "$REPO_ROOT/scripts/smoke_check.py" --img-size 256
fi

EXTRA_TRAIN_FLAGS=()
[ -n "$CROP_SIZE" ] && EXTRA_TRAIN_FLAGS+=(--crop-size "$CROP_SIZE")
[ "$PRETRAINED" = "0" ] && EXTRA_TRAIN_FLAGS+=(--no-pretrained)
[ "$AMP_ENABLED" = "0" ] && EXTRA_TRAIN_FLAGS+=(--no-amp)
[ "$ALLOW_UNVERIFIED" = "1" ] && EXTRA_TRAIN_FLAGS+=(--allow-unverified-tiles)

EXTRA_CAL_FLAGS=()
[ "$ALLOW_UNVERIFIED" = "1" ] && EXTRA_CAL_FLAGS+=(--allow-unverified-tiles)

if [ "$WITH_OVERFIT" = "1" ]; then
    echo "=== [Step 2b] Running Stage E1 4-Tile Sanity Overfit Gate ==="
    "$PYTHON" "$REPO_ROOT/scripts/train_student.py" \
        --sanity-overfit --tiles-dir "$TILES_DIR" --device "$DEVICE" "${EXTRA_TRAIN_FLAGS[@]}"
fi

run_is_complete() {
    local rname="$1"
    [ "$FORCE_RETRAIN" = "1" ] && return 1
    "$PYTHON" - "$OUT_DIR" "$rname" "$EPOCHS" <<'EOF'
import json, sys
from pathlib import Path
out_dir, name, target_ep = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
best = out_dir / f"best_{name}.ckpt"
stats = out_dir / f"{name}_stats.json"
hist = out_dir / f"{name}_history.json"
if not (best.is_file() and stats.is_file() and hist.is_file()):
    sys.exit(1)
try:
    import torch
    ckpt = torch.load(best, map_location="cpu", weights_only=True)
    if ckpt.get("run_name") != name or not isinstance(ckpt.get("model_config"), dict):
        sys.exit(1)
    rows = json.loads(hist.read_text())
    max_ep = max((int(r.get("epoch", 0)) for r in rows if isinstance(r, dict)), default=0)
except Exception:
    sys.exit(1)
sys.exit(0 if max_ep >= target_ep else 1)
EOF
}

launch_train() {
    local run_id="$1"
    local run_name
    case "$run_id" in
        1) run_name="run1_vanilla" ;;
        2) run_name="run2_ablate_static_query" ;;
        3) run_name="run3_full" ;;
        *) echo "ERROR: Unsupported run id: $run_id" >&2; return 2 ;;
    esac
    local resume_args=()
    if [ "$FORCE_RETRAIN" != "1" ]; then
        local latest_ckpt="$OUT_DIR/latest_${run_name}.ckpt"
        if [ -f "$latest_ckpt" ]; then
            "$PYTHON" - "$latest_ckpt" "$run_name" <<'EOF'
import sys, torch
path, expected_name = sys.argv[1:]
ckpt = torch.load(path, map_location="cpu", weights_only=True)
cfg = ckpt.get("model_config")
if ckpt.get("run_name") != expected_name or not isinstance(cfg, dict) or cfg.get("architecture") != "pcb_mask2former_v2":
    raise SystemExit(f"Refusing incompatible resume checkpoint: {path}")
EOF
        fi
        resume_args=(--resume "$latest_ckpt")
    fi
    if [ "$NGPUS" -gt 1 ]; then
        "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" -- "$REPO_ROOT/scripts/train_student.py" \
            --run "$run_id" \
            --epochs "$EPOCHS" \
            --tiles-dir "$TILES_DIR" \
            --out-dir "$OUT_DIR" \
            --batch-size "$BATCH" \
            --effective-batch-size "$EFFECTIVE_BATCH" \
            --workers "$WORKERS" \
            --device "$DEVICE" \
            "${resume_args[@]}" \
            "${EXTRA_TRAIN_FLAGS[@]}"
    else
        "$PYTHON" "$REPO_ROOT/scripts/train_student.py" \
            --run "$run_id" \
            --epochs "$EPOCHS" \
            --tiles-dir "$TILES_DIR" \
            --out-dir "$OUT_DIR" \
            --batch-size "$BATCH" \
            --effective-batch-size "$EFFECTIVE_BATCH" \
            --workers "$WORKERS" \
            --device "$DEVICE" \
            "${resume_args[@]}" \
            "${EXTRA_TRAIN_FLAGS[@]}"
    fi
}

# 3. Run 1 (Vanilla static-query control)
echo ""
echo "=== [Step 3/8] Run 1: Vanilla static-query control ($EPOCHS epochs) ==="
if run_is_complete "run1_vanilla"; then
    echo "Run 1 already completed >= $EPOCHS epochs; skipping."
else
    launch_train 1
    "$PYTHON" "$REPO_ROOT/scripts/calibrate_and_eval.py" \
        --checkpoint "$OUT_DIR/best_run1_vanilla.ckpt" \
        --tiles-dir "$TILES_DIR" \
        --device "$DEVICE" \
        --batch-size "$BATCH" \
        --stats-only \
        --out-run-stats "$OUT_DIR/run1_vanilla_stats.json" \
        "${EXTRA_CAL_FLAGS[@]}"
fi

# 4. Run 2 (Static-Query Re-Engineered Ablation)
echo ""
echo "=== [Step 4/8] Run 2: Static-Query Re-Engineered Ablation ($EPOCHS epochs) ==="
if run_is_complete "run2_ablate_static_query"; then
    echo "Run 2 already completed >= $EPOCHS epochs; skipping."
else
    launch_train 2
    "$PYTHON" "$REPO_ROOT/scripts/calibrate_and_eval.py" \
        --checkpoint "$OUT_DIR/best_run2_ablate_static_query.ckpt" \
        --tiles-dir "$TILES_DIR" \
        --device "$DEVICE" \
        --batch-size "$BATCH" \
        --stats-only \
        --out-run-stats "$OUT_DIR/run2_ablate_static_query_stats.json" \
        "${EXTRA_CAL_FLAGS[@]}"
fi

# 5. Run 3 (Full PCB-Mask2Former-v2 Winner Candidate)
echo ""
echo "=== [Step 5/8] Run 3: Full PCB-Mask2Former-v2 ($EPOCHS epochs) ==="
if run_is_complete "run3_full"; then
    echo "Run 3 already completed >= $EPOCHS epochs; skipping."
else
    launch_train 3
    "$PYTHON" "$REPO_ROOT/scripts/calibrate_and_eval.py" \
        --checkpoint "$OUT_DIR/best_run3_full.ckpt" \
        --tiles-dir "$TILES_DIR" \
        --device "$DEVICE" \
        --batch-size "$BATCH" \
        --stats-only \
        --out-run-stats "$OUT_DIR/run3_full_stats.json" \
        "${EXTRA_CAL_FLAGS[@]}"
fi

# 6. Winner Selection + Source-Val Threshold Calibration + Standalone Parity Verification
echo ""
echo "=== [Step 6/8] Winner Selection, Threshold Calibration & Standalone Verify ==="
WINNER_CKPT="$("$PYTHON" - "$OUT_DIR" <<'EOF'
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[1])
cands = [
    (out_dir / "run1_vanilla_stats.json", out_dir / "best_run1_vanilla.ckpt"),
    (out_dir / "run2_ablate_static_query_stats.json", out_dir / "best_run2_ablate_static_query.ckpt"),
    (out_dir / "run3_full_stats.json", out_dir / "best_run3_full.ckpt"),
]
best_u, best_c = -1.0, str(out_dir / "best_run3_full.ckpt")
for sp, cp in cands:
    if sp.is_file() and cp.is_file():
        u = float(json.loads(sp.read_text())["val_metrics"]["utility_joint"])
        if u > best_u:
            best_u, best_c = u, str(cp)
print(best_c)
EOF
)"
echo "Selected Winner Checkpoint: $WINNER_CKPT"

"$PYTHON" "$REPO_ROOT/scripts/calibrate_and_eval.py" \
    --checkpoint "$WINNER_CKPT" \
    --tiles-dir "$TILES_DIR" \
    --device "$DEVICE" \
    --batch-size "$BATCH" \
    --out-sem-ckpt "$OUT_DIR/best_semantic.ckpt" \
    --out-inst-ckpt "$OUT_DIR/best_instance.ckpt" \
    --stats-dir "$STATS_DIR" \
    "${EXTRA_CAL_FLAGS[@]}"

"$PYTHON" "$REPO_ROOT/scripts/export_step4_winner.py" --verify-only --out-dir "$OUT_DIR"

# 7. Plot All Quantitative & Ablation Curves
echo ""
echo "=== [Step 7/8] Generating Plots ==="
"$PYTHON" "$REPO_ROOT/scripts/plot_results.py" \
    --runs \
        "$OUT_DIR/run1_vanilla_history.json" \
        "$OUT_DIR/run1_vanilla_stats.json" \
        "$OUT_DIR/run2_ablate_static_query_history.json" \
        "$OUT_DIR/run2_ablate_static_query_stats.json" \
        "$OUT_DIR/run3_full_history.json" \
        "$OUT_DIR/run3_full_stats.json" \
    --threshold-data "$STATS_DIR/semantic_stats.json" "$STATS_DIR/instance_stats.json" \
    --class-data "$STATS_DIR/semantic_stats.json" "$STATS_DIR/instance_stats.json" \
    --out "$RESULTS_DIR/plots"

# 8. Standalone Q1 & Q2 Unlabeled DSLR Inference + Grad-CAM + Deliverables Bundle
echo ""
echo "=== [Step 8/8] Running Standalone DSLR Inference & Grad-CAM ==="
EXTRA_INF_ARGS=()
[ -n "$CROP_SIZE" ] && EXTRA_INF_ARGS+=(--tile-size "$CROP_SIZE" --stride "$(( CROP_SIZE * 3 / 4 ))")
EXTRA_INST_ARGS=()
[ -n "$MIN_GRADCAM" ] && EXTRA_INST_ARGS+=(--min-gradcam "$MIN_GRADCAM")

bash "$REPO_ROOT/run_semantic.sh" "$DSLR_DIR" "$RESULTS_DIR/semantic" \
    --checkpoint "$OUT_DIR/best_semantic.ckpt" --gradcam --device "$DEVICE" "${EXTRA_INF_ARGS[@]}"

bash "$REPO_ROOT/run_instance.sh" "$DSLR_DIR" "$RESULTS_DIR/instance" \
    --checkpoint "$OUT_DIR/best_instance.ckpt" --gradcam --device "$DEVICE" "${EXTRA_INF_ARGS[@]}" "${EXTRA_INST_ARGS[@]}"

echo ""
echo "=== Packaging Final Deliverables Archive ==="
tar -czvf "$ARCHIVE_PATH" \
    "$OUT_DIR"/best_*.ckpt \
    "$OUT_DIR"/*_stats.json \
    "$OUT_DIR"/*_history.json \
    "$STATS_DIR/semantic_stats.json" \
    "$STATS_DIR/instance_stats.json" \
    "$RESULTS_DIR"

ls -lh "$ARCHIVE_PATH" "$OUT_DIR"/best_*.ckpt
echo "=== HPC Single-Job Pipeline Complete: $(date) ==="
