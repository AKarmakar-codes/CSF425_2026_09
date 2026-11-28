#!/usr/bin/env bash
#SBATCH --job-name=pcb_m2f_all
#SBATCH --partition=gpu_rtx_pro_6000_6_csis_hyd
#SBATCH --qos=gpu_csis_course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=mps:50
#SBATCH --mem=80G
#SBATCH --time=47:00:00
#SBATCH --output=hpc_%x_%j.log

# hpc_train_all.sh — Single unattended HPC pipeline for Assignment II (Runs 1–3 + Final Eval):
#   0) Compute-node venv setup (uses pre-downloaded .cache/wheels cleanly offline if needed)
#   1) Stage E0: Source tile prep (data/prepared_tiles_v2, skipped automatically if already built)
#   2) Stage E1 budget audit: smoke_check.py (+ optional --with-overfit)
#   3) Run 1 (run1_vanilla): Static-query vanilla Mask2Former control
#   4) Run 2 (run2_ablate_static_query): Static-query re-engineered bundle
#   5) Run 3 (run3_full): Full PCB-Mask2Former-v2 (Two-Stage + Halo + Seesaw + PointRend + Boundary)
#   6) Select by fixed-threshold source-validation utility, then calibrate/export the winner once
#   7) Generate plots from all three training histories and final winner calibration
#   8) Run standalone semantic/instance DSLR inference and package outputs
#
# Submit on Sharanga:
#   sbatch scripts/hpc_train_all.sh
# Or run locally / directly:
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

# Prefer native Rocky 8 Python 3.11+ (/usr/bin/python3) rather than missing Spack python modules
if [ -f /etc/profile.d/modules.sh ]; then
    set +u
    source /etc/profile.d/modules.sh >/dev/null 2>&1 || true
    set -u
fi

EPOCHS="${EPOCHS:-80}"
BATCH="${BATCH:-2}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-8}"
DEVICE="${DEVICE:-auto}"
CROP_SIZE="${CROP_SIZE:-}"
WORKERS="${WORKERS:-}"
RUNS="${RUNS:-1 2 3}"
BACKUP_EVERY="${BACKUP_EVERY:-5}"
TILES_DIR="${TILES_DIR:-data/prepared_tiles_v2}"
HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_DIR="${GRAPHPCB_DIR:-auto}"
DSLR_DIR="${DSLR_DIR:-data/pcb_dslr_samples}"
OUT_DIR="${OUT_DIR:-checkpoints}"
RESULTS_DIR="${RESULTS_DIR:-results}"
STATS_DIR="${STATS_DIR:-.}"
WHEELS_DIR="${WHEELS_DIR:-$REPO_ROOT/.cache/wheels}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
BACKUP_DIR="${BACKUP_DIR:-}"
ARCHIVE_PATH="${ARCHIVE_PATH:-$REPO_ROOT/hpc_final_deliverables.tar.gz}"
WITH_OVERFIT="${WITH_OVERFIT:-0}"
FORCE_PREP="${FORCE_PREP:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
PRETRAINED="${PRETRAINED:-1}"
AMP_ENABLED="${AMP_ENABLED:-1}"
ALLOW_UNVERIFIED="${ALLOW_UNVERIFIED:-0}"
MIN_GRADCAM="${MIN_GRADCAM:-}"

RUN_DSLR_INFERENCE=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs)                 EPOCHS="$2";          shift 2 ;;
        --batch-size)             BATCH="$2";           shift 2 ;;
        --effective-batch)        EFFECTIVE_BATCH="$2"; shift 2 ;;
        --device)                 DEVICE="$2";          shift 2 ;;
        --crop-size)              CROP_SIZE="$2";       shift 2 ;;
        --workers)                WORKERS="$2";         shift 2 ;;
        --runs)                   RUNS="$2";            shift 2 ;;
        --backup-every)           BACKUP_EVERY="$2";    shift 2 ;;
        --tiles-dir)              TILES_DIR="$2";       shift 2 ;;
        --handoff)                HANDOFF_DIR="$2";     shift 2 ;;
        --graphpcb)               GRAPHPCB_DIR="$2";    shift 2 ;;
        --dslr-dir)               DSLR_DIR="$2";        shift 2 ;;
        --out-dir)                OUT_DIR="$2";         shift 2 ;;
        --results-dir)            RESULTS_DIR="$2";     shift 2 ;;
        --stats-dir)              STATS_DIR="$2";       shift 2 ;;
        --wheels-dir)             WHEELS_DIR="$2";      shift 2 ;;
        --venv-dir)               VENV_DIR="$2";        shift 2 ;;
        --backup-dir)             BACKUP_DIR="$2";      shift 2 ;;
        --archive)                ARCHIVE_PATH="$2";    shift 2 ;;
        --with-overfit)           WITH_OVERFIT=1;       shift ;;
        --force-prep)             FORCE_PREP=1;         shift ;;
        --force-retrain)          FORCE_RETRAIN=1;      shift ;;
        --no-pretrained)          PRETRAINED=0;         shift ;;
        --no-amp)                 AMP_ENABLED=0;        shift ;;
        --allow-unverified-tiles) ALLOW_UNVERIFIED=1;   shift ;;
        --min-gradcam)            MIN_GRADCAM="$2";     shift 2 ;;
        --skip-dslr-inference)    RUN_DSLR_INFERENCE=0; shift ;;
        -h|--help)
            echo "Usage: [sbatch] scripts/hpc_train_all.sh [--epochs 80] [--runs '1 2 3'] [--batch-size 2] [--effective-batch 8] [--tiles-dir DIR] [--handoff DIR] [--graphpcb DIR] [--dslr-dir DIR] [--backup-dir DIR] [--backup-every 5] [--skip-dslr-inference]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [ "$RUN_DSLR_INFERENCE" = "1" ]; then
    if [ ! -d "$DSLR_DIR" ]; then
        echo "ERROR: DSLR input directory not found at $DSLR_DIR. Copy at least 3 target images or pass --skip-dslr-inference." >&2
        exit 2
    fi
    DSLR_IMAGE_COUNT="$(find "$DSLR_DIR" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.tif' -o -iname '*.tiff' \) | wc -l)"
    if [ "$DSLR_IMAGE_COUNT" -lt 3 ]; then
        echo "ERROR: Found $DSLR_IMAGE_COUNT DSLR image(s) in $DSLR_DIR; Grad-CAM delivery requires 3 boards. Copy them or pass --skip-dslr-inference." >&2
        exit 2
    fi
fi

# Default Home backup when running on /scratch so 30-day scratch purge never risks outputs
if [ -z "$BACKUP_DIR" ] && [[ "$REPO_ROOT" == /scratch/* ]] && [ -d "$HOME/CSF425_2026_09/ASSIGNMENT 2" ]; then
    BACKUP_DIR="$HOME/CSF425_2026_09/ASSIGNMENT 2"
fi
if [ -z "$BACKUP_DIR" ] && [[ "$REPO_ROOT" == /scratch/* ]]; then
    echo "ERROR: This repo is on scratch, but no Home backup target exists. Set --backup-dir before training." >&2
    exit 2
fi

# Bootstrap offline venv on compute node if cached wheels exist and venv is not populated yet
if [ -z "${PYTHON:-}" ] && [ -d "$WHEELS_DIR" ] && ls "$WHEELS_DIR"/*.whl >/dev/null 2>&1; then
    if [ ! -x "$VENV_DIR/bin/python3" ] || ! "$VENV_DIR/bin/python3" -c "import torch, timm, cv2, scipy, matplotlib, yaml, safetensors, PIL, tqdm" >/dev/null 2>&1; then
        echo "=== [Step 0] Creating Compute-Node Python Venv at $VENV_DIR from Cached Wheels ==="
        BASE_PY=""
        WHEEL_TAG="$(ls "$WHEELS_DIR"/torch-*.whl 2>/dev/null | head -n 1 | grep -oE 'cp[0-9]{2,3}' | head -n 1 || true)"
        # Prefer explicit versioned binaries (e.g. /usr/bin/python3.11) over /usr/bin/python3,
        # because alternatives symlinks can point to different default Python versions across nodes.
        for cand_py in /usr/bin/python3.11 python3.11 /usr/bin/python3.10 python3.10 /usr/bin/python3 "$(command -v python3)"; do
            [ -n "$cand_py" ] || continue
            command -v "$cand_py" >/dev/null 2>&1 || [ -x "$cand_py" ] || continue
            CAND_TAG="$("$cand_py" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")' 2>/dev/null || true)"
            if [ -z "$WHEEL_TAG" ] || [ "$CAND_TAG" = "$WHEEL_TAG" ]; then
                BASE_PY="$(command -v "$cand_py" 2>/dev/null || echo "$cand_py")"
                break
            fi
        done
        if [ -z "$BASE_PY" ]; then
            echo "ERROR: No local python3 matches cached wheel ABI ($WHEEL_TAG) in $WHEELS_DIR." >&2
            exit 2
        fi
        echo "Using base Python for venv: $BASE_PY ($("$BASE_PY" --version 2>&1))"
        rm -rf "$VENV_DIR"
        "$BASE_PY" -m venv "$VENV_DIR"
        "$VENV_DIR/bin/python3" -m pip install --no-index --find-links="$WHEELS_DIR" \
            torch torchvision numpy scipy Pillow opencv-python-headless matplotlib tqdm pyyaml timm safetensors
    fi
    PYTHON="$VENV_DIR/bin/python3"
fi

if [ -z "${PYTHON:-}" ]; then
    if [ -x "$VENV_DIR/bin/python3" ]; then
        PYTHON="$VENV_DIR/bin/python3"
    elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python3" ]; then
        PYTHON="${CONDA_PREFIX}/bin/python3"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python3" ]; then
        PYTHON="${VIRTUAL_ENV}/bin/python3"
    else
        PYTHON="$(command -v python3)"
    fi
fi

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

if [ -f "$REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors" ]; then
    export A2_PRETRAINED_CONVNEXT="${A2_PRETRAINED_CONVNEXT:-$REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors}"
fi
if [ -d "$HF_HOME/hub" ] && ls "$HF_HOME/hub" 2>/dev/null | grep -qi "convnext_pico"; then
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export TIMM_USE_HF_OFFLINE="${TIMM_USE_HF_OFFLINE:-1}"
fi

if [ "$DEVICE" = "cpu" ]; then
    NGPUS=0
    GPU_VRAM_GIB=0
else
    NGPUS="$("$PYTHON" -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
    GPU_VRAM_GIB="$("$PYTHON" -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 0)')"
fi

if [ "$DEVICE" = "auto" ] && [ "$NGPUS" -lt 1 ]; then
    echo "ERROR: No CUDA device is visible in this job; refusing to run the training pipeline on CPU." >&2
    exit 2
fi

TOTAL_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 4)}"
if [ -z "$WORKERS" ]; then
    if [ "$NGPUS" -gt 0 ]; then
        WORKERS=$(( (TOTAL_CPUS - 1) / NGPUS ))
        [ "$WORKERS" -lt 2 ] && WORKERS=2
        [ "$WORKERS" -gt 6 ] && WORKERS=6
    else
        WORKERS=2
    fi
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export OPENCV_LOG_LEVEL="${OPENCV_LOG_LEVEL:-ERROR}"

echo "============================================================"
echo "HPC Single-Job Pipeline Start: $(date)"
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID:-${PBS_JOBID:-local}} | QOS: ${SLURM_JOB_QOS:-default}"
echo "Repo: $REPO_ROOT"
echo "Python: $PYTHON"
echo "Allocated GPUs: $NGPUS (VRAM0~${GPU_VRAM_GIB}GiB) | CPUs: $TOTAL_CPUS | Workers/rank: $WORKERS | OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "Local ConvNeXt Weights: ${A2_PRETRAINED_CONVNEXT:-none}"
echo "Config: epochs=$EPOCHS batch=$BATCH effective_batch=$EFFECTIVE_BATCH tiles=$TILES_DIR"
[ -n "$BACKUP_DIR" ] && echo "Home Backup Dir: $BACKUP_DIR"
echo "============================================================"

"$PYTHON" - <<'EOF'
import torch
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name} ({p.total_memory / 1024**3:.1f} GiB, sm_{p.major}{p.minor})")
else:
    print("  Running on CPU")
EOF

backup_file() {
    local src="$1"
    local sub="${2:-}"
    if [ -n "$BACKUP_DIR" ] && [ -e "$src" ]; then
        local dst="$BACKUP_DIR"
        [ -n "$sub" ] && dst="$BACKUP_DIR/$sub"
        mkdir -p "$dst"
        if [ -d "$src" ]; then
            cp -rf "$src" "$dst/" || true
        else
            local base
            base="$(basename "$src")"
            local tmp="$dst/.${base}.tmp.$$"
            cp -f "$src" "$tmp" && mv -f "$tmp" "$dst/$base" || rm -f "$tmp"
        fi
    fi
}

restore_run_artifacts_from_backup() {
    local rname="$1"
    [ -z "$BACKUP_DIR" ] && return 0
    local bckpt="$BACKUP_DIR/checkpoints"
    [ -d "$bckpt" ] || return 0
    mkdir -p "$OUT_DIR"
    local fname
    for fname in "latest_${rname}.ckpt" "best_${rname}.ckpt" "${rname}_history.json" "${rname}_stats.json"; do
        local local_f="$OUT_DIR/$fname"
        local bak_f="$bckpt/$fname"
        [ -f "$bak_f" ] || continue
        local need_restore=0
        if [ ! -f "$local_f" ]; then
            need_restore=1
        elif [[ "$fname" == *.ckpt ]]; then
            "$PYTHON" -c 'import sys, torch; torch.load(sys.argv[1], map_location="cpu", weights_only=False)' "$local_f" >/dev/null 2>&1 || need_restore=1
        elif [[ "$fname" == *.json ]]; then
            "$PYTHON" -c 'import json, sys; json.loads(open(sys.argv[1]).read())' "$local_f" >/dev/null 2>&1 || need_restore=1
        fi
        # The local filesystem can survive a preemption while the Home mirror has
        # a newer epoch. Prefer the most advanced valid copy, not merely any local file.
        if [ "$need_restore" = "0" ]; then
            if [[ "$fname" == *.ckpt || "$fname" == *_history.json || "$fname" == *_stats.json ]]; then
                if "$PYTHON" - "$local_f" "$bak_f" <<'PY'
import json, sys, torch
from pathlib import Path
def progress(path):
    p = Path(path)
    if p.suffix == ".ckpt":
        row = torch.load(p, map_location="cpu", weights_only=False)
        return int(row.get("epoch", row.get("best_epoch", 0)))
    row = json.loads(p.read_text())
    if isinstance(row, list):
        return max((int(x.get("epoch", 0)) for x in row if isinstance(x, dict)), default=0)
    return int(row.get("best_epoch", 0))
try:
    raise SystemExit(0 if progress(sys.argv[2]) > progress(sys.argv[1]) else 1)
except Exception:
    raise SystemExit(1)
PY
                then
                    need_restore=1
                fi
            fi
        fi
        if [ "$need_restore" = "1" ]; then
            echo "[Recover] Restoring $fname from $bak_f -> $local_f"
            cp -f "$bak_f" "$local_f.tmp" && mv -f "$local_f.tmp" "$local_f"
        fi
    done
}

backup_progress_on_failure() {
    local status=$?
    set +e
    if [ "$status" -ne 0 ] && [ -n "$BACKUP_DIR" ]; then
        echo "[Trap] Preserving progress after non-zero exit ($status) -> $BACKUP_DIR"
        for item in "$OUT_DIR"/latest_*.ckpt "$OUT_DIR"/best_run*.ckpt "$OUT_DIR"/best_semantic.ckpt "$OUT_DIR"/best_instance.ckpt "$OUT_DIR"/*_history.json "$OUT_DIR"/*_stats.json; do
            [ -e "$item" ] && backup_file "$item" "checkpoints"
        done
        [ -f "$STATS_DIR/semantic_stats.json" ] && backup_file "$STATS_DIR/semantic_stats.json"
        [ -f "$STATS_DIR/instance_stats.json" ] && backup_file "$STATS_DIR/instance_stats.json"
        [ -d "$RESULTS_DIR" ] && backup_file "$RESULTS_DIR"
        [ -f "$ARCHIVE_PATH" ] && backup_file "$ARCHIVE_PATH"
    fi
    return "$status"
}
trap backup_progress_on_failure EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Fail before tile preparation if the required ImageNet initialization is unavailable.
# This CPU-only check avoids spending the allocation on preprocessing before a known load failure.
if [ "$PRETRAINED" = "1" ]; then
    echo "=== Checking ConvNeXt-Pico ImageNet initialization (CPU preflight) ==="
    "$PYTHON" - <<'EOF'
from src.models.backbone import ConvNeXtPicoBackbone
backbone = ConvNeXtPicoBackbone(pretrained=True, use_detail_stem=False)
if not backbone.pretrained_loaded:
    raise SystemExit("ImageNet ConvNeXt-Pico weights did not load; cache them with hpc_prepare_env.sh --cache-backbone or restore Hub access.")
print(f"[OK] Pretrained ConvNeXt-Pico loaded: {backbone.pretrained_variant} ({backbone.pretrained_tensors_matched} tensors)")
EOF
fi

# 1. Stage E0: Source Tile Preparation (idempotent unless --force-prep)
if [ "$FORCE_PREP" = "1" ] || [ ! -f "$TILES_DIR/manifest.json" ] || [ ! -f "$TILES_DIR/train.json" ] || [ ! -f "$TILES_DIR/val.json" ]; then
    echo ""
    echo "=== [Step 1/8] Building Stratified 1024x1024 Source Tiles ==="
    bash "$REPO_ROOT/scripts/run_step1_kaggle.sh" \
        --handoff "$HANDOFF_DIR" \
        --graphpcb "$GRAPHPCB_DIR" \
        --out "$TILES_DIR"
else
    echo ""
    echo "=== [Step 1/8] Reusing Existing Source Tiles at $TILES_DIR ==="
fi

echo "=== Verifying prepared source tiles before any run starts ==="
"$PYTHON" - "$TILES_DIR" "$ALLOW_UNVERIFIED" <<'EOF'
import sys
from src.config import load_config, validate_source_only_tiles
validate_source_only_tiles(sys.argv[1], cfg=load_config(), allow_unverified=(sys.argv[2] == "1"))
print("[OK] Source tile manifest, records, domains, groups, files, and required label coverage verified.")
EOF

# 2. Smoke Check & Optional Stage E1 Gate
echo ""
echo "=== [Step 2/8] Smoke Check & Budget Audit ==="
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
    "$PYTHON" - "$OUT_DIR" "$rname" "$EPOCHS" "$TILES_DIR" <<'EOF'
import json, subprocess, sys, torch
from pathlib import Path
from src.config import source_tiles_fingerprint
out_dir, name, target_ep, tiles_dir = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
best = out_dir / f"best_{name}.ckpt"
stats = out_dir / f"{name}_stats.json"
hist = out_dir / f"{name}_history.json"
if not (best.is_file() and stats.is_file() and hist.is_file()):
    sys.exit(1)
try:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        revision = None
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    summary = json.loads(stats.read_text())
    fingerprint = source_tiles_fingerprint(tiles_dir)
    if ckpt.get("run_name") != name or ckpt.get("source_tiles_fingerprint") != fingerprint:
        sys.exit(1)
    if summary.get("run_name") != name or summary.get("source_tiles_fingerprint") != fingerprint:
        sys.exit(1)
    if revision is not None and ckpt.get("code_revision") not in (None, "unknown", revision):
        print(f"[INFO] Completed {name} matches source tiles (git revision {ckpt.get('code_revision')} -> {revision}).", file=sys.stderr)
    rows = json.loads(hist.read_text())
    max_ep = max((int(r.get("epoch", 0)) for r in rows if isinstance(r, dict)), default=0)
except Exception:
    sys.exit(1)
sys.exit(0 if max_ep >= target_ep else 1)
EOF
}

stats_are_calibrated() {
    local rname="$1"
    [ "$FORCE_RETRAIN" = "1" ] && return 1
    "$PYTHON" - "$OUT_DIR" "$rname" "$TILES_DIR" <<'EOF'
import json, sys, torch
from pathlib import Path
from src.config import source_tiles_fingerprint
out_dir, name, tiles_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
stats = out_dir / f"{name}_stats.json"
best = out_dir / f"best_{name}.ckpt"
if not (stats.is_file() and best.is_file()):
    sys.exit(1)
try:
    row = json.loads(stats.read_text())
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    fp = source_tiles_fingerprint(tiles_dir)
    if row.get("calibrated") is not True:
        sys.exit(1)
    if row.get("source_tiles_fingerprint") != fp or row.get("run_name") != name:
        sys.exit(1)
    if int(row.get("best_epoch", -1)) != int(ckpt.get("epoch", -2)):
        sys.exit(1)
except Exception:
    sys.exit(1)
sys.exit(0)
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
    local latest_ckpt="$OUT_DIR/latest_${run_name}.ckpt"
    if [ "$FORCE_RETRAIN" != "1" ] && [ -f "$latest_ckpt" ]; then
        if "$PYTHON" - "$latest_ckpt" "$run_name" "$run_id" "$TILES_DIR" <<'EOF'
import subprocess, sys, torch
from pathlib import Path
from src.config import source_tiles_fingerprint
path, expected_name, expected_run = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
try:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
except Exception:
    raise SystemExit(1)
if ckpt.get("run_name") != expected_name or int(ckpt.get("run_id", -1)) != expected_run:
    raise SystemExit(1)
if ckpt.get("source_tiles_fingerprint") != source_tiles_fingerprint(sys.argv[4]):
    raise SystemExit(1)
EOF
        then
            resume_args=(--resume "$latest_ckpt")
        else
            echo "Ignoring stale/incompatible $latest_ckpt; starting $run_name from scratch."
        fi
    fi
    local backup_args=()
    if [ -n "$BACKUP_DIR" ]; then
        backup_args=(--backup-dir "$BACKUP_DIR/checkpoints" --backup-every "$BACKUP_EVERY")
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
            "${backup_args[@]}" \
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
            "${backup_args[@]}" \
            "${EXTRA_TRAIN_FLAGS[@]}"
    fi
}

run_stage() {
    local run_id="$1"
    local run_name="$2"
    echo ""
    echo "=== Training $run_name (Run $run_id, $EPOCHS epochs) ==="
    if [ "$FORCE_RETRAIN" != "1" ]; then
        restore_run_artifacts_from_backup "$run_name"
    fi
    if run_is_complete "$run_name"; then
        echo "$run_name already completed >= $EPOCHS epochs; skipping training."
    else
        launch_train "$run_id"
    fi
    if ! stats_are_calibrated "$run_name"; then
        echo "=== Calibrating Source-Val Stats for $run_name (--stats-only) ==="
        "$PYTHON" "$REPO_ROOT/scripts/calibrate_and_eval.py" \
            --checkpoint "$OUT_DIR/best_${run_name}.ckpt" \
            --tiles-dir "$TILES_DIR" \
            --device "$DEVICE" \
            --batch-size "$BATCH" \
            --stats-only \
            --out-run-stats "$OUT_DIR/${run_name}_stats.json" \
            "${EXTRA_CAL_FLAGS[@]}"
    fi
    backup_file "$OUT_DIR/best_${run_name}.ckpt" "checkpoints"
    backup_file "$OUT_DIR/${run_name}_stats.json" "checkpoints"
    backup_file "$OUT_DIR/${run_name}_history.json" "checkpoints"
}

for rid in $RUNS; do
    case "$rid" in
        1) run_stage 1 "run1_vanilla" ;;
        2) run_stage 2 "run2_ablate_static_query" ;;
        3) run_stage 3 "run3_full" ;;
        *) echo "ERROR: Unsupported run id in --runs: $rid (expected subset of '1 2 3')" >&2; exit 2 ;;
    esac
done

# 6. Winner Selection + Source-Val Threshold Calibration + Standalone Parity Verification
echo ""
echo "=== [Step 6/8] Winner Selection, Threshold Calibration & Standalone Verify ==="
FINAL_STAGE_SECONDS_START=$SECONDS
WINNER_CKPT="$("$PYTHON" - "$OUT_DIR" "$TILES_DIR" "$ALLOW_UNVERIFIED" <<'EOF'
import json, sys
from pathlib import Path
from src.config import source_tiles_fingerprint
out_dir, tiles_dir, allow_unv = Path(sys.argv[1]), Path(sys.argv[2]), (sys.argv[3] == "1")
fp = source_tiles_fingerprint(tiles_dir) if (tiles_dir / "manifest.json").is_file() else None
cands = [
    (out_dir / "run1_vanilla_stats.json", out_dir / "best_run1_vanilla.ckpt"),
    (out_dir / "run2_ablate_static_query_stats.json", out_dir / "best_run2_ablate_static_query.ckpt"),
    (out_dir / "run3_full_stats.json", out_dir / "best_run3_full.ckpt"),
]
best_u, best_c = -1.0, None
for sp, cp in cands:
    if sp.is_file() and cp.is_file():
        row = json.loads(sp.read_text())
        if row.get("run_name") != cp.name.removeprefix("best_").removesuffix(".ckpt"):
            continue
        if (not allow_unv) and fp is not None and row.get("source_tiles_fingerprint") != fp:
            continue
        u = float(row["val_metrics"]["utility_joint"])
        if u > best_u:
            best_u, best_c = u, str(cp)
if best_c is None:
    raise SystemExit("No complete Run 1/2/3 summaries matching the prepared tiles are available for winner selection.")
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

# 7. Plot All Quantitative & Ablation Curves (clean stale plots first)
echo ""
echo "=== [Step 7/8] Generating Plots ==="
mkdir -p "$RESULTS_DIR/plots"
find "$RESULTS_DIR/plots" -maxdepth 1 -type f ! -name '.gitkeep' -delete
PLOT_RUN_ARGS=()
for pf in \
    "$OUT_DIR/run0_asgt1_stats.json" \
    "$OUT_DIR/run1_vanilla_history.json" "$OUT_DIR/run1_vanilla_stats.json" \
    "$OUT_DIR/run2_ablate_static_query_history.json" "$OUT_DIR/run2_ablate_static_query_stats.json" \
    "$OUT_DIR/run3_full_history.json" "$OUT_DIR/run3_full_stats.json"
do
    [ -f "$pf" ] && PLOT_RUN_ARGS+=("$pf")
done
"$PYTHON" "$REPO_ROOT/scripts/plot_results.py" \
    --runs "${PLOT_RUN_ARGS[@]}" \
    --threshold-data "$STATS_DIR/semantic_stats.json" "$STATS_DIR/instance_stats.json" \
    --class-data "$STATS_DIR/semantic_stats.json" "$STATS_DIR/instance_stats.json" \
    --out "$RESULTS_DIR/plots"

# 8. Standalone Q1 & Q2 Unlabeled DSLR Inference + Grad-CAM + Deliverables Bundle
echo ""
echo "=== [Step 8/8] Running Standalone DSLR Inference & Grad-CAM ==="
if [ "$RUN_DSLR_INFERENCE" = "1" ]; then
mkdir -p "$RESULTS_DIR/semantic" "$RESULTS_DIR/instance"
find "$RESULTS_DIR/semantic" -maxdepth 1 -type f ! -name '.gitkeep' -delete
find "$RESULTS_DIR/instance" -maxdepth 1 -type f ! -name '.gitkeep' -delete
EXTRA_INF_ARGS=()
[ -n "$CROP_SIZE" ] && EXTRA_INF_ARGS+=(--tile-size "$CROP_SIZE" --stride "$(( CROP_SIZE * 3 / 4 ))")
EXTRA_INST_ARGS=()
[ -n "$MIN_GRADCAM" ] && EXTRA_INST_ARGS+=(--min-gradcam "$MIN_GRADCAM")

bash "$REPO_ROOT/run_semantic.sh" "$DSLR_DIR" "$RESULTS_DIR/semantic" \
    --checkpoint "$OUT_DIR/best_semantic.ckpt" --gradcam --device "$DEVICE" "${EXTRA_INF_ARGS[@]}"

bash "$REPO_ROOT/run_instance.sh" "$DSLR_DIR" "$RESULTS_DIR/instance" \
    --checkpoint "$OUT_DIR/best_instance.ckpt" --gradcam --device "$DEVICE" "${EXTRA_INF_ARGS[@]}" "${EXTRA_INST_ARGS[@]}"

else
    echo "Skipping target DSLR inference by explicit request."
fi
echo ""
echo "Calibration, export verification, plotting, and DSLR inference elapsed: $((SECONDS - FINAL_STAGE_SECONDS_START)) seconds."
echo "=== Packaging Final Deliverables Archive ==="
PKG_ITEMS=()
for cand in \
    "$OUT_DIR"/best_run*.ckpt \
    "$OUT_DIR"/best_semantic.ckpt \
    "$OUT_DIR"/best_instance.ckpt \
    "$OUT_DIR"/*_stats.json \
    "$OUT_DIR"/*_history.json \
    "$STATS_DIR/semantic_stats.json" \
    "$STATS_DIR/instance_stats.json" \
    "$RESULTS_DIR"
do
    [ -e "$cand" ] && PKG_ITEMS+=("$cand")
done
ARCHIVE_TMP="${ARCHIVE_PATH}.tmp"
tar -czvf "$ARCHIVE_TMP" "${PKG_ITEMS[@]}"
mv -f "$ARCHIVE_TMP" "$ARCHIVE_PATH"

if [ -n "$BACKUP_DIR" ]; then
    backup_file "$OUT_DIR/best_semantic.ckpt" "checkpoints"
    backup_file "$OUT_DIR/best_instance.ckpt" "checkpoints"
    for ritem in "$OUT_DIR"/best_run*.ckpt "$OUT_DIR"/*_stats.json "$OUT_DIR"/*_history.json; do
        [ -e "$ritem" ] && backup_file "$ritem" "checkpoints"
    done
    backup_file "$STATS_DIR/semantic_stats.json"
    backup_file "$STATS_DIR/instance_stats.json"
    backup_file "$RESULTS_DIR"
    backup_file "$ARCHIVE_PATH"
    echo "Backed up final deliverables to Home: $BACKUP_DIR"
fi

ls -lh "$ARCHIVE_PATH" "$OUT_DIR"/best_*.ckpt
echo "=== HPC Single-Job Pipeline Complete: $(date) ==="
