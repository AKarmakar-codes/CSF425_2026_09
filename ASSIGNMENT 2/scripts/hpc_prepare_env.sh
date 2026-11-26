#!/usr/bin/env bash
# hpc_prepare_env.sh — Login-node setup helper before submitting hpc_train_all.sh.
# Supports both online cache prep and Sharanga offline wheel downloading (--download-wheels),
# without compiling or installing heavy packages directly on the login node.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v python3 >/dev/null 2>&1 || ! python3 -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
    if command -v module >/dev/null 2>&1 || type module >/dev/null 2>&1; then
        module load python-3.10.8-gcc-11.2.0-dlcmq7k >/dev/null 2>&1 || true
    fi
fi

PYTHON="${PYTHON:-$(command -v python3)}"
INSTALL_DEPS=0
DOWNLOAD_WHEELS=0
DOWNLOAD_GRAPHPCB=0
HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_ARG="${GRAPHPCB_DIR:-auto}"
WHEELS_DIR="${WHEELS_DIR:-$REPO_ROOT/.cache/wheels}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-deps)      INSTALL_DEPS=1;      shift ;;
        --download-wheels)   DOWNLOAD_WHEELS=1;   shift ;;
        --download-graphpcb) DOWNLOAD_GRAPHPCB=1; shift ;;
        --handoff)           HANDOFF_DIR="$2";    shift 2 ;;
        --graphpcb)          GRAPHPCB_ARG="$2";   shift 2 ;;
        --wheels-dir)        WHEELS_DIR="$2";     shift 2 ;;
        --torch-index)       TORCH_INDEX_URL="$2"; shift 2 ;;
        --python)            PYTHON="$2";         shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/hpc_prepare_env.sh [--download-wheels] [--install-deps] [--download-graphpcb] [--handoff DIR] [--graphpcb DIR]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$REPO_ROOT/.cache/hf" "$REPO_ROOT/.cache/torch" "$REPO_ROOT/.cache/mpl" "$WHEELS_DIR"
export HF_HOME="$REPO_ROOT/.cache/hf"
export TORCH_HOME="$REPO_ROOT/.cache/torch"
export TIMM_CACHE_DIR="$HF_HOME"
export MPLCONFIGDIR="$REPO_ROOT/.cache/mpl"

echo "=== [HPC Setup] Repo: $REPO_ROOT | Python: $PYTHON ==="
"$PYTHON" --version

if [ "$DOWNLOAD_WHEELS" = "1" ]; then
    echo "=== [HPC Setup] Downloading prebuilt cp310 wheels into $WHEELS_DIR (for offline compute node) ==="
    DL_VENV="$REPO_ROOT/.cache/dl_venv"
    if [ ! -x "$DL_VENV/bin/python3" ]; then
        "$PYTHON" -m venv "$DL_VENV"
        "$DL_VENV/bin/python3" -m pip install -q --upgrade pip
    fi
    "$DL_VENV/bin/python3" -m pip download \
        --dest "$WHEELS_DIR" \
        --only-binary=:all: \
        --extra-index-url "$TORCH_INDEX_URL" \
        torch torchvision \
        "numpy>=1.26,<2.3" "scipy>=1.11" "Pillow>=10" \
        "opencv-python-headless>=4.8" "matplotlib>=3.8" \
        "tqdm>=4.65" "pyyaml>=6.0" "timm>=0.9.12" "safetensors>=0.4"
    echo "Wheels downloaded -> $(ls -1 "$WHEELS_DIR" | wc -l) files ($(du -sh "$WHEELS_DIR" | cut -f1))."
fi

if [ "$INSTALL_DEPS" = "1" ]; then
    "$PYTHON" -m pip install -q -r "$REPO_ROOT/requirements.txt"
fi

if [ -f "$REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors" ]; then
    echo "[OK] Local offline ConvNeXt-Pico weights found: $REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors"
else
    echo "[WARN] Local .cache/convnext_pico.d1_in1k.safetensors missing; compute node will try HuggingFace Hub."
fi

echo "=== [HPC Setup] Checking Datasets ==="
OK=1
if [ -d "$HANDOFF_DIR/graphf_labels_only" ] && [ -d "$HANDOFF_DIR/graphw_sam_final" ]; then
    echo "[OK] Handoff Folder: $HANDOFF_DIR"
else
    echo "[MISSING] Handoff Folder not found at: $HANDOFF_DIR"
    OK=0
fi

if GRAPHPCB_PATH="$("$PYTHON" - "$GRAPHPCB_ARG" <<'EOF' 2>/dev/null
import sys
from src.semantic.prepare_source import resolve_graphpcb_dir
print(resolve_graphpcb_dir(sys.argv[1]))
EOF
)"; then
    echo "[OK] GraphPCB: $GRAPHPCB_PATH"
else
    echo "[MISSING] GraphPCB not found (checked GRAPHPCB_DIR='$GRAPHPCB_ARG', data/GraphPCB)."
    OK=0
fi

if [ -d "$REPO_ROOT/data/pcb_dslr_samples" ] && [ "$(ls -1 "$REPO_ROOT/data/pcb_dslr_samples" | wc -l)" -ge 3 ]; then
    echo "[OK] DSLR samples: $REPO_ROOT/data/pcb_dslr_samples"
else
    echo "[WARN] data/pcb_dslr_samples has <3 images."
fi

if [ "$OK" != "1" ]; then
    exit 1
fi
echo "HPC preparation checks passed cleanly."
