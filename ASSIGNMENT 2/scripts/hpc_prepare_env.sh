#!/usr/bin/env bash
# hpc_prepare_env.sh — Run in an interactive Slurm allocation (or locally for --download-wheels)
# to stage offline cp311/cu128 wheels, cache weights, or verify dataset paths.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [ -f /etc/profile.d/modules.sh ]; then
    set +u
    source /etc/profile.d/modules.sh >/dev/null 2>&1 || true
    set -u
fi

if [ -z "${PYTHON:-}" ]; then
    for cand_py in /usr/bin/python3.11 /usr/bin/python3.10 python3.11 python3.10 /usr/bin/python3 "$(command -v python3)"; do
        [ -n "$cand_py" ] || continue
        if [ -x "$cand_py" ] || command -v "$cand_py" >/dev/null 2>&1; then
            if "$cand_py" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; then
                PYTHON="$cand_py"
                break
            fi
        fi
    done
    PYTHON="${PYTHON:-$(command -v python3)}"
fi
INSTALL_DEPS=0
DOWNLOAD_WHEELS=0
CACHE_BACKBONE=0
HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_ARG="${GRAPHPCB_DIR:-auto}"
WHEELS_DIR="${WHEELS_DIR:-$REPO_ROOT/.cache/wheels}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.9.1+cu128}"
TORCHVISION_SPEC="${TORCHVISION_SPEC:-torchvision==0.24.1+cu128}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-deps)      INSTALL_DEPS=1;      shift ;;
        --download-wheels)   DOWNLOAD_WHEELS=1;   shift ;;
        --cache-backbone)    CACHE_BACKBONE=1;    shift ;;
        --handoff)           HANDOFF_DIR="$2";    shift 2 ;;
        --graphpcb)          GRAPHPCB_ARG="$2";   shift 2 ;;
        --wheels-dir)        WHEELS_DIR="$2";     shift 2 ;;
        --torch-index)       TORCH_INDEX_URL="$2"; shift 2 ;;
        --python)            PYTHON="$2";         shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/hpc_prepare_env.sh [--download-wheels] [--install-deps] [--cache-backbone] [--handoff DIR] [--graphpcb DIR]"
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
    PY_VER_SHORT="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    PY_ABI_TAG="$("$PYTHON" -c 'import sys; print(f"cp{sys.version_info[0]}{sys.version_info[1]}")')"
    "$PYTHON" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), f"Expected Python 3.10-3.12, found {sys.version.split()[0]}."'
    echo "=== [HPC Setup] Downloading prebuilt $PY_ABI_TAG (manylinux<=2_28_x86_64 / cu128) wheels into $WHEELS_DIR ==="
    "$PYTHON" -m pip download \
        --dest "$WHEELS_DIR" \
        --only-binary=:all: \
        --platform manylinux_2_28_x86_64 \
        --platform manylinux_2_27_x86_64 \
        --platform manylinux_2_24_x86_64 \
        --platform manylinux_2_17_x86_64 \
        --platform manylinux2014_x86_64 \
        --platform manylinux2010_x86_64 \
        --python-version "$PY_VER_SHORT" \
        --implementation cp \
        --abi "$PY_ABI_TAG" \
        --index-url "$TORCH_INDEX_URL" \
        --extra-index-url https://pypi.org/simple \
        "$TORCH_SPEC" "$TORCHVISION_SPEC" \
        "numpy>=1.26,<2.3" "scipy>=1.11" "Pillow>=10" \
        "opencv-python-headless>=4.8" "matplotlib>=3.8" \
        "tqdm>=4.65" "pyyaml>=6.0" "timm>=0.9.12" "safetensors>=0.4"
    echo "Wheels downloaded -> $(ls -1 "$WHEELS_DIR" | wc -l) files ($(du -sh "$WHEELS_DIR" | cut -f1))."
fi

if [ "$INSTALL_DEPS" = "1" ]; then
    "$PYTHON" -m pip install -q -r "$REPO_ROOT/requirements.txt"
fi

if [ "$CACHE_BACKBONE" = "1" ]; then
    WEIGHTS_PATH="$REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors"
    mkdir -p "$(dirname "$WEIGHTS_PATH")"
    "$PYTHON" - "$WEIGHTS_PATH" <<'EOF'
import sys
import timm
from safetensors.torch import save_file

path = sys.argv[1]
model = timm.create_model("convnext_pico.d1_in1k", pretrained=True)
state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
save_file(state, path)
print(f"Cached ImageNet-1K ConvNeXt-Pico weights -> {path}")
EOF
fi

if [ -f "$REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors" ]; then
    echo "[OK] Local offline ConvNeXt-Pico weights found: $REPO_ROOT/.cache/convnext_pico.d1_in1k.safetensors"
else
    echo "[WARN] Local ConvNeXt-Pico cache missing; the training job needs working HuggingFace Hub access or --cache-backbone here."
fi

echo "=== [HPC Setup] Checking Datasets ==="
OK=1
if [ -d "$HANDOFF_DIR/graphf_labels_only" ] && [ -d "$HANDOFF_DIR/graphw_sam_final" ]; then
    echo "[OK] Handoff Folder: $HANDOFF_DIR"
else
    echo "[MISSING] Handoff Folder not found at: $HANDOFF_DIR"
    OK=0
fi

GRAPHPCB_PATH=""
if [ "$GRAPHPCB_ARG" != "auto" ] && [ "$GRAPHPCB_ARG" != "data/GraphPCB" ] \
    && [ -d "$GRAPHPCB_ARG/Graph-F/image_dir" ] && [ -d "$GRAPHPCB_ARG/Graph-W/image_dir" ]; then
    GRAPHPCB_PATH="$(cd "$GRAPHPCB_ARG" && pwd)"
elif [ -d "$REPO_ROOT/data/GraphPCB/Graph-F/image_dir" ] && [ -d "$REPO_ROOT/data/GraphPCB/Graph-W/image_dir" ]; then
    GRAPHPCB_PATH="$REPO_ROOT/data/GraphPCB"
elif [ -d "$REPO_ROOT/GraphPCB/Graph-F/image_dir" ] && [ -d "$REPO_ROOT/GraphPCB/Graph-W/image_dir" ]; then
    GRAPHPCB_PATH="$REPO_ROOT/GraphPCB"
fi
if [ -n "$GRAPHPCB_PATH" ]; then
    echo "[OK] GraphPCB: $GRAPHPCB_PATH"
elif [ -L "$REPO_ROOT/data/GraphPCB" ] && [ ! -e "$REPO_ROOT/data/GraphPCB" ]; then
    echo "[MISSING] data/GraphPCB is a broken local symlink ($(readlink "$REPO_ROOT/data/GraphPCB")). Copy GraphPCB into data/GraphPCB or pass --graphpcb /path/to/GraphPCB."
    OK=0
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
