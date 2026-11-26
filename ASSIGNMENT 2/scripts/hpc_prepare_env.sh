#!/usr/bin/env bash
# hpc_prepare_env.sh — Run inside an interactive Slurm allocation before sbatch.
# Follow the cluster policy: do not install packages or run setup workloads on the login node.
# Verifies/installs Python deps, caches ConvNeXt-Pico weights for offline compute nodes,
# records the exact Python interpreter path, and checks Handoff + GraphPCB + DSLR paths.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python3" ]; then
        PYTHON="${CONDA_PREFIX}/bin/python3"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python3" ]; then
        PYTHON="${VIRTUAL_ENV}/bin/python3"
    elif [ -x "$REPO_ROOT/.venv/bin/python3" ]; then
        PYTHON="$REPO_ROOT/.venv/bin/python3"
    else
        PYTHON="$(command -v python3)"
    fi
fi

INSTALL_DEPS=0
DOWNLOAD_GRAPHPCB=0
HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_ARG="${GRAPHPCB_DIR:-auto}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-deps)      INSTALL_DEPS=1;      shift ;;
        --download-graphpcb) DOWNLOAD_GRAPHPCB=1; shift ;;
        --handoff)           HANDOFF_DIR="$2";    shift 2 ;;
        --graphpcb)          GRAPHPCB_ARG="$2";   shift 2 ;;
        --python)            PYTHON="$2";         shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/hpc_prepare_env.sh [--install-deps] [--download-graphpcb] [--handoff DIR] [--graphpcb DIR] [--python PATH]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$REPO_ROOT/.cache/hf" "$REPO_ROOT/.cache/torch" "$REPO_ROOT/.cache/mpl"
printf '%s\n' "$PYTHON" > "$REPO_ROOT/.cache/hpc_python"

export HF_HOME="$REPO_ROOT/.cache/hf"
export TORCH_HOME="$REPO_ROOT/.cache/torch"
export TIMM_CACHE_DIR="$REPO_ROOT/.cache/hf"
export MPLCONFIGDIR="$REPO_ROOT/.cache/mpl"
export HPC_DOWNLOAD_GRAPHPCB="$DOWNLOAD_GRAPHPCB"

echo "=== [HPC Setup] Repo: $REPO_ROOT ==="
echo "Python: $PYTHON"

if [ "$INSTALL_DEPS" = "1" ]; then
    "$PYTHON" -m pip install -q -r "$REPO_ROOT/requirements.txt"
fi

"$PYTHON" - <<'EOF'
import importlib, os, sys
missing = []
modules = ["torch", "torchvision", "numpy", "scipy", "PIL", "cv2", "matplotlib", "yaml", "tqdm", "timm"]
if os.environ.get("HPC_DOWNLOAD_GRAPHPCB") == "1":
    modules.append("kagglehub")
for mod in modules:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(mod)
if missing:
    print("MISSING_MODULES:", ", ".join(missing), file=sys.stderr)
    print("Activate your PyTorch environment or re-run with `--install-deps`.", file=sys.stderr)
    sys.exit(1)
import torch
print(f"PyTorch {torch.__version__} | CUDA compiled={torch.version.cuda} | CUDA visible in this allocation={torch.cuda.is_available()}")
EOF

echo "=== [HPC Setup] Pre-caching ConvNeXt-Pico ImageNet-1K weights for offline compute nodes ==="
"$PYTHON" - <<'EOF'
import timm
m = timm.create_model("convnext_pico.d1_in1k", pretrained=True)
n_tensors = len(m.state_dict())
print(f"Cached convnext_pico.d1_in1k cleanly ({n_tensors} tensors).")
EOF

if [ "$DOWNLOAD_GRAPHPCB" = "1" ]; then
    echo "=== [HPC Setup] Downloading GraphPCB via kagglehub ==="
    "$PYTHON" - <<'EOF'
from pathlib import Path
import os, kagglehub
p = Path(kagglehub.dataset_download("irislan/graphpcb"))
cand = p / "GraphPCB" if (p / "GraphPCB").is_dir() else p
dst = Path("data/GraphPCB")
dst.parent.mkdir(parents=True, exist_ok=True)
if not dst.exists():
    os.symlink(cand, dst)
print(f"GraphPCB ready at: {cand} (linked at {dst})")
EOF
fi

echo "=== [HPC Setup] Checking Datasets ==="
OK=1
if [ -d "$HANDOFF_DIR/graphf_labels_only" ] && [ -d "$HANDOFF_DIR/graphw_sam_final" ]; then
    echo "[OK] Handoff Folder: $HANDOFF_DIR"
else
    echo "[MISSING] Handoff Folder not found at: $HANDOFF_DIR"
    echo "  Copy from your PC: rsync -avhP \"ASSIGNMENT 2/Handoff Folder\" <user>@<hpc>:\"<remote>/ASSIGNMENT 2/\""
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
    echo "[MISSING] GraphPCB not found (checked GRAPHPCB_DIR='$GRAPHPCB_ARG', data/GraphPCB, cache)."
    echo "  Either re-run with \`--download-graphpcb\` or copy from your PC:"
    echo "  rsync -avhPL \"ASSIGNMENT 2/data/GraphPCB\" <user>@<hpc>:\"<remote>/ASSIGNMENT 2/data/\""
    OK=0
fi

if [ -d "$REPO_ROOT/data/pcb_dslr_samples" ] && [ "$(ls -1 "$REPO_ROOT/data/pcb_dslr_samples" | wc -l)" -ge 3 ]; then
    echo "[OK] DSLR samples: $REPO_ROOT/data/pcb_dslr_samples"
else
    echo "[WARN] data/pcb_dslr_samples has <3 images (check DSLR inference folder before submitting)."
fi

if [ "$OK" = "1" ]; then
    echo ""
    echo "Input/cache checks complete. Before sbatch, confirm the site's GPU partition/GRES and walltime with sinfo."
    echo "Then submit scripts/hpc_train_all.sh with the resources allowed by this cluster."
else
    echo ""
    echo "Cache setup complete, but copy the [MISSING] dataset folder(s) above before running sbatch."
    exit 1
fi
