#!/usr/bin/env bash
# Stage 1 / E0: Build stratified 1024x1024 source tiles directly from Handoff + GraphPCB
set -e
PYTHON="${PYTHON:-python3}"
REPO_ROOT="$(dirname "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")"
cd "$REPO_ROOT"

HANDOFF_DIR="${HANDOFF_DIR:-Handoff Folder}"
GRAPHPCB_ARG="${GRAPHPCB_DIR:-auto}"
OUT_DIR="${OUT_DIR:-data/prepared_tiles_v2}"
SEED="${SEED:-42}"
TILE="${TILE:-1024}"
OVERLAP="${OVERLAP:-256}"
TARGET_VAL_BOARDS="${TARGET_VAL_BOARDS:-21}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --handoff)           HANDOFF_DIR="$2";       shift 2 ;;
        --graphpcb)          GRAPHPCB_ARG="$2";      shift 2 ;;
        --out)               OUT_DIR="$2";           shift 2 ;;
        --seed)              SEED="$2";              shift 2 ;;
        --tile)              TILE="$2";              shift 2 ;;
        --overlap)           OVERLAP="$2";           shift 2 ;;
        --target-val-boards) TARGET_VAL_BOARDS="$2"; shift 2 ;;
        *)                   EXTRA_ARGS+=("$1");     shift ;;
    esac
done

GRAPHPCB_RESOLVED="$($PYTHON - "$GRAPHPCB_ARG" <<'EOF'
import sys
from src.semantic.prepare_source import resolve_graphpcb_dir
print(resolve_graphpcb_dir(sys.argv[1]))
EOF
)"

echo "Using Handoff:  $HANDOFF_DIR"
echo "Using GraphPCB: $GRAPHPCB_RESOLVED"
$PYTHON -u src/semantic/prepare_source.py \
    --handoff "$HANDOFF_DIR" \
    --graphpcb "$GRAPHPCB_RESOLVED" \
    --out "$OUT_DIR" \
    --seed "$SEED" \
    --tile "$TILE" \
    --overlap "$OVERLAP" \
    --target-val-boards "$TARGET_VAL_BOARDS" \
    "${EXTRA_ARGS[@]}"
