#!/usr/bin/env bash
# Package Assignment II clean codebase for Kaggle upload
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

python3 - <<'EOF'
import os, zipfile
from pathlib import Path

zip_path = Path("CSF425_Assignment2_Code.zip")
if zip_path.exists():
    zip_path.unlink()

include_paths = [
    Path("src"),
    Path("scripts"),
    Path("data_mapping.json"),
    Path("config.yml"),
    Path("requirements.txt"),
    Path("complete_architecture_specification.md"),
    Path("inference_semantic.py"),
    Path("inference_instance.py"),
    Path("run_semantic.sh"),
    Path("run_instance.sh"),
]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in include_paths:
        if item.is_file():
            zf.write(item, item.name)
        elif item.is_dir():
            for root, dirs, files in os.walk(item):
                dirs[:] = [d for d in dirs if d != "__pycache__" and not d.startswith(".")]
                for f in files:
                    if not f.endswith(".pyc") and not f.startswith("."):
                        fp = Path(root) / f
                        zf.write(fp, fp.relative_to(item.parent).as_posix())
print(f"Packaged {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
EOF
