"""Single-Source-of-Truth YAML Configuration Loader & Zero-Shot Tile Validator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yml"
ALLOWED_SOURCE_DOMAINS = {"Graph-F", "Graph-W"}
FORBIDDEN_TARGET_TOKENS = ("dslr", "cvl", "pcb_dslr", "target", "pseudo")


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load `config.yml` as the single authoritative default source across scripts."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root structure in {path}")
    return data


def _check_domain_list(domains: Iterable[str], allowed: Set[str], context: str) -> None:
    for dom in domains:
        low = str(dom).strip().lower()
        if any(tok in low for tok in FORBIDDEN_TARGET_TOKENS):
            raise RuntimeError(
                f"Zero-shot violation in {context}: forbidden target/DSLR domain '{dom}' found."
            )
        if str(dom) not in allowed:
            raise RuntimeError(
                f"Source-only violation in {context}: domain '{dom}' not in allowed {sorted(allowed)}."
            )


def validate_source_only_tiles(
    tiles_dir: str | Path,
    cfg: Optional[Dict[str, Any]] = None,
    allow_unverified: bool = False,
) -> Dict[str, Any]:
    """Enforce source-only domains, ratio cap (r_i <= 1.5), and zero physical-board leakage."""
    root = Path(tiles_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        if allow_unverified:
            return {}
        raise FileNotFoundError(
            f"Missing tile manifest '{manifest_path}'. Build clean source tiles via `prepare_source.py` "
            "or explicitly pass `--allow-unverified-tiles` for synthetic dev tests."
        )

    manifest = json.loads(manifest_path.read_text())
    data_cfg = (cfg or {}).get("data", {})
    allowed = set(data_cfg.get("source_domains", ALLOWED_SOURCE_DOMAINS))
    max_ri = float(data_cfg.get("external_image_ratio_max", 1.5))

    if "r_i" in manifest and float(manifest["r_i"]) > max_ri:
        raise RuntimeError(
            f"External data ratio violation: manifest r_i={manifest['r_i']} > max allowed {max_ri}"
        )

    tr_groups = set(manifest.get("train_board_groups", []))
    va_groups = set(manifest.get("val_board_groups", []))
    overlap = tr_groups & va_groups
    if overlap:
        raise RuntimeError(
            f"Validation leakage detected in {manifest_path}: board groups in both splits: {sorted(overlap)[:5]}"
        )

    seen_domains: Set[str] = set()
    for split in ("train", "val"):
        rec_file = root / f"{split}.json"
        if not rec_file.is_file():
            continue
        recs: List[Dict[str, Any]] = json.loads(rec_file.read_text())
        for rec in recs:
            dom = rec.get("domain")
            if dom is None:
                if allow_unverified:
                    continue
                raise RuntimeError(
                    f"Source-only check failed in {rec_file}: tile '{rec.get('tile_id')}' missing 'domain'."
                )
            seen_domains.add(str(dom))

    if seen_domains:
        _check_domain_list(seen_domains, allowed, context=str(root))
    elif not allow_unverified:
        src_str = str(manifest.get("source", ""))
        if not any(d in src_str for d in allowed):
            raise RuntimeError(f"Unverified source description in {manifest_path}: '{src_str}'")

    return manifest
