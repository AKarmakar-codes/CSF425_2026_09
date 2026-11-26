"""Single-Source-of-Truth YAML Configuration Loader & Zero-Shot Tile Validator."""
from __future__ import annotations

import json
import hashlib
import math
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


def source_tiles_fingerprint(tiles_dir: str | Path) -> str:
    """Fingerprint the manifest and split records used to train/evaluate a checkpoint."""
    root = Path(tiles_dir)
    digest = hashlib.sha256()
    for name in ("manifest.json", "train.json", "val.json"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Cannot fingerprint source tiles: missing {path}")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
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
    if not isinstance(manifest, dict):
        raise RuntimeError(f"Invalid tile manifest in {manifest_path}: expected a JSON object.")
    data_cfg = (cfg or {}).get("data", {})
    allowed = set(data_cfg.get("source_domains", ALLOWED_SOURCE_DOMAINS))
    max_ri = float(data_cfg.get("external_image_ratio_max", 1.5))

    if not allow_unverified:
        expected_format = "csf425-a2-prepared-tiles-v2"
        if manifest.get("format") != expected_format:
            raise RuntimeError(
                f"Unsupported tile format in {manifest_path}: {manifest.get('format')!r}; "
                f"expected {expected_format!r}. Rebuild with prepare_source.py."
            )
        if manifest.get("graphw_ignore_map_applied") is not True:
            raise RuntimeError(
                f"Graph-W ignore_bbox_map was not recorded as applied in {manifest_path}. "
                "Rebuild source tiles with the default ignore-map handling."
            )
        if "r_i" not in manifest:
            raise RuntimeError(f"Missing required source-data ratio r_i in {manifest_path}.")
        expected_boards = int(data_cfg.get("total_official_source_boards", 152))
        if int(manifest.get("total_source_boards", -1)) != expected_boards:
            raise RuntimeError(
                f"Expected {expected_boards} official source boards, found "
                f"{manifest.get('total_source_boards')!r} in {manifest_path}."
            )
        if int(manifest.get("train_boards_count", -1)) + int(manifest.get("val_boards_count", -1)) != expected_boards:
            raise RuntimeError(
                f"Train/validation board counts in {manifest_path} do not sum to {expected_boards}."
            )
        expected_tile_size = int(data_cfg.get("tile_size", 1024))
        if int(manifest.get("tile_size", -1)) != expected_tile_size:
            raise RuntimeError(
                f"Expected {expected_tile_size}px tiles, found {manifest.get('tile_size')!r} "
                f"in {manifest_path}."
            )
        expected_classes = len((cfg or {}).get("taxonomy", {}).get("classes", [])) or 25
        min_val_classes = int(data_cfg.get("split_val_classes_max", 23))
        if int(manifest.get("train_classes_present", 0)) != expected_classes:
            raise RuntimeError(
                f"Training split must contain all {expected_classes} classes; manifest reports "
                f"{manifest.get('train_classes_present')!r}."
            )
        if int(manifest.get("val_classes_present", 0)) < min_val_classes:
            raise RuntimeError(
                f"Validation split must contain at least {min_val_classes} classes; manifest reports "
                f"{manifest.get('val_classes_present')!r}."
            )
        source_domains = manifest.get("source_domains")
        if not isinstance(source_domains, list) or not all(isinstance(dom, str) for dom in source_domains):
            raise RuntimeError(
                f"Invalid source_domains in {manifest_path}: expected a list of domain names."
            )
        manifest_domains = set(source_domains)
        _check_domain_list(manifest_domains, allowed, context=f"{manifest_path} source_domains")
        if manifest_domains != allowed:
            raise RuntimeError(
                f"Expected source domains {sorted(allowed)}, found {sorted(manifest_domains)} "
                f"in {manifest_path}."
            )

    if "r_i" in manifest:
        ratio = float(manifest["r_i"])
        if not math.isfinite(ratio) or ratio < 0:
            raise RuntimeError(f"Invalid external data ratio r_i={manifest['r_i']!r} in {manifest_path}.")
    else:
        ratio = None

    if ratio is not None and ratio > max_ri:
        raise RuntimeError(
            f"External data ratio violation: manifest r_i={ratio} > max allowed {max_ri}"
        )

    tr_groups = set(manifest.get("train_board_groups", []))
    va_groups = set(manifest.get("val_board_groups", []))
    overlap = tr_groups & va_groups
    if overlap:
        raise RuntimeError(
            f"Validation leakage detected in {manifest_path}: board groups in both splits: {sorted(overlap)[:5]}"
        )

    seen_domains: Set[str] = set()
    record_groups: Dict[str, Set[str]] = {"train": set(), "val": set()}
    record_boards: Dict[str, Set[str]] = {"train": set(), "val": set()}
    record_counts: Dict[str, int] = {"train": 0, "val": 0}
    for split in ("train", "val"):
        rec_file = root / f"{split}.json"
        if not rec_file.is_file():
            if not allow_unverified:
                raise FileNotFoundError(f"Missing required split records: {rec_file}")
            continue
        recs: List[Dict[str, Any]] = json.loads(rec_file.read_text())
        if not isinstance(recs, list) or not recs:
            raise RuntimeError(f"Empty or invalid tile records in {rec_file}.")
        record_counts[split] = len(recs)
        for rec in recs:
            if not isinstance(rec, dict):
                raise RuntimeError(f"Invalid tile record in {rec_file}: expected a JSON object.")
            dom = rec.get("domain")
            if dom is None:
                if allow_unverified:
                    continue
                raise RuntimeError(
                    f"Source-only check failed in {rec_file}: tile '{rec.get('tile_id')}' missing 'domain'."
                )
            seen_domains.add(str(dom))
            group = rec.get("board_group")
            if group is None:
                if not allow_unverified:
                    raise RuntimeError(
                        f"Board-leakage check failed in {rec_file}: tile "
                        f"'{rec.get('tile_id')}' is missing 'board_group'."
                    )
            else:
                record_groups[split].add(str(group))
            if rec.get("board_stem") is not None:
                record_boards[split].add(str(rec["board_stem"]))
            elif not allow_unverified:
                raise RuntimeError(
                    f"Board-count check failed in {rec_file}: tile "
                    f"'{rec.get('tile_id')}' is missing 'board_stem'."
                )
            if not allow_unverified:
                for key in ("image", "semantic_mask", "instance_map"):
                    rel = rec.get(key)
                    if not rel or not (root / str(rel)).is_file():
                        raise FileNotFoundError(
                            f"Tile record in {rec_file} has missing {key} file: {rel!r}"
                        )

    if seen_domains:
        _check_domain_list(seen_domains, allowed, context=str(root))
    elif not allow_unverified:
        src_str = str(manifest.get("source", ""))
        if not any(d in src_str for d in allowed):
            raise RuntimeError(f"Unverified source description in {manifest_path}: '{src_str}'")

    if not allow_unverified:
        if not tr_groups or not va_groups:
            raise RuntimeError(f"Empty train/validation board-group declaration in {manifest_path}.")
        if record_groups["train"] != tr_groups:
            raise RuntimeError(
                "Train board groups in train.json do not match manifest.json: "
                f"records={sorted(record_groups['train'])[:5]}, "
                f"manifest={sorted(tr_groups)[:5]}"
            )
        if record_groups["val"] != va_groups:
            raise RuntimeError(
                "Validation board groups in val.json do not match manifest.json: "
                f"records={sorted(record_groups['val'])[:5]}, "
                f"manifest={sorted(va_groups)[:5]}"
            )
        if record_counts["train"] != int(manifest.get("train_tiles_count", -1)):
            raise RuntimeError("train.json tile count does not match manifest.json.")
        if record_counts["val"] != int(manifest.get("val_tiles_count", -1)):
            raise RuntimeError("val.json tile count does not match manifest.json.")
        for split, count_key in (("train", "train_boards_count"), ("val", "val_boards_count")):
            if len(record_boards[split]) != int(manifest.get(count_key, -1)):
                raise RuntimeError(
                    f"{split} board stems in records do not match manifest count "
                    f"{manifest.get(count_key)!r}."
                )
        if seen_domains != allowed:
            raise RuntimeError(
                f"Expected both official source domains {sorted(allowed)} in split records; "
                f"found {sorted(seen_domains)}."
            )

    return manifest
