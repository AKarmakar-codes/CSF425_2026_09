"""Audited Source Data Preparation with Physical-Board Stratified Split & Watershed Splitting.

Supports building clean 1024x1024 source tiles from `Handoff Folder` + `data/GraphPCB`:
- Graph-F (115 boards): exact RGB palette semantic masks + distance-transform / watershed
  instance splitting on touching passive clusters (1px seams -> IGNORE_ID=255).
- Graph-W (37 boards): high-QC SAM accepted instances from Handoff `graphw_sam_final` with
  flagged/ambiguous/noncomponent boxes already marked as IGNORE_ID=255.
- Greedy Rare-Class Stratified Physical-Board Split (~131 train / ~21 val boards): guarantees
  zero multi-view board-group leakage while maximizing all 25-class presence in both splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.constants import CLASSES, IGNORE_ID, NUM_CLASSES, decode_source_mask


def _write_json_atomic(path: Path, value: Any) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(value, indent=2))
    os.replace(tmp_path, path)


def resolve_graphpcb_dir(requested: Optional[str] = None) -> Path:
    """Resolve the GraphPCB root (containing Graph-F/ and Graph-W/) across common paths."""
    def _is_valid(p: Path) -> bool:
        return (p / "Graph-F" / "image_dir").is_dir() and (p / "Graph-W" / "image_dir").is_dir()

    if requested and requested not in ("auto", "data/GraphPCB"):
        req_path = Path(requested).expanduser().resolve()
        if _is_valid(req_path):
            return req_path
        raise FileNotFoundError(
            f"GraphPCB dataset not found at requested path `{req_path}` "
            "(expected `Graph-F/image_dir` and `Graph-W/image_dir`)."
        )

    candidates: List[Path] = []
    if requested:
        candidates.append((REPO_ROOT / requested) if not Path(requested).is_absolute() else Path(requested))
    env_dir = os.environ.get("GRAPHPCB_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        REPO_ROOT / "data" / "GraphPCB",
        REPO_ROOT / "GraphPCB",
        Path("/kaggle/input/graphpcb/GraphPCB"),
        Path("/kaggle/input/datasets/irislan/graphpcb/GraphPCB"),
    ])

    for root_scan in (
        Path("/kaggle/input"),
        Path.home() / ".cache" / "kagglehub" / "datasets",
    ):
        if root_scan.is_dir():
            for match in sorted(root_scan.glob("**/GraphPCB")):
                candidates.append(match)
            for match in sorted(root_scan.glob("*/*")):
                candidates.append(match)
            for match in sorted(root_scan.glob("*")):
                candidates.append(match)

    seen: Set[Path] = set()
    for cand in candidates:
        res = cand.resolve() if cand.exists() else cand
        if res in seen:
            continue
        seen.add(res)
        if _is_valid(res):
            return res

    raise FileNotFoundError(
        "Could not locate the GraphPCB dataset (`Graph-F/image_dir` and `Graph-W/image_dir`). "
        "Pass `--graphpcb /path/to/GraphPCB`, set `GRAPHPCB_DIR`, attach it under `/kaggle/input`, "
        "or create/symlink `ASSIGNMENT 2/data/GraphPCB`."
    )


def apply_ignore_map(
    sem: np.ndarray,
    inst_map: np.ndarray,
    ign_mask: np.ndarray,
    min_component_area: int = 4,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Merge Graph-W `ignore_bbox_map` into semantic (IGNORE_ID=255) & instance (0) maps.

    Returns (updated_sem, updated_inst, foreground_pixels_masked).
    """
    if ign_mask.shape != sem.shape[:2]:
        raise ValueError(f"Ignore map shape mismatch: {ign_mask.shape} vs {sem.shape[:2]}")
    ign = ign_mask > 0
    if not np.any(ign):
        return sem, inst_map, 0

    sem_out = sem.copy()
    inst_out = inst_map.copy()
    fg_masked = int(((sem_out > 0) & (sem_out != IGNORE_ID) & ign).sum())

    clipped_uids = np.unique(inst_out[ign & (inst_out > 0)])
    sem_out[ign] = IGNORE_ID
    inst_out[ign] = 0

    # Clear tiny 1..3px sliver fragments caused when an ignore box clips an instance
    if min_component_area > 1 and len(clipped_uids) > 0:
        for uid in clipped_uids:
            u_mask = inst_out == int(uid)
            rem = int(u_mask.sum())
            if 0 < rem < min_component_area:
                fg_masked += int(((sem_out[u_mask] > 0) & (sem_out[u_mask] != IGNORE_ID)).sum())
                sem_out[u_mask] = IGNORE_ID
                inst_out[u_mask] = 0

    return sem_out, inst_out, fg_masked


def get_physical_board_group(stem: str) -> str:
    """Group multiple sides/crops/views of the same physical PCB to stop val leakage."""
    clean = re.sub(r"_(image|mask)$", "", stem, flags=re.IGNORECASE)
    m = re.match(r"pcb_(\d+)", clean)
    if m:
        return f"pcb_{m.group(1)}"
    clean = re.sub(r"_(top|bottom)\d*$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"^graph_\d+_", "", clean)
    return clean


def split_touching_crop(
    crop_mask: np.ndarray,
    crop_rgb: np.ndarray,
    min_area: int = 16,
) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
    """Split touching same-class Graph-F blobs via distance transform + watershed."""
    if crop_mask.sum() < min_area:
        return [crop_mask], None

    dist = cv2.distanceTransform(crop_mask.astype(np.uint8), cv2.DIST_L2, 5)
    max_val = float(dist.max())
    if max_val < 3.0:
        return [crop_mask], None

    _, sure_fg = cv2.threshold(dist, 0.45 * max_val, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    num_markers, markers = cv2.connectedComponents(sure_fg)
    if num_markers <= 2:
        return [crop_mask], None

    markers = markers.astype(np.int32)
    sure_bg = cv2.dilate(crop_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    unknown = (sure_bg > 0) & (sure_fg == 0)
    markers = markers + 1
    markers[unknown] = 0

    rgb_c = np.ascontiguousarray(crop_rgb)
    cv2.watershed(rgb_c, markers)
    seam_mask = (markers == -1) & crop_mask

    split_masks = []
    for m_id in range(2, num_markers + 1):
        m = (markers == m_id) & crop_mask
        if int(m.sum()) >= 4:
            split_masks.append(m)

    if not split_masks:
        return [crop_mask], None
    return split_masks, seam_mask


def split_graphf_instances(
    rgb: np.ndarray,
    sem: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Graph-F semantic ID map into watershed-split uint16 instance map & seam-updated sem."""
    h, w = sem.shape
    inst_map = np.zeros((h, w), dtype=np.uint16)
    sem_out = sem.copy()

    instances: List[Tuple[int, int, int, int, int, int, np.ndarray]] = []
    for cid in [int(c) for c in np.unique(sem) if 1 <= c <= NUM_CLASSES]:
        cmask = (sem == cid).astype(np.uint8)
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cmask, connectivity=8)
        for cc_id in range(1, num_cc):
            x, y, bw, bh, area = [int(v) for v in stats[cc_id]]
            if area < 4:
                continue
            crop = labels[y : y + bh, x : x + bw] == cc_id
            aspect = max(bw, bh) / max(1, min(bw, bh))
            if area > 100 or aspect > 3.0:
                sub_crops, seam = split_touching_crop(crop, rgb[y : y + bh, x : x + bw])
                if seam is not None and seam.any():
                    sem_out[y : y + bh, x : x + bw][seam] = IGNORE_ID
            else:
                sub_crops = [crop]

            for sc in sub_crops:
                s_area = int(sc.sum())
                if s_area < 4:
                    continue
                ys, xs = np.where(sc)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
                instances.append((s_area, cid, x + x1, y + y1, x + x2, y + y2, sc[y1:y2, x1:x2]))

    # Painter order: largest first, tiny passives on top
    instances.sort(key=lambda t: t[0], reverse=True)
    for uid, (_, _, gx1, gy1, gx2, gy2, crop_m) in enumerate(instances, 1):
        inst_map[gy1:gy2, gx1:gx2][crop_m] = uid

    return sem_out, inst_map


def stratified_board_group_split(
    boards: List[Dict[str, Any]],
    seed: int = 42,
    target_val_boards: int = 21,
) -> Tuple[Set[str], Set[str]]:
    """Greedy rare-class-stratified split by physical board group (~131 train / ~21 val).

    Rules:
    - Any class appearing in ONLY 1 physical group stays in `train` (so training sees all 25 classes).
    - Groups holding 2-5x rare classes (M, RA, QA, S, T, F, FB, SW, CR) are balanced so val covers
      up to 23/25 classes cleanly without physical-board leakage across splits.
    """
    group_boards: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    group_cls: Dict[str, Counter] = defaultdict(Counter)
    for b in boards:
        g = b["board_group"]
        group_boards[g].append(b)
        group_cls[g].update(b["class_counts"])

    cls_group_freq = {
        c: [g for g in group_boards if group_cls[g][c] > 0]
        for c in range(1, NUM_CLASSES + 1)
    }

    rng = random.Random(seed)
    all_groups = sorted(group_boards.keys())

    # 1. Identify single-group classes -> lock their sole group into train!
    locked_train: Set[str] = set()
    for c, gs in cls_group_freq.items():
        if len(gs) == 1:
            locked_train.add(gs[0])

    val_groups: Set[str] = set()
    val_cls_covered: Set[int] = set()
    val_count = 0

    # 2. Greedily ensure rare multi-group classes (appearing in 2..12 groups) get >= 1 val group
    rare_classes = sorted(
        [c for c, gs in cls_group_freq.items() if 2 <= len(gs) <= 12],
        key=lambda c: len(cls_group_freq[c]),
    )
    for c in rare_classes:
        if c in val_cls_covered:
            continue
        cands = [
            g for g in cls_group_freq[c]
            if g not in locked_train and g not in val_groups and val_count + len(group_boards[g]) <= target_val_boards + 1
        ]
        if not cands:
            continue
        # Pick smallest-board-count candidate leaving most remaining instances in train
        cands.sort(key=lambda g: (group_cls[g][c], len(group_boards[g]), hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()))
        chosen = cands[0]
        val_groups.add(chosen)
        val_count += len(group_boards[chosen])
        val_cls_covered.update(cid for cid, cnt in group_cls[chosen].items() if cnt > 0)

    # 3. Fill remaining val budget deterministically from balanced Graph-W + Graph-F groups
    remaining = [
        g for g in all_groups if g not in locked_train and g not in val_groups
    ]
    remaining.sort(key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())

    # Ensure both Graph-W and Graph-F remain well represented in val (~3-5 Graph-W boards)
    w_in_val = sum(len(group_boards[g]) for g in val_groups if any(b["domain"] == "Graph-W" for b in group_boards[g]))
    for g in remaining:
        if val_count >= target_val_boards:
            break
        cnt = len(group_boards[g])
        is_w = any(b["domain"] == "Graph-W" for b in group_boards[g])
        if is_w and w_in_val >= 5 and val_count < target_val_boards - 3:
            continue
        if val_count + cnt <= target_val_boards + 1:
            val_groups.add(g)
            val_count += cnt
            if is_w:
                w_in_val += cnt

    if not val_groups and len(all_groups) >= 2:
        fallback = min(all_groups, key=lambda g: len(group_boards[g]))
        val_groups.add(fallback)

    train_groups = set(all_groups) - val_groups
    return train_groups, val_groups


def extract_tiles_from_board(
    rgb: np.ndarray,
    sem_mask: np.ndarray,
    inst_mask: np.ndarray,
    tile_size: int = 1024,
    overlap: int = 256,
    min_component_area: int = 4,
) -> List[Dict[str, Any]]:
    """Extract overlapping square tiles preserving exact class & instance annotations."""
    h, w = rgb.shape[:2]
    step = tile_size - overlap
    ys = list(range(0, max(1, h - tile_size + 1), step))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if not ys or ys[-1] != max(0, h - tile_size):
        ys.append(max(0, h - tile_size))
    if not xs or xs[-1] != max(0, w - tile_size):
        xs.append(max(0, w - tile_size))

    tiles: List[Dict[str, Any]] = []
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            y2, x2 = min(y + tile_size, h), min(x + tile_size, w)
            crop_rgb = rgb[y:y2, x:x2]
            crop_sem = sem_mask[y:y2, x:x2]
            crop_inst = inst_mask[y:y2, x:x2]

            if crop_rgb.shape[:2] != (tile_size, tile_size):
                ch, cw = crop_rgb.shape[:2]
                pad_rgb = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                # Out-of-board canvas edge padding uses IGNORE_ID=255 so it isn't penalized as PCB bg
                pad_sem = np.full((tile_size, tile_size), IGNORE_ID, dtype=np.uint8)
                pad_inst = np.zeros((tile_size, tile_size), dtype=np.uint16)
                pad_rgb[:ch, :cw] = crop_rgb
                pad_sem[:ch, :cw] = crop_sem
                pad_inst[:ch, :cw] = crop_inst
                crop_rgb, crop_sem, crop_inst = pad_rgb, pad_sem, pad_inst

            # Fast vectorised instance extraction via downsampled bincount or bounding slices
            uids = [int(u) for u in np.unique(crop_inst) if u > 0]
            objects: List[Dict[str, Any]] = []
            # Find tight slices for every uid using nonzero coordinates sorted by uid
            if uids:
                ys_all, xs_all = np.nonzero(crop_inst)
                vals_all = crop_inst[ys_all, xs_all]
                order = np.argsort(vals_all)
                vals_s = vals_all[order]
                ys_s = ys_all[order]
                xs_s = xs_all[order]
                uniq_v, split_idx = np.unique(vals_s, return_index=True)
                split_idx = list(split_idx) + [len(vals_s)]
                for idx_u, uid in enumerate(uniq_v):
                    s, e = split_idx[idx_u], split_idx[idx_u + 1]
                    area = int(e - s)
                    if area < min_component_area:
                        continue
                    py, px = ys_s[s:e], xs_s[s:e]
                    cats = crop_sem[py, px]
                    valid_cats = cats[(cats >= 1) & (cats <= NUM_CLASSES)]
                    if len(valid_cats) == 0:
                        continue
                    cid = int(np.bincount(valid_cats).argmax())
                    bbox = [int(px.min()), int(py.min()), int(px.max() + 1), int(py.max() + 1)]
                    objects.append({
                        "instance_id": int(uid),
                        "category_id": cid,
                        "class_code": CLASSES[cid - 1],
                        "bbox": bbox,
                        "area": area,
                    })

            tiles.append({
                "tile_x": x,
                "tile_y": y,
                "rgb": crop_rgb,
                "semantic": crop_sem,
                "instances": crop_inst,
                "objects": objects,
                "has_components": len(objects) > 0,
            })
    return tiles


def discover_handoff_boards(
    handoff_dir: Path,
    graphpcb_dir: Path,
    apply_ignore: bool = True,
) -> List[Dict[str, Any]]:
    """Load all 152 boards from Handoff Folder matched with RGB images in GraphPCB."""
    boards: List[Dict[str, Any]] = []

    gf_dir = handoff_dir / "graphf_labels_only" / "boards"
    if not gf_dir.is_dir():
        raise FileNotFoundError(f"Missing Graph-F handoff directory: {gf_dir}")
    for bdir in sorted(gf_dir.iterdir()):
        if not bdir.is_dir():
            continue
        bi = json.loads((bdir / "board_info.json").read_text())
        img_name = Path(bi["source_image"]).name
        img_path = graphpcb_dir / "Graph-F" / "image_dir" / img_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing Graph-F RGB image: {img_path}")
        insts = json.loads((bdir / "instances.json").read_text())
        cc = Counter(int(o["class_id"]) for o in insts if 1 <= int(o.get("class_id", 0)) <= NUM_CLASSES)
        stem = bdir.name
        boards.append({
            "domain": "Graph-F",
            "stem": stem,
            "board_group": get_physical_board_group(stem),
            "image_path": img_path,
            "semantic_path": bdir / "semantic_id.png",
            "instance_path": None,  # Graph-F uses watershed splitting on clean semantic_id.png
            "ignore_path": None,
            "class_counts": cc,
        })

    gw_dir = handoff_dir / "graphw_sam_final" / "boards"
    if not gw_dir.is_dir():
        raise FileNotFoundError(f"Missing Graph-W handoff directory: {gw_dir}")
    for bdir in sorted(gw_dir.iterdir()):
        if not bdir.is_dir():
            continue
        bi = json.loads((bdir / "board_info.json").read_text())
        img_name = Path(bi["source_image"]).name
        img_path = graphpcb_dir / "Graph-W" / "image_dir" / img_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing Graph-W RGB image: {img_path}")
        ign_path = bdir / "ignore_bbox_map.png"
        inst_path = bdir / "instance_id.png"
        uid_cls: Dict[int, int] = {}
        cc: Counter = Counter()
        for o in bi.get("objects", []):
            if o.get("sam_status") == "accepted" and o.get("class_id"):
                cid = int(o["class_id"])
                uid = o.get("instance_id")
                if uid is not None:
                    uid_cls[int(uid)] = cid
                cc[cid] += 1
        # Compute accurate post-ignore surviving class counts before stratified board split
        if apply_ignore and ign_path.is_file() and inst_path.is_file() and uid_cls:
            ign_cv = cv2.imread(str(ign_path), cv2.IMREAD_UNCHANGED)
            inst_cv = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)
            if ign_cv is not None and inst_cv is not None:
                if ign_cv.ndim == 3:
                    ign_cv = ign_cv[:, :, 0]
                inst_cv[ign_cv > 0] = 0
                counts_by_uid = np.bincount(inst_cv.ravel())
                cc = Counter(
                    cid for uid, cid in uid_cls.items()
                    if uid < counts_by_uid.size and int(counts_by_uid[uid]) >= 4
                )
        stem = bdir.name
        boards.append({
            "domain": "Graph-W",
            "stem": stem,
            "board_group": get_physical_board_group(stem),
            "image_path": img_path,
            "semantic_path": bdir / "semantic_id.png",
            "instance_path": inst_path,
            "ignore_path": ign_path,
            "class_counts": cc,
        })

    return boards


def main() -> None:
    cfg = load_config() if (REPO_ROOT / "config.yml").is_file() else {}
    data_cfg = cfg.get("data", {})
    proj_cfg = cfg.get("project", {})

    parser = argparse.ArgumentParser(description="Build stratified 1024x1024 PCB tiles from Handoff + GraphPCB")
    parser.add_argument("--config", default=str(REPO_ROOT / "config.yml"))
    parser.add_argument("--handoff", default="Handoff Folder", help="Path to Handoff Folder")
    parser.add_argument(
        "--graphpcb",
        default="auto",
        help="Path to GraphPCB RGB dataset (default: auto-discover via GRAPHPCB_DIR, data/GraphPCB, Kaggle, or kagglehub)",
    )
    parser.add_argument("--out", default="data/prepared_tiles_v2", help="Output tile directory")
    parser.add_argument("--seed", type=int, default=int(proj_cfg.get("seed", 42)))
    parser.add_argument("--tile", type=int, default=int(data_cfg.get("tile_size", 1024)))
    parser.add_argument("--overlap", type=int, default=int(data_cfg.get("tile_overlap", 256)))
    parser.add_argument("--target-val-boards", type=int, default=21)
    parser.add_argument("--expected-boards", type=int, default=int(data_cfg.get("total_official_source_boards", 152)))
    parser.add_argument("--min-val-classes", type=int, default=int(data_cfg.get("split_val_classes_max", 23)))
    parser.add_argument("--bg-keep-prob", type=float, default=0.10)
    parser.add_argument("--limit-boards", type=int, default=None,
                        help="Optional per-domain board cap for fast smoke tests")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Skip strict 152-board / 25-train-class / 23-val-class completeness assertions")
    parser.add_argument(
        "--no-apply-ignore-map",
        action="store_false",
        dest="apply_ignore_map",
        help="Disable merging Graph-W `ignore_bbox_map.png` into semantic=255 / instance=0",
    )
    args = parser.parse_args()

    cfg = load_config(args.config) if Path(args.config).is_file() else cfg
    random.seed(args.seed)
    np.random.seed(args.seed)

    handoff_dir = Path(args.handoff).resolve()
    graphpcb_dir = resolve_graphpcb_dir(args.graphpcb)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # A manifest is the completion marker. Remove it before rebuilding so a stopped
    # preparation can never leave an old manifest blessing a partial output tree.
    manifest_path = out_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    print(f"Using GraphPCB RGB root: {graphpcb_dir}")

    boards = discover_handoff_boards(handoff_dir, graphpcb_dir, apply_ignore=args.apply_ignore_map)
    if args.limit_boards is not None and args.limit_boards > 0:
        gf = [b for b in boards if b["domain"] == "Graph-F"][: args.limit_boards]
        gw = [b for b in boards if b["domain"] == "Graph-W"][: args.limit_boards]
        boards = gf + gw
        args.target_val_boards = max(1, min(args.target_val_boards, len(boards) // 3 or 1))
    if not boards:
        raise RuntimeError(f"No boards found under {handoff_dir}")
    if args.limit_boards is None and not args.allow_incomplete and len(boards) != args.expected_boards:
        raise RuntimeError(
            f"Incomplete official source set: found {len(boards)} boards (expected {args.expected_boards}). "
            "Pass --allow-incomplete to override."
        )

    train_groups, val_groups = stratified_board_group_split(
        boards, seed=args.seed, target_val_boards=args.target_val_boards
    )
    train_boards = [b for b in boards if b["board_group"] in train_groups]
    val_boards = [b for b in boards if b["board_group"] in val_groups]

    print(
        f"Stratified split: {len(train_boards)} train boards ({len(train_groups)} groups) | "
        f"{len(val_boards)} val boards ({len(val_groups)} groups)"
    )

    records: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    cls_counts: Dict[str, Dict[str, int]] = {
        "train": {c: 0 for c in CLASSES},
        "val": {c: 0 for c in CLASSES},
    }

    ignore_fg_masked_total = 0

    for split_name, board_list in (("train", train_boards), ("val", val_boards)):
        img_out = out_dir / "images" / split_name
        msk_out = out_dir / "masks" / split_name
        ins_out = out_dir / "instances" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        msk_out.mkdir(parents=True, exist_ok=True)
        ins_out.mkdir(parents=True, exist_ok=True)

        for idx, b in enumerate(board_list, 1):
            rgb = cv2.cvtColor(cv2.imread(str(b["image_path"])), cv2.COLOR_BGR2RGB)
            sem = np.array(Image.open(b["semantic_path"]), dtype=np.uint8)
            if sem.ndim == 3:
                sem = decode_source_mask(sem)

            if b["domain"] == "Graph-F" or b["instance_path"] is None:
                sem, inst_map = split_graphf_instances(rgb, sem)
            else:
                inst_map = np.array(Image.open(b["instance_path"]), dtype=np.uint16)

            ign_path = b.get("ignore_path")
            if args.apply_ignore_map and ign_path is not None:
                ign_file = Path(ign_path)
                if not ign_file.is_file():
                    raise FileNotFoundError(f"Missing Graph-W ignore_bbox_map.png for {b['stem']}: {ign_file}")
                ign = np.array(Image.open(ign_file), dtype=np.uint8)
                sem, inst_map, n_fg_ign = apply_ignore_map(sem, inst_map, ign, min_component_area=4)
                ignore_fg_masked_total += n_fg_ign

            tiles = extract_tiles_from_board(rgb, sem, inst_map, tile_size=args.tile, overlap=args.overlap)
            kept = 0
            for t in tiles:
                if split_name == "train" and not t["has_components"] and random.random() > args.bg_keep_prob:
                    continue
                tname = f"{b['stem']}_{t['tile_x']}_{t['tile_y']}"
                img_rel = f"images/{split_name}/{tname}.jpg"
                msk_rel = f"masks/{split_name}/{tname}.png"
                ins_rel = f"instances/{split_name}/{tname}.png"

                Image.fromarray(t["rgb"]).save(out_dir / img_rel, quality=95)
                Image.fromarray(t["semantic"]).save(out_dir / msk_rel)
                Image.fromarray(t["instances"]).save(out_dir / ins_rel)

                for o in t["objects"]:
                    cls_counts[split_name][o["class_code"]] += 1

                records[split_name].append({
                    "tile_id": tname,
                    "image": img_rel,
                    "semantic_mask": msk_rel,
                    "instance_map": ins_rel,
                    "board_stem": b["stem"],
                    "board_group": b["board_group"],
                    "domain": b["domain"],
                    "tile_xy": [t["tile_x"], t["tile_y"]],
                    "width": args.tile,
                    "height": args.tile,
                    "objects": t["objects"],
                })
                kept += 1
            if idx % 20 == 0 or idx == len(board_list):
                print(f"  [{split_name}] {idx}/{len(board_list)} boards processed ({len(records[split_name])} tiles)")

    for split_name in ("train", "val"):
        _write_json_atomic(out_dir / f"{split_name}.json", records[split_name])

    train_present = sum(1 for c in CLASSES if cls_counts["train"][c] > 0)
    val_present = sum(1 for c in CLASSES if cls_counts["val"][c] > 0)
    manifest = {
        "format": "csf425-a2-prepared-tiles-v2",
        "source": "Handoff Folder (Graph-F exact + Graph-W SAM QC) + GraphPCB",
        "source_domains": ["Graph-F", "Graph-W"],
        "instance_annotation_provenance": {
            "Graph-F": "provisional components derived from semantic masks with connected-components/watershed; not original object polygons",
            "Graph-W": "estimated SAM instance masks; accepted objects retained and flagged/ignore regions masked",
        },
        "seed": args.seed,
        "tile_size": args.tile,
        "overlap": args.overlap,
        "total_source_boards": len(boards),
        "train_boards_count": len(train_boards),
        "val_boards_count": len(val_boards),
        "train_tiles_count": len(records["train"]),
        "val_tiles_count": len(records["val"]),
        "train_classes_present": train_present,
        "val_classes_present": val_present,
        "train_board_groups": sorted(train_groups),
        "val_board_groups": sorted(val_groups),
        "graphw_ignore_map_applied": bool(args.apply_ignore_map),
        "graphw_ignore_fg_pixels_masked": int(ignore_fg_masked_total),
        "class_counts": cls_counts,
        "r_i": 1.0,
        "A_i": 1.0,
    }
    _write_json_atomic(manifest_path, manifest)
    print(f"\nPrepared v2 tiles ready at: {out_dir}")
    print(
        f"Classes present -> train: {train_present}/25 | val: {val_present}/25 | "
        f"Graph-W fg pixels masked by ignore_bbox_map={ignore_fg_masked_total:,}"
    )
    if args.limit_boards is None and not args.allow_incomplete:
        if train_present < NUM_CLASSES:
            raise RuntimeError(
                f"Prepared train split covers only {train_present}/{NUM_CLASSES} classes."
            )
        if val_present < args.min_val_classes:
            raise RuntimeError(
                f"Prepared val split covers only {val_present}/{NUM_CLASSES} classes "
                f"(expected >= {args.min_val_classes})."
            )


if __name__ == "__main__":
    main()
