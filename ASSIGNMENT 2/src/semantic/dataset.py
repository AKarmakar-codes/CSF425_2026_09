"""Augmented PCB Tile Dataset & Repeat-Factor Sampler for Mask2Former Training."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from src.constants import IGNORE_ID, NUM_CLASSES, decode_source_mask

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DSLRDomainAugmenter:
    """Online geometric & photometric DSLR-style domain randomization."""

    def __init__(
        self,
        out_size: int = 1024,
        scale_range: Tuple[float, float] = (0.50, 2.00),
        scale_prob: float = 0.70,
        clahe_prob: float = 0.35,
        specular_prob: float = 0.45,
        jitter_prob: float = 0.65,
        blur_prob: float = 0.20,
        jpeg_prob: float = 0.20,
    ):
        self.out_size = out_size
        self.scale_range = scale_range
        self.scale_prob = scale_prob
        self.clahe_prob = clahe_prob
        self.specular_prob = specular_prob
        self.jitter_prob = jitter_prob
        self.blur_prob = blur_prob
        self.jpeg_prob = jpeg_prob
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _random_scale_crop(
        self, img: np.ndarray, sem: np.ndarray, inst: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        out = self.out_size
        if random.random() < self.scale_prob:
            scale = random.uniform(*self.scale_range)
            nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
            interp_img = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (nw, nh), interpolation=interp_img)
            sem = cv2.resize(sem, (nw, nh), interpolation=cv2.INTER_NEAREST)
            inst = cv2.resize(inst, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            nh, nw = h, w

        # Pad if smaller than target crop size (padded region gets IGNORE_ID=255)
        if nh < out or nw < out:
            pad_h, pad_w = max(nh, out), max(nw, out)
            p_img = np.full((pad_h, pad_w, 3), 114, dtype=np.uint8)
            p_sem = np.full((pad_h, pad_w), IGNORE_ID, dtype=np.uint8)
            p_inst = np.zeros((pad_h, pad_w), dtype=np.uint16)
            oy = random.randint(0, pad_h - nh)
            ox = random.randint(0, pad_w - nw)
            p_img[oy : oy + nh, ox : ox + nw] = img
            p_sem[oy : oy + nh, ox : ox + nw] = sem
            p_inst[oy : oy + nh, ox : ox + nw] = inst
            img, sem, inst = p_img, p_sem, p_inst
            nh, nw = pad_h, pad_w

        y0 = random.randint(0, nh - out)
        x0 = random.randint(0, nw - out)
        return (
            img[y0 : y0 + out, x0 : x0 + out],
            sem[y0 : y0 + out, x0 : x0 + out],
            inst[y0 : y0 + out, x0 : x0 + out],
        )

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        if random.random() < self.clahe_prob:
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            img = cv2.cvtColor(cv2.merge((self.clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2RGB)

        if random.random() < self.specular_prob:
            h, w = img.shape[:2]
            ang = random.uniform(0.0, 2.0 * math.pi)
            gam = random.uniform(-0.28, 0.28)
            gh, gw = max(32, h // 8), max(32, w // 8)
            xx, yy = np.meshgrid(
                np.linspace(-1.0, 1.0, gw, dtype=np.float32),
                np.linspace(-1.0, 1.0, gh, dtype=np.float32),
            )
            grad = np.cos(ang) * xx + np.sin(ang) * yy
            grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
            factor_lr = np.clip(1.0 + gam * (grad - 0.5), 0.55, 1.45)
            factor = cv2.resize(factor_lr, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
            img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        if random.random() < self.jitter_prob:
            f = img.astype(np.float32)
            # Brightness & contrast & channel white balance jitter (bridges camera WB shift)
            f *= random.uniform(0.78, 1.22)
            mean = f.mean(axis=(0, 1), keepdims=True)
            f = (f - mean) * random.uniform(0.80, 1.22) + mean
            wb = np.array([random.uniform(0.92, 1.08), random.uniform(0.94, 1.06), random.uniform(0.92, 1.08)], dtype=np.float32)
            f *= wb[None, None, :]
            img = np.clip(f, 0, 255).astype(np.uint8)
            if random.random() < 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        if random.random() < self.blur_prob:
            k = random.choice((3, 5))
            img = cv2.GaussianBlur(img, (k, k), 0)

        if random.random() < self.jpeg_prob:
            q = random.randint(68, 95)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

        return np.ascontiguousarray(img)

    def __call__(
        self, img: np.ndarray, sem: np.ndarray, inst: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        img, sem, inst = self._random_scale_crop(img, sem, inst)

        rot_k = random.randint(0, 3)
        if rot_k:
            img = np.rot90(img, rot_k)
            sem = np.rot90(sem, rot_k)
            inst = np.rot90(inst, rot_k)
        if random.random() < 0.5:
            img = np.fliplr(img)
            sem = np.fliplr(sem)
            inst = np.fliplr(inst)
        if random.random() < 0.5:
            img = np.flipud(img)
            sem = np.flipud(sem)
            inst = np.flipud(inst)

        img = self._photometric(np.ascontiguousarray(img))
        return img, np.ascontiguousarray(sem), np.ascontiguousarray(inst)


def _downsample_instances_area_preserving(
    sem_arr: np.ndarray,
    inst_arr: np.ndarray,
    h4: int,
    w4: int,
    mask_scale: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Tuple[int, np.ndarray, np.ndarray]]]:
    """Downsample semantic & instance maps cleanly without dropping tiny 0402 passives.

    1. Starts from fast INTER_NEAREST downsampling.
    2. Recovers any foreground instances touching an empty block (`inst_4 == 0` while `block > 0`).
    3. Guarantees that any small component present in full-res `inst_arr` with valid semantic class
       pixels yet missing after downsampling still gets preserved at 1/4 coordinates `(y//s, x//s)`.
    """
    sem_4 = cv2.resize(sem_arr, (w4, h4), interpolation=cv2.INTER_NEAREST)
    inst_4 = cv2.resize(inst_arr, (w4, h4), interpolation=cv2.INTER_NEAREST)

    h_crop, w_crop = h4 * mask_scale, w4 * mask_scale
    if mask_scale > 1 and h_crop <= inst_arr.shape[0] and w_crop <= inst_arr.shape[1] and inst_arr.any():
        blk_i = inst_arr[:h_crop, :w_crop].reshape(h4, mask_scale, w4, mask_scale).transpose(0, 2, 1, 3).reshape(h4, w4, -1)
        blk_s = sem_arr[:h_crop, :w_crop].reshape(h4, mask_scale, w4, mask_scale).transpose(0, 2, 1, 3).reshape(h4, w4, -1)
        blk_max = blk_i.max(axis=-1)
        miss_empty = (inst_4 == 0) & (blk_max > 0)
        if np.any(miss_empty):
            # Pick first foreground instance pixel in the block and its matching semantic class
            nz_pos = (blk_i > 0).argmax(axis=-1)
            rr, cc = np.where(miss_empty)
            pick = nz_pos[rr, cc]
            cand_uid = blk_i[rr, cc, pick]
            cand_sem = blk_s[rr, cc, pick]
            valid_fill = (cand_sem >= 1) & (cand_sem <= NUM_CLASSES)
            if np.any(valid_fill):
                inst_4[rr[valid_fill], cc[valid_fill]] = cand_uid[valid_fill]
                sem_4[rr[valid_fill], cc[valid_fill]] = cand_sem[valid_fill]

    recovered: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}
    full_uids = np.unique(inst_arr)
    full_uids = full_uids[full_uids > 0]
    if full_uids.size > 0:
        down_uids = np.unique(inst_4)
        down_uids = down_uids[down_uids > 0]
        vanished = np.setdiff1d(full_uids, down_uids, assume_unique=True)
        for uid in vanished:
            py_f, px_f = np.where(inst_arr == int(uid))
            cats_f = sem_arr[py_f, px_f]
            valid_f = (cats_f >= 1) & (cats_f <= NUM_CLASSES)
            if not np.any(valid_f):
                continue
            cid = int(np.bincount(cats_f[valid_f]).argmax())
            py4 = np.clip(py_f[valid_f] // mask_scale, 0, h4 - 1)
            px4 = np.clip(px_f[valid_f] // mask_scale, 0, w4 - 1)
            pts = np.unique(np.stack([py4, px4], axis=1), axis=0)
            recovered[int(uid)] = (cid, pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64))

    return sem_4, inst_4, recovered


class PCBTileDataset(Dataset):
    """Loads prepared PCB tiles with area-preserving 1/4-scale instance target extraction."""

    def __init__(
        self,
        tiles_dir: Path,
        split: str = "train",
        max_instances: int = 200,
        mask_scale: int = 4,
        augment: bool = True,
        crop_size: int = 1024,
        limit: int = 0,
    ):
        self.tiles_dir = Path(tiles_dir)
        self.split = split
        self.max_instances = max_instances
        self.mask_scale = mask_scale
        self.augmenter = DSLRDomainAugmenter(out_size=crop_size) if (augment and split == "train") else None

        meta_path = self.tiles_dir / f"{split}.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Tile metadata missing: {meta_path}")
        self.records: List[Dict[str, Any]] = json.loads(meta_path.read_text())
        if limit > 0:
            self.records = self.records[:limit]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_path = self.tiles_dir / rec.get("image", rec.get("image_filename", ""))
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read tile image: {img_path}")
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        sem_path = self.tiles_dir / rec.get("semantic_mask", rec.get("mask_filename", ""))
        sem_arr = np.array(Image.open(sem_path), dtype=np.uint8)
        if sem_arr.ndim == 3:
            sem_arr = decode_source_mask(sem_arr)

        inst_key = rec.get("instance_map", "")
        inst_path = (self.tiles_dir / inst_key) if inst_key else None
        if inst_path is not None and inst_path.is_file():
            inst_arr = np.array(Image.open(inst_path), dtype=np.uint16)
        else:
            inst_arr = np.zeros(sem_arr.shape, dtype=np.uint16)

        if self.augmenter is not None:
            img_rgb, sem_arr, inst_arr = self.augmenter(img_rgb, sem_arr, inst_arr)

        img_norm = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        image_t = torch.from_numpy(img_norm.transpose(2, 0, 1))
        semantic_t = torch.from_numpy(sem_arr.astype(np.int16))

        # Area-preserving 1/4-resolution per-instance target extraction (never drops tiny 0402 passives)
        H, W = sem_arr.shape
        H4, W4 = H // self.mask_scale, W // self.mask_scale
        sem_4, inst_4, recovered_small = _downsample_instances_area_preserving(
            sem_arr, inst_arr, H4, W4, self.mask_scale
        )

        labels_list: List[int] = []
        masks_list: List[torch.Tensor] = []
        cands: List[Tuple[int, int, np.ndarray, np.ndarray]] = []

        ys_all, xs_all = np.nonzero(inst_4)
        if ys_all.size > 0:
            vals_all = inst_4[ys_all, xs_all]
            order = np.argsort(vals_all)
            vals_s = vals_all[order]
            ys_s = ys_all[order]
            xs_s = xs_all[order]
            uniq_uids, split_idx = np.unique(vals_s, return_index=True)
            split_idx = list(split_idx) + [len(vals_s)]

            for k, _uid in enumerate(uniq_uids):
                s, e = split_idx[k], split_idx[k + 1]
                py, px = ys_s[s:e], xs_s[s:e]
                cats = sem_4[py, px]
                valid_c = cats[(cats >= 1) & (cats <= NUM_CLASSES)]
                if len(valid_c) == 0:
                    continue
                cid = int(np.bincount(valid_c).argmax())
                cands.append((int(e - s), cid, py, px))

        for _uid, (cid, py, px) in recovered_small.items():
            cands.append((int(len(py)), cid, py, px))

        if cands:
            # If tile has > max_instances during training, prioritize rare classes in tile + mix across sizes
            if self.max_instances > 0 and len(cands) > self.max_instances:
                cls_freq: Dict[int, int] = {}
                for _, cid, _, _ in cands:
                    cls_freq[cid] = cls_freq.get(cid, 0) + 1
                if self.split == "train":
                    cands.sort(key=lambda item: (cls_freq[item[1]], random.random()))
                else:
                    cands.sort(key=lambda item: (cls_freq[item[1]], item[0]))
                selected_cands = cands[: self.max_instances]
            else:
                selected_cands = cands

            for _, cid, py, px in selected_cands:
                m = torch.zeros((H4, W4), dtype=torch.float32)
                m[torch.from_numpy(py.copy()), torch.from_numpy(px.copy())] = 1.0
                labels_list.append(cid)
                masks_list.append(m)

        if labels_list:
            labels_t = torch.tensor(labels_list, dtype=torch.long)
            masks_t = torch.stack(masks_list, dim=0)
        else:
            labels_t = torch.zeros(0, dtype=torch.long)
            masks_t = torch.zeros((0, H4, W4), dtype=torch.float32)

        return {
            "image": image_t,
            "semantic": semantic_t,
            "labels": labels_t,
            "masks": masks_t,
            "record_idx": idx,
        }


def build_repeat_factor_sampler(
    records: List[Dict[str, Any]],
    repeat_thresh: float = 0.015,
    max_repeat: float = 3.0,
) -> WeightedRandomSampler:
    """LVIS-style square-root RepeatFactorSampler to expose tail classes every epoch."""
    n_tiles = max(1, len(records))
    cls_tile_counts = np.zeros(NUM_CLASSES + 1, dtype=np.float64)
    tile_classes: List[set] = []

    for rec in records:
        cset = {int(o["category_id"]) for o in rec.get("objects", []) if 1 <= int(o.get("category_id", 0)) <= NUM_CLASSES}
        tile_classes.append(cset)
        for c in cset:
            cls_tile_counts[c] += 1.0

    cls_rf = np.ones(NUM_CLASSES + 1, dtype=np.float64)
    for c in range(1, NUM_CLASSES + 1):
        if cls_tile_counts[c] > 0:
            freq = cls_tile_counts[c] / n_tiles
            cls_rf[c] = min(max_repeat, max(1.0, math.sqrt(repeat_thresh / freq)))

    weights = [
        max((cls_rf[c] for c in cset), default=1.0)
        for cset in tile_classes
    ]
    return WeightedRandomSampler(weights=weights, num_samples=len(records), replacement=True)


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "semantics": torch.stack([b["semantic"] for b in batch], dim=0),
        "targets": [{"labels": b["labels"], "masks": b["masks"]} for b in batch],
        "record_indices": [b["record_idx"] for b in batch],
    }
