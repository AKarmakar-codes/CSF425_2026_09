"""Authoritative 25-class PCB taxonomy, color palettes, and grading metrics helpers.

Matches `data_mapping.json` and `DL_CSF425_Assignment-II.pdf` strictly:
- Classes 1..25 (R..JP), Background 0, Ignore 255.
- Official PDF efficiency multiplier E_i = clip(sqrt(P_max / P_i), 1.0, 1.10).
"""
from __future__ import annotations

import math
import re
from typing import Optional, Tuple

import numpy as np

CLASSES: Tuple[str, ...] = (
    "R",    # 1: Resistor
    "C",    # 2: Capacitor
    "U",    # 3: Integrated Circuit (U)
    "Q",    # 4: Discrete Transistor
    "J",    # 5: Connector (J)
    "L",    # 6: Inductor
    "RA",   # 7: Resistor Array / Coil
    "D",    # 8: Diode
    "RN",   # 9: Resistor Network
    "TP",   # 10: Test Point
    "IC",   # 11: Integrated Circuit (IC)
    "P",    # 12: Plug / Pin Header
    "CR",   # 13: Crystal / Resonator / Thyristor
    "M",    # 14: Motor / Mechanical
    "BTN",  # 15: Push Button
    "FB",   # 16: Ferrite Bead
    "CRA",  # 17: Capacitor Array
    "SW",   # 18: Switch (SW)
    "T",    # 19: Transformer
    "F",    # 20: Fuse
    "V",    # 21: Varistor
    "LED",  # 22: Light Emitting Diode
    "S",    # 23: Switch (S)
    "QA",   # 24: Transistor Array
    "JP",   # 25: Jumper Link
)

NUM_CLASSES: int = 25
BACKGROUND_ID: int = 0
IGNORE_ID: int = 255
IGNORE_RGB: Tuple[int, int, int] = (255, 255, 255)

P_MAX_CEILING: int = 23_600_000
P_BONUS_CAP: int = 19_504_132

# Official Graph-F ground-truth mask RGB palette
SOURCE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (255, 0, 0),      # 1: R
    (255, 255, 0),    # 2: C
    (0, 234, 255),    # 3: U
    (170, 0, 255),    # 4: Q
    (255, 127, 0),    # 5: J
    (191, 255, 0),    # 6: L
    (0, 149, 255),    # 7: RA
    (106, 255, 0),    # 8: D
    (0, 64, 255),     # 9: RN
    (237, 185, 185),  # 10: TP
    (185, 215, 237),  # 11: IC
    (231, 233, 185),  # 12: P
    (220, 185, 237),  # 13: CR
    (185, 237, 224),  # 14: M
    (143, 35, 35),    # 15: BTN
    (35, 98, 143),    # 16: FB
    (143, 106, 35),   # 17: CRA
    (107, 35, 143),   # 18: SW
    (79, 143, 35),    # 19: T
    (115, 115, 115),  # 20: F
    (204, 204, 204),  # 21: V
    (245, 130, 48),   # 22: LED
    (220, 190, 255),  # 23: S
    (170, 255, 195),  # 24: QA
    (255, 250, 200),  # 25: JP
)

# Canonical Assignment I & II high-contrast visualization palette (pure black 0,0,0 bg)
DISPLAY_RGB: Tuple[Tuple[int, int, int], ...] = (
    (229, 57, 53),    # 1: R
    (30, 136, 229),   # 2: C
    (0, 172, 193),    # 3: U
    (142, 36, 170),   # 4: Q
    (251, 140, 0),    # 5: J
    (67, 160, 71),    # 6: L
    (109, 76, 65),    # 7: RA
    (216, 27, 96),    # 8: D
    (57, 73, 171),    # 9: RN
    (192, 202, 51),   # 10: TP
    (0, 137, 123),    # 11: IC
    (255, 179, 0),    # 12: P
    (94, 53, 177),    # 13: CR
    (3, 155, 229),    # 14: M
    (117, 117, 117),  # 15: BTN
    (253, 216, 59),   # 16: FB
    (33, 33, 33),     # 17: CRA
    (126, 87, 194),   # 18: SW
    (244, 81, 30),    # 19: T
    (46, 125, 50),    # 20: F
    (40, 53, 147),    # 21: V
    (124, 179, 66),   # 22: LED
    (84, 110, 122),   # 23: S
    (194, 24, 91),    # 24: QA
    (249, 168, 37),   # 25: JP
)

CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES, 1)}
ID_TO_CLASS = {i: c for i, c in enumerate(CLASSES, 1)}
SYMBOLS = {c.lower(): i for i, c in enumerate(CLASSES, 1)}

TYPES = {
    "resistor": 1,
    "potentiometer": 1,
    "capacitor": 2,
    "electrolytic capacitor": 2,
    "ic": 11,
    "integrated circuit": 11,
    "integrated circuit (u)": 3,
    "integrated circuit (ic)": 11,
    "transistor": 4,
    "discrete transistor (q)": 4,
    "connector": 5,
    "connector (j)": 5,
    "inductor": 6,
    "resistor coil": 7,
    "resistor array": 7,
    "diode": 8,
    "zener diode": 8,
    "resistor network": 9,
    "test point": 10,
    "plug": 12,
    "crystal": 13,
    "oscillator": 13,
    "thyristor": 13,
    "motor": 14,
    "relay": 14,
    "button": 15,
    "ferrite bead": 16,
    "capacitor array": 17,
    "switch": 18,
    "switch (sw)": 18,
    "switch (s)": 23,
    "transformer": 19,
    "fuse": 20,
    "varistor": 21,
    "led": 22,
    "light emitting diode": 22,
    "transistor array": 24,
    "jumper": 25,
    "jumper link": 25,
}

# Precomputed 24-bit RGB LUT for O(1) decoding; unmapped colors -> IGNORE_ID (255)
GLOBAL_LUT = np.full(1 << 24, IGNORE_ID, dtype=np.uint8)
GLOBAL_LUT[0] = BACKGROUND_ID
for cid, (r, g, b) in enumerate(SOURCE_RGB, 1):
    GLOBAL_LUT[(r << 16) | (g << 8) | b] = cid


def compute_efficiency_multiplier(params_inference: int, p_max: int = P_MAX_CEILING) -> float:
    """Official PDF Section 6 formula: E_i = clip(sqrt(P_max / P_i), 1.0, 1.10)."""
    if params_inference <= 0 or params_inference > p_max:
        return 0.0
    raw = math.sqrt(float(p_max) / float(params_inference))
    return float(min(1.10, max(1.0, raw)))


def map_graph_w_name(raw_name: Optional[str]) -> Optional[int]:
    """Map Graph-W XML annotation string to canonical class ID 1..25, or None if excluded."""
    if not raw_name:
        return None
    raw = " ".join(str(raw_name).lower().replace('"', "").replace("'", "").replace("_", " ").split())
    if raw.startswith("component text") or raw.startswith("pin"):
        return None
    for name, cid in sorted(TYPES.items(), key=lambda x: -len(x[0])):
        if raw == name or raw.startswith(name + " "):
            return cid
    for i, code in enumerate(CLASSES, 1):
        cl = code.lower()
        if raw == cl or raw.startswith(cl + " "):
            return i
    m = re.fullmatch(r"([a-z]+)(?:\d+)?", raw)
    if m and m.group(1) in SYMBOLS:
        return SYMBOLS[m.group(1)]
    return None


def decode_source_mask(rgb_array: np.ndarray) -> np.ndarray:
    """Decode RGB Graph-F source mask to uint8 IDs (0..25, 255=ignore)."""
    packed = (
        (rgb_array[:, :, 0].astype(np.uint32) << 16)
        | (rgb_array[:, :, 1].astype(np.uint32) << 8)
        | rgb_array[:, :, 2].astype(np.uint32)
    )
    return GLOBAL_LUT[packed]


def encode_source_mask(class_id_array: np.ndarray) -> np.ndarray:
    """Encode 2D class ID array (0..25, 255) into RGB using SOURCE_RGB."""
    h, w = class_id_array.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, color in enumerate(SOURCE_RGB, 1):
        rgb[class_id_array == cid] = color
    rgb[class_id_array == IGNORE_ID] = IGNORE_RGB
    return rgb


def encode_display_mask(class_id_array: np.ndarray) -> np.ndarray:
    """Encode 2D class ID array (0..25, 255) into RGB using DISPLAY_RGB on pure black."""
    h, w = class_id_array.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, color in enumerate(DISPLAY_RGB, 1):
        rgb[class_id_array == cid] = color
    rgb[class_id_array == IGNORE_ID] = (128, 128, 128)
    return rgb
