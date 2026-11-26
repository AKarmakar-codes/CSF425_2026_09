# Master Architecture Specification & Execution Plan (v2.1 — Unified Architecture & Built Implementation)
**Course:** CS F425 Deep Learning — Assignment II (Zero-Shot PCB Segmentation)  
**Group:** G09 | **Deadline:** 6 December 2026 (No extension)  
**Target:** Maximum possible marks (60/60) with minimal wasted GPU sessions during end-semester exams

---

## 0. Executive Verdict on the Repository Transition (Pre-Rewrite Run vs. Rebuilt v2.1 Code)

An audit of the **pre-rewrite ResNet-18 checkpoint** (`checkpoints/best_run3_full.ckpt`, Epoch 48, `18,744,410` params) showed **why earlier validation performance stalled (`macro_F1 = 0.2104`, `mIoU = 0.1387`, `C1 = 0.1925`) — and what the v2.1 rebuild fixes before Kaggle retraining:**

1. **Why Epoch 48 failed:** In [`checkpoints/run3_full_history.json`](checkpoints/run3_full_history.json) and `checkpoints/best_run3_full.ckpt`, `train_loss_semantic` dropped to `0.1181` and `train_loss_dice` to `0.1220`, while `val_macro_f1` flatlined around `0.1818–0.1938` with cosine LR decayed to `1.0e-6`.
2. **Pre-rewrite defects resolved in v2.1 source:** The prior implementation used ResNet-18, single-branch Halo with scale-mismatched dilation (`16px`/`32px`/`64px`), no empty-row softmax fallback, Seesaw poisoned by class `0`, zero online augmentations, full-map mask loss dilution, and an unstratified validation split missing 5 classes.
3. **Data & Artifact Status:** `semantic_stats.json` and `instance_stats.json` have been reset to `"pending_retraining_measured_evaluation"` until the rebuilt **v2.1 `ConvNeXt-Pico` (`14,393,720` params)** suite trains on `data/prepared_tiles_v2` and writes real measured outputs (`checkpoints/best_semantic.ckpt` and `checkpoints/best_instance.ckpt` currently retain legacy ResNet-18 weights until retraining).

---

## 1. Grading Economics & Hard Constraints (Per `DL_CSF425_Assignment-II.pdf`)

### 1.1 Mark Breakdown (60 Total)
| Track | Blinded Teacher Score | Method / Re-engineering | Ablations / Analysis | Grad-CAM & Renders | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1 Semantic** | **12** ($M_1^{\text{benchmark}}$) | 5 | 4 | 3 | **24** |
| **Q2 Instance** | **16** ($M_2^{\text{benchmark}}$) | 6 | 4 | 4 | **30** |
| **Submission & Org** | — | — | — | 6 (All-or-Nothing) | **6** |

> **Strategic takeaway:** **28 / 60 marks** come directly from blinded agreement ($C_1, C_2$) with the Instructor's frozen `YOLO26-L + SAM` DSLR pseudo-labels, **and 32 / 60 marks** come from architectural re-engineering quality, controlled ablations (including Assignment-I baseline), Grad-CAM rigor, exact output formats, and clean standalone reproducibility.

### 1.2 Utility & Parameter Sweet Spot
$$C_{1,i} = 0.75 F_{1,\text{sem},i}^{\text{ps}} + 0.25\,\text{mIoU}_i^{\text{ps}}, \qquad C_{2,i} = 0.75 F_{1,\text{inst},i}^{\text{ps}} + 0.25\,\text{AP}_{50,i}^{\text{ps}}$$

$$E_i = \text{clip}\!\left(\sqrt{\frac{P_{\max}}{P_i}},\, 1,\, 1.10\right), \qquad A_i = \min\!\left(1,\, \frac{1.5}{r_i}\right), \qquad U_{q,i} = C_{q,i} \cdot E_i \cdot A_i$$

* **Hard ceiling:** $P_{\max} = P(\text{YOLO26-M-seg}) \approx 23.6\text{M}$ (exact value depends on the Instructor's pinned fused checkpoint). Exceeding $P_{\max}$ gives **0 benchmark marks**.
* **Max efficiency bonus ($E_i = 1.10\times$):** Requires $P_i \le P_{\max} / 1.21 \approx 19.504\text{M}$ when $P_{\max}=23.6\text{M}$.
* **Safety target:** **Keep deployed inference parameters well below $19.504\text{M}$ (v2.1 winner sits at `14,393,720` params).** That locks in $E_i = 1.1000\times$ with a `5.11M` buffer even if the Instructor's fused YOLO26-M-seg count turns out lower.
* **Data rule:** Keep $r_i = 1.0 \implies A_i = 1.0$ (152 official Graph-W + Graph-F source boards only). **Zero** DSLR images or DSLR teacher pseudo-labels may ever touch weights, threshold calibration, or checkpoint selection.
* **Verification:** [`scripts/smoke_check.py`](scripts/smoke_check.py) checks exact v2.1 parameter counts, official $\text{clip}(\sqrt{P_{\max}/P_i}, 1, 1.10)$, backward Grad-CAM flow, and `strict=True` parity in `inference_semantic.py` + `inference_instance.py`.

---

## 2. Empirical Audit of Pre-Rewrite Baseline (`best_run3_full.ckpt`, Epoch 48 ResNet-18)

Diagnostics on 6 validation tiles (`val.json`) using the legacy pre-rewrite ResNet-18 checkpoint (`checkpoints/best_run3_full.ckpt`, `epoch=48`, `18,744,410` params) revealed the root causes fixed in v2.1:

### 2.1 Is Halo Attention Currently Implemented Correctly? — **VERDICT: NO (4 Concrete Defects)**

1. **Defect A — Single-Branch Instead of Dual-Branch:**
   * [`src/models/transformer_decoder.py`](src/models/transformer_decoder.py) (`TransformerDecoderLayer`, lines 85–133) contains only **one** `cross_attn`. When `use_halo=True`, the dilated attention mask is applied to the single query stream feeding **both** `class_head` and `mask_embed_head`. The tight mask $M_{l-1}$ is never preserved for mask refinement, directly blurring boundaries between crowded passives.
2. **Defect B — Scale Math Bug (16px / 32px / 64px Bloat Instead of 8px Silkscreen Halo):**
   * Line 63 of `transformer_decoder.py` claims: *"Expands receptive field by 2px on 1/4 feature map (= 8px on 1024x1024 tile)"*. **This is mathematically false.**
   * `TransformerDecoderLayer` receives `[p3 (1/8), p4 (1/16), p5 (1/32)]`, **not** `1/4` features.
   * A fixed $5 \times 5$ (`radius=2`) dilation therefore expands attention by **16 px** on `p3`, **32 px** on `p4`, and **64 px** on `p5` ($128 \times 128\text{ px}$ halo box on $32 \times 32$!).
   * **Measured on `best_semantic.ckpt` Tile 0:**
     | Decoder Layer | Feature Scale | Raw Mask Cov | Dilated Mask Cov | Bloat Factor | Queries Completely Empty After Bilinear Downsample (`>0.5`) |
     | :---: | :---: | :---: | :---: | :---: | :---: |
     | Layer 1 | `64x64` (`1/16`) | `0.0085` | `0.0246` | **2.89×** | **14.0%** (`21/150` queries) |
     | Layer 2 | `32x32` (`1/32`) | `0.0130` | `0.0444` | **3.42×** | **30.0%** (`45/150` queries) |
     | Layer 3 | `128x128` (`1/8`) | `0.0141` | `0.0228` | **1.62×** | **10.0%** (`15/150` queries) |
     | Layer 4 | `64x64` (`1/16`) | `0.0165` | `0.0351` | **2.13×** | **6.7%** (`10/150` queries) |
     | Layer 5 | `32x32` (`1/32`) | `0.0182` | `0.0544` | **2.99×** | **20.7%** (`31/150` queries) |
3. **Defect C — All-Masked Softmax Collapse Bug:**
   * When bilinear downsampling shrinks a tiny `0402` mask at `32x32` or `64x64` below `0.5`, `(dilated_mask > 0.5)` is all `False` for `14%–30%` of queries!
   * `HaloDilatedCrossAttention.forward()` (lines 76–79) adds `-10000.0` to **every** key and immediately applies `F.softmax(scores, dim=-1)` with **no empty-row fallback** (unlike standard Mask2Former and `LegacyStudent.QLayer`). Subtracting a uniform `-10000.0` from all logits cancels out in softmax, silently dumping those queries into **unmasked attention over the entire background**.
4. **Defect D — Deviation from Core Mask2Former Mechanics:**
   * **Missing 2D positional encoding** on image keys (`feature_flat`) — queries have no `(y, x)` spatial coordinate awareness in cross-attention.
   * **Inverted layer order:** `Self-Attn -> Cross-Attn -> FFN` (Post-LN, adding `query + query_pos` outside the residual stream every layer) instead of Mask2Former's `Masked Cross-Attn -> Self-Attn -> FFN` (Pre-LN, `pos` added inside attention only).
   * **No $M_0$ initial mask & backwards scale order:** Layer 0 runs unmasked over `p3` (`128×128 = 16,384` tokens, driving VRAM up and forcing `batch_size=2`) instead of computing initial $M_0$ from initial query embeddings and decoding **coarse-to-fine (`1/32 -> 1/16 -> 1/8`)**.
   * `cur_mask = mask_logits.sigmoid()` is **not detached** before binary thresholding.

### 2.2 Six Additional Root Causes Found in Losses, Data, & Inference

1. **Seesaw Loss Poisoned by Class `0` (`no-object`) Counts (`src/models/criterion.py`, `src/losses/seesaw_loss.py`):**
   * `SetCriterion.__init__` defines `cls_weights[0] = 0.1` and **never uses it**. Instead it passes all `B * Q` queries (~90% unmatched `no-object`) into `SeesawLoss.update_counts()`.
   * Because $N_0 \gg N_{\text{fg}}$, Seesaw's mitigation factor $(N_j / N_0)^p$ crushes the false-positive penalty on unmatched background queries by `20×–1000×`!
   * **Empirical proof on 6 sample val tiles (`best_semantic.ckpt` @ `0.25`):** `cls 2 (C)` hit `F1 = 0.835`, `cls 11 (IC)` `F1 = 0.360`, yet **`cls 1 (R)` collapsed to `F1 = 0.101`** (on Tile 0, **144/150 queries** predicted `no-object` and **0 queries** predicted `R` despite GT containing `R`!), while non-present classes `J (cls 5)`, `TP (cls 10)`, `LED (cls 22)` hallucinated `~46,000` false-positive pixels!
2. **Zero Online Training Augmentation (`scripts/train_student.py`):**
   * `PCBTileDataset.__getitem__` performs **no** flips, 90° rotations, random scale-crops, or color jitter. Even `DSLRPhotometricAugmentation` in `src/semantic/prepare_source.py` was left completely unused! Result: pure memorization of 131 training boards.
3. **Full-Map (`256×256`) Focal Loss Dilution:**
   * Averaging focal BCE across all `65,536` pixels of a `256×256` mask reduces gradient weight on a $4\times 4$ `0402` component to `0.02%`. Standard Mask2Former uses **PointRend importance sampling** ($K = 12,544$ points).
4. **Unbounded Semantic Aggregation & `semantic_ce_loss` Clamping Bug (`train_student.py` line 191, `inference_semantic.py` line 563):**
   * `sem_p = einsum("qc,qhw->chw", probs, masks_up)` sums > `1.0` wherever queries overlap (**measured mean FG `max_prob` = `1.6907` on 6 val tiles; `results/semantic/sample_semantic.json` shows `mean_confidence = 7.2675`!**).
   * In `semantic_ce_loss()`, `(1.0 - sem_probs.sum(1)).clamp(min=1e-4)` breaks background probability gradients whenever foreground sums exceed `1.0`.
5. **Unstratified Validation Split Missing 5 Classes (`prepared_tiles/manifest.json`):**
   * The legacy `v1` `seed=42` split (`21` boards, `600` tiles) put **ZERO validation instances** of **`RA`, `M`, `CRA`, `V`, `QA`**, and only **4** each of **`T`** and **`S`**. In `v2.1`, `SemanticAccumulator` reports both the PDF Section 6 supported-class `utility_C1` and `utility_C1_all_seen` (which averages `0.0` F1 for any hallucinated absent class), and both training checkpoint selection and `calibrate_and_eval.py` threshold selection optimize `utility_C1_all_seen` so absent-class hallucinations are penalized directly.
6. **Inference / Visualization Bugs to Fix Early:**
   * `inference_semantic.py` hooks `mask_features_conv.conv` (pre-GN/ReLU) for Grad-CAM on only 1 query; Q2(c) explicitly requires mask-conditioned Grad-CAM on **at least 5 instances across at least 3 DSLR boards** with documented layer/score/query analysis.
   * `ASSIGNMENT 2/data/pcb_dslr_download/cvl_pcb_dslr_1.zip` (`5.7 MB`) is truncated/corrupt (`ends with EOCD: False`); valid full DSLR samples (`4928×3280`) exist in `ASSIGNMENT 2/data/pcb_dslr_samples/` (`pcb1_rec1.jpg`, `pcb10_rec1.jpg`, `pcb11_rec1.jpg`, `pcb12_rec1.jpg`, `pcb13_rec1.jpg`).
   * Baseline portability: `ASSIGNMENT 1/checkpoints/best_segment.ckpt` (`YOLOv8m-seg`, `27.25M`) exceeds `23.6M`, whereas [`ASSIGNMENT 1/checkpoints/supporting/trial_1_yolov8s_seg.pt`](../ASSIGNMENT%201/checkpoints/supporting/trial_1_yolov8s_seg.pt) (`~11.8M`) and [`rtmdet_tiny_640.ckpt`](../ASSIGNMENT%201/checkpoints/supporting/rtmdet_tiny_640.ckpt) are compliant Assignment-I baselines!

---

## 3. Unified Re-Engineered Architecture (`PCB-Mask2Former-v2` with Two-Stage Spatial Query Init)

### 3.1 Finalized Design Choices & Rejection of Redundant Variants / Inference OCR
1. **Single Unified Architecture (`ConvNeXt-Pico + BiFPN-Context + Mask2Former-v2`):**
   * Instead of maintaining multiple redundant backbone/neck combinations, the final architecture standardizes on **`ConvNeXtPicoBackbone` (`detail_stem` enabled) + `BiFPNContextPixelDecoder` (`C = 192`) + `HaloMaskedTransformerDecoder` (`L = 6, Q = 200`)** (**`14,393,720` deployed params, $E_i = 1.1000\times$**, keeping a **`5.11M` buffer** below the `19.504M` bonus cap).
   * Pure-PyTorch `BiFPNContext` restricts global transformer self-attention to `p5` (`1,024` tokens) while using fast depthwise-separable BiFPN across `p2–p5`, avoiding slow uncompiled `grid_sample` sweeps and custom C++/CUDA build hazards.
2. **Why We Reject External Inference OCR:**
   * Under Section 4 of [`DL_CSF425_Assignment-II.pdf`](DL_CSF425_Assignment-II.pdf), **every auxiliary neural module executed during student inference counts inside $P_i \le 23.6\text{M}$**. Adding a text detector + recognizer (`5M–15M+` params) forfeits the $1.10\times$ efficiency multiplier and risks disqualification.
   * Visually on real DSLR target boards (`data/pcb_dslr_samples/pcb1_rec1.jpg`, `pcb11_rec1.jpg`), laser-etched IC markings contain misleading prefixes (`L3030-C9 / R22VP9331` on STMicroelectronics ICs, `47u 10V` on caps), electrolytic/bypass caps use `EC53`/`BC214`, empty pads retain silkscreen (`BC217`), and dense `0402`/`0603` SMD passives often lack individual adjacent text. High-res `detail_stem` (`1/2 -> 1/4`) + optional Dual-Branch Halo exploit visual stroke context natively with `~19k` params.
3. **Literature Justification for Two-Stage Spatial Query Initialization (Mask DINO / DINO / Deformable DETR):**
   * *Small-object static-query bottleneck:* Standard **Mask2Former** (Cheng et al., CVPR 2022, `arXiv:2112.01527`) relies on prior-free static query embeddings (`nn.Embedding(Q, C)`). On COCO `val2017` (`ResNet-50`, 50 epochs), overall accuracy reaches `43.7 AP` (`64.8 AP_L` on large objects), whereas small objects drop to `23.4 AP_S`.
   * *Query instability in Layer 0:* **MP-Former** (Zhang et al., CVPR 2023, `arXiv:2303.07336`) showed that random/static query dot-product $M_0$ initialization produces inconsistent masks between consecutive layers and low query utilization.
   * *Two-stage encoder proposals rescue small objects:* **Two-Stage Deformable DETR** (Zhu et al., ICLR 2021 Oral, `arXiv:2010.04159`) adds an encoder proposal head selecting top-$K$ encoder tokens as decoder initializations, lifting COCO small-object performance from `26.4 AP_S` (`43.8 AP`) to **`28.8 AP_S` (`+2.4 AP_S`, `46.2 AP`)**.
   * *Mixed Query Selection & unified mask convergence:* **DINO** (Zhang et al., ICLR 2023, `arXiv:2203.03605`) pairs encoder coordinate anchors with learnable content flexibility (`49.4 AP` in 12 epochs), and **Mask DINO** (Li et al., CVPR 2023, `arXiv:2206.02777`) integrates dense encoder query selection directly into dot-product mask classification—improving 12-epoch COCO ResNet-50 **Mask AP from `38.7` (Mask2Former) to `41.4` (`+2.7 AP`)** with much faster convergence under limited training time.

---

### 3.2 Module-by-Module Built Specification & Verified Parameter Budget

#### Module 1 — Backbone: `ConvNeXtPicoBackbone` + High-Res Detail Stem (`~8.55M` params)
* Built cleanly in [`src/models/backbone.py`](src/models/backbone.py) (`depths=(2,2,6,2)`, `dims=(64,128,256,512)`, $7\times 7$ depthwise kernels, ImageNet-1K `convnext_pico.d1_in1k` weights loaded during training via `timm` with zero `timm` dependency in `inference_*.py`).
* Parallel overlapping `detail_stem` (`3 -> 32 -> 64` via `stride=2`, $3\times 3$ convs, `~19k` params) preserves sub-`16px` passive & silkscreen edges bypassed by the `4×4, stride=4` ConvNeXt patchify stem.
* Stem + stage-1 freeze runs only for epochs `1..3`; afterwards `backbone_lr = 0.2 × lr`.

#### Module 2 — Pixel Decoder: `BiFPNContextPixelDecoder` (`C = 192`, Grad-CAM Hook Layer)
* Implemented in [`src/models/pixel_decoder.py`](src/models/pixel_decoder.py) (and mirrored in standalone inference scripts):
  1. $1\times 1$ GroupNorm lateral projections (`res2..res5` + `detail -> 192`).
  2. **2-layer Pre-LN Transformer Self-Attention (`CoarseContextBlock`) on `p5` (`1/32`, `1,024` tokens)** with 2D sinusoidal PE for board-wide component layout context.
  3. **Bidirectional FPN (`p5 -> p4 -> p3 -> p2` with `detail` skip, then `p2 -> p3 -> p4 -> p5`)** using weighted normalized fusion + depthwise-separable convs + Squeeze-and-Excitation (`BiFPNLevel`).
  4. **`mask_features_out` (`1/4` resolution, `256×256` on `1024×1024` tiles):** Spatial $3\times 3$ Conv + GroupNorm + GELU — exact named hook point (`pixel_decoder.mask_features_out`) for differentiable Q1 & Q2 Grad-CAM.

#### Module 3 — Two-Stage Spatial Query Initialization + Dual-Branch Halo Decoder (`L = 6, Q = 200, C = 192`)
Implemented in [`src/models/transformer_decoder.py`](src/models/transformer_decoder.py) (`~80.7k` params for Two-Stage Query Init):
1. **Stage 1 — Multi-Scale Encoder Scoring & Spatial Peak NMS (`_select_two_stage_queries`):**
   * Each multi-scale level `lvl` $\in \{p_3 (1/8), p_4 (1/16), p_5 (1/32)\}$ adds learnable `enc_level_embed[lvl]`, passes through shared `enc_norm` and `enc_cls_head` (`Linear(192, 25)` initialized with CenterNet prior `bias = -4.595`, `p = 0.01`).
   * **Spatial Peak Promotion (anti-saturation for crowded PCBs):** Computes foreground objectness `s = max_c sigmoid(enc_logits_l)` and checks $3\times 3$ local maxima (`s >= max_pool2d(s, 3, 1, 1) - 1e-6`). Non-peak interior pixels inside large ICs are ranked below genuine peaks (`where(is_peak, s, 0.25*s - 1.0)`), ensuring a single large IC never steals dozens of `topk` slots from tiny `0402` passives.
   * **DINO Mixed Query Initialization:** Picks top-$Q$ (`200`) locations globally across `p3, p4, p5`:
     $$\text{query}_0 = q_{\text{feat}} + \text{enc\_feat\_proj}(\text{sel\_feat}), \qquad \text{query\_pos} = \text{enc\_pos\_proj}(\text{sel\_pos}) + q_{\text{embed}}$$
     combining image-grounded spatial coordinates & encoder semantics with per-slot diversity priors.
2. **Stage 2 — Pre-LN Masked Transformer Decoder (`M_0` + Layers `1..6` Coarse-to-Fine `[1/32 -> 1/16 -> 1/8] × 2`):**
   * Initial image-conditioned $M_0$ predicted BEFORE Layer 0 using `query_0 * mask_features`.
   * Exact Mask2Former Pre-LN order: **Masked Cross-Attn -> Query Self-Attn -> FFN**, with 2D sinusoidal PE on image keys, detached binary masks, float32 softmax precision, and mandatory empty-row unblocking (`safe_allow`) when small masks downsample below `0.5`.
   * **Memory Handling at `1024×1024` (`batch_size=2`):** The current implementation checkpoints only the high-token `p3` decoder layers (`16,384` tokens; about `200 MiB` fp32 score matrix per branch); `p4` layers (`4,096` tokens) are not checkpointed to reduce recomputation. Both training and standalone inference timing/VRAM (`inference_ms_per_tile`, `ms_per_board`, `peak_vram_mb`) are profiled on the target GPU by `scripts/smoke_check.py --profile-1024`, `scripts/calibrate_and_eval.py`, and `inference_*.py` (`run_manifest.json`).
   * **Scale-Calibrated Dual-Branch Cross-Attention (`use_halo=True`):** Tight un-dilated mask $M_{l-1}$ feeds segmentation updates; shared-K/V gated residual halo branch dilates ONLY on fine maps (`scale_halo_kernels = (3, 3, 1)` for `1/8`, `1/16`, `1/32`) to feed `class_head`.

#### Module 4 — Exact Measured Parameter Budget (`scripts/smoke_check.py`, `Q = 200, C = 192`)
| Configuration | Verified Total / Inference Params ($P_i$) | Ceiling ($P_{\max}=23.6\text{M}$) | Efficiency Bonus ($E_i$) | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Run 1 (`run1_vanilla`):** Static Query, `--no-two-stage --no-halo --no-pointrend` | **`13,868,377`** | Pass | **`1.1000×`** | Vanilla Mask2Former baseline |
| **Run 2 (`run2_ablate_static_query`):** Static Query (`--no-two-stage`), Halo + PointRend + Seesaw + Bnd | **`14,313,055`** | Pass | **`1.1000×`** | Controlled ablation isolating Two-Stage Query Init |
| **Run 3 (`run3_full` Winner):** **Two-Stage Query Init + Dual-Branch Halo + PointRend + Seesaw + Bnd** | **`14,393,720`** | **Pass (`~9.2M` below $P_{\max}$)** | **`1.1000×`** | **Primary deployed student (`+80,665` params)** |

---

## 4. Losses, Imbalance Handling, & Inference Calibration

### 4.1 Fixing the Three Training Criterion Bugs
1. **Classification Loss (Re-Engineered Mechanism #2 — Decoupled Imbalance Control):**
   * **Never** feed unmatched class `0 (no-object)` into Seesaw class counts!
   * Use **Masked/Matched Foreground Balancing + Fixed Objectness Down-Weighting (`weight_no_obj = 0.1`)**:
     * Either apply `weight = [0.1, w_1, ..., w_25]` cross-entropy / **Logit-Adjusted CE** (`logits[:, 1:] + tau * log(pi_c)`) OR apply **Seesaw strictly over foreground classes `1..25` for matched queries** while supervising `no-object vs foreground` objectness cleanly with standard weighted CE (`0.1`).
     * Test Foreground-Seesaw vs Logit-Adjusted CE (`tau = 0.5`) vs Standard Weighted CE (`0.1`) in Test E2!
2. **Area-Preserving `1/4` Extraction & Point-Sampled Mask Loss (Small-Passive Protection):**
   * `PCBTileDataset.__getitem__` uses block-recovery `1/4` downsampling plus explicit vanishing-UID recovery so sub-block and `0.50x`-scaled tiny `0402` targets survive at `256×256` instead of disappearing under `INTER_NEAREST`. `SetCriterion` uses `max_pool2d` ignore propagation so `1px` `255` seams never mask out valid matched components.
   * Replace full-`256×256` focal averaging in `SetCriterion._loss_masks` and `HungarianMatcher` with **PointRend importance sampling** ($K = 12,544$ points per mask: 75% uncertain contours + uniform random, plus deterministic pixel injection for tiny foreground components $\le 64\text{ px}$ at `1/4` scale).
   * Combine `weight_mask = 5.0` (BCE on sampled points) + `weight_dice = 5.0` (Dice on `1/4` mask).
3. **Multi-Scale Localized Laplacian Boundary Loss (Re-Engineered Mechanism #3):**
   * Applies discrete `3×3` Laplacian gradient alignment across **two scales** (`1/4` fine `±4px` ROI weighted `0.7` + `1/8` coarse pooled ROI weighted `0.3`, excluding `IGNORE_ID=255`) rather than diluting edges across empty background! This directly enforces razor-sharp separation between adjacent `0402`/`0603` passives and ICs.
4. **Scale-Routed CenterNet/CornerNet Dense Encoder Focal Loss (`SetCriterion._loss_encoder_dense`, `weight_enc = 1.0`):**
   * Because top-$K$ selection alone is non-differentiable with respect to ranking logits, `enc_cls_head` outputs on `[p3, p4, p5]` receive dense scale-routed supervision cleanly computed from GT component centroids and areas (`<56 px -> p3 (1/8)`, `56..144 px -> p4 (1/16)`, `>=144 px -> p5 (1/32)`, concave fallback guaranteed inside the mask).
   * Uses penalty-reduced Gaussian CenterNet focal loss ($\alpha=2, \beta=4$, peak `1.0` at centroid, off-center Gaussian capped at `< 0.95`) computed in fp32 `binary_cross_entropy_with_logits` for AMP stability, ignoring all `IGNORE_ID=255` regions cleanly.

### 4.2 Unified Semantic & Instance Inference Without Confidence Bloat
* **Q1 Semantic Map (Fixing `mean_confidence = 7.27`):**
  * Instead of unnormalized `sum_q P_q(c) * sigmoid(M_q)`, compute **Mask2Former query probability product cleanly** AND suppress duplicate queries OR normalize via background channel:
    $$S_{\text{raw}, c}(h, w) = \sum_{q=1}^{Q} P_q(c)\,\sigma(M_q(h, w)), \qquad c \in \{1,\dots,25\}$$
    Also enforce **soft winner-take-all / capped score** (`tanh`/`min(1, ...)` or instance-to-semantic panoptic projection) and calibrate global $\tau^*$ + **shrinkage-regularized per-class thresholds $\tau_c$** strictly on source validation (`val.json`).
  * **Table Background Filter (`detect_board_mask`):** Visually verify `detect_board_mask()` on all 5 real `4928×3280` Nikon D4 boards in `data/pcb_dslr_samples/` so green/blue/black/red solder masks and metallic edge connectors are **never** accidentally cropped out while white/gray studio tables **are** zeroed.
   * **Q2 Instance Extraction:**
   * Run overlapping `1024×1024` tiles (`stride=768`, overlap `256` -> larger than most IC/connector dimensions), clipping every candidate mask directly with the board mask `bmask`.
   * Keep query predictions with `cls != 0` and calibrated score `>= tau_c` (using source-validated shrinkage `instance_class_thresholds`) and foreground pixel area `>= 4`.
   * Apply cross-tile **class-aware Mask-IoU (`>0.50`) + containment (`>0.70`) NMS** while replacing tile-border clipped fragments whenever a non-border tile captures a larger complete component.
   * Paint non-overlapping instances via **area-descending Painter's Algorithm** onto pure `(0,0,0)` black `<board_id>_black_masks.png` (exact `DISPLAY_RGB`) plus separate `<board_id>_instances.png` with white contours and unique integer `instance_id`s (`uint16`).
   * **Quantitative Validation Telemetry:** Source validation in [`scripts/calibrate_and_eval.py`](scripts/calibrate_and_eval.py) computes `macro_precision`, `macro_recall`, `macro_f1`, and `mIoU` for Q1, plus ranked `AP50`, 10-threshold COCO `mAP50_95`, `precision`, `recall`, `f1_iou50`, and matched-instance mask quality (`matched_mean_iou` and `matched_mean_dice = mean 2*IoU/(1+IoU)` over Hungarian TP matches at $\text{IoU} \ge 0.50$) for Q2, alongside `inference_ms_per_tile` and `peak_vram_mb`.

---

## 5. Data Hygiene & Augmentation Plan (`prepared_tiles` vs. `Handoff Folder`)

### 5.1 Data Audit Summary
**Q2 label-quality limitation:** Graph-F instance targets are provisional components derived from semantic masks, not original object polygons; touching objects can merge and disconnected parts can fragment. Graph-W masks are estimated SAM outputs, with flagged regions ignored. Q2 training and source-validation metrics therefore measure agreement with the prepared instance labels, not verified object-level ground truth. Report this provenance with any C2/F1/AP result.
* Both `prepared_tiles` (`v1`) and `ASSIGNMENT 2/Handoff Folder/` use `0 = bg`, `1..25 = CLASSES`, `255 = ignore`.
* **Built-in Hygiene in `src/semantic/prepare_source.py` (`prepared_tiles_v2`):**
  1. **Graph-W SAM QC:** Uses `Handoff Folder/graphw_sam_final` and explicitly applies `ignore_bbox_map.png` before tiling so **all** `flagged_for_review` and `ignore_box` pixels (including any overlapping edges/interior passives, `154,184` fg pixels across 37 boards) are masked to `semantic = IGNORE_ID (255)` and `instance_id = 0`.
  2. **Stratified Physical-Board Validation Split:** Groups all multi-view images by physical board identity (`131 train / 21 val` boards, zero leakage). Because `CRA` (`pcb_8`, 54 instances) and `V` (`pcb_7`, 41 instances) appear in only **one** physical board group across all 152 boards, locking single-group classes into `train` preserves zero-leakage validation coverage across **`23/25` classes** (up from 20/25 in v1).
  3. **Graph-F Watershed Splitting:** Splits touching passive clusters into distinct instances separated by `1px` `ignore=255` seams (`split_graphf_instances`).

### 5.2 Mandatory Online Training Augmentations & Class Sampling
In `PCBTileDataset.__getitem__` (training split ONLY):
1. **Geometric Invariance:** Random H/V flip ($p=0.5$), Random 90° rotation ($k \in \{0,1,2,3\}$), and **Random Scale Crop ($0.50\times\text{–}2.00\times$ cropped/randomly-padded to `1024×1024`)**.
2. **Photometric DSLR Domain Randomization:** Online `DSLRDomainAugmenter` (CLAHE, directional specular studio glare gradient, brightness/contrast/WB/saturation jitter, Gaussian blur, and JPEG quality compression).
3. **Repeat-Factor / Rare-Class Tile Oversampling:** `repeat_thresh = 0.015`, capped at `3×` repeat factor; tiles with `> 200` instances retain rare/diverse classes instead of truncating by UID order.
   *(Note: Standard on-the-fly augmentation and epoch sampling over the 152 source boards keep $r_i = 1.0 \implies A_i = 1.0$.)*

---

## 6. Empirical Testing & Experimental Protocol (Fast-Fail Gates)

Because end-sem exams limit available engineering hours, **never launch an overnight/long training run without passing fast empirical gates first:**

### Stage E0 — Local Diagnostics & Data Inspection (~1 hour, Local CPU)
1. **Full Val Error Audit of `best_run3_full.ckpt`:** Evaluate all 600 val tiles with threshold sweep (`0.05..0.70`) and dump exact per-class `P / R / F1 / TP / FP / FN` so we know exact baseline numbers on `R, C, IC` vs rare classes.
2. **DSLR Sample Audit (`data/pcb_dslr_samples/`):** Verify `detect_board_mask()` on all 5 real Nikon D4 DSLR images (`pcb1_rec1`, `pcb10_rec1`, `pcb11_rec1`, `pcb12_rec1`, `pcb13_rec1`) and check `cvl_pcb_dslr_1.zip` re-download if auxiliary IC-box sanity checking is desired (auxiliary check ONLY, never for tuning!).
3. **Visual Handoff Audit:** Inspect 5 `overlay_review.png` images in `Handoff Folder/graphw_sam_final` and 5 dense Graph-F tiles in `prepared_tiles` to decide whether to convert `flagged_for_review` SAM boxes -> `ignore=255` and rebuild the stratified 25-class physical-board split.

### Stage E1 — Implementation Verification & Micro-Benchmarks (~30 min, Kaggle GPU)
1. **4-Tile Micro-Batch Overfit Test (Mandatory Bug Proof):** Run `python3 scripts/train_student.py --sanity-overfit --tiles-dir data/prepared_tiles_v2` (fits 4 static tiles for 75 epochs using `batch_size=min(4, args.batch_size)` [default `2` -> `2` micro-batches/epoch for T4 VRAM safety]; verifies loss drops below `0.35 × initial_loss` with `enc`, `cls`, `mask`, `dice`, `bnd` all converging cleanly).
2. **Parameter & Standalone Verification:** Run `python3 scripts/smoke_check.py` to confirm $P_i = 14,393,720 \le 19.504\text{M}$ ($E_i = 1.1000\times$), backward gradient flow across `pixel_decoder.mask_features_out`, and `strict=True` zero-diff loading in `inference_semantic.py` + `inference_instance.py`.

### Stage E2 — Short-Horizon Controlled Factor Isolation (Optional ~2 hours, 20-epoch runs)
If extra GPU budget allows validating hyper-parameters before full 80-epoch runs:
* **Test E2.1 — Two-Stage Spatial Query Init vs Static Query Init:** Compare `--run 3` (`TwoStage=True`) vs `--run 2` (`--no-two-stage`) at 20 epochs on tiny `0402` component recall (`AP50`, `macro_F1`).
* **Test E2.2 — Dual-Branch Halo vs Clean Masked Attention:** Optionally verify `--run 3` vs `--no-halo` on ambiguous packages (`U` vs `IC`, `SW` vs `S`, `R` vs `C`).
* **Test E2.3 — Imbalance Loss Variant:** Compare Foreground-Seesaw (`seesaw_fg`) vs Logit-Adjusted CE (`logit_adj`).

### Stage E3 — Official Ablation Suite & Final Training (Q1c & Q2a Required Runs)
Run the clean 4-model single-architecture comparison under **identical source split (`data/prepared_tiles_v2`), `seed=42`, and frozen evaluation protocol** via [`scripts/run_ablation.sh`](scripts/run_ablation.sh) (which fails loudly if Run 0 weights/eval fail unless `--allow-skip-run0` is passed) and [`scripts/eval_asgt1_baseline.py`](scripts/eval_asgt1_baseline.py):
* **Run 0 (Ported Assignment-I Baseline):** Evaluate [`ASSIGNMENT 1/checkpoints/supporting/trial_1_yolov8s_seg.pt`](../ASSIGNMENT%201/checkpoints/supporting/trial_1_yolov8s_seg.pt) (`11,799,771 <= 23.6M`) on the exact unified `prepared_tiles_v2` val split (semantic union map for Q1 + native instances for Q2).
* **Run 1 (`run1_vanilla`, `13,868,377` params):** `ConvNeXt-Pico + BiFPN-Context + Static Mask2Former + Weighted CE + BCE/Dice` (`--no-two-stage --no-halo --no-pointrend --cls-loss ce --boundary-weight 0.0`).
* **Run 2 (`run2_ablate_static_query`, `14,313,055` params):** Static-query re-engineered bundle (`--no-two-stage` with Dual-Branch Halo + Foreground-Seesaw + PointRend + Multi-Scale Boundary) — Run `1 -> 2` measures the combined upgrade bundle, while Run `2 -> 3` measures the combined **Two-Stage Query Init + `loss_enc` encoder supervision module**. Pass `--with-single-factor` to `run_ablation.sh` (or Stage E2 `--no-halo`, `--cls-loss ce`, `--boundary-weight 0.0`, `--no-pointrend` flags) to isolate individual factors separately.
* **Run 3 (`run3_full`, `14,393,720` params):** **Final Unified Winner `PCB-Mask2Former-v2`** (`Two-Stage Spatial Query Init + Dual-Branch Halo + Foreground-Seesaw + PointRend + Multi-Scale Boundary Loss`), trained **80 epochs** with warmup + cosine annealing + AMP + EMA (`0.999`), selected strictly by `utility_joint = 0.5*(C1 + C2)` on source validation epochs where instance metrics run.
* **Post-Training Source-Only Threshold Calibration (`scripts/calibrate_and_eval.py`):** Sweep $\tau \in \{0.05, 0.10, \dots, 1.00\}$ on source validation for Q1 ($C_1$) and Q2 ($C_2$), writing measured [`semantic_stats.json`](semantic_stats.json), [`instance_stats.json`](instance_stats.json), calibrated `best_semantic.ckpt` / `best_instance.ckpt`, and `strict=True` verification via `scripts/export_step4_winner.py --verify-only`.

### Stage E4 — Strictly Offline Zero-Shot DSLR Diagnostics & Explainability (~1.5 hours)
1. **Run Standalone Inference (`run_semantic.sh`, `run_instance.sh`):** Process all downloaded DSLR sample boards (`data/pcb_dslr_samples/` and/or any public subset) with `--gradcam` from a **fresh Python environment**.
2. **Generate Q1(d) & Q2(c) Grad-CAM Analysis:**
   * `inference_instance.py` saves **at least 5 distinct instance Grad-CAMs per board** across $\ge 3$ DSLR boards (`<board_id>_gradcam_01..05.png` + `<board_id>_gradcam.png`), explicitly logging target `query_idx`, target class `c*`, scalar score $Y_{\text{inst}}^{(q^*)}$, and hooked `pixel_decoder.mask_features_out` (`1/4` spatial tensor).
   * Document **at least 2 concrete failure cases** on DSLR images (e.g., dense `0402` passive merging, silkscreen glare occlusion, `U`/`IC` ambiguity).
3. **Non-Graded Auxiliary Diagnostic Teacher (`YOLOv8l-seg` + SAM):**
   * Run `scripts/train_teacher_yolo.py` (`yolov8l-seg.pt`) + `scripts/offline_teacher_dslr.py` (`SAM`) strictly offline on `pcb_dslr_samples/` (`results/teacher_pseudo_labels`) as an internal auxiliary diagnostic comparison only—clearly distinct from the instructor's blinded `YOLO26-L + SAM` grading reference, and **never** used to modify weights or thresholds.

---

## 7. Exam-Week Execution Calendar (10 Days to Dec 6)

| Window | Milestone | Status / Deliverable / Exit Gate |
| :--- | :--- | :--- |
| **Day 1–2 (Completed)** | Clean Rebuild + Two-Stage Mask DINO Upgrade | Rebuilt `ConvNeXt-Pico + BiFPN-Context + Mask DINO Two-Stage Spatial Query Init + Dual-Branch Halo + PointRend + Foreground-Seesaw + CenterNet Enc Focal Loss`, mirrored into standalone `inference_semantic.py` & `inference_instance.py`, packaged via `package_for_kaggle.sh`. |
| **Day 3** | Data Prep (`prepared_tiles_v2`) + Stage **E1** (Kaggle GPU) | Run `scripts/run_step1_kaggle.sh`, `smoke_check.py`, and `--sanity-overfit` 4-tile convergence gate with pretrained `timm` ImageNet weights. |
| **Day 4–7** | Stage **E3** Main Suite (**Run 0** + **Run 1** + **Run 2** + **Run 3**) | Run `eval_asgt1_baseline.py` + `bash scripts/run_ablation.sh --tiles-dir data/prepared_tiles_v2 --epochs 80` (`Run 3` 80 epochs Winner + `Run 1`/`Run 2` ablations + source-val threshold calibration). |
| **Day 8–9** | Stage **E4** DSLR Renders, Plots & `README.md` | Generate real `semantic_stats.json`, `instance_stats.json`, `results/plots/*`, DSLR renders & 5-instance Grad-CAMs (`>= 3` boards), offline teacher diagnostic check, and write final `README.md`. |
| **Day 10 (Dec 5)** | Final Audit & Submission | Verify fresh-env `run_semantic.sh`/`run_instance.sh` + Section 8 all-or-nothing checklist; verify private repo + single ZIP before Dec 6 deadline. |

---

## 8. Mandatory Pre-Submission Checklist (6/6 All-or-Nothing Compliance)

* [ ] **Repository & Naming:** Private GitHub `CSF425_2026_09`, email subject `[CSF425_2026_09_Assignment-II]`, single attachment `CSF425_2026_09_Assignment-II.zip` (no raw datasets, no large temp caches, no SSH keys).
* [ ] **Checkpoints & Cap:** `checkpoints/best_semantic.ckpt` and `checkpoints/best_instance.ckpt` runnable, frozen on source-only data, $P_{\text{inference}} \le 19.504\text{M} < 23.6\text{M}$ ($E_i = 1.100$).
* [ ] **Standalone Purity:** `inference_semantic.py` and `inference_instance.py` + `run_semantic.sh` and `run_instance.sh` execute cleanly from a fresh `pip install -r requirements.txt` environment with **zero `src/` imports** and **zero internet weight downloads**.
* [ ] **Exact Per-Board Naming (`results/semantic/` & `results/instance/`):**
  * `<board_id>_rgb.png`
  * `<board_id>_overlay.png`
  * `<board_id>_black_masks.png` (pure `(0,0,0)` black background, canonical `DISPLAY_RGB` colors, unique integer instance IDs in Q2)
  * `<board_id>_gradcam.png` (+ `<board_id>_gradcam_01..05.png` for Q2 $\ge 5$ instances across $\ge 3$ boards)
  * `<board_id>_instances.json` (Q2)
  * `class_legend.png` and `run_manifest.json` (with `model_sha256`, `params_total`, `params_inference`, `params_trainable`, `runtime_sec`, `ms_per_board`, `peak_vram_mb`, CLI `command`, `tested_boards` dimensions, software versions, calibrated `threshold`, timestamps)
* [ ] **Measured Experiment JSONs & Plots (Zero Fabrication):**
  * `semantic_stats.json` and `instance_stats.json` carry all required Experiment JSON keys (`run_id`, `task`, `seed`, `train_loss`, `val_loss`, `val_metrics` including `AP50`, `mAP50_95`, `matched_mean_iou`, `matched_mean_dice`, `threshold_sweep`, `per_class`, plus `params_total`, `params_inference`, `params_trainable`, `runtime`, `inference_ms_per_tile`, `peak_vram_mb`, `data_source`, `threshold`, `checkpoint`, `teacher_version`, `pseudo_metrics`), plus `data_mapping.json`.
  * `results/plots/{loss_curves,validation_metrics,threshold_sweeps,per_class_threshold_sweeps,class_metrics,ablation_tradeoff}.png` (+ `.svg` and `plot_manifest.json`) — covering aggregate & per-class P/R/F1 vs threshold `[0.05..1.00]`, per-class P/R/F1 bars/curves, and parameter-vs-utility ablation tradeoffs 100% matching actual checkpoints and logged evaluation runs.
* [ ] **Zero-Shot Scientific Integrity:** Clear distinction between human-verified metrics, source-val metrics, and teacher pseudo-reference metrics ($F_1^{\text{ps}}, \text{mIoU}^{\text{ps}}, \text{AP}_{50}^{\text{ps}}$); zero target-domain tuning or Cherry-picking.
