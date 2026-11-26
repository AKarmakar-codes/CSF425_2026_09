# CS F425 Deep Learning — Assignment II (Group G09)
## Zero-Shot PCB Segmentation: `PCB-Mask2Former-v2` (ConvNeXt-Pico + BiFPN-Context + Two-Stage Spatial Query Init + Dual-Branch Halo)

> **Current Status:** The `v2.1` architecture, data preparation, calibration, and standalone inference pipelines are implemented and verified offline (`scripts/smoke_check.py`). Checked-in `checkpoints/best_*.ckpt`, `*_stats.json`, `results/plots/*`, and `results/{semantic,instance}/*` are still pending the Kaggle GPU training, calibration, and DSLR evaluation runs documented below.

This repository defines our zero-shot cross-dataset PCB segmentation pipeline for **CS F425 Assignment II**. Once trained on the **152 official source boards** (**Graph-F** and **Graph-W**, $r_i = 1.0 \implies A_i = 1.0$), the unified compact student (`14,393,720` inference parameters, $E_i = 1.1000\times$) is threshold-calibrated strictly on source validation, frozen, and evaluated zero-shot on unseen **CVL PCB DSLR** target photographs ($4928 \times 3280$).

---

## 1. Unified Architecture & Re-Engineered Mechanisms

1. **Backbone (`ConvNeXtPicoBackbone` + `detail_stem`, ~8.55M params):**
   Self-contained pure-PyTorch ConvNeXt-Pico (`depths=(2,2,6,2)`, `dims=(64,128,256,512)`, $7\times 7$ depthwise kernels, `timm` `convnext_pico.d1_in1k` init at training time only) paired with an overlapping $3\times 3$ `1/2 → 1/4` edge detail stem (`~19k` params) protecting tiny `0402` passives.
2. **Pixel Decoder (`BiFPNContextPixelDecoder`, `C = 192`):**
   Pure-PyTorch multi-scale fusion combining 2-layer Pre-LN global self-attention on `p5` (`1/32`, 1,024 tokens) with a bidirectional depthwise-separable BiFPN (`p5 → p4 → p3 → p2` with `detail` skip, then `p2 → p3 → p4 → p5`) and Squeeze-and-Excitation recalibration, exposing `pixel_decoder.mask_features_out` (`1/4` scale) as the differentiable Grad-CAM hook layer.
3. **Two-Stage Spatial Query Initialization + Dual-Branch Halo Decoder (`L = 6, Q = 200, C = 192`):**
   * **Stage 1 (`_select_two_stage_queries`):** Scores multi-scale encoder levels `[p3, p4, p5]` with CenterNet focal prior (`bias = -4.595`), promotes $3\times 3$ local spatial peaks to prevent large ICs from saturating `topk`, and seeds `200` DINO-style mixed queries supervised by scale-routed CenterNet Gaussian focal loss (`loss_enc`).
   * **Stage 2 (`Mask2FormerDecoderLayer`):** Predicts image-conditioned $M_0$ before Layer 0 and refines coarse-to-fine (`[1/32 → 1/16 → 1/8] × 2`) in Pre-LN order (`Masked Cross-Attn → Self-Attn → FFN`) with fp32 softmax stability and empty-row unblocking (`safe_allow`). When `use_halo=True`, tight un-dilated masks drive segmentation updates while a gated shared-K/V halo branch (`scale_halo_kernels = (3, 3, 1)`) reads nearby silkscreen cues (`U`/`IC`, `SW`/`S`, `R`/`C`) for `class_head`.
4. **Decoupled Long-Tail & Sharp-Boundary Supervision:**
   * **Foreground-Only Seesaw Loss (`seesaw_fg`):** Keeps `no-object` (class `0`) out of Seesaw class counts with fixed `weight_no_obj = 0.1` while balancing rare foreground classes `1..25`.
   * **Area-Preserving `1/4` Target Extraction + PointRend (`K = 12,544`) + Multi-Scale (`1/4` + `1/8`) Localized Laplacian Boundary Loss:** Recovers sub-block and `0.50x`-scaled tiny passives during `1024 -> 256` downsampling, deterministically injects tiny-object coordinates (`<= 64 px` at `1/4`) into PointRend sampling, and computes `1/4` + `1/8` Laplacian gradient alignment within local per-instance ROIs (`IGNORE_ID = 255` masked out).
5. **Single-Source YAML Config & Zero-Shot Enforcement (`src/config.py` + `config.yml`):**
   * Data prep, training, calibration, and `build_repeat_factor_sampler` read defaults dynamically from `config.yml`; `validate_source_only_tiles` requires the v2 manifest, applied Graph-W ignore map, source-only domains, `r_i <= 1.5`, and matching disjoint board-group records before training or calibration begins. High-token `p3` decoder layers use gradient checkpointing; `p4` layers do not.

---

## 2. Parameter Budget & Controlled Ablation Matrix

**Q2 validation-label limitation:** Graph-F provides exact semantic palette masks, while its instance targets are provisional connected-component/watershed splits; its handoff metadata notes that touching objects may merge and disconnected parts may fragment. Graph-W masks are estimated SAM outputs, with QC flags mapped to ignore. Q2 source-validation scores therefore measure agreement with these prepared labels and must not be presented as human-verified instance-ground-truth scores.

| Run ID | Variant | Inference Params ($P_i$) | Ceiling (`23.6M`) | Efficiency ($E_i$) | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Run 0** | Ported Assignment-I (`YOLOv8s-seg`) | `11,799,771` | Pass | `1.1000×` | Mandatory Asgt-I baseline |
| **Run 1** | Static Query Vanilla (`--no-two-stage --no-halo --no-pointrend --cls-loss ce`) | `13,868,377` | Pass | `1.1000×` | Vanilla Mask2Former baseline |
| **Run 2** | Static Query Re-Engineered Bundle (`--no-two-stage`) | `14,313,055` | Pass | `1.1000×` | Combined upgrades without Two-Stage / `loss_enc` (pair with `--with-single-factor` for E2 single-factor runs) |
| **Run 3** | **Full `PCB-Mask2Former-v2` (Winner)** | **`14,393,720`** | **Pass (`~9.2M` buffer)** | **`1.1000×`** | **Deployed unified Q1+Q2 student (`+Two-Stage & loss_enc`)** |

*Efficiency multiplier per official PDF Section 6 formula:* $E_i = \text{clip}\!\left(\sqrt{23{,}600{,}000 / 14{,}393{,}720},\, 1,\, 1.10\right) = \mathbf{1.1000}$.

---

## 3. Execution Guide (Clean-Room Setup, Training, Calibration & Inference)

### 3.1 Environment & Preflight Smoke Check
```bash
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 scripts/smoke_check.py
```
`smoke_check.py` verifies exact parameter count (`14,393,720`), `IGNORE_ID=255` handling, finite gradients across `pixel_decoder.mask_features_out`, and `strict=True` output parity across `inference_semantic.py` and `inference_instance.py`.

### 3.2 Source Data Preparation (`Handoff Folder` + `GraphPCB`)
```bash
bash scripts/run_step1_kaggle.sh [--graphpcb /path/to/GraphPCB]
```
Executes `src/semantic/prepare_source.py` (auto-discovering `GraphPCB` across `--graphpcb`, `$GRAPHPCB_DIR`, `data/GraphPCB`, `/kaggle/input/**`, or `~/.cache/kagglehub/**`, or failing clearly if absent) to build `data/prepared_tiles_v2` (`1024×1024` tiles, `256px` overlap, Graph-F watershed splitting with `1px` `ignore=255` seams, Graph-W SAM QC masks with `ignore_bbox_map.png` explicitly applied so all flagged/ignored regions become `semantic=255` and `instance_id=0`, and a physical-board stratified split covering `23/25` classes in val without board leakage — `CRA` and `V` each occur in only one physical board group and stay in train).

### 3.3 Controlled Ablations, Calibration & Plotting
```bash
# Optional Gate: 4-tile micro-batch overfit check (batch_size=min(4, --batch-size), default 2 -> 2 batches/epoch, 75 epochs)
python3 scripts/train_student.py --sanity-overfit --tiles-dir data/prepared_tiles_v2

# Full Run 0 + Runs 1..3 Suite (fails loudly if Run 0 weights missing unless --allow-skip-run0), Source-Val Calibration, Winner Export & Plots
bash scripts/run_ablation.sh --tiles-dir data/prepared_tiles_v2 --epochs 80
```
Outputs:
- Winner checkpoints with source-calibrated global and shrinkage-smoothed per-class thresholds: `checkpoints/best_semantic.ckpt` & `checkpoints/best_instance.ckpt`
- Measured validation metrics & threshold sweeps: `semantic_stats.json` & `instance_stats.json`
- Measured charts: `results/plots/{loss_curves,validation_metrics,threshold_sweeps,per_class_threshold_sweeps,class_metrics,ablation_tradeoff}.png` (+ `.svg` and `plot_manifest.json`)

For unattended Slurm execution of Runs 1–3 with automatic epoch-level checkpoint recovery, Home backup syncing (`--backup-dir`), and per-run `--stats-only` calibration:
```bash
bash scripts/hpc_prepare_env.sh --download-wheels --cache-backbone
sbatch scripts/hpc_train_all.sh
```

### 3.4 Standalone Zero-Shot DSLR Inference & Grad-CAM (`Zero src/ Imports`)
Both inference pipelines use only `torch`, `numpy`, `cv2`, and `PIL` with `1024×1024` sliding windows (`stride=768`), deterministic studio-table suppression (`detect_board_mask`), and differentiable Grad-CAM on `pixel_decoder.mask_features_out`:

```bash
# Question 1: Semantic Segmentation (2D Hann blending + semantic class Grad-CAM)
bash run_semantic.sh data/pcb_dslr_samples results/semantic --gradcam

# Question 2: Instance Segmentation (Clipped Mask-IoU/containment NMS + enforces >=5 Grad-CAMs on >=3 boards for dir inputs)
bash run_instance.sh data/pcb_dslr_samples results/instance --gradcam
```
Outputs:
- **Semantic (`results/semantic/`):** `<board_id>_rgb.png`, `<board_id>_overlay.png`, `<board_id>_black_masks.png`, `<board_id>_gradcam.png`, `<board_id>_semantic.json`, `class_legend.png`, `run_manifest.json`.
- **Instance (`results/instance/`):** `<board_id>_rgb.png`, `<board_id>_overlay.png`, `<board_id>_black_masks.png` (pure `(0,0,0)` + canonical `DISPLAY_RGB`), `<board_id>_instances.png` (white outlines + integer IDs), `<board_id>_instance_ids.png` (`uint16`), `<board_id>_gradcam.png` + `<board_id>_gradcam_01..05.png`, `<board_id>_instances.json`, `class_legend.png`, `run_manifest.json`.

---

## 4. Zero-Shot Integrity & Non-Graded Auxiliary Teacher Separation
- Target DSLR boards, Zenodo IC boxes, and our non-graded auxiliary diagnostic teacher (`scripts/train_teacher_yolo.py` using `yolov8l-seg.pt` + `scripts/offline_teacher_dslr.py` + SAM — distinct from the instructor's blinded `YOLO26-L` grading reference) never touch student weights, checkpoint selection, or threshold calibration.
- Checked-in `checkpoints/best_*.ckpt` and `results/{semantic,instance,plots}/*` remain pre-rebuild legacy ResNet-18 (`18,744,410`-param) placeholders until regenerated on Kaggle GPU.
- All `*_stats.json` metrics and `results/plots/*` charts reflect source-domain validation unless explicitly labeled `pseudo_metrics` on public diagnostic samples.
