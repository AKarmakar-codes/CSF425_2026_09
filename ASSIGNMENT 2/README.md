# CS F425 Deep Learning — Assignment II (Group G09)
## Zero-Shot PCB Segmentation: `PCB-Mask2Former-v2` (ConvNeXt-Pico + BiFPN-Context + Two-Stage Spatial Query Init + Dual-Branch Halo)

> **Current Status:** PCB-Mask2Former-v2 is the selected unified semantic and instance segmentation model following 80-epoch source-domain training and controlled architectural ablations. The frozen checkpoints and full-resolution DSLR predictions are included.

This repository defines our zero-shot cross-dataset PCB segmentation pipeline for **CS F425 Assignment II**. Trained using the **152 official source boards** (**Graph-F** and **Graph-W**, $r_i = 1.0 \implies A_i = 1.0$), the unified compact student (`14,393,720` inference parameters, $E_i = 1.1000\times$) is threshold-calibrated strictly on source validation, frozen, and evaluated zero-shot on unseen **CVL PCB DSLR** target photographs ($4928 \times 3280$).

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
| **Run 0 (historical)** | Assignment-I YOLOv8m-seg, 640 | 27,254,123 | Above ceiling | N/A | Assignment-I reference (historical protocol) |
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
# Install a matching PyTorch/torchvision pair for your CUDA environment.
# See https://pytorch.org/get-started/locally/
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
- Both deployed checkpoints successfully load in the standalone inference pipelines. SHA256 integrity and inference parameter counts were verified independently on Kaggle.
- All `*_stats.json` metrics and `results/plots/*` charts reflect source-domain validation unless explicitly labeled `pseudo_metrics` on public diagnostic samples.


---

## 5. Final Experimental Results

### Source-validation ablations

All three Mask2Former runs were trained for 80 epochs using source-domain data.

| Run | Parameters | Semantic F1 | mIoU | Instance F1@0.5 | AP50 | Joint utility |
|---|---:|---:|---:|---:|---:|---:|
| Run 1: Vanilla | 13,868,377 | 0.3600 | 0.2629 | 0.6658 | 0.2618 | 0.4502 |
| Run 2: Static-query ablation | 14,313,055 | 0.3355 | 0.2422 | 0.6558 | 0.2541 | 0.4338 |
| Run 3: Full model | 14,393,720 | 0.3524 | 0.2566 | 0.7028 | 0.2623 | 0.4606 |

Run 3 was selected using source-validation joint utility. Compared with Run 1, instance F1 increased by 3.70 percentage points, while semantic F1 decreased by 0.76 percentage points. The full model therefore provides a better joint trade-off rather than a universal improvement.

Compared with Run 2, the two-stage query initialization and associated encoder supervision improved both segmentation tasks. This comparison supports the combined mechanism, not the independent contribution of every architectural modification.

### Final semantic results (Q1)

- Macro precision: 0.4066
- Macro recall: 0.3387
- Macro F1: 0.3524
- mIoU: 0.2566
- C1: 0.3284
- U1: 0.3612
- Global threshold: 0.50

### Final instance results (Q2)

- Precision: 0.7367
- Recall: 0.6719
- F1 at mask IoU 0.5: 0.7028
- AP50: 0.2623
- mAP50:95: 0.1765
- Matched mean IoU: 0.8077
- Matched mean Dice: 0.8905
- C2: 0.5927
- U2: 0.6520
- Global threshold: 0.60

Task-specific per-class thresholds and threshold sweeps are retained in semantic_stats.json and instance_stats.json.

### Computational efficiency

The final student contains 14,393,720 inference parameters, below the approximate 23.6M parameter ceiling. Recorded inference latency is 17.93 ms per tile and peak GPU memory is 4145.4 MB. The efficiency multiplier is 1.10 and the data-volume decay factor is 1.0.

These values are recorded source-validation results, not scores against the instructor's hidden DSLR teacher reference.

## 6. Assignment-I Baseline Comparison

The validation-selected Assignment-I segmentation reference is YOLOv8m-seg at input resolution 640.

| Metric | Assignment I YOLOv8m | Assignment II Run 3 |
|---|---:|---:|
| Parameters | 27,254,123 | 14,393,720 |
| Instance mask F1 | 0.7919 | 0.7028 |
| AP50 | 0.3450 | 0.2623 |
| mAP50:95 | 0.2271 | 0.1765 |
| Semantic F1 | Not available | 0.3524 |
| Semantic mIoU | Not available | 0.2566 |

The proposed student reduces the parameter count by approximately 47.19% relative to the historical Assignment-I winner and satisfies the Assignment-II deployment ceiling.

The Assignment-I mask metrics cover Graph-F only, whereas Assignment II uses prepared Graph-F and Graph-W labels. Differences in validation membership, annotation construction and evaluation protocol prevent a strictly controlled accuracy comparison.

The Assignment-I reference uses its original Graph-F evaluation protocol; the controlled architectural comparison is provided by Runs 1-3 under the Assignment-II source-validation protocol.

## 7. Zero-Shot DSLR Results

The frozen student was applied to five unseen DSLR images, each at resolution 4928 x 3280.

| Board | Predicted instances |
|---|---:|
| pcb1_rec1 | 915 |
| pcb10_rec1 | 501 |
| pcb11_rec1 | 358 |
| pcb12_rec1 | 344 |
| pcb13_rec1 | 190 |
| Total | 2308 |

Semantic foreground coverage ranges from approximately 5.2% to 9.9%, with reported mean foreground confidence between 0.639 and 0.745.

These counts and confidence values describe model predictions, not verified component counts or target-domain accuracy.

## 8. Semantic Grad-CAM and Error Analysis (Q1d)

Grad-CAM hooks the spatial feature tensor at
`pixel_decoder.mask_features_out`. The differentiated
target is the sum of the selected semantic class scores
over the selected pixel region.

### pcb1_rec1

![Semantic overlay](results/semantic/pcb1_rec1_overlay.png)

![Semantic Grad-CAM](results/semantic/pcb1_rec1_gradcam.png)

The strongest visible attribution occurs around circular capacitor tops near the upper-right board edge. The response is concentrated on distinctive local component geometry.

A visible failure is incomplete coverage of the elongated RAM connectors, whose predicted masks contain substantial gaps. The central heatsink also receives a connector-colored prediction, suggesting confusion between unfamiliar structures.

### pcb10_rec1

![Semantic overlay](results/semantic/pcb10_rec1_overlay.png)

![Semantic Grad-CAM](results/semantic/pcb10_rec1_gradcam.png)

Attribution concentrates around the circular socket openings in the lower-left portion of the board. Some activation also appears around nearby board-edge structures.

The upper of three similar black multipin connectors receives considerably more segmentation coverage than the other two. The large metallic shield on the right also receives a connector-colored prediction, suggesting a possible false positive.

These are qualitative failure hypotheses from RGB and predicted overlays, not errors confirmed using official target annotations.

## 9. Instance Grad-CAM Analysis (Q2c)

All examples use the hooked layer
`pixel_decoder.mask_features_out`.

The differentiated query-specific target is:

`P_q(c*) * sum(sigmoid(M_q))`

Here P_q(c*) is the selected query's class probability
and M_q is its predicted mask logits.

The target is not area-normalized, so raw target scores
should not be compared directly across different object sizes.

| Board / Grad-CAM | Instance ID | Query ID | Class | Confidence | Target score |
|---|---:|---:|---|---:|---:|
| pcb1_rec1 / 01 | 624 | 2 | C | 0.9921 | 41.7464 |
| pcb1_rec1 / 02 | 20 | 3 | J | 0.9895 | 1462.9614 |
| pcb10_rec1 / 01 | 179 | 2 | C | 0.9851 | 53.7395 |
| pcb10_rec1 / 02 | 29 | 14 | J | 0.9742 | 358.8784 |
| pcb11_rec1 / 01 | 18 | 52 | J | 0.9954 | 1630.0178 |

### Individual observations

1. [pcb1_rec1 / 01](results/instance/pcb1_rec1_gradcam_01.png):
   A tightly localized hotspot appears over a small component above the expansion slots, with little surrounding activation.

2. [pcb1_rec1 / 02](results/instance/pcb1_rec1_gradcam_02.png):
   Strong activation follows part of the lower white power connector, suggesting sensitivity to its repeated pin structure.

3. [pcb10_rec1 / 01](results/instance/pcb10_rec1_gradcam_01.png):
   The response concentrates on a small component near the central integrated circuit instead of the entire neighboring chip.

4. [pcb10_rec1 / 02](results/instance/pcb10_rec1_gradcam_02.png):
   Two neighboring cylindrical structures receive strong activation despite the selected prediction being class J. This suggests possible class confusion or attribution leakage between adjacent components.

5. [pcb11_rec1 / 01](results/instance/pcb11_rec1_gradcam_01.png):
   The attribution concentrates near the visible end of the white board-edge connector rather than uniformly covering its entire length.

### Interpretation

Small-component predictions can exhibit highly localized evidence. Connector predictions often respond to structural details and boundaries. However, neighboring-object activation and incomplete coverage demonstrate limitations of instance-specific attribution.

The blue rectangular areas correspond to the visualized inference tiles and should not themselves be interpreted as segmentation failures.

## 10. Source-to-Target Transfer and Discussion

Source-validation matched-instance IoU and Dice are 0.8077 and 0.8905, respectively. The DSLR visualizations show transfer of recognizable small-component and connector features, but also fragmented large structures, missed components and possible class confusion.

Graph-F instance reconstruction can merge touching components or fragment disconnected objects. Graph-W annotations are SAM-estimated masks rather than manually verified instance polygons.

DSLR transfer is characterized through full-resolution predictions, component coverage, confidence statistics and Grad-CAM. Quantitative source-validation metrics and qualitative target-domain observations are reported separately.

Target-domain labels were not used to select or adjust the submitted student, according to the recorded experimental protocol.

## 11. Dataset and Method References

- GraphPCB source dataset: https://github.com/BlueSkyLT/GraphPCB

- Pramerdorfer and Kampel (2015), PCB image dataset.
- Zenodo DSLR dataset: https://zenodo.org/records/3886553
- Dataset project: https://github.com/cpra/mva15
- Mask2Former: https://github.com/facebookresearch/Mask2Former
- Segment Anything: https://github.com/facebookresearch/segment-anything
- ConvNeXt: https://arxiv.org/abs/2201.03545
- YOLO segmentation: https://docs.ultralytics.com/tasks/segment/

Download the required DSLR archives from the official Zenodo record and compare their MD5 hashes with the published values before extraction.

On Windows:
`Get-FileHash <archive.zip> -Algorithm MD5`


## 12. Independent Kaggle Inference Verification

Both standalone inference pipelines were successfully
executed in a Kaggle GPU notebook on 3 December 2026,
using pcb1_rec1 at its original resolution.

| Metric | Semantic | Instance |
|---|---:|---:|
| Inference parameters | 14393720 | 14393720 |
| Global threshold | 0.50 | 0.60 |
| End-to-end runtime (s) | 39.271 | 80.411 |
| Peak GPU memory (MB) | 6422.4 | 4554.1 |
| Checkpoint SHA256 match | Pass | Pass |
| Output files generated | 7 | 14 |
| Target labels used (reported) | False | False |

The semantic foreground fraction changed from 0.0844
to 0.0849, and mean confidence from 0.6511 to 0.6557.
The instance count changed from 915 to 916.
All five requested instance Grad-CAMs were generated.

Both pipelines successfully loaded the submitted
checkpoints and executed their standalone shell
launchers. The independently reproduced predictions closely agree with the original experimental outputs.

The supplied shell launchers use Linux-compatible LF line endings.

This experiment verifies standalone inference reproducibility in an independent GPU environment.
