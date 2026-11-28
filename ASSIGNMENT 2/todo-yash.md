# TODO — Yash (Assignment II Submission Checklist)

**Deadline:** 6 Dec 2026 (no extension) · **Group:** `09` (`CSF425_2026_09`, **private** GitHub repo)

---

## Our Final Results (Verified on HPC `gpunode8`, 80 Epochs Source-Only)

- **Model:** `PCB-Mask2Former-v2` (`14,393,720` inference params ≤ `23.6M` ceiling · **$E_i = 1.1000\times$** · `17.93 ms/tile`)
- **Ablations (Source Val, `best_epoch=80`):**
  - **Run 3 (`run3_full`, Winner):** `utility_joint = 0.4606` | Semantic `F1 = 0.3524`, `mIoU = 0.2566`, `C1 = 0.3284` (`U1 = 0.3612`, `τ = 0.5`) | Instance `F1@0.5 = 0.7028`, `AP50 = 0.2623`, `mAP50:95 = 0.1765`, `C2 = 0.5927` (`U2 = 0.652`, `τ = 0.6`, matched IoU `0.8077` / Dice `0.8905`)
  - **Run 1 (`run1_vanilla`):** `utility_joint = 0.4502` | Sem `F1 = 0.3600`, `mIoU = 0.2629` | Inst `F1@0.5 = 0.6658`, `AP50 = 0.2618` (`13,868,377` params)
  - **Run 2 (`run2_ablate_static_query`):** `utility_joint = 0.4338` | Sem `F1 = 0.3355`, `mIoU = 0.2422` | Inst `F1@0.5 = 0.6558`, `AP50 = 0.2541` (`14,313,055` params)
- **Zero-Shot DSLR Inference (`5` × `4928×3280` boards in `results/{semantic,instance}/`):**
  - Semantic foreground: `5.2%–9.9%` (`mean_conf = 0.639–0.745`, `0` absent-class hallucinations on val)
  - Instance counts: `pcb1_rec1: 915`, `pcb10_rec1: 501`, `pcb11_rec1: 358`, `pcb12_rec1: 344`, `pcb13_rec1: 190` (+ 5 Grad-CAMs/board)
- **vs. Assignment I Baseline:** `run3_full` uses **47% fewer params** (`14.39M` vs. Asgt-1 winner `yolov8m_640_aug` `27.25M`, which fails A2's `23.6M` cap) while adding semantic segmentation (`F1=0.3524`); its source-val instance score (`F1=0.7028`, `AP50=0.2623`, `mAP50:95=0.1765` on Graph-F+W) tops Asgt-1's compliant `tiny_640` val mAP (`0.1613`) and Asgt-1 `yolov8m` held-out test (`F1=0.4409`, `AP50=0.1994`, `mAP=0.1366` on Graph-F only; Asgt-1 `yolov8m` val was `F1=0.7919`, `AP50=0.3450` on Graph-F only).

---

## Remaining Tasks (Submission = 6/6 All-or-Nothing)

0. **Recover Git-Ignored Weights & DSLR Renders:** Unzip `CSF425_2026_09_Recovery_Artifacts.zip` in the repo root (`unzip -o CSF425_2026_09_Recovery_Artifacts.zip`) to restore `checkpoints/best_*.ckpt` and `results/{semantic,instance}/*.png`.
1. **Update `ASSIGNMENT 2/README.md` (currently has stale placeholder notes):**
   - Remove the *"pending Kaggle GPU runs"* / *"legacy ResNet-18 placeholders"* lines.
   - Plug in our verified Run 1–3 metrics, `U1/U2`, DSLR counts, Zenodo download + MD5 verification, and exact citations (Pramerdorfer & Kampel 2015, Zenodo `3886553`, `cpra/mva15`, Mask2Former, YOLO26, SAM, ConvNeXt).
2. **Add Assignment-I Baseline (`Run 0`) & Written Error/Grad-CAM Analysis (in `README.md` or report):**
   - Include Assignment-I baseline comparison alongside Runs 1–3 (Q1c & Q2a).
   - Write Q1(d) & Q2(c) observations from `results/semantic/` and `results/instance/`: what drives predictions, **≥ 2 semantic failure cases**, and for **≥ 5 instances across ≥ 3 boards** document hooked layer (`pixel_decoder.mask_features_out`), score target, query/mask ID, and **≥ 2 observations** (+ source vs. target comparison).
3. **Fresh-Env Reproducibility Test:**
   - Test `pip install -r requirements.txt`, `bash run_semantic.sh`, and `bash run_instance.sh` (`--gradcam`) in a clean env using `checkpoints/best_{semantic,instance}.ckpt` and verify JSON/image names match Section 7 (`run_manifest.json`, `semantic_stats.json`, `instance_stats.json`, `data_mapping.json`, `results/plots/`).
4. **Repo Cleanup & Packaging (Strict Security / Size Check):**
   - **Never** commit/zip `csisdl_09` SSH key, datasets (`prepared_tiles*`, `pcb_dslr_download`, `GraphPCB`, `Handoff Folder`), temp scripts/PDFs (`2112.01527v3.pdf`, `pdf_text.txt`, `CSF425_Assignment2_Code.zip`), or this `todo-yash.md`.
   - Keep `ASSIGNMENT 1/` and `ASSIGNMENT 2/` cleanly separated in **private** repo `CSF425_2026_09`.
5. **Final Email (One member only, one final version):**
   - To: `skaziz.ali@hyderabad.bits-pilani.ac.in`
   - Subject: `[CSF425_2026_09_Assignment-II]`
   - Attachment (only this file): `CSF425_2026_09_Assignment-II.zip`
