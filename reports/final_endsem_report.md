# Systematic Architectural Investigation of Unsupervised Logical Anomaly Detection on MVTec LOCO AD

**Course:** 22AI304 / 22AIE304 — Deep Learning End-Semester Capstone Project  
**Institution:** Amrita Vishwa Vidyapeetham  
**Team 11:** Aneesh Sagar Reddy, Nikil Raagav, Sousheel T  
**Repository:** https://github.com/Chimera418/dl-endsem-logical-ad  

---

## Abstract

Logical anomaly detection requires reasoning over global scene layout, object co-occurrence, spatial alignment, and component cardinality rather than purely local surface defects. Starting from our verified Assignment 2 reference baseline — **PUAD** (*Patch & Unpicturable Anomaly Detection*, `87.56%` Combined Mean AUROC / `83.30%` Pooled Raw AUROC on MVTec LOCO AD) — we conduct a rigorous, 27-run, hypothesis-driven architectural investigation (**`E01–E22`** unified multi-category experiments + **5** independent single-category specialist evaluations) under a strictly controlled, normal-only, logical-anomaly-only protocol (`test/structural_anomalies` = `432` images excluded via automated assertions).

Across six progressive phases — **Phase A** (exact baseline parity & controlled 200-epoch optimization, `E01`), **Phase B** (hierarchical CNN backbones: `ResNet-18`, `DenseNet-121`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `E02–E05`), **Phase C** (10 attention mechanisms spanning channel, spatial, parameter-free, and global-affinity families, `E06–E15`), **Phase D** (multi-scale pyramid fusion: `FPN`, `BiFPN`, `E16–E17`), **Phase E** (global token-level context: `2D Transformer` vs. `2D 4-Way Mamba SSM`, `E18–E19`), and **Phase F** (progressive integration & ablation, `E20–E22`) — every retained and rejected design choice is justified by measured accuracy, calibration, and efficiency evidence.

Our final proposed architecture, **`E21_FPN_CrissCross_Transformer`** (`PDN-S` + 4-level BN-free `FPN` + `Criss-Cross` axial attention + 2-layer `2D Transformer` over `16×16` tokens), achieves an all-time highest **`90.88%` Combined Mean AUROC** (**`+3.32 pp`** over verified A2 PUAD; **`+1.24 pp`** over controlled 200-epoch `E01_PUAD_200ep`), **`87.36%` Pooled Raw AUROC** (**`+4.05 pp`** over A2 PUAD; **`+3.29 pp`** over `E01_PUAD_200ep`), an all-time `Pushpins` record of **`99.22%`**, and real-time inference at **`13.45 ms/img` (`74.3 FPS`)** on a solo NVIDIA L4 GPU. Crucially, benchmarking `E21` in the zero-pooling Individual 5-category setting (`90.61%` Mean / `84.84%` Pooled) demonstrates that **`E21` completely eliminates the multi-category collapse** observed in original A2 PUAD (`-4.02 pp` Mean / `-3.00 pp` Pooled), inverting it into a **positive multi-category transfer gain (`+0.27 pp` Mean / `+2.52 pp` Pooled)** such that **one unified `E21` model (`87.36%` Pooled) outperforms five separate A2 PUAD specialist models (`86.30%` Pooled) by `+1.06 pp` with `3.3×` fewer total parameters**. We additionally identify **`E15_CrissCross`** (`90.74%` Mean / `85.33%` Pooled, `8.14M` params, `11.09 ms` / `90.2 FPS`) as an ultra-lightweight Pareto-optimal operating point for edge deployment.

---

## 1. Problem Statement & Strict Experimental Protocol

### 1.1 Unsupervised Logical Anomaly Detection on MVTec LOCO AD
MVTec LOCO AD (Bergmann et al., 2022) contains five industrial inspection categories (`Breakfast Box`, `Juice Bottle`, `Pushpins`, `Screw Bag`, `Splicing Connectors`) with two distinct test defect regimes: *structural anomalies* (scratches, stains, dents) and *logical anomalies* (missing/extra components, violated spatial layouts, wrong cable colors or lengths, mismatched compartment contents). Detecting logical anomalies without anomaly supervision requires modeling both fine local patch normality and global structural constraints across the entire image.

### 1.2 Non-Negotiable Protocol Invariants
To guarantee zero data leakage and strict comparability across all 27 runs:
1. **Strict Normal-Only Training & Validation:** Models train exclusively on `train/good` (`1,778` pooled images) and select checkpoints strictly by minimum validation distillation loss (`val_loss`) on `validation/good` (`305` pooled images). Test images are never touched during training, threshold selection, or hyperparameter tuning.
2. **Strict Logical-Only Test Evaluation:** All headline metrics are computed exclusively on `test/good` (`575` images) vs. `test/logical_anomalies` (`561` images) = **`1,136` test images**. All `432` `test/structural_anomalies` images are strictly excluded and guarded by runtime tripwire assertions in `src/evaluation/metrics.py` (`AssertionError` if any structural sample reaches AUROC computation).
3. **Dual Metric Reporting:**
   - **Primary Selection Metric — Combined Mean AUROC:** Unweighted arithmetic mean of the 5 per-category Image-level AUROCs produced by a single unified 5-category model.
   - **Secondary Calibration Metric — Pooled Raw AUROC:** Single ROC-AUC computed jointly over all `1,136` un-recalibrated raw anomaly scores across all 5 categories, measuring cross-category score calibration under a single global decision threshold.
4. **Zero Spatial Augmentations:** Only mild appearance-only jitter (brightness/contrast/saturation) is applied to the AutoEncoder input (`augment_ae_only: true`); spatial flips, rotations, and crops are strictly prohibited because they corrupt logical layout constraints.
5. **Controlled Optimization Schedule:** Following Phase A parity verification, all unified experiments (`E01_PUAD_200ep`, `E02–E22`, and Individual `E21`) share `seed=42`, `img_size=256`, `batch_size=8`, `AdamW` cosine annealing (`3e-4 → 1e-5` over `200` epochs), early stopping `patience=10` on `val_loss`, ImageNet penalty corpus (`10,000` images, `L_penalty`), and native `BF16` mixed precision on NVIDIA L4.

---

## 2. Prior Literature & Verified Assignment 2 / Assignment 3 Baselines

In Assignments 2 and 3, Team 11 implemented and benchmarked six published logical anomaly detection frameworks under the exact same MVTec LOCO AD logical-only protocol across both **Combined (1 unified model)** and **Individual (5 separate category models)** settings:

| Published Method | Paradigm | Combined Mean (1 Model) | Combined Pooled (1,136) | Individual Mean (5 Models) | Individual Pooled (1,136) | Multi-Cat Drop (Mean) |
|---|---|---:|---:|---:|---:|---:|
| **ComAD** (Liu et al., 2023) | Unsupervised component clustering | `64.22%` | `66.88%` | `76.03%` | — | `-11.81 pp` |
| **CSAD** (Hsieh et al., 2024) | Component segmentation + patch hist. | `73.12%` | `75.31%` | `86.54%` | — | `-13.42 pp` |
| **SALAD** (2024) | Structure-aware logical AD | `73.48%` | `74.77%` | `91.52%` | — | `-18.04 pp` |
| **GCAD** (Bergmann et al., 2022) | Local + Global student-teacher | `82.20%` | `79.24%` | `86.52%` | — | `-4.32 pp` |
| **LogiCo** (2024) | Logical consistency contrastive | `87.21%` | `81.93%` | `87.86%` | — | `-0.65 pp` |
| **PUAD** (Sugawara & Imamura, 2024) | EfficientAD `PDN-S` + Mahalanobis OOD | **`87.56%`** | **`83.30%`** | **`91.58%`** | **`86.30%`** | **`-4.02 pp`** |
| **Team 11 `E15_CrissCross` (Ours Lite)** | `PDN-S` + Criss-Cross Attention | **`90.74%`** | `85.33%` | — | — | — |
| **Team 11 `E21_FPN_CC_Trans` (Ours Final)** | `PDN-S` + `FPN` + `CC` + `2D Trans` | **`90.88%`** | **`87.36%`** | `90.61%` | `84.84%` | **`+0.27 pp` (Gain!)** |

![Combined 5-Category SOTA Comparison](plots/fig1_a2_a3_sota_comparison.png)

**Motivation for Selecting PUAD as Base Architecture:** Among all six published baselines, **PUAD** achieved the strongest Combined Mean (`87.56%`), strongest Pooled Raw (`83.30%`), and strongest Individual Mean (`91.58%`), while offering a clean modular decomposition (frozen `PDN-S` teacher, trainable `PDN-S` student, global `1×1` AutoEncoder, and Ledoit–Wolf Mahalanobis OOD head). However, PUAD suffered from two critical bottlenecks: (1) its `PDN-S` student has a strictly local `33×33` receptive field, causing weak `Screw Bag` performance (`67.87%`), and (2) unifying all 5 categories caused a `-4.02 pp` Mean / `-3.00 pp` Pooled multi-category collapse (`Pushpins` dropped `-10.10 pp`).

---

## 3. Hardware & Reproducibility Environment Audit

All final training and solo inference latency benchmarks (`E01_PUAD_200ep`, `E02–E22`, and `E21_individual`) were executed on a dedicated **Google Colab Pro NVIDIA L4** instance (with `E01_PUAD_verify_a2` verified locally on RTX 4060 Laptop GPU and `E01_PUAD` 50-epoch pilot on Tesla T4):

- **GPU:** NVIDIA L4 (Ada Lovelace, Compute Capability `8.9`, `22.03 GiB` VRAM, native `BF16` Tensor Cores = `True`)
- **Software Stack:** Python `3.13.16` | PyTorch `2.14.1+cu130` | CUDA `13.0` | cuDNN `92800` | `timm=1.0.31` | `thop=0.1.1`
- **System Resources:** `52.96 GB` System RAM (`~50 GB` free) | `235.68 GB` Local NVMe SSD
- **Dataset Verification Tripwire:** `train=1,778` | `val=305` | `test_good=575` | `test_logical=561` | `test_structural=432 (EXCLUDED)` | ImageNet Penalty = `10,000` images.

---

## 4. Complete Master Experimental Results (`E01–E22`)

| Run ID | Best Ep (`val`) | BB | JB | PP | SB | SC | **Comb Mean** | **Pooled Raw** | Δ Mean vs A2 | Δ Pooled vs A2 | Params (M) | GFLOPs | L4 Lat (ms) | Peak VRAM (MiB) | Phase / Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E01_PUAD_verify_a2` | 70k iters | `90.99%` | `97.58%` | `86.73%` | `67.87%` | `94.64%` | **87.56%** | **83.30%** | `+0.00 pp` | `+0.00 pp` | `8.058` | `75.91` | `20.48`* | `171.8` (inf) | Phase A Parity |
| `E01_PUAD` (50ep T4) | 50 (`2.131`) | `90.27%` | `95.16%` | `78.64%` | `67.24%` | `88.41%` | `83.94%` | `80.07%` | `-3.62 pp` | `-3.23 pp` | `8.058` | `75.91` | `20.22`† | `1409.6` | Phase A Pilot |
| **`E01_PUAD_200ep`** | 183 (`1.052`) | `90.53%` | `96.87%` | `98.02%` | `68.94%` | `93.85%` | **89.64%** | `84.07%` | `+2.08 pp` | `+0.77 pp` | `8.058` | `75.91` | **`10.00`** | `1463.4` | **Phase A/B Winner** |
| `E02_ResNet18` | 9 (`30.80`) | `85.40%` | `87.62%` | `62.88%` | `64.51%` | `70.08%` | `74.10%` | `69.95%` | `-13.46 pp` | `-13.36 pp` | `24.090` | `14.53` | `7.51` | `912.2` | Phase B Reject |
| `E03_DenseNet121` | 37 | **`95.23%`** | `94.74%` | `65.11%` | `59.85%` | `83.30%` | `79.65%` | `78.03%` | `-7.91 pp` | `-5.27 pp` | `16.284` | `21.12` | `33.69` | `2635.0` | Phase B Reject |
| `E04_EfficientNetB0` | 132 | `90.90%` | `96.88%` | `66.41%` | `65.27%` | `85.58%` | `81.01%` | `75.40%` | `-6.55 pp` | `-7.91 pp` | `8.765` | `6.58` | `19.43` | `1726.6` | Phase B Reject |
| `E05_ConvNeXtTiny` | 1 | `87.48%` | `90.65%` | `56.94%` | `51.04%` | `73.44%` | `71.91%` | `70.51%` | `-15.65 pp` | `-12.79 pp` | `57.546` | `28.63` | `14.96` | `2742.7` | Phase B Reject |
| `E06_SE` | 198 (`1.071`) | `87.21%` | **`98.32%`** | `94.23%` | `65.47%` | `93.61%` | `87.77%` | `82.70%` | `+0.21 pp` | `-0.60 pp` | `8.066` | `75.91` | `10.04` | `131.5` (inf) | Phase C Reject |
| `E07_ECA` | 184 (`1.113`) | `89.31%` | `95.71%` | `98.92%` | `70.43%` | `93.79%` | `89.63%` | `85.58%` | `+2.07 pp` | `+2.28 pp` | `8.058` | `75.91` | `10.19` | `131.4` (inf) | Phase C Reject |
| `E08_CBAM` | 200 (`1.058`) | `85.91%` | `98.20%` | `99.10%` | `63.35%` | `93.45%` | `88.00%` | `85.43%` | `+0.44 pp` | `+2.12 pp` | `8.066` | `75.91` | `10.30` | `131.5` (inf) | Phase C Reject |
| `E09_CoordAtt` | 22 (`2.950`) | `90.30%` | `95.74%` | `79.83%` | `69.31%` | `85.07%` | `84.05%` | `81.08%` | `-3.51 pp` | `-2.22 pp` | `8.071` | `75.91` | `10.34` | `131.5` (inf) | Phase C Reject |
| `E10_Triplet` | 192 (`1.235`) | `89.63%` | `96.82%` | `96.47%` | `68.74%` | `94.25%` | `89.18%` | `84.66%` | `+1.62 pp` | `+1.36 pp` | `8.058` | `75.91` | `10.38` | `131.4` (inf) | Phase C Reject |
| `E11_SimAM` | 198 (`1.035`) | `90.26%` | `96.46%` | `97.78%` | `67.66%` | `94.90%` | `89.41%` | `84.63%` | `+1.85 pp` | `+1.33 pp` | `8.058` | `75.91` | `10.26` | `131.4` (inf) | Phase C Reject |
| `E12_GCT` | 161 (`1.072`) | `91.08%` | `95.95%` | `98.45%` | `70.26%` | `94.14%` | `89.98%` | `84.04%` | `+2.41 pp` | `+0.73 pp` | `8.059` | `75.91` | `10.22` | `131.4` (inf) | Phase C #3 |
| `E13_BAM` | 188 (`1.127`) | `90.08%` | `96.52%` | `98.45%` | `68.06%` | `95.00%` | `89.62%` | `85.46%` | `+2.06 pp` | `+2.16 pp` | `8.075` | `75.97` | `10.24` | `131.6` (inf) | Phase C Reject |
| `E14_NonLocal` | 133 (`1.090`) | `92.30%` | `96.24%` | `96.57%` | **`72.24%`** | `92.80%` | `90.03%` | `86.11%` | `+2.47 pp` | `+2.80 pp` | `8.189` | `76.82` | `10.79` | `140.0` (inf) | Phase C #2 |
| **`E15_CrissCross`** | 184 (`1.009`) | `91.41%` | `96.99%` | `97.71%` | `71.65%` | **`95.95%`** | **`90.74%`** | `85.33%` | `+3.18 pp` | `+2.03 pp` | `8.140` | `77.05` | `11.09` | `140.2` (inf) | **Phase C Winner / Edge Pareto** |
| **`E16_FPN`** | 90 (`1.087`) | `91.91%` | `98.23%` | `98.77%` | `68.47%` | `94.25%` | **`90.33%`** | **`87.84%`** | `+2.77 pp` | **`+4.54 pp`** | `9.747` | `88.27` | `11.59` | `1951.7` | **Phase D Winner (Pooled Record)** |
| `E17_BiFPN` | 199 (`0.877`) | `90.95%` | `97.96%` | `97.04%` | `71.29%` | `94.29%` | `90.31%` | `83.72%` | `+2.75 pp` | `+0.42 pp` | `9.165` | `82.42` | `11.83` | `2690.1` | Phase D Runner-Up |
| **`E18_Transformer`** | 175 (`0.821`) | `91.19%` | `97.48%` | `98.07%` | `69.73%` | `94.82%` | **`90.26%`** | `85.40%` | `+2.70 pp` | `+2.10 pp` | `10.358` | `81.61` | `10.80` | `1708.0` | **Phase E Co-Winner** |
| `E19_Mamba` | 200 (`0.881`) | `91.87%` | `97.58%` | `96.62%` | `69.44%` | `95.71%` | `90.25%` | `87.33%` | `+2.68 pp` | `+4.03 pp` | `9.736` | `81.29` | `12.72` | `3388.0` | Phase E Co-Winner |
| `E20_FPN_CrissCross` | 173 (`0.845`) | `89.26%` | `97.80%` | `98.87%` | `68.36%` | `94.34%` | `89.73%` | `85.33%` | `+2.17 pp` | `+2.03 pp` | `9.829` | `89.41` | `12.75` | `2625.0` | Phase F Stage 1 |
| **`E21_FPN_CC_Trans`** | **192 (`0.768`)** | **`91.93%`** | **`97.70%`** | **`99.22%`** | **`70.28%`** | **`95.26%`** | **`90.88%`** | **`87.36%`** | **`+3.32 pp`** | **`+4.05 pp`** | **`12.129`** | **`95.12`** | **`13.45`** | **`2909.6`** | **🏆 FINAL CHAMPION** |
| `E22_FPN_CC_Mamba` | 197 (`0.812`) | `89.96%` | `98.11%` | `98.48%` | `64.46%` | `95.36%` | `89.27%` | `86.43%` | `+1.71 pp` | `+3.12 pp` | `11.507` | `94.80` | `15.61` | `4596.3` | Phase F Reject |

*\*`E01_PUAD_verify_a2` latency measured on RTX 4060 Laptop GPU; †`E01_PUAD` measured on Tesla T4; all other latencies measured solo on NVIDIA L4 (`batch=1`, 20 warmup + 100 timed passes).*

![Phase-by-Phase Progression and Ablation](plots/fig2_phase_progression_ablation.png)

---

## 5. Phase-by-Phase Architectural Investigation & Mechanistic Findings

### 5.1 Phase A — Baseline Parity & Optimization Protocol (`E01`)
- **Parity Verification (`E01_PUAD_verify_a2`):** Reproduced the untouched Assignment 2 checkpoint to **`+0.00 pp`** (`87.56%` Mean / `83.30%` Pooled), confirming zero evaluation drift in the Endsem codebase.
- **Controlled Training Discovery (`E01_PUAD_200ep`):** Scaling from `batch_size=1` (`70k` iters) to `batch_size=8` with square-root LR scaling (`3e-4 → 1e-5` cosine over `200` epochs, `AdamW`) lifted the pure `PDN-S` baseline from `87.56% / 83.30%` to **`89.64%` Mean / `84.07%` Pooled** (`Pushpins` jumped from `86.73%` to `98.02%`), establishing a rigorous controlled baseline (`E01_PUAD_200ep`) so every subsequent architectural gain is measured strictly beyond optimization improvements.

### 5.2 Phase B — Backbone Architecture Replacement (`E02–E05`)
We replaced the `PDN-S` teacher/student pair with four canonical hierarchical CNN families spanning residual (`E02_ResNet18`), dense feature-reuse (`E03_DenseNet121`), mobile inverted-bottleneck (`E04_EfficientNetB0`), and modern large-kernel ConvNet (`E05_ConvNeXtTiny`) paradigms.
- **Result:** All four hierarchical backbones underperformed `PDN-S` by `-8.63 pp` to `-17.73 pp` (`E04_EfficientNetB0` was best at `81.01%` Mean; `E03_DenseNet121` achieved a notable `95.23%` on `Breakfast Box` via dense multi-layer reuse, but collapsed to `65.11%` on `Pushpins` and `59.85%` on `Screw Bag`).
- **Root Cause (Two Structural Mechanisms):**
  1. **Receptive-Field Mismatch & Spatial Resolution Loss:** Pretrained ImageNet backbones downsample aggressively to stride `16`/`32` (`16×16` or `8×8` grids), erasing small-object localization needed for `Pushpins` and `Screw Bag` while making `L_hard` hard-mining over blurry upsampled maps ineffective.
  2. **BatchNorm OOD Contamination from `L_penalty`:** During `L_penalty` forward passes on out-of-distribution ImageNet images, BatchNorm running statistics became polluted by non-industrial distributions (causing `E02_ResNet18` to peak at epoch 9 with `val_loss=30.80` and `E05_ConvNeXtTiny` to diverge at epoch 1). Even after implementing `preserve_bn_stats`, BN-free `PDN-S` remained strictly superior.
- **Decision:** **Retain BN-free `PDN-S`** as the Phase B winning backbone, and enforce a **strictly BN-free design rule** for all Phases C–F modules.

### 5.3 Phase C — Attention Mechanism Taxonomy (`E06–E15`)
We systematically evaluated **10 distinct attention mechanisms** inserted into the `PDN-S` student branch (`59×59` feature map), spanning five theoretical families: channel-only (`E06_SE`, `E07_ECA`, `E12_GCT`), channel+spatial (`E08_CBAM`, `E13_BAM`), coordinate/directional (`E09_CoordAtt`), parameter-free/3D (`E10_Triplet`, `E11_SimAM`), and global spatial-affinity (`E14_NonLocal`, `E15_CrissCross`).
- **Result:** Global spatial-affinity mechanisms dominated the ranking:
  - **#1 `E15_CrissCross`: `90.74%` Mean / `85.33%` Pooled** (`+1.10 pp` over `E01_200ep`, `+3.18 pp` over A2 PUAD; all-time `Splicing Connectors` record `95.95%`, `Screw Bag` `71.65%`, only `+82k` params, `11.09 ms`).
  - **#2 `E14_NonLocal`: `90.03%` Mean / `86.11%` Pooled** (all-time `Screw Bag` record `72.24%`).
  - **#3 `E12_GCT`: `89.98%` Mean / `84.04%` Pooled** (`+1k` params, BN-free global channel normalization).
  - By contrast, channel-only (`SE` `87.77%`, `CBAM` `88.00%`) and BN-containing `CoordAtt` (`84.05%`, BN spike at epoch 22) degraded performance.
- **Mechanistic Takeaway:** Logical anomalies are *spatial-relational* violations, not channel-reweighting problems. Recurrent **Criss-Cross Attention** propagates horizontal and vertical long-range pixel affinities across the entire `59×59` grid in `O(HW(H+W))` complexity without BatchNorm, directly enforcing compartment alignment and cable/object continuity.
- **Decision:** **Retain `E15_CrissCross`** as Phase C winner.

### 5.4 Phase D — Multi-Scale Feature Fusion (`E16_FPN`, `E17_BiFPN`)
Tested on attention-free `PDN-S` using an identical 4-level BN-free pyramid (`P2` `126×126`, `P3` `59×59`, `P4` `30×30`, `P5` `15×15`, `128ch`, zero-initialized residual gate):
- **`E16_FPN` (`90.33%` Mean / `87.84%` Pooled):** Set the **all-time highest Pooled Raw AUROC (`87.84%`, `+4.54 pp` vs A2 PUAD)**, demonstrating that unidirectional top-down multi-scale context aligns anomaly score distributions cleanly across all 5 categories while running faster on L4 Tensor Cores (`11.59 ms`) than depthwise-separable `BiFPN` (`11.83 ms`).
- **`E17_BiFPN` (`90.31%` Mean / `83.72%` Pooled):** Achieved lower `val_loss` (`0.8770`) and strong `Screw Bag` (`71.29%`), but bidirectional bottom-up feedback over-distilled normal `Pushpins` (`97.04%`) and reduced cross-category score calibration (`-4.12 pp` Pooled vs `FPN`).
- **Decision:** **Retain `E16_FPN`** as Phase D winner.

### 5.5 Phase E — Global Context Modelling (`E18_Transformer` vs. `E19_Mamba`)
Both modules operated on the exact same `16×16 = 256` pooled spatial token grid with learnable 2D positional embeddings and zero-initialized residual gating (for `E19_Mamba`, we implemented an exact **8-step Hillis–Steele parallel associative scan**, verified to `max_abs_err = 9.54e-7`, cutting epoch time from `>5 min` sequential to `69.6 s/ep` on L4).
- **Result:** Both paradigms achieved a **`0.01 pp` statistical dead heat** on Combined Mean:
  - **`E18_Transformer` (`O(N²D)`):** **`90.26%` Mean / `85.40%` Pooled**, improved all 5 categories simultaneously, lowest `val_loss` (`0.8213`), fastest (`10.80 ms` via Flash SDPA), and `2×` lower training VRAM (`1.71 GiB`).
  - **`E19_Mamba` (`O(ND d_s)`):** **`90.25%` Mean / `87.33%` Pooled** (`+1.93 pp` Pooled over Transformer, won 3/5 categories, `-622k` fewer params).
- **Decision:** Advance **both** `E18_Transformer` and `E19_Mamba` to Phase F for a direct stacked showdown (`E21` vs. `E22`).

### 5.6 Phase F — Progressive Integration & Ablation (`E20`, `E21`, `E22`)
1. **`E20_FPN_CrissCross` (`89.73%` Mean / `85.33%` Pooled):** Stacking `FPN` + `CrissCross` without a global token bottleneck caused local axial over-correlation of dense `P2/P3` features (`BB` dipped to `89.26%`, `SB` to `68.36%`).
2. **`E21_FPN_CrissCross_Transformer` (`90.88%` Mean / `87.36%` Pooled — 🏆 FINAL CHAMPION):** Appending the direction-agnostic, all-pairs `2D Transformer` resolved the `E20` bottleneck completely (`+1.15 pp` Mean, `+2.03 pp` Pooled), setting the **all-time highest Combined Mean (`90.88%`)**, **all-time highest Pushpins (`99.22%`)**, **all-time lowest `val_loss` (`0.7677`)**, and beating `E01_PUAD_200ep` on **all 5 categories simultaneously**.
3. **`E22_FPN_CrissCross_Mamba` (`89.27%` Mean / `86.43%` Pooled — Reject):** Layering 4-way axial 1D Mamba scans directly after axial `CrissCross` introduced redundant directional inductive bias and exponential state decay, collapsing unaligned `Screw Bag` to `64.46%` (`-5.82 pp` vs `E21`) while running slower (`15.61 ms`) and using `58%` more training VRAM (`4.60 GiB`).

![Logical-Only ROC Curves Comparison](plots/fig3_roc_curves_comparison.png)

![Training and Validation Loss Curves](plots/fig4_training_val_loss_curves.png)

---

## 6. Individual 5-Category Benchmark & Elimination of Multi-Category Collapse

To enable an apples-to-apples comparison against published single-category benchmarks (`PUAD 91.58%`, `SALAD 91.52%`, `LogiCo 87.86%`, `CSAD 86.54%`, `GCAD 86.52%`, `ComAD 76.03%`) and quantify multi-category collapse, we trained **5 completely separate `E21_FPN_CrissCross_Transformer` models** (1 per category, zero training pooling, identical 200-epoch `seed=42` schedule) and also computed the **1,136-image joint pooled test AUROC** by concatenating all 5 raw score vectors (exact Assignment 2 Aggregate Baseline protocol):

| Category / Evaluation Setup | A2 PUAD Ind (5 Models) | A2 PUAD Comb (1 Model) | **A2 Δ (Comb − Ind)** | **`E21` Ind (5 Models)** | **`E21` Comb (1 Model)** | **`E21` Δ (Comb − Ind)** |
|---|---:|---:|---:|---:|---:|---:|
| Breakfast Box | `91.47%` | `90.99%` | `-0.48 pp` | `90.57%` | **`91.93%`** | **`+1.36 pp`** |
| Juice Bottle | `99.88%` | `97.58%` | `-2.30 pp` | **`99.75%`** | `97.70%` | `-2.05 pp` |
| Pushpins | `96.82%` | `86.73%` | `-10.10 pp` | `97.93%` | **`99.22%`** | **`+1.29 pp`** |
| Screw Bag | `74.49%` | `67.87%` | `-6.62 pp` | `68.64%` | **`70.28%`** | **`+1.64 pp`** |
| Splicing Connectors | `95.22%` | `94.64%` | `-0.58 pp` | **`96.16%`** | `95.26%` | `-0.90 pp` |
| **Category Mean (Unweighted)** | **`91.58%`** | `87.56%` | **`-4.02 pp`** | `90.61%` | **`90.88%`** | **`+0.27 pp`** |
| **Pooled Test Set (`1,136` imgs)** | `86.30%` | `83.30%` | **`-3.00 pp`** | `84.84%` | **`87.36%`** | **`+2.52 pp`** |

![Elimination of Multi-Category Collapse](plots/fig6_individual_vs_combined_collapse.png)

**Key Takeaways:**
1. **Multi-Category Collapse Inverted into Positive Transfer:** Whereas A2 PUAD dropped `-4.02 pp` Mean and `-3.00 pp` Pooled when unified into a single model, **`E21` improved by `+0.27 pp` Mean and `+2.52 pp` Pooled** in the unified setting.
2. **One Model Outperforms Five Specialists on Joint Scoring:** A single deployed `E21` model (`87.36%` Pooled Raw, `12.13M` params) beats even five separate A2 PUAD specialist models (`86.30%` Pooled Raw, `40.29M` total params) by **`+1.06 pp`** while cutting total model footprint by **`3.3×`**.
3. **Capacity-to-Data Explanation:** With `9.44M` trainable parameters (`1.76×` `PDN-S`), single-category subsets (~`350` images = `44` steps/epoch; `Screw Bag` stopped early at epoch 58 after a single-batch spike) under-feed `E21`'s global Transformer layers, whereas pooled training (`1,778` images, `222` steps/epoch) acts as strong multi-domain regularization (`val_loss = 0.7677`).

---

## 7. Computational Efficiency & Pareto Deployment Trade-Offs

![Pareto Efficiency Frontier](plots/fig5_pareto_efficiency.png)

Our efficiency profiling identifies **two Pareto-optimal operating points** on NVIDIA L4 (`batch=1`, 256×256):
1. **Peak Accuracy & Global Calibration Champion — `E21_FPN_CrissCross_Transformer`:** `90.88%` Combined Mean | `87.36%` Pooled Raw | `12.13M` params (`9.44M` trainable) | `95.12 GFLOPs` | **`13.45 ms` (`74.3 FPS`)** | `222.2 MiB` inference VRAM. Ideal for unified multi-product factory lines requiring a single global anomaly threshold.
2. **Ultra-Lightweight Edge Champion — `E15_CrissCross`:** `90.74%` Combined Mean (`-0.14 pp` vs `E21`) | `85.33%` Pooled Raw (`-2.03 pp`) | **`8.14M` params (`-32.9%`)** | **`77.05 GFLOPs` (`-19.0%`)** | **`11.09 ms` (`90.2 FPS`, `+21.3%` throughput)** | `140.2 MiB` inference VRAM. Ideal for strict edge/embedded budgets when category-specific thresholding is acceptable.

---

## 8. Limitations & Future Work

1. **`Screw Bag` Cardinality Ceiling (`70.28%` Combined / `72.24%` `E14_NonLocal`):** Counting small, randomly oriented, partially occluded metallic parts (screws, washers, hex nuts) remains the hardest logical anomaly category for pixel-grid distillation models. Integrating explicit object-centric slot attention or frozen vision-foundation-model (DINOv2) count descriptors alongside `E21`'s dense map is a promising next step.
2. **Greedy Stage-Wise Search vs. Higher-Order Cross-Factor Interactions:** Because exhaustive Cartesian search across `5 backbones × 11 attentions × 3 fusions × 3 contexts = 495` models is computationally infeasible, we followed a principled phase-wise greedy selection strategy. Testing top-2 runner-ups in stacked combinations (e.g., `E16_FPN + E14_NonLocal + E18_Transformer`, given `E14`'s `72.24%` on `Screw Bag`) could yield further gains.
3. **Single-Category Regularization for High-Capacity Models:** Applying stronger stochastic depth / cosine warmup or higher epoch budgets when training `E21` on small single-category subsets (`~350` images) would prevent early gradient spikes such as `Screw Bag` Epoch 59.
4. **Multi-Seed Variance Quantification:** All 27 runs were locked to `seed=42` for strict determinism; running 3-seed confidence intervals on `E01_200ep`, `E15_CrissCross`, and `E21_FPN_CrissCross_Transformer` is a natural follow-up for journal submission.

---

## 9. Reproducibility Checklist

- **Deterministic Seeding:** `seed=42`, `torch.use_deterministic_algorithms` + fixed DataLoader generator across all 27 runs.
- **Automated Structural Exclusion Tripwire:** Hard assertions in `src/data/loco.py` and `src/evaluation/metrics.py` verify `n_structural_in_final_auroc == 0` and exact `n_test_good=575`, `n_test_logical=561` (`1,136` total).
- **Complete Code, Configs & Notebooks:** All 22 YAML configs (`configs/E01_puad.yaml`–`configs/E22_fpn_crisscross_mamba.yaml`), 8 runnable Colab notebooks (`notebooks/00`–`07`), lightweight JSON/CSV logs (`experiments/`, `results/`), and all 6 publication plots (`reports/plots/`) are version-controlled in GitHub (`https://github.com/Chimera418/dl-endsem-logical-ad`).
- **Full Model Weights:** All 27 trained `best_checkpoint.pth` + `train_resume.pth` checkpoints (`3.76 GiB`) are archived locally (`drive_archive/`) and ready for Hugging Face Hub distribution.

---

## 10. References

1. Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2022). *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization (MVTec LOCO AD).* IJCV.
2. Batzner, K., Heckler, L., & König, R. (2024). *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies.* WACV.
3. Sugawara, S., & Imamura, R. (2024). *PUAD: Frustratingly Simple Method for Robust Anomaly Detection.* ICIP.
4. Huang, Z., Wang, X., Huang, L., Huang, C., Wei, Y., & Liu, W. (2019). *CCNet: Criss-Cross Attention for Semantic Segmentation.* ICCV.
5. Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *Feature Pyramid Networks for Object Detection.* CVPR.
6. Tan, M., Pang, R., & Le, Q. V. (2020). *EfficientDet: Scalable and Efficient Object Detection (BiFPN).* CVPR.
7. Dosovitskiy, A., et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
8. Gu, A., & Dao, T. (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* COLM.
9. Liu, Y., et al. (2024). *VMamba: Visual State Space Model.* NeurIPS.
10. Wang, X., Girshick, R., Gupta, A., & He, K. (2018). *Non-local Neural Networks.* CVPR.
11. Hu, J., Shen, L., & Sun, G. (2018). *Squeeze-and-Excitation Networks.* CVPR; Woo, S., et al. (2018). *CBAM.* ECCV; Wang, Q., et al. (2020). *ECA-Net.* CVPR; Yang, Z., et al. (2020). *GCT.* CVPR; Yang, L., et al. (2021). *SimAM.* ICML; Misra, D., et al. (2021). *Triplet Attention.* WACV; Hou, Q., et al. (2021). *Coordinate Attention.* CVPR; Park, J., et al. (2018). *BAM.* BMVC.
