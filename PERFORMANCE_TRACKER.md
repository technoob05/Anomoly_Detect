# Performance Tracker — NTIRE CVPR 2026 Face Anomaly Detection

## Scoring Formula
```
FinalScore = S_jug * (0.7 * S_det + 0.3 * S_reg)
```
- **S_jug**: F1 score for binary anomaly classification
- **S_det**: mAP@[.5:.95] COCO-style across 5 categories
- **S_reg**: max(0, 1 - MAE/5) on severity prediction (only TP boxes)

## Leaderboard Snapshot (2026-03-21)

| Rank | Name | S_jug | S_det | S_reg | Final |
|------|------|-------|-------|-------|-------|
| 1 | weihong | 0.66806 | 0.05601 | 0.84519 | 0.19559 |
| 2 | qlyyds | 0.63048 | 0.03337 | 0.86087 | 0.17756 |
| 3 | tianye | 0.67432 | 0.00029 | 0.86025 | 0.17416 |
| 4 | tianye | 0.68476 | 0.00170 | 0.84000 | 0.17337 |
| 5 | notfound | 0.65344 | 0.00928 | 0.85477 | 0.17181 |

## Bottleneck Analysis

**S_det is the critical bottleneck.** Even the #1 team has mAP = 0.056.

With current best scores (sjug=0.68, sdet=0.056, sreg=0.86):
- FinalScore = 0.68 * (0.7*0.056 + 0.3*0.86) = 0.68 * 0.297 = 0.202

**If sdet improves to 0.15:** 0.68 * (0.7*0.15 + 0.3*0.86) = 0.68 * 0.363 = **0.247** (+25%)
**If sdet improves to 0.25:** 0.68 * (0.7*0.25 + 0.3*0.86) = 0.68 * 0.433 = **0.294** (+50%)

→ Every 0.01 increase in sdet is worth ~0.005 in final score.

---

## Experiment Results

### Baseline (exp000) — Current Submission
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | 0.668 | 3-way vote: VLM + YOLO + CV |
| S_det | 0.056 | YOLOv8x + Qwen2-VL WBF fusion |
| S_reg | 0.845 | MLP + Isotonic calibration |
| **Final** | **0.196** | Top 4 on leaderboard |
| Val F1 | ~0.67 | 80-sample validation |
| YOLO mAP50 | 0.060 | After 50 epochs |
| YOLO mAP50-95 | 0.030 | Very low — anomalies are subtle |
| VLM val_loss | ~1.8 | 3 epochs LoRA r=64 |
| Sev MAE | 0.774 | After isotonic calibration |

**Key observations:**
- YOLO struggles because anomalies are subtle pixel-level differences, not salient objects
- Side-by-side concat input may confuse YOLO — it wasn't designed for comparison tasks
- VLM provides good classification but poor spatial localization
- CV diff provides reasonable localization but noisy categories
- 814/1517 training images are backgrounds (no anomaly) — class imbalance for YOLO

---

### exp001 — Frequency-Guided Dual-Stream Detector
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | — | |
| S_det | — | |
| S_reg | — | |
| **Final** | **—** | |

**Hypothesis:** Different anomaly types manifest in different frequency bands. Texture anomalies appear in high-frequency, color differences in low-frequency, structural distortions in mid-frequency. A frequency-decomposed dual-stream architecture can better separate and detect these.

**Status:** Pending

---

### exp002 — Cross-Attention Reference Transformer (CART)
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | — | |
| S_det | — | |
| S_reg | — | |
| **Final** | **—** | |

**Hypothesis:** Instead of concatenating src/enh, use cross-attention between DINOv2 features of both images. The attention maps naturally highlight anomalous regions. This is fundamentally different from object detection — it's reference-based change detection.

**Status:** Pending

---

### exp003 — RT-DETR + Multi-Channel Difference Input
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | — | |
| S_det | — | |
| S_reg | — | |
| **Final** | **—** | |

**Hypothesis:** RT-DETR is better for detecting small/subtle objects than YOLO. Feed it multi-channel difference maps (LAB diff + SSIM map + Laplacian diff + frequency diff) instead of raw images. This gives the detector pre-computed anomaly signals.

**Status:** Pending

---

### exp004 — Per-Category Specialist Ensemble
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | — | |
| S_det | — | |
| S_reg | — | |
| **Final** | **—** | |

**Hypothesis:** Each anomaly category has very different visual signatures. Training 5 specialized binary detectors (one per category) and ensembling them may outperform a single 5-class detector.

**Status:** Pending

---

### exp005 — Hierarchical Anomaly Transformer (HAT) ★ NeurIPS Target
| Metric | Value | Notes |
|--------|-------|-------|
| S_jug | — | |
| S_det | — | |
| S_reg | — | |
| **Final** | **—** | |

**Hypothesis:** A purpose-built architecture for reference-based face anomaly detection. Combines: (1) multi-scale feature extraction with shared backbone, (2) cross-reference attention at each scale, (3) anomaly-specific learnable tokens, (4) joint detection-classification-severity head. Novel end-to-end framework.

**Status:** Pending

---

## Insights Log

| Date | Experiment | Insight |
|------|-----------|---------|
| 2026-03-21 | baseline | sdet is the dominant bottleneck; improving it from 0.056 to 0.15 would jump from 0.20 to 0.25 |
| 2026-03-21 | baseline | YOLO mAP plateaus at ~0.06 after epoch 30; side-by-side concat may not be optimal for subtle anomaly detection |
| 2026-03-21 | baseline | 54% of training images have no anomaly — YOLO sees mostly empty labels |
| 2026-03-21 | baseline | VLM severity fusion (0.3 cv + 0.7 vlm) works well for sreg |
| 2026-03-21 | baseline | Duplicate labels in training data — need dedup in preprocessing |
| 2026-03-21 | literature | **Fatal flaw**: YOLO/VLM have no principled way to compare src vs enh. Feeding BOTH images is the #1 priority fix |
| 2026-03-21 | literature | Anomaly detection ≠ object detection. This is **reference-based change detection** — change detection literature (BIT, ChangeCLIP) is more relevant than YOLO |
| 2026-03-21 | literature | Frequency domain is critical: AI enhancement leaves spectral fingerprints — over-smoothing = missing high-freq, hallucinated details = unnatural high-freq peaks (F3Net, FreqAware AAAI24) |
| 2026-03-21 | literature | DINOv2 Siamese + Deformable DETR head operating in **difference feature space** is the most promising architecture (exp002/exp005 align with this) |
| 2026-03-21 | literature | Synthetic data augmentation (TPS warping, bilateral filtering, color shift) can 2-3x training data for underrepresented categories |
| 2026-03-21 | literature | Part-aware analysis (SAM2 segmentation → per-part comparison) could help Cat1 (structural) and Cat4 (color) specifically |
| 2026-03-21 | literature | NeurIPS framing: "Anomaly Detection as Learned Image Differencing" — formalize paired anomaly detection as distinct from single-image AD |
