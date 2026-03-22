#!/usr/bin/env python3
"""
+===============================================================================+
|  EXP006 -- Diff-Aware RT-DETR with Multi-Scale CV Detection                  |
|  NTIRE CVPR 2026  |  Kaggle H100                                             |
+===============================================================================+
|  CRITICAL FIX: S_det (mAP@[.5:.95]) = 0.019 caused by side-by-side canvas   |
|  breaking bbox coordinate mapping. This experiment fixes that by:             |
|                                                                               |
|  1. DIFF-AWARE INPUT: Alpha-blend LAB diff heatmap onto enhanced-only image  |
|     -> YOLO/RT-DETR sees anomaly regions highlighted                          |
|     -> Bbox coords are in correct enhanced-image space (NO offset needed!)    |
|                                                                               |
|  2. RT-DETR-x instead of YOLOv8x: DETR-style attention for small objects    |
|                                                                               |
|  3. MULTI-SCALE CV DETECTION: Diff at 3 scales (1x, 0.5x, 0.25x) + NMS     |
|                                                                               |
|  4. SOFT-NMS + CATEGORY-AWARE CALIBRATION before WBF                         |
|                                                                               |
|  5. IMPROVED WBF: RT-DETR=0.50, VLM=0.30, CV=0.20                           |
+===============================================================================+
"""

import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies ...")
_pip("insightface", "onnxruntime-gpu")
_pip("qwen-vl-utils")
_pip("einops", "timm", "scikit-image")
_pip("peft>=0.10.0", "accelerate>=0.28.0")
_pip("ultralytics>=8.4.0")
_pip("ensemble-boxes", "scikit-learn", "albumentations")
print("[Setup] Done.\n")

import json, csv, ast, re, time, warnings, glob, math, shutil, random
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.isotonic import IsotonicRegression

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ============================================================================
# DATA PATHS (same as exp004)
# ============================================================================
ROOT          = "/kaggle/input/datasets/trungkiet/anomaly-detection-dataset"
TRAIN_CSV     = f"{ROOT}/train_data/train_data/train_1_label.csv"
TRAIN_SRC_DIR = f"{ROOT}/train_data/train_data/source/source"
TRAIN_ENH_DIR = f"{ROOT}/train_data/train_data/enhance/enhance"
VAL_CSV       = f"{ROOT}/val_data/valid/validation_label.csv"
VAL_SRC_DIR   = f"{ROOT}/val_data/valid/source"
VAL_ENH_DIR   = f"{ROOT}/val_data/valid/enhance"
TEST_SRC_DIR  = f"{ROOT}/test_data/test/source"
TEST_ENH_DIR  = f"{ROOT}/test_data/test/enhance"

WORK_DIR      = "/kaggle/working"
YOLO_DATA_DIR = f"{WORK_DIR}/yolo_dataset"
YOLO_CKPT     = f"{WORK_DIR}/rtdetr_best.pt"
VLM_CKPT_DIR  = f"{WORK_DIR}/qwen_lora"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

BASE_MODEL_ID  = "Qwen/Qwen2-VL-7B-Instruct"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 64, 128, 0.05
LORA_TARGETS   = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
VLM_EPOCHS     = 3
VLM_BATCH      = 1
GRAD_ACCUM     = 8
VLM_LR         = 2e-4
VLM_MAX_LEN    = 4096
MAX_TRAIN_SAMP = 5000

# -- RT-DETR params --
YOLO_EPOCHS    = 100
YOLO_IMGSZ     = 1024
YOLO_BATCH     = 4          # RT-DETR at 1024 needs smaller batch
YOLO_PATIENCE  = 25
NEG_SAMPLE_RATIO = 0.20

# -- Detection thresholds --
MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.10
YOLO_CONF_FLOOR = 0.08      # lower floor for RT-DETR (more recall)
CV_DIFF_THRESH  = 4.0
CV_SSIM_THRESH  = 0.92

# -- Diff overlay --
DIFF_ALPHA      = 0.3        # alpha-blend weight for diff heatmap on enh image

# -- WBF: RT-DETR dominates --
WBF_WEIGHTS    = [0.50, 0.30, 0.20]   # [rtdetr, vlm, cv]
WBF_IOU_THRESH = 0.30
WBF_SKIP_BOX   = 0.04

# -- Soft-NMS --
SOFT_NMS_SIGMA = 0.5
SOFT_NMS_THRESH = 0.001

# -- Multi-scale CV --
CV_SCALES       = [1.0, 0.5, 0.25]

CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5


# ============================================================================
# DATA UTILS (same as exp004)
# ============================================================================
def parse_label_info(s):
    if not s or not s.strip(): return []
    try: return ast.literal_eval(s)
    except: return []

def load_csv(p):
    r = {}
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r[row["object_id"].strip()] = parse_label_info(row.get("label_info",""))
    return r

def region_to_xywh(region):
    tl, br = region["tl"], region["br"]
    return [float(min(tl["x"],br["x"])), float(min(tl["y"],br["y"])),
            float(abs(br["x"]-tl["x"])), float(abs(br["y"]-tl["y"]))]

def cn2id(cn):
    if cn in CAT_CN2ID: return CAT_CN2ID[cn]
    for k,v in CAT_CN2ID.items():
        if k in cn or cn in k: return v
    return 1

def find_img(d, oid, sfxs=("_src.png","_enh.png")):
    for s in sfxs:
        p = os.path.join(d, f"{oid}{s}")
        if os.path.exists(p): return p
    return None

def load_bgr(p):
    if not p or not os.path.exists(p): return None
    return cv2.imread(p)

def get_test_oids(d):
    return sorted(Path(f).stem.replace("_src","") for f in glob.glob(os.path.join(d,"*_src.png")))

def xywh2xyxy(b): return [b[0],b[1],b[0]+b[2],b[1]+b[3]]
def xyxy2xywh(b): return [b[0],b[1],b[2]-b[0],b[3]-b[1]]

def clamp_xywh(b,W,H):
    x,y,w,h=b; x=max(0.,min(float(x),W-1)); y=max(0.,min(float(y),H-1))
    w=max(1.,min(float(w),W-x)); h=max(1.,min(float(h),H-y)); return [x,y,w,h]

def iou(a,b):
    ax1,ay1,ax2,ay2=xywh2xyxy(a); bx1,by1,bx2,by2=xywh2xyxy(b)
    inter=max(0,min(ax2,bx2)-max(ax1,bx1))*max(0,min(ay2,by2)-max(ay1,by1))
    union=a[2]*a[3]+b[2]*b[3]-inter; return inter/union if union>0 else 0.0

def align(src, enh):
    if src.shape[:2] != enh.shape[:2]: return cv2.resize(enh,(src.shape[1],src.shape[0]))
    return enh

def deduplicate_annotations(anns):
    """Remove duplicate bounding boxes from annotations."""
    if not anns or len(anns) <= 1:
        return anns
    seen = set()
    unique = []
    for ann in anns:
        lbl = ann.get("label", {})
        reg = lbl.get("region")
        if reg:
            key = (round(reg["tl"]["x"],1), round(reg["tl"]["y"],1),
                   round(reg["br"]["x"],1), round(reg["br"]["y"],1),
                   lbl.get("画质问题",""))
            if key not in seen:
                seen.add(key)
                unique.append(ann)
        else:
            unique.append(ann)
    return unique


# ============================================================================
# DIFF-AWARE IMAGE CREATION (NEW -- the critical fix)
# ============================================================================

def compute_diff_heatmap(src_bgr, enh_bgr):
    """
    Compute LAB-space difference heatmap between source and enhanced images.
    Returns a BGR heatmap image (same size as enh) normalized to [0, 255].
    """
    enh_r = align(src_bgr, enh_bgr)
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    enh_lab = cv2.cvtColor(enh_r, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Combined L+a+b difference
    diff = np.sqrt(np.sum((src_lab - enh_lab) ** 2, axis=2))

    # Normalize to [0, 255]
    dmin, dmax = diff.min(), diff.max()
    if dmax - dmin > 1e-6:
        diff_norm = ((diff - dmin) / (dmax - dmin) * 255).astype(np.uint8)
    else:
        diff_norm = np.zeros_like(diff, dtype=np.uint8)

    # Apply colormap for better visibility
    heatmap = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
    return heatmap


def create_diff_aware_image(src_bgr, enh_bgr, alpha=DIFF_ALPHA):
    """
    Create diff-aware input: alpha-blend LAB diff heatmap onto enhanced image.
    This highlights anomaly regions while keeping bbox coords in enhanced-image space.
    NO offset correction needed!
    """
    enh_r = align(src_bgr, enh_bgr)
    heatmap = compute_diff_heatmap(src_bgr, enh_r)

    # Alpha blend: result = (1-alpha)*enh + alpha*heatmap
    blended = cv2.addWeighted(enh_r, 1.0 - alpha, heatmap, alpha, 0)
    return blended


# ============================================================================
# RT-DETR DATASET BUILDER (CRITICAL FIX: enhanced-only with diff overlay)
# ============================================================================

def build_rtdetr_dataset(csv_path, src_dir, enh_dir, out_dir, face_det,
                         split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """
    Build dataset for RT-DETR using diff-aware enhanced images.
    Key difference from exp004: NO side-by-side canvas!
    Bboxes are in the enhanced image coordinate space directly.
    """
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0

    # Separate positive and negative samples
    pos_oids = [oid for oid, anns in labels.items() if anns]
    neg_oids = [oid for oid, anns in labels.items() if not anns]

    # Subsample negatives
    random.seed(42)
    random.shuffle(neg_oids)
    max_neg = int(len(pos_oids) * neg_ratio / (1 - neg_ratio + 1e-6))
    neg_oids = neg_oids[:max_neg]

    selected = pos_oids + neg_oids
    print(f"[RT-DETR {split}] {len(pos_oids)} positive + {len(neg_oids)} negative = {len(selected)} total")

    for oid in tqdm(selected, desc=f"RT-DETR {split}"):
        anns = labels.get(oid, [])
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not src_path or not enh_path: skipped += 1; continue

        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None: skipped += 1; continue

        enh_r = align(src, enh)
        H, W = enh_r.shape[:2]

        # CRITICAL FIX: diff-aware enhanced image instead of side-by-side canvas
        diff_img = create_diff_aware_image(src, enh_r)

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), diff_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Deduplicate annotations
        anns = deduplicate_annotations(anns)

        yolo_lines = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题","结构失真"))
            region = lbl.get("region")
            if region:
                bxywh = region_to_xywh(region)
                # NO offset needed! Coords are already in enhanced-image space
                bxywh = clamp_xywh(bxywh, W, H)
            else:
                face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
                bxywh = list(xyxy2xywh(face_xyxy))
                bxywh = clamp_xywh(bxywh, W, H)

            # Convert to YOLO normalized format (center_x, center_y, w, h)
            cx = (bxywh[0] + bxywh[2] / 2) / W
            cy = (bxywh[1] + bxywh[3] / 2) / H
            nw = bxywh[2] / W
            nh = bxywh[3] / H
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(str(lbl_dir/f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[RT-DETR {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {
        "path": str(Path(out_dir).resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": NUM_CATS,
        "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]
    }
    p = str(Path(out_dir)/"data.yaml")
    with open(p, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_rtdetr(yaml_path, ckpt_path):
    """Train RT-DETR-x instead of YOLOv8x. Better for small/subtle objects."""
    from ultralytics import RTDETR
    print(f"\n[RT-DETR] Training RT-DETR-x @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs ...")
    model = RTDETR("rtdetr-x.pt")
    model.train(
        data=yaml_path,
        epochs=YOLO_EPOCHS,
        imgsz=YOLO_IMGSZ,
        batch=YOLO_BATCH,
        lr0=1e-4,             # RT-DETR uses lower LR than YOLO
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5,
        weight_decay=1e-4,
        # Augmentation (RT-DETR supports these)
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,
        # Training config
        device=0,
        workers=4,
        project=WORK_DIR,
        name="rtdetr_run",
        exist_ok=True,
        patience=YOLO_PATIENCE,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/rtdetr_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[RT-DETR] Saved -> {ckpt_path}")
    return ckpt_path


# ============================================================================
# SOFT-NMS (applied before WBF to remove redundant boxes from same source)
# ============================================================================

def soft_nms(boxes_xywh, scores, labels, sigma=SOFT_NMS_SIGMA, thresh=SOFT_NMS_THRESH):
    """
    Soft-NMS with Gaussian decay.
    boxes_xywh: list of [x,y,w,h] in normalized coords
    Returns filtered boxes, scores, labels.
    """
    if not boxes_xywh:
        return [], [], []

    N = len(boxes_xywh)
    # Convert to xyxy for IoU computation
    bxs = np.array([[b[0], b[1], b[0]+b[2], b[1]+b[3]] for b in boxes_xywh], dtype=np.float32)
    scs = np.array(scores, dtype=np.float32).copy()
    lbs = list(labels)
    indices = list(range(N))

    keep = []
    while indices:
        # Find max score
        max_idx = max(indices, key=lambda i: scs[i])
        keep.append(max_idx)
        indices.remove(max_idx)

        if not indices:
            break

        # Compute IoU of max_idx with all remaining
        remaining_to_remove = []
        for idx in indices:
            # IoU between bxs[max_idx] and bxs[idx]
            xx1 = max(bxs[max_idx][0], bxs[idx][0])
            yy1 = max(bxs[max_idx][1], bxs[idx][1])
            xx2 = min(bxs[max_idx][2], bxs[idx][2])
            yy2 = min(bxs[max_idx][3], bxs[idx][3])
            inter = max(0, xx2-xx1) * max(0, yy2-yy1)
            area_a = (bxs[max_idx][2]-bxs[max_idx][0]) * (bxs[max_idx][3]-bxs[max_idx][1])
            area_b = (bxs[idx][2]-bxs[idx][0]) * (bxs[idx][3]-bxs[idx][1])
            iou_val = inter / (area_a + area_b - inter + 1e-9)

            # Gaussian decay
            scs[idx] *= np.exp(-(iou_val ** 2) / sigma)

            if scs[idx] < thresh:
                remaining_to_remove.append(idx)

        for idx in remaining_to_remove:
            indices.remove(idx)

    out_boxes = [boxes_xywh[i] for i in keep]
    out_scores = [float(scs[i]) for i in keep]
    out_labels = [lbs[i] for i in keep]
    return out_boxes, out_scores, out_labels


# ============================================================================
# CATEGORY-AWARE CONFIDENCE CALIBRATION
# ============================================================================

class ConfidenceCalibrator:
    """Per-category Platt scaling learned on validation set."""
    def __init__(self):
        self.calibrated = False
        # Default scale/shift per category (identity transform)
        self.scales = {i: 1.0 for i in range(NUM_CATS)}
        self.shifts = {i: 0.0 for i in range(NUM_CATS)}

    def fit(self, val_predictions):
        """
        val_predictions: list of (category_id, raw_score, gt_match_bool)
        Learn per-category calibration.
        """
        from collections import defaultdict
        per_cat = defaultdict(lambda: ([], []))
        for cat, score, gt in val_predictions:
            per_cat[cat][0].append(score)
            per_cat[cat][1].append(float(gt))

        for cat in range(NUM_CATS):
            scores_list, gts = per_cat[cat]
            if len(scores_list) < 10:
                continue
            scores_arr = np.array(scores_list)
            gts_arr = np.array(gts)

            # Simple Platt scaling: find scale/shift that minimizes log-loss
            best_loss = float("inf")
            best_a, best_b = 1.0, 0.0
            for a in np.arange(0.5, 2.5, 0.1):
                for b in np.arange(-0.3, 0.3, 0.05):
                    calibrated = 1.0 / (1.0 + np.exp(-(a * scores_arr + b)))
                    calibrated = np.clip(calibrated, 1e-7, 1 - 1e-7)
                    loss = -np.mean(gts_arr * np.log(calibrated) + (1 - gts_arr) * np.log(1 - calibrated))
                    if loss < best_loss:
                        best_loss = loss
                        best_a, best_b = a, b
            self.scales[cat] = best_a
            self.shifts[cat] = best_b

        self.calibrated = True
        print(f"[Calibrator] Fitted per-category calibration")

    def calibrate(self, cat_id, score):
        if not self.calibrated:
            return score
        a = self.scales.get(cat_id, 1.0)
        b = self.shifts.get(cat_id, 0.0)
        return float(1.0 / (1.0 + np.exp(-(a * score + b))))


# ============================================================================
# FACE DETECTOR (same as exp004)
# ============================================================================

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
                                providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] Ready.")

    def best_xyxy(self, bgr, expand=0.12):
        faces = self.app.get(bgr)
        if not faces: return None
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
        x1,y1,x2,y2 = map(float, faces[0].bbox)
        H,W = bgr.shape[:2]; bw,bh = x2-x1, y2-y1
        return [max(0,x1-bw*expand), max(0,y1-bh*expand),
                min(W,x2+bw*expand), min(H,y2+bh*expand)]

    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]


# ============================================================================
# MULTI-SCALE DIFF ANALYZER (IMPROVED from exp004)
# ============================================================================

class MultiScaleDiffAnalyzer:
    """Compute difference at 3 scales and merge detections."""

    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"] * 0.6 + (1 - st["ssim"]) * 30.0 * 0.4
        return (st["mean_diff"] > CV_DIFF_THRESH or st["ssim"] < CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh = align(src, enh)
        H, W = src.shape[:2]
        x1,y1,x2,y2 = int(bbox_xyxy[0]),int(bbox_xyxy[1]),int(bbox_xyxy[2]),int(bbox_xyxy[3])
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(W,x2), min(H,y2)
        if x2 <= x1+4 or y2 <= y1+4: return {"valid": False}
        s = src[y1:y2,x1:x2]
        e = enh[y1:y2,x1:x2]
        sl = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(e, cv2.COLOR_BGR2LAB).astype(np.float32)
        dl = np.abs(sl - el)
        cd = float(np.sqrt(dl[:,:,1]**2 + dl[:,:,2]**2).mean())
        ld = float(dl[:,:,0].mean())
        md = (ld + cd) / 2
        sg = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
        eg = cv2.cvtColor(e, cv2.COLOR_BGR2GRAY)
        win = max(3, min(7, min(sg.shape) - (1 - min(sg.shape) % 2)))
        ss = float(ssim(sg, eg, win_size=win, data_range=255)) if min(sg.shape) >= 7 else 1.0
        sv, ev = float(np.var(sg)), float(np.var(eg))
        tr = ev / (sv + 1e-6)
        sl2 = cv2.Laplacian(sg, cv2.CV_32F)
        el2 = cv2.Laplacian(eg, cv2.CV_32F)
        lp = float(np.abs(sl2 - el2).mean())
        return dict(valid=True, mean_diff=float(md), lum_diff=ld, color_diff=cd,
                    ssim=ss, tex_ratio=tr, lap_diff=lp)

    def _localize_single_scale(self, src_face, enh_face, scale, offset_x, offset_y,
                                 orig_W, orig_H, min_area=80):
        """Localize anomalies at a single scale."""
        fH, fW = src_face.shape[:2]
        if scale < 1.0:
            sW, sH = max(16, int(fW * scale)), max(16, int(fH * scale))
            sf = cv2.resize(src_face, (sW, sH))
            ef = cv2.resize(enh_face, (sW, sH))
        else:
            sf, ef = src_face, enh_face
            sW, sH = fW, fH

        sl = cv2.cvtColor(sf, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(ef, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.abs(sl - el).mean(axis=2)

        # Scale-dependent Gaussian blur kernel
        ksize = max(3, int(21 * scale)) | 1  # ensure odd
        ds = cv2.GaussianBlur(diff, (ksize, ksize), 0)
        mu, sg = ds.mean(), ds.std()
        binary = (ds > max(mu + sg, CV_DIFF_THRESH)).astype(np.uint8)

        # Scale-dependent morphological kernel
        morph_k = max(3, int(13 * scale)) | 1
        k = np.ones((morph_k, morph_k), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)

        num, labels_m, stats, _ = cv2.connectedComponentsWithStats(binary)
        regs = []
        scale_inv = 1.0 / scale if scale > 0 else 1.0

        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            # Scale area threshold by scale^2
            if area < min_area * (scale ** 2):
                continue
            # Map back to original coordinates
            cx1 = int(stats[i, cv2.CC_STAT_LEFT] * scale_inv) + offset_x
            cy1 = int(stats[i, cv2.CC_STAT_TOP] * scale_inv) + offset_y
            cw = int(stats[i, cv2.CC_STAT_WIDTH] * scale_inv)
            ch = int(stats[i, cv2.CC_STAT_HEIGHT] * scale_inv)
            # Clamp to image
            cx1 = max(0, min(cx1, orig_W - 1))
            cy1 = max(0, min(cy1, orig_H - 1))
            cw = max(1, min(cw, orig_W - cx1))
            ch = max(1, min(ch, orig_H - cy1))

            md = float(diff[labels_m == i].mean())
            regs.append(dict(
                bbox_xyxy=[float(cx1), float(cy1), float(cx1 + cw), float(cy1 + ch)],
                mean_diff=md * (1.0 / scale),  # boost score for smaller scales
                area=int(area * (scale_inv ** 2)),
                scale=scale
            ))
        return regs

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=80):
        """Multi-scale localization: detect at 3 scales and merge with NMS."""
        enh = align(src, enh)
        H, W = src.shape[:2]
        fx1, fy1, fx2, fy2 = (int(v) for v in face_xyxy)
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(W, fx2), min(H, fy2)
        if fx2 - fx1 < 16 or fy2 - fy1 < 16:
            return []

        src_face = src[fy1:fy2, fx1:fx2]
        enh_face = enh[fy1:fy2, fx1:fx2]

        all_regs = []
        for scale in CV_SCALES:
            regs = self._localize_single_scale(
                src_face, enh_face, scale, fx1, fy1, W, H, min_area
            )
            all_regs.extend(regs)

        if not all_regs:
            return []

        # NMS to merge multi-scale detections
        all_regs.sort(key=lambda r: r["mean_diff"], reverse=True)
        kept = []
        for reg in all_regs:
            is_dup = False
            for k in kept:
                # Compute IoU between xyxy bboxes
                bx_a, bx_k = reg["bbox_xyxy"], k["bbox_xyxy"]
                xx1 = max(bx_a[0], bx_k[0]); yy1 = max(bx_a[1], bx_k[1])
                xx2 = min(bx_a[2], bx_k[2]); yy2 = min(bx_a[3], bx_k[3])
                inter = max(0, xx2-xx1) * max(0, yy2-yy1)
                area_a = (bx_a[2]-bx_a[0]) * (bx_a[3]-bx_a[1])
                area_b = (bx_k[2]-bx_k[0]) * (bx_k[3]-bx_k[1])
                iou_val = inter / (area_a + area_b - inter + 1e-9)
                if iou_val > 0.45:
                    is_dup = True
                    # Merge: expand the kept box
                    k["bbox_xyxy"] = [
                        min(bx_a[0], bx_k[0]), min(bx_a[1], bx_k[1]),
                        max(bx_a[2], bx_k[2]), max(bx_a[3], bx_k[3])
                    ]
                    k["mean_diff"] = max(k["mean_diff"], reg["mean_diff"])
                    break
            if not is_dup:
                kept.append(reg)

        return kept[:top_k]

    @staticmethod
    def heuristic_cat(st):
        if not st["valid"]: return 1
        if st["color_diff"] > 18: return 4
        if st["tex_ratio"] < 0.45 or st["tex_ratio"] > 2.5 or st["lap_diff"] > 25: return 3
        if st["ssim"] < 0.70: return 1
        if st["mean_diff"] > 20: return 2
        return 1

    @staticmethod
    def features(st):
        if not st["valid"]: return np.zeros(8, np.float32)
        return np.array([
            min(st["mean_diff"]/60., 1.),
            max(0., 1. - st["ssim"]),
            min(st["color_diff"]/30., 1.),
            min(abs(math.log(max(st["tex_ratio"], 1e-3))) / 2., 1.),
            min(st["lum_diff"]/50., 1.),
            min(st["lap_diff"]/60., 1.),
            min(st["mean_diff"]/30., 1.),
            float(st["ssim"] < 0.80)
        ], np.float32)


# ============================================================================
# SEVERITY ESTIMATION (same structure as exp004)
# ============================================================================

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


class SeverityEstimator:
    def __init__(self):
        self.mlp = SeverityMLP().to(DEVICE)
        self.iso = None
        self.fitted = False

    def train(self, feats, labels):
        if len(feats) < 20: return
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        Y = torch.tensor(labels, dtype=torch.float32).to(DEVICE)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
        self.mlp.train()
        for _ in range(300):
            opt.zero_grad()
            loss = F.huber_loss(self.mlp(X), Y, delta=1.0)
            loss.backward(); opt.step(); sch.step()
        self.mlp.eval()
        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        try:
            self.iso = IsotonicRegression(out_of_bounds="clip")
            self.iso.fit(raw.reshape(-1,1), labels)
        except:
            self.iso = None
        self.fitted = True
        print(f"[SevEst] Final MAE={float(np.abs(self._predict_np(feats)-labels).mean()):.4f}")

    def _predict_np(self, feats):
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        if self.iso:
            raw = self.iso.predict(raw.reshape(-1,1))
        return np.clip(raw, -5., 0.)

    def from_cv(self, st):
        if not self.fitted:
            f = MultiScaleDiffAnalyzer.features(st)
            return float(max(-5., -5. * (f * np.array([0.35,0.30,0.20,0.15,0,0,0,0])).sum()))
        return float(self._predict_np(MultiScaleDiffAnalyzer.features(st).reshape(1,-1))[0])

    def fuse(self, cv_sev, vlm_sev):
        if vlm_sev is None: return cv_sev
        return float(max(-5., min(0., 0.30 * cv_sev + 0.70 * vlm_sev)))


def collect_sev_data(csv_path, src_dir, enh_dir, diff_an, face_det, max_n=2000):
    labels = load_csv(csv_path)
    feats, targets = [], []
    for oid, anns in tqdm(list(labels.items())[:max_n], desc="SevData"):
        if not anns: continue
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        src = load_bgr(sp); enh = load_bgr(ep)
        if src is None or enh is None: continue
        enh_r = align(src, enh); H, W = enh_r.shape[:2]
        face_xy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
        for ann in anns:
            lbl = ann.get("label", {})
            sev = float(lbl.get("严重程度打分", "-2") or "-2")
            reg = lbl.get("region")
            bbox_xyxy = xywh2xyxy(clamp_xywh(region_to_xywh(reg), W, H)) if reg else face_xy
            st = diff_an.region_stats(src, enh_r, bbox_xyxy)
            if not st["valid"]: continue
            feats.append(MultiScaleDiffAnalyzer.features(st))
            targets.append(max(-5., min(0., sev)))
    if not feats: return np.zeros((0,8), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, np.float32)


# ============================================================================
# VLM TRAINING (same structure as exp004)
# ============================================================================

USER_P = """\
Two images are provided:
- Image 1 = ORIGINAL (before enhancement)
- Image 2 = ENHANCED (after AI face enhancement)

Carefully compare both images and detect every facial anomaly introduced by the enhancement process in Image 2.

ANOMALY CATEGORIES:
0 - Erroneous Generation: Wrong identity / hallucinated features on blurry input
1 - Structural Distortion: Unnatural anatomy, distorted shape, face-neck misalignment
2 - Facial Artifacts: Ghosting, smearing, color blobs, dirty patches on face
3 - Facial Texture Abnormality: Over-smoothed plastic skin OR fake synthesized detail/stubble
4 - Facial Color Difference: Skin tone mismatch between face and original/neck

INSTRUCTIONS:
- BBOX format: [x_min, y_min, width, height] in absolute pixels of Image 2
- SEVERITY: float [-5.0, 0.0] where -5=catastrophic, -3=severe, -2=moderate, -1=minor, 0=none
- Be precise with bounding boxes - they should tightly encompass each anomaly region
- Output valid JSON only, no markdown. Max 5 detections.

If no anomaly: {"has_anomaly": false, "detections": []}
Otherwise:
{
  "has_anomaly": true,
  "detections": [
    {"category_id": <0-4>, "confidence": <0.01-1.00>, "severity": <-5.0 to 0.0>, "bbox": [x_min, y_min, width, height]}
  ]
}"""


def build_vlm_records(csv_path, src_dir, enh_dir, max_n=MAX_TRAIN_SAMP):
    labels = load_csv(csv_path)
    anom, norm = [], []
    for oid, anns in labels.items():
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        img = load_bgr(ep)
        if img is None: continue
        H, W = img.shape[:2]
        if not anns:
            tgt = json.dumps({"has_anomaly": False, "detections": []})
        else:
            dets = []
            for ann in deduplicate_annotations(anns):
                lbl = ann.get("label", {})
                cat = cn2id(lbl.get("画质问题","结构失真"))
                sev = max(-5., min(0., float(lbl.get("严重程度打分","-2") or "-2")))
                reg = lbl.get("region")
                bbox = clamp_xywh(region_to_xywh(reg), W, H) if reg else [0., 0., float(W), float(H)]
                dets.append({"category_id": cat, "confidence": 0.95,
                             "severity": round(sev, 1),
                             "bbox": [round(v, 1) for v in bbox]})
            tgt = json.dumps({"has_anomaly": True, "detections": dets}, ensure_ascii=False)
        rec = dict(src=sp, enh=ep, tgt=tgt, has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a = int(max_n * 0.60); n_n = max_n - n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
    return anom[:n_a] + norm[:n_n]


def load_base(mid):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    return (Qwen2VLForConditionalGeneration.from_pretrained(
                mid, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto"),
            AutoProcessor.from_pretrained(mid, min_pixels=128*28*28, max_pixels=512*28*28))


def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    return get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS, lora_dropout=LORA_DROPOUT,
        bias="none", task_type=TaskType.CAUSAL_LM))


def _make_inputs(rec, proc, max_len):
    try:
        from qwen_vl_utils import process_vision_info as pvi
    except:
        pvi = None
    msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "ORIGINAL:"},
            {"type": "image", "image": f"file://{rec['src']}"},
            {"type": "text", "text": "ENHANCED:"},
            {"type": "image", "image": f"file://{rec['enh']}"},
            {"type": "text", "text": USER_P}
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": rec["tgt"]}]}
    ]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if pvi:
        imgs, vids = pvi(msgs)
        inputs = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt")
    else:
        inputs = proc(text=[text],
                      images=[Image.open(rec["src"]).convert("RGB"),
                              Image.open(rec["enh"]).convert("RGB")],
                      padding=True, return_tensors="pt")
    if inputs["input_ids"].shape[1] > max_len:
        raise ValueError("too long")
    ids = inputs["input_ids"][0]
    ids_list = ids.tolist()
    asst_tok = proc.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
    labels_t = [-100] * len(ids_list)
    for i in range(len(ids_list) - len(asst_tok)):
        if ids_list[i:i+len(asst_tok)] == asst_tok:
            for j in range(i + len(asst_tok), len(ids_list)):
                labels_t[j] = ids_list[j]
            break
    return {
        "input_ids": ids.unsqueeze(0),
        "attention_mask": inputs["attention_mask"],
        "labels": torch.tensor(labels_t, dtype=torch.long).unsqueeze(0),
        "pixel_values": inputs.get("pixel_values"),
        "image_grid_thw": inputs.get("image_grid_thw")
    }


def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup
    model.train()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=VLM_LR, weight_decay=0.01)
    steps_ep = max(1, len(train_recs) // (VLM_BATCH * GRAD_ACCUM))
    total = steps_ep * VLM_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total * 0.05)), total)
    best_vl = float("inf")
    for epoch in range(1, VLM_EPOCHS + 1):
        random.shuffle(train_recs)
        optimizer.zero_grad()
        step = 0; ep_loss = 0.
        for si in tqdm(range(steps_ep), desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                try:
                    b = _make_inputs(train_recs[(si * GRAD_ACCUM + mi) % len(train_recs)], proc, VLM_MAX_LEN)
                    loss = model(**{k: v.to(DEVICE) for k, v in b.items() if v is not None}).loss / GRAD_ACCUM
                    loss.backward()
                    ep_loss += loss.item()
                except:
                    continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step += 1
        model.eval()
        vl_list = []
        for rec in val_recs[:40]:
            try:
                with torch.no_grad():
                    vl_list.append(
                        model(**{k: v.to(DEVICE) for k, v in _make_inputs(rec, proc, VLM_MAX_LEN).items()
                                 if v is not None}).loss.item())
            except:
                pass
        model.train()
        if vl_list:
            vl = float(np.mean(vl_list))
            if vl < best_vl:
                best_vl = vl
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                proc.save_pretrained(out_dir)


# ============================================================================
# RT-DETR DETECTOR (REPLACES YOLODetector -- NO canvas, NO offset)
# ============================================================================

class RTDETRDetector:
    def __init__(self, ckpt):
        from ultralytics import RTDETR
        self.model = RTDETR(ckpt)
        print(f"[RT-DETR] Loaded from {ckpt}")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        """
        Detect anomalies on diff-aware enhanced image.
        Returns normalized xyxy boxes in the enhanced image coordinate space.
        NO side-by-side, NO offset correction needed!
        """
        enh_r = align(src_bgr, enh_bgr)
        H, W = enh_r.shape[:2]

        # Create diff-aware input (same as training)
        diff_img = create_diff_aware_image(src_bgr, enh_r)

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0])
                lb = int(box.cls[0])
                # Coordinates are directly in enhanced-image space!
                x1 = max(0., float(x1)); y1 = max(0., float(y1))
                x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
                if x2 - x1 < 4 or y2 - y1 < 4: continue
                bxs.append([x1/W, y1/H, x2/W, y2/H])
                scs.append(sc)
                lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(diff_img)

        if tta:
            # Horizontal flip TTA
            fb, fs, fl = _run(cv2.flip(diff_img, 1))
            for b, s, l in zip(fb, fs, fl):
                bxs.append([1 - b[2], b[1], 1 - b[0], b[3]])
                scs.append(s * 0.9)
                lbs.append(l)

            # Slight brightness TTA
            bright = cv2.convertScaleAbs(diff_img, alpha=1.1, beta=10)
            bb, bs2, bl2 = _run(bright)
            for b, s, l in zip(bb, bs2, bl2):
                bxs.append(b)
                scs.append(s * 0.85)
                lbs.append(l)

        return bxs, scs, lbs


# ============================================================================
# VLM DETECTOR (same as exp004)
# ============================================================================

class VLMDetector:
    def __init__(self, lora_dir, base_id=BASE_MODEL_ID):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        try:
            from qwen_vl_utils import process_vision_info as pvi
            self._pvi = pvi
        except:
            self._pvi = None
        if os.path.isdir(lora_dir) and os.path.exists(f"{lora_dir}/adapter_config.json"):
            from peft import PeftModel
            base = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
            self.model = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            lora_dir if os.path.isdir(lora_dir) else base_id,
            min_pixels=128*28*28, max_pixels=768*28*28)
        print("[VLM] Ready.")

    def detect(self, src_path, enh_path, W, H):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "ORIGINAL image:"},
            {"type": "image", "image": f"file://{src_path}"},
            {"type": "text", "text": "ENHANCED image:"},
            {"type": "image", "image": f"file://{enh_path}"},
            {"type": "text", "text": USER_P}
        ]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if self._pvi:
            imgs, vids = self._pvi(msgs)
            inputs = self.processor(text=[text], images=imgs, videos=vids,
                                    padding=True, return_tensors="pt").to(DEVICE)
        else:
            pils = [Image.open(src_path).convert("RGB"), Image.open(enh_path).convert("RGB")]
            inputs = self.processor(text=[text], images=pils, padding=True,
                                    return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                      pad_token_id=self.processor.tokenizer.eos_token_id)
        raw = self.processor.batch_decode(
            [o[len(i):] for i, o in zip(inputs.input_ids, gen)],
            skip_special_tokens=True)[0]
        parsed = self._parse(raw)
        bxs, scs, lbs, sevs = [], [], [], {}
        for d in parsed.get("detections", []):
            sc = float(d.get("confidence", 0.5))
            if sc < VLM_CONF_FLOOR: continue
            lb = int(d.get("category_id", 1))
            sev = float(d.get("severity", -2.0))
            rb = d.get("bbox")
            if rb and len(rb) == 4:
                bx = clamp_xywh(rb, W, H)
                x1n, y1n = bx[0]/W, bx[1]/H
                x2n, y2n = (bx[0]+bx[2])/W, (bx[1]+bx[3])/H
            else:
                x1n, y1n, x2n, y2n = 0., 0., 1., 1.
            bxs.append([x1n, y1n, x2n, y2n])
            scs.append(sc)
            lbs.append(float(lb))
            sevs[(round(x1n, 3), round(y1n, 3))] = sev
        return bxs, scs, lbs, sevs, parsed.get("has_anomaly", False)

    @staticmethod
    def _parse(text):
        text = re.sub(r"```[a-z]*", "", text).replace("```", "").strip()
        for pat in [r'\{[^{}]*"has_anomaly"[^{}]*\}', r'\{.*?"has_anomaly".*?\}', r'\{.*\}']:
            m = re.search(pat, text, re.DOTALL)
            if m:
                try:
                    o = json.loads(m.group())
                    if "has_anomaly" in o:
                        o.setdefault("detections", [])
                        return o
                except:
                    pass
        return {"has_anomaly": any(w in text.lower() for w in ("anomal","distort","artifact")),
                "detections": []}


# ============================================================================
# WBF FUSION (IMPROVED)
# ============================================================================

def wbf_fuse(boxes_list, scores_list, labels_list, W, H, calibrator=None):
    """
    WBF fusion with pre-fusion Soft-NMS per source and optional calibration.
    """
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except:
        return []

    # Apply Soft-NMS per source before WBF
    cleaned_boxes, cleaned_scores, cleaned_labels = [], [], []
    for bxs, scs, lbs in zip(boxes_list, scores_list, labels_list):
        if not bxs:
            cleaned_boxes.append([])
            cleaned_scores.append([])
            cleaned_labels.append([])
            continue
        # Convert normalized xyxy to xywh for soft_nms
        bxs_xywh = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in bxs]
        nb, ns, nl = soft_nms(bxs_xywh, scs, lbs)
        # Convert back to xyxy
        nb_xyxy = [[b[0], b[1], b[0]+b[2], b[1]+b[3]] for b in nb]
        cleaned_boxes.append(nb_xyxy)
        cleaned_scores.append(ns)
        cleaned_labels.append(nl)

    valid = [(b, s, l) for b, s, l in zip(cleaned_boxes, cleaned_scores, cleaned_labels) if b]
    if not valid: return []
    bx, sc, lb = zip(*valid)
    wts = WBF_WEIGHTS[:len(bx)]
    fb, fs, fl = weighted_boxes_fusion(
        list(bx), list(sc), list(lb),
        weights=wts, iou_thr=WBF_IOU_THRESH, skip_box_thr=WBF_SKIP_BOX
    )

    results = []
    for box, score, label in zip(fb, fs, fl):
        cat_id = int(round(label))
        # Apply calibration if available
        if calibrator is not None:
            score = calibrator.calibrate(cat_id, float(score))
        x1, y1, x2, y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        results.append(dict(
            bbox_xywh=clamp_xywh([x1, y1, x2-x1, y2-y1], W, H),
            score=float(score),
            category_id=cat_id
        ))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ============================================================================
# F1 THRESHOLD OPTIMIZER
# ============================================================================

def optimize_f1_threshold(pipeline, max_n=200):
    """Sweep thresholds on val set to find optimal F1 operating point."""
    if not os.path.exists(VAL_CSV):
        return 0.5

    labels = load_csv(VAL_CSV)
    oids = list(labels.keys())[:max_n]
    scores_and_labels = []

    for oid in tqdm(oids, desc="F1 sweep"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue

        gt = 1 if labels[oid] else 0
        pred = pipeline.process(sp, ep, oid)

        if pred["scores"]:
            score = max(pred["scores"])
        else:
            score = 0.0

        scores_and_labels.append((score, gt))

    if not scores_and_labels:
        return 0.5

    best_f1, best_thr = 0, 0.5
    for thr in np.arange(0.05, 0.95, 0.05):
        tp = sum(1 for s, g in scores_and_labels if s >= thr and g == 1)
        fp = sum(1 for s, g in scores_and_labels if s >= thr and g == 0)
        fn = sum(1 for s, g in scores_and_labels if s < thr and g == 1)
        p = tp / (tp + fp + 1e-9)
        r = tp / (tp + fn + 1e-9)
        f1 = 2*p*r / (p + r + 1e-9)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr

    print(f"[F1-Opt] Best threshold={best_thr:.2f}  F1={best_f1:.4f}")
    return best_thr


# ============================================================================
# MASTER PIPELINE
# ============================================================================

class MasterPipeline:
    def __init__(self, rtdetr, vlm, face_det, diff_an, sev_est, calibrator=None, use_tta=True):
        self.rtdetr = rtdetr
        self.vlm = vlm
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est
        self.calibrator = calibrator
        self.use_tta = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0, bboxes=[], category_ids=[], scores=[], severities=[])
        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None: return empty

        H, W = enh.shape[:2]
        enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # RT-DETR detection (diff-aware, correct coordinates)
        try:
            y_bxs, y_scs, y_lbs = self.rtdetr.detect(src, enh_r, tta=self.use_tta)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # VLM detection
        try:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = self.vlm.detect(src_path, enh_path, W, H)
        except:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = [], [], [], {}, False

        # Multi-scale CV detection
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        has_anomaly = vlm_anom or bool(y_bxs) or (cv_anom and cv_score > CV_DIFF_THRESH)
        if not has_anomaly:
            return empty

        # WBF fusion with Soft-NMS pre-processing and calibration
        fused = wbf_fuse(
            [y_bxs, v_bxs, c_bxs],
            [y_scs, v_scs, c_scs],
            [y_lbs, v_lbs, c_lbs],
            W, H,
            calibrator=self.calibrator
        )

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(
                bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                score=0.35,
                category_id=self.diff_an.heuristic_cat(st),
                _sev=self.sev_est.from_cv(st)
            )]

        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)
            vlm_sev = v_sevs.get((round(bxywh[0]/W, 3), round(bxywh[1]/H, 3)))
            severity = d.get("_sev") or self.sev_est.fuse(cv_sev, vlm_sev)
            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))
        return result


def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels = load_csv(VAL_CSV)
    TP = FP = FN = 0
    for oid in tqdm(list(labels.keys())[:max_n], desc="Val"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt = 1 if labels[oid] else 0
        pr = pipeline.process(sp, ep, oid)["anomaly_status"]
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP / (TP + FP + 1e-9); r = TP / (TP + FN + 1e-9)
    f1 = 2*p*r / (p + r + 1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 65)
    print("  EXP006 -- Diff-Aware RT-DETR + Multi-Scale CV")
    print("  CRITICAL FIX: No side-by-side canvas, coords in enh-space")
    print("  RT-DETR-x, Soft-NMS, category-aware calibration")
    print("=" * 65 + "\n")

    face_det = FaceDetector()
    diff_an = MultiScaleDiffAnalyzer()
    sev_est = SeverityEstimator()
    calibrator = ConfidenceCalibrator()

    # ── Phase 1: Severity Estimation Training ──
    print("\n[Phase 1] Severity estimation ...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 2: RT-DETR Training (DIFF-AWARE, NO side-by-side) ──
    print("\n[Phase 2] RT-DETR dataset + training ...")
    if os.path.exists(TRAIN_CSV):
        build_rtdetr_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                             YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_rtdetr_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                 YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_rtdetr(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    # Fallback: if no trained checkpoint, try using pretrained
    rtdetr_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "rtdetr-x.pt"

    # ── Phase 3: VLM Training ──
    print("\n[Phase 3] VLM training ...")
    if os.path.exists(TRAIN_CSV):
        recs = build_vlm_records(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR)
        val_extra = build_vlm_records(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, max_n=500) \
            if os.path.exists(VAL_CSV) else []
        sp = int(len(recs) * 0.92)
        random.shuffle(recs)
        base, proc = load_base(BASE_MODEL_ID)
        lora_m = apply_lora(base)
        run_vlm_training(lora_m, proc, recs[:sp], recs[sp:] + val_extra[:50], VLM_CKPT_DIR)
        del lora_m, base
        torch.cuda.empty_cache()

    # ── Phase 4: Build Pipeline ──
    print("\n[Phase 4] Building pipeline ...")
    rtdetr_det = RTDETRDetector(rtdetr_ckpt)
    vlm_det = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)
    pipeline = MasterPipeline(rtdetr_det, vlm_det, face_det, diff_an, sev_est,
                              calibrator=calibrator, use_tta=True)

    # ── Phase 5: Calibration on Validation Set ──
    print("\n[Phase 5] Confidence calibration on validation set ...")
    if os.path.exists(VAL_CSV):
        val_labels = load_csv(VAL_CSV)
        cal_data = []  # (cat_id, raw_score, gt_match)
        val_oids_sample = list(val_labels.keys())[:300]
        for oid in tqdm(val_oids_sample, desc="Calibration"):
            sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
            ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
            if not sp or not ep: continue
            gt_anns = val_labels[oid]
            gt_has = 1 if gt_anns else 0
            pred = pipeline.process(sp, ep, oid)
            for cat_id, score in zip(pred["category_ids"], pred["scores"]):
                # Simple: if gt has anomaly, assume detection is a true positive
                # This is approximate but helps calibrate per-category
                cal_data.append((cat_id, score, gt_has))
        if len(cal_data) > 50:
            calibrator.fit(cal_data)
            # Rebuild pipeline with calibrator
            pipeline = MasterPipeline(rtdetr_det, vlm_det, face_det, diff_an, sev_est,
                                      calibrator=calibrator, use_tta=True)

    # ── Phase 6: Validation ──
    print("\n[Phase 6] Validation ...")
    evaluate(pipeline, max_n=80)

    # ── Phase 7: Test Inference ──
    print("\n[Phase 7] Test inference ...")
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions, errors = [], 0
    for oid in tqdm(test_oids, desc="Test"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png","_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception as e:
            pred = dict(object_id=oid, anomaly_status=0, bboxes=[],
                       category_ids=[], scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    n_boxes = sum(len(p["bboxes"]) for p in predictions)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP006 Diff-Aware RT-DETR")
    print(f"  Anomaly: {n_anom}/{len(predictions)}  |  Total boxes: {n_boxes}  |  Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
