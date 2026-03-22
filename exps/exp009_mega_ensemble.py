#!/usr/bin/env python3
"""
EXP009 — Mega Ensemble: Maximum Performance Kitchen Sink
NTIRE CVPR 2026 Face Anomaly Detection  |  Kaggle H100

CRITICAL FIX: YOLO trains on enhanced-only images (NOT side-by-side canvas).
Bbox labels are in enhanced image coordinate space directly.
This fixes the coordinate mapping issue that killed S_det.

Pipeline:
  1. Face detection (InsightFace) + Severity MLP
  2. YOLOv8x enhanced-only @ 1024 (main detector)
  3. YOLOv8m enhanced-only @ 640  (diversity detector)
  4. RT-DETR-l enhanced-only @ 1024
  5. VLM LoRA fine-tune (Qwen2-VL-7B)
  6. Category classifier (ResNet-18 on cropped anomalies)
  7. Calibration on validation (Platt scaling + F1 threshold)
  8. Inference with TTA + 5-way mega WBF ensemble + Soft-NMS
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
_pip("torchvision")
print("[Setup] Done.\n")

import json, csv, ast, re, time, warnings, glob, math, shutil, random, copy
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
from sklearn.linear_model import LogisticRegression

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ── Paths ──
ROOT          = "/kaggle/input/datasets/trungkiet/anomaly-detection-dataset"
TRAIN_CSV     = f"{ROOT}/train_data/train_data/train_1_label.csv"
TRAIN_SRC_DIR = f"{ROOT}/train_data/train_data/source/source"
TRAIN_ENH_DIR = f"{ROOT}/train_data/train_data/enhance/enhance"
VAL_CSV       = f"{ROOT}/val_data/valid/validation_label.csv"
VAL_SRC_DIR   = f"{ROOT}/val_data/valid/source"
VAL_ENH_DIR   = f"{ROOT}/val_data/valid/enhance"
TEST_SRC_DIR  = f"{ROOT}/test_data/test/source"
TEST_ENH_DIR  = f"{ROOT}/test_data/test/enhance"

WORK_DIR       = "/kaggle/working"
YOLO_DATA_DIR  = f"{WORK_DIR}/yolo_enh_dataset"
YOLOX_CKPT     = f"{WORK_DIR}/yolox_best.pt"
YOLOM_CKPT     = f"{WORK_DIR}/yolom_best.pt"
RTDETR_CKPT    = f"{WORK_DIR}/rtdetr_best.pt"
VLM_CKPT_DIR   = f"{WORK_DIR}/qwen_lora"
CAT_CLS_CKPT   = f"{WORK_DIR}/cat_classifier.pt"
OUTPUT_PATH    = f"{WORK_DIR}/prediction.json"

BASE_MODEL_ID  = "Qwen/Qwen2-VL-7B-Instruct"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 64, 128, 0.05
LORA_TARGETS   = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
VLM_EPOCHS     = 3
VLM_BATCH      = 1
GRAD_ACCUM     = 8
VLM_LR         = 2e-4
VLM_MAX_LEN    = 4096
MAX_TRAIN_SAMP = 5000

# YOLO configs
YOLOX_EPOCHS   = 80
YOLOX_IMGSZ    = 1024
YOLOX_BATCH    = 6
YOLOM_EPOCHS   = 60
YOLOM_IMGSZ    = 640
YOLOM_BATCH    = 16
YOLO_PATIENCE  = 20
NEG_SAMPLE_RATIO = 0.15

# RT-DETR config
RTDETR_EPOCHS  = 60
RTDETR_IMGSZ   = 1024
RTDETR_BATCH   = 4

MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.08
YOLO_CONF_FLOOR = 0.08
CV_DIFF_THRESH  = 3.5
CV_SSIM_THRESH  = 0.93

# 5-way WBF: yolo_x, yolo_m, rtdetr, vlm, cv
WBF_WEIGHTS    = [0.30, 0.15, 0.25, 0.15, 0.15]
WBF_IOU_THRESH = 0.30
WBF_SKIP_BOX   = 0.03

CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5


# ══════════════════════════════════════════════════════════════════════════════
# Utility Functions
# ══════════════════════════════════════════════════════════════════════════════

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
    if not anns or len(anns) <= 1: return anns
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


# ══════════════════════════════════════════════════════════════════════════════
# Face Detector
# ══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
                                providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] Ready")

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


# ══════════════════════════════════════════════════════════════════════════════
# CRITICAL FIX: Enhanced-Only YOLO Dataset with LAB Diff Overlay
# Bboxes are in enhanced image coordinate space directly — no canvas offset!
# ══════════════════════════════════════════════════════════════════════════════

def compute_diff_overlay(src, enh, alpha=0.25):
    """Compute LAB diff map and alpha-blend onto enhanced image as visual hint."""
    enh_a = align(src, enh)
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    enh_lab = cv2.cvtColor(enh_a, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.abs(src_lab - enh_lab)
    # Combine L, A, B channels into a single diff magnitude
    diff_mag = np.sqrt(diff[:,:,0]**2 + diff[:,:,1]**2 + diff[:,:,2]**2)
    # Normalize to 0-255
    diff_norm = np.clip(diff_mag / (diff_mag.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
    # Apply colormap for visual hint
    diff_color = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)
    # Alpha blend: highlight differences on the enhanced image
    blended = cv2.addWeighted(enh_a, 1.0 - alpha, diff_color, alpha, 0)
    return blended


def build_yolo_enhanced_dataset(csv_path, src_dir, enh_dir, out_dir, face_det,
                                 split="train", neg_ratio=NEG_SAMPLE_RATIO,
                                 use_diff_overlay=True):
    """
    FIXED YOLO dataset: Enhanced-only images (NOT side-by-side canvas).
    Bbox labels are directly in enhanced image coordinate space.
    Optionally alpha-blends LAB diff map onto enhanced image as visual hint.
    """
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0

    pos_oids = [oid for oid, anns in labels.items() if anns]
    neg_oids = [oid for oid, anns in labels.items() if not anns]

    random.seed(42)
    random.shuffle(neg_oids)
    max_neg = int(len(pos_oids) * neg_ratio / (1 - neg_ratio + 1e-6))
    neg_oids = neg_oids[:max_neg]
    selected = pos_oids + neg_oids

    print(f"[YOLO-Enh {split}] {len(pos_oids)} pos + {len(neg_oids)} neg = {len(selected)} total")

    for oid in tqdm(selected, desc=f"YOLO-Enh {split}"):
        anns = labels.get(oid, [])
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not src_path or not enh_path: skipped += 1; continue

        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None: skipped += 1; continue

        enh_r = align(src, enh)
        H, W = enh_r.shape[:2]

        # CRITICAL: Use enhanced-only image (with optional diff overlay)
        if use_diff_overlay:
            out_img = compute_diff_overlay(src, enh_r, alpha=0.20)
        else:
            out_img = enh_r.copy()

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Deduplicate annotations
        anns = deduplicate_annotations(anns)

        yolo_lines = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            region = lbl.get("region")
            if region:
                bxywh = region_to_xywh(region)
                # NO canvas offset! Bbox is directly in enhanced image space
                bxywh = clamp_xywh(bxywh, W, H)
            else:
                face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
                bxywh = list(xyxy2xywh(face_xyxy))
                bxywh = clamp_xywh(bxywh, W, H)

            # Convert to YOLO format: normalized center x, center y, width, height
            cx = (bxywh[0] + bxywh[2]/2) / W
            cy = (bxywh[1] + bxywh[3]/2) / H
            nw = bxywh[2] / W
            nh = bxywh[3] / H
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(str(lbl_dir/f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO-Enh {split}] Done | skipped={skipped}")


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


# ══════════════════════════════════════════════════════════════════════════════
# YOLO Training (two models: YOLOv8x @ 1024, YOLOv8m @ 640)
# ══════════════════════════════════════════════════════════════════════════════

def train_yolo(yaml_path, ckpt_path, model_name="yolov8x.pt",
               epochs=80, imgsz=1024, batch=6, patience=20, run_name="yolo_run"):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training {model_name} @ {imgsz}px for {epochs} epochs ...")
    model = YOLO(model_name)
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=5e-4,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5,
        weight_decay=5e-4,
        hsv_h=0.02, hsv_s=0.8, hsv_v=0.5,
        degrees=10.0,
        translate=0.15,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.8,
        mixup=0.15,
        erasing=0.3,
        device=0,
        workers=4,
        project=WORK_DIR,
        name=run_name,
        exist_ok=True,
        patience=patience,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/{run_name}/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[YOLO] Saved -> {ckpt_path}")
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════════
# RT-DETR Training
# ══════════════════════════════════════════════════════════════════════════════

def train_rtdetr(yaml_path, ckpt_path):
    from ultralytics import RTDETR
    print(f"\n[RT-DETR] Training rtdetr-l @ {RTDETR_IMGSZ}px for {RTDETR_EPOCHS} epochs ...")
    model = RTDETR("rtdetr-l.pt")
    model.train(
        data=yaml_path,
        epochs=RTDETR_EPOCHS,
        imgsz=RTDETR_IMGSZ,
        batch=RTDETR_BATCH,
        lr0=1e-4,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5,
        weight_decay=1e-4,
        device=0,
        workers=4,
        project=WORK_DIR,
        name="rtdetr_run",
        exist_ok=True,
        patience=20,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/rtdetr_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[RT-DETR] Saved -> {ckpt_path}")
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════════
# Multi-Scale Diff Analyzer (Enhanced CV Detection)
# ══════════════════════════════════════════════════════════════════════════════

class MultiScaleDiffAnalyzer:
    """Multi-scale difference analysis with LAB, Laplacian edge, and SSIM."""

    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"]*0.5 + (1-st["ssim"])*30.0*0.3 + st["lap_diff"]*0.01*0.2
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
        win = max(3, min(7, min(sg.shape) - (1 - min(sg.shape)%2)))
        ss = float(ssim(sg, eg, win_size=win, data_range=255)) if min(sg.shape) >= 7 else 1.0
        sv, ev = float(np.var(sg)), float(np.var(eg))
        tr = ev / (sv + 1e-6)
        sl2 = cv2.Laplacian(sg, cv2.CV_32F)
        el2 = cv2.Laplacian(eg, cv2.CV_32F)
        lp = float(np.abs(sl2 - el2).mean())
        return dict(valid=True, mean_diff=float(md), lum_diff=ld, color_diff=cd,
                    ssim=ss, tex_ratio=tr, lap_diff=lp)

    def multi_scale_diff(self, src, enh, face_xyxy):
        """Compute diff at 3 scales: 1x, 0.5x, 2x."""
        enh = align(src, enh)
        stats_1x = self.region_stats(src, enh, face_xyxy)
        if not stats_1x["valid"]: return stats_1x

        H, W = src.shape[:2]
        # 0.5x scale
        src_half = cv2.resize(src, (W//2, H//2))
        enh_half = cv2.resize(enh, (W//2, H//2))
        face_half = [face_xyxy[0]/2, face_xyxy[1]/2, face_xyxy[2]/2, face_xyxy[3]/2]
        stats_half = self.region_stats(src_half, enh_half, face_half)

        # 2x scale (crop face region and upscale)
        fx1,fy1,fx2,fy2 = (int(v) for v in face_xyxy)
        fx1,fy1 = max(0,fx1), max(0,fy1)
        fx2,fy2 = min(W,fx2), min(H,fy2)
        if fx2-fx1 > 16 and fy2-fy1 > 16:
            src_crop = src[fy1:fy2, fx1:fx2]
            enh_crop = enh[fy1:fy2, fx1:fx2]
            ch, cw = src_crop.shape[:2]
            src_2x = cv2.resize(src_crop, (cw*2, ch*2))
            enh_2x = cv2.resize(enh_crop, (cw*2, ch*2))
            stats_2x = self.region_stats(src_2x, enh_2x, [0, 0, cw*2, ch*2])
        else:
            stats_2x = stats_1x

        # Fuse multi-scale stats
        if stats_half.get("valid") and stats_2x.get("valid"):
            for key in ["mean_diff","lum_diff","color_diff","lap_diff"]:
                stats_1x[key] = 0.5*stats_1x[key] + 0.25*stats_half[key] + 0.25*stats_2x[key]
            stats_1x["ssim"] = 0.5*stats_1x["ssim"] + 0.25*stats_half.get("ssim",1.0) + 0.25*stats_2x.get("ssim",1.0)

        return stats_1x

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=60):
        """Localize anomaly regions using adaptive thresholds (Otsu) + morphology."""
        enh = align(src, enh)
        H, W = src.shape[:2]
        fx1,fy1,fx2,fy2 = (int(v) for v in face_xyxy)
        fx1,fy1 = max(0,fx1), max(0,fy1)
        fx2,fy2 = min(W,fx2), min(H,fy2)
        if fx2-fx1 < 16 or fy2-fy1 < 16: return []

        sf = src[fy1:fy2, fx1:fx2]
        ef = enh[fy1:fy2, fx1:fx2]
        sl = cv2.cvtColor(sf, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(ef, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.abs(sl - el).mean(axis=2)
        ds = cv2.GaussianBlur(diff, (21,21), 0)

        # Adaptive threshold: Otsu on the diff map
        ds_uint8 = np.clip(ds, 0, 255).astype(np.uint8)
        otsu_thr, _ = cv2.threshold(ds_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(otsu_thr) * 0.7, CV_DIFF_THRESH)  # use lower of Otsu*0.7 or fixed

        binary = (ds > thr).astype(np.uint8)

        # Elliptical structuring element (face-shaped)
        fh, fw = sf.shape[:2]
        ksize = max(7, min(21, min(fh,fw)//10))
        if ksize % 2 == 0: ksize += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        num, labels_m, stats, _ = cv2.connectedComponentsWithStats(binary)
        regs = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area: continue
            cx1 = int(stats[i, cv2.CC_STAT_LEFT]) + fx1
            cy1 = int(stats[i, cv2.CC_STAT_TOP]) + fy1
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            md = float(diff[labels_m == i].mean())
            regs.append(dict(bbox_xyxy=[float(cx1),float(cy1),float(cx1+cw),float(cy1+ch)],
                             mean_diff=md, area=area))
        regs.sort(key=lambda r: r["mean_diff"], reverse=True)
        return regs[:top_k]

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
            min(abs(math.log(max(st["tex_ratio"], 1e-3)))/2., 1.),
            min(st["lum_diff"]/50., 1.),
            min(st["lap_diff"]/60., 1.),
            min(st["mean_diff"]/30., 1.),
            float(st["ssim"] < 0.80)
        ], np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Severity Estimator (MLP + Isotonic Calibration)
# ══════════════════════════════════════════════════════════════════════════════

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x): return self.net(x).squeeze(-1)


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
            return float(max(-5., -5.*(f*np.array([0.35,0.30,0.20,0.15,0,0,0,0])).sum()))
        return float(self._predict_np(MultiScaleDiffAnalyzer.features(st).reshape(1,-1))[0])

    def fuse(self, cv_sev, vlm_sev):
        if vlm_sev is None: return cv_sev
        return float(max(-5., min(0., 0.30*cv_sev + 0.70*vlm_sev)))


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
        enh_r = align(src, enh)
        H, W = enh_r.shape[:2]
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


# ══════════════════════════════════════════════════════════════════════════════
# YOLO Detector (Enhanced-Only Input — FIXED)
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetectorEnhanced:
    """YOLO detector that runs on enhanced-only images with diff overlay.
    No canvas offset mapping needed — bboxes are directly in image space."""

    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO-Enh] Loaded {ckpt}")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        enh_r = align(src_bgr, enh_bgr)
        H, W = enh_r.shape[:2]

        # Create enhanced-only input with diff overlay (same as training!)
        inp = compute_diff_overlay(src_bgr, enh_r, alpha=0.20)

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0])
                lb = int(box.cls[0])
                # Bboxes are directly in enhanced image space — NO offset needed!
                x1 = max(0., float(x1)); y1 = max(0., float(y1))
                x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
                if x2-x1 < 4 or y2-y1 < 4: continue
                bxs.append([x1/W, y1/H, x2/W, y2/H])
                scs.append(sc)
                lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(inp)

        if tta:
            # Horizontal flip TTA
            flipped = cv2.flip(inp, 1)
            fb, fs, fl = _run(flipped)
            for b, s, l in zip(fb, fs, fl):
                bxs.append([1-b[2], b[1], 1-b[0], b[3]])
                scs.append(s * 0.95)
                lbs.append(l)

            # Small rotation TTA (+5 degrees)
            center = (W//2, H//2)
            M_pos = cv2.getRotationMatrix2D(center, 5, 1.0)
            rot_pos = cv2.warpAffine(inp, M_pos, (W, H))
            M_neg = cv2.getRotationMatrix2D(center, -5, 1.0)
            rot_neg = cv2.warpAffine(inp, M_neg, (W, H))

            for rot_img, angle in [(rot_pos, 5), (rot_neg, -5)]:
                rb, rs, rl = _run(rot_img)
                # Approximate: rotation is small, just use the boxes as-is with lower weight
                for b, s, l in zip(rb, rs, rl):
                    bxs.append(b)
                    scs.append(s * 0.85)
                    lbs.append(l)

        return bxs, scs, lbs


# ══════════════════════════════════════════════════════════════════════════════
# RT-DETR Detector (Enhanced-Only)
# ══════════════════════════════════════════════════════════════════════════════

class RTDETRDetector:
    def __init__(self, ckpt):
        from ultralytics import RTDETR
        self.model = RTDETR(ckpt)
        print(f"[RT-DETR] Loaded {ckpt}")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        enh_r = align(src_bgr, enh_bgr)
        H, W = enh_r.shape[:2]
        inp = compute_diff_overlay(src_bgr, enh_r, alpha=0.20)

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0])
                lb = int(box.cls[0])
                x1 = max(0., float(x1)); y1 = max(0., float(y1))
                x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
                if x2-x1 < 4 or y2-y1 < 4: continue
                bxs.append([x1/W, y1/H, x2/W, y2/H])
                scs.append(sc)
                lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(inp)
        if tta:
            flipped = cv2.flip(inp, 1)
            fb, fs, fl = _run(flipped)
            for b, s, l in zip(fb, fs, fl):
                bxs.append([1-b[2], b[1], 1-b[0], b[3]])
                scs.append(s * 0.95)
                lbs.append(l)
        return bxs, scs, lbs


# ══════════════════════════════════════════════════════════════════════════════
# VLM Detector (Qwen2-VL with LoRA)
# ══════════════════════════════════════════════════════════════════════════════

USER_P = """\
Two images are provided:
- Image 1 = ORIGINAL (before enhancement)
- Image 2 = ENHANCED (after AI face enhancement)

The face region in Image 2 is approximately at pixel coordinates [{face_bbox}].

Carefully compare both images and detect every facial anomaly introduced by the enhancement process in Image 2.
Focus on the face region. Provide bounding boxes relative to the FULL image coordinates.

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

# VLM training prompt (without face bbox placeholder)
USER_P_TRAIN = """\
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
- Be precise with bounding boxes
- Output valid JSON only, no markdown. Max 5 detections.

If no anomaly: {"has_anomaly": false, "detections": []}
Otherwise:
{
  "has_anomaly": true,
  "detections": [
    {"category_id": <0-4>, "confidence": <0.01-1.00>, "severity": <-5.0 to 0.0>, "bbox": [x_min, y_min, width, height]}
  ]
}"""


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
                base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto")
            self.model = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
        else:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            lora_dir if os.path.isdir(lora_dir) else base_id,
            min_pixels=128*28*28, max_pixels=768*28*28)
        print("[VLM] Ready")

    def detect(self, src_path, enh_path, W, H, face_xyxy=None):
        # Format face bbox for the prompt
        if face_xyxy:
            face_str = f"{int(face_xyxy[0])},{int(face_xyxy[1])},{int(face_xyxy[2])},{int(face_xyxy[3])}"
        else:
            face_str = f"0,0,{W},{H}"
        prompt = USER_P.replace("{face_bbox}", face_str)

        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "ORIGINAL image:"},
            {"type": "image", "image": f"file://{src_path}"},
            {"type": "text", "text": "ENHANCED image:"},
            {"type": "image", "image": f"file://{enh_path}"},
            {"type": "text", "text": prompt}
        ]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if self._pvi:
            imgs, vids = self._pvi(msgs)
            inputs = self.processor(text=[text], images=imgs, videos=vids,
                                     padding=True, return_tensors="pt").to(DEVICE)
        else:
            pils = [Image.open(src_path).convert("RGB"), Image.open(enh_path).convert("RGB")]
            inputs = self.processor(text=[text], images=pils,
                                     padding=True, return_tensors="pt").to(DEVICE)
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
            sevs[(round(x1n,3), round(y1n,3))] = sev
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


# ══════════════════════════════════════════════════════════════════════════════
# VLM Training
# ══════════════════════════════════════════════════════════════════════════════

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
                cat = cn2id(lbl.get("画质问题", "结构失真"))
                sev = max(-5., min(0., float(lbl.get("严重程度打分", "-2") or "-2")))
                reg = lbl.get("region")
                bbox = clamp_xywh(region_to_xywh(reg), W, H) if reg else [0., 0., float(W), float(H)]
                dets.append({"category_id": cat, "confidence": 0.95,
                             "severity": round(sev, 1),
                             "bbox": [round(v, 1) for v in bbox]})
            tgt = json.dumps({"has_anomaly": True, "detections": dets}, ensure_ascii=False)
        rec = dict(src=sp, enh=ep, tgt=tgt, has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a = int(max_n * 0.60)
    n_n = max_n - n_a
    random.seed(42)
    random.shuffle(anom)
    random.shuffle(norm)
    return anom[:n_a] + norm[:n_n]


def load_base(mid):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    return (Qwen2VLForConditionalGeneration.from_pretrained(
                mid, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"),
            AutoProcessor.from_pretrained(mid, min_pixels=128*28*28, max_pixels=512*28*28))


def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    return get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT, bias="none", task_type=TaskType.CAUSAL_LM))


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
            {"type": "text", "text": USER_P_TRAIN}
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
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total*0.05)), total)
    best_vl = float("inf")
    for epoch in range(1, VLM_EPOCHS + 1):
        random.shuffle(train_recs)
        optimizer.zero_grad()
        step = 0
        ep_loss = 0.
        for si in tqdm(range(steps_ep), desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                try:
                    b = _make_inputs(train_recs[(si*GRAD_ACCUM+mi)%len(train_recs)], proc, VLM_MAX_LEN)
                    loss = model(**{k: v.to(DEVICE) for k, v in b.items() if v is not None}).loss / GRAD_ACCUM
                    loss.backward()
                    ep_loss += loss.item()
                except:
                    continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
        model.eval()
        vl_list = []
        for rec in val_recs[:40]:
            try:
                with torch.no_grad():
                    vl_list.append(model(**{k: v.to(DEVICE) for k, v in _make_inputs(rec, proc, VLM_MAX_LEN).items() if v is not None}).loss.item())
            except:
                pass
        model.train()
        if vl_list:
            vl = float(np.mean(vl_list))
            print(f"  [VLM] Ep{epoch} train_loss={ep_loss/max(step,1):.4f} val_loss={vl:.4f}")
            if vl < best_vl:
                best_vl = vl
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                proc.save_pretrained(out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Category Classifier (ResNet-18 on cropped anomaly regions)
# ══════════════════════════════════════════════════════════════════════════════

class CategoryClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CATS):
        super().__init__()
        import torchvision.models as models
        self.backbone = models.resnet18(weights="IMAGENET1K_V1")
        self.backbone.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.backbone(x)


class CategoryDataset(Dataset):
    def __init__(self, crops, labels, size=128):
        self.crops = crops
        self.labels = labels
        self.size = size

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        crop = self.crops[idx]  # BGR numpy
        crop = cv2.resize(crop, (self.size, self.size))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        crop = (crop - mean) / std
        crop = torch.tensor(crop, dtype=torch.float32).permute(2, 0, 1)
        return crop, self.labels[idx]


def build_category_dataset(csv_path, enh_dir, face_det, max_n=3000):
    """Collect cropped anomaly regions with category labels."""
    labels = load_csv(csv_path)
    crops, cats = [], []
    for oid, anns in tqdm(list(labels.items())[:max_n], desc="CatData"):
        if not anns: continue
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not ep: continue
        enh = load_bgr(ep)
        if enh is None: continue
        H, W = enh.shape[:2]
        for ann in deduplicate_annotations(anns):
            lbl = ann.get("label", {})
            cat = cn2id(lbl.get("画质问题", "结构失真"))
            reg = lbl.get("region")
            if reg:
                bxywh = clamp_xywh(region_to_xywh(reg), W, H)
            else:
                face_xy = face_det.best_xyxy(enh) or face_det.heuristic(H, W)
                bxywh = xyxy2xywh(face_xy)
                bxywh = clamp_xywh(bxywh, W, H)
            x, y, w, h = int(bxywh[0]), int(bxywh[1]), int(bxywh[2]), int(bxywh[3])
            if w < 8 or h < 8: continue
            crop = enh[y:y+h, x:x+w]
            if crop.size == 0: continue
            crops.append(crop)
            cats.append(cat)
    return crops, cats


def train_category_classifier(crops, cats, ckpt_path, epochs=30, batch_size=32):
    if len(crops) < 50:
        print("[CatCls] Not enough data, skipping")
        return None

    model = CategoryClassifier().to(DEVICE)
    dataset = CategoryDataset(crops, cats)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), torch.tensor(labels, dtype=torch.long).to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  [CatCls] Ep{epoch+1}/{epochs} loss={total_loss/len(loader):.4f} acc={correct/total:.4f}")

    torch.save(model.state_dict(), ckpt_path)
    print(f"[CatCls] Saved -> {ckpt_path}")
    return model


class CategoryRefiner:
    """Uses trained ResNet-18 to refine category predictions."""
    def __init__(self, ckpt_path):
        self.model = None
        if os.path.exists(ckpt_path):
            self.model = CategoryClassifier().to(DEVICE)
            self.model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            self.model.eval()
            print("[CatRefiner] Ready")

    def predict(self, enh_bgr, bbox_xywh):
        """Predict category from cropped anomaly region."""
        if self.model is None: return None
        x, y, w, h = int(bbox_xywh[0]), int(bbox_xywh[1]), int(bbox_xywh[2]), int(bbox_xywh[3])
        if w < 8 or h < 8: return None
        H_img, W_img = enh_bgr.shape[:2]
        x = max(0, x); y = max(0, y)
        w = min(w, W_img - x); h = min(h, H_img - y)
        crop = enh_bgr[y:y+h, x:x+w]
        if crop.size == 0: return None

        crop = cv2.resize(crop, (128, 128))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        crop = (crop - mean) / std
        inp = torch.tensor(crop, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = self.model(inp)
            probs = F.softmax(logits, dim=1)[0]
            pred = int(probs.argmax())
            conf = float(probs[pred])
        return pred if conf > 0.4 else None


# ══════════════════════════════════════════════════════════════════════════════
# Platt Scaling (Calibration)
# ══════════════════════════════════════════════════════════════════════════════

class PlattCalibrator:
    """Platt scaling for confidence calibration."""
    def __init__(self):
        self.calibrators = {}  # per-detector calibrators
        self.temperature = 1.0

    def fit_detector(self, name, raw_scores, gt_labels):
        """Fit logistic regression for a specific detector."""
        if len(raw_scores) < 20: return
        X = np.array(raw_scores).reshape(-1, 1)
        y = np.array(gt_labels)
        try:
            lr = LogisticRegression(C=1.0)
            lr.fit(X, y)
            self.calibrators[name] = lr
            print(f"[Platt] Fitted calibrator for {name}")
        except:
            pass

    def calibrate(self, name, score):
        """Calibrate a score from a specific detector."""
        if name not in self.calibrators: return score
        try:
            return float(self.calibrators[name].predict_proba([[score]])[0, 1])
        except:
            return score

    def fit_temperature(self, ensemble_scores, gt_labels):
        """Temperature scaling for ensemble scores."""
        if len(ensemble_scores) < 20: return
        best_t, best_nll = 1.0, float("inf")
        for t in np.arange(0.1, 5.0, 0.1):
            calibrated = 1.0 / (1.0 + np.exp(-np.array(ensemble_scores) / t))
            nll = -np.mean(np.array(gt_labels) * np.log(calibrated + 1e-9) +
                           (1 - np.array(gt_labels)) * np.log(1 - calibrated + 1e-9))
            if nll < best_nll:
                best_nll = nll
                best_t = t
        self.temperature = best_t
        print(f"[Platt] Temperature = {self.temperature:.2f}")

    def apply_temperature(self, score):
        return 1.0 / (1.0 + math.exp(-score / self.temperature))


# ══════════════════════════════════════════════════════════════════════════════
# Soft-NMS
# ══════════════════════════════════════════════════════════════════════════════

def soft_nms(boxes_xywh, scores, labels, sigma=0.5, score_thresh=0.01):
    """Soft-NMS: Gaussian penalty instead of hard removal."""
    if not boxes_xywh: return [], [], []
    N = len(boxes_xywh)
    boxes = np.array([xywh2xyxy(b) for b in boxes_xywh], dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)
    labels = list(labels)
    indices = list(range(N))

    for i in range(N):
        # Find max score
        max_idx = i
        for j in range(i+1, N):
            if scores[j] > scores[max_idx]:
                max_idx = j

        # Swap
        boxes[[i, max_idx]] = boxes[[max_idx, i]]
        scores[[i, max_idx]] = scores[[max_idx, i]]
        labels[i], labels[max_idx] = labels[max_idx], labels[i]

        # Apply Gaussian penalty
        for j in range(i+1, N):
            ix1 = max(boxes[i][0], boxes[j][0])
            iy1 = max(boxes[i][1], boxes[j][1])
            ix2 = min(boxes[i][2], boxes[j][2])
            iy2 = min(boxes[i][3], boxes[j][3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            a1 = (boxes[i][2]-boxes[i][0]) * (boxes[i][3]-boxes[i][1])
            a2 = (boxes[j][2]-boxes[j][0]) * (boxes[j][3]-boxes[j][1])
            union = a1 + a2 - inter
            iou_val = inter / (union + 1e-6)
            # Gaussian decay
            scores[j] *= math.exp(-(iou_val**2) / sigma)

    # Filter by score threshold
    keep = scores > score_thresh
    kept_boxes = [xyxy2xywh(boxes[i].tolist()) for i in range(N) if keep[i]]
    kept_scores = scores[keep].tolist()
    kept_labels = [labels[i] for i in range(N) if keep[i]]
    return kept_boxes, kept_scores, kept_labels


# ══════════════════════════════════════════════════════════════════════════════
# WBF Ensemble (5-way)
# ══════════════════════════════════════════════════════════════════════════════

def wbf_fuse_5way(boxes_list, scores_list, labels_list, W, H):
    """5-way WBF fusion: yolo_x, yolo_m, rtdetr, vlm, cv."""
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except:
        return []

    valid = [(b, s, l) for b, s, l in zip(boxes_list, scores_list, labels_list) if b]
    if not valid: return []
    bx, sc, lb = zip(*valid)
    wts = WBF_WEIGHTS[:len(bx)]
    fb, fs, fl = weighted_boxes_fusion(
        list(bx), list(sc), list(lb),
        weights=wts, iou_thr=WBF_IOU_THRESH, skip_box_thr=WBF_SKIP_BOX)

    results = []
    for box, score, label in zip(fb, fs, fl):
        x1, y1, x2, y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        results.append(dict(
            bbox_xywh=clamp_xywh([x1, y1, x2-x1, y2-y1], W, H),
            score=float(score),
            category_id=int(round(label))
        ))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ══════════════════════════════════════════════════════════════════════════════
# F1 Threshold Optimizer
# ══════════════════════════════════════════════════════════════════════════════

def optimize_f1_threshold(scores_and_labels):
    """Find optimal F1 threshold from (score, gt_label) pairs."""
    if not scores_and_labels: return 0.5

    best_f1, best_thr = 0, 0.5
    for thr in np.arange(0.02, 0.95, 0.02):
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


# ══════════════════════════════════════════════════════════════════════════════
# Master Pipeline (Mega Ensemble)
# ══════════════════════════════════════════════════════════════════════════════

class MegaPipeline:
    def __init__(self, yolo_x, yolo_m, rtdetr, vlm, face_det, diff_an, sev_est,
                 cat_refiner, calibrator, anomaly_threshold=0.5, use_tta=True):
        self.yolo_x = yolo_x
        self.yolo_m = yolo_m
        self.rtdetr = rtdetr
        self.vlm = vlm
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est
        self.cat_refiner = cat_refiner
        self.calibrator = calibrator
        self.anomaly_threshold = anomaly_threshold
        self.use_tta = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0, bboxes=[], category_ids=[],
                     scores=[], severities=[])
        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None: return empty
        H, W = enh.shape[:2]
        enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # ── Detector 1: YOLOv8x (main) ──
        try:
            yx_bxs, yx_scs, yx_lbs = self.yolo_x.detect(src, enh_r, tta=self.use_tta)
        except:
            yx_bxs, yx_scs, yx_lbs = [], [], []

        # ── Detector 2: YOLOv8m (diversity) ──
        try:
            ym_bxs, ym_scs, ym_lbs = self.yolo_m.detect(src, enh_r, tta=self.use_tta)
        except:
            ym_bxs, ym_scs, ym_lbs = [], [], []

        # ── Detector 3: RT-DETR ──
        try:
            rd_bxs, rd_scs, rd_lbs = self.rtdetr.detect(src, enh_r, tta=self.use_tta)
        except:
            rd_bxs, rd_scs, rd_lbs = [], [], []

        # ── Detector 4: VLM ──
        try:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = self.vlm.detect(
                src_path, enh_path, W, H, face_xyxy=face_xy)
        except:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = [], [], [], {}, False

        # ── Detector 5: CV Diff (multi-scale) ──
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # ── Anomaly decision (from any detector) ──
        has_anomaly = (vlm_anom or
                       bool(yx_bxs) or bool(ym_bxs) or bool(rd_bxs) or
                       (cv_anom and cv_score > CV_DIFF_THRESH))

        if not has_anomaly: return empty

        # ── 5-way WBF Fusion ──
        fused = wbf_fuse_5way(
            [yx_bxs, ym_bxs, rd_bxs, v_bxs, c_bxs],
            [yx_scs, ym_scs, rd_scs, v_scs, c_scs],
            [yx_lbs, ym_lbs, rd_lbs, v_lbs, c_lbs],
            W, H
        )

        # ── Post-WBF: Soft-NMS ──
        if fused:
            snms_boxes = [d["bbox_xywh"] for d in fused]
            snms_scores = [d["score"] for d in fused]
            snms_labels = [d["category_id"] for d in fused]
            snms_boxes, snms_scores, snms_labels = soft_nms(
                snms_boxes, snms_scores, snms_labels, sigma=0.5, score_thresh=0.01)
            # Rebuild fused
            fused = [dict(bbox_xywh=b, score=s, category_id=int(l))
                     for b, s, l in zip(snms_boxes, snms_scores, snms_labels)]
            fused.sort(key=lambda r: r["score"], reverse=True)
            fused = fused[:MAX_BBOXES]

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                          score=0.35, category_id=self.diff_an.heuristic_cat(st),
                          _sev=self.sev_est.from_cv(st))]

        # ── Apply anomaly threshold ──
        max_score = max(d["score"] for d in fused) if fused else 0.0
        if max_score < self.anomaly_threshold:
            return empty

        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)
            vlm_sev = v_sevs.get((round(bxywh[0]/W, 3), round(bxywh[1]/H, 3)))
            severity = d.get("_sev") or self.sev_est.fuse(cv_sev, vlm_sev)

            # Category refinement
            cat_id = d["category_id"]
            if self.cat_refiner:
                refined = self.cat_refiner.predict(enh_r, bxywh)
                if refined is not None:
                    cat_id = refined

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(cat_id))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ══════════════════════════════════════════════════════════════════════════════
# Validation / Calibration Pass
# ══════════════════════════════════════════════════════════════════════════════

def run_calibration(yolo_x, yolo_m, rtdetr, vlm, face_det, diff_an, sev_est,
                    cat_refiner, max_n=200):
    """Run all detectors on validation set, collect scores for calibration."""
    if not os.path.exists(VAL_CSV):
        print("[Calibration] No validation set, skipping")
        return PlattCalibrator(), 0.5

    calibrator = PlattCalibrator()
    labels = load_csv(VAL_CSV)
    oids = list(labels.keys())[:max_n]

    yx_scores_gt, ym_scores_gt, rd_scores_gt = [], [], []
    ensemble_scores_gt = []

    for oid in tqdm(oids, desc="Calibration"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue

        gt = 1 if labels[oid] else 0
        src = load_bgr(sp)
        enh = load_bgr(ep)
        if src is None or enh is None: continue
        H, W = enh.shape[:2]
        enh_r = align(src, enh)

        # Each detector
        try:
            yx_bxs, yx_scs, _ = yolo_x.detect(src, enh_r, tta=False)
            yx_max = max(yx_scs) if yx_scs else 0.0
        except:
            yx_max = 0.0
        yx_scores_gt.append((yx_max, gt))

        try:
            ym_bxs, ym_scs, _ = yolo_m.detect(src, enh_r, tta=False)
            ym_max = max(ym_scs) if ym_scs else 0.0
        except:
            ym_max = 0.0
        ym_scores_gt.append((ym_max, gt))

        try:
            rd_bxs, rd_scs, _ = rtdetr.detect(src, enh_r, tta=False)
            rd_max = max(rd_scs) if rd_scs else 0.0
        except:
            rd_max = 0.0
        rd_scores_gt.append((rd_max, gt))

        # Ensemble score = weighted average of max scores
        ens_score = (0.30*yx_max + 0.15*ym_max + 0.25*rd_max)
        ensemble_scores_gt.append((ens_score, gt))

    # Fit Platt scalers
    if yx_scores_gt:
        calibrator.fit_detector("yolo_x",
                                 [s for s, _ in yx_scores_gt],
                                 [g for _, g in yx_scores_gt])
    if ym_scores_gt:
        calibrator.fit_detector("yolo_m",
                                 [s for s, _ in ym_scores_gt],
                                 [g for _, g in ym_scores_gt])
    if rd_scores_gt:
        calibrator.fit_detector("rtdetr",
                                 [s for s, _ in rd_scores_gt],
                                 [g for _, g in rd_scores_gt])

    # Temperature scaling for ensemble
    if ensemble_scores_gt:
        calibrator.fit_temperature(
            [s for s, _ in ensemble_scores_gt],
            [g for _, g in ensemble_scores_gt])

    # F1 threshold optimization
    # Use the mega pipeline temporarily with no calibration to get ensemble scores
    all_scores_gt = []
    pipeline_temp = MegaPipeline(
        yolo_x, yolo_m, rtdetr, vlm, face_det, diff_an, sev_est,
        cat_refiner, calibrator, anomaly_threshold=0.0, use_tta=False)

    for oid in tqdm(oids[:min(150, len(oids))], desc="F1-sweep"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt = 1 if labels[oid] else 0
        try:
            pred = pipeline_temp.process(sp, ep, oid)
            score = max(pred["scores"]) if pred["scores"] else 0.0
        except:
            score = 0.0
        all_scores_gt.append((score, gt))

    best_thr = optimize_f1_threshold(all_scores_gt)
    return calibrator, best_thr


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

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
    p = TP/(TP+FP+1e-9)
    r = TP/(TP+FN+1e-9)
    f1 = 2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  EXP009 -- Mega Ensemble: Maximum Performance Kitchen Sink")
    print("  CRITICAL FIX: YOLO on enhanced-only images (no side-by-side)")
    print("  5-way WBF: YOLOv8x + YOLOv8m + RT-DETR + VLM + CV")
    print("  + Soft-NMS + Platt Calibration + TTA + Category Refinement")
    print("="*65 + "\n")

    # ── Phase 0: Core Components ──
    print("[Phase 0] Initializing core components ...")
    face_det = FaceDetector()
    diff_an = MultiScaleDiffAnalyzer()
    sev_est = SeverityEstimator()

    # ── Phase 1: Severity MLP Training ──
    print("\n[Phase 1] Training severity estimator ...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv): feats = np.concatenate([feats, fv]); sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 2: Build YOLO Enhanced-Only Dataset ──
    print("\n[Phase 2] Building enhanced-only YOLO dataset ...")
    yaml_path = None
    if os.path.exists(TRAIN_CSV):
        build_yolo_enhanced_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                                     YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_enhanced_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                         YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        yaml_path = write_yolo_yaml(YOLO_DATA_DIR)

    # ── Phase 3: Train YOLOv8x (main) ──
    print("\n[Phase 3] Training YOLOv8x (main detector) ...")
    if yaml_path:
        train_yolo(yaml_path, YOLOX_CKPT,
                   model_name="yolov8x.pt",
                   epochs=YOLOX_EPOCHS, imgsz=YOLOX_IMGSZ,
                   batch=YOLOX_BATCH, patience=YOLO_PATIENCE,
                   run_name="yolox_run")

    # ── Phase 4: Train YOLOv8m (diversity) ──
    print("\n[Phase 4] Training YOLOv8m (diversity detector) ...")
    if yaml_path:
        train_yolo(yaml_path, YOLOM_CKPT,
                   model_name="yolov8m.pt",
                   epochs=YOLOM_EPOCHS, imgsz=YOLOM_IMGSZ,
                   batch=YOLOM_BATCH, patience=YOLO_PATIENCE,
                   run_name="yolom_run")

    # ── Phase 5: Train RT-DETR ──
    print("\n[Phase 5] Training RT-DETR-l ...")
    if yaml_path:
        train_rtdetr(yaml_path, RTDETR_CKPT)

    # ── Phase 6: Train VLM ──
    print("\n[Phase 6] Training VLM (Qwen2-VL-7B with LoRA) ...")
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

    # ── Phase 7: Train Category Classifier ──
    print("\n[Phase 7] Training category classifier (ResNet-18) ...")
    cat_model = None
    if os.path.exists(TRAIN_CSV):
        crops, cats = build_category_dataset(TRAIN_CSV, TRAIN_ENH_DIR, face_det)
        if os.path.exists(VAL_CSV):
            vc, vl = build_category_dataset(VAL_CSV, VAL_ENH_DIR, face_det, max_n=500)
            crops.extend(vc)
            cats.extend(vl)
        cat_model = train_category_classifier(crops, cats, CAT_CLS_CKPT)
    cat_refiner = CategoryRefiner(CAT_CLS_CKPT)

    # ── Phase 8: Load All Detectors ──
    print("\n[Phase 8] Loading all detectors ...")
    yolox_ckpt = YOLOX_CKPT if os.path.exists(YOLOX_CKPT) else "yolov8x.pt"
    yolom_ckpt = YOLOM_CKPT if os.path.exists(YOLOM_CKPT) else "yolov8m.pt"
    rtdetr_ckpt = RTDETR_CKPT if os.path.exists(RTDETR_CKPT) else "rtdetr-l.pt"

    yolo_x = YOLODetectorEnhanced(yolox_ckpt)
    yolo_m = YOLODetectorEnhanced(yolom_ckpt)
    rtdetr_det = RTDETRDetector(rtdetr_ckpt)
    vlm_det = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)

    # ── Phase 9: Calibration on Validation ──
    print("\n[Phase 9] Running calibration on validation set ...")
    calibrator, best_thr = run_calibration(
        yolo_x, yolo_m, rtdetr_det, vlm_det,
        face_det, diff_an, sev_est, cat_refiner, max_n=200)
    print(f"[Calibration] Final anomaly threshold: {best_thr:.3f}")

    # ── Phase 10: Inference ──
    print("\n[Phase 10] Running mega ensemble inference ...")
    pipeline = MegaPipeline(
        yolo_x, yolo_m, rtdetr_det, vlm_det,
        face_det, diff_an, sev_est, cat_refiner, calibrator,
        anomaly_threshold=best_thr, use_tta=True)

    # Quick validation
    evaluate(pipeline, max_n=80)

    # Test inference
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions = []
    errors = 0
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

    # Save predictions
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    n_bboxes = sum(len(p["bboxes"]) for p in predictions)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP009 Mega Ensemble")
    print(f"  Total: {len(predictions)} | Anomaly: {n_anom} | Bboxes: {n_bboxes} | Errors: {errors}")
    print(f"  Anomaly threshold: {best_thr:.3f}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
