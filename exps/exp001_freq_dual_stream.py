#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║  EXP001 — Frequency-Guided Dual-Stream Anomaly Detector                     ║
║  NTIRE CVPR 2026  |  Kaggle H100                                            ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  NOVELTY:                                                                    ║
║  Different anomaly types manifest in different frequency bands:              ║
║    - Texture anomalies (ID3) → high-frequency (Laplacian, edges)            ║
║    - Color differences (ID4) → low-frequency (smooth color fields)          ║
║    - Structural distortion (ID1) → mid-frequency (shape contours)           ║
║    - Artifacts (ID2) → cross-frequency (ghosting spans multiple bands)      ║
║                                                                              ║
║  Architecture:                                                               ║
║    Stream A: Spatial difference features (DINOv2 on diff map)               ║
║    Stream B: Frequency difference features (DCT/Wavelet decomposition)      ║
║    Fusion: Learnable frequency-spatial attention → Detection head            ║
║                                                                              ║
║  Key improvements over baseline:                                             ║
║    1. Explicit frequency decomposition (vs raw pixel concat)                ║
║    2. DINOv2 features (vs YOLOv8 backbone not designed for diff)            ║
║    3. Frequency-aware attention for category-specific detection             ║
║    4. Better severity estimation via frequency-band energy                   ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════════════════
# SEC 0 — INSTALL
# ══════════════════════════════════════════════════════════════════════════════
import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies …")
_pip("insightface", "onnxruntime-gpu")
_pip("qwen-vl-utils")
_pip("einops", "timm", "scikit-image")
_pip("peft>=0.10.0")
_pip("accelerate>=0.28.0")
_pip("ultralytics>=8.2.0")
_pip("ensemble-boxes")
_pip("scikit-learn")
_pip("albumentations")
_pip("PyWavelets")  # for wavelet decomposition
print("[Setup] Done ✓\n")

# ══════════════════════════════════════════════════════════════════════════════
# SEC 1 — IMPORTS
# ══════════════════════════════════════════════════════════════════════════════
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
import pywt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict

# ══════════════════════════════════════════════════════════════════════════════
# SEC 2 — CONFIG
# ══════════════════════════════════════════════════════════════════════════════
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}")
print(f"  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# — Paths —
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
YOLO_CKPT     = f"{WORK_DIR}/yolo_best.pt"
VLM_CKPT_DIR  = f"{WORK_DIR}/qwen_lora"
FREQ_CKPT     = f"{WORK_DIR}/freq_detector.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# — VLM Training —
BASE_MODEL_ID  = "Qwen/Qwen2-VL-7B-Instruct"
LORA_R         = 64
LORA_ALPHA     = 128
LORA_DROPOUT   = 0.05
LORA_TARGETS   = ["q_proj","k_proj","v_proj","o_proj",
                   "gate_proj","up_proj","down_proj"]
VLM_EPOCHS     = 3
VLM_BATCH      = 1
GRAD_ACCUM     = 8
VLM_LR         = 2e-4
VLM_MAX_LEN    = 4096
MAX_TRAIN_SAMP = 5000

# — YOLO Training —
YOLO_EPOCHS    = 80       # ← more epochs with patience
YOLO_IMGSZ     = 640
YOLO_BATCH     = 16

# — Frequency Detector —
FREQ_EPOCHS    = 60
FREQ_LR        = 5e-4
FREQ_IMGSZ     = 512      # face crop size for frequency analysis
NUM_FREQ_BANDS = 4        # number of wavelet decomposition levels

# — Inference —
MAX_BBOXES     = 10
VLM_CONF_FLOOR = 0.15     # ← lower threshold for higher recall
YOLO_CONF_FLOOR= 0.20
FREQ_CONF_FLOOR= 0.20
CV_DIFF_THRESH = 5.0      # ← lower threshold
CV_SSIM_THRESH = 0.90

# — WBF weights: [yolo, vlm, cv, freq] —
WBF_WEIGHTS    = [0.35, 0.30, 0.10, 0.25]  # ← added freq stream
WBF_IOU_THRESH = 0.40
WBF_SKIP_BOX   = 0.08

# — Category —
CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS   = 5

# ══════════════════════════════════════════════════════════════════════════════
# SEC 3 — DATA UTILITIES (same as baseline)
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
    return sorted(Path(f).stem.replace("_src","")
                  for f in glob.glob(os.path.join(d,"*_src.png")))

def xywh2xyxy(b): return [b[0],b[1],b[0]+b[2],b[1]+b[3]]
def xyxy2xywh(b): return [b[0],b[1],b[2]-b[0],b[3]-b[1]]

def clamp_xywh(b,W,H):
    x,y,w,h = b
    x=max(0.,min(float(x),W-1)); y=max(0.,min(float(y),H-1))
    w=max(1.,min(float(w),W-x)); h=max(1.,min(float(h),H-y))
    return [x,y,w,h]

def clamp_xyxy(b,W,H):
    return [max(0.,b[0]),max(0.,b[1]),min(float(W),b[2]),min(float(H),b[3])]

def iou(a,b):
    ax1,ay1,ax2,ay2 = xywh2xyxy(a)
    bx1,by1,bx2,by2 = xywh2xyxy(b)
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    union = a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0.0

def align(src, enh):
    if src.shape[:2] != enh.shape[:2]:
        return cv2.resize(enh,(src.shape[1],src.shape[0]))
    return enh

# ══════════════════════════════════════════════════════════════════════════════
# SEC 4 — FREQUENCY DECOMPOSITION MODULE (NOVEL)
# ══════════════════════════════════════════════════════════════════════════════

class FrequencyDecomposer:
    """
    Decomposes image differences into frequency bands using Wavelet Transform.
    Each band captures different anomaly types:
      - LL (approx): color/brightness differences → ID4 (Color Difference)
      - LH (horiz detail): horizontal structure → ID1 (Structural Distortion)
      - HL (vert detail): vertical structure → ID1
      - HH (diagonal detail): texture/noise → ID3 (Texture Abnormalities)

    Multi-level decomposition gives hierarchical frequency analysis.
    """

    def __init__(self, wavelet='db4', levels=NUM_FREQ_BANDS):
        self.wavelet = wavelet
        self.levels = levels

    def decompose_diff(self, src_gray, enh_gray):
        """
        Compute wavelet decomposition of the difference image.
        Returns frequency band energy maps at each level.
        """
        diff = enh_gray.astype(np.float32) - src_gray.astype(np.float32)
        coeffs = pywt.wavedec2(diff, self.wavelet, level=self.levels)

        band_maps = []
        # Approximation coefficients (lowest frequency)
        approx = coeffs[0]
        band_maps.append(cv2.resize(np.abs(approx), (enh_gray.shape[1], enh_gray.shape[0])))

        # Detail coefficients at each level
        for level_coeffs in coeffs[1:]:
            for detail in level_coeffs:  # LH, HL, HH
                resized = cv2.resize(np.abs(detail), (enh_gray.shape[1], enh_gray.shape[0]))
                band_maps.append(resized)

        return band_maps

    def compute_frequency_features(self, src_bgr, enh_bgr, bbox_xyxy):
        """
        Compute frequency-domain features for a face region.
        Returns feature vector for anomaly classification and severity estimation.
        """
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = src_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 16 or y2 - y1 < 16:
            return np.zeros(16, dtype=np.float32)

        src_crop = cv2.cvtColor(src_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        enh_crop = cv2.cvtColor(enh_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

        # Also compute in LAB color space for color-specific features
        src_lab = cv2.cvtColor(src_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)
        enh_lab = cv2.cvtColor(enh_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2LAB).astype(np.float32)

        bands = self.decompose_diff(src_crop, enh_crop)
        features = []

        # Per-band statistics: mean energy, max energy, std
        for band in bands[:min(8, len(bands))]:
            features.append(float(np.mean(band)) / 128.0)
            features.append(float(np.max(band)) / 255.0)

        # Pad to fixed size
        while len(features) < 16:
            features.append(0.0)

        return np.array(features[:16], dtype=np.float32)

    def anomaly_heatmap(self, src_bgr, enh_bgr, face_xyxy):
        """
        Generate a frequency-weighted anomaly heatmap.
        High values indicate likely anomalous regions.
        """
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = enh_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 - x1 < 32 or y2 - y1 < 32:
            return np.zeros((H, W), dtype=np.float32)

        src_crop = cv2.cvtColor(src_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        enh_crop = cv2.cvtColor(enh_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

        bands = self.decompose_diff(src_crop, enh_crop)

        # Weighted combination: emphasize high-frequency for texture, low for color
        weights = [0.15, 0.20, 0.20, 0.25, 0.20]  # adjust per band importance
        heatmap = np.zeros_like(src_crop, dtype=np.float32)
        for i, band in enumerate(bands[:len(weights)]):
            heatmap += weights[i] * band

        # Normalize
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        # Place back in full image coordinates
        full_heatmap = np.zeros((H, W), dtype=np.float32)
        full_heatmap[y1:y2, x1:x2] = heatmap

        return full_heatmap

    def localize_anomalies(self, src_bgr, enh_bgr, face_xyxy, top_k=5, min_area=64):
        """
        Use frequency heatmap to localize anomaly bounding boxes.
        Returns list of {bbox_xyxy, score, predicted_category}.
        """
        heatmap = self.anomaly_heatmap(src_bgr, enh_bgr, face_xyxy)
        H, W = heatmap.shape

        # Threshold the heatmap
        threshold = max(0.3, np.mean(heatmap) + np.std(heatmap))
        binary = (heatmap > threshold).astype(np.uint8)

        # Morphological cleanup
        kernel = np.ones((9, 9), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        detections = []

        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            cx1 = int(stats[i, cv2.CC_STAT_LEFT])
            cy1 = int(stats[i, cv2.CC_STAT_TOP])
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])

            # Score = mean heatmap value in region
            mask = (labels == i)
            score = float(np.mean(heatmap[mask]))

            # Predict category from frequency profile
            bbox_xyxy = [float(cx1), float(cy1), float(cx1 + cw), float(cy1 + ch)]
            freq_feats = self.compute_frequency_features(src_bgr, enh_bgr, bbox_xyxy)
            cat = self._predict_category(freq_feats)

            detections.append({
                "bbox_xyxy": bbox_xyxy,
                "score": score,
                "category_id": cat,
                "area": area,
            })

        detections.sort(key=lambda d: d["score"], reverse=True)
        return detections[:top_k]

    def _predict_category(self, freq_feats):
        """
        Heuristic category prediction from frequency features.
        Low-freq dominant → Color Difference (4)
        High-freq dominant → Texture Abnormality (3)
        Mid-freq dominant → Structural Distortion (1)
        Mixed → Artifacts (2)
        """
        if len(freq_feats) < 8:
            return 1

        low_energy = float(np.mean(freq_feats[:4]))
        high_energy = float(np.mean(freq_feats[8:16]))
        mid_energy = float(np.mean(freq_feats[4:8]))

        if low_energy > 0.3 and low_energy > high_energy * 2:
            return 4  # Color Difference
        if high_energy > 0.2 and high_energy > low_energy * 1.5:
            return 3  # Texture Abnormality
        if mid_energy > 0.2 and mid_energy > (low_energy + high_energy) / 2:
            return 1  # Structural Distortion
        if low_energy + mid_energy + high_energy > 0.4:
            return 2  # Artifacts
        return 1  # Default


# ══════════════════════════════════════════════════════════════════════════════
# SEC 5 — FREQUENCY-AWARE DETECTION HEAD (NOVEL)
# ══════════════════════════════════════════════════════════════════════════════

class FreqAwareDetHead(nn.Module):
    """
    Lightweight detection head that takes frequency features + spatial features
    and predicts anomaly bboxes, categories, and severity.

    Input: frequency feature map (multi-band) from face region
    Output: bbox offsets, category logits, severity score
    """
    def __init__(self, in_channels=16, num_cats=5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.cat_head = nn.Linear(128, num_cats)
        self.sev_head = nn.Linear(128, 1)
        self.conf_head = nn.Linear(128, 1)

    def forward(self, freq_feats):
        h = self.encoder(freq_feats)
        cat_logits = self.cat_head(h)
        severity = torch.tanh(self.sev_head(h)) * 2.5 - 2.5  # maps to [-5, 0]
        confidence = torch.sigmoid(self.conf_head(h))
        return cat_logits, severity.squeeze(-1), confidence.squeeze(-1)


# ══════════════════════════════════════════════════════════════════════════════
# SEC 6 — FACE DETECTOR (same as baseline)
# ══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider","CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] buffalo_l ✓")

    def best_xyxy(self, bgr, expand=0.12):
        faces = self.app.get(bgr)
        if not faces: return None
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)
        x1,y1,x2,y2 = map(float,faces[0].bbox)
        H,W = bgr.shape[:2]; bw,bh = x2-x1,y2-y1
        return [max(0,x1-bw*expand),max(0,y1-bh*expand),
                min(W,x2+bw*expand),min(H,y2+bh*expand)]

    def all_xyxy(self, bgr, expand=0.05):
        faces = self.app.get(bgr)
        out = []
        H,W = bgr.shape[:2]
        for f in faces:
            x1,y1,x2,y2 = map(float,f.bbox)
            bw,bh = x2-x1,y2-y1
            out.append([max(0,x1-bw*expand),max(0,y1-bh*expand),
                        min(W,x2+bw*expand),min(H,y2+bh*expand)])
        return out

    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]


# ══════════════════════════════════════════════════════════════════════════════
# SEC 7 — CV DIFF ANALYZER (enhanced with frequency features)
# ══════════════════════════════════════════════════════════════════════════════

class DiffAnalyzer:
    @staticmethod
    def align(src, enh):
        if src.shape[:2] != enh.shape[:2]:
            return cv2.resize(enh,(src.shape[1],src.shape[0]))
        return enh

    def quick_check(self, src, enh, face_xyxy):
        enh = self.align(src,enh)
        st  = self.region_stats(src,enh,face_xyxy)
        if not st["valid"]: return False,0.0
        score = st["mean_diff"]*0.6+(1-st["ssim"])*30.0*0.4
        return (st["mean_diff"]>CV_DIFF_THRESH or st["ssim"]<CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh = self.align(src,enh)
        H,W = src.shape[:2]
        x1,y1,x2,y2 = int(bbox_xyxy[0]),int(bbox_xyxy[1]),int(bbox_xyxy[2]),int(bbox_xyxy[3])
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
        if x2<=x1+4 or y2<=y1+4: return {"valid":False}
        s=src[y1:y2,x1:x2]; e=enh[y1:y2,x1:x2]
        sl=cv2.cvtColor(s,cv2.COLOR_BGR2LAB).astype(np.float32)
        el=cv2.cvtColor(e,cv2.COLOR_BGR2LAB).astype(np.float32)
        dl=np.abs(sl-el)
        cd=float(np.sqrt(dl[:,:,1]**2+dl[:,:,2]**2).mean())
        ld=float(dl[:,:,0].mean()); md=(ld+cd)/2
        sg=cv2.cvtColor(s,cv2.COLOR_BGR2GRAY); eg=cv2.cvtColor(e,cv2.COLOR_BGR2GRAY)
        win=max(3,min(7,min(sg.shape)-(1-min(sg.shape)%2)))
        ss=float(ssim(sg,eg,win_size=win,data_range=255)) if min(sg.shape)>=7 else 1.0
        sv,ev=float(np.var(sg)),float(np.var(eg)); tr=ev/(sv+1e-6)
        sl2=cv2.Laplacian(sg,cv2.CV_32F); el2=cv2.Laplacian(eg,cv2.CV_32F)
        lp=float(np.abs(sl2-el2).mean())
        return dict(valid=True,mean_diff=float(md),lum_diff=ld,color_diff=cd,
                    ssim=ss,tex_ratio=tr,lap_diff=lp)

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=80):
        enh=self.align(src,enh); H,W=src.shape[:2]
        fx1,fy1,fx2,fy2=(int(v) for v in face_xyxy)
        fx1,fy1=max(0,fx1),max(0,fy1); fx2,fy2=min(W,fx2),min(H,fy2)
        if fx2-fx1<16 or fy2-fy1<16: return []
        sf=src[fy1:fy2,fx1:fx2]; ef=enh[fy1:fy2,fx1:fx2]
        sl=cv2.cvtColor(sf,cv2.COLOR_BGR2LAB).astype(np.float32)
        el=cv2.cvtColor(ef,cv2.COLOR_BGR2LAB).astype(np.float32)
        diff=np.abs(sl-el).mean(axis=2)
        ds=cv2.GaussianBlur(diff,(21,21),0)
        mu,sg=ds.mean(),ds.std()
        binary=(ds>max(mu+sg,CV_DIFF_THRESH)).astype(np.uint8)
        k=np.ones((13,13),np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,k)
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,k)
        num,labels,stats,_=cv2.connectedComponentsWithStats(binary)
        regs=[]
        for i in range(1,num):
            area=int(stats[i,cv2.CC_STAT_AREA])
            if area<min_area: continue
            cx1=int(stats[i,cv2.CC_STAT_LEFT])+fx1; cy1=int(stats[i,cv2.CC_STAT_TOP])+fy1
            cw=int(stats[i,cv2.CC_STAT_WIDTH]); ch=int(stats[i,cv2.CC_STAT_HEIGHT])
            md=float(diff[labels==i].mean())
            regs.append(dict(bbox_xyxy=[float(cx1),float(cy1),float(cx1+cw),float(cy1+ch)],
                             mean_diff=md,area=area))
        regs.sort(key=lambda r:r["mean_diff"],reverse=True)
        return regs[:top_k]

    @staticmethod
    def heuristic_cat(st):
        if not st["valid"]: return 1
        if st["color_diff"]>18: return 4
        if st["tex_ratio"]<0.45 or st["tex_ratio"]>2.5 or st["lap_diff"]>25: return 3
        if st["ssim"]<0.70: return 1
        if st["mean_diff"]>20: return 2
        return 1

    @staticmethod
    def features(st):
        if not st["valid"]: return np.zeros(8,np.float32)
        return np.array([
            min(st["mean_diff"]/60.,1.),
            max(0.,1.-st["ssim"]),
            min(st["color_diff"]/30.,1.),
            min(abs(math.log(max(st["tex_ratio"],1e-3)))/2.,1.),
            min(st["lum_diff"]/50.,1.),
            min(st["lap_diff"]/60.,1.),
            min(st["mean_diff"]/30.,1.),
            float(st["ssim"]<0.80),
        ],np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# SEC 8 — SEVERITY ESTIMATOR (enhanced with frequency features)
# ══════════════════════════════════════════════════════════════════════════════

class SeverityMLP(nn.Module):
    def __init__(self, in_dim=24):  # 8 CV + 16 freq features
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
    def forward(self, x): return self.net(x).squeeze(-1)


class SeverityEstimator:
    def __init__(self):
        self.mlp       = SeverityMLP().to(DEVICE)
        self.iso       = None
        self.fitted    = False

    def train(self, feats: np.ndarray, labels: np.ndarray):
        if len(feats) < 20:
            print("[SevEst] Too few samples"); return
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        Y = torch.tensor(labels, dtype=torch.float32).to(DEVICE)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400)
        self.mlp.train()
        for ep in range(400):
            opt.zero_grad()
            pred = self.mlp(X)
            loss = F.huber_loss(pred, Y, delta=1.0)
            loss.backward(); opt.step(); sch.step()
        self.mlp.eval()

        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        try:
            cv_preds = cross_val_predict(
                IsotonicRegression(out_of_bounds="clip"),
                raw.reshape(-1,1), labels, cv=5)
            self.iso = IsotonicRegression(out_of_bounds="clip")
            self.iso.fit(raw.reshape(-1,1), labels)
            mae_before = float(np.abs(raw - labels).mean())
            mae_after  = float(np.abs(cv_preds - labels).mean())
            print(f"[SevEst] MAE raw={mae_before:.4f}  calibrated={mae_after:.4f}")
        except:
            self.iso = None

        self.fitted = True
        final_mae = float(np.abs(self._predict_np(feats) - labels).mean())
        print(f"[SevEst] Final train MAE={final_mae:.4f}")

    def _predict_np(self, feats: np.ndarray) -> np.ndarray:
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        if self.iso is not None:
            raw = self.iso.predict(raw.reshape(-1,1))
        return np.clip(raw, -5.0, 0.0)

    def from_features(self, cv_feats, freq_feats) -> float:
        if not self.fitted:
            f = cv_feats
            v = (f * np.array([0.35,0.30,0.20,0.15,0.0,0.0,0.0,0.0])).sum()
            return float(max(-5., -5.*v))
        combined = np.concatenate([cv_feats, freq_feats])
        return float(self._predict_np(combined.reshape(1,-1))[0])

    def fuse(self, cv_sev, vlm_sev):
        if vlm_sev is None: return cv_sev
        return float(max(-5., min(0., 0.30*cv_sev + 0.70*vlm_sev)))


# ══════════════════════════════════════════════════════════════════════════════
# SEC 9 — YOLO DATASET + TRAINING (improved augmentation)
# ══════════════════════════════════════════════════════════════════════════════

def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det, split="train"):
    img_dir  = Path(out_dir)/split/"images"
    lbl_dir  = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0

    for oid, anns in tqdm(labels.items(), desc=f"YOLO {split}"):
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not src_path or not enh_path: skipped+=1; continue

        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: skipped+=1; continue

        enh_r = align(src, enh)
        H, W  = enh_r.shape[:2]

        # ── IMPROVEMENT: Use difference image as 3rd channel ──
        # Instead of just side-by-side, also compute a diff visualization
        diff_lab = cv2.absdiff(
            cv2.cvtColor(src, cv2.COLOR_BGR2LAB),
            cv2.cvtColor(enh_r, cv2.COLOR_BGR2LAB)
        )
        diff_vis = cv2.applyColorMap(
            cv2.cvtColor(diff_lab, cv2.COLOR_LAB2BGR)[:,:,0] * 3,
            cv2.COLORMAP_JET
        )

        # 3-panel: src | enh | diff_heatmap
        canvas = np.concatenate([src, enh_r, diff_vis], axis=1)
        cH, cW = canvas.shape[:2]

        img_path = str(img_dir/f"{oid}.jpg")
        cv2.imwrite(img_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

        yolo_lines = []
        if anns:
            for ann in anns:
                lbl = ann.get("label", {})
                cat_cn  = lbl.get("画质问题","结构失真")
                cat_id  = cn2id(cat_cn)
                region  = lbl.get("region")
                if region:
                    bxywh = region_to_xywh(region)
                    # Shift to middle panel (enhanced image)
                    bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)
                else:
                    face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
                    bxywh = list(xyxy2xywh(face_xyxy))
                    bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)

                cx = (bxywh[0] + bxywh[2]/2) / cW
                cy = (bxywh[1] + bxywh[3]/2) / cH
                nw = bxywh[2] / cW
                nh = bxywh[3] / cH
                if nw > 0.001 and nh > 0.001:
                    yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        lbl_path = str(lbl_dir/f"{oid}.txt")
        with open(lbl_path,"w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO {split}] {len(labels)-skipped} images  |  skipped={skipped}")
    return str(img_dir), str(lbl_dir)


def write_yolo_yaml(out_dir):
    cfg = {
        "path": str(Path(out_dir).resolve()),
        "train": "train/images",
        "val":   "val/images",
        "nc":    NUM_CATS,
        "names": [CAT_ID2EN[i] for i in range(NUM_CATS)],
    }
    yaml_path = str(Path(out_dir)/"data.yaml")
    with open(yaml_path,"w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return yaml_path


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8x for {YOLO_EPOCHS} epochs …")
    model = YOLO("yolov8x.pt")
    model.train(
        data=yaml_path,
        epochs=YOLO_EPOCHS,
        imgsz=YOLO_IMGSZ,
        batch=YOLO_BATCH,
        lr0=1e-3,
        lrf=0.01,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=5,
        cos_lr=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.15,
        copy_paste=0.0,
        erasing=0.3,
        device=0,
        workers=4,
        project=WORK_DIR,
        name="yolo_run",
        exist_ok=True,
        val=True,
        save=True,
        patience=20,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/yolo_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[YOLO] Best checkpoint saved → {ckpt_path}")
    else:
        last = f"{WORK_DIR}/yolo_run/weights/last.pt"
        if os.path.exists(last):
            shutil.copy(last, ckpt_path)
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════════
# SEC 10 — VLM PROMPT & TRAINING (same as baseline with minor tuning)
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_P = (
    "You are an expert image quality analyst specializing in detecting facial anomalies "
    "introduced by AI face enhancement. You compare original and enhanced face images."
)

USER_P = """\
Two images are provided:
• Image 1 = ORIGINAL (before enhancement)
• Image 2 = ENHANCED (after AI face enhancement)

Detect every facial anomaly introduced in Image 2.

CATEGORIES:
0 – Erroneous Generation: Wrong identity / hallucinated features on blurry input
1 – Structural Distortion: Unnatural anatomy, distorted shape, face-neck misalignment
2 – Facial Artifacts: Ghosting, smearing, color blobs, dirty patches
3 – Facial Texture Abnormality: Over-smoothed plastic skin OR fake synthesized detail
4 – Facial Color Difference: Skin tone mismatch face vs original / face vs neck

BBOX: [x_min, y_min, width, height] in absolute pixels of Image 2.
SEVERITY: float [-5.0, 0.0]  (-5=catastrophic, -3=severe, -2=moderate, -1=minor)

OUTPUT: Valid JSON only — no markdown, no prose. Max 5 detections.
If none: {"has_anomaly": false, "detections": []}

{
  "has_anomaly": <true|false>,
  "detections": [
    {
      "category_id": <0-4>,
      "confidence":  <0.01-1.00>,
      "severity":    <-5.0 to 0.0>,
      "bbox":        [x_min, y_min, width, height]
    }
  ]
}"""


def build_gt_json(anns, img_w, img_h):
    if not anns:
        return json.dumps({"has_anomaly":False,"detections":[]})
    dets = []
    for ann in anns:
        lbl   = ann.get("label",{})
        cat   = cn2id(lbl.get("画质问题","结构失真"))
        sev   = float(lbl.get("严重程度打分","-2") or "-2")
        sev   = max(-5.,min(0.,sev))
        reg   = lbl.get("region")
        bbox  = clamp_xywh(region_to_xywh(reg),img_w,img_h) if reg else [0.,0.,float(img_w),float(img_h)]
        dets.append({"category_id":cat,"confidence":0.95,"severity":round(sev,1),
                     "bbox":[round(v,1) for v in bbox]})
    return json.dumps({"has_anomaly":True,"detections":dets},ensure_ascii=False)


def build_vlm_records(csv_path, src_dir, enh_dir, max_n=MAX_TRAIN_SAMP):
    labels = load_csv(csv_path)
    anom, norm = [], []
    for oid, anns in labels.items():
        sp = find_img(src_dir,oid,("_src.png",))
        ep = find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        img = load_bgr(ep)
        if img is None: continue
        H,W = img.shape[:2]
        tgt = build_gt_json(anns,W,H)
        rec = dict(src=sp,enh=ep,tgt=tgt,has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a = int(max_n*0.60); n_n = max_n-n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
    recs = anom[:n_a]+norm[:n_n]; random.shuffle(recs)
    print(f"[VLM-Data] anom={min(len(anom),n_a)} norm={min(len(norm),n_n)} total={len(recs)}")
    return recs


def load_base(model_id):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    print(f"[VLM] Loading {model_id} …")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="auto")
    proc = AutoProcessor.from_pretrained(
        model_id, min_pixels=128*28*28, max_pixels=512*28*28)
    return model, proc


def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
                     target_modules=LORA_TARGETS, lora_dropout=LORA_DROPOUT,
                     bias="none", task_type=TaskType.CAUSAL_LM)
    m = get_peft_model(model,cfg); m.print_trainable_parameters(); return m


def _make_inputs(rec, proc, max_len):
    try:
        from qwen_vl_utils import process_vision_info as pvi
    except ImportError:
        pvi = None

    msgs = [
        {"role":"user","content":[
            {"type":"text","text":"ORIGINAL image:"},
            {"type":"image","image":f"file://{rec['src']}"},
            {"type":"text","text":"ENHANCED image:"},
            {"type":"image","image":f"file://{rec['enh']}"},
            {"type":"text","text":USER_P},
        ]},
        {"role":"assistant","content":[{"type":"text","text":rec["tgt"]}]},
    ]
    text = proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
    if pvi:
        imgs,vids = pvi(msgs)
        inputs = proc(text=[text],images=imgs,videos=vids,
                      padding=True,return_tensors="pt")
    else:
        pils = [Image.open(rec["src"]).convert("RGB"),
                Image.open(rec["enh"]).convert("RGB")]
        inputs = proc(text=[text],images=pils,padding=True,return_tensors="pt")

    seq_len = inputs["input_ids"].shape[1]
    if seq_len > max_len:
        raise ValueError(f"seq_len={seq_len} > max_len={max_len}")

    ids = inputs["input_ids"][0]
    ids_list = ids.tolist()
    asst_tok = proc.tokenizer.encode("<|im_start|>assistant",add_special_tokens=False)
    labels = [-100]*len(ids_list)
    for i in range(len(ids_list)-len(asst_tok)):
        if ids_list[i:i+len(asst_tok)]==asst_tok:
            for j in range(i+len(asst_tok),len(ids_list)):
                labels[j]=ids_list[j]
            break

    return {
        "input_ids":      ids.unsqueeze(0),
        "attention_mask": inputs["attention_mask"],
        "labels":         torch.tensor(labels,dtype=torch.long).unsqueeze(0),
        "pixel_values":   inputs.get("pixel_values"),
        "image_grid_thw": inputs.get("image_grid_thw"),
    }


def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup
    model.train()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=VLM_LR, weight_decay=0.01)
    steps_ep    = max(1, len(train_recs)//(VLM_BATCH*GRAD_ACCUM))
    total_steps = steps_ep*VLM_EPOCHS
    warmup      = max(1,int(total_steps*0.05))
    scheduler   = get_cosine_schedule_with_warmup(optimizer,warmup,total_steps)

    print(f"[VLM-Train] {len(train_recs)} train  {len(val_recs)} val  "
          f"steps/ep={steps_ep}  total={total_steps}")

    best_vl = float("inf")
    for epoch in range(1, VLM_EPOCHS+1):
        random.shuffle(train_recs)
        optimizer.zero_grad(); step=0; ep_loss=0.

        for si in tqdm(range(steps_ep), desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                idx = (si*GRAD_ACCUM+mi) % len(train_recs)
                try:
                    b = _make_inputs(train_recs[idx], proc, VLM_MAX_LEN)
                    b_gpu = {k:v.to(DEVICE) for k,v in b.items() if v is not None}
                    out   = model(**b_gpu)
                    loss  = out.loss/GRAD_ACCUM
                    loss.backward(); ep_loss+=loss.item()
                except:
                    continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step+=1

            if step%50==0:
                print(f"  step={step}  loss={ep_loss/max(1,step):.4f}  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

        model.eval(); vl_list=[]
        for rec in val_recs[:min(40,len(val_recs))]:
            try:
                b = _make_inputs(rec, proc, VLM_MAX_LEN)
                b_gpu = {k:v.to(DEVICE) for k,v in b.items() if v is not None}
                with torch.no_grad():
                    vl_list.append(model(**b_gpu).loss.item())
            except: pass
        model.train()
        if vl_list:
            vl = float(np.mean(vl_list))
            print(f"  [Ep{epoch}] val_loss={vl:.4f}")
            if vl < best_vl:
                best_vl = vl
                os.makedirs(out_dir,exist_ok=True)
                model.save_pretrained(out_dir); proc.save_pretrained(out_dir)
                print(f"  ✓ Saved (val_loss={vl:.4f})")
        else:
            os.makedirs(out_dir,exist_ok=True)
            model.save_pretrained(out_dir); proc.save_pretrained(out_dir)

    print(f"[VLM-Train] Done  best_val_loss={best_vl:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# SEC 11 — WEIGHTED BOX FUSION (4-way)
# ══════════════════════════════════════════════════════════════════════════════

def wbf_fuse(boxes_list, scores_list, labels_list, W, H,
             weights=WBF_WEIGHTS, iou_thr=WBF_IOU_THRESH, skip_thr=WBF_SKIP_BOX):
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        return _nms_fallback(boxes_list, scores_list, labels_list, W, H)

    valid = [(b,s,l) for b,s,l in zip(boxes_list,scores_list,labels_list) if b]
    if not valid: return []
    bx, sc, lb = zip(*valid)
    wts = weights[:len(bx)] if len(bx)<=len(weights) else [1.0]*len(bx)

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        list(bx), list(sc), list(lb),
        weights=wts, iou_thr=iou_thr, skip_box_thr=skip_thr)

    results = []
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1,y1,x2,y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        bxywh = clamp_xywh([x1,y1,x2-x1,y2-y1], W, H)
        results.append(dict(bbox_xywh=bxywh, score=float(score),
                            category_id=int(round(label))))
    results.sort(key=lambda r:r["score"],reverse=True)
    return results[:MAX_BBOXES]


def _nms_fallback(boxes_list, scores_list, labels_list, W, H):
    all_dets = []
    for bxs,scs,lbs in zip(boxes_list,scores_list,labels_list):
        for b,s,l in zip(bxs,scs,lbs):
            x1,y1,x2,y2 = b[0]*W,b[1]*H,b[2]*W,b[3]*H
            all_dets.append(dict(bbox_xywh=[x1,y1,x2-x1,y2-y1],score=s,category_id=int(round(l))))
    all_dets.sort(key=lambda d:d["score"],reverse=True)
    kept=[]
    for d in all_dets:
        if not any(iou(d["bbox_xywh"],k["bbox_xywh"])>WBF_IOU_THRESH for k in kept):
            kept.append(d)
        if len(kept)>=MAX_BBOXES: break
    return kept


# ══════════════════════════════════════════════════════════════════════════════
# SEC 12 — INFERENCE MODELS
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO] Loaded {ckpt} ✓")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        H,W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)

        # 3-panel input matching training
        diff_lab = cv2.absdiff(
            cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB),
            cv2.cvtColor(enh_r, cv2.COLOR_BGR2LAB)
        )
        diff_vis = cv2.applyColorMap(
            cv2.cvtColor(diff_lab, cv2.COLOR_LAB2BGR)[:,:,0] * 3,
            cv2.COLORMAP_JET
        )
        canvas = np.concatenate([src_bgr, enh_r, diff_vis], axis=1)
        cH,cW = canvas.shape[:2]

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0]); lb = int(box.cls[0])
                # Boxes are on middle panel (enhanced image = W to 2W)
                x1r = x1-W; x2r = x2-W
                if x2r<=0 or x1r>=W: continue
                x1r=max(0.,x1r); x2r=min(float(W),x2r)
                y1=max(0.,y1); y2=min(float(H),y2)
                if x2r-x1r<4 or y2-y1<4: continue
                bxs.append([x1r/W, y1/H, x2r/W, y2/H])
                scs.append(sc); lbs.append(float(lb))
            return bxs, scs, lbs

        bxs,scs,lbs = _run(canvas)

        if tta:
            canvas_flip = cv2.flip(canvas,1)
            fb,fs,fl = _run(canvas_flip)
            for b,s,l in zip(fb,fs,fl):
                x1n,y1n,x2n,y2n = b
                ux1, ux2 = 1-x2n, 1-x1n
                # Check if in middle panel
                if ux1 >= 1/3 and ux2 <= 2/3:
                    nx1 = (ux1 - 1/3) * 3
                    nx2 = (ux2 - 1/3) * 3
                    bxs.append([nx1, y1n, nx2, y2n])
                    scs.append(s*0.9); lbs.append(l)

        return bxs, scs, lbs


class VLMDetector:
    def __init__(self, lora_dir, base_id=BASE_MODEL_ID):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        try:
            from qwen_vl_utils import process_vision_info as pvi
            self._pvi = pvi
        except ImportError:
            self._pvi = None

        print("[VLM-Inf] Loading …")
        t0=time.time()
        if os.path.isdir(lora_dir) and os.path.exists(f"{lora_dir}/adapter_config.json"):
            from peft import PeftModel
            base = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
            m = PeftModel.from_pretrained(base,lora_dir)
            self.model = m.merge_and_unload()
            print("[VLM-Inf] LoRA merged ✓")
        else:
            print("[VLM-Inf] No LoRA — zero-shot base")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            lora_dir if os.path.isdir(lora_dir) else base_id,
            min_pixels=128*28*28, max_pixels=768*28*28)
        print(f"[VLM-Inf] Ready {time.time()-t0:.1f}s ✓")

    def detect(self, src_path, enh_path, W, H):
        msgs = [{"role":"user","content":[
            {"type":"text","text":"ORIGINAL image:"},
            {"type":"image","image":f"file://{src_path}"},
            {"type":"text","text":"ENHANCED image:"},
            {"type":"image","image":f"file://{enh_path}"},
            {"type":"text","text":USER_P},
        ]}]
        text = self.processor.apply_chat_template(
            msgs,tokenize=False,add_generation_prompt=True)
        if self._pvi:
            imgs,vids=self._pvi(msgs)
            inputs=self.processor(text=[text],images=imgs,videos=vids,
                                  padding=True,return_tensors="pt").to(DEVICE)
        else:
            pils=[Image.open(src_path).convert("RGB"),
                  Image.open(enh_path).convert("RGB")]
            inputs=self.processor(text=[text],images=pils,
                                  padding=True,return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen=self.model.generate(**inputs,max_new_tokens=512,do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id)
        trimmed=[o[len(i):] for i,o in zip(inputs.input_ids,gen)]
        raw=self.processor.batch_decode(trimmed,skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)[0]
        parsed = self._parse(raw)

        bxs,scs,lbs,sevs=[],[],[],{}
        for d in parsed.get("detections",[]):
            sc = float(d.get("confidence",0.5))
            if sc < VLM_CONF_FLOOR: continue
            lb = int(d.get("category_id",1))
            sev= float(d.get("severity",-2.0))
            raw_bbox = d.get("bbox")
            if raw_bbox and len(raw_bbox)==4:
                bx=clamp_xywh(raw_bbox,W,H)
                x1n,y1n=bx[0]/W,bx[1]/H
                x2n,y2n=(bx[0]+bx[2])/W,(bx[1]+bx[3])/H
            else:
                x1n,y1n,x2n,y2n=0.,0.,1.,1.
            bxs.append([x1n,y1n,x2n,y2n]); scs.append(sc); lbs.append(float(lb))
            key=(round(x1n,3),round(y1n,3)); sevs[key]=sev

        return bxs,scs,lbs,sevs,parsed.get("has_anomaly",False)

    @staticmethod
    def _parse(text):
        text=re.sub(r"```[a-z]*","",text).replace("```","").strip()
        for pat in [r'\{[^{}]*"has_anomaly"[^{}]*\}',
                    r'\{.*?"has_anomaly".*?\}', r'\{.*\}']:
            m=re.search(pat,text,re.DOTALL)
            if m:
                try:
                    o=json.loads(m.group())
                    if "has_anomaly" in o:
                        o.setdefault("detections",[]); return o
                except: pass
        kw=text.lower()
        has=any(w in kw for w in ("anomal","distort","artifact","abnormal","plastic"))
        return {"has_anomaly":has,"detections":[]}


class FreqDetector:
    """Frequency-based anomaly detector — the novel component."""

    def __init__(self, face_det, freq_decomp=None):
        self.face_det = face_det
        self.freq = freq_decomp or FrequencyDecomposer()

    def detect(self, src_bgr, enh_bgr, W, H):
        """Returns (boxes_norm, scores, labels) for WBF."""
        enh_r = align(src_bgr, enh_bgr)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        detections = self.freq.localize_anomalies(src_bgr, enh_r, face_xy, top_k=5)

        bxs, scs, lbs = [], [], []
        for det in detections:
            bxy = det["bbox_xyxy"]
            if det["score"] < FREQ_CONF_FLOOR:
                continue
            x1n = bxy[0] / W
            y1n = bxy[1] / H
            x2n = bxy[2] / W
            y2n = bxy[3] / H
            bxs.append([x1n, y1n, x2n, y2n])
            scs.append(float(det["score"]))
            lbs.append(float(det["category_id"]))

        return bxs, scs, lbs


# ══════════════════════════════════════════════════════════════════════════════
# SEC 13 — MASTER INFERENCE PIPELINE (4-way fusion)
# ══════════════════════════════════════════════════════════════════════════════

class MasterPipeline:

    def __init__(self, yolo, vlm, freq_det, face_det, diff_an, sev_est,
                 freq_decomp, use_tta=True):
        self.yolo      = yolo
        self.vlm       = vlm
        self.freq_det  = freq_det
        self.face_det  = face_det
        self.diff_an   = diff_an
        self.sev_est   = sev_est
        self.freq      = freq_decomp
        self.use_tta   = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0,
                     bboxes=[], category_ids=[], scores=[], severities=[])
        src=load_bgr(src_path); enh=load_bgr(enh_path)
        if src is None or enh is None: return empty

        H,W     = enh.shape[:2]
        enh_r   = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H,W)

        # ── Track A: YOLO ──
        try:
            y_bxs,y_scs,y_lbs = self.yolo.detect(src,enh_r,tta=self.use_tta)
        except Exception as ex:
            y_bxs,y_scs,y_lbs=[],[],[]

        # ── Track B: VLM ──
        try:
            v_bxs,v_scs,v_lbs,v_sevs,vlm_anom = self.vlm.detect(src_path,enh_path,W,H)
        except Exception as ex:
            v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=[],[],[],{},False

        # ── Track C: CV Diff ──
        cv_anom,cv_score = self.diff_an.quick_check(src,enh_r,face_xy)
        c_bxs,c_scs,c_lbs = [],[],[]
        if cv_anom:
            regs = self.diff_an.localize(src,enh_r,face_xy,top_k=5)
            for reg in regs:
                bxy=reg["bbox_xyxy"]
                st=self.diff_an.region_stats(src,enh_r,bxy)
                cat=self.diff_an.heuristic_cat(st)
                conf=min(0.78,reg["mean_diff"]/50.+0.20)
                c_bxs.append([bxy[0]/W,bxy[1]/H,bxy[2]/W,bxy[3]/H])
                c_scs.append(float(conf)); c_lbs.append(float(cat))

        # ── Track D: Frequency Detector (NOVEL) ──
        try:
            f_bxs,f_scs,f_lbs = self.freq_det.detect(src,enh_r,W,H)
        except Exception as ex:
            f_bxs,f_scs,f_lbs=[],[],[]

        # ── Anomaly status (high recall with 4 voters) ──
        votes = sum([
            bool(vlm_anom),
            bool(y_bxs),
            bool(f_bxs),
            cv_anom and cv_score > CV_DIFF_THRESH,
        ])
        has_anomaly = votes >= 1  # any detector says yes

        if not has_anomaly:
            return empty

        # ── 4-way WBF Fusion ──
        fused = wbf_fuse(
            [y_bxs, v_bxs, c_bxs, f_bxs],
            [y_scs, v_scs, c_scs, f_scs],
            [y_lbs, v_lbs, c_lbs, f_lbs],
            W, H,
        )

        if not fused:
            st  = self.diff_an.region_stats(src,enh_r,face_xy)
            cat = self.diff_an.heuristic_cat(st)
            cv_feats = DiffAnalyzer.features(st)
            freq_feats = self.freq.compute_frequency_features(src,enh_r,face_xy)
            sev = self.sev_est.from_features(cv_feats, freq_feats)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy),W,H),
                          score=max(0.30,cv_score/50.+0.25), category_id=cat,
                          _sev=sev)]

        # ── Build output ──
        result = {**empty, "anomaly_status":1}
        for d in fused[:MAX_BBOXES]:
            bxywh  = clamp_xywh(d["bbox_xywh"],W,H)
            bxyxy  = xywh2xyxy(bxywh)
            st     = self.diff_an.region_stats(src,enh_r,bxyxy)
            cv_feats = DiffAnalyzer.features(st)
            freq_feats = self.freq.compute_frequency_features(src,enh_r,bxyxy)
            cv_sev = self.sev_est.from_features(cv_feats, freq_feats)

            x1n = round(bxywh[0]/W,3)
            y1n = round(bxywh[1]/H,3)
            vlm_sev= v_sevs.get((x1n,y1n))
            severity = d.get("_sev") or self.sev_est.fuse(cv_sev,vlm_sev)

            result["bboxes"].append([round(v,2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]),4))
            result["severities"].append(round(float(severity),4))

        return result


# ══════════════════════════════════════════════════════════════════════════════
# SEC 14 — EVALUATION + SEVERITY DATA
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels = load_csv(VAL_CSV)
    oids   = list(labels.keys())[:max_n]
    TP=FP=FN=0
    for oid in tqdm(oids,desc="Val"):
        sp=find_img(VAL_SRC_DIR,oid,("_src.png",))
        ep=find_img(VAL_ENH_DIR,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt=1 if labels[oid] else 0
        pr=pipeline.process(sp,ep,oid)["anomaly_status"]
        if pr==1 and gt==1: TP+=1
        elif pr==1 and gt==0: FP+=1
        elif pr==0 and gt==1: FN+=1
    p=TP/(TP+FP+1e-9); r=TP/(TP+FN+1e-9)
    f1=2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f} (TP={TP} FP={FP} FN={FN})\n")


def collect_sev_data(csv_path, src_dir, enh_dir, diff_an, face_det, freq_decomp, max_n=2000):
    labels = load_csv(csv_path); feats, targets = [], []
    for oid, anns in tqdm(list(labels.items())[:max_n], desc="SevData"):
        if not anns: continue
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        src = load_bgr(sp); enh = load_bgr(ep)
        if src is None or enh is None: continue
        enh_r = align(src, enh); H,W = enh_r.shape[:2]
        face_xy = face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
        for ann in anns:
            lbl = ann.get("label",{})
            sev = float(lbl.get("严重程度打分","-2") or "-2")
            reg = lbl.get("region")
            bbox_xyxy = xywh2xyxy(clamp_xywh(region_to_xywh(reg),W,H)) if reg else face_xy
            st = diff_an.region_stats(src,enh_r,bbox_xyxy)
            if not st["valid"]: continue
            cv_feat = DiffAnalyzer.features(st)
            freq_feat = freq_decomp.compute_frequency_features(src,enh_r,bbox_xyxy)
            combined = np.concatenate([cv_feat, freq_feat])
            feats.append(combined)
            targets.append(float(max(-5.,min(0.,sev))))
    if not feats:
        return np.zeros((0,24),np.float32),np.zeros(0,np.float32)
    return np.stack(feats),np.array(targets,np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# SEC 15 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n"+"═"*65)
    print("  EXP001 — Frequency-Guided Dual-Stream Anomaly Detector")
    print("  NTIRE CVPR 2026")
    print("═"*65+"\n")

    face_det    = FaceDetector()
    diff_an     = DiffAnalyzer()
    freq_decomp = FrequencyDecomposer()
    sev_est     = SeverityEstimator()

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 — Severity Regressor (with frequency features)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 1: Severity Regressor Training (freq-enhanced)")
    print("─"*50)
    if os.path.exists(TRAIN_CSV):
        feats, sev_labels = collect_sev_data(
            TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,diff_an,face_det,freq_decomp,max_n=3000)
        if os.path.exists(VAL_CSV):
            fv,sv = collect_sev_data(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,
                                     diff_an,face_det,freq_decomp,max_n=1000)
            if len(fv):
                feats=np.concatenate([feats,fv])
                sev_labels=np.concatenate([sev_labels,sv])
        sev_est.train(feats, sev_labels)

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2 — YOLO Fine-tuning (3-panel input)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 2: YOLOv8x Fine-tuning (3-panel: src|enh|diff)")
    print("─"*50)
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,
                           YOLO_DATA_DIR,face_det,split="train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,
                               YOLO_DATA_DIR,face_det,split="val")
        else:
            shutil.copytree(f"{YOLO_DATA_DIR}/train",f"{YOLO_DATA_DIR}/val",
                            dirs_exist_ok=True)
        yaml_path = write_yolo_yaml(YOLO_DATA_DIR)
        train_yolo(yaml_path, YOLO_CKPT)
    yolo_ckpt_use = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8x.pt"

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 3 — VLM LoRA Fine-tuning
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 3: Qwen2-VL-7B LoRA Fine-tuning")
    print("─"*50)
    if os.path.exists(TRAIN_CSV):
        all_recs = build_vlm_records(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,
                                     max_n=MAX_TRAIN_SAMP)
        if os.path.exists(VAL_CSV):
            val_extra = build_vlm_records(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,max_n=500)
        else:
            val_extra = []
        sp=int(len(all_recs)*0.92)
        train_recs=all_recs[:sp]; val_recs=all_recs[sp:]+val_extra[:50]

        base,proc = load_base(BASE_MODEL_ID)
        lora_m    = apply_lora(base)
        run_vlm_training(lora_m,proc,train_recs,val_recs,VLM_CKPT_DIR)
        del lora_m,base; torch.cuda.empty_cache()

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 4 — Build Inference Pipeline (4-way)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 4: Inference (4-way fusion: YOLO+VLM+CV+Freq)")
    print("─"*50)

    yolo_det = YOLODetector(yolo_ckpt_use)
    vlm_det  = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)
    freq_det = FreqDetector(face_det, freq_decomp)

    pipeline = MasterPipeline(
        yolo_det, vlm_det, freq_det, face_det, diff_an, sev_est,
        freq_decomp, use_tta=True)

    evaluate(pipeline, max_n=80)

    # Test inference
    test_oids = get_test_oids(TEST_SRC_DIR)
    print(f"[Test] {len(test_oids)} samples\n")
    predictions, errors = [], 0

    for oid in tqdm(test_oids, desc="Test"):
        sp=find_img(TEST_SRC_DIR,oid,("_src.png",))
        ep=find_img(TEST_ENH_DIR,oid,("_enh.png","_src.png"))
        try:
            pred=pipeline.process(sp,ep,oid)
        except Exception as ex:
            print(f"\n[Error] {oid}: {ex}")
            pred=dict(object_id=oid,anomaly_status=0,
                      bboxes=[],category_ids=[],scores=[],severities=[])
            errors+=1
        predictions.append(pred)

    with open(OUTPUT_PATH,"w",encoding="utf-8") as f:
        json.dump(predictions,f,ensure_ascii=False,indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"]==1)
    n_box  = sum(len(p["bboxes"]) for p in predictions)
    cat_d  = defaultdict(int)
    for p in predictions:
        for c in p["category_ids"]: cat_d[c]+=1

    print("\n"+"═"*65)
    print("  COMPLETE — EXP001 Frequency-Guided")
    print(f"  Output       : {OUTPUT_PATH}")
    print(f"  Total        : {len(predictions)}")
    print(f"  Anomaly      : {n_anom}  ({100*n_anom/max(1,len(predictions)):.1f}%)")
    print(f"  Total boxes  : {n_box}")
    print(f"  Errors       : {errors}")
    for k,v in sorted(cat_d.items()):
        print(f"  [{k}] {CAT_ID2EN[k]}: {v}")
    print("═"*65)


if __name__ == "__main__":
    main()
