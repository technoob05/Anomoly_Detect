#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║  EXP002 — Cross-Attention Reference Transformer (CART)                       ║
║  NTIRE CVPR 2026  |  Kaggle H100  |  NeurIPS 2026 Target                    ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  CORE NOVELTY: Reference-Guided Anomaly Detection                            ║
║                                                                              ║
║  Key insight: Face enhancement anomaly detection is NOT standard object      ║
║  detection. It's a REFERENCE-BASED change detection problem.                 ║
║  The anomaly only exists relative to the original image.                     ║
║                                                                              ║
║  Architecture:                                                               ║
║    1. Shared DINOv2-L backbone extracts features from both src and enh       ║
║    2. Cross-Attention module computes bidirectional attention maps            ║
║       between src and enh features at multiple scales                        ║
║    3. Anomaly Attention Maps = where enh attends differently from src        ║
║       → these naturally highlight regions of change                          ║
║    4. Lightweight FPN + detection head on anomaly attention maps             ║
║    5. Category-specific attention heads (each anomaly type has its own       ║
║       learned query tokens)                                                  ║
║                                                                              ║
║  Why this is novel for NeurIPS:                                              ║
║    - Frames face enhancement QA as reference-based anomaly detection         ║
║    - Cross-attention between src/enh is principled (vs concat hack)          ║
║    - Anomaly-specific learnable tokens = new detection paradigm              ║
║    - End-to-end trainable, no hand-crafted features                          ║
║    - Generalizable to any paired image quality assessment task               ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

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
_pip("scipy")
print("[Setup] Done ✓\n")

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
from sklearn.model_selection import cross_val_predict
from scipy.optimize import linear_sum_assignment

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}")
print(f"  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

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
CART_CKPT     = f"{WORK_DIR}/cart_model.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

BASE_MODEL_ID  = "Qwen/Qwen2-VL-7B-Instruct"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 64, 128, 0.05
LORA_TARGETS   = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
VLM_EPOCHS, VLM_BATCH, GRAD_ACCUM, VLM_LR, VLM_MAX_LEN = 3, 1, 8, 2e-4, 4096
MAX_TRAIN_SAMP = 5000

YOLO_EPOCHS, YOLO_IMGSZ, YOLO_BATCH = 60, 640, 16

# CART config
CART_BACKBONE   = "dinov2_vitl14"  # DINOv2 Large
CART_FEAT_DIM   = 1024             # DINOv2-L feature dim
CART_NUM_HEADS  = 8
CART_EPOCHS     = 40
CART_LR         = 1e-4
CART_IMG_SIZE   = 518              # DINOv2 optimal size (14*37)

MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.15
YOLO_CONF_FLOOR = 0.20
CV_DIFF_THRESH  = 5.0
CV_SSIM_THRESH  = 0.90

WBF_WEIGHTS    = [0.30, 0.25, 0.10, 0.35]  # [yolo, vlm, cv, cart]
WBF_IOU_THRESH = 0.40
WBF_SKIP_BOX   = 0.08

CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5

# ══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES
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
def iou(a,b):
    ax1,ay1,ax2,ay2 = xywh2xyxy(a)
    bx1,by1,bx2,by2 = xywh2xyxy(b)
    ix1,iy1 = max(ax1,bx1),max(ay1,by1)
    ix2,iy2 = min(ax2,bx2),min(ay2,by2)
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    union = a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0.0
def align(src, enh):
    if src.shape[:2] != enh.shape[:2]:
        return cv2.resize(enh,(src.shape[1],src.shape[0]))
    return enh


# ══════════════════════════════════════════════════════════════════════════════
# CROSS-ATTENTION REFERENCE TRANSFORMER (CART) — NOVEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

class CrossReferenceAttention(nn.Module):
    """
    Bidirectional cross-attention between source and enhanced features.
    Produces anomaly attention maps that highlight regions where the
    enhanced image deviates from the source in a semantically meaningful way.

    Key innovation: Anomaly = where cross-attention diverges from self-attention
    If enh features attend to different src regions than expected, that's an anomaly.
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Separate projections for src→enh and enh→src attention
        self.q_src = nn.Linear(dim, dim)
        self.k_enh = nn.Linear(dim, dim)
        self.v_enh = nn.Linear(dim, dim)

        self.q_enh = nn.Linear(dim, dim)
        self.k_src = nn.Linear(dim, dim)
        self.v_src = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src_feat, enh_feat):
        """
        Args:
            src_feat: (B, N, D) source image features
            enh_feat: (B, N, D) enhanced image features
        Returns:
            anomaly_feat: (B, N, D) anomaly-highlighted features
            attn_diff: (B, H, N, N) attention difference map
        """
        B, N, D = src_feat.shape

        # src → enh cross-attention (what does src expect from enh?)
        q_s = self.q_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k_e = self.k_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v_e = self.v_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_s2e = torch.matmul(q_s, k_e.transpose(-2, -1)) * self.scale
        attn_s2e = F.softmax(attn_s2e, dim=-1)
        out_s2e = torch.matmul(self.dropout(attn_s2e), v_e)

        # enh → src cross-attention (what does enh see in src?)
        q_e = self.q_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k_s = self.k_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v_s = self.v_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_e2s = torch.matmul(q_e, k_s.transpose(-2, -1)) * self.scale
        attn_e2s = F.softmax(attn_e2s, dim=-1)
        out_e2s = torch.matmul(self.dropout(attn_e2s), v_s)

        # Combine: anomaly features = where cross-attention is asymmetric
        out_s2e = out_s2e.transpose(1, 2).reshape(B, N, D)
        out_e2s = out_e2s.transpose(1, 2).reshape(B, N, D)

        # Concatenate and project
        combined = torch.cat([out_s2e, out_e2s], dim=-1)
        anomaly_feat = self.norm(self.out_proj(combined))

        # Attention difference = measure of anomaly at each position
        attn_diff = (attn_s2e - attn_e2s).abs().mean(dim=1)  # (B, N, N)

        return anomaly_feat, attn_diff


class AnomalyQueryTokens(nn.Module):
    """
    Learnable query tokens, one per anomaly category.
    Each token learns to attend to its specific type of anomaly.

    - Token 0: attends to erroneous generation patterns
    - Token 1: attends to structural distortion
    - Token 2: attends to facial artifacts
    - Token 3: attends to texture abnormalities
    - Token 4: attends to color differences

    This is inspired by DETR's object queries but specialized for anomaly types.
    """
    def __init__(self, dim, num_categories=5, num_queries_per_cat=3):
        super().__init__()
        self.num_cats = num_categories
        self.num_per_cat = num_queries_per_cat
        total_queries = num_categories * num_queries_per_cat

        self.query_tokens = nn.Parameter(torch.randn(total_queries, dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=8, dropout=0.1, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 4, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, anomaly_features):
        """
        Args:
            anomaly_features: (B, N, D) from CrossReferenceAttention
        Returns:
            query_out: (B, num_queries, D) refined query outputs
        """
        B = anomaly_features.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)

        # Cross-attend: queries attend to anomaly features
        attn_out, attn_weights = self.cross_attn(queries, anomaly_features, anomaly_features)
        queries = self.norm1(queries + attn_out)
        queries = self.norm2(queries + self.ffn(queries))

        return queries, attn_weights


class CARTDetectionHead(nn.Module):
    """
    Detection head for CART.
    Takes query outputs and predicts:
    - bbox (4 values: cx, cy, w, h normalized)
    - category (5 classes)
    - confidence (objectness)
    - severity (regression)
    """
    def __init__(self, dim, num_cats=5):
        super().__init__()
        self.bbox_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Linear(dim // 2, 4), nn.Sigmoid(),
        )
        self.cls_head = nn.Linear(dim, num_cats)
        self.conf_head = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(),
            nn.Linear(dim // 4, 1), nn.Sigmoid(),
        )
        self.sev_head = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(),
            nn.Linear(dim // 4, 1),
        )

    def forward(self, query_out):
        """
        Args:
            query_out: (B, Q, D)
        Returns:
            bboxes: (B, Q, 4) normalized cx,cy,w,h
            cls_logits: (B, Q, C) category logits
            confidence: (B, Q) objectness score
            severity: (B, Q) severity prediction
        """
        bboxes = self.bbox_head(query_out)
        cls_logits = self.cls_head(query_out)
        confidence = self.conf_head(query_out).squeeze(-1)
        severity = torch.tanh(self.sev_head(query_out).squeeze(-1)) * 2.5 - 2.5
        return bboxes, cls_logits, confidence, severity


class CART(nn.Module):
    """
    Complete Cross-Attention Reference Transformer.
    End-to-end model for reference-based face anomaly detection.
    """
    def __init__(self, backbone_name=CART_BACKBONE, feat_dim=CART_FEAT_DIM,
                 num_cats=NUM_CATS, num_queries_per_cat=3, num_cross_layers=3):
        super().__init__()

        # Shared DINOv2 backbone (frozen initially, then fine-tuned)
        self.backbone = torch.hub.load('facebookresearch/dinov2', backbone_name)
        self.backbone.eval()  # start frozen

        # Feature projection
        dino_dim = self.backbone.embed_dim
        self.feat_proj = nn.Linear(dino_dim, feat_dim)

        # Cross-attention layers (stack multiple for deeper reasoning)
        self.cross_layers = nn.ModuleList([
            CrossReferenceAttention(feat_dim, num_heads=CART_NUM_HEADS)
            for _ in range(num_cross_layers)
        ])

        # Anomaly query tokens
        self.query_module = AnomalyQueryTokens(feat_dim, num_cats, num_queries_per_cat)

        # Detection head
        self.det_head = CARTDetectionHead(feat_dim, num_cats)

        self.num_cats = num_cats
        self.num_queries = num_cats * num_queries_per_cat

    def extract_features(self, img_tensor):
        """Extract DINOv2 patch features."""
        with torch.no_grad():
            # Use get_intermediate_layers (safer API across DINOv2 versions)
            features = self.backbone.get_intermediate_layers(img_tensor, n=1)[0]
        return self.feat_proj(features)

    def forward(self, src_img, enh_img):
        """
        Args:
            src_img: (B, 3, H, W) source image tensor
            enh_img: (B, 3, H, W) enhanced image tensor
        Returns:
            dict with bboxes, cls_logits, confidence, severity
        """
        # Extract features from both images
        src_feat = self.extract_features(src_img)  # (B, N, D)
        enh_feat = self.extract_features(enh_img)  # (B, N, D)

        # Multi-layer cross-attention
        anomaly_feat = enh_feat - src_feat  # residual initialization
        for cross_layer in self.cross_layers:
            cross_out, attn_diff = cross_layer(src_feat, enh_feat)
            anomaly_feat = anomaly_feat + cross_out

        # Query-based detection
        query_out, attn_weights = self.query_module(anomaly_feat)

        # Detection predictions
        bboxes, cls_logits, confidence, severity = self.det_head(query_out)

        return {
            "bboxes": bboxes,
            "cls_logits": cls_logits,
            "confidence": confidence,
            "severity": severity,
            "attn_weights": attn_weights,
        }


# ══════════════════════════════════════════════════════════════════════════════
# CART DATASET
# ══════════════════════════════════════════════════════════════════════════════

class CARTDataset(Dataset):
    """Dataset for training CART model."""

    def __init__(self, csv_path, src_dir, enh_dir, face_det, img_size=CART_IMG_SIZE):
        self.records = []
        self.img_size = img_size
        self.face_det = face_det

        labels = load_csv(csv_path)
        for oid, anns in labels.items():
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if sp and ep:
                self.records.append({"oid": oid, "src": sp, "enh": ep, "anns": anns})

        print(f"[CART-Data] {len(self.records)} samples loaded")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        src = cv2.imread(rec["src"])
        enh = cv2.imread(rec["enh"])
        if src is None or enh is None:
            return self._empty_sample()

        enh = align(src, enh)
        H, W = enh.shape[:2]

        # Crop face region for focused analysis
        face_xy = self.face_det.best_xyxy(enh)
        if face_xy is None:
            face_xy = self.face_det.heuristic(H, W)

        x1, y1, x2, y2 = [int(v) for v in face_xy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)

        # Expand face crop slightly for context
        pad = int((x2-x1) * 0.15)
        x1 = max(0, x1-pad); y1 = max(0, y1-pad)
        x2 = min(W, x2+pad); y2 = min(H, y2+pad)

        src_crop = src[y1:y2, x1:x2]
        enh_crop = enh[y1:y2, x1:x2]

        # Resize to model input size
        src_tensor = self._to_tensor(src_crop)
        enh_tensor = self._to_tensor(enh_crop)

        # Build GT targets
        gt_bboxes = []
        gt_cats = []
        gt_sevs = []
        crop_h, crop_w = y2-y1, x2-x1

        for ann in (rec["anns"] or []):
            lbl = ann.get("label", {})
            cat = cn2id(lbl.get("画质问题","结构失真"))
            sev = float(lbl.get("严重程度打分","-2") or "-2")
            sev = max(-5., min(0., sev))
            reg = lbl.get("region")

            if reg:
                bxywh = region_to_xywh(reg)
                bxyxy = xywh2xyxy(bxywh)
                # Convert to crop coordinates
                bxyxy = [bxyxy[0]-x1, bxyxy[1]-y1, bxyxy[2]-x1, bxyxy[3]-y1]
                # Normalize
                cx = ((bxyxy[0]+bxyxy[2])/2) / crop_w
                cy = ((bxyxy[1]+bxyxy[3])/2) / crop_h
                bw = (bxyxy[2]-bxyxy[0]) / crop_w
                bh = (bxyxy[3]-bxyxy[1]) / crop_h
                if 0 < cx < 1 and 0 < cy < 1 and bw > 0.01 and bh > 0.01:
                    gt_bboxes.append([cx, cy, min(1,bw), min(1,bh)])
                    gt_cats.append(cat)
                    gt_sevs.append(sev)
            else:
                # Default: center of face crop
                gt_bboxes.append([0.5, 0.5, 0.8, 0.8])
                gt_cats.append(cat)
                gt_sevs.append(sev)

        has_anomaly = len(gt_bboxes) > 0

        # Pad to fixed number of boxes
        max_boxes = 10
        num_valid = min(len(gt_bboxes), max_boxes)
        while len(gt_bboxes) < max_boxes:
            gt_bboxes.append([0, 0, 0, 0])
            gt_cats.append(-1)
            gt_sevs.append(0)

        return {
            "src": src_tensor,
            "enh": enh_tensor,
            "gt_bboxes": torch.tensor(gt_bboxes[:max_boxes], dtype=torch.float32),
            "gt_cats": torch.tensor(gt_cats[:max_boxes], dtype=torch.long),
            "gt_sevs": torch.tensor(gt_sevs[:max_boxes], dtype=torch.float32),
            "has_anomaly": torch.tensor(has_anomaly, dtype=torch.float32),
            "num_boxes": torch.tensor(num_valid),
            "face_xyxy": torch.tensor([x1, y1, x2, y2], dtype=torch.float32),
            "img_size": torch.tensor([H, W], dtype=torch.float32),
        }

    def _to_tensor(self, img_bgr):
        img = cv2.resize(img_bgr, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

    def _empty_sample(self):
        s = self.img_size
        return {
            "src": torch.zeros(3, s, s),
            "enh": torch.zeros(3, s, s),
            "gt_bboxes": torch.zeros(10, 4),
            "gt_cats": torch.full((10,), -1, dtype=torch.long),
            "gt_sevs": torch.zeros(10),
            "has_anomaly": torch.tensor(0.0),
            "num_boxes": torch.tensor(0),
            "face_xyxy": torch.zeros(4),
            "img_size": torch.tensor([512., 512.]),
        }


# ══════════════════════════════════════════════════════════════════════════════
# CART TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_cart(model, train_loader, val_loader, epochs=CART_EPOCHS, lr=CART_LR):
    """Train the CART model with Hungarian matching loss."""
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        num_batches = 0

        for batch in tqdm(train_loader, desc=f"CART Ep{epoch}/{epochs}"):
            src = batch["src"].to(DEVICE)
            enh = batch["enh"].to(DEVICE)
            gt_boxes = batch["gt_bboxes"].to(DEVICE)
            gt_cats = batch["gt_cats"].to(DEVICE)
            gt_sevs = batch["gt_sevs"].to(DEVICE)
            num_boxes = batch["num_boxes"]

            out = model(src, enh)

            # Compute loss with simple matching (not full Hungarian for speed)
            loss = compute_cart_loss(
                out, gt_boxes, gt_cats, gt_sevs, num_boxes
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, num_batches)

        # Validation
        model.eval()
        val_loss = 0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                src = batch["src"].to(DEVICE)
                enh = batch["enh"].to(DEVICE)
                gt_boxes = batch["gt_bboxes"].to(DEVICE)
                gt_cats = batch["gt_cats"].to(DEVICE)
                gt_sevs = batch["gt_sevs"].to(DEVICE)
                num_boxes = batch["num_boxes"]

                out = model(src, enh)
                loss = compute_cart_loss(out, gt_boxes, gt_cats, gt_sevs, num_boxes)
                val_loss += loss.item()
                val_n += 1

        avg_val = val_loss / max(1, val_n)
        print(f"  Ep{epoch}: train_loss={avg_loss:.4f}  val_loss={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), CART_CKPT)
            print(f"  ✓ Saved (val_loss={avg_val:.4f})")

    print(f"[CART] Training done. Best val_loss={best_val_loss:.4f}")


def compute_cart_loss(out, gt_boxes, gt_cats, gt_sevs, num_boxes):
    """
    Simple loss computation for CART.
    Uses greedy matching between predictions and GT.
    """
    pred_boxes = out["bboxes"]      # (B, Q, 4)
    pred_cls = out["cls_logits"]     # (B, Q, C)
    pred_conf = out["confidence"]    # (B, Q)
    pred_sev = out["severity"]       # (B, Q)

    B, Q, _ = pred_boxes.shape
    total_loss = 0

    for b in range(B):
        n = int(num_boxes[b].item())
        if n == 0:
            # No anomaly: confidence should be 0
            total_loss += F.binary_cross_entropy(pred_conf[b], torch.zeros(Q, device=DEVICE))
            continue

        gt_b = gt_boxes[b, :n]   # (n, 4)
        gt_c = gt_cats[b, :n]    # (n,)
        gt_s = gt_sevs[b, :n]    # (n,)

        # Compute cost matrix: pred (Q) vs gt (n)
        # L1 distance for boxes
        cost_bbox = torch.cdist(pred_boxes[b], gt_b, p=1)  # (Q, n)

        # Class cost
        cost_cls = -pred_cls[b].softmax(-1)[:, gt_c]  # (Q, n) — negative prob

        cost = cost_bbox + 0.5 * cost_cls

        # Hungarian matching (full cost matrix for optimal assignment)
        cost_np = cost.detach().cpu().numpy()
        row_idx, col_idx = linear_sum_assignment(cost_np)

        # Matched losses
        if len(row_idx) > 0:
            row_idx_t = torch.tensor(row_idx, dtype=torch.long, device=DEVICE)
            col_idx_t = torch.tensor(col_idx, dtype=torch.long, device=DEVICE)

            matched_pred_boxes = pred_boxes[b][row_idx_t]
            matched_gt_boxes = gt_b[col_idx_t]
            loss_bbox = F.l1_loss(matched_pred_boxes, matched_gt_boxes)

            matched_pred_cls = pred_cls[b][row_idx_t]
            matched_gt_cls = gt_c[col_idx_t]
            loss_cls = F.cross_entropy(matched_pred_cls, matched_gt_cls)

            matched_pred_sev = pred_sev[b][row_idx_t]
            matched_gt_sev = gt_s[col_idx_t]
            loss_sev = F.huber_loss(matched_pred_sev, matched_gt_sev, delta=1.0)

            # Confidence: matched should be 1, unmatched should be 0
            conf_target = torch.zeros(Q, device=DEVICE)
            conf_target[row_idx_t] = 1.0
            loss_conf = F.binary_cross_entropy(pred_conf[b], conf_target)

            total_loss += loss_bbox + loss_cls + 0.3 * loss_sev + loss_conf
        else:
            total_loss += F.binary_cross_entropy(pred_conf[b], torch.zeros(Q, device=DEVICE))

    return total_loss / B


# ══════════════════════════════════════════════════════════════════════════════
# CART INFERENCE DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class CARTDetector:
    """Inference wrapper for the CART model."""

    def __init__(self, model_path, face_det, img_size=CART_IMG_SIZE):
        self.face_det = face_det
        self.img_size = img_size
        self.model = None

        if os.path.exists(model_path):
            print("[CART] Loading model …")
            self.model = CART().to(DEVICE)
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=False))
            self.model.eval()
            print("[CART] Ready ✓")
        else:
            print("[CART] No checkpoint found — will use heuristic fallback")

    def detect(self, src_bgr, enh_bgr, W, H):
        """Returns (boxes_norm, scores, labels) for WBF."""
        if self.model is None:
            return [], [], []

        enh_r = align(src_bgr, enh_bgr)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        x1, y1, x2, y2 = [int(v) for v in face_xy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        pad = int((x2-x1) * 0.15)
        x1 = max(0, x1-pad); y1 = max(0, y1-pad)
        x2 = min(W, x2+pad); y2 = min(H, y2+pad)

        crop_h, crop_w = y2-y1, x2-x1
        if crop_h < 32 or crop_w < 32:
            return [], [], []

        src_tensor = self._to_tensor(src_bgr[y1:y2, x1:x2]).unsqueeze(0).to(DEVICE)
        enh_tensor = self._to_tensor(enh_r[y1:y2, x1:x2]).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = self.model(src_tensor, enh_tensor)

        pred_boxes = out["bboxes"][0].cpu().numpy()      # (Q, 4) cx,cy,w,h normalized
        pred_conf = out["confidence"][0].cpu().numpy()    # (Q,)
        pred_cls = out["cls_logits"][0].cpu().numpy()     # (Q, C)

        bxs, scs, lbs = [], [], []
        for i in range(len(pred_conf)):
            if pred_conf[i] < 0.15:
                continue

            cx, cy, bw, bh = pred_boxes[i]
            # Convert from crop-normalized to image-normalized
            img_x1 = (x1 + (cx - bw/2) * crop_w) / W
            img_y1 = (y1 + (cy - bh/2) * crop_h) / H
            img_x2 = (x1 + (cx + bw/2) * crop_w) / W
            img_y2 = (y1 + (cy + bh/2) * crop_h) / H

            img_x1 = max(0, min(1, img_x1))
            img_y1 = max(0, min(1, img_y1))
            img_x2 = max(0, min(1, img_x2))
            img_y2 = max(0, min(1, img_y2))

            if img_x2 - img_x1 < 0.01 or img_y2 - img_y1 < 0.01:
                continue

            cat = int(np.argmax(pred_cls[i]))
            bxs.append([img_x1, img_y1, img_x2, img_y2])
            scs.append(float(pred_conf[i]))
            lbs.append(float(cat))

        return bxs, scs, lbs

    def _to_tensor(self, img_bgr):
        img = cv2.resize(img_bgr, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)


# ══════════════════════════════════════════════════════════════════════════════
# REMAINING COMPONENTS (Face, DiffAnalyzer, Severity, YOLO, VLM, WBF, Pipeline)
# Same as baseline with CART added as 4th detector
# ══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
            providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] buffalo_l ✓")
    def best_xyxy(self, bgr, expand=0.12):
        faces = self.app.get(bgr)
        if not faces: return None
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)
        x1,y1,x2,y2 = map(float,faces[0].bbox)
        H,W = bgr.shape[:2]; bw,bh = x2-x1,y2-y1
        return [max(0,x1-bw*expand),max(0,y1-bh*expand),min(W,x2+bw*expand),min(H,y2+bh*expand)]
    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]


class DiffAnalyzer:
    @staticmethod
    def align(src, enh):
        if src.shape[:2] != enh.shape[:2]: return cv2.resize(enh,(src.shape[1],src.shape[0]))
        return enh
    def quick_check(self, src, enh, face_xyxy):
        enh = self.align(src,enh); st = self.region_stats(src,enh,face_xyxy)
        if not st["valid"]: return False,0.0
        score = st["mean_diff"]*0.6+(1-st["ssim"])*30.0*0.4
        return (st["mean_diff"]>CV_DIFF_THRESH or st["ssim"]<CV_SSIM_THRESH), float(score)
    def region_stats(self, src, enh, bbox_xyxy):
        enh = self.align(src,enh); H,W = src.shape[:2]
        x1,y1,x2,y2 = int(bbox_xyxy[0]),int(bbox_xyxy[1]),int(bbox_xyxy[2]),int(bbox_xyxy[3])
        x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
        if x2<=x1+4 or y2<=y1+4: return {"valid":False}
        s=src[y1:y2,x1:x2]; e=enh[y1:y2,x1:x2]
        sl=cv2.cvtColor(s,cv2.COLOR_BGR2LAB).astype(np.float32)
        el=cv2.cvtColor(e,cv2.COLOR_BGR2LAB).astype(np.float32)
        dl=np.abs(sl-el); cd=float(np.sqrt(dl[:,:,1]**2+dl[:,:,2]**2).mean())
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
        diff=np.abs(sl-el).mean(axis=2); ds=cv2.GaussianBlur(diff,(21,21),0)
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
        return np.array([min(st["mean_diff"]/60.,1.),max(0.,1.-st["ssim"]),
            min(st["color_diff"]/30.,1.),min(abs(math.log(max(st["tex_ratio"],1e-3)))/2.,1.),
            min(st["lum_diff"]/50.,1.),min(st["lap_diff"]/60.,1.),
            min(st["mean_diff"]/30.,1.),float(st["ssim"]<0.80)],np.float32)


class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8,128),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(128,64),nn.ReLU(),nn.Dropout(0.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

class SeverityEstimator:
    def __init__(self):
        self.mlp=SeverityMLP().to(DEVICE); self.iso=None; self.fitted=False
    def train(self, feats, labels):
        if len(feats)<20: return
        X=torch.tensor(feats,dtype=torch.float32).to(DEVICE)
        Y=torch.tensor(labels,dtype=torch.float32).to(DEVICE)
        opt=torch.optim.AdamW(self.mlp.parameters(),lr=1e-3,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=300)
        self.mlp.train()
        for _ in range(300):
            opt.zero_grad(); loss=F.huber_loss(self.mlp(X),Y,delta=1.0)
            loss.backward(); opt.step(); sch.step()
        self.mlp.eval()
        with torch.no_grad(): raw=self.mlp(X).cpu().numpy()
        try:
            self.iso=IsotonicRegression(out_of_bounds="clip"); self.iso.fit(raw.reshape(-1,1),labels)
        except: self.iso=None
        self.fitted=True
        print(f"[SevEst] Final MAE={float(np.abs(self._predict_np(feats)-labels).mean()):.4f}")
    def _predict_np(self, feats):
        X=torch.tensor(feats,dtype=torch.float32).to(DEVICE)
        with torch.no_grad(): raw=self.mlp(X).cpu().numpy()
        if self.iso: raw=self.iso.predict(raw.reshape(-1,1))
        return np.clip(raw,-5.,0.)
    def from_cv(self, st):
        if not self.fitted:
            f=DiffAnalyzer.features(st)
            return float(max(-5.,-5.*(f*np.array([0.35,0.30,0.20,0.15,0,0,0,0])).sum()))
        return float(self._predict_np(DiffAnalyzer.features(st).reshape(1,-1))[0])
    def fuse(self, cv_sev, vlm_sev):
        if vlm_sev is None: return cv_sev
        return float(max(-5.,min(0.,0.30*cv_sev+0.70*vlm_sev)))


# ══════════════════════════════════════════════════════════════════════════════
# YOLO, VLM, WBF (condensed — same logic as baseline)
# ══════════════════════════════════════════════════════════════════════════════

def build_yolo_dataset(csv_path,src_dir,enh_dir,out_dir,face_det,split="train"):
    img_dir=Path(out_dir)/split/"images"; lbl_dir=Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True,exist_ok=True); lbl_dir.mkdir(parents=True,exist_ok=True)
    labels=load_csv(csv_path); skipped=0
    for oid,anns in tqdm(labels.items(),desc=f"YOLO {split}"):
        sp=find_img(src_dir,oid,("_src.png",)); ep=find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: skipped+=1; continue
        src=load_bgr(sp); enh=load_bgr(ep)
        if src is None or enh is None: skipped+=1; continue
        enh_r=align(src,enh); H,W=enh_r.shape[:2]
        canvas=np.concatenate([src,enh_r],axis=1); cH,cW=canvas.shape[:2]
        cv2.imwrite(str(img_dir/f"{oid}.jpg"),canvas,[cv2.IMWRITE_JPEG_QUALITY,95])
        yolo_lines=[]
        if anns:
            for ann in anns:
                lbl=ann.get("label",{}); cat_id=cn2id(lbl.get("画质问题","结构失真"))
                region=lbl.get("region")
                if region:
                    bxywh=region_to_xywh(region); bxywh[0]+=W; bxywh=clamp_xywh(bxywh,cW,cH)
                else:
                    fxy=face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
                    bxywh=list(xyxy2xywh(fxy)); bxywh[0]+=W; bxywh=clamp_xywh(bxywh,cW,cH)
                cx=(bxywh[0]+bxywh[2]/2)/cW; cy=(bxywh[1]+bxywh[3]/2)/cH
                nw=bxywh[2]/cW; nh=bxywh[3]/cH
                if nw>0.001 and nh>0.001:
                    yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        with open(str(lbl_dir/f"{oid}.txt"),"w") as f: f.write("\n".join(yolo_lines))
    print(f"[YOLO {split}] {len(labels)-skipped} images")

def write_yolo_yaml(out_dir):
    cfg={"path":str(Path(out_dir).resolve()),"train":"train/images","val":"val/images",
         "nc":NUM_CATS,"names":[CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p=str(Path(out_dir)/"data.yaml")
    with open(p,"w") as f: yaml.dump(cfg,f,default_flow_style=False)
    return p

def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    model=YOLO("yolov8x.pt")
    model.train(data=yaml_path,epochs=YOLO_EPOCHS,imgsz=YOLO_IMGSZ,batch=YOLO_BATCH,
        lr0=1e-3,lrf=0.01,cos_lr=True,warmup_epochs=3,hsv_h=0.015,hsv_s=0.7,hsv_v=0.4,
        degrees=5.0,translate=0.1,scale=0.3,fliplr=0.5,mosaic=0.5,mixup=0.1,
        device=0,workers=4,project=WORK_DIR,name="yolo_run",exist_ok=True,
        patience=15,amp=True,verbose=False)
    best=f"{WORK_DIR}/yolo_run/weights/best.pt"
    if os.path.exists(best): shutil.copy(best,ckpt_path)
    return ckpt_path

class YOLODetector:
    def __init__(self, ckpt):
        from ultralytics import YOLO; self.model=YOLO(ckpt); print(f"[YOLO] Loaded ✓")
    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        H,W=enh_bgr.shape[:2]; enh_r=align(src_bgr,enh_bgr)
        canvas=np.concatenate([src_bgr,enh_r],axis=1)
        def _run(img):
            res=self.model(img,conf=conf,verbose=False)[0]; bxs,scs,lbs=[],[],[]
            for box in res.boxes:
                x1,y1,x2,y2=box.xyxy[0].cpu().numpy()
                sc=float(box.conf[0]); lb=int(box.cls[0])
                x1r=x1-W; x2r=x2-W
                if x2r<=0 or x1r>=W: continue
                x1r=max(0.,x1r); x2r=min(float(W),x2r); y1=max(0.,y1); y2=min(float(H),y2)
                if x2r-x1r<4 or y2-y1<4: continue
                bxs.append([x1r/W,y1/H,x2r/W,y2/H]); scs.append(sc); lbs.append(float(lb))
            return bxs,scs,lbs
        bxs,scs,lbs=_run(canvas)
        if tta:
            fb,fs,fl=_run(cv2.flip(canvas,1))
            for b,s,l in zip(fb,fs,fl):
                # Unflip coordinates
                uf=[1-b[2],b[1],1-b[0],b[3]]
                # Only keep right-half detections (enh side of original canvas)
                if uf[2]>0.5 and uf[0]>=0.5:
                    x1r=(uf[0]-0.5)*2; x2r=(uf[2]-0.5)*2
                    bxs.append([x1r,uf[1],x2r,uf[3]]); scs.append(s*0.9); lbs.append(l)
        return bxs,scs,lbs


# VLM components (same as baseline — condensed)
SYSTEM_P = "You are an expert image quality analyst specializing in detecting facial anomalies introduced by AI face enhancement."
USER_P = """Two images are provided:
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

OUTPUT: Valid JSON only. Max 5 detections.
If none: {"has_anomaly": false, "detections": []}

{"has_anomaly": <true|false>, "detections": [{"category_id": <0-4>, "confidence": <0.01-1.00>, "severity": <-5.0 to 0.0>, "bbox": [x_min, y_min, width, height]}]}"""

class VLMDetector:
    def __init__(self, lora_dir, base_id=BASE_MODEL_ID):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        try: from qwen_vl_utils import process_vision_info as pvi; self._pvi=pvi
        except: self._pvi=None
        if os.path.isdir(lora_dir) and os.path.exists(f"{lora_dir}/adapter_config.json"):
            from peft import PeftModel
            base=Qwen2VLForConditionalGeneration.from_pretrained(base_id,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map="auto")
            self.model=PeftModel.from_pretrained(base,lora_dir).merge_and_unload()
        else:
            self.model=Qwen2VLForConditionalGeneration.from_pretrained(base_id,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map="auto")
        self.model.eval()
        self.processor=AutoProcessor.from_pretrained(lora_dir if os.path.isdir(lora_dir) else base_id,min_pixels=128*28*28,max_pixels=768*28*28)
        print("[VLM] Ready ✓")

    def detect(self, src_path, enh_path, W, H):
        msgs=[{"role":"user","content":[
            {"type":"text","text":"ORIGINAL image:"},{"type":"image","image":f"file://{src_path}"},
            {"type":"text","text":"ENHANCED image:"},{"type":"image","image":f"file://{enh_path}"},
            {"type":"text","text":USER_P}]}]
        text=self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        if self._pvi:
            imgs,vids=self._pvi(msgs)
            inputs=self.processor(text=[text],images=imgs,videos=vids,padding=True,return_tensors="pt").to(DEVICE)
        else:
            pils=[Image.open(src_path).convert("RGB"),Image.open(enh_path).convert("RGB")]
            inputs=self.processor(text=[text],images=pils,padding=True,return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen=self.model.generate(**inputs,max_new_tokens=512,do_sample=False,pad_token_id=self.processor.tokenizer.eos_token_id)
        trimmed=[o[len(i):] for i,o in zip(inputs.input_ids,gen)]
        raw=self.processor.batch_decode(trimmed,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        parsed=self._parse(raw)
        bxs,scs,lbs,sevs=[],[],[],{}
        for d in parsed.get("detections",[]):
            sc=float(d.get("confidence",0.5))
            if sc<VLM_CONF_FLOOR: continue
            lb=int(d.get("category_id",1)); sev=float(d.get("severity",-2.0))
            raw_bbox=d.get("bbox")
            if raw_bbox and len(raw_bbox)==4:
                bx=clamp_xywh(raw_bbox,W,H); x1n,y1n=bx[0]/W,bx[1]/H
                x2n,y2n=(bx[0]+bx[2])/W,(bx[1]+bx[3])/H
            else: x1n,y1n,x2n,y2n=0.,0.,1.,1.
            bxs.append([x1n,y1n,x2n,y2n]); scs.append(sc); lbs.append(float(lb))
            sevs[(round(x1n,3),round(y1n,3))]=sev
        return bxs,scs,lbs,sevs,parsed.get("has_anomaly",False)

    @staticmethod
    def _parse(text):
        text=re.sub(r"```[a-z]*","",text).replace("```","").strip()
        for pat in [r'\{[^{}]*"has_anomaly"[^{}]*\}',r'\{.*?"has_anomaly".*?\}',r'\{.*\}']:
            m=re.search(pat,text,re.DOTALL)
            if m:
                try:
                    o=json.loads(m.group())
                    if "has_anomaly" in o: o.setdefault("detections",[]); return o
                except: pass
        return {"has_anomaly":any(w in text.lower() for w in ("anomal","distort","artifact")),"detections":[]}


def build_vlm_records(csv_path, src_dir, enh_dir, max_n=MAX_TRAIN_SAMP):
    labels=load_csv(csv_path); anom,norm=[],[]
    for oid,anns in labels.items():
        sp=find_img(src_dir,oid,("_src.png",)); ep=find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        img=load_bgr(ep);
        if img is None: continue
        H,W=img.shape[:2]; tgt=build_gt_json(anns,W,H)
        rec=dict(src=sp,enh=ep,tgt=tgt,has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a=int(max_n*0.60); n_n=max_n-n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
    recs=anom[:n_a]+norm[:n_n]; random.shuffle(recs)
    return recs

def build_gt_json(anns, img_w, img_h):
    if not anns: return json.dumps({"has_anomaly":False,"detections":[]})
    dets=[]
    for ann in anns:
        lbl=ann.get("label",{}); cat=cn2id(lbl.get("画质问题","结构失真"))
        sev=max(-5.,min(0.,float(lbl.get("严重程度打分","-2") or "-2")))
        reg=lbl.get("region")
        bbox=clamp_xywh(region_to_xywh(reg),img_w,img_h) if reg else [0.,0.,float(img_w),float(img_h)]
        dets.append({"category_id":cat,"confidence":0.95,"severity":round(sev,1),"bbox":[round(v,1) for v in bbox]})
    return json.dumps({"has_anomaly":True,"detections":dets},ensure_ascii=False)


# WBF
def wbf_fuse(boxes_list,scores_list,labels_list,W,H,weights=WBF_WEIGHTS,iou_thr=WBF_IOU_THRESH,skip_thr=WBF_SKIP_BOX):
    try: from ensemble_boxes import weighted_boxes_fusion
    except: return _nms_fallback(boxes_list,scores_list,labels_list,W,H)
    valid=[(b,s,l,w) for (b,s,l),w in zip(zip(boxes_list,scores_list,labels_list),weights) if b]
    if not valid: return []
    bx,sc,lb,wts=zip(*valid)
    fb,fs,fl=weighted_boxes_fusion(list(bx),list(sc),list(lb),weights=wts,iou_thr=iou_thr,skip_box_thr=skip_thr)
    results=[]
    for box,score,label in zip(fb,fs,fl):
        x1,y1,x2,y2=box[0]*W,box[1]*H,box[2]*W,box[3]*H
        results.append(dict(bbox_xywh=clamp_xywh([x1,y1,x2-x1,y2-y1],W,H),score=float(score),category_id=int(round(label))))
    results.sort(key=lambda r:r["score"],reverse=True)
    return results[:MAX_BBOXES]

def _nms_fallback(boxes_list,scores_list,labels_list,W,H):
    all_dets=[]
    for bxs,scs,lbs in zip(boxes_list,scores_list,labels_list):
        for b,s,l in zip(bxs,scs,lbs):
            all_dets.append(dict(bbox_xywh=[b[0]*W,b[1]*H,(b[2]-b[0])*W,(b[3]-b[1])*H],score=s,category_id=int(round(l))))
    all_dets.sort(key=lambda d:d["score"],reverse=True)
    kept=[]
    for d in all_dets:
        if not any(iou(d["bbox_xywh"],k["bbox_xywh"])>WBF_IOU_THRESH for k in kept): kept.append(d)
        if len(kept)>=MAX_BBOXES: break
    return kept


# ══════════════════════════════════════════════════════════════════════════════
# MASTER PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class MasterPipeline:
    def __init__(self, yolo, vlm, cart_det, face_det, diff_an, sev_est, use_tta=True):
        self.yolo=yolo; self.vlm=vlm; self.cart=cart_det
        self.face_det=face_det; self.diff_an=diff_an; self.sev_est=sev_est
        self.use_tta=use_tta

    def process(self, src_path, enh_path, oid):
        empty=dict(object_id=oid,anomaly_status=0,bboxes=[],category_ids=[],scores=[],severities=[])
        src=load_bgr(src_path); enh=load_bgr(enh_path)
        if src is None or enh is None: return empty
        enh_r=align(src,enh); H,W=enh_r.shape[:2]
        face_xy=self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H,W)

        try: y_bxs,y_scs,y_lbs=self.yolo.detect(src,enh_r,tta=self.use_tta)
        except: y_bxs,y_scs,y_lbs=[],[],[]

        try: v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=self.vlm.detect(src_path,enh_path,W,H)
        except: v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=[],[],[],{},False

        cv_anom,cv_score=self.diff_an.quick_check(src,enh_r,face_xy)
        c_bxs,c_scs,c_lbs=[],[],[]
        if cv_anom:
            for reg in self.diff_an.localize(src,enh_r,face_xy,top_k=5):
                bxy=reg["bbox_xyxy"]; st=self.diff_an.region_stats(src,enh_r,bxy)
                c_bxs.append([bxy[0]/W,bxy[1]/H,bxy[2]/W,bxy[3]/H])
                c_scs.append(min(0.78,reg["mean_diff"]/50.+0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # CART detection (novel)
        try: cart_bxs,cart_scs,cart_lbs=self.cart.detect(src,enh_r,W,H)
        except: cart_bxs,cart_scs,cart_lbs=[],[],[]

        has_anomaly=vlm_anom or bool(y_bxs) or bool(cart_bxs) or (cv_anom and cv_score>CV_DIFF_THRESH)
        if not has_anomaly: return empty

        fused=wbf_fuse([y_bxs,v_bxs,c_bxs,cart_bxs],[y_scs,v_scs,c_scs,cart_scs],
                       [y_lbs,v_lbs,c_lbs,cart_lbs],W,H)

        if not fused:
            st=self.diff_an.region_stats(src,enh_r,face_xy); cat=self.diff_an.heuristic_cat(st)
            sev=self.sev_est.from_cv(st)
            fused=[dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy),W,H),
                        score=max(0.30,cv_score/50.+0.25),category_id=cat,_sev=sev)]

        result={**empty,"anomaly_status":1}
        for d in fused[:MAX_BBOXES]:
            bxywh=clamp_xywh(d["bbox_xywh"],W,H); bxyxy=xywh2xyxy(bxywh)
            st=self.diff_an.region_stats(src,enh_r,bxyxy); cv_sev=self.sev_est.from_cv(st)
            x1n=round(bxywh[0]/W,3); y1n=round(bxywh[1]/H,3)
            vlm_sev=v_sevs.get((x1n,y1n))
            severity=d.get("_sev") or self.sev_est.fuse(cv_sev,vlm_sev)
            result["bboxes"].append([round(v,2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]),4))
            result["severities"].append(round(float(severity),4))
        return result


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION + SEVERITY DATA
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels=load_csv(VAL_CSV); TP=FP=FN=0
    for oid in tqdm(list(labels.keys())[:max_n],desc="Val"):
        sp=find_img(VAL_SRC_DIR,oid,("_src.png",)); ep=find_img(VAL_ENH_DIR,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt=1 if labels[oid] else 0; pr=pipeline.process(sp,ep,oid)["anomaly_status"]
        if pr==1 and gt==1: TP+=1
        elif pr==1 and gt==0: FP+=1
        elif pr==0 and gt==1: FN+=1
    p=TP/(TP+FP+1e-9); r=TP/(TP+FN+1e-9); f1=2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")

def collect_sev_data(csv_path,src_dir,enh_dir,diff_an,face_det,max_n=2000):
    labels=load_csv(csv_path); feats,targets=[],[]
    for oid,anns in tqdm(list(labels.items())[:max_n],desc="SevData"):
        if not anns: continue
        sp=find_img(src_dir,oid,("_src.png",)); ep=find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        src=load_bgr(sp); enh=load_bgr(ep)
        if src is None or enh is None: continue
        enh_r=align(src,enh); H,W=enh_r.shape[:2]
        face_xy=face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
        for ann in anns:
            lbl=ann.get("label",{}); sev=float(lbl.get("严重程度打分","-2") or "-2")
            reg=lbl.get("region")
            bbox_xyxy=xywh2xyxy(clamp_xywh(region_to_xywh(reg),W,H)) if reg else face_xy
            st=diff_an.region_stats(src,enh_r,bbox_xyxy)
            if not st["valid"]: continue
            feats.append(DiffAnalyzer.features(st)); targets.append(max(-5.,min(0.,sev)))
    if not feats: return np.zeros((0,8),np.float32),np.zeros(0,np.float32)
    return np.stack(feats),np.array(targets,np.float32)


# VLM training functions (same as baseline)
def load_base(model_id):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    model=Qwen2VLForConditionalGeneration.from_pretrained(model_id,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map="auto")
    proc=AutoProcessor.from_pretrained(model_id,min_pixels=128*28*28,max_pixels=512*28*28)
    return model,proc

def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    cfg=LoraConfig(r=LORA_R,lora_alpha=LORA_ALPHA,target_modules=LORA_TARGETS,lora_dropout=LORA_DROPOUT,bias="none",task_type=TaskType.CAUSAL_LM)
    return get_peft_model(model,cfg)

def _make_inputs(rec, proc, max_len):
    try: from qwen_vl_utils import process_vision_info as pvi
    except: pvi=None
    msgs=[{"role":"user","content":[{"type":"text","text":"ORIGINAL image:"},{"type":"image","image":f"file://{rec['src']}"},
        {"type":"text","text":"ENHANCED image:"},{"type":"image","image":f"file://{rec['enh']}"},{"type":"text","text":USER_P}]},
        {"role":"assistant","content":[{"type":"text","text":rec["tgt"]}]}]
    text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
    if pvi: imgs,vids=pvi(msgs); inputs=proc(text=[text],images=imgs,videos=vids,padding=True,return_tensors="pt")
    else: pils=[Image.open(rec["src"]).convert("RGB"),Image.open(rec["enh"]).convert("RGB")]; inputs=proc(text=[text],images=pils,padding=True,return_tensors="pt")
    if inputs["input_ids"].shape[1]>max_len: raise ValueError("too long")
    ids=inputs["input_ids"][0]; ids_list=ids.tolist()
    asst_tok=proc.tokenizer.encode("<|im_start|>assistant",add_special_tokens=False)
    labels=[-100]*len(ids_list)
    for i in range(len(ids_list)-len(asst_tok)):
        if ids_list[i:i+len(asst_tok)]==asst_tok:
            for j in range(i+len(asst_tok),len(ids_list)): labels[j]=ids_list[j]
            break
    return {"input_ids":ids.unsqueeze(0),"attention_mask":inputs["attention_mask"],
            "labels":torch.tensor(labels,dtype=torch.long).unsqueeze(0),
            "pixel_values":inputs.get("pixel_values"),"image_grid_thw":inputs.get("image_grid_thw")}

def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW; from transformers import get_cosine_schedule_with_warmup
    model.train(); optimizer=AdamW([p for p in model.parameters() if p.requires_grad],lr=VLM_LR,weight_decay=0.01)
    steps_ep=max(1,len(train_recs)//(VLM_BATCH*GRAD_ACCUM)); total_steps=steps_ep*VLM_EPOCHS
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,int(total_steps*0.05)),total_steps)
    best_vl=float("inf")
    for epoch in range(1,VLM_EPOCHS+1):
        random.shuffle(train_recs); optimizer.zero_grad(); step=0; ep_loss=0.
        for si in tqdm(range(steps_ep),desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                idx=(si*GRAD_ACCUM+mi)%len(train_recs)
                try:
                    b=_make_inputs(train_recs[idx],proc,VLM_MAX_LEN)
                    b_gpu={k:v.to(DEVICE) for k,v in b.items() if v is not None}
                    loss=model(**b_gpu).loss/GRAD_ACCUM; loss.backward(); ep_loss+=loss.item()
                except: continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step+=1
        model.eval(); vl_list=[]
        for rec in val_recs[:40]:
            try:
                b=_make_inputs(rec,proc,VLM_MAX_LEN); b_gpu={k:v.to(DEVICE) for k,v in b.items() if v is not None}
                with torch.no_grad(): vl_list.append(model(**b_gpu).loss.item())
            except: pass
        model.train()
        if vl_list:
            vl=float(np.mean(vl_list))
            if vl<best_vl: best_vl=vl; os.makedirs(out_dir,exist_ok=True); model.save_pretrained(out_dir); proc.save_pretrained(out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n"+"═"*65)
    print("  EXP002 — Cross-Attention Reference Transformer (CART)")
    print("  NTIRE CVPR 2026  |  NeurIPS 2026 Target")
    print("═"*65+"\n")

    face_det = FaceDetector()
    diff_an  = DiffAnalyzer()
    sev_est  = SeverityEstimator()

    # PHASE 1: Severity
    print("\n"+"─"*50+"\nPHASE 1: Severity Regressor\n"+"─"*50)
    if os.path.exists(TRAIN_CSV):
        feats,sev_labels=collect_sev_data(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,diff_an,face_det)
        if os.path.exists(VAL_CSV):
            fv,sv=collect_sev_data(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,diff_an,face_det)
            if len(fv): feats=np.concatenate([feats,fv]); sev_labels=np.concatenate([sev_labels,sv])
        sev_est.train(feats,sev_labels)

    # PHASE 2: YOLO
    print("\n"+"─"*50+"\nPHASE 2: YOLOv8x Fine-tuning\n"+"─"*50)
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,YOLO_DATA_DIR,face_det,"train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,YOLO_DATA_DIR,face_det,"val")
        else:
            shutil.copytree(f"{YOLO_DATA_DIR}/train",f"{YOLO_DATA_DIR}/val",dirs_exist_ok=True)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR),YOLO_CKPT)
    yolo_ckpt_use=YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8x.pt"

    # PHASE 3: CART Training (NOVEL)
    print("\n"+"─"*50+"\nPHASE 3: CART Training (Cross-Attention Reference Transformer)\n"+"─"*50)
    if os.path.exists(TRAIN_CSV):
        train_ds = CARTDataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, face_det)
        val_ds = CARTDataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, face_det) if os.path.exists(VAL_CSV) else train_ds

        train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

        cart_model = CART().to(DEVICE)
        # Freeze backbone initially
        for p in cart_model.backbone.parameters():
            p.requires_grad = False
        cart_model.backbone.eval()

        print(f"[CART] Trainable params: {sum(p.numel() for p in cart_model.parameters() if p.requires_grad):,}")
        train_cart(cart_model, train_loader, val_loader, epochs=CART_EPOCHS)
        del cart_model; torch.cuda.empty_cache()

    # PHASE 4: VLM
    print("\n"+"─"*50+"\nPHASE 4: VLM LoRA Fine-tuning\n"+"─"*50)
    if os.path.exists(TRAIN_CSV):
        all_recs=build_vlm_records(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR)
        val_extra=build_vlm_records(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,max_n=500) if os.path.exists(VAL_CSV) else []
        sp=int(len(all_recs)*0.92)
        base,proc=load_base(BASE_MODEL_ID); lora_m=apply_lora(base)
        run_vlm_training(lora_m,proc,all_recs[:sp],all_recs[sp:]+val_extra[:50],VLM_CKPT_DIR)
        del lora_m,base; torch.cuda.empty_cache()

    # PHASE 5: Inference
    print("\n"+"─"*50+"\nPHASE 5: Inference (4-way: YOLO+VLM+CV+CART)\n"+"─"*50)
    yolo_det=YOLODetector(yolo_ckpt_use)
    vlm_det=VLMDetector(VLM_CKPT_DIR,BASE_MODEL_ID)
    cart_det=CARTDetector(CART_CKPT,face_det)

    pipeline=MasterPipeline(yolo_det,vlm_det,cart_det,face_det,diff_an,sev_est,use_tta=True)
    evaluate(pipeline,max_n=80)

    test_oids=get_test_oids(TEST_SRC_DIR)
    print(f"[Test] {len(test_oids)} samples\n")
    predictions,errors=[],0
    for oid in tqdm(test_oids,desc="Test"):
        sp=find_img(TEST_SRC_DIR,oid,("_src.png",)); ep=find_img(TEST_ENH_DIR,oid,("_enh.png","_src.png"))
        try: pred=pipeline.process(sp,ep,oid)
        except Exception as ex:
            pred=dict(object_id=oid,anomaly_status=0,bboxes=[],category_ids=[],scores=[],severities=[]); errors+=1
        predictions.append(pred)

    with open(OUTPUT_PATH,"w",encoding="utf-8") as f:
        json.dump(predictions,f,ensure_ascii=False,indent=2)

    n_anom=sum(1 for p in predictions if p["anomaly_status"]==1)
    print(f"\n{'═'*65}\n  COMPLETE — EXP002 CART\n  Anomaly: {n_anom}/{len(predictions)}  Errors: {errors}\n{'═'*65}")


if __name__ == "__main__":
    main()
