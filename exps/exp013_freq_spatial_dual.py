#!/usr/bin/env python3
"""
+===============================================================================+
|  EXP013 -- FSDANet: Frequency-Spatial Dual-branch Anomaly Network             |
|  NTIRE CVPR 2026  |  Kaggle H100                                             |
+===============================================================================+
|  NOVELTY: Face enhancement anomalies manifest differently in frequency domain |
|  (over-smoothing = lost high-freq, artifacts = spurious high-freq) vs spatial |
|  domain (color shift, structural distortion).                                 |
|                                                                               |
|  Architecture:                                                                |
|    1. Spatial Branch: MobileNetV2 siamese (src/enh) -> difference features    |
|    2. Frequency Branch: DCT -> 3 freq bands -> per-band ConvNets             |
|    3. Cross-Domain Fusion Module (CDFM): SE + CBAM attention fusion          |
|    4. FPN + FCOS-style detection head with category-frequency priors         |
|                                                                               |
|  Inspired by EHCTNet (2025) and Fine-grained IQA literature.                 |
|  Training: 2-phase (freeze spatial 30ep, unfreeze last stages 20ep)          |
|  Fusion: 3-way WBF [FSDANet=0.50, YOLO=0.30, CV=0.20]                       |
+===============================================================================+
"""

import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies ...")
_pip("insightface", "onnxruntime-gpu")
_pip("einops", "timm", "scikit-image")
_pip("ultralytics>=8.4.0")
_pip("ensemble-boxes", "scikit-learn", "albumentations")
print("[Setup] Done\n")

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
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ============================================================================
# Paths (same as exp004)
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
YOLO_CKPT     = f"{WORK_DIR}/yolo_best.pt"
FSDA_CKPT     = f"{WORK_DIR}/fsdanet_best.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# ============================================================================
# Hyperparameters
# ============================================================================
NUM_CATS       = 5
INPUT_SIZE     = 512
FSDA_BATCH     = 8
FSDA_PHASE1_EP = 30
FSDA_PHASE2_EP = 20
FSDA_LR1       = 2e-3
FSDA_LR2       = 5e-5

YOLO_EPOCHS    = 80
YOLO_IMGSZ     = 1024
YOLO_BATCH     = 8
YOLO_PATIENCE  = 25

MAX_BBOXES     = 10
YOLO_CONF_FLOOR = 0.10
CV_DIFF_THRESH  = 4.0
CV_SSIM_THRESH  = 0.92
NEG_SAMPLE_RATIO = 0.20

WBF_WEIGHTS    = [0.50, 0.30, 0.20]   # FSDANet, YOLO, CV
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05

CAT_CN2ID = {"错误生成模糊人像":0, "结构失真":1, "面部伪影":2, "面部纹理异常":3, "面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation", 1:"Structural Distortion",
             2:"Facial Artifacts", 3:"Facial Texture Abnormalities", 4:"Facial Color Difference"}

# ============================================================================
# Data utils (same as exp004)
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
    if not anns or len(anns) <= 1: return anns
    seen = set(); unique = []
    for ann in anns:
        lbl = ann.get("label", {})
        reg = lbl.get("region")
        if reg:
            key = (round(reg["tl"]["x"],1), round(reg["tl"]["y"],1),
                   round(reg["br"]["x"],1), round(reg["br"]["y"],1),
                   lbl.get("画质问题",""))
            if key not in seen: seen.add(key); unique.append(ann)
        else: unique.append(ann)
    return unique


# ============================================================================
# DCT Implementation (pure PyTorch)
# ============================================================================
def dct_2d(x):
    """
    Type-II 2D DCT via FFT. Input: (B, C, H, W). Output: same shape.
    Computed along last two dims independently.
    """
    B, C, H, W = x.shape
    # DCT along W (columns)
    x_v = torch.cat([x[:, :, :, ::2], x[:, :, :, 1::2].flip(dims=[-1])], dim=-1)
    X_v = torch.fft.fft(x_v, dim=-1)
    n = torch.arange(W, device=x.device, dtype=x.dtype)
    phase = torch.exp(-1j * math.pi * n / (2 * W))
    x_dct_w = (X_v * phase.unsqueeze(0).unsqueeze(0).unsqueeze(0)).real

    # DCT along H (rows) - transpose, apply same, transpose back
    xt = x_dct_w.transpose(-2, -1)
    xt_v = torch.cat([xt[:, :, :, ::2], xt[:, :, :, 1::2].flip(dims=[-1])], dim=-1)
    Xt_v = torch.fft.fft(xt_v, dim=-1)
    n_h = torch.arange(H, device=x.device, dtype=x.dtype)
    phase_h = torch.exp(-1j * math.pi * n_h / (2 * H))
    x_dct_h = (Xt_v * phase_h.unsqueeze(0).unsqueeze(0).unsqueeze(0)).real

    return x_dct_h.transpose(-2, -1)


def idct_2d(X):
    """
    Type-III 2D DCT (inverse DCT) via FFT. Input: (B, C, H, W). Output: same shape.
    """
    B, C, H, W = X.shape

    # IDCT along W
    n = torch.arange(W, device=X.device, dtype=X.dtype)
    phase = torch.exp(1j * math.pi * n / (2 * W))
    X_shift = X * phase.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    x_ifft = torch.fft.ifft(X_shift.to(torch.complex64), dim=-1).real
    # Reorder: even indices from first half, odd from reversed second half
    result_w = torch.zeros_like(X)
    result_w[:, :, :, ::2] = x_ifft[:, :, :, :W//2 + W%2]
    result_w[:, :, :, 1::2] = x_ifft[:, :, :, W//2 + W%1:].flip(dims=[-1])[:, :, :, :W//2]

    # IDCT along H
    xt = result_w.transpose(-2, -1)
    n_h = torch.arange(H, device=X.device, dtype=X.dtype)
    phase_h = torch.exp(1j * math.pi * n_h / (2 * H))
    Xt_shift = xt * phase_h.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    xt_ifft = torch.fft.ifft(Xt_shift.to(torch.complex64), dim=-1).real
    result_h = torch.zeros_like(xt)
    result_h[:, :, :, ::2] = xt_ifft[:, :, :, :H//2 + H%2]
    result_h[:, :, :, 1::2] = xt_ifft[:, :, :, H//2 + H%1:].flip(dims=[-1])[:, :, :, :H//2]

    return result_h.transpose(-2, -1)


def split_freq_bands(dct_coeff):
    """
    Split DCT coefficients into 3 frequency bands based on diagonal distance.
    Input: (B, C, H, W). Returns: (low, mid, high) each (B, C, H, W) with masking.
    """
    B, C, H, W = dct_coeff.shape
    # Create frequency distance map (normalized diagonal distance from DC)
    hy = torch.arange(H, device=dct_coeff.device, dtype=torch.float32) / H
    wx = torch.arange(W, device=dct_coeff.device, dtype=torch.float32) / W
    dist = torch.sqrt(hy.unsqueeze(1)**2 + wx.unsqueeze(0)**2)  # (H, W)
    dist = dist / dist.max()  # Normalize to [0, 1]

    low_mask  = (dist <= 0.25).float().unsqueeze(0).unsqueeze(0)   # (1,1,H,W)
    mid_mask  = ((dist > 0.25) & (dist <= 0.75)).float().unsqueeze(0).unsqueeze(0)
    high_mask = (dist > 0.75).float().unsqueeze(0).unsqueeze(0)

    return dct_coeff * low_mask, dct_coeff * mid_mask, dct_coeff * high_mask


# ============================================================================
# SE Block & CBAM
# ============================================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.se = SEBlock(channels, reduction)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.se(x))


# ============================================================================
# Frequency Branch: Per-band ConvNets
# ============================================================================
class FreqBandProcessor(nn.Module):
    """Small 3-layer ConvNet to process one frequency band difference."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = max(out_ch // 2, 16)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class FrequencyBranch(nn.Module):
    """
    Takes src and enh images, computes DCT, splits into 3 bands,
    computes difference, processes each band, outputs multi-scale features.
    """
    def __init__(self, in_ch=3):
        super().__init__()
        # Per-band processors
        self.low_proc  = FreqBandProcessor(in_ch, 32)
        self.mid_proc  = FreqBandProcessor(in_ch, 48)
        self.high_proc = FreqBandProcessor(in_ch, 48)

        # Merge and produce multi-scale outputs matching spatial branch scales
        # Total: 32+48+48=128
        self.merge = nn.Conv2d(128, 128, 1, bias=False)

        # Downsample to produce 4 scale levels matching MobileNetV2 feature maps
        # Scale 0: stride 4 -> 128x128 for input 512
        # Scale 1: stride 8 -> 64x64
        # Scale 2: stride 16 -> 32x32
        # Scale 3: stride 32 -> 16x16
        self.down0 = nn.Sequential(
            nn.Conv2d(128, 24, 3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.down1 = nn.Sequential(
            nn.Conv2d(128, 32, 3, stride=8, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, stride=16, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=32, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True))

    def forward(self, src, enh):
        """
        src, enh: (B, 3, H, W) normalized images
        Returns: list of 4 feature maps at different scales
        """
        # Compute DCT of both images
        dct_src = dct_2d(src)
        dct_enh = dct_2d(enh)

        # Frequency difference (absolute)
        dct_diff = torch.abs(dct_enh - dct_src)

        # Split into bands
        low, mid, high = split_freq_bands(dct_diff)

        # Process each band
        f_low  = self.low_proc(low)    # (B, 32, H, W)
        f_mid  = self.mid_proc(mid)    # (B, 48, H, W)
        f_high = self.high_proc(high)  # (B, 48, H, W)

        # Merge
        merged = self.merge(torch.cat([f_low, f_mid, f_high], dim=1))  # (B, 128, H, W)

        # Multi-scale outputs
        return [self.down0(merged), self.down1(merged), self.down2(merged), self.down3(merged)]


# ============================================================================
# Cross-Domain Fusion Module (CDFM)
# ============================================================================
class CDFM(nn.Module):
    """Fuse spatial and frequency features at one scale."""
    def __init__(self, spatial_ch, freq_ch, out_ch):
        super().__init__()
        total_ch = spatial_ch + freq_ch
        self.align_conv = nn.Sequential(
            nn.Conv2d(total_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(out_ch, reduction=8)
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, spatial_feat, freq_feat):
        # Resize freq to match spatial if needed
        if spatial_feat.shape[-2:] != freq_feat.shape[-2:]:
            freq_feat = F.interpolate(freq_feat, size=spatial_feat.shape[-2:],
                                      mode='bilinear', align_corners=False)
        cat = torch.cat([spatial_feat, freq_feat], dim=1)
        x = self.align_conv(cat)
        x = self.cbam(x)
        x = self.refine(x)
        return x


# ============================================================================
# FPN
# ============================================================================
class FPN(nn.Module):
    def __init__(self, in_channels_list, out_ch=128):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1, bias=False) for in_ch in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                          nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
            for _ in in_channels_list
        ])

    def forward(self, features):
        # features: list of (B, C_i, H_i, W_i) from coarse to fine
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down path
        for i in range(len(laterals) - 2, -1, -1):
            up = F.interpolate(laterals[i+1], size=laterals[i].shape[-2:],
                               mode='bilinear', align_corners=False)
            laterals[i] = laterals[i] + up

        return [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]


# ============================================================================
# FCOS-style Detection Head with Category-Frequency Prior
# ============================================================================
class FCOSHead(nn.Module):
    def __init__(self, in_ch=128, num_classes=NUM_CATS):
        super().__init__()
        self.num_classes = num_classes

        # Shared convs
        self.cls_tower = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
        )
        self.reg_tower = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False), nn.GroupNorm(32, in_ch), nn.ReLU(inplace=True),
        )

        # Heads
        self.cls_head = nn.Conv2d(in_ch, num_classes, 3, padding=1)
        self.reg_head = nn.Conv2d(in_ch, 4, 3, padding=1)  # LTRB
        self.center_head = nn.Conv2d(in_ch, 1, 3, padding=1)
        self.sev_head = nn.Conv2d(in_ch, 1, 3, padding=1)  # severity

        # Scale parameter per FPN level
        self.scales = nn.ParameterList([nn.Parameter(torch.ones(1)) for _ in range(4)])

        # Init bias for cls
        nn.init.constant_(self.cls_head.bias, -math.log(99))  # focal loss init

    def forward(self, fpn_features):
        """Returns per-level predictions."""
        all_cls, all_reg, all_ctr, all_sev = [], [], [], []
        for i, feat in enumerate(fpn_features):
            cls_feat = self.cls_tower(feat)
            reg_feat = self.reg_tower(feat)

            cls_pred = self.cls_head(cls_feat)      # (B, num_cls, H, W)
            reg_pred = self.reg_head(reg_feat)       # (B, 4, H, W)
            reg_pred = reg_pred * self.scales[i]     # scale per level
            reg_pred = F.relu(reg_pred)              # LTRB must be positive
            ctr_pred = self.center_head(reg_feat)    # (B, 1, H, W)
            sev_pred = self.sev_head(cls_feat)       # (B, 1, H, W)

            all_cls.append(cls_pred)
            all_reg.append(reg_pred)
            all_ctr.append(ctr_pred)
            all_sev.append(sev_pred)

        return all_cls, all_reg, all_ctr, all_sev


# ============================================================================
# FSDANet: Full Model
# ============================================================================
class FSDANet(nn.Module):
    def __init__(self, num_classes=NUM_CATS, pretrained=True):
        super().__init__()
        self.num_classes = num_classes

        # Spatial branch: MobileNetV2 with 4-scale feature extraction
        self.spatial_backbone = timm.create_model(
            'mobilenetv2_100', pretrained=pretrained, features_only=True,
            out_indices=(1, 2, 3, 4))
        # Get channel dims from the backbone
        dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        with torch.no_grad():
            spatial_feats = self.spatial_backbone(dummy)
        self.spatial_channels = [f.shape[1] for f in spatial_feats]
        # Double because we compute diff features (enh - src at each scale)
        # Actually we concatenate diff + enh features => 2x channels
        self.spatial_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch * 2, ch, 1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True))
            for ch in self.spatial_channels
        ])

        # Frequency branch
        self.freq_branch = FrequencyBranch(in_ch=3)
        # Freq branch output channels at 4 scales
        self.freq_channels = [24, 32, 64, 128]

        # Cross-domain fusion at each scale
        fpn_ch = 128
        self.cdfm_modules = nn.ModuleList([
            CDFM(s_ch, f_ch, fpn_ch)
            for s_ch, f_ch in zip(self.spatial_channels, self.freq_channels)
        ])

        # FPN
        self.fpn = FPN([fpn_ch]*4, out_ch=fpn_ch)

        # Detection head
        self.head = FCOSHead(in_ch=fpn_ch, num_classes=num_classes)

        # Category-frequency prior: soft attention weights per category
        # Shape: (num_classes, 3) for [low, mid, high] freq importance
        cat_freq_prior = torch.tensor([
            [1.0, 1.0, 1.0],  # Cat 0: Erroneous Gen - all bands
            [0.5, 1.0, 0.5],  # Cat 1: Structural Distortion - mid band
            [0.3, 0.7, 1.0],  # Cat 2: Facial Artifacts - high+mid
            [0.2, 0.5, 1.0],  # Cat 3: Texture - high band
            [1.0, 0.5, 0.2],  # Cat 4: Color Diff - low band
        ], dtype=torch.float32)
        self.register_buffer('cat_freq_prior', cat_freq_prior)

        # Strides for FCOS point generation
        self.strides = [4, 8, 16, 32]

    def forward(self, src_img, enh_img):
        """
        src_img, enh_img: (B, 3, H, W) normalized
        """
        # Spatial branch: extract features for both images
        src_feats = self.spatial_backbone(src_img)
        enh_feats = self.spatial_backbone(enh_img)

        # Compute spatial difference features
        spatial_diff = []
        for i, (sf, ef) in enumerate(zip(src_feats, enh_feats)):
            # Difference + enhanced features
            diff = ef - sf
            combined = torch.cat([diff, ef], dim=1)
            spatial_diff.append(self.spatial_proj[i](combined))

        # Frequency branch
        freq_feats = self.freq_branch(src_img, enh_img)

        # Cross-domain fusion
        fused = []
        for i in range(4):
            fused.append(self.cdfm_modules[i](spatial_diff[i], freq_feats[i]))

        # FPN
        fpn_feats = self.fpn(fused)

        # Detection head
        cls_preds, reg_preds, ctr_preds, sev_preds = self.head(fpn_feats)

        return cls_preds, reg_preds, ctr_preds, sev_preds

    def get_points(self, featmap_sizes, device):
        """Generate FCOS-style points for each FPN level."""
        all_points = []
        for i, (h, w) in enumerate(featmap_sizes):
            stride = self.strides[i]
            y, x = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32) * stride + stride // 2,
                torch.arange(w, device=device, dtype=torch.float32) * stride + stride // 2,
                indexing='ij')
            points = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)  # (H*W, 2)
            all_points.append(points)
        return all_points


# ============================================================================
# Loss Functions
# ============================================================================
def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """Focal loss for classification."""
    pred_sigmoid = pred.sigmoid()
    target_oh = F.one_hot(target.long(), pred.shape[-1]).float()
    pt = pred_sigmoid * target_oh + (1 - pred_sigmoid) * (1 - target_oh)
    focal_weight = (alpha * target_oh + (1 - alpha) * (1 - target_oh)) * (1 - pt).pow(gamma)
    loss = F.binary_cross_entropy_with_logits(pred, target_oh, reduction='none')
    return (loss * focal_weight).sum(dim=-1).mean()


def giou_loss(pred_ltrb, target_ltrb, points):
    """GIoU loss for bounding box regression."""
    # Convert LTRB to xyxy
    pred_x1 = points[:, 0] - pred_ltrb[:, 0]
    pred_y1 = points[:, 1] - pred_ltrb[:, 1]
    pred_x2 = points[:, 0] + pred_ltrb[:, 2]
    pred_y2 = points[:, 1] + pred_ltrb[:, 3]

    tgt_x1 = points[:, 0] - target_ltrb[:, 0]
    tgt_y1 = points[:, 1] - target_ltrb[:, 1]
    tgt_x2 = points[:, 0] + target_ltrb[:, 2]
    tgt_y2 = points[:, 1] + target_ltrb[:, 3]

    # Intersection
    inter_x1 = torch.max(pred_x1, tgt_x1)
    inter_y1 = torch.max(pred_y1, tgt_y1)
    inter_x2 = torch.min(pred_x2, tgt_x2)
    inter_y2 = torch.min(pred_y2, tgt_y2)
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    # Union
    area_pred = (pred_x2 - pred_x1).clamp(min=0) * (pred_y2 - pred_y1).clamp(min=0)
    area_tgt = (tgt_x2 - tgt_x1).clamp(min=0) * (tgt_y2 - tgt_y1).clamp(min=0)
    union = area_pred + area_tgt - inter + 1e-7

    iou_val = inter / union

    # Enclosing box
    enc_x1 = torch.min(pred_x1, tgt_x1)
    enc_y1 = torch.min(pred_y1, tgt_y1)
    enc_x2 = torch.max(pred_x2, tgt_x2)
    enc_y2 = torch.max(pred_y2, tgt_y2)
    enc_area = (enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0) + 1e-7

    giou = iou_val - (enc_area - union) / enc_area
    return (1 - giou).mean()


def compute_centerness(targets_ltrb):
    """Compute centerness targets from LTRB."""
    left_right = torch.min(targets_ltrb[:, 0], targets_ltrb[:, 2]) / \
                 (torch.max(targets_ltrb[:, 0], targets_ltrb[:, 2]) + 1e-7)
    top_bottom = torch.min(targets_ltrb[:, 1], targets_ltrb[:, 3]) / \
                 (torch.max(targets_ltrb[:, 1], targets_ltrb[:, 3]) + 1e-7)
    return torch.sqrt(left_right * top_bottom)


# ============================================================================
# Dataset
# ============================================================================
class FSDADataset(Dataset):
    """Dataset for FSDANet training."""
    def __init__(self, csv_path, src_dir, enh_dir, input_size=INPUT_SIZE,
                 is_train=True, pos_ratio=0.6, max_samples=None):
        self.input_size = input_size
        self.is_train = is_train
        self.samples = []

        labels = load_csv(csv_path)
        pos_samples = []
        neg_samples = []

        for oid, anns in labels.items():
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if not sp or not ep: continue
            rec = {"oid": oid, "src": sp, "enh": ep, "anns": deduplicate_annotations(anns)}
            if anns:
                pos_samples.append(rec)
            else:
                neg_samples.append(rec)

        if is_train and max_samples:
            random.seed(42)
            n_pos = int(max_samples * pos_ratio)
            n_neg = max_samples - n_pos
            random.shuffle(pos_samples)
            random.shuffle(neg_samples)
            pos_samples = pos_samples[:n_pos]
            neg_samples = neg_samples[:n_neg]

        self.samples = pos_samples + neg_samples
        random.seed(42)
        random.shuffle(self.samples)
        print(f"[FSDADataset] {len(pos_samples)} pos + {len(neg_samples)} neg = {len(self.samples)} total")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        src = cv2.imread(rec["src"])
        enh = cv2.imread(rec["enh"])
        if src is None or enh is None:
            # Return dummy
            return self._dummy()

        enh = align(src, enh)
        H_orig, W_orig = enh.shape[:2]

        # Resize to input_size
        src_r = cv2.resize(src, (self.input_size, self.input_size))
        enh_r = cv2.resize(enh, (self.input_size, self.input_size))

        # Augmentation (train only)
        if self.is_train:
            if random.random() < 0.5:
                src_r = cv2.flip(src_r, 1)
                enh_r = cv2.flip(enh_r, 1)
            # Color jitter on both equally
            if random.random() < 0.3:
                hsv_shift = np.random.uniform(-10, 10, 3).astype(np.float32)
                for img in [src_r, enh_r]:
                    img_f = img.astype(np.float32)
                    img_f += hsv_shift
                    np.clip(img_f, 0, 255, out=img_f)
                    img[:] = img_f.astype(np.uint8)

        # Normalize to [0, 1] -> tensor
        src_t = torch.from_numpy(src_r.transpose(2, 0, 1).astype(np.float32) / 255.0)
        enh_t = torch.from_numpy(enh_r.transpose(2, 0, 1).astype(np.float32) / 255.0)

        # Build targets: list of (cat_id, bbox_xyxy_normalized, severity)
        targets = []
        anns = rec["anns"]
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            sev = max(-5.0, min(0.0, float(lbl.get("严重程度打分", "-2") or "-2")))
            reg = lbl.get("region")
            if reg:
                bxywh = region_to_xywh(reg)
                bxywh = clamp_xywh(bxywh, W_orig, H_orig)
                bxyxy = xywh2xyxy(bxywh)
                # Normalize to [0, 1]
                x1n = bxyxy[0] / W_orig
                y1n = bxyxy[1] / H_orig
                x2n = bxyxy[2] / W_orig
                y2n = bxyxy[3] / H_orig
            else:
                x1n, y1n, x2n, y2n = 0.1, 0.1, 0.9, 0.9
            targets.append([cat_id, x1n, y1n, x2n, y2n, sev])

        if not targets:
            targets = []  # No anomaly

        # Convert targets to tensor
        if targets:
            targets_t = torch.tensor(targets, dtype=torch.float32)  # (N, 6)
        else:
            targets_t = torch.zeros(0, 6, dtype=torch.float32)

        return src_t, enh_t, targets_t

    def _dummy(self):
        s = self.input_size
        return (torch.zeros(3, s, s), torch.zeros(3, s, s),
                torch.zeros(0, 6, dtype=torch.float32))


def collate_fn(batch):
    src_imgs = torch.stack([b[0] for b in batch])
    enh_imgs = torch.stack([b[1] for b in batch])
    targets = [b[2] for b in batch]
    return src_imgs, enh_imgs, targets


# ============================================================================
# Target Assignment (FCOS-style)
# ============================================================================
def assign_targets_to_points(all_points, targets_list, strides, img_size,
                             regress_ranges=((0, 64), (64, 128), (128, 256), (256, 1e8))):
    """
    Assign GT boxes to points across FPN levels.
    targets_list: list of (N_gt, 6) tensors per image [cat, x1n, y1n, x2n, y2n, sev]
    Returns per-image, per-level: cls_targets, reg_targets, sev_targets, pos_mask
    """
    device = all_points[0].device
    batch_cls, batch_reg, batch_sev, batch_pos = [], [], [], []

    for targets in targets_list:
        level_cls, level_reg, level_sev, level_pos = [], [], [], []

        if targets.shape[0] == 0:
            # No GT boxes - all negative
            for pts in all_points:
                n = pts.shape[0]
                level_cls.append(torch.zeros(n, dtype=torch.long, device=device))
                level_reg.append(torch.zeros(n, 4, device=device))
                level_sev.append(torch.zeros(n, device=device))
                level_pos.append(torch.zeros(n, dtype=torch.bool, device=device))
        else:
            targets = targets.to(device)
            gt_cats = targets[:, 0].long()
            gt_boxes = targets[:, 1:5] * img_size  # to pixel coords
            gt_sevs = targets[:, 5]

            for lvl, pts in enumerate(all_points):
                n_pts = pts.shape[0]
                n_gt = gt_boxes.shape[0]

                # Compute LTRB from each point to each GT box
                # pts: (n_pts, 2), gt_boxes: (n_gt, 4) [x1, y1, x2, y2]
                xs = pts[:, 0].unsqueeze(1).expand(n_pts, n_gt)
                ys = pts[:, 1].unsqueeze(1).expand(n_pts, n_gt)

                left   = xs - gt_boxes[:, 0].unsqueeze(0)
                top    = ys - gt_boxes[:, 1].unsqueeze(0)
                right  = gt_boxes[:, 2].unsqueeze(0) - xs
                bottom = gt_boxes[:, 3].unsqueeze(0) - ys

                ltrb = torch.stack([left, top, right, bottom], dim=-1)  # (n_pts, n_gt, 4)
                max_ltrb = ltrb.max(dim=-1).values  # (n_pts, n_gt)

                # Point must be inside GT box
                inside = ltrb.min(dim=-1).values > 0  # (n_pts, n_gt)

                # Regress range constraint
                rng_lo, rng_hi = regress_ranges[lvl]
                in_range = (max_ltrb >= rng_lo) & (max_ltrb < rng_hi)

                valid = inside & in_range  # (n_pts, n_gt)

                # For each point, pick the GT with smallest area
                areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
                areas = areas.unsqueeze(0).expand(n_pts, n_gt)
                areas[~valid] = 1e8

                min_area, gt_idx = areas.min(dim=1)  # (n_pts,)
                pos_mask = min_area < 1e8

                # Gather targets
                cls_tgt = torch.zeros(n_pts, dtype=torch.long, device=device)
                reg_tgt = torch.zeros(n_pts, 4, device=device)
                sev_tgt = torch.zeros(n_pts, device=device)

                if pos_mask.any():
                    pos_idx = torch.where(pos_mask)[0]
                    matched_gt = gt_idx[pos_idx]
                    cls_tgt[pos_idx] = gt_cats[matched_gt] + 1  # +1 because 0 = background
                    reg_tgt[pos_idx] = ltrb[pos_idx, matched_gt]
                    sev_tgt[pos_idx] = gt_sevs[matched_gt]

                level_cls.append(cls_tgt)
                level_reg.append(reg_tgt)
                level_sev.append(sev_tgt)
                level_pos.append(pos_mask)

        batch_cls.append(level_cls)
        batch_reg.append(level_reg)
        batch_sev.append(level_sev)
        batch_pos.append(level_pos)

    return batch_cls, batch_reg, batch_sev, batch_pos


# ============================================================================
# Training Loop
# ============================================================================
def train_fsdanet(model, train_loader, val_loader, device, ckpt_path):
    """Two-phase training."""
    model = model.to(device)
    scaler = torch.amp.GradScaler("cuda")

    best_val_loss = float('inf')

    # ---- Phase 1: Freeze spatial backbone, train freq + CDFM + head ----
    print(f"\n{'='*65}")
    print(f"  Phase 1: Freeze spatial backbone ({FSDA_PHASE1_EP} epochs, lr={FSDA_LR1})")
    print(f"{'='*65}")

    for param in model.spatial_backbone.parameters():
        param.requires_grad = False

    optimizer1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=FSDA_LR1, weight_decay=1e-4)
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=FSDA_PHASE1_EP)

    for epoch in range(1, FSDA_PHASE1_EP + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for src_imgs, enh_imgs, targets_list in tqdm(train_loader, desc=f"P1 Ep{epoch}/{FSDA_PHASE1_EP}"):
            src_imgs = src_imgs.to(device)
            enh_imgs = enh_imgs.to(device)

            optimizer1.zero_grad()
            with torch.amp.autocast("cuda"):
                cls_preds, reg_preds, ctr_preds, sev_preds = model(src_imgs, enh_imgs)

                # Get feature map sizes and points
                featmap_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
                all_points = model.get_points(featmap_sizes, device)

                # Assign targets
                batch_cls, batch_reg, batch_sev, batch_pos = assign_targets_to_points(
                    all_points, targets_list, model.strides, INPUT_SIZE)

                # Compute loss across all levels and batch
                total_cls_loss = torch.tensor(0., device=device)
                total_reg_loss = torch.tensor(0., device=device)
                total_ctr_loss = torch.tensor(0., device=device)
                total_sev_loss = torch.tensor(0., device=device)
                total_pos = 0

                B = src_imgs.shape[0]
                for bi in range(B):
                    for li in range(4):
                        cls_pred = cls_preds[li][bi].permute(1, 2, 0).reshape(-1, NUM_CATS)
                        reg_pred = reg_preds[li][bi].permute(1, 2, 0).reshape(-1, 4)
                        ctr_pred = ctr_preds[li][bi].permute(1, 2, 0).reshape(-1)
                        sev_pred = sev_preds[li][bi].permute(1, 2, 0).reshape(-1)

                        cls_tgt = batch_cls[bi][li]
                        reg_tgt = batch_reg[bi][li]
                        sev_tgt = batch_sev[bi][li]
                        pos_mask = batch_pos[bi][li]

                        # Classification loss (focal): use 0=bg, 1-5=categories
                        # For focal loss, convert to per-class binary
                        num_pts = cls_pred.shape[0]
                        cls_target_oh = torch.zeros(num_pts, NUM_CATS, device=device)
                        pos_cls = cls_tgt[pos_mask] - 1  # back to 0-indexed
                        if pos_cls.numel() > 0:
                            cls_target_oh[pos_mask] = F.one_hot(pos_cls, NUM_CATS).float()

                        cls_loss = sigmoid_focal_loss(cls_pred, cls_target_oh).sum() / max(pos_mask.sum().item(), 1)
                        total_cls_loss = total_cls_loss + cls_loss

                        n_pos = pos_mask.sum().item()
                        total_pos += n_pos

                        if n_pos > 0:
                            # Regression loss (GIoU)
                            pos_reg_pred = reg_pred[pos_mask]
                            pos_reg_tgt = reg_tgt[pos_mask]
                            pos_points = all_points[li][pos_mask]
                            reg_loss = giou_loss(pos_reg_pred, pos_reg_tgt, pos_points)
                            total_reg_loss = total_reg_loss + reg_loss

                            # Centerness loss
                            ctr_tgt = compute_centerness(pos_reg_tgt)
                            ctr_loss = F.binary_cross_entropy_with_logits(
                                ctr_pred[pos_mask], ctr_tgt)
                            total_ctr_loss = total_ctr_loss + ctr_loss

                            # Severity loss
                            sev_loss = F.smooth_l1_loss(
                                sev_pred[pos_mask] * 5.0,  # scale to [-5, 0] range
                                sev_tgt[pos_mask])
                            total_sev_loss = total_sev_loss + sev_loss

                n_levels_batch = B * 4
                loss = (total_cls_loss / n_levels_batch +
                        2.0 * total_reg_loss / max(n_levels_batch, 1) +
                        total_ctr_loss / max(n_levels_batch, 1) +
                        0.5 * total_sev_loss / max(n_levels_batch, 1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer1)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer1)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler1.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        print(f"  [P1 Ep{epoch}] Loss={avg_loss:.4f} Pos={total_pos}")

        # Validate every 5 epochs
        if epoch % 5 == 0 and val_loader is not None:
            val_loss = validate_fsdanet(model, val_loader, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
                print(f"  [P1] Saved best model (val_loss={val_loss:.4f})")

    # ---- Phase 2: Unfreeze last 2 stages of spatial backbone ----
    print(f"\n{'='*65}")
    print(f"  Phase 2: Unfreeze spatial backbone last 2 stages ({FSDA_PHASE2_EP} epochs, lr={FSDA_LR2})")
    print(f"{'='*65}")

    # Unfreeze last 2 stages of MobileNetV2
    # MobileNetV2 features_only has stages 0-4; unfreeze stages 3,4
    stage_names = list(dict(model.spatial_backbone.named_children()).keys())
    n_stages = len(stage_names)
    for name, param in model.spatial_backbone.named_parameters():
        # Unfreeze parameters in the last ~40% of the network
        param.requires_grad = True  # unfreeze all for simplicity in phase 2
    # But re-freeze early stages
    children = list(model.spatial_backbone.children())
    n_children = len(children)
    freeze_until = max(0, n_children - n_children // 3)
    for i, child in enumerate(children):
        if i < freeze_until:
            for p in child.parameters():
                p.requires_grad = False

    optimizer2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=FSDA_LR2, weight_decay=1e-4)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=FSDA_PHASE2_EP)

    for epoch in range(1, FSDA_PHASE2_EP + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for src_imgs, enh_imgs, targets_list in tqdm(train_loader, desc=f"P2 Ep{epoch}/{FSDA_PHASE2_EP}"):
            src_imgs = src_imgs.to(device)
            enh_imgs = enh_imgs.to(device)

            optimizer2.zero_grad()
            with torch.amp.autocast("cuda"):
                cls_preds, reg_preds, ctr_preds, sev_preds = model(src_imgs, enh_imgs)

                featmap_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
                all_points = model.get_points(featmap_sizes, device)

                batch_cls, batch_reg, batch_sev, batch_pos = assign_targets_to_points(
                    all_points, targets_list, model.strides, INPUT_SIZE)

                total_cls_loss = torch.tensor(0., device=device)
                total_reg_loss = torch.tensor(0., device=device)
                total_ctr_loss = torch.tensor(0., device=device)
                total_sev_loss = torch.tensor(0., device=device)
                total_pos = 0

                B = src_imgs.shape[0]
                for bi in range(B):
                    for li in range(4):
                        cls_pred = cls_preds[li][bi].permute(1, 2, 0).reshape(-1, NUM_CATS)
                        reg_pred = reg_preds[li][bi].permute(1, 2, 0).reshape(-1, 4)
                        ctr_pred = ctr_preds[li][bi].permute(1, 2, 0).reshape(-1)
                        sev_pred = sev_preds[li][bi].permute(1, 2, 0).reshape(-1)

                        cls_tgt = batch_cls[bi][li]
                        reg_tgt = batch_reg[bi][li]
                        sev_tgt = batch_sev[bi][li]
                        pos_mask = batch_pos[bi][li]

                        num_pts = cls_pred.shape[0]
                        cls_target_oh = torch.zeros(num_pts, NUM_CATS, device=device)
                        pos_cls = cls_tgt[pos_mask] - 1
                        if pos_cls.numel() > 0:
                            cls_target_oh[pos_mask] = F.one_hot(pos_cls, NUM_CATS).float()

                        cls_loss = sigmoid_focal_loss(cls_pred, cls_target_oh).sum() / max(pos_mask.sum().item(), 1)
                        total_cls_loss = total_cls_loss + cls_loss

                        n_pos = pos_mask.sum().item()
                        total_pos += n_pos

                        if n_pos > 0:
                            pos_reg_pred = reg_pred[pos_mask]
                            pos_reg_tgt = reg_tgt[pos_mask]
                            pos_points = all_points[li][pos_mask]
                            total_reg_loss = total_reg_loss + giou_loss(pos_reg_pred, pos_reg_tgt, pos_points)
                            ctr_tgt = compute_centerness(pos_reg_tgt)
                            total_ctr_loss = total_ctr_loss + F.binary_cross_entropy_with_logits(ctr_pred[pos_mask], ctr_tgt)
                            total_sev_loss = total_sev_loss + F.smooth_l1_loss(sev_pred[pos_mask] * 5.0, sev_tgt[pos_mask])

                n_levels_batch = B * 4
                loss = (total_cls_loss / n_levels_batch +
                        2.0 * total_reg_loss / max(n_levels_batch, 1) +
                        total_ctr_loss / max(n_levels_batch, 1) +
                        0.5 * total_sev_loss / max(n_levels_batch, 1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer2)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler2.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        print(f"  [P2 Ep{epoch}] Loss={avg_loss:.4f} Pos={total_pos}")

        if epoch % 5 == 0 and val_loader is not None:
            val_loss = validate_fsdanet(model, val_loader, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
                print(f"  [P2] Saved best model (val_loss={val_loss:.4f})")

    # Save final if no val
    if not os.path.exists(ckpt_path):
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Saved final model -> {ckpt_path}")

    return model


def sigmoid_focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """Element-wise sigmoid focal loss."""
    p = pred.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    p_t = p * target + (1 - p) * (1 - target)
    loss = ce_loss * ((1 - p_t) ** gamma)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    loss = alpha_t * loss
    return loss


def validate_fsdanet(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for src_imgs, enh_imgs, targets_list in val_loader:
            src_imgs = src_imgs.to(device)
            enh_imgs = enh_imgs.to(device)

            with torch.amp.autocast("cuda"):
                cls_preds, reg_preds, ctr_preds, sev_preds = model(src_imgs, enh_imgs)
                featmap_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
                all_points = model.get_points(featmap_sizes, device)
                batch_cls, batch_reg, batch_sev, batch_pos = assign_targets_to_points(
                    all_points, targets_list, model.strides, INPUT_SIZE)

                total_cls_loss = torch.tensor(0., device=device)
                total_reg_loss = torch.tensor(0., device=device)
                B = src_imgs.shape[0]
                for bi in range(B):
                    for li in range(4):
                        cls_pred = cls_preds[li][bi].permute(1, 2, 0).reshape(-1, NUM_CATS)
                        pos_mask = batch_pos[bi][li]
                        num_pts = cls_pred.shape[0]
                        cls_target_oh = torch.zeros(num_pts, NUM_CATS, device=device)
                        pos_cls = batch_cls[bi][li][pos_mask] - 1
                        if pos_cls.numel() > 0:
                            cls_target_oh[pos_mask] = F.one_hot(pos_cls, NUM_CATS).float()
                        total_cls_loss = total_cls_loss + sigmoid_focal_loss(cls_pred, cls_target_oh).sum() / max(pos_mask.sum().item(), 1)

                loss = total_cls_loss / (B * 4)

            total_loss += loss.item()
            n_batches += 1

    avg = total_loss / max(n_batches, 1)
    print(f"  [Val] Loss={avg:.4f}")
    return avg


# ============================================================================
# FSDANet Inference
# ============================================================================
class FSDANetDetector:
    def __init__(self, model, device, conf_thresh=0.15, nms_thresh=0.5):
        self.model = model.to(device).eval()
        self.device = device
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

    def detect(self, src_bgr, enh_bgr):
        """
        Returns: bxs (list of [x1n,y1n,x2n,y2n]), scores, labels, severities
        All in normalized [0,1] coordinates.
        """
        H_orig, W_orig = enh_bgr.shape[:2]
        enh_a = align(src_bgr, enh_bgr)

        src_r = cv2.resize(src_bgr, (INPUT_SIZE, INPUT_SIZE))
        enh_r = cv2.resize(enh_a, (INPUT_SIZE, INPUT_SIZE))

        src_t = torch.from_numpy(src_r.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(self.device)
        enh_t = torch.from_numpy(enh_r.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(self.device)

        with torch.no_grad(), torch.amp.autocast("cuda"):
            cls_preds, reg_preds, ctr_preds, sev_preds = self.model(src_t, enh_t)

        # Decode predictions
        all_boxes = []
        all_scores = []
        all_labels = []
        all_sevs = []

        featmap_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
        all_points = self.model.get_points(featmap_sizes, self.device)

        for li in range(4):
            cls_pred = cls_preds[li][0].permute(1, 2, 0).reshape(-1, NUM_CATS).sigmoid()
            reg_pred = reg_preds[li][0].permute(1, 2, 0).reshape(-1, 4)
            ctr_pred = ctr_preds[li][0].permute(1, 2, 0).reshape(-1).sigmoid()
            sev_pred = sev_preds[li][0].permute(1, 2, 0).reshape(-1)
            points = all_points[li]

            # Score = cls_score * centerness
            scores = cls_pred * ctr_pred.unsqueeze(1)

            for cat_id in range(NUM_CATS):
                cat_scores = scores[:, cat_id]
                mask = cat_scores > self.conf_thresh
                if not mask.any():
                    continue

                cat_sc = cat_scores[mask]
                cat_reg = reg_pred[mask]
                cat_pts = points[mask]
                cat_sev = sev_pred[mask]

                # Convert LTRB to xyxy
                x1 = (cat_pts[:, 0] - cat_reg[:, 0]) / INPUT_SIZE
                y1 = (cat_pts[:, 1] - cat_reg[:, 1]) / INPUT_SIZE
                x2 = (cat_pts[:, 0] + cat_reg[:, 2]) / INPUT_SIZE
                y2 = (cat_pts[:, 1] + cat_reg[:, 3]) / INPUT_SIZE

                # Clamp
                x1 = x1.clamp(0, 1); y1 = y1.clamp(0, 1)
                x2 = x2.clamp(0, 1); y2 = y2.clamp(0, 1)

                boxes = torch.stack([x1, y1, x2, y2], dim=1)

                # NMS per category
                keep = self._nms(boxes, cat_sc, self.nms_thresh)
                for k in keep:
                    all_boxes.append(boxes[k].cpu().numpy().tolist())
                    all_scores.append(float(cat_sc[k].cpu()))
                    all_labels.append(float(cat_id))
                    all_sevs.append(float(cat_sev[k].cpu()) * 5.0)  # scale back

        return all_boxes, all_scores, all_labels, all_sevs

    @staticmethod
    def _nms(boxes, scores, thresh):
        if boxes.shape[0] == 0:
            return []
        x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort(descending=True)

        keep = []
        while order.numel() > 0:
            i = order[0].item()
            keep.append(i)
            if order.numel() == 1:
                break
            xx1 = torch.max(x1[order[1:]], x1[i])
            yy1 = torch.max(y1[order[1:]], y1[i])
            xx2 = torch.min(x2[order[1:]], x2[i])
            yy2 = torch.min(y2[order[1:]], y2[i])
            inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
            iou_val = inter / (areas[order[1:]] + areas[i] - inter + 1e-7)
            mask = iou_val <= thresh
            order = order[1:][mask]

        return keep[:MAX_BBOXES]


# ============================================================================
# Face Detector
# ============================================================================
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


# ============================================================================
# DiffAnalyzer (CV baseline, same as exp004)
# ============================================================================
class DiffAnalyzer:
    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"]*0.6 + (1-st["ssim"])*30.0*0.4
        return (st["mean_diff"] > CV_DIFF_THRESH or st["ssim"] < CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh = align(src, enh); H,W = src.shape[:2]
        x1,y1,x2,y2 = int(bbox_xyxy[0]),int(bbox_xyxy[1]),int(bbox_xyxy[2]),int(bbox_xyxy[3])
        x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(W,x2),min(H,y2)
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
        enh=align(src,enh); H,W=src.shape[:2]
        fx1,fy1,fx2,fy2=(int(v) for v in face_xyxy)
        fx1,fy1=max(0,fx1),max(0,fy1); fx2,fy2=min(W,fx2),min(H,fy2)
        if fx2-fx1<16 or fy2-fy1<16: return []
        sf=src[fy1:fy2,fx1:fx2]; ef=enh[fy1:fy2,fx1:fx2]
        sl=cv2.cvtColor(sf,cv2.COLOR_BGR2LAB).astype(np.float32)
        el=cv2.cvtColor(ef,cv2.COLOR_BGR2LAB).astype(np.float32)
        diff=np.abs(sl-el).mean(axis=2); ds=cv2.GaussianBlur(diff,(21,21),0)
        mu,sg_v=ds.mean(),ds.std()
        binary=(ds>max(mu+sg_v,CV_DIFF_THRESH)).astype(np.uint8)
        k=np.ones((13,13),np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,k)
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,k)
        num,labels_m,stats,_=cv2.connectedComponentsWithStats(binary)
        regs=[]
        for i in range(1,num):
            area=int(stats[i,cv2.CC_STAT_AREA])
            if area<min_area: continue
            cx1=int(stats[i,cv2.CC_STAT_LEFT])+fx1; cy1=int(stats[i,cv2.CC_STAT_TOP])+fy1
            cw=int(stats[i,cv2.CC_STAT_WIDTH]); ch=int(stats[i,cv2.CC_STAT_HEIGHT])
            md=float(diff[labels_m==i].mean())
            regs.append(dict(bbox_xyxy=[float(cx1),float(cy1),float(cx1+cw),float(cy1+ch)],mean_diff=md,area=area))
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
        if not st["valid"]: return np.zeros(8, np.float32)
        return np.array([min(st["mean_diff"]/60.,1.), max(0.,1.-st["ssim"]),
            min(st["color_diff"]/30.,1.), min(abs(math.log(max(st["tex_ratio"],1e-3)))/2.,1.),
            min(st["lum_diff"]/50.,1.), min(st["lap_diff"]/60.,1.),
            min(st["mean_diff"]/30.,1.), float(st["ssim"]<0.80)], np.float32)


# ============================================================================
# Severity Estimator
# ============================================================================
class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64,32), nn.ReLU(), nn.Linear(32,1))
    def forward(self, x): return self.net(x).squeeze(-1)

class SeverityEstimator:
    def __init__(self):
        self.mlp = SeverityMLP().to(DEVICE); self.iso = None; self.fitted = False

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
        except: self.iso = None
        self.fitted = True
        print(f"[SevEst] Final MAE={float(np.abs(self._predict_np(feats)-labels).mean()):.4f}")

    def _predict_np(self, feats):
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        with torch.no_grad(): raw = self.mlp(X).cpu().numpy()
        if self.iso: raw = self.iso.predict(raw.reshape(-1,1))
        return np.clip(raw, -5., 0.)

    def from_cv(self, st):
        if not self.fitted:
            f = DiffAnalyzer.features(st)
            return float(max(-5., -5.*(f*np.array([0.35,0.30,0.20,0.15,0,0,0,0])).sum()))
        return float(self._predict_np(DiffAnalyzer.features(st).reshape(1,-1))[0])

    def fuse(self, cv_sev, fsda_sev=None):
        if fsda_sev is None: return cv_sev
        return float(max(-5., min(0., 0.40*cv_sev + 0.60*fsda_sev)))


def collect_sev_data(csv_path, src_dir, enh_dir, diff_an, face_det, max_n=2000):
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
            st = diff_an.region_stats(src, enh_r, bbox_xyxy)
            if not st["valid"]: continue
            feats.append(DiffAnalyzer.features(st))
            targets.append(max(-5., min(0., sev)))
    if not feats: return np.zeros((0,8), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, np.float32)


# ============================================================================
# YOLO (enhanced-only, not side-by-side -- key insight from spec)
# ============================================================================
def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det,
                       split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """Build YOLO dataset using enhanced-only images (not side-by-side)."""
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0

    pos_oids = [oid for oid, anns in labels.items() if anns]
    neg_oids = [oid for oid, anns in labels.items() if not anns]

    random.seed(42); random.shuffle(neg_oids)
    max_neg = int(len(pos_oids) * neg_ratio / (1 - neg_ratio + 1e-6))
    neg_oids = neg_oids[:max_neg]

    selected = pos_oids + neg_oids
    print(f"[YOLO {split}] {len(pos_oids)} positive + {len(neg_oids)} negative = {len(selected)} total")

    for oid in tqdm(selected, desc=f"YOLO {split}"):
        anns = labels.get(oid, [])
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not enh_path: skipped += 1; continue
        enh = load_bgr(enh_path)
        if enh is None: skipped += 1; continue
        H, W = enh.shape[:2]

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])

        anns = deduplicate_annotations(anns)
        yolo_lines = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            region = lbl.get("region")
            if region:
                bxywh = region_to_xywh(region)
                bxywh = clamp_xywh(bxywh, W, H)
            else:
                face_xyxy = face_det.best_xyxy(enh) or face_det.heuristic(H, W)
                bxywh = list(xyxy2xywh(face_xyxy))
                bxywh = clamp_xywh(bxywh, W, H)

            cx = (bxywh[0] + bxywh[2]/2) / W
            cy = (bxywh[1] + bxywh[3]/2) / H
            nw = bxywh[2] / W
            nh = bxywh[3] / H
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(str(lbl_dir/f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()), "train": "train/images", "val": "val/images",
           "nc": NUM_CATS, "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir)/"data.yaml")
    with open(p, "w") as f: yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8m @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs ...")
    model = YOLO("yolov8m.pt")  # Medium model (faster than x, still good)
    model.train(
        data=yaml_path,
        epochs=YOLO_EPOCHS,
        imgsz=YOLO_IMGSZ,
        batch=YOLO_BATCH,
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
        name="yolo_run",
        exist_ok=True,
        patience=YOLO_PATIENCE,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/yolo_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[YOLO] Saved -> {ckpt_path}")
    return ckpt_path


class YOLODetector:
    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO] Loaded from {ckpt}")

    def detect(self, enh_bgr, conf=YOLO_CONF_FLOOR):
        """Detect on enhanced-only image."""
        H, W = enh_bgr.shape[:2]
        res = self.model(enh_bgr, conf=conf, verbose=False)[0]
        bxs, scs, lbs = [], [], []
        for box in res.boxes:
            x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
            sc = float(box.conf[0]); lb = int(box.cls[0])
            x1 = max(0., float(x1)); y1 = max(0., float(y1))
            x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
            if x2-x1 < 4 or y2-y1 < 4: continue
            bxs.append([x1/W, y1/H, x2/W, y2/H])
            scs.append(sc)
            lbs.append(float(lb))
        return bxs, scs, lbs


# ============================================================================
# WBF Fusion
# ============================================================================
def wbf_fuse(boxes_list, scores_list, labels_list, W, H):
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except:
        return []
    valid = [(b,s,l) for b,s,l in zip(boxes_list, scores_list, labels_list) if b]
    if not valid: return []
    bx, sc, lb = zip(*valid)
    wts = WBF_WEIGHTS[:len(bx)]
    fb, fs, fl = weighted_boxes_fusion(list(bx), list(sc), list(lb),
                                       weights=wts, iou_thr=WBF_IOU_THRESH,
                                       skip_box_thr=WBF_SKIP_BOX)
    results = []
    for box, score, label in zip(fb, fs, fl):
        x1,y1,x2,y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        results.append(dict(
            bbox_xywh=clamp_xywh([x1, y1, x2-x1, y2-y1], W, H),
            score=float(score),
            category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ============================================================================
# Master Pipeline
# ============================================================================
class MasterPipeline:
    def __init__(self, fsda_det, yolo_det, face_det, diff_an, sev_est):
        self.fsda = fsda_det
        self.yolo = yolo_det
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0,
                     bboxes=[], category_ids=[], scores=[], severities=[])

        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: return empty
        H, W = enh.shape[:2]
        enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # 1. FSDANet detection
        try:
            f_bxs, f_scs, f_lbs, f_sevs = self.fsda.detect(src, enh_r)
        except:
            f_bxs, f_scs, f_lbs, f_sevs = [], [], [], []

        # 2. YOLO detection (enhanced-only)
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(enh_r)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # 3. CV diff detection
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # Determine anomaly
        has_anomaly = bool(f_bxs) or bool(y_bxs) or (cv_anom and cv_score > CV_DIFF_THRESH)
        if not has_anomaly:
            return empty

        # 3-way WBF fusion
        fused = wbf_fuse(
            [f_bxs, y_bxs, c_bxs],
            [f_scs, y_scs, c_scs],
            [f_lbs, y_lbs, c_lbs],
            W, H)

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(
                bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                score=0.35,
                category_id=self.diff_an.heuristic_cat(st))]

        result = {**empty, "anomaly_status": 1}

        # Build severity lookup from FSDANet
        fsda_sev_map = {}
        for i, bx in enumerate(f_bxs):
            if i < len(f_sevs):
                key = (round(bx[0], 3), round(bx[1], 3))
                fsda_sev_map[key] = f_sevs[i]

        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Try to find matching FSDANet severity
            bx_key = (round(bxywh[0]/W, 3), round(bxywh[1]/H, 3))
            fsda_sev = fsda_sev_map.get(bx_key)
            severity = self.sev_est.fuse(cv_sev, fsda_sev)

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ============================================================================
# Evaluation
# ============================================================================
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
        if pr==1 and gt==1: TP += 1
        elif pr==1 and gt==0: FP += 1
        elif pr==0 and gt==1: FN += 1
    p = TP/(TP+FP+1e-9); r = TP/(TP+FN+1e-9); f1 = 2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "="*65)
    print("  EXP013 -- FSDANet: Frequency-Spatial Dual-branch Anomaly Network")
    print("  Novelty: DCT frequency bands + spatial diff + cross-domain fusion")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ---- Phase 1: Train severity estimator ----
    if os.path.exists(TRAIN_CSV):
        print("\n[Phase 1] Training severity estimator ...")
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ---- Phase 2: Train FSDANet ----
    if os.path.exists(TRAIN_CSV):
        print("\n[Phase 2] Training FSDANet ...")
        train_ds = FSDADataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                               input_size=INPUT_SIZE, is_train=True,
                               pos_ratio=0.6, max_samples=6000)
        train_loader = DataLoader(train_ds, batch_size=FSDA_BATCH, shuffle=True,
                                  num_workers=4, pin_memory=True, collate_fn=collate_fn,
                                  drop_last=True)

        val_loader = None
        if os.path.exists(VAL_CSV):
            val_ds = FSDADataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                 input_size=INPUT_SIZE, is_train=False)
            val_loader = DataLoader(val_ds, batch_size=FSDA_BATCH, shuffle=False,
                                    num_workers=4, pin_memory=True, collate_fn=collate_fn)

        model = FSDANet(num_classes=NUM_CATS, pretrained=True)
        model = train_fsdanet(model, train_loader, val_loader, DEVICE, FSDA_CKPT)
        del train_loader, val_loader
        torch.cuda.empty_cache()

    # ---- Phase 3: Train YOLO (enhanced-only) ----
    if os.path.exists(TRAIN_CSV):
        print("\n[Phase 3] Training YOLOv8m ...")
        build_yolo_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                           YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                               YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    # ---- Phase 4: Inference ----
    print("\n[Phase 4] Building inference pipeline ...")

    # Load FSDANet
    fsda_model = FSDANet(num_classes=NUM_CATS, pretrained=False)
    if os.path.exists(FSDA_CKPT):
        fsda_model.load_state_dict(torch.load(FSDA_CKPT, map_location=DEVICE, weights_only=True))
        print(f"[FSDANet] Loaded from {FSDA_CKPT}")
    else:
        print("[FSDANet] WARNING: No checkpoint found, using random init")
    fsda_det = FSDANetDetector(fsda_model, DEVICE, conf_thresh=0.15)

    # Load YOLO
    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"
    yolo_det = YOLODetector(yolo_ckpt)

    # Build pipeline
    pipeline = MasterPipeline(fsda_det, yolo_det, face_det, diff_an, sev_est)

    # Validate
    evaluate(pipeline, max_n=80)

    # Test inference
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions, errors = [], 0
    for oid in tqdm(test_oids, desc="Test"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png","_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception as e:
            pred = dict(object_id=oid, anomaly_status=0,
                        bboxes=[], category_ids=[], scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    # Save predictions
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP013 FSDANet")
    print(f"  Anomaly: {n_anom}/{len(predictions)}  Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
