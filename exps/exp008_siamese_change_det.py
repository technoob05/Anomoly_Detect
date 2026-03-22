#!/usr/bin/env python3
"""
+=========================================================================+
|  EXP008 -- SiamFaceCD: Siamese Change Detection for Face Anomaly       |
|  NTIRE CVPR 2026  |  Kaggle H100                                       |
+=========================================================================+
|  NOVELTY: Treat face enhancement anomaly as a CHANGE DETECTION problem  |
|  (inspired by remote sensing CD). A shared EfficientNet-B4 backbone     |
|  extracts multi-scale features from both source and enhanced images.    |
|  A Temporal Interaction Module (TIM) captures per-scale change cues     |
|  via difference, product, and self-attention. A Change-Aware FPN fuses  |
|  these into multi-scale change maps. FCOS-style anchor-free heads       |
|  predict bboxes, categories, centerness, change masks, and severity.    |
|  A Face-Prior Module uses InsightFace to create a Gaussian attention    |
|  mask that focuses detection on face regions.                           |
|                                                                         |
|  Inference ensembles SiamFaceCD + YOLOv8m + CV diff via WBF.           |
+=========================================================================+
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from skimage.metrics import structural_similarity as ssim
from sklearn.isotonic import IsotonicRegression

import timm
import albumentations as A

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"{'='*65}\n")

# ============================================================================
# Paths & Constants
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
SIAM_CKPT     = f"{WORK_DIR}/siamfacecd_best.pt"
YOLO_DATA_DIR = f"{WORK_DIR}/yolo_dataset"
YOLO_CKPT     = f"{WORK_DIR}/yolo_best.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# SiamFaceCD hyperparams
SIAM_IMG_SIZE   = 384
SIAM_BATCH      = 4
SIAM_PHASE1_EP  = 25
SIAM_PHASE2_EP  = 25
SIAM_PHASE1_LR  = 2e-3
SIAM_PHASE2_LR  = 5e-5
NUM_FPN_CHANNELS = 256

# YOLO backup
YOLO_EPOCHS   = 60
YOLO_IMGSZ    = 640
YOLO_BATCH    = 16
YOLO_PATIENCE = 20

# Ensemble
WBF_WEIGHTS    = [0.55, 0.25, 0.20]   # siamfacecd, yolo, cv
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05
MAX_BBOXES     = 10
CV_DIFF_THRESH = 4.0
CV_SSIM_THRESH = 0.92

CAT_CN2ID = {"错误生成模糊人像":0, "结构失真":1, "面部伪影":2, "面部纹理异常":3, "面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation", 1:"Structural Distortion",
             2:"Facial Artifacts", 3:"Facial Texture Abnormalities", 4:"Facial Color Difference"}
NUM_CATS = 5

# FCOS strides for each FPN level
FCOS_STRIDES = [8, 16, 32, 64, 128]
# Object size ranges per FPN level (min_size, max_size)
FCOS_RANGES = [(-1, 64), (64, 128), (128, 256), (256, 512), (512, 1e8)]

# ============================================================================
# Data Utilities (reused from baseline)
# ============================================================================
def parse_label_info(s):
    if not s or not s.strip(): return []
    try: return ast.literal_eval(s)
    except: return []

def load_csv(p):
    r = {}
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r[row["object_id"].strip()] = parse_label_info(row.get("label_info", ""))
    return r

def region_to_xywh(region):
    tl, br = region["tl"], region["br"]
    return [float(min(tl["x"], br["x"])), float(min(tl["y"], br["y"])),
            float(abs(br["x"] - tl["x"])), float(abs(br["y"] - tl["y"]))]

def cn2id(cn):
    if cn in CAT_CN2ID: return CAT_CN2ID[cn]
    for k, v in CAT_CN2ID.items():
        if k in cn or cn in k: return v
    return 1

def find_img(d, oid, sfxs=("_src.png", "_enh.png")):
    for s in sfxs:
        p = os.path.join(d, f"{oid}{s}")
        if os.path.exists(p): return p
    return None

def load_bgr(p):
    if not p or not os.path.exists(p): return None
    return cv2.imread(p)

def get_test_oids(d):
    return sorted(Path(f).stem.replace("_src", "") for f in glob.glob(os.path.join(d, "*_src.png")))

def xywh2xyxy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
def xyxy2xywh(b): return [b[0], b[1], b[2]-b[0], b[3]-b[1]]

def clamp_xywh(b, W, H):
    x, y, w, h = b
    x = max(0., min(float(x), W-1)); y = max(0., min(float(y), H-1))
    w = max(1., min(float(w), W-x)); h = max(1., min(float(h), H-y))
    return [x, y, w, h]

def clamp_xyxy(b, W, H):
    return [max(0., min(b[0], W)), max(0., min(b[1], H)),
            max(0., min(b[2], W)), max(0., min(b[3], H))]

def align(src, enh):
    if src.shape[:2] != enh.shape[:2]:
        return cv2.resize(enh, (src.shape[1], src.shape[0]))
    return enh

def deduplicate_annotations(anns):
    if not anns or len(anns) <= 1: return anns
    seen = set(); unique = []
    for ann in anns:
        lbl = ann.get("label", {}); reg = lbl.get("region")
        if reg:
            key = (round(reg["tl"]["x"], 1), round(reg["tl"]["y"], 1),
                   round(reg["br"]["x"], 1), round(reg["br"]["y"], 1),
                   lbl.get("画质问题", ""))
            if key not in seen: seen.add(key); unique.append(ann)
        else: unique.append(ann)
    return unique


# ============================================================================
# Face Detector (InsightFace)
# ============================================================================
class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print("[FaceDetector] Ready.")

    def best_xyxy(self, bgr, expand=0.12):
        faces = self.app.get(bgr)
        if not faces: return None
        faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
        x1, y1, x2, y2 = map(float, faces[0].bbox)
        H, W = bgr.shape[:2]; bw, bh = x2-x1, y2-y1
        return [max(0, x1-bw*expand), max(0, y1-bh*expand),
                min(W, x2+bw*expand), min(H, y2+bh*expand)]

    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]

    def get_gaussian_mask(self, bgr, out_size):
        """Create a 2D Gaussian attention mask centered on the face."""
        H, W = bgr.shape[:2]
        face_xy = self.best_xyxy(bgr)
        if face_xy is None:
            face_xy = self.heuristic(H, W)
        fx1, fy1, fx2, fy2 = face_xy
        cx = (fx1 + fx2) / 2.0 / W
        cy = (fy1 + fy2) / 2.0 / H
        sx = (fx2 - fx1) / W * 0.8
        sy = (fy2 - fy1) / H * 0.8
        # Create gaussian
        oH, oW = out_size
        yy = torch.linspace(0, 1, oH)
        xx = torch.linspace(0, 1, oW)
        yg, xg = torch.meshgrid(yy, xx, indexing='ij')
        gauss = torch.exp(-((xg - cx)**2 / (2 * max(sx, 0.1)**2) +
                            (yg - cy)**2 / (2 * max(sy, 0.1)**2)))
        gauss = gauss / (gauss.max() + 1e-8)
        gauss = gauss * 0.8 + 0.2  # floor at 0.2 so we don't completely zero out non-face
        return gauss  # [oH, oW]


# ============================================================================
# Diff Analyzer (CV-based backup)
# ============================================================================
class DiffAnalyzer:
    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"] * 0.6 + (1 - st["ssim"]) * 30.0 * 0.4
        return (st["mean_diff"] > CV_DIFF_THRESH or st["ssim"] < CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh = align(src, enh); H, W = src.shape[:2]
        x1, y1, x2, y2 = int(bbox_xyxy[0]), int(bbox_xyxy[1]), int(bbox_xyxy[2]), int(bbox_xyxy[3])
        x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1+4 or y2 <= y1+4: return {"valid": False}
        s = src[y1:y2, x1:x2]; e = enh[y1:y2, x1:x2]
        sl = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(e, cv2.COLOR_BGR2LAB).astype(np.float32)
        dl = np.abs(sl - el)
        cd = float(np.sqrt(dl[:, :, 1]**2 + dl[:, :, 2]**2).mean())
        ld = float(dl[:, :, 0].mean()); md = (ld + cd) / 2
        sg = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY); eg = cv2.cvtColor(e, cv2.COLOR_BGR2GRAY)
        win = max(3, min(7, min(sg.shape) - (1 - min(sg.shape) % 2)))
        ss = float(ssim(sg, eg, win_size=win, data_range=255)) if min(sg.shape) >= 7 else 1.0
        sv, ev = float(np.var(sg)), float(np.var(eg)); tr = ev / (sv + 1e-6)
        sl2 = cv2.Laplacian(sg, cv2.CV_32F); el2 = cv2.Laplacian(eg, cv2.CV_32F)
        lp = float(np.abs(sl2 - el2).mean())
        return dict(valid=True, mean_diff=float(md), lum_diff=ld, color_diff=cd,
                    ssim=ss, tex_ratio=tr, lap_diff=lp)

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=80):
        enh = align(src, enh); H, W = src.shape[:2]
        fx1, fy1, fx2, fy2 = (int(v) for v in face_xyxy)
        fx1, fy1 = max(0, fx1), max(0, fy1); fx2, fy2 = min(W, fx2), min(H, fy2)
        if fx2 - fx1 < 16 or fy2 - fy1 < 16: return []
        sf = src[fy1:fy2, fx1:fx2]; ef = enh[fy1:fy2, fx1:fx2]
        sl = cv2.cvtColor(sf, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(ef, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.abs(sl - el).mean(axis=2); ds = cv2.GaussianBlur(diff, (21, 21), 0)
        mu, sg = ds.mean(), ds.std()
        binary = (ds > max(mu + sg, CV_DIFF_THRESH)).astype(np.uint8)
        k = np.ones((13, 13), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
        num, labels_m, stats, _ = cv2.connectedComponentsWithStats(binary)
        regs = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area: continue
            cx1 = int(stats[i, cv2.CC_STAT_LEFT]) + fx1
            cy1 = int(stats[i, cv2.CC_STAT_TOP]) + fy1
            cw = int(stats[i, cv2.CC_STAT_WIDTH]); ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            md = float(diff[labels_m == i].mean())
            regs.append(dict(bbox_xyxy=[float(cx1), float(cy1), float(cx1+cw), float(cy1+ch)],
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
        return np.array([min(st["mean_diff"]/60., 1.), max(0., 1.-st["ssim"]),
            min(st["color_diff"]/30., 1.), min(abs(math.log(max(st["tex_ratio"], 1e-3)))/2., 1.),
            min(st["lum_diff"]/50., 1.), min(st["lap_diff"]/60., 1.),
            min(st["mean_diff"]/30., 1.), float(st["ssim"] < 0.80)], np.float32)


# ============================================================================
# Severity Estimator (MLP + Isotonic)
# ============================================================================
class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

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
        with torch.no_grad(): raw = self.mlp(X).cpu().numpy()
        try:
            self.iso = IsotonicRegression(out_of_bounds="clip")
            self.iso.fit(raw.reshape(-1, 1), labels)
        except: self.iso = None
        self.fitted = True
        print(f"[SevEst] Final MAE={float(np.abs(self._predict_np(feats) - labels).mean()):.4f}")

    def _predict_np(self, feats):
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        with torch.no_grad(): raw = self.mlp(X).cpu().numpy()
        if self.iso: raw = self.iso.predict(raw.reshape(-1, 1))
        return np.clip(raw, -5., 0.)

    def from_cv(self, st):
        if not self.fitted:
            f = DiffAnalyzer.features(st)
            return float(max(-5., -5. * (f * np.array([0.35, 0.30, 0.20, 0.15, 0, 0, 0, 0])).sum()))
        return float(self._predict_np(DiffAnalyzer.features(st).reshape(1, -1))[0])

    def fuse(self, cv_sev, other_sev=None):
        if other_sev is None: return cv_sev
        return float(max(-5., min(0., 0.4 * cv_sev + 0.6 * other_sev)))

def collect_sev_data(csv_path, src_dir, enh_dir, diff_an, face_det, max_n=2000):
    labels = load_csv(csv_path); feats, targets = [], []
    for oid, anns in tqdm(list(labels.items())[:max_n], desc="SevData"):
        if not anns: continue
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png", "_src.png"))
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
            feats.append(DiffAnalyzer.features(st))
            targets.append(max(-5., min(0., sev)))
    if not feats: return np.zeros((0, 8), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, np.float32)


# ============================================================================
# SiamFaceCD: Siamese Change Detection Network
# ============================================================================

class TemporalInteractionModule(nn.Module):
    """
    Temporal Interaction Module (TIM) for one scale.
    Input: F_src [B, C, H, W], F_enh [B, C, H, W]
    Output: change features [B, C_out, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Concatenate: [F_enh, F_src, D, P] -> 4*in_channels
        self.reduce = nn.Sequential(
            nn.Conv2d(4 * in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # Lightweight self-attention: 1x1 convs for Q, K, V
        self.q = nn.Conv2d(out_channels, out_channels // 4, 1)
        self.k = nn.Conv2d(out_channels, out_channels // 4, 1)
        self.v = nn.Conv2d(out_channels, out_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, f_src, f_enh):
        D = f_enh - f_src          # difference
        P = f_enh * f_src          # element-wise product
        cat = torch.cat([f_enh, f_src, D, P], dim=1)
        x = self.reduce(cat)       # [B, C_out, H, W]

        B, C, H, W = x.shape
        # Self-attention (spatial)
        # Downsample spatial for memory efficiency if large
        if H * W > 1024:
            # Pool to reduce spatial
            scale = int(math.ceil(math.sqrt(H * W / 1024)))
            x_small = F.adaptive_avg_pool2d(x, (max(1, H // scale), max(1, W // scale)))
        else:
            x_small = x
            scale = 1

        Bs, Cs, Hs, Ws = x_small.shape
        q = self.q(x_small).view(B, -1, Hs * Ws)           # [B, C//4, N]
        k = self.k(x_small).view(B, -1, Hs * Ws)           # [B, C//4, N]
        v = self.v(x_small).view(B, -1, Hs * Ws)           # [B, C, N]

        attn = torch.bmm(q.permute(0, 2, 1), k)             # [B, N, N]
        attn = F.softmax(attn / (q.shape[1] ** 0.5), dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1))           # [B, C, N]
        out = out.view(B, C, Hs, Ws)

        if scale > 1:
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        x = x + self.gamma * out
        x = self.norm(x)
        return x


class ChangeAwareFPN(nn.Module):
    """FPN that takes TIM outputs at multiple scales and produces multi-scale features."""
    def __init__(self, in_channels_list, out_channels=NUM_FPN_CHANNELS):
        super().__init__()
        self.num_levels = len(in_channels_list)
        # Lateral connections (1x1 conv to reduce to out_channels)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels_list
        ])
        # Top-down smooth convs
        self.smooth_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ) for _ in in_channels_list
        ])
        # Extra levels (P6, P7 from P5 via strided conv) if we need 5 levels from fewer backbone levels
        # EfficientNet-B4 gives 5 feature levels, so we use all 5

    def forward(self, features):
        """features: list of [B, C_i, H_i, W_i] from TIM, ordered C1..C5 (high-res to low-res)"""
        # Lateral
        laterals = [l(f) for l, f in zip(self.lateral_convs, features)]

        # Top-down path
        for i in range(self.num_levels - 2, -1, -1):
            h, w = laterals[i].shape[2:]
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i+1], size=(h, w), mode='bilinear', align_corners=False)

        # Smooth
        outs = [s(l) for s, l in zip(self.smooth_convs, laterals)]
        return outs


class FCOSHead(nn.Module):
    """FCOS-style detection head with multi-task outputs."""
    def __init__(self, in_channels=NUM_FPN_CHANNELS, num_classes=NUM_CATS):
        super().__init__()
        self.num_classes = num_classes

        # Shared classification tower
        cls_tower = []
        for _ in range(4):
            cls_tower.append(nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False))
            cls_tower.append(nn.GroupNorm(32, in_channels))
            cls_tower.append(nn.ReLU(inplace=True))
        self.cls_tower = nn.Sequential(*cls_tower)

        # Shared regression tower
        reg_tower = []
        for _ in range(4):
            reg_tower.append(nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False))
            reg_tower.append(nn.GroupNorm(32, in_channels))
            reg_tower.append(nn.ReLU(inplace=True))
        self.reg_tower = nn.Sequential(*reg_tower)

        # Output heads
        self.cls_out = nn.Conv2d(in_channels, num_classes, 3, padding=1)
        self.bbox_out = nn.Conv2d(in_channels, 4, 3, padding=1)        # LTRB
        self.center_out = nn.Conv2d(in_channels, 1, 3, padding=1)
        self.change_out = nn.Conv2d(in_channels, 1, 3, padding=1)      # binary change map
        self.severity_out = nn.Conv2d(in_channels, 1, 3, padding=1)    # severity regression

        # Learnable scale per FPN level for bbox regression
        self.scales = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(5)])

        # Init bias for classification (focal loss)
        prior = 0.01
        nn.init.constant_(self.cls_out.bias, -math.log((1 - prior) / prior))

    def forward(self, features):
        """
        features: list of FPN outputs [B, C, Hi, Wi]
        Returns per-level predictions.
        """
        all_cls, all_bbox, all_center, all_change, all_severity = [], [], [], [], []
        for i, feat in enumerate(features):
            cls_feat = self.cls_tower(feat)
            reg_feat = self.reg_tower(feat)

            cls_pred = self.cls_out(cls_feat)           # [B, num_cls, H, W]
            bbox_pred = self.bbox_out(reg_feat)         # [B, 4, H, W]
            bbox_pred = F.relu(bbox_pred) * self.scales[i]
            center_pred = self.center_out(reg_feat)     # [B, 1, H, W]
            change_pred = self.change_out(cls_feat)     # [B, 1, H, W]
            severity_pred = self.severity_out(reg_feat) # [B, 1, H, W]

            all_cls.append(cls_pred)
            all_bbox.append(bbox_pred)
            all_center.append(center_pred)
            all_change.append(change_pred)
            all_severity.append(severity_pred)

        return all_cls, all_bbox, all_center, all_change, all_severity


class SiamFaceCD(nn.Module):
    """
    Siamese Face Change Detector.
    Shared EfficientNet-B4 backbone -> TIM at each scale -> Change-Aware FPN -> FCOS heads.
    """
    def __init__(self):
        super().__init__()
        # Shared backbone: EfficientNet-B4 with feature extraction at 5 scales
        self.backbone = timm.create_model('efficientnet_b4', pretrained=True, features_only=True)
        feat_info = self.backbone.feature_info
        self.feat_channels = [info['num_chs'] for info in feat_info]
        # e.g. EfficientNet-B4: [24, 32, 56, 160, 448] (approximate)

        # TIM at each scale
        self.tims = nn.ModuleList([
            TemporalInteractionModule(c, c) for c in self.feat_channels
        ])

        # Change-Aware FPN
        self.fpn = ChangeAwareFPN(self.feat_channels, NUM_FPN_CHANNELS)

        # FCOS head
        self.head = FCOSHead(NUM_FPN_CHANNELS, NUM_CATS)

    def extract_features(self, x):
        """Extract multi-scale features from backbone."""
        return self.backbone(x)

    def forward(self, src_img, enh_img, face_masks=None):
        """
        src_img: [B, 3, H, W]
        enh_img: [B, 3, H, W]
        face_masks: optional list of [B, 1, Hi, Wi] per FPN level
        Returns: (cls, bbox, center, change, severity) predictions per level
        """
        # Shared backbone
        src_feats = self.extract_features(src_img)  # list of 5 scales
        enh_feats = self.extract_features(enh_img)

        # TIM at each scale
        change_feats = []
        for i, tim in enumerate(self.tims):
            cf = tim(src_feats[i], enh_feats[i])
            change_feats.append(cf)

        # FPN
        fpn_feats = self.fpn(change_feats)

        # Apply face attention mask if provided
        if face_masks is not None:
            for i in range(len(fpn_feats)):
                if i < len(face_masks) and face_masks[i] is not None:
                    fpn_feats[i] = fpn_feats[i] * face_masks[i]

        # FCOS head
        cls, bbox, center, change, severity = self.head(fpn_feats)
        return cls, bbox, center, change, severity

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone_last_n(self, n=2):
        """Unfreeze the last n stages of the backbone."""
        # EfficientNet blocks are in self.backbone.blocks
        blocks = list(self.backbone.blocks)
        num_stages = len(blocks)
        for i, block in enumerate(blocks):
            if i >= num_stages - n:
                for param in block.parameters():
                    param.requires_grad = True


# ============================================================================
# FCOS Target Assignment
# ============================================================================

def compute_fcos_targets(bboxes_xyxy, labels, severities, img_size, strides, size_ranges, num_classes=NUM_CATS):
    """
    Compute FCOS targets for a single image.
    bboxes_xyxy: list of [x1, y1, x2, y2] in pixel coords
    labels: list of int category ids
    severities: list of float
    Returns per-level targets.
    """
    H, W = img_size, img_size
    all_cls_targets = []
    all_bbox_targets = []
    all_center_targets = []
    all_change_targets = []
    all_severity_targets = []

    for level_idx, stride in enumerate(strides):
        fH = H // stride
        fW = W // stride
        min_size, max_size = size_ranges[level_idx]

        # Grid of locations
        shifts_y = torch.arange(0, fH, dtype=torch.float32) * stride + stride // 2
        shifts_x = torch.arange(0, fW, dtype=torch.float32) * stride + stride // 2

        cls_target = torch.zeros(num_classes, fH, fW)       # multi-label
        bbox_target = torch.zeros(4, fH, fW)                # LTRB
        center_target = torch.zeros(1, fH, fW)
        change_target = torch.zeros(1, fH, fW)
        severity_target = torch.zeros(1, fH, fW)

        for bi, (box, cat_id, sev) in enumerate(zip(bboxes_xyxy, labels, severities)):
            x1, y1, x2, y2 = box
            bw = x2 - x1; bh = y2 - y1
            max_dim = max(bw, bh)

            # Only assign to this level if box size is in range
            if max_dim < min_size or max_dim > max_size:
                # Also check if partially in range (allow some flexibility)
                if max_dim < min_size * 0.5 or max_dim > max_size * 2.0:
                    continue

            for iy in range(fH):
                cy = shifts_y[iy].item()
                if cy < y1 or cy > y2:
                    continue
                for ix in range(fW):
                    cx = shifts_x[ix].item()
                    if cx < x1 or cx > x2:
                        continue

                    # This location is inside the bbox
                    l = cx - x1
                    t = cy - y1
                    r = x2 - cx
                    b = y2 - cy

                    if l <= 0 or t <= 0 or r <= 0 or b <= 0:
                        continue

                    # Centerness
                    centerness = math.sqrt(
                        (min(l, r) / (max(l, r) + 1e-6)) *
                        (min(t, b) / (max(t, b) + 1e-6))
                    )

                    # If multiple boxes overlap this point, keep the one with smaller area
                    existing_area = 1e18
                    if center_target[0, iy, ix] > 0:
                        el, et, er, eb = bbox_target[:, iy, ix]
                        existing_area = (el + er) * (et + eb)
                    new_area = (l + r) * (t + b)

                    if new_area < existing_area:
                        cls_target[cat_id, iy, ix] = 1.0
                        bbox_target[0, iy, ix] = l
                        bbox_target[1, iy, ix] = t
                        bbox_target[2, iy, ix] = r
                        bbox_target[3, iy, ix] = b
                        center_target[0, iy, ix] = centerness
                        severity_target[0, iy, ix] = sev

                    change_target[0, iy, ix] = 1.0

        all_cls_targets.append(cls_target)
        all_bbox_targets.append(bbox_target)
        all_center_targets.append(center_target)
        all_change_targets.append(change_target)
        all_severity_targets.append(severity_target)

    return all_cls_targets, all_bbox_targets, all_center_targets, all_change_targets, all_severity_targets


# ============================================================================
# Dataset
# ============================================================================

class SiamFaceCDDataset(Dataset):
    """Dataset for training SiamFaceCD."""
    def __init__(self, csv_path, src_dir, enh_dir, face_det, img_size=SIAM_IMG_SIZE,
                 augment=True, max_samples=None):
        self.src_dir = src_dir
        self.enh_dir = enh_dir
        self.face_det = face_det
        self.img_size = img_size
        self.augment = augment

        labels = load_csv(csv_path)
        self.samples = []
        for oid, anns in labels.items():
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png", "_src.png"))
            if not sp or not ep: continue

            anns = deduplicate_annotations(anns)
            boxes = []
            cats = []
            sevs = []
            for ann in anns:
                lbl = ann.get("label", {})
                cat = cn2id(lbl.get("画质问题", "结构失真"))
                sev = max(-5., min(0., float(lbl.get("严重程度打分", "-2") or "-2")))
                reg = lbl.get("region")
                if reg:
                    xywh = region_to_xywh(reg)
                    xyxy = xywh2xyxy(xywh)
                    boxes.append(xyxy)
                    cats.append(cat)
                    sevs.append(sev)
            self.samples.append({
                "oid": oid, "src_path": sp, "enh_path": ep,
                "boxes": boxes, "cats": cats, "sevs": sevs,
                "has_anomaly": len(boxes) > 0
            })

        if max_samples and len(self.samples) > max_samples:
            random.seed(42)
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

        self.pos_indices = [i for i, s in enumerate(self.samples) if s["has_anomaly"]]
        self.neg_indices = [i for i, s in enumerate(self.samples) if not s["has_anomaly"]]
        print(f"[SiamDataset] {len(self.samples)} samples "
              f"({len(self.pos_indices)} pos, {len(self.neg_indices)} neg)")

        # Augmentations (applied identically to both images via replay)
        if augment:
            self.transform = A.ReplayCompose([
                A.RandomResizedCrop(height=img_size, width=img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02, p=0.5),
            ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['cats', 'sevs'],
                                         min_visibility=0.3))
        else:
            self.transform = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        src = cv2.imread(sample["src_path"])
        enh = cv2.imread(sample["enh_path"])
        if src is None or enh is None:
            # Return a dummy
            return self._dummy()

        enh = align(src, enh)
        H, W = enh.shape[:2]

        # Clamp boxes
        boxes = []
        cats = []
        sevs = []
        for box, cat, sev in zip(sample["boxes"], sample["cats"], sample["sevs"]):
            b = clamp_xyxy(box, W, H)
            if b[2] - b[0] > 2 and b[3] - b[1] > 2:
                boxes.append(b)
                cats.append(cat)
                sevs.append(sev)

        # Convert BGR to RGB
        src_rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        enh_rgb = cv2.cvtColor(enh, cv2.COLOR_BGR2RGB)

        if self.transform and boxes:
            # Apply same augmentation to both images via replay
            try:
                result = self.transform(image=enh_rgb, bboxes=boxes, cats=cats, sevs=sevs)
                enh_aug = result['image']
                boxes_aug = result['bboxes']
                cats_aug = result['cats']
                sevs_aug = result['sevs']
                replay = result['replay']

                # Apply same transform to source via replay
                result_src = A.ReplayCompose.replay(replay, image=src_rgb)
                src_aug = result_src['image']
            except Exception:
                src_aug = cv2.resize(src_rgb, (self.img_size, self.img_size))
                enh_aug = cv2.resize(enh_rgb, (self.img_size, self.img_size))
                # Scale boxes
                sx = self.img_size / W; sy = self.img_size / H
                boxes_aug = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]
                cats_aug = cats; sevs_aug = sevs
        else:
            src_aug = cv2.resize(src_rgb, (self.img_size, self.img_size))
            enh_aug = cv2.resize(enh_rgb, (self.img_size, self.img_size))
            sx = self.img_size / W; sy = self.img_size / H
            boxes_aug = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]
            cats_aug = list(cats); sevs_aug = list(sevs)

        # To tensor [C, H, W], normalized to [0, 1]
        src_t = torch.from_numpy(src_aug).permute(2, 0, 1).float() / 255.0
        enh_t = torch.from_numpy(enh_aug).permute(2, 0, 1).float() / 255.0

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        src_t = (src_t - mean) / std
        enh_t = (enh_t - mean) / std

        # Compute FCOS targets
        boxes_final = list(boxes_aug)
        cats_final = list(cats_aug)
        sevs_final = list(sevs_aug)

        cls_targets, bbox_targets, center_targets, change_targets, severity_targets = \
            compute_fcos_targets(boxes_final, cats_final, sevs_final,
                                self.img_size, FCOS_STRIDES, FCOS_RANGES, NUM_CATS)

        return {
            'src': src_t,
            'enh': enh_t,
            'cls_targets': cls_targets,        # list of tensors per level
            'bbox_targets': bbox_targets,
            'center_targets': center_targets,
            'change_targets': change_targets,
            'severity_targets': severity_targets,
            'has_anomaly': sample["has_anomaly"],
        }

    def _dummy(self):
        z = torch.zeros(3, self.img_size, self.img_size)
        empty_cls = [torch.zeros(NUM_CATS, self.img_size // s, self.img_size // s) for s in FCOS_STRIDES]
        empty_bbox = [torch.zeros(4, self.img_size // s, self.img_size // s) for s in FCOS_STRIDES]
        empty_1ch = [torch.zeros(1, self.img_size // s, self.img_size // s) for s in FCOS_STRIDES]
        return {'src': z, 'enh': z, 'cls_targets': empty_cls,
                'bbox_targets': empty_bbox, 'center_targets': empty_1ch,
                'change_targets': empty_1ch, 'severity_targets': empty_1ch,
                'has_anomaly': False}

    def get_sampler_weights(self, pos_weight=0.6):
        """Create weights for WeightedRandomSampler to oversample positives."""
        weights = []
        n_pos = max(1, len(self.pos_indices))
        n_neg = max(1, len(self.neg_indices))
        for s in self.samples:
            if s["has_anomaly"]:
                weights.append(pos_weight / n_pos)
            else:
                weights.append((1 - pos_weight) / n_neg)
        return weights


def siam_collate_fn(batch):
    """Custom collate that handles per-level target lists."""
    src = torch.stack([b['src'] for b in batch])
    enh = torch.stack([b['enh'] for b in batch])
    has_anomaly = [b['has_anomaly'] for b in batch]

    num_levels = len(batch[0]['cls_targets'])
    cls_targets = [torch.stack([b['cls_targets'][l] for b in batch]) for l in range(num_levels)]
    bbox_targets = [torch.stack([b['bbox_targets'][l] for b in batch]) for l in range(num_levels)]
    center_targets = [torch.stack([b['center_targets'][l] for b in batch]) for l in range(num_levels)]
    change_targets = [torch.stack([b['change_targets'][l] for b in batch]) for l in range(num_levels)]
    severity_targets = [torch.stack([b['severity_targets'][l] for b in batch]) for l in range(num_levels)]

    return {
        'src': src, 'enh': enh,
        'cls_targets': cls_targets, 'bbox_targets': bbox_targets,
        'center_targets': center_targets, 'change_targets': change_targets,
        'severity_targets': severity_targets, 'has_anomaly': has_anomaly,
    }


# ============================================================================
# Losses
# ============================================================================

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """Focal loss for classification."""
    pred_sig = torch.sigmoid(pred)
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    p_t = pred_sig * target + (1 - pred_sig) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    loss = alpha_t * ((1 - p_t) ** gamma) * ce
    return loss.sum() / max(1, target.sum().item())


def giou_loss(pred_ltrb, target_ltrb, mask):
    """GIoU loss for bbox regression. Only computed at positive locations."""
    if mask.sum() == 0:
        return pred_ltrb.sum() * 0.0

    # Select positive locations
    pos_pred = pred_ltrb[:, :, mask]    # [B, 4, N_pos] -- nah, mask is per-level
    # Flatten
    B = pred_ltrb.shape[0]
    pred_flat = pred_ltrb.permute(0, 2, 3, 1).reshape(-1, 4)   # [B*H*W, 4]
    target_flat = target_ltrb.permute(0, 2, 3, 1).reshape(-1, 4)
    mask_flat = mask.reshape(-1)

    pred_pos = pred_flat[mask_flat > 0]
    target_pos = target_flat[mask_flat > 0]

    if pred_pos.shape[0] == 0:
        return pred_ltrb.sum() * 0.0

    # Convert LTRB to x1y1x2y2 (relative to the point, but we just need IoU)
    # pred: l, t, r, b  -> area = (l+r) * (t+b)
    pred_area = (pred_pos[:, 0] + pred_pos[:, 2]) * (pred_pos[:, 1] + pred_pos[:, 3])
    target_area = (target_pos[:, 0] + target_pos[:, 2]) * (target_pos[:, 1] + target_pos[:, 3])

    # Intersection
    inter_l = torch.min(pred_pos[:, 0], target_pos[:, 0])
    inter_t = torch.min(pred_pos[:, 1], target_pos[:, 1])
    inter_r = torch.min(pred_pos[:, 2], target_pos[:, 2])
    inter_b = torch.min(pred_pos[:, 3], target_pos[:, 3])
    inter_area = (inter_l + inter_r) * (inter_t + inter_b)

    union = pred_area + target_area - inter_area + 1e-6
    iou = inter_area / union

    # Enclosing box
    enc_l = torch.max(pred_pos[:, 0], target_pos[:, 0])
    enc_t = torch.max(pred_pos[:, 1], target_pos[:, 1])
    enc_r = torch.max(pred_pos[:, 2], target_pos[:, 2])
    enc_b = torch.max(pred_pos[:, 3], target_pos[:, 3])
    enc_area = (enc_l + enc_r) * (enc_t + enc_b) + 1e-6

    giou = iou - (enc_area - union) / enc_area
    loss = (1 - giou).mean()
    return loss


def compute_losses(cls_preds, bbox_preds, center_preds, change_preds, severity_preds,
                   cls_targets, bbox_targets, center_targets, change_targets, severity_targets):
    """
    Compute all losses across FPN levels.
    Loss = focal_cls + 2.0*giou_bbox + bce_center + 0.5*bce_change + 0.5*smoothl1_severity
    """
    loss_cls = 0.0
    loss_bbox = 0.0
    loss_center = 0.0
    loss_change = 0.0
    loss_severity = 0.0

    num_levels = len(cls_preds)
    total_pos = 0

    for l in range(num_levels):
        # Cls: focal loss
        loss_cls += focal_loss(cls_preds[l], cls_targets[l].to(cls_preds[l].device))

        # Positive mask: where any class target > 0
        pos_mask = (cls_targets[l].to(cls_preds[l].device).sum(dim=1, keepdim=True) > 0).float()
        n_pos = pos_mask.sum().item()
        total_pos += n_pos

        # Bbox: GIoU loss at positive locations
        loss_bbox += giou_loss(bbox_preds[l], bbox_targets[l].to(bbox_preds[l].device), pos_mask.squeeze(1))

        # Centerness: BCE at positive locations
        if n_pos > 0:
            ct_pred = center_preds[l][pos_mask.expand_as(center_preds[l]) > 0]
            ct_tgt = center_targets[l].to(center_preds[l].device)[pos_mask.expand_as(center_targets[l].to(center_preds[l].device)) > 0]
            loss_center += F.binary_cross_entropy_with_logits(ct_pred, ct_tgt)

        # Change map: BCE over all locations
        loss_change += F.binary_cross_entropy_with_logits(
            change_preds[l], change_targets[l].to(change_preds[l].device))

        # Severity: smooth L1 at positive locations
        if n_pos > 0:
            sv_pred = severity_preds[l][pos_mask.expand_as(severity_preds[l]) > 0]
            sv_tgt = severity_targets[l].to(severity_preds[l].device)[pos_mask.expand_as(severity_targets[l].to(severity_preds[l].device)) > 0]
            loss_severity += F.smooth_l1_loss(sv_pred, sv_tgt)

    # Normalize by num_levels
    n = max(num_levels, 1)
    total_loss = (1.0 * loss_cls / n +
                  2.0 * loss_bbox / n +
                  1.0 * loss_center / n +
                  0.5 * loss_change / n +
                  0.5 * loss_severity / n)

    return total_loss, {
        'cls': float(loss_cls / n),
        'bbox': float(loss_bbox / n),
        'center': float(loss_center / n),
        'change': float(loss_change / n),
        'severity': float(loss_severity / n),
    }


# ============================================================================
# Training
# ============================================================================

def train_siamfacecd(model, train_dataset, val_dataset=None):
    """Two-phase training of SiamFaceCD."""
    print("\n" + "=" * 65)
    print("  Training SiamFaceCD")
    print("=" * 65)

    # Build sampler for balanced training
    weights = train_dataset.get_sampler_weights(pos_weight=0.6)
    sampler = WeightedRandomSampler(weights, num_samples=len(train_dataset), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=SIAM_BATCH, sampler=sampler,
                              num_workers=4, pin_memory=True, collate_fn=siam_collate_fn,
                              drop_last=True)

    val_loader = None
    if val_dataset and len(val_dataset) > 0:
        val_loader = DataLoader(val_dataset, batch_size=SIAM_BATCH, shuffle=False,
                                num_workers=4, pin_memory=True, collate_fn=siam_collate_fn)

    best_val_loss = float('inf')
    scaler = torch.amp.GradScaler('cuda')

    # ---- Phase 1: Freeze backbone, train TIM + FPN + heads ----
    print(f"\n[Phase 1] Freeze backbone, lr={SIAM_PHASE1_LR}, {SIAM_PHASE1_EP} epochs")
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=SIAM_PHASE1_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SIAM_PHASE1_EP, eta_min=1e-5)

    for epoch in range(1, SIAM_PHASE1_EP + 1):
        model.train()
        ep_loss = 0.0; n_batches = 0
        pbar = tqdm(train_loader, desc=f"P1 Ep{epoch}/{SIAM_PHASE1_EP}")
        for batch in pbar:
            src = batch['src'].to(DEVICE)
            enh = batch['enh'].to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                cls_p, bbox_p, center_p, change_p, sev_p = model(src, enh)
                loss, loss_dict = compute_losses(
                    cls_p, bbox_p, center_p, change_p, sev_p,
                    batch['cls_targets'], batch['bbox_targets'],
                    batch['center_targets'], batch['change_targets'],
                    batch['severity_targets'])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += loss.item(); n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = ep_loss / max(n_batches, 1)

        # Validate
        val_loss = _validate(model, val_loader) if val_loader else avg_loss
        print(f"  Ep{epoch} train_loss={avg_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), SIAM_CKPT)
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")

    # ---- Phase 2: Unfreeze last 2 backbone stages ----
    print(f"\n[Phase 2] Unfreeze backbone last 2 stages, lr={SIAM_PHASE2_LR}, {SIAM_PHASE2_EP} epochs")
    model.unfreeze_backbone_last_n(2)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=SIAM_PHASE2_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SIAM_PHASE2_EP, eta_min=1e-7)

    for epoch in range(1, SIAM_PHASE2_EP + 1):
        model.train()
        ep_loss = 0.0; n_batches = 0
        pbar = tqdm(train_loader, desc=f"P2 Ep{epoch}/{SIAM_PHASE2_EP}")
        for batch in pbar:
            src = batch['src'].to(DEVICE)
            enh = batch['enh'].to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                cls_p, bbox_p, center_p, change_p, sev_p = model(src, enh)
                loss, loss_dict = compute_losses(
                    cls_p, bbox_p, center_p, change_p, sev_p,
                    batch['cls_targets'], batch['bbox_targets'],
                    batch['center_targets'], batch['change_targets'],
                    batch['severity_targets'])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += loss.item(); n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = ep_loss / max(n_batches, 1)

        val_loss = _validate(model, val_loader) if val_loader else avg_loss
        print(f"  Ep{epoch} train_loss={avg_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), SIAM_CKPT)
            print(f"  -> Saved best model (val_loss={val_loss:.4f})")

    # Load best
    if os.path.exists(SIAM_CKPT):
        model.load_state_dict(torch.load(SIAM_CKPT, map_location=DEVICE))
        print(f"[SiamFaceCD] Loaded best checkpoint (val_loss={best_val_loss:.4f})")

    return model


def _validate(model, val_loader):
    if val_loader is None: return float('inf')
    model.eval()
    total_loss = 0.0; n = 0
    with torch.no_grad():
        for batch in val_loader:
            src = batch['src'].to(DEVICE)
            enh = batch['enh'].to(DEVICE)
            with torch.amp.autocast('cuda'):
                cls_p, bbox_p, center_p, change_p, sev_p = model(src, enh)
                loss, _ = compute_losses(
                    cls_p, bbox_p, center_p, change_p, sev_p,
                    batch['cls_targets'], batch['bbox_targets'],
                    batch['center_targets'], batch['change_targets'],
                    batch['severity_targets'])
            total_loss += loss.item(); n += 1
    return total_loss / max(n, 1)


# ============================================================================
# SiamFaceCD Inference
# ============================================================================

class SiamFaceCDDetector:
    """Inference wrapper for SiamFaceCD."""
    def __init__(self, model, face_det, conf_thresh=0.15, nms_thresh=0.45):
        self.model = model
        self.face_det = face_det
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.model.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)

    def _preprocess(self, bgr, size=SIAM_IMG_SIZE):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (size, size))
        t = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        t = (t - self.mean) / self.std
        return t.to(DEVICE)

    @torch.no_grad()
    def detect(self, src_bgr, enh_bgr):
        """
        Returns: boxes_norm [x1/W, y1/H, x2/W, y2/H], scores, labels, severities
        """
        enh_r = align(src_bgr, enh_bgr)
        H, W = enh_r.shape[:2]
        src_t = self._preprocess(src_bgr)
        enh_t = self._preprocess(enh_r)

        # Face prior mask
        face_mask = self.face_det.get_gaussian_mask(enh_r, (SIAM_IMG_SIZE, SIAM_IMG_SIZE))
        face_masks = []
        for stride in FCOS_STRIDES:
            fH = SIAM_IMG_SIZE // stride; fW = SIAM_IMG_SIZE // stride
            fm = F.interpolate(face_mask.unsqueeze(0).unsqueeze(0),
                               size=(fH, fW), mode='bilinear', align_corners=False).to(DEVICE)
            face_masks.append(fm)

        with torch.amp.autocast('cuda'):
            cls_preds, bbox_preds, center_preds, change_preds, severity_preds = \
                self.model(src_t, enh_t, face_masks)

        # Decode predictions across all levels
        all_boxes = []
        all_scores = []
        all_labels = []
        all_sevs = []

        for l, stride in enumerate(FCOS_STRIDES):
            fH = SIAM_IMG_SIZE // stride
            fW = SIAM_IMG_SIZE // stride

            cls_pred = cls_preds[l][0].sigmoid()       # [C, fH, fW]
            bbox_pred = bbox_preds[l][0]                # [4, fH, fW]
            center_pred = center_preds[l][0].sigmoid()  # [1, fH, fW]
            sev_pred = severity_preds[l][0]             # [1, fH, fW]

            # Generate grid
            shifts_y = torch.arange(0, fH, device=DEVICE, dtype=torch.float32) * stride + stride // 2
            shifts_x = torch.arange(0, fW, device=DEVICE, dtype=torch.float32) * stride + stride // 2
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')

            for c in range(NUM_CATS):
                scores = cls_pred[c] * center_pred[0]   # [fH, fW]
                mask = scores > self.conf_thresh

                if mask.sum() == 0:
                    continue

                sc = scores[mask]
                ltrb = bbox_pred[:, mask]    # [4, N]
                cx = shift_x[mask]
                cy = shift_y[mask]
                sv = sev_pred[0, mask]

                # Decode LTRB to xyxy
                x1 = (cx - ltrb[0]) / SIAM_IMG_SIZE  # normalize to [0,1]
                y1 = (cy - ltrb[1]) / SIAM_IMG_SIZE
                x2 = (cx + ltrb[2]) / SIAM_IMG_SIZE
                y2 = (cy + ltrb[3]) / SIAM_IMG_SIZE

                # Clamp
                x1 = x1.clamp(0, 1); y1 = y1.clamp(0, 1)
                x2 = x2.clamp(0, 1); y2 = y2.clamp(0, 1)

                for i in range(sc.shape[0]):
                    if x2[i] > x1[i] and y2[i] > y1[i]:
                        all_boxes.append([x1[i].item(), y1[i].item(), x2[i].item(), y2[i].item()])
                        all_scores.append(sc[i].item())
                        all_labels.append(float(c))
                        all_sevs.append(sv[i].item())

        # NMS per class
        if not all_boxes:
            return [], [], [], []

        boxes_t = torch.tensor(all_boxes)
        scores_t = torch.tensor(all_scores)
        labels_t = torch.tensor(all_labels)
        sevs_arr = all_sevs

        keep_boxes, keep_scores, keep_labels, keep_sevs = [], [], [], []
        for c in range(NUM_CATS):
            c_mask = labels_t == c
            if c_mask.sum() == 0: continue
            c_boxes = boxes_t[c_mask]
            c_scores = scores_t[c_mask]
            c_sevs = [sevs_arr[i] for i, m in enumerate(c_mask) if m]

            # NMS
            keep = self._nms(c_boxes, c_scores, self.nms_thresh)
            for k in keep:
                keep_boxes.append(c_boxes[k].tolist())
                keep_scores.append(c_scores[k].item())
                keep_labels.append(float(c))
                keep_sevs.append(c_sevs[k])

        # Sort by score, take top MAX_BBOXES
        if keep_scores:
            idx = sorted(range(len(keep_scores)), key=lambda i: keep_scores[i], reverse=True)
            idx = idx[:MAX_BBOXES]
            keep_boxes = [keep_boxes[i] for i in idx]
            keep_scores = [keep_scores[i] for i in idx]
            keep_labels = [keep_labels[i] for i in idx]
            keep_sevs = [keep_sevs[i] for i in idx]

        return keep_boxes, keep_scores, keep_labels, keep_sevs

    @staticmethod
    def _nms(boxes, scores, iou_thresh):
        """Simple NMS."""
        if len(boxes) == 0: return []
        x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort(descending=True)
        keep = []
        while len(order) > 0:
            i = order[0].item()
            keep.append(i)
            if len(order) == 1: break
            xx1 = torch.max(x1[i], x1[order[1:]])
            yy1 = torch.max(y1[i], y1[order[1:]])
            xx2 = torch.min(x2[i], x2[order[1:]])
            yy2 = torch.min(y2[i], y2[order[1:]])
            inter = (xx2 - xx1).clamp(0) * (yy2 - yy1).clamp(0)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            mask = iou <= iou_thresh
            order = order[1:][mask]
        return keep


# ============================================================================
# YOLO Backup Detector
# ============================================================================

def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det, split="train", neg_ratio=0.20):
    """Build YOLO dataset (enhanced-only images, correct bbox coords)."""
    img_dir = Path(out_dir) / split / "images"
    lbl_dir = Path(out_dir) / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    pos_oids = [oid for oid, anns in labels.items() if anns]
    neg_oids = [oid for oid, anns in labels.items() if not anns]
    random.seed(42); random.shuffle(neg_oids)
    max_neg = int(len(pos_oids) * neg_ratio / (1 - neg_ratio + 1e-6))
    neg_oids = neg_oids[:max_neg]
    selected = pos_oids + neg_oids
    print(f"[YOLO {split}] {len(pos_oids)} pos + {len(neg_oids)} neg = {len(selected)}")

    skipped = 0
    for oid in tqdm(selected, desc=f"YOLO {split}"):
        anns = labels.get(oid, [])
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png", "_src.png"))
        if not src_path or not enh_path: skipped += 1; continue
        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: skipped += 1; continue

        enh_r = align(src, enh); H, W = enh_r.shape[:2]
        # Use enhanced-only image — no side-by-side canvas, no coord offset needed
        cv2.imwrite(str(img_dir / f"{oid}.jpg"), enh_r, [cv2.IMWRITE_JPEG_QUALITY, 95])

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
                face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
                bxywh = list(xyxy2xywh(face_xyxy))
                bxywh = clamp_xywh(bxywh, W, H)
            cx = (bxywh[0] + bxywh[2] / 2) / W
            cy = (bxywh[1] + bxywh[3] / 2) / H
            nw = bxywh[2] / W; nh = bxywh[3] / H
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        with open(str(lbl_dir / f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()), "train": "train/images", "val": "val/images",
           "nc": NUM_CATS, "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir) / "data.yaml")
    with open(p, "w") as f: yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8m @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs ...")
    model = YOLO("yolov8m.pt")
    model.train(
        data=yaml_path, epochs=YOLO_EPOCHS, imgsz=YOLO_IMGSZ, batch=YOLO_BATCH,
        lr0=5e-4, lrf=0.01, cos_lr=True, warmup_epochs=5, weight_decay=5e-4,
        hsv_h=0.02, hsv_s=0.8, hsv_v=0.5, degrees=10.0, translate=0.15, scale=0.5,
        fliplr=0.5, mosaic=0.8, mixup=0.15, erasing=0.3,
        device=0, workers=4, project=WORK_DIR, name="yolo_run", exist_ok=True,
        patience=YOLO_PATIENCE, amp=True, verbose=False,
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
        print(f"[YOLO] Loaded.")

    def detect(self, src_bgr, enh_bgr, conf=0.10):
        H, W = enh_bgr.shape[:2]; enh_r = align(src_bgr, enh_bgr)
        canvas = np.concatenate([src_bgr, enh_r], axis=1)
        res = self.model(canvas, conf=conf, verbose=False)[0]
        bxs, scs, lbs = [], [], []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            sc = float(box.conf[0]); lb = int(box.cls[0])
            x1r = x1 - W; x2r = x2 - W
            if x2r <= 0 or x1r >= W: continue
            x1r = max(0., x1r); x2r = min(float(W), x2r)
            y1 = max(0., y1); y2 = min(float(H), y2)
            if x2r - x1r < 4 or y2 - y1 < 4: continue
            bxs.append([x1r / W, y1 / H, x2r / W, y2 / H])
            scs.append(sc); lbs.append(float(lb))
        return bxs, scs, lbs


# ============================================================================
# WBF Fusion
# ============================================================================

def wbf_fuse(boxes_list, scores_list, labels_list, W, H):
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except:
        return []
    valid = [(b, s, l) for b, s, l in zip(boxes_list, scores_list, labels_list) if b]
    if not valid: return []
    bx, sc, lb = zip(*valid)
    wts = WBF_WEIGHTS[:len(bx)]
    fb, fs, fl = weighted_boxes_fusion(list(bx), list(sc), list(lb),
                                       weights=wts, iou_thr=WBF_IOU_THRESH,
                                       skip_box_thr=WBF_SKIP_BOX)
    results = []
    for box, score, label in zip(fb, fs, fl):
        x1, y1, x2, y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        results.append(dict(bbox_xywh=clamp_xywh([x1, y1, x2-x1, y2-y1], W, H),
                            score=float(score), category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ============================================================================
# Master Pipeline
# ============================================================================

class MasterPipeline:
    def __init__(self, siam_det, yolo_det, face_det, diff_an, sev_est):
        self.siam = siam_det
        self.yolo = yolo_det
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0, bboxes=[], category_ids=[],
                     scores=[], severities=[])
        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: return empty
        H, W = enh.shape[:2]; enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # 1. SiamFaceCD
        try:
            s_bxs, s_scs, s_lbs, s_sevs = self.siam.detect(src, enh_r)
        except Exception as e:
            s_bxs, s_scs, s_lbs, s_sevs = [], [], [], []

        # 2. YOLO backup
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(src, enh_r)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # 3. CV diff backup
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # Determine anomaly status
        has_anomaly = bool(s_bxs) or bool(y_bxs) or (cv_anom and cv_score > CV_DIFF_THRESH)
        if not has_anomaly:
            return empty

        # WBF fusion
        fused = wbf_fuse(
            [s_bxs, y_bxs, c_bxs],
            [s_scs, y_scs, c_scs],
            [s_lbs, y_lbs, c_lbs],
            W, H)

        if not fused:
            # Fallback: face region
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                          score=0.35,
                          category_id=self.diff_an.heuristic_cat(st))]

        result = {**empty, "anomaly_status": 1}

        # Build severity lookup from SiamFaceCD detections
        siam_sev_map = {}
        for i, (box, sev) in enumerate(zip(s_bxs, s_sevs)):
            key = (round(box[0], 3), round(box[1], 3))
            siam_sev_map[key] = sev

        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Try to find matching SiamFaceCD severity
            siam_sev = None
            bn = [bxywh[0]/W, bxywh[1]/H]
            for key, sv in siam_sev_map.items():
                if abs(key[0] - bn[0]) < 0.1 and abs(key[1] - bn[1]) < 0.1:
                    siam_sev = float(np.clip(sv, -5, 0))
                    break

            severity = self.sev_est.fuse(cv_sev, siam_sev)

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ============================================================================
# Validation
# ============================================================================

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels = load_csv(VAL_CSV)
    TP = FP = FN = 0
    for oid in tqdm(list(labels.keys())[:max_n], desc="Val"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png", "_src.png"))
        if not sp or not ep: continue
        gt = 1 if labels[oid] else 0
        pr = pipeline.process(sp, ep, oid)["anomaly_status"]
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP / (TP + FP + 1e-9); r = TP / (TP + FN + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 65)
    print("  EXP008 -- SiamFaceCD: Siamese Change Detection")
    print("  Core insight: face anomaly = change detection problem")
    print("=" * 65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ---- Phase 0: Train severity estimator ----
    print("\n[Phase 0] Training severity estimator ...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv]); sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ---- Phase 1-2: Train SiamFaceCD ----
    print("\n[Phase 1-2] Training SiamFaceCD ...")
    siam_model = SiamFaceCD().to(DEVICE)

    train_dataset = None
    val_dataset = None
    if os.path.exists(TRAIN_CSV):
        train_dataset = SiamFaceCDDataset(
            TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, face_det,
            img_size=SIAM_IMG_SIZE, augment=True)
    if os.path.exists(VAL_CSV):
        val_dataset = SiamFaceCDDataset(
            VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, face_det,
            img_size=SIAM_IMG_SIZE, augment=False)

    if train_dataset and len(train_dataset) > 0:
        siam_model = train_siamfacecd(siam_model, train_dataset, val_dataset)
    elif os.path.exists(SIAM_CKPT):
        siam_model.load_state_dict(torch.load(SIAM_CKPT, map_location=DEVICE))

    siam_det = SiamFaceCDDetector(siam_model, face_det, conf_thresh=0.15, nms_thresh=0.45)

    # ---- Phase 3: Train YOLO backup ----
    print("\n[Phase 3] Training YOLOv8m backup ...")
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, YOLO_DATA_DIR, face_det, "val",
                               neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"
    yolo_det = YOLODetector(yolo_ckpt)

    # ---- Phase 4: Build pipeline & evaluate ----
    pipeline = MasterPipeline(siam_det, yolo_det, face_det, diff_an, sev_est)

    if os.path.exists(VAL_CSV):
        evaluate(pipeline, max_n=100)

    # ---- Phase 5: Test inference ----
    print("\n[Phase 5] Running test inference ...")
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions = []
    errors = 0
    for oid in tqdm(test_oids, desc="Test"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png", "_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception as e:
            pred = dict(object_id=oid, anomaly_status=0, bboxes=[], category_ids=[],
                        scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    # Save predictions
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP008 SiamFaceCD")
    print(f"  Predictions: {len(predictions)} | Anomaly: {n_anom} | Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
