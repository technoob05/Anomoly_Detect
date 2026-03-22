#!/usr/bin/env python3
"""
+===========================================================================+
|  EXP012 -- Single-Step Diffusion Anomaly Detection for Face Enhancement   |
|  NTIRE CVPR 2026  |  Kaggle H100                                         |
+===========================================================================+
|  NOVELTY: Reconstruction-Free Diffusion Anomaly Detection                 |
|                                                                           |
|  Core insight: Train a lightweight UNet denoiser on NORMAL enhancement    |
|  pairs only. At inference, inject noise into the enhanced image, then     |
|  denoise conditioned on the source. Anomalous regions yield high          |
|  reconstruction error because the model only learned normal patterns.     |
|                                                                           |
|  Architecture:                                                            |
|    1. Lightweight UNet (~25M params) with cross-attention conditioning    |
|    2. Trained on normal pairs: predict noise at random t in [50, 200]     |
|    3. Inference: multi-timestep anomaly maps (t=50,100,150)               |
|    4. Anomaly map -> bboxes via adaptive threshold + connected components |
|    5. Category classifier: small ResNet head on cropped anomaly regions   |
|                                                                           |
|  Fusion: 3-way WBF [diffusion=0.45, yolo=0.35, cv=0.20]                  |
+===========================================================================+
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ============================================================================
# PATHS (same as exp004)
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
DIFF_CKPT     = f"{WORK_DIR}/diffusion_denoiser.pt"
CAT_CLS_CKPT  = f"{WORK_DIR}/category_classifier.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# ============================================================================
# HYPERPARAMETERS
# ============================================================================
# YOLO
YOLO_EPOCHS    = 100
YOLO_IMGSZ     = 1024
YOLO_BATCH     = 8
YOLO_PATIENCE  = 25
NEG_SAMPLE_RATIO = 0.20

# Diffusion denoiser
DIFF_IMG_SIZE    = 256          # train at 256x256 crops
DIFF_EPOCHS      = 80
DIFF_BATCH       = 4
DIFF_LR          = 1e-4
DIFF_T_MIN       = 50          # min noise timestep for training
DIFF_T_MAX       = 200         # max noise timestep for training
DIFF_T_INFER     = [50, 100, 150]   # multi-timestep inference
DIFF_NUM_STEPS   = 1000        # total diffusion steps (for beta schedule)
DIFF_CHANNELS    = [64, 128, 256, 384]  # UNet channel dims (reduced bottleneck to save VRAM)

# Category classifier
CAT_CLS_EPOCHS   = 60
CAT_CLS_BATCH    = 32
CAT_CLS_LR       = 3e-4
CAT_CLS_SIZE     = 64          # input crop size

# Anomaly map thresholds
AMAP_BLUR_K      = 21          # Gaussian blur kernel
AMAP_MIN_AREA    = 60          # min connected component area
AMAP_TOP_K       = 6           # max detections from anomaly map

# Detection thresholds
YOLO_CONF_FLOOR  = 0.10
CV_DIFF_THRESH   = 4.0
CV_SSIM_THRESH   = 0.92

# WBF fusion: diffusion, yolo, cv
WBF_WEIGHTS    = [0.45, 0.35, 0.20]
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05
MAX_BBOXES     = 10

# Categories
CAT_CN2ID = {"错误生成模糊人像":0, "结构失真":1, "面部伪影":2, "面部纹理异常":3, "面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation", 1:"Structural Distortion",
             2:"Facial Artifacts", 3:"Facial Texture Abnormalities", 4:"Facial Color Difference"}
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

def xywh2xyxy(b): return [b[0], b[1], b[0]+b[2], b[1]+b[3]]
def xyxy2xywh(b): return [b[0], b[1], b[2]-b[0], b[3]-b[1]]

def clamp_xywh(b, W, H):
    x,y,w,h = b
    x = max(0., min(float(x), W-1))
    y = max(0., min(float(y), H-1))
    w = max(1., min(float(w), W-x))
    h = max(1., min(float(h), H-y))
    return [x, y, w, h]

def iou(a, b):
    ax1,ay1,ax2,ay2 = xywh2xyxy(a)
    bx1,by1,bx2,by2 = xywh2xyxy(b)
    inter = max(0, min(ax2,bx2)-max(ax1,bx1)) * max(0, min(ay2,by2)-max(ay1,by1))
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter/union if union > 0 else 0.0

def align(src, enh):
    if src.shape[:2] != enh.shape[:2]:
        return cv2.resize(enh, (src.shape[1], src.shape[0]))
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


# ============================================================================
# FACE DETECTOR (same as exp004)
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
        faces.sort(key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
        x1,y1,x2,y2 = map(float, faces[0].bbox)
        H, W = bgr.shape[:2]
        bw, bh = x2-x1, y2-y1
        return [max(0, x1-bw*expand), max(0, y1-bh*expand),
                min(W, x2+bw*expand), min(H, y2+bh*expand)]

    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]


# ============================================================================
# DIFF ANALYZER (same as exp004)
# ============================================================================
class DiffAnalyzer:
    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"]*0.6 + (1-st["ssim"])*30.0*0.4
        return (st["mean_diff"] > CV_DIFF_THRESH or st["ssim"] < CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh = align(src, enh)
        H, W = src.shape[:2]
        x1,y1,x2,y2 = int(bbox_xyxy[0]), int(bbox_xyxy[1]), int(bbox_xyxy[2]), int(bbox_xyxy[3])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1+4 or y2 <= y1+4:
            return {"valid": False}
        s = src[y1:y2, x1:x2]
        e = enh[y1:y2, x1:x2]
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

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=80):
        enh = align(src, enh)
        H, W = src.shape[:2]
        fx1,fy1,fx2,fy2 = (int(v) for v in face_xyxy)
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(W, fx2), min(H, fy2)
        if fx2-fx1 < 16 or fy2-fy1 < 16: return []
        sf = src[fy1:fy2, fx1:fx2]
        ef = enh[fy1:fy2, fx1:fx2]
        sl = cv2.cvtColor(sf, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(ef, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.abs(sl - el).mean(axis=2)
        ds = cv2.GaussianBlur(diff, (21,21), 0)
        mu, sg = ds.mean(), ds.std()
        binary = (ds > max(mu + sg, CV_DIFF_THRESH)).astype(np.uint8)
        k = np.ones((13,13), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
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
            regs.append(dict(bbox_xyxy=[float(cx1), float(cy1),
                                        float(cx1+cw), float(cy1+ch)],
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
            min(st["mean_diff"]/60., 1.), max(0., 1.-st["ssim"]),
            min(st["color_diff"]/30., 1.),
            min(abs(math.log(max(st["tex_ratio"], 1e-3)))/2., 1.),
            min(st["lum_diff"]/50., 1.), min(st["lap_diff"]/60., 1.),
            min(st["mean_diff"]/30., 1.), float(st["ssim"] < 0.80)
        ], np.float32)


# ============================================================================
# SEVERITY ESTIMATOR (same as exp004)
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
            f = DiffAnalyzer.features(st)
            return float(max(-5., -5.*(f * np.array([0.35,0.30,0.20,0.15,0,0,0,0])).sum()))
        return float(self._predict_np(DiffAnalyzer.features(st).reshape(1,-1))[0])

    def fuse(self, cv_sev, diff_sev=None):
        if diff_sev is None: return cv_sev
        return float(max(-5., min(0., 0.40*cv_sev + 0.60*diff_sev)))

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
            feats.append(DiffAnalyzer.features(st))
            targets.append(max(-5., min(0., sev)))
    if not feats:
        return np.zeros((0,8), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, np.float32)


# ============================================================================
# ============================================================================
#
#  NOVEL COMPONENT 1: DIFFUSION NOISE SCHEDULE + SINGLE-STEP DENOISER
#
# ============================================================================
# ============================================================================

def get_beta_schedule(num_steps=DIFF_NUM_STEPS, beta_start=1e-4, beta_end=0.02):
    """Linear beta schedule for forward diffusion."""
    return torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)

def precompute_diffusion_params(num_steps=DIFF_NUM_STEPS):
    """Precompute alpha, alpha_bar, sqrt terms for diffusion."""
    betas = get_beta_schedule(num_steps)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bar": alpha_bar,
        "sqrt_alpha_bar": sqrt_alpha_bar,
        "sqrt_one_minus_alpha_bar": sqrt_one_minus_alpha_bar,
    }

DIFF_PARAMS = precompute_diffusion_params()

def q_sample(x0, t, noise=None):
    """Forward diffusion: add noise to x0 at timestep t.
    x0: [B, C, H, W], t: [B] (integer timesteps)
    Returns: noised image x_t, noise epsilon
    """
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_ab = DIFF_PARAMS["sqrt_alpha_bar"].to(x0.device)[t]       # [B]
    sqrt_omab = DIFF_PARAMS["sqrt_one_minus_alpha_bar"].to(x0.device)[t]  # [B]
    # Reshape for broadcasting: [B, 1, 1, 1]
    sqrt_ab = sqrt_ab[:, None, None, None]
    sqrt_omab = sqrt_omab[:, None, None, None]
    return sqrt_ab * x0 + sqrt_omab * noise, noise

def predict_x0_from_noise(x_t, t, pred_noise):
    """Reconstruct x0 from noised x_t and predicted noise."""
    sqrt_ab = DIFF_PARAMS["sqrt_alpha_bar"].to(x_t.device)[t][:, None, None, None]
    sqrt_omab = DIFF_PARAMS["sqrt_one_minus_alpha_bar"].to(x_t.device)[t][:, None, None, None]
    return (x_t - sqrt_omab * pred_noise) / (sqrt_ab + 1e-8)


# ============================================================================
# NOVEL COMPONENT 2: LIGHTWEIGHT UNET DENOISER
# ============================================================================

class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal positional embedding for timestep conditioning."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock(nn.Module):
    """Residual block with timestep embedding injection."""
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class CrossAttentionBlock(nn.Module):
    """Cross-attention: enhanced features attend to source features.
    Spatially pooled to max 32x32 to avoid OOM on large feature maps."""
    MAX_TOKENS = 32  # max spatial dim before attention

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ctx = nn.GroupNorm(8, dim)

    def forward(self, x, context):
        B, C, H, W = x.shape
        # Pool spatial dims to avoid quadratic OOM at large resolutions
        tH = min(H, self.MAX_TOKENS)
        tW = min(W, self.MAX_TOKENS)
        xn = self.norm(x)
        cn = self.norm_ctx(context)
        if H > tH or W > tW:
            xn_small = F.adaptive_avg_pool2d(xn, (tH, tW))
            cn_small = F.adaptive_avg_pool2d(cn, (tH, tW))
        else:
            xn_small = xn
            cn_small = cn
        x_flat = xn_small.reshape(B, C, tH * tW).permute(0, 2, 1)   # [B, N, C]
        ctx_flat = cn_small.reshape(B, C, tH * tW).permute(0, 2, 1)
        out, _ = self.attn(x_flat, ctx_flat, ctx_flat)
        out_spatial = out.permute(0, 2, 1).reshape(B, C, tH, tW)
        # Upsample back to original resolution
        if H != tH or W != tW:
            out_spatial = F.interpolate(out_spatial, size=(H, W), mode='bilinear', align_corners=False)
        return x + out_spatial


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, use_cross_attn=False):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        self.cross_attn = CrossAttentionBlock(out_ch) if use_cross_attn else None
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x, t_emb, context=None):
        h = self.res1(x, t_emb)
        h = self.res2(h, t_emb)
        if self.cross_attn is not None and context is not None:
            h = self.cross_attn(h, context)
        return h, self.down(h)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, use_cross_attn=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.res1 = ResBlock(out_ch * 2, out_ch, time_dim)  # concat skip
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        self.cross_attn = CrossAttentionBlock(out_ch) if use_cross_attn else None

    def forward(self, x, skip, t_emb, context=None):
        h = self.up(x)
        # Handle size mismatch from downsampling
        if h.shape[2:] != skip.shape[2:]:
            h = F.interpolate(h, size=skip.shape[2:], mode="bilinear", align_corners=False)
        h = torch.cat([h, skip], dim=1)
        h = self.res1(h, t_emb)
        h = self.res2(h, t_emb)
        if self.cross_attn is not None and context is not None:
            h = self.cross_attn(h, context)
        return h


class SourceEncoder(nn.Module):
    """Lightweight encoder to extract multi-scale features from source image
    for cross-attention conditioning."""
    def __init__(self, channels):
        super().__init__()
        # channels = [64, 128, 256, 512]
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1),
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.layers.append(nn.Sequential(
                nn.Conv2d(channels[i], channels[i+1], 4, stride=2, padding=1),
                nn.GroupNorm(8, channels[i+1]),
                nn.SiLU(),
                nn.Conv2d(channels[i+1], channels[i+1], 3, padding=1),
                nn.GroupNorm(8, channels[i+1]),
                nn.SiLU(),
            ))

    def forward(self, x):
        feats = []
        h = self.stem(x)
        feats.append(h)
        for layer in self.layers:
            h = layer(h)
            feats.append(h)
        return feats  # [scale0, scale1, scale2, scale3]


class DiffusionUNet(nn.Module):
    """
    Lightweight UNet denoiser for single-step diffusion anomaly detection.

    Input: noised enhanced image (3ch) concatenated with source image (3ch) = 6ch
    Conditioning: timestep embedding + source encoder features via cross-attention
    Output: predicted noise (3ch)

    ~25M parameters.
    """
    def __init__(self, channels=None):
        super().__init__()
        if channels is None:
            channels = DIFF_CHANNELS  # [64, 128, 256, 512]

        time_dim = channels[0] * 4  # 256

        # Timestep embedding
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(channels[0]),
            nn.Linear(channels[0], time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Source encoder for cross-attention conditioning
        self.src_encoder = SourceEncoder(channels)

        # Input: 6 channels (noised_enh + source concatenated)
        self.input_conv = nn.Conv2d(6, channels[0], 3, padding=1)

        # Encoder (4 scales)
        # Cross-attention at scales 1 and 2 (128 and 256 channels)
        self.down0 = DownBlock(channels[0], channels[0], time_dim, use_cross_attn=False)
        self.down1 = DownBlock(channels[0], channels[1], time_dim, use_cross_attn=True)
        self.down2 = DownBlock(channels[1], channels[2], time_dim, use_cross_attn=True)

        # Bottleneck
        self.mid_res1 = ResBlock(channels[2], channels[3], time_dim)
        self.mid_attn = CrossAttentionBlock(channels[3])
        self.mid_res2 = ResBlock(channels[3], channels[3], time_dim)

        # Decoder
        self.up2 = UpBlock(channels[3], channels[2], time_dim, use_cross_attn=True)
        self.up1 = UpBlock(channels[2], channels[1], time_dim, use_cross_attn=True)
        self.up0 = UpBlock(channels[1], channels[0], time_dim, use_cross_attn=False)

        # Output
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], 3, 3, padding=1),
        )

    def forward(self, x_noised, x_src, t):
        """
        x_noised: [B, 3, H, W] - noised enhanced image
        x_src:    [B, 3, H, W] - source image (condition)
        t:        [B] - integer timesteps
        Returns:  [B, 3, H, W] - predicted noise
        """
        t_emb = self.time_mlp(t)

        # Extract source features for cross-attention
        src_feats = self.src_encoder(x_src)  # list of 4 scales

        # Concat input
        x = torch.cat([x_noised, x_src], dim=1)  # [B, 6, H, W]
        x = self.input_conv(x)                     # [B, C0, H, W]

        # Encoder
        h0, d0 = self.down0(x, t_emb, context=src_feats[0])    # scale 0
        h1, d1 = self.down1(d0, t_emb, context=src_feats[1])   # scale 1
        h2, d2 = self.down2(d1, t_emb, context=src_feats[2])   # scale 2

        # Bottleneck
        mid = self.mid_res1(d2, t_emb)
        mid = self.mid_attn(mid, src_feats[3])
        mid = self.mid_res2(mid, t_emb)

        # Decoder
        u2 = self.up2(mid, h2, t_emb, context=src_feats[2])
        u1 = self.up1(u2, h1, t_emb, context=src_feats[1])
        u0 = self.up0(u1, h0, t_emb, context=src_feats[0])

        return self.out_conv(u0)


# ============================================================================
# NOVEL COMPONENT 3: DIFFUSION TRAINING DATASET (NORMAL PAIRS ONLY)
# ============================================================================

class NormalPairsDataset(Dataset):
    """Dataset of NORMAL (non-anomalous) source-enhanced pairs for
    training the diffusion denoiser.

    The model learns: 'what does a NORMAL enhancement look like?'
    At inference, anomalous enhancements will produce high denoising error.
    """
    def __init__(self, csv_path, src_dir, enh_dir, img_size=DIFF_IMG_SIZE,
                 face_det=None, augment=True):
        self.img_size = img_size
        self.augment = augment
        self.pairs = []  # (src_path, enh_path)

        labels = load_csv(csv_path)
        for oid, anns in labels.items():
            # ONLY normal pairs (no anomalies)
            if anns:
                continue
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if sp and ep:
                self.pairs.append((sp, ep))

        print(f"[NormalPairsDataset] {len(self.pairs)} normal pairs loaded")

    def __len__(self):
        return len(self.pairs)

    def _load_and_crop(self, src_path, enh_path):
        """Load pair, align, random crop to img_size, normalize to [-1, 1]."""
        src = cv2.imread(src_path)
        enh = cv2.imread(enh_path)
        if src is None or enh is None:
            # Fallback: black images
            sz = self.img_size
            return np.zeros((sz,sz,3), np.float32), np.zeros((sz,sz,3), np.float32)

        enh = align(src, enh)
        H, W = src.shape[:2]
        sz = self.img_size

        # If image is smaller than crop size, resize up
        if H < sz or W < sz:
            scale = max(sz/H, sz/W) * 1.1
            src = cv2.resize(src, (int(W*scale), int(H*scale)))
            enh = cv2.resize(enh, (int(W*scale), int(H*scale)))
            H, W = src.shape[:2]

        # Random crop
        if self.augment:
            y0 = random.randint(0, H - sz)
            x0 = random.randint(0, W - sz)
        else:
            y0 = (H - sz) // 2
            x0 = (W - sz) // 2

        src_crop = src[y0:y0+sz, x0:x0+sz]
        enh_crop = enh[y0:y0+sz, x0:x0+sz]

        # Random horizontal flip
        if self.augment and random.random() > 0.5:
            src_crop = cv2.flip(src_crop, 1)
            enh_crop = cv2.flip(enh_crop, 1)

        # BGR -> RGB, normalize to [-1, 1]
        src_crop = cv2.cvtColor(src_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        enh_crop = cv2.cvtColor(enh_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0

        return src_crop, enh_crop

    def __getitem__(self, idx):
        src_path, enh_path = self.pairs[idx % len(self.pairs)]
        src_crop, enh_crop = self._load_and_crop(src_path, enh_path)
        # [H, W, 3] -> [3, H, W]
        src_t = torch.from_numpy(src_crop).permute(2, 0, 1)
        enh_t = torch.from_numpy(enh_crop).permute(2, 0, 1)
        return src_t, enh_t


# ============================================================================
# NOVEL COMPONENT 4: DIFFUSION TRAINING LOOP
# ============================================================================

def train_diffusion_denoiser(csv_path, src_dir, enh_dir, face_det,
                              val_csv=None, val_src=None, val_enh=None):
    """Train the UNet denoiser on normal pairs only."""
    print("\n" + "="*65)
    print("  DIFFUSION DENOISER TRAINING")
    print("  Training on NORMAL pairs only -- learns normal enhancement patterns")
    print("="*65 + "\n")

    dataset = NormalPairsDataset(csv_path, src_dir, enh_dir,
                                 img_size=DIFF_IMG_SIZE, face_det=face_det)

    if len(dataset) < 10:
        print("[WARNING] Too few normal pairs for diffusion training, skipping")
        return None

    # Also add normal pairs from validation if available
    if val_csv and os.path.exists(val_csv):
        val_dataset = NormalPairsDataset(val_csv, val_src, val_enh,
                                          img_size=DIFF_IMG_SIZE, face_det=face_det)
        # Combine: use ConcatDataset
        from torch.utils.data import ConcatDataset
        combined = ConcatDataset([dataset, val_dataset])
        print(f"[Diffusion] Combined train: {len(dataset)} + {len(val_dataset)} = {len(combined)} normal pairs")
    else:
        combined = dataset

    loader = DataLoader(combined, batch_size=DIFF_BATCH, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)

    model = DiffusionUNet().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Diffusion] UNet params: {n_params/1e6:.1f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=DIFF_LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DIFF_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")

    best_loss = float("inf")

    for epoch in range(1, DIFF_EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0

        for src_t, enh_t in loader:
            src_t = src_t.to(DEVICE)
            enh_t = enh_t.to(DEVICE)
            B = src_t.shape[0]

            # Random timestep in [T_MIN, T_MAX]
            t = torch.randint(DIFF_T_MIN, DIFF_T_MAX, (B,), device=DEVICE)

            # Forward diffusion: add noise to enhanced image
            noise = torch.randn_like(enh_t)
            x_noised, _ = q_sample(enh_t, t, noise=noise)

            # Predict noise, conditioned on source
            with torch.amp.autocast("cuda"):
                pred_noise = model(x_noised, src_t, t)
                loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ep_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = ep_loss / max(n_batches, 1)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{DIFF_EPOCHS} | loss={avg_loss:.6f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), DIFF_CKPT)

    print(f"\n[Diffusion] Training complete. Best loss={best_loss:.6f}")
    print(f"[Diffusion] Saved -> {DIFF_CKPT}")

    # Reload best
    model.load_state_dict(torch.load(DIFF_CKPT, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


# ============================================================================
# NOVEL COMPONENT 5: DIFFUSION-BASED ANOMALY MAP GENERATION
# ============================================================================

class DiffusionAnomalyDetector:
    """
    Uses trained diffusion denoiser to detect anomalies.

    Anomaly scoring:
    1. Add noise at fixed timestep(s) to enhanced image
    2. Predict noise using trained model (conditioned on source)
    3. Reconstruct: x_recon = denoise(x_noised, source)
    4. Anomaly map = |x_recon - x_enhanced| in LAB space
    5. Multi-timestep averaging for robustness
    """
    def __init__(self, model, face_det):
        self.model = model
        self.model.eval()
        self.face_det = face_det
        self.patch_size = DIFF_IMG_SIZE

    @torch.no_grad()
    def _get_anomaly_map_single_t(self, src_t, enh_t, t_val):
        """Compute anomaly map at a single timestep."""
        B = src_t.shape[0]
        t = torch.full((B,), t_val, device=DEVICE, dtype=torch.long)

        # Forward diffusion
        noise = torch.randn_like(enh_t)
        x_noised, _ = q_sample(enh_t, t, noise=noise)

        # Predict noise
        with torch.amp.autocast("cuda"):
            pred_noise = self.model(x_noised, src_t, t)

        # Reconstruct x0
        x_recon = predict_x0_from_noise(x_noised, t, pred_noise)
        x_recon = torch.clamp(x_recon, -1.0, 1.0)

        # Anomaly = |reconstruction - original enhanced|
        diff = torch.abs(x_recon - enh_t)  # [B, 3, H, W]
        return diff

    @torch.no_grad()
    def compute_anomaly_map(self, src_bgr, enh_bgr):
        """
        Compute full-resolution anomaly map using sliding window patches.
        Returns anomaly map as numpy array [H, W] in range [0, 1].
        """
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = src_bgr.shape[:2]

        # Convert to RGB float [-1, 1]
        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        enh_rgb = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0

        # For efficiency: resize to manageable size, process, then resize back
        proc_size = min(512, max(H, W))
        scale = proc_size / max(H, W)
        pH, pW = int(H * scale), int(W * scale)
        # Make divisible by 8
        pH = (pH // 8) * 8
        pW = (pW // 8) * 8
        if pH < 32: pH = 32
        if pW < 32: pW = 32

        src_resized = cv2.resize(src_rgb, (pW, pH))
        enh_resized = cv2.resize(enh_rgb, (pW, pH))

        src_t = torch.from_numpy(src_resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        enh_t = torch.from_numpy(enh_resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        # Multi-timestep anomaly map
        amap_accum = torch.zeros(1, 3, pH, pW, device=DEVICE)

        for t_val in DIFF_T_INFER:
            diff = self._get_anomaly_map_single_t(src_t, enh_t, t_val)
            amap_accum += diff

        amap_accum /= len(DIFF_T_INFER)

        # Convert to single-channel anomaly map
        # Use LAB-space difference for perceptual relevance
        amap_np = amap_accum[0].permute(1, 2, 0).cpu().numpy()  # [pH, pW, 3]
        # De-normalize to [0, 255]
        amap_denorm = ((amap_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        # This is actually the absolute diff, already in [0,1] range from the model
        # Just take mean across channels
        amap_gray = amap_np.mean(axis=2)  # [pH, pW]

        # Resize back to original
        amap_full = cv2.resize(amap_gray, (W, H))

        # Normalize to [0, 1]
        amap_min, amap_max = amap_full.min(), amap_full.max()
        if amap_max - amap_min > 1e-6:
            amap_full = (amap_full - amap_min) / (amap_max - amap_min)
        else:
            amap_full = np.zeros((H, W), np.float32)

        return amap_full

    def detect(self, src_bgr, enh_bgr, face_xyxy):
        """
        Full detection pipeline:
        1. Compute anomaly map
        2. Threshold and extract bounding boxes
        3. Return normalized boxes, scores, and placeholder labels
        """
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = enh_bgr.shape[:2]

        amap = self.compute_anomaly_map(src_bgr, enh_bgr)

        # Focus on face region: mask outside face
        fx1, fy1, fx2, fy2 = [int(v) for v in face_xyxy]
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(W, fx2), min(H, fy2)

        face_mask = np.zeros((H, W), np.float32)
        face_mask[fy1:fy2, fx1:fx2] = 1.0
        amap = amap * face_mask

        # Gaussian blur for smoother regions
        amap_smooth = cv2.GaussianBlur(amap, (AMAP_BLUR_K, AMAP_BLUR_K), 0)

        # Adaptive threshold (Otsu on face region)
        face_region = amap_smooth[fy1:fy2, fx1:fx2]
        if face_region.size == 0:
            return [], [], []

        # Otsu threshold
        face_u8 = (face_region * 255).astype(np.uint8)
        thr_val, _ = cv2.threshold(face_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold = thr_val / 255.0
        # Ensure minimum threshold to avoid false positives
        threshold = max(threshold, 0.3)

        binary = (amap_smooth > threshold).astype(np.uint8)

        # Morphological cleanup
        k = np.ones((9, 9), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)

        # Connected components
        num, labels_map, stats, centroids = cv2.connectedComponentsWithStats(binary)

        bxs, scs, lbs = [], [], []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < AMAP_MIN_AREA:
                continue

            bx = int(stats[i, cv2.CC_STAT_LEFT])
            by = int(stats[i, cv2.CC_STAT_TOP])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])

            # Mean anomaly score in this region
            region_scores = amap_smooth[labels_map == i]
            mean_score = float(region_scores.mean())

            # Confidence based on anomaly score
            conf = min(0.90, mean_score * 1.5 + 0.15)

            # Normalize to [0, 1] coords
            bxs.append([bx/W, by/H, (bx+bw)/W, (by+bh)/H])
            scs.append(conf)
            lbs.append(1.0)  # placeholder label, will be classified later

        # Sort by score descending
        if bxs:
            sorted_idx = sorted(range(len(scs)), key=lambda i: scs[i], reverse=True)
            bxs = [bxs[i] for i in sorted_idx[:AMAP_TOP_K]]
            scs = [scs[i] for i in sorted_idx[:AMAP_TOP_K]]
            lbs = [lbs[i] for i in sorted_idx[:AMAP_TOP_K]]

        return bxs, scs, lbs

    def get_severity_from_amap(self, src_bgr, enh_bgr, bbox_xywh):
        """Estimate severity from anomaly map intensity in the given bbox region."""
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = enh_bgr.shape[:2]
        amap = self.compute_anomaly_map(src_bgr, enh_bgr)

        x, y, w, h = bbox_xywh
        x1, y1 = int(max(0, x)), int(max(0, y))
        x2, y2 = int(min(W, x+w)), int(min(H, y+h))

        if x2 <= x1 or y2 <= y1:
            return -2.0

        region = amap[y1:y2, x1:x2]
        mean_val = float(region.mean())

        # Map anomaly intensity to severity [-5, 0]
        # Higher anomaly -> more negative severity
        severity = -5.0 * min(1.0, mean_val * 2.0)
        return max(-5.0, min(0.0, severity))


# ============================================================================
# NOVEL COMPONENT 6: CATEGORY CLASSIFIER
# ============================================================================

class CategoryClassifier(nn.Module):
    """
    Small CNN to classify anomaly category from cropped regions.
    Input: 6-channel (enhanced_crop + diff_crop) at 64x64.
    Output: 5-way classification.
    """
    def __init__(self, num_classes=NUM_CATS):
        super().__init__()
        self.features = nn.Sequential(
            # 6 x 64 x 64
            nn.Conv2d(6, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),  # 32 x 32 x 32

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 64 x 16 x 16

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),  # 128 x 8 x 8

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # 256 x 1 x 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CategoryCropDataset(Dataset):
    """Dataset of cropped anomaly regions with category labels for training
    the category classifier."""
    def __init__(self, csv_path, src_dir, enh_dir, crop_size=CAT_CLS_SIZE, max_n=3000):
        self.crop_size = crop_size
        self.samples = []  # (enh_crop, diff_crop, category_id)

        labels = load_csv(csv_path)
        count = 0

        for oid, anns in labels.items():
            if not anns: continue
            if count >= max_n: break

            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if not sp or not ep: continue

            src = load_bgr(sp)
            enh = load_bgr(ep)
            if src is None or enh is None: continue
            enh = align(src, enh)
            H, W = enh.shape[:2]

            anns = deduplicate_annotations(anns)
            for ann in anns:
                lbl = ann.get("label", {})
                cat = cn2id(lbl.get("画质问题", "结构失真"))
                reg = lbl.get("region")
                if not reg: continue

                bxywh = region_to_xywh(reg)
                bxywh = clamp_xywh(bxywh, W, H)
                x, y, w, h = bxywh
                x1, y1 = int(x), int(y)
                x2, y2 = int(x+w), int(y+h)

                if x2-x1 < 8 or y2-y1 < 8: continue

                enh_crop = enh[y1:y2, x1:x2]
                src_crop = src[y1:y2, x1:x2]

                # Compute diff crop
                enh_lab = cv2.cvtColor(enh_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                src_lab = cv2.cvtColor(src_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                diff_crop = np.abs(enh_lab - src_lab)

                # Resize to crop_size
                enh_crop = cv2.resize(enh_crop, (crop_size, crop_size))
                diff_crop = cv2.resize(diff_crop, (crop_size, crop_size))

                # Normalize
                enh_norm = enh_crop.astype(np.float32) / 127.5 - 1.0
                diff_norm = diff_crop.astype(np.float32) / 30.0 - 1.0  # normalize diff range

                self.samples.append((enh_norm, diff_norm, cat))
                count += 1

        print(f"[CategoryCropDataset] {len(self.samples)} crops loaded")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enh_crop, diff_crop, cat = self.samples[idx]

        # Random horizontal flip
        if random.random() > 0.5:
            enh_crop = cv2.flip(enh_crop, 1)
            diff_crop = cv2.flip(diff_crop, 1)

        # Stack: [6, H, W]
        enh_t = torch.from_numpy(enh_crop).permute(2, 0, 1).float()
        diff_t = torch.from_numpy(diff_crop).permute(2, 0, 1).float()
        x = torch.cat([enh_t, diff_t], dim=0)

        return x, cat


def train_category_classifier(csv_path, src_dir, enh_dir,
                                val_csv=None, val_src=None, val_enh=None):
    """Train category classifier on annotated anomaly crops."""
    print("\n" + "="*65)
    print("  CATEGORY CLASSIFIER TRAINING")
    print("="*65 + "\n")

    dataset = CategoryCropDataset(csv_path, src_dir, enh_dir)
    if len(dataset) < 20:
        print("[WARNING] Too few samples for category classifier")
        return None

    # Add val data if available
    if val_csv and os.path.exists(val_csv):
        val_dataset = CategoryCropDataset(val_csv, val_src, val_enh, max_n=1000)
        from torch.utils.data import ConcatDataset
        combined = ConcatDataset([dataset, val_dataset])
    else:
        combined = dataset

    loader = DataLoader(combined, batch_size=CAT_CLS_BATCH, shuffle=True,
                        num_workers=2, pin_memory=True, drop_last=True)

    model = CategoryClassifier().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CAT_CLS_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CAT_CLS_EPOCHS)

    # Class weights for imbalanced categories
    if hasattr(combined, 'samples'):
        cats = [s[2] for s in combined.samples]
    elif hasattr(dataset, 'samples'):
        cats = [s[2] for s in dataset.samples]
    else:
        cats = []

    if cats:
        from collections import Counter
        cat_counts = Counter(cats)
        total = len(cats)
        weights = torch.tensor([total / (NUM_CATS * max(cat_counts.get(i, 1), 1))
                                for i in range(NUM_CATS)], dtype=torch.float32).to(DEVICE)
    else:
        weights = None

    criterion = nn.CrossEntropyLoss(weight=weights)

    best_loss = float("inf")
    for epoch in range(1, CAT_CLS_EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        correct = 0
        total_samples = 0

        for x, y in loader:
            x = x.to(DEVICE)
            y = torch.tensor(y, dtype=torch.long).to(DEVICE) if not isinstance(y, torch.Tensor) else y.to(DEVICE)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_loss += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total_samples += y.size(0)

        scheduler.step()
        avg_loss = ep_loss / max(len(loader), 1)
        acc = correct / max(total_samples, 1)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{CAT_CLS_EPOCHS} | loss={avg_loss:.4f} | acc={acc:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), CAT_CLS_CKPT)

    print(f"\n[CatCls] Training complete. Best loss={best_loss:.4f}")

    model.load_state_dict(torch.load(CAT_CLS_CKPT, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


class CategoryPredictor:
    """Wrapper to predict categories for detected anomaly boxes."""
    def __init__(self, model, crop_size=CAT_CLS_SIZE):
        self.model = model
        self.model.eval()
        self.crop_size = crop_size

    @torch.no_grad()
    def predict(self, src_bgr, enh_bgr, bbox_xywh):
        """Predict category for a single bounding box."""
        enh_bgr = align(src_bgr, enh_bgr)
        H, W = enh_bgr.shape[:2]

        x, y, w, h = bbox_xywh
        x1, y1 = int(max(0, x)), int(max(0, y))
        x2, y2 = int(min(W, x+w)), int(min(H, y+h))

        if x2-x1 < 4 or y2-y1 < 4:
            return 1  # default: structural distortion

        enh_crop = enh_bgr[y1:y2, x1:x2]
        src_crop = src_bgr[y1:y2, x1:x2]

        enh_lab = cv2.cvtColor(enh_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_lab = cv2.cvtColor(src_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff_crop = np.abs(enh_lab - src_lab)

        enh_crop = cv2.resize(enh_crop, (self.crop_size, self.crop_size))
        diff_crop = cv2.resize(diff_crop, (self.crop_size, self.crop_size))

        enh_norm = enh_crop.astype(np.float32) / 127.5 - 1.0
        diff_norm = diff_crop.astype(np.float32) / 30.0 - 1.0

        enh_t = torch.from_numpy(enh_norm).permute(2, 0, 1).float()
        diff_t = torch.from_numpy(diff_norm).permute(2, 0, 1).float()
        x_in = torch.cat([enh_t, diff_t], dim=0).unsqueeze(0).to(DEVICE)

        logits = self.model(x_in)
        return int(logits.argmax(1).item())


# ============================================================================
# YOLO (same as exp004 but enhanced-only input, not side-by-side)
# ============================================================================

def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det,
                       split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """Build YOLO dataset using side-by-side (src|enh) images."""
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
    print(f"[YOLO {split}] {len(pos_oids)} positive + {len(neg_oids)} negative = {len(selected)} total")

    for oid in tqdm(selected, desc=f"YOLO {split}"):
        anns = labels.get(oid, [])
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not src_path or not enh_path: skipped += 1; continue

        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None: skipped += 1; continue

        enh_r = align(src, enh)
        H, W = enh_r.shape[:2]
        canvas = np.concatenate([src, enh_r], axis=1)
        cH, cW = canvas.shape[:2]

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

        anns = deduplicate_annotations(anns)
        yolo_lines = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            region = lbl.get("region")
            if region:
                bxywh = region_to_xywh(region)
                bxywh[0] += W  # offset to enhanced half
                bxywh = clamp_xywh(bxywh, cW, cH)
            else:
                face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
                bxywh = list(xyxy2xywh(face_xyxy))
                bxywh[0] += W
                bxywh = clamp_xywh(bxywh, cW, cH)

            cx = (bxywh[0] + bxywh[2]/2) / cW
            cy = (bxywh[1] + bxywh[3]/2) / cH
            nw = bxywh[2] / cW
            nh = bxywh[3] / cH
            if nw > 0.001 and nh > 0.001:
                yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(str(lbl_dir/f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()), "train": "train/images", "val": "val/images",
           "nc": NUM_CATS, "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir)/"data.yaml")
    with open(p, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8m @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs ...")
    model = YOLO("yolov8m.pt")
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
        print(f"[YOLO] Loaded checkpoint")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        H, W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)
        canvas = np.concatenate([src_bgr, enh_r], axis=1)

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0])
                lb = int(box.cls[0])
                x1r = x1 - W; x2r = x2 - W
                if x2r <= 0 or x1r >= W: continue
                x1r = max(0., x1r); x2r = min(float(W), x2r)
                y1 = max(0., y1); y2 = min(float(H), y2)
                if x2r-x1r < 4 or y2-y1 < 4: continue
                bxs.append([x1r/W, y1/H, x2r/W, y2/H])
                scs.append(sc)
                lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(canvas)
        if tta:
            fb, fs, fl = _run(cv2.flip(canvas, 1))
            for b, s, l in zip(fb, fs, fl):
                bxs.append([1-b[2], b[1], 1-b[0], b[3]])
                scs.append(s * 0.9)
                lbs.append(l)
        return bxs, scs, lbs


# ============================================================================
# WBF FUSION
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
                            score=float(score),
                            category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ============================================================================
# MASTER PIPELINE
# ============================================================================

class MasterPipeline:
    """
    3-way fusion pipeline: Diffusion + YOLO + CV-diff

    The diffusion detector provides unsupervised anomaly localization
    based on learned normal enhancement patterns. Combined with YOLO
    for supervised detection and CV-diff as a fallback.
    """
    def __init__(self, diff_det, yolo_det, cat_pred, face_det, diff_an,
                 sev_est, use_tta=True):
        self.diff_det = diff_det
        self.yolo_det = yolo_det
        self.cat_pred = cat_pred
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est
        self.use_tta = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0, bboxes=[],
                     category_ids=[], scores=[], severities=[])

        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None:
            return empty

        H, W = enh.shape[:2]
        enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # --- Detector 1: Diffusion anomaly ---
        d_bxs, d_scs, d_lbs = [], [], []
        if self.diff_det is not None:
            try:
                d_bxs, d_scs, d_lbs = self.diff_det.detect(src, enh_r, face_xy)
                # Classify categories for diffusion detections
                if self.cat_pred is not None:
                    for i in range(len(d_bxs)):
                        bx = d_bxs[i]
                        bbox_xywh = [bx[0]*W, bx[1]*H, (bx[2]-bx[0])*W, (bx[3]-bx[1])*H]
                        cat = self.cat_pred.predict(src, enh_r, bbox_xywh)
                        d_lbs[i] = float(cat)
            except Exception as e:
                d_bxs, d_scs, d_lbs = [], [], []

        # --- Detector 2: YOLO ---
        try:
            y_bxs, y_scs, y_lbs = self.yolo_det.detect(src, enh_r, tta=self.use_tta)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # --- Detector 3: CV diff ---
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # --- Decision: has anomaly? ---
        has_anomaly = (bool(d_bxs) or bool(y_bxs) or
                       (cv_anom and cv_score > CV_DIFF_THRESH))
        if not has_anomaly:
            return empty

        # --- WBF fusion: [diffusion, yolo, cv] ---
        fused = wbf_fuse(
            [d_bxs, y_bxs, c_bxs],
            [d_scs, y_scs, c_scs],
            [d_lbs, y_lbs, c_lbs],
            W, H
        )

        if not fused:
            # Fallback: whole face bbox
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

            # Get diffusion-based severity if available
            diff_sev = None
            if self.diff_det is not None:
                try:
                    diff_sev = self.diff_det.get_severity_from_amap(src, enh_r, bxywh)
                except:
                    diff_sev = None

            severity = d.get("_sev") or self.sev_est.fuse(cv_sev, diff_sev)

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ============================================================================
# VALIDATION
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
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP / (TP + FP + 1e-9)
    r = TP / (TP + FN + 1e-9)
    f1 = 2*p*r / (p + r + 1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*65)
    print("  EXP012 -- Single-Step Diffusion Anomaly Detection")
    print("  Novel: Diffusion denoiser trained on normal pairs only")
    print("  Fusion: Diffusion(0.45) + YOLO(0.35) + CV(0.20)")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ── Phase 1: Severity estimator training ──
    print("\n[Phase 1/5] Training severity estimator ...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 2: Diffusion denoiser training (NOVEL) ──
    print("\n[Phase 2/5] Training diffusion denoiser on normal pairs ...")
    diff_model = None
    if os.path.exists(TRAIN_CSV):
        diff_model = train_diffusion_denoiser(
            TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, face_det,
            val_csv=VAL_CSV if os.path.exists(VAL_CSV) else None,
            val_src=VAL_SRC_DIR, val_enh=VAL_ENH_DIR
        )
    elif os.path.exists(DIFF_CKPT):
        print("[Diffusion] Loading pre-trained checkpoint ...")
        diff_model = DiffusionUNet().to(DEVICE)
        diff_model.load_state_dict(torch.load(DIFF_CKPT, map_location=DEVICE, weights_only=True))
        diff_model.eval()

    # ── Phase 3: Category classifier training (NOVEL) ──
    print("\n[Phase 3/5] Training category classifier ...")
    cat_model = None
    if os.path.exists(TRAIN_CSV):
        cat_model = train_category_classifier(
            TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
            val_csv=VAL_CSV if os.path.exists(VAL_CSV) else None,
            val_src=VAL_SRC_DIR, val_enh=VAL_ENH_DIR
        )
    elif os.path.exists(CAT_CLS_CKPT):
        print("[CatCls] Loading pre-trained checkpoint ...")
        cat_model = CategoryClassifier().to(DEVICE)
        cat_model.load_state_dict(torch.load(CAT_CLS_CKPT, map_location=DEVICE, weights_only=True))
        cat_model.eval()

    # ── Phase 4: YOLO training ──
    print("\n[Phase 4/5] Training YOLOv8m ...")
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                           YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                               YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"

    # ── Phase 5: Inference ──
    print("\n[Phase 5/5] Running inference ...")

    # Build detectors
    diff_det = None
    if diff_model is not None:
        diff_det = DiffusionAnomalyDetector(diff_model, face_det)

    cat_pred = None
    if cat_model is not None:
        cat_pred = CategoryPredictor(cat_model)

    yolo_det = YOLODetector(yolo_ckpt)

    pipeline = MasterPipeline(
        diff_det=diff_det,
        yolo_det=yolo_det,
        cat_pred=cat_pred,
        face_det=face_det,
        diff_an=diff_an,
        sev_est=sev_est,
        use_tta=True,
    )

    # Validate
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

    # Save output
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    n_det = sum(len(p["bboxes"]) for p in predictions)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP012 Diffusion Anomaly Detection")
    print(f"  Total: {len(predictions)} images | Anomalous: {n_anom} | Detections: {n_det} | Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
