#!/usr/bin/env python3
"""
+===============================================================================+
|  EXP010 -- DFM-CLIP: Differentiable Feature Matching for Face Anomaly Det.   |
|  NTIRE CVPR 2026  |  Kaggle H100                                             |
+===============================================================================+
|  NOVELTY: Inspired by DFM (CVPR 2025) -- uses CLIP ViT-B/16 patch features  |
|  for reference-based anomaly detection via differentiable matching.           |
|                                                                               |
|  Core idea: Extract multi-scale patch features from CLIP for both source     |
|  (reference) and enhanced (query) images. For each query patch, find K       |
|  nearest reference patches. Anomaly = 1 - max_similarity.                    |
|                                                                               |
|  Architecture:                                                                |
|    1. CLIP ViT-B/16 frozen feature extractor (layers 6 + 11)                |
|    2. Differentiable matching module (learned temperature + aggregation)      |
|    3. Anomaly map -> detection head (cls + bbox + severity)                   |
|    4. Pseudo anomaly generation for training (PatchGuard-inspired)            |
|                                                                               |
|  Fusion: 3-way WBF [dfm=0.55, yolo=0.30, cv=0.15]                           |
|  YOLO: v8m on enhanced-only (NOT side-by-side) for diversity                 |
|  NO VLM -- save compute for better detection training                        |
+===============================================================================+
"""

import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies ...")
_pip("open-clip-torch", "timm")
_pip("insightface", "onnxruntime-gpu")
_pip("ultralytics>=8.4.0")
_pip("ensemble-boxes", "scikit-learn", "albumentations", "scikit-image")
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
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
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
DFM_CKPT      = f"{WORK_DIR}/dfm_best.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# ── Hyperparams ──
CLIP_MODEL    = "ViT-B-16"
CLIP_PRETRAIN = "laion2b_s34b_b88k"
CLIP_SIZE     = 224          # CLIP native
PATCH_GRID    = 14           # 224/16 = 14
FEAT_DIM_L6   = 768          # ViT-B hidden dim
FEAT_DIM_L11  = 768
K_NEIGHBORS   = 5            # top-K matching

# DFM training
DFM_PHASE1_EPOCHS = 40
DFM_PHASE2_EPOCHS = 20
DFM_BATCH     = 16
DFM_LR        = 2e-4
DFM_LR_PHASE2 = 1e-5
PSEUDO_ANOMALY_RATIO = 0.30

# YOLO (enhanced-only, NOT side-by-side)
YOLO_EPOCHS    = 80
YOLO_IMGSZ     = 640
YOLO_BATCH     = 16
YOLO_PATIENCE  = 25
NEG_SAMPLE_RATIO = 0.15

MAX_BBOXES      = 10
DFM_CONF_FLOOR  = 0.10
YOLO_CONF_FLOOR = 0.10
CV_DIFF_THRESH  = 4.0
CV_SSIM_THRESH  = 0.92

WBF_WEIGHTS    = [0.55, 0.30, 0.15]  # dfm, yolo, cv
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05

CAT_CN2ID = {"错误生成模糊人像":0, "结构失真":1, "面部伪影":2, "面部纹理异常":3, "面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation", 1:"Structural Distortion",
             2:"Facial Artifacts", 3:"Facial Texture Abnormalities", 4:"Facial Color Difference"}
NUM_CATS = 5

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

def iou(a, b):
    ax1, ay1, ax2, ay2 = xywh2xyxy(a); bx1, by1, bx2, by2 = xywh2xyxy(b)
    inter = max(0, min(ax2, bx2)-max(ax1, bx1)) * max(0, min(ay2, by2)-max(ay1, by1))
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter / union if union > 0 else 0.0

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
        else:
            unique.append(ann)
    return unique


# ============================================================================
# Face Detector (same as exp004)
# ============================================================================
class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640, 640))
        print("[FaceDetector] Ready")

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


# ============================================================================
# CV Diff Analyzer (same as exp004)
# ============================================================================
class DiffAnalyzer:
    def quick_check(self, src, enh, face_xyxy):
        enh = align(src, enh)
        st = self.region_stats(src, enh, face_xyxy)
        if not st["valid"]: return False, 0.0
        score = st["mean_diff"]*0.6 + (1-st["ssim"])*30.0*0.4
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
        cd = float(np.sqrt(dl[:,:,1]**2 + dl[:,:,2]**2).mean())
        ld = float(dl[:,:,0].mean()); md = (ld + cd) / 2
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
        if fx2-fx1 < 16 or fy2-fy1 < 16: return []
        sf = src[fy1:fy2, fx1:fx2]; ef = enh[fy1:fy2, fx1:fx2]
        sl = cv2.cvtColor(sf, cv2.COLOR_BGR2LAB).astype(np.float32)
        el = cv2.cvtColor(ef, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.abs(sl - el).mean(axis=2)
        ds = cv2.GaussianBlur(diff, (21, 21), 0)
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
        return np.array([
            min(st["mean_diff"]/60., 1.), max(0., 1.-st["ssim"]),
            min(st["color_diff"]/30., 1.), min(abs(math.log(max(st["tex_ratio"], 1e-3)))/2., 1.),
            min(st["lum_diff"]/50., 1.), min(st["lap_diff"]/60., 1.),
            min(st["mean_diff"]/30., 1.), float(st["ssim"] < 0.80)
        ], np.float32)


# ============================================================================
# Severity Estimator (same as exp004)
# ============================================================================
class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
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
            self.iso.fit(raw.reshape(-1, 1), labels)
        except: self.iso = None
        self.fitted = True
        print(f"[SevEst] Final MAE={float(np.abs(self._predict_np(feats)-labels).mean()):.4f}")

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

    def fuse(self, cv_sev, other_sev):
        if other_sev is None: return cv_sev
        return float(max(-5., min(0., 0.40*cv_sev + 0.60*other_sev)))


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
# CLIP Feature Extractor with Multi-Scale Hook
# ============================================================================
class CLIPFeatureExtractor(nn.Module):
    """
    Extracts patch-level features from CLIP ViT-B/16 at layers 6 and 11.
    Output: (B, 196, 768) per layer  (14x14 patches for 224x224 input)
    """
    def __init__(self):
        super().__init__()
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_PRETRAIN)
        self.visual = model.visual
        self.preprocess = preprocess
        # Freeze everything
        for p in self.visual.parameters():
            p.requires_grad = False
        self.visual.eval()

        # Hook storage
        self._features_l6 = None
        self._features_l11 = None

        # Register hooks on transformer blocks
        # open_clip ViT: visual.transformer.resblocks[i]
        self.visual.transformer.resblocks[6].register_forward_hook(self._hook_l6)
        self.visual.transformer.resblocks[11].register_forward_hook(self._hook_l11)

    def _hook_l6(self, module, input, output):
        self._features_l6 = output

    def _hook_l11(self, module, input, output):
        self._features_l11 = output

    @torch.no_grad()
    def forward(self, x):
        """
        x: (B, 3, 224, 224) -- already preprocessed
        Returns: feat_l6 (B, 196, 768), feat_l11 (B, 196, 768)
        """
        # Run forward pass to trigger hooks
        _ = self.visual(x)

        # open_clip ViT output shape: (seq_len, batch, dim) for resblocks
        # seq_len = 1 (cls) + 196 (patches)
        f6 = self._features_l6   # (seq, B, dim) or (B, seq, dim)
        f11 = self._features_l11

        # Handle both possible shapes
        if f6.dim() == 3:
            if f6.shape[0] != x.shape[0]:
                # (seq, B, dim) -> (B, seq, dim)
                f6 = f6.permute(1, 0, 2)
                f11 = f11.permute(1, 0, 2)

        # Remove CLS token -- keep only patch tokens
        f6 = f6[:, 1:, :]    # (B, 196, 768)
        f11 = f11[:, 1:, :]

        return f6, f11

    def unfreeze_last_n(self, n=2):
        """Unfreeze last n transformer blocks for phase 2 fine-tuning."""
        total = len(self.visual.transformer.resblocks)
        for i in range(total - n, total):
            for p in self.visual.transformer.resblocks[i].parameters():
                p.requires_grad = True
        ct = sum(1 for p in self.visual.parameters() if p.requires_grad)
        print(f"[CLIP] Unfroze last {n} blocks, {ct} trainable params")


# ============================================================================
# Differentiable Feature Matching Module
# ============================================================================
class DFMModule(nn.Module):
    """
    For each query patch (enhanced), find K nearest reference patches (source).
    Anomaly score = 1 - max_cosine_similarity (with learned temperature).
    Multi-scale aggregation from layer 6 and layer 11.
    """
    def __init__(self, feat_dim=768, k=K_NEIGHBORS):
        super().__init__()
        self.k = k
        # Learned temperature per scale (initialized to 1/sqrt(dim))
        self.temp_l6 = nn.Parameter(torch.tensor(1.0 / math.sqrt(feat_dim)))
        self.temp_l11 = nn.Parameter(torch.tensor(1.0 / math.sqrt(feat_dim)))

        # Learned aggregation weights for multi-scale
        self.scale_weight = nn.Parameter(torch.tensor([0.4, 0.6]))  # l6=texture, l11=semantic

        # Feature projection (lightweight, keeps dim but refines)
        self.proj_q = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )
        self.proj_r = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.LayerNorm(feat_dim),
            nn.GELU(),
            nn.Linear(feat_dim, feat_dim),
        )

    def match_one_scale(self, query, ref, temp):
        """
        query: (B, N, D) -- enhanced patches
        ref:   (B, M, D) -- source patches
        temp:  scalar -- learned temperature
        Returns: anomaly_scores (B, N) in [0, 1]
        """
        # L2 normalize
        q = F.normalize(query, dim=-1)
        r = F.normalize(ref, dim=-1)

        # Cosine similarity: (B, N, M)
        sim = torch.bmm(q, r.transpose(1, 2)) / (torch.abs(temp) + 1e-6)

        # Top-K similarities
        topk_sim, _ = sim.topk(min(self.k, sim.shape[-1]), dim=-1)  # (B, N, K)

        # Max similarity as matching score
        max_sim = topk_sim[:, :, 0]  # (B, N)

        # Also use mean of top-K for robustness
        mean_topk = topk_sim.mean(dim=-1)  # (B, N)

        # Combine: weighted average of max and mean
        match_score = 0.6 * max_sim + 0.4 * mean_topk

        # Anomaly = inverse of match quality
        # Clamp to avoid numerical issues
        anomaly = 1.0 - torch.clamp(match_score, 0.0, 1.0)
        return anomaly

    def forward(self, query_l6, query_l11, ref_l6, ref_l11):
        """
        All inputs: (B, 196, 768)
        Returns: anomaly_map (B, 196) -- per-patch anomaly scores
        """
        # Project features
        q_l6 = self.proj_q(query_l6)
        q_l11 = self.proj_q(query_l11)
        r_l6 = self.proj_r(ref_l6)
        r_l11 = self.proj_r(ref_l11)

        # Match at each scale
        anom_l6 = self.match_one_scale(q_l6, r_l6, self.temp_l6)     # (B, 196)
        anom_l11 = self.match_one_scale(q_l11, r_l11, self.temp_l11)  # (B, 196)

        # Weighted multi-scale aggregation
        w = F.softmax(self.scale_weight, dim=0)
        anomaly_map = w[0] * anom_l6 + w[1] * anom_l11  # (B, 196)

        return anomaly_map


# ============================================================================
# Detection Head: anomaly map -> bboxes + categories + severity
# ============================================================================
class DetectionHead(nn.Module):
    """
    Takes 14x14 anomaly map + features, produces:
    - classification: 5 categories per spatial location
    - bbox regression: LTRB offsets
    - severity: per-location regression
    - binary anomaly: per-location
    """
    def __init__(self, feat_dim=768):
        super().__init__()
        # Upsample: 14x14 -> 28x28 -> 56x56
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(feat_dim + 1, 256, 4, 2, 1),  # +1 for anomaly map channel
            nn.BatchNorm2d(256), nn.GELU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128), nn.GELU(),
        )

        # Detection conv layers
        self.det_conv = nn.Sequential(
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.GELU(),
        )

        # Output heads
        self.cls_head = nn.Conv2d(64, NUM_CATS, 1)      # category classification
        self.bbox_head = nn.Conv2d(64, 4, 1)             # LTRB offsets
        self.sev_head = nn.Conv2d(64, 1, 1)              # severity
        self.binary_head = nn.Conv2d(64, 1, 1)           # binary anomaly

    def forward(self, anomaly_map, features):
        """
        anomaly_map: (B, 196) -- patch-level anomaly scores
        features:    (B, 196, 768) -- patch features from CLIP layer 11
        Returns dict of spatial predictions at 56x56
        """
        B = anomaly_map.shape[0]

        # Reshape anomaly map to spatial: (B, 1, 14, 14)
        amap = anomaly_map.view(B, 1, PATCH_GRID, PATCH_GRID)

        # Reshape features to spatial: (B, 768, 14, 14)
        feat = features.view(B, PATCH_GRID, PATCH_GRID, -1).permute(0, 3, 1, 2)

        # Use anomaly map as attention weight on features
        feat_attended = feat * (1.0 + amap)  # boost anomalous regions

        # Concatenate anomaly map channel
        x = torch.cat([feat_attended, amap], dim=1)  # (B, 769, 14, 14)

        # Upsample + detect
        x = self.upsample(x)    # (B, 128, 56, 56)
        x = self.det_conv(x)    # (B, 64, 56, 56)

        cls_logits = self.cls_head(x)     # (B, 5, 56, 56)
        bbox_pred = self.bbox_head(x)     # (B, 4, 56, 56) -- LTRB
        sev_pred = self.sev_head(x)       # (B, 1, 56, 56)
        binary_pred = self.binary_head(x) # (B, 1, 56, 56)

        return {
            "cls": cls_logits,
            "bbox": bbox_pred,
            "severity": sev_pred,
            "binary": binary_pred,
            "anomaly_map_14": amap,
        }


# ============================================================================
# Full DFM Model
# ============================================================================
class DFMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.clip = CLIPFeatureExtractor()
        self.dfm = DFMModule()
        self.head = DetectionHead()

    def forward(self, src_img, enh_img):
        """
        src_img, enh_img: (B, 3, 224, 224) preprocessed
        """
        with torch.no_grad() if not any(p.requires_grad for p in self.clip.visual.parameters()) else torch.enable_grad():
            ref_l6, ref_l11 = self.clip(src_img)
            query_l6, query_l11 = self.clip(enh_img)

        anomaly_map = self.dfm(query_l6, query_l11, ref_l6, ref_l11)
        preds = self.head(anomaly_map, query_l11)
        preds["anomaly_scores"] = anomaly_map
        return preds

    def phase2_unfreeze(self):
        self.clip.unfreeze_last_n(2)


# ============================================================================
# Dataset for DFM Training
# ============================================================================
class DFMDataset(Dataset):
    """
    Loads source/enhanced pairs, converts to CLIP-ready tensors.
    Creates ground truth: binary anomaly map, bboxes, categories, severities.
    Includes pseudo anomaly generation.
    """
    def __init__(self, records, clip_preprocess, augment=True, pseudo_ratio=PSEUDO_ANOMALY_RATIO):
        """
        records: list of dict with keys:
            oid, src_path, enh_path, has_anomaly, anns (list of annotations)
            W, H (original image dims)
        """
        self.records = records
        self.preprocess = clip_preprocess
        self.augment = augment
        self.pseudo_ratio = pseudo_ratio
        # Collect all enhanced paths for patch donor pool
        self.all_enh_paths = [r["enh_path"] for r in records if r.get("enh_path")]

    def __len__(self):
        return len(self.records)

    def _load_and_preprocess(self, path):
        """Load image, convert to RGB PIL, apply CLIP preprocess."""
        img = Image.open(path).convert("RGB")
        return self.preprocess(img)

    def _generate_pseudo_anomaly(self, enh_pil):
        """
        Paste a random patch from another face image to create synthetic anomaly.
        Returns modified image and anomaly bbox (in 224x224 space).
        """
        # Pick random donor
        donor_path = random.choice(self.all_enh_paths)
        try:
            donor = Image.open(donor_path).convert("RGB").resize((CLIP_SIZE, CLIP_SIZE))
        except:
            return enh_pil, None

        enh_arr = np.array(enh_pil.resize((CLIP_SIZE, CLIP_SIZE)))
        donor_arr = np.array(donor)

        # Random patch size: 20-60% of image
        pw = random.randint(CLIP_SIZE // 5, CLIP_SIZE * 3 // 5)
        ph = random.randint(CLIP_SIZE // 5, CLIP_SIZE * 3 // 5)

        # Random position in donor
        dx = random.randint(0, max(0, CLIP_SIZE - pw))
        dy = random.randint(0, max(0, CLIP_SIZE - ph))
        patch = donor_arr[dy:dy+ph, dx:dx+pw]

        # Random position in target
        tx = random.randint(0, max(0, CLIP_SIZE - pw))
        ty = random.randint(0, max(0, CLIP_SIZE - ph))

        # Alpha blend for more realistic paste
        alpha = random.uniform(0.5, 0.9)
        enh_arr[ty:ty+ph, tx:tx+pw] = (
            alpha * patch + (1-alpha) * enh_arr[ty:ty+ph, tx:tx+pw]
        ).astype(np.uint8)

        result = Image.fromarray(enh_arr)
        bbox = [tx, ty, pw, ph]  # in 224x224 space
        return result, bbox

    def _make_gt_maps(self, anns, W, H):
        """
        Create ground truth maps at 56x56 resolution from annotations.
        """
        gt_binary = np.zeros((56, 56), dtype=np.float32)
        gt_cls = np.full((56, 56), -1, dtype=np.int64)  # -1 = no class
        gt_sev = np.zeros((56, 56), dtype=np.float32)
        gt_bboxes = []  # list of (cat_id, x, y, w, h) normalized to [0,1]

        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            sev = max(-5., min(0., float(lbl.get("严重程度打分", "-2") or "-2")))
            reg = lbl.get("region")

            if reg:
                bxywh = region_to_xywh(reg)
                bxywh = clamp_xywh(bxywh, W, H)
            else:
                bxywh = [0., 0., float(W), float(H)]

            # Normalize to [0,1]
            nx = bxywh[0] / W; ny = bxywh[1] / H
            nw = bxywh[2] / W; nh = bxywh[3] / H
            gt_bboxes.append((cat_id, sev, nx, ny, nw, nh))

            # Fill in 56x56 maps
            gx1 = int(nx * 56); gy1 = int(ny * 56)
            gx2 = min(56, int((nx + nw) * 56)); gy2 = min(56, int((ny + nh) * 56))
            gx1 = max(0, gx1); gy1 = max(0, gy1)
            if gx2 <= gx1: gx2 = min(56, gx1 + 1)
            if gy2 <= gy1: gy2 = min(56, gy1 + 1)

            gt_binary[gy1:gy2, gx1:gx2] = 1.0
            gt_cls[gy1:gy2, gx1:gx2] = cat_id
            gt_sev[gy1:gy2, gx1:gx2] = sev

        return gt_binary, gt_cls, gt_sev, gt_bboxes

    def _make_pseudo_gt(self, bbox_224):
        """Create GT from pseudo anomaly bbox in 224x224 space."""
        gt_binary = np.zeros((56, 56), dtype=np.float32)
        gt_cls = np.full((56, 56), -1, dtype=np.int64)
        gt_sev = np.zeros((56, 56), dtype=np.float32)

        tx, ty, pw, ph = bbox_224
        # Map to 56x56
        sx1 = int(tx / CLIP_SIZE * 56); sy1 = int(ty / CLIP_SIZE * 56)
        sx2 = min(56, int((tx + pw) / CLIP_SIZE * 56))
        sy2 = min(56, int((ty + ph) / CLIP_SIZE * 56))
        sx1 = max(0, sx1); sy1 = max(0, sy1)
        if sx2 <= sx1: sx2 = min(56, sx1 + 1)
        if sy2 <= sy1: sy2 = min(56, sy1 + 1)

        gt_binary[sy1:sy2, sx1:sx2] = 1.0
        cat = random.randint(0, NUM_CATS - 1)
        gt_cls[sy1:sy2, sx1:sx2] = cat
        gt_sev[sy1:sy2, sx1:sx2] = random.uniform(-4.0, -1.0)

        nx = tx / CLIP_SIZE; ny = ty / CLIP_SIZE
        nw = pw / CLIP_SIZE; nh = ph / CLIP_SIZE
        gt_bboxes = [(cat, -2.5, nx, ny, nw, nh)]
        return gt_binary, gt_cls, gt_sev, gt_bboxes

    def __getitem__(self, idx):
        rec = self.records[idx]
        src_path = rec["src_path"]
        enh_path = rec["enh_path"]
        has_anomaly = rec["has_anomaly"]
        anns = rec.get("anns", [])
        W, H = rec.get("W", 512), rec.get("H", 512)

        # Load source (always clean)
        try:
            src_tensor = self._load_and_preprocess(src_path)
        except:
            src_tensor = torch.zeros(3, CLIP_SIZE, CLIP_SIZE)

        # Enhanced + potential pseudo anomaly
        use_pseudo = (not has_anomaly and self.augment and
                      random.random() < self.pseudo_ratio and len(self.all_enh_paths) > 10)

        if use_pseudo:
            try:
                enh_pil = Image.open(enh_path).convert("RGB")
                enh_pil_mod, pseudo_bbox = self._generate_pseudo_anomaly(enh_pil)
                if pseudo_bbox is not None:
                    enh_tensor = self.preprocess(enh_pil_mod)
                    gt_binary, gt_cls, gt_sev, gt_bboxes = self._make_pseudo_gt(pseudo_bbox)
                    has_anomaly = True
                else:
                    enh_tensor = self._load_and_preprocess(enh_path)
                    gt_binary = np.zeros((56, 56), dtype=np.float32)
                    gt_cls = np.full((56, 56), -1, dtype=np.int64)
                    gt_sev = np.zeros((56, 56), dtype=np.float32)
                    gt_bboxes = []
            except:
                enh_tensor = torch.zeros(3, CLIP_SIZE, CLIP_SIZE)
                gt_binary = np.zeros((56, 56), dtype=np.float32)
                gt_cls = np.full((56, 56), -1, dtype=np.int64)
                gt_sev = np.zeros((56, 56), dtype=np.float32)
                gt_bboxes = []
        else:
            try:
                enh_tensor = self._load_and_preprocess(enh_path)
            except:
                enh_tensor = torch.zeros(3, CLIP_SIZE, CLIP_SIZE)

            if has_anomaly and anns:
                gt_binary, gt_cls, gt_sev, gt_bboxes = self._make_gt_maps(anns, W, H)
            else:
                gt_binary = np.zeros((56, 56), dtype=np.float32)
                gt_cls = np.full((56, 56), -1, dtype=np.int64)
                gt_sev = np.zeros((56, 56), dtype=np.float32)
                gt_bboxes = []

        return {
            "src": src_tensor,
            "enh": enh_tensor,
            "gt_binary": torch.tensor(gt_binary, dtype=torch.float32),
            "gt_cls": torch.tensor(gt_cls, dtype=torch.long),
            "gt_sev": torch.tensor(gt_sev, dtype=torch.float32),
            "has_anomaly": torch.tensor(float(has_anomaly), dtype=torch.float32),
        }


def build_dfm_records(csv_path, src_dir, enh_dir, max_n=None):
    """Build record list for DFM dataset."""
    labels = load_csv(csv_path)
    records = []
    for oid, anns in labels.items():
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png", "_src.png"))
        if not sp or not ep: continue
        # Get image dims
        img = cv2.imread(ep)
        if img is None: continue
        H, W = img.shape[:2]
        del img

        anns = deduplicate_annotations(anns)
        records.append({
            "oid": oid,
            "src_path": sp,
            "enh_path": ep,
            "has_anomaly": bool(anns),
            "anns": anns,
            "W": W,
            "H": H,
        })
    random.seed(42)
    random.shuffle(records)
    if max_n: records = records[:max_n]
    n_pos = sum(1 for r in records if r["has_anomaly"])
    print(f"[DFM Records] {len(records)} total ({n_pos} positive, {len(records)-n_pos} negative)")
    return records


# ============================================================================
# Loss Functions
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma

    def forward(self, logits, targets, mask=None):
        """
        logits: (B, C, H, W)
        targets: (B, H, W) with class indices, -1 = ignore
        """
        B, C, H, W = logits.shape
        # Flatten
        logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, C)
        targets_flat = targets.reshape(-1)

        # Filter valid (non-ignored)
        valid = targets_flat >= 0
        if not valid.any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        logits_v = logits_flat[valid]
        targets_v = targets_flat[valid]

        ce = F.cross_entropy(logits_v, targets_v, reduction='none')
        pt = torch.exp(-ce)
        focal = self.alpha * (1 - pt) ** self.gamma * ce
        return focal.mean()


class GIoULoss(nn.Module):
    def forward(self, pred, target, mask):
        """Simplified GIoU on LTRB predictions where mask is true."""
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        pred_m = pred[mask]   # (N, 4)
        target_m = target[mask]

        # Ensure positive
        pred_m = pred_m.abs()
        target_m = target_m.abs()

        # LTRB -> area
        pred_area = (pred_m[:, 0] + pred_m[:, 2]) * (pred_m[:, 1] + pred_m[:, 3])
        target_area = (target_m[:, 0] + target_m[:, 2]) * (target_m[:, 1] + target_m[:, 3])

        # Intersection
        inter_w = torch.min(pred_m[:, 0], target_m[:, 0]) + torch.min(pred_m[:, 2], target_m[:, 2])
        inter_h = torch.min(pred_m[:, 1], target_m[:, 1]) + torch.min(pred_m[:, 3], target_m[:, 3])
        inter = inter_w * inter_h

        union = pred_area + target_area - inter + 1e-6
        iou_val = inter / union

        # Enclosing box
        enc_w = torch.max(pred_m[:, 0], target_m[:, 0]) + torch.max(pred_m[:, 2], target_m[:, 2])
        enc_h = torch.max(pred_m[:, 1], target_m[:, 1]) + torch.max(pred_m[:, 3], target_m[:, 3])
        enc_area = enc_w * enc_h + 1e-6

        giou = iou_val - (enc_area - union) / enc_area
        return (1 - giou).mean()


def compute_loss(preds, batch):
    """
    Compute combined loss:
    - Focal loss for classification
    - BCE for binary anomaly map
    - SmoothL1 for severity
    - GIoU for bbox (simplified)
    """
    device = preds["cls"].device
    gt_binary = batch["gt_binary"].to(device)     # (B, 56, 56)
    gt_cls = batch["gt_cls"].to(device)            # (B, 56, 56)
    gt_sev = batch["gt_sev"].to(device)            # (B, 56, 56)
    has_anomaly = batch["has_anomaly"].to(device)   # (B,)

    # 1. Binary anomaly map loss (BCE)
    binary_pred = preds["binary"].squeeze(1)  # (B, 56, 56)
    loss_binary = F.binary_cross_entropy_with_logits(binary_pred, gt_binary)

    # 2. Classification loss (Focal)
    focal_fn = FocalLoss()
    loss_cls = focal_fn(preds["cls"], gt_cls)

    # 3. Severity loss (SmoothL1 on anomalous regions only)
    sev_pred = preds["severity"].squeeze(1)  # (B, 56, 56)
    sev_mask = gt_binary > 0.5
    if sev_mask.any():
        loss_sev = F.smooth_l1_loss(sev_pred[sev_mask], gt_sev[sev_mask])
    else:
        loss_sev = torch.tensor(0.0, device=device)

    # 4. Anomaly map consistency: encourage high anomaly scores where GT says anomaly
    amap_14 = preds["anomaly_map_14"].squeeze(1)  # (B, 14, 14)
    gt_binary_14 = F.interpolate(
        gt_binary.unsqueeze(1), size=(PATCH_GRID, PATCH_GRID), mode='nearest'
    ).squeeze(1)  # (B, 14, 14)
    loss_amap = F.binary_cross_entropy(
        torch.clamp(amap_14, 1e-6, 1-1e-6), gt_binary_14
    )

    # Weighted sum
    total = 2.0 * loss_binary + 1.5 * loss_cls + 1.0 * loss_sev + 1.5 * loss_amap
    return total, {
        "binary": loss_binary.item(),
        "cls": loss_cls.item(),
        "sev": loss_sev.item(),
        "amap": loss_amap.item(),
        "total": total.item(),
    }


# ============================================================================
# DFM Training
# ============================================================================
def train_dfm(model, train_records, val_records, ckpt_path):
    """Two-phase training of the DFM model."""
    print(f"\n{'='*65}")
    print(f"  DFM Training: Phase 1 ({DFM_PHASE1_EPOCHS} ep) + Phase 2 ({DFM_PHASE2_EPOCHS} ep)")
    print(f"  Train: {len(train_records)}, Val: {len(val_records)}")
    print(f"{'='*65}\n")

    # Get CLIP preprocess from model
    preprocess = model.clip.preprocess

    train_ds = DFMDataset(train_records, preprocess, augment=True)
    val_ds = DFMDataset(val_records, preprocess, augment=False, pseudo_ratio=0.0)

    train_dl = DataLoader(train_ds, batch_size=DFM_BATCH, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=DFM_BATCH, shuffle=False,
                        num_workers=2, pin_memory=True)

    model = model.to(DEVICE)
    best_val_loss = float("inf")

    # ── Phase 1: Train DFM + Head, CLIP frozen ──
    print("[Phase 1] Training DFM module + detection head (CLIP frozen)")
    trainable = list(model.dfm.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=DFM_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=DFM_PHASE1_EPOCHS)

    for epoch in range(1, DFM_PHASE1_EPOCHS + 1):
        model.train()
        # Keep CLIP in eval mode
        model.clip.visual.eval()
        ep_losses = []

        for batch in tqdm(train_dl, desc=f"P1 Ep{epoch}/{DFM_PHASE1_EPOCHS}", leave=False):
            src = batch["src"].to(DEVICE)
            enh = batch["enh"].to(DEVICE)

            preds = model(src, enh)
            loss, loss_dict = compute_loss(preds, batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            ep_losses.append(loss_dict["total"])

        scheduler.step()

        # Validate every 5 epochs
        if epoch % 5 == 0 or epoch == DFM_PHASE1_EPOCHS:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_dl:
                    preds = model(batch["src"].to(DEVICE), batch["enh"].to(DEVICE))
                    _, vl = compute_loss(preds, batch)
                    val_losses.append(vl["total"])
            vl_mean = np.mean(val_losses) if val_losses else float("inf")
            print(f"  [P1 Ep{epoch}] train={np.mean(ep_losses):.4f}  val={vl_mean:.4f}")
            if vl_mean < best_val_loss:
                best_val_loss = vl_mean
                torch.save(model.state_dict(), ckpt_path)
                print(f"    -> Saved best model (val_loss={vl_mean:.4f})")

    # ── Phase 2: Fine-tune CLIP last 2 blocks ──
    print(f"\n[Phase 2] Fine-tuning CLIP last 2 blocks + heads")
    model.phase2_unfreeze()

    all_params = [p for p in model.parameters() if p.requires_grad]
    optimizer2 = torch.optim.AdamW(all_params, lr=DFM_LR_PHASE2, weight_decay=1e-4)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=DFM_PHASE2_EPOCHS)

    for epoch in range(1, DFM_PHASE2_EPOCHS + 1):
        model.train()
        ep_losses = []

        for batch in tqdm(train_dl, desc=f"P2 Ep{epoch}/{DFM_PHASE2_EPOCHS}", leave=False):
            preds = model(batch["src"].to(DEVICE), batch["enh"].to(DEVICE))
            loss, loss_dict = compute_loss(preds, batch)

            optimizer2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 0.5)
            optimizer2.step()
            ep_losses.append(loss_dict["total"])

        scheduler2.step()

        if epoch % 5 == 0 or epoch == DFM_PHASE2_EPOCHS:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_dl:
                    preds = model(batch["src"].to(DEVICE), batch["enh"].to(DEVICE))
                    _, vl = compute_loss(preds, batch)
                    val_losses.append(vl["total"])
            vl_mean = np.mean(val_losses) if val_losses else float("inf")
            print(f"  [P2 Ep{epoch}] train={np.mean(ep_losses):.4f}  val={vl_mean:.4f}")
            if vl_mean < best_val_loss:
                best_val_loss = vl_mean
                torch.save(model.state_dict(), ckpt_path)
                print(f"    -> Saved best model (val_loss={vl_mean:.4f})")

    # Load best
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    print(f"[DFM] Training complete. Best val_loss={best_val_loss:.4f}")
    return model


# ============================================================================
# DFM Inference: Decode predictions to bboxes
# ============================================================================
class DFMDetector:
    def __init__(self, model, clip_preprocess, conf_thresh=DFM_CONF_FLOOR):
        self.model = model
        self.model.eval()
        self.preprocess = clip_preprocess
        self.conf_thresh = conf_thresh

    def _preprocess_image(self, bgr):
        """Convert BGR numpy to CLIP-preprocessed tensor."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        return self.preprocess(pil).unsqueeze(0).to(DEVICE)

    @torch.no_grad()
    def detect(self, src_bgr, enh_bgr):
        """
        Returns: boxes_norm, scores, labels (same format as YOLO/VLM detectors)
        boxes_norm: list of [x1/W, y1/H, x2/W, y2/H]
        """
        H_orig, W_orig = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)

        src_t = self._preprocess_image(src_bgr)
        enh_t = self._preprocess_image(enh_r)

        preds = self.model(src_t, enh_t)

        # Get predictions at 56x56
        binary_logits = preds["binary"].squeeze(0).squeeze(0)  # (56, 56)
        binary_prob = torch.sigmoid(binary_logits)

        cls_logits = preds["cls"].squeeze(0)  # (5, 56, 56)
        cls_prob = F.softmax(cls_logits, dim=0)

        sev_map = preds["severity"].squeeze(0).squeeze(0)  # (56, 56)

        anomaly_map = preds["anomaly_scores"].squeeze(0)  # (196,)
        amap_14 = anomaly_map.view(PATCH_GRID, PATCH_GRID)

        # Threshold binary map
        binary_np = binary_prob.cpu().numpy()
        thresh = max(0.3, binary_np.mean() + binary_np.std())

        # Also use anomaly map from DFM
        amap_up = F.interpolate(
            amap_14.unsqueeze(0).unsqueeze(0), size=(56, 56), mode='bilinear'
        ).squeeze().cpu().numpy()

        # Combined detection map
        combined = 0.5 * binary_np + 0.5 * amap_up
        det_mask = (combined > thresh).astype(np.uint8)

        # Morphological cleanup
        kernel = np.ones((3, 3), np.uint8)
        det_mask = cv2.morphologyEx(det_mask, cv2.MORPH_CLOSE, kernel)
        det_mask = cv2.morphologyEx(det_mask, cv2.MORPH_OPEN, kernel)

        # Connected components
        num_cc, labels_cc, stats_cc, centroids = cv2.connectedComponentsWithStats(det_mask)

        boxes_norm = []
        scores = []
        cat_labels = []
        severities = {}

        for i in range(1, num_cc):
            area = stats_cc[i, cv2.CC_STAT_AREA]
            if area < 4: continue  # skip tiny

            x1 = stats_cc[i, cv2.CC_STAT_LEFT]
            y1 = stats_cc[i, cv2.CC_STAT_TOP]
            w = stats_cc[i, cv2.CC_STAT_WIDTH]
            h = stats_cc[i, cv2.CC_STAT_HEIGHT]

            # Confidence = mean anomaly score in region
            region_mask = labels_cc[y1:y1+h, x1:x1+w] == i
            conf = float(combined[y1:y1+h, x1:x1+w][region_mask].mean())
            if conf < self.conf_thresh: continue

            # Category = argmax of cls_prob in region
            cls_region = cls_prob[:, y1:y1+h, x1:x1+w].cpu().numpy()
            # mask out non-region pixels
            for c in range(NUM_CATS):
                cls_region[c][~region_mask] = 0
            cat_id = int(cls_region.sum(axis=(1, 2)).argmax())

            # Severity = mean severity in region
            sev_region = sev_map[y1:y1+h, x1:x1+w].cpu().numpy()
            sev_val = float(np.clip(sev_region[region_mask].mean(), -5.0, 0.0))

            # Normalize box to [0,1] relative to 56x56 grid
            nx1 = x1 / 56.0; ny1 = y1 / 56.0
            nx2 = (x1 + w) / 56.0; ny2 = (y1 + h) / 56.0

            boxes_norm.append([nx1, ny1, nx2, ny2])
            scores.append(float(conf))
            cat_labels.append(float(cat_id))
            severities[(round(nx1, 3), round(ny1, 3))] = sev_val

        return boxes_norm, scores, cat_labels, severities


# ============================================================================
# YOLO: Enhanced-only images (NOT side-by-side!) for diversity
# ============================================================================
def build_yolo_dataset_enh_only(csv_path, src_dir, enh_dir, out_dir, face_det,
                                 split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """
    YOLO dataset using enhanced-only images (single image, not side-by-side).
    This gives YOLO a different view than DFM for better ensemble diversity.
    """
    img_dir = Path(out_dir) / split / "images"
    lbl_dir = Path(out_dir) / split / "labels"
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
    print(f"[YOLO-EO {split}] {len(pos_oids)} pos + {len(neg_oids)} neg = {len(selected)}")

    for oid in tqdm(selected, desc=f"YOLO-EO {split}"):
        anns = labels.get(oid, [])
        enh_path = find_img(enh_dir, oid, ("_enh.png", "_src.png"))
        if not enh_path: skipped += 1; continue

        enh = load_bgr(enh_path)
        if enh is None: skipped += 1; continue
        H, W = enh.shape[:2]

        cv2.imwrite(str(img_dir / f"{oid}.jpg"), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])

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

        with open(str(lbl_dir / f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO-EO {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()),
           "train": "train/images", "val": "val/images",
           "nc": NUM_CATS,
           "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir) / "data.yaml")
    with open(p, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8m @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs (enh-only)")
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
    """YOLO detector on enhanced-only images."""
    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO] Loaded checkpoint")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR):
        H, W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)

        res = self.model(enh_r, conf=conf, verbose=False)[0]
        bxs, scs, lbs = [], [], []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            sc = float(box.conf[0]); lb = int(box.cls[0])
            x1 = max(0., float(x1)); y1 = max(0., float(y1))
            x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
            if x2 - x1 < 4 or y2 - y1 < 4: continue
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
# Master Pipeline
# ============================================================================
class MasterPipeline:
    def __init__(self, dfm_det, yolo_det, face_det, diff_an, sev_est):
        self.dfm = dfm_det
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

        # -- DFM detections --
        try:
            d_bxs, d_scs, d_lbs, d_sevs = self.dfm.detect(src, enh_r)
        except Exception as e:
            d_bxs, d_scs, d_lbs, d_sevs = [], [], [], {}

        # -- YOLO detections --
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(src, enh_r)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # -- CV diff detections --
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # -- Anomaly decision --
        has_anomaly = bool(d_bxs) or bool(y_bxs) or (cv_anom and cv_score > CV_DIFF_THRESH)
        if not has_anomaly:
            return empty

        # -- WBF fusion --
        fused = wbf_fuse(
            [d_bxs, y_bxs, c_bxs],
            [d_scs, y_scs, c_scs],
            [d_lbs, y_lbs, c_lbs],
            W, H
        )

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(
                bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                score=0.35,
                category_id=self.diff_an.heuristic_cat(st),
            )]

        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Check if DFM has severity for this box
            dfm_sev = None
            for (kx, ky), sv in d_sevs.items():
                if abs(kx - bxywh[0]/W) < 0.15 and abs(ky - bxywh[1]/H) < 0.15:
                    dfm_sev = sv; break

            severity = self.sev_est.fuse(cv_sev, dfm_sev)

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
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png", "_src.png"))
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
# Main
# ============================================================================
def main():
    print("\n" + "="*65)
    print("  EXP010 -- DFM-CLIP: Differentiable Feature Matching")
    print("  Fusion: DFM(0.55) + YOLO-enh(0.30) + CV(0.15)")
    print("  NO VLM -- all compute goes to better detection")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ── Phase 1: Severity MLP training ──
    if os.path.exists(TRAIN_CSV):
        print("\n[Phase] Training severity estimator...")
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv]); sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 2: DFM model training ──
    print("\n[Phase] Building DFM model...")
    dfm_model = DFMModel()

    if os.path.exists(TRAIN_CSV):
        print("[Phase] Building DFM training records...")
        train_records = build_dfm_records(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR)
        val_records = []
        if os.path.exists(VAL_CSV):
            val_records = build_dfm_records(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, max_n=500)

        if not val_records:
            # Split train
            split_idx = int(len(train_records) * 0.9)
            val_records = train_records[split_idx:]
            train_records = train_records[:split_idx]

        dfm_model = train_dfm(dfm_model, train_records, val_records, DFM_CKPT)
    elif os.path.exists(DFM_CKPT):
        dfm_model.load_state_dict(torch.load(DFM_CKPT, map_location=DEVICE))
        dfm_model = dfm_model.to(DEVICE)
        dfm_model.eval()

    dfm_det = DFMDetector(dfm_model, dfm_model.clip.preprocess)

    # ── Phase 3: YOLO training (enhanced-only) ──
    if os.path.exists(TRAIN_CSV):
        print("\n[Phase] Building YOLO dataset (enhanced-only)...")
        build_yolo_dataset_enh_only(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                                     YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset_enh_only(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                         YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"
    yolo_det = YOLODetector(yolo_ckpt)

    # ── Phase 4: Pipeline assembly + evaluation ──
    pipeline = MasterPipeline(dfm_det, yolo_det, face_det, diff_an, sev_est)
    evaluate(pipeline, max_n=100)

    # ── Phase 5: Test inference ──
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions = []
    errors = 0

    for oid in tqdm(test_oids, desc="Test Inference"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png", "_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception as e:
            pred = dict(object_id=oid, anomaly_status=0,
                       bboxes=[], category_ids=[], scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP010 DFM-CLIP Feature Matching")
    print(f"  Predictions: {len(predictions)} total | {n_anom} anomalous | {errors} errors")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
