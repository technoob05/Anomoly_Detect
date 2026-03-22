#!/usr/bin/env python3
"""
+===============================================================================+
|  EXP005 -- Hierarchical Anomaly Transformer (HAT)                             |
|  NTIRE CVPR 2026  |  Kaggle H100  |  NeurIPS 2026 Oral Target                |
+===============================================================================+
|  CORE NOVELTY: Hierarchical Multi-Scale Cross-Reference Architecture          |
|                                                                               |
|  Key insight: Face enhancement anomaly detection is a reference-based         |
|  comparison problem. Different anomaly types manifest at different scales:    |
|    - Early layers (3,6)  -> texture/color anomalies (low-level)               |
|    - Late layers  (9,12) -> structural/generation anomalies (high-level)      |
|                                                                               |
|  Architecture:                                                                |
|    1. Shared DINOv2-B backbone with multi-scale feature extraction            |
|       Layers [3, 6, 9, 12] -> 4 scale levels                                 |
|    2. Hierarchical Cross-Reference Attention (HCRA) at each scale             |
|       Difference pooling: D_l = softmax(Q_enh * K_src^T) * V_src - V_enh     |
|       FPN-style top-down merging of multi-scale difference features           |
|    3. Anomaly-Aware Query Tokens (DETR-style)                                 |
|       5 category queries + 20 spatial queries = 25 total                      |
|    4. Transformer decoder (3 layers) with Hungarian matching                  |
|    5. Joint head: bbox (GIoU+L1) + cls (focal) + sev (smooth L1) + binary    |
|                                                                               |
|  Training Strategy:                                                           |
|    Phase 1 (20 ep): Detection head only, backbone frozen                      |
|    Phase 2 (30 ep): Fine-tune last 4 backbone layers + head                   |
|    Balanced sampling: oversample positives to 50/50 ratio                     |
|                                                                               |
|  Fusion:                                                                      |
|    4-way WBF: [yolo=0.20, vlm=0.15, cv=0.10, hat=0.55]                       |
|    HAT is primary detector; YOLO + VLM + CV for diversity                     |
+===============================================================================+
"""

# ==============================================================================
# SEC 0 -- INSTALL
# ==============================================================================
import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies ...")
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
print("[Setup] Done\n")

# ==============================================================================
# SEC 1 -- IMPORTS
# ==============================================================================
import json, csv, ast, re, time, warnings, glob, math, shutil, random
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
from copy import deepcopy  # noqa: F401 — kept for potential use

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
from sklearn.model_selection import cross_val_predict
from scipy.optimize import linear_sum_assignment

# ==============================================================================
# SEC 2 -- CONFIG
# ==============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}")
print(f"  EXP005 -- Hierarchical Anomaly Transformer (HAT)")
print(f"  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# -- Paths --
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
HAT_CKPT      = f"{WORK_DIR}/hat_model.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# -- VLM Training --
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

# -- YOLO Training --
YOLO_EPOCHS    = 50
YOLO_IMGSZ     = 640
YOLO_BATCH     = 16

# -- HAT Config (Novel Architecture) --
DINO_MODEL       = "dinov2_vitb14_reg"     # DINOv2-B (lighter than L)
HAT_IMG_SIZE     = 518                      # DINOv2 optimal (14*37)
HAT_HIDDEN_DIM   = 768                      # DINOv2-B embed dim
HAT_NUM_QUERIES  = 25                       # 5 category + 20 spatial
HAT_DEC_LAYERS   = 3                        # Transformer decoder layers
HAT_PHASE1_EPOCHS = 20                      # Head-only training
HAT_PHASE2_EPOCHS = 30                      # + backbone fine-tune
HAT_LR           = 1e-4                     # Learning rate for head
HAT_BACKBONE_LR  = 1e-5                     # Learning rate for backbone
HAT_BATCH_SIZE   = 8
BALANCED_POS_RATIO = 0.5                    # Oversample positives to 50%
HAT_EXTRACT_LAYERS = [3, 6, 9, 11]         # Multi-scale extraction layers (0-indexed, vitb14 has 12 blocks: 0-11)
HAT_NUM_HEADS    = 8                        # Attention heads
HAT_FPN_CHANNELS = 256                      # FPN intermediate channels
HAT_WARMUP_EPOCHS = 5                       # LR warmup epochs

# -- Inference --
MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.20
YOLO_CONF_FLOOR = 0.25
HAT_CONF_FLOOR  = 0.15
CV_DIFF_THRESH  = 6.0
CV_SSIM_THRESH  = 0.89

# -- WBF weights: [yolo, vlm, cv, hat] --
WBF_WEIGHTS    = [0.20, 0.15, 0.10, 0.55]
WBF_IOU_THRESH = 0.45
WBF_SKIP_BOX   = 0.10

# -- Category --
CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS   = 5

# -- Loss weights --
LOSS_W_BBOX  = 5.0     # GIoU + L1
LOSS_W_L1    = 2.0     # L1 bbox
LOSS_W_CLS   = 2.0     # Focal loss
LOSS_W_SEV   = 1.0     # Smooth L1 severity
LOSS_W_BIN   = 1.0     # BCE image-level binary


# ==============================================================================
# SEC 3 -- DATA UTILITIES
# ==============================================================================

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
    """Both xywh format."""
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


# ==============================================================================
# SEC 4 -- FACE DETECTOR
# ==============================================================================

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider","CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] buffalo_l ready")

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


# ==============================================================================
# SEC 5 -- CV DIFF ANALYZER
# ==============================================================================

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
        mu,sg_val=ds.mean(),ds.std()
        binary=(ds>max(mu+sg_val,CV_DIFF_THRESH)).astype(np.uint8)
        k=np.ones((13,13),np.uint8)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,k)
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,k)
        num,labels_map,stats,_=cv2.connectedComponentsWithStats(binary)
        regs=[]
        for i in range(1,num):
            area=int(stats[i,cv2.CC_STAT_AREA])
            if area<min_area: continue
            cx1=int(stats[i,cv2.CC_STAT_LEFT])+fx1; cy1=int(stats[i,cv2.CC_STAT_TOP])+fy1
            cw=int(stats[i,cv2.CC_STAT_WIDTH]); ch=int(stats[i,cv2.CC_STAT_HEIGHT])
            md=float(diff[labels_map==i].mean())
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


# ==============================================================================
# SEC 6 -- SEVERITY ESTIMATOR  (MLP + Isotonic Calibration)
# ==============================================================================

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64,32), nn.ReLU(),
            nn.Linear(32,1),
        )
    def forward(self,x): return self.net(x).squeeze(-1)


class SeverityEstimator:
    def __init__(self):
        self.mlp       = SeverityMLP().to(DEVICE)
        self.iso       = None
        self.fitted    = False

    def train(self, feats: np.ndarray, labels: np.ndarray):
        if len(feats) < 20:
            print("[SevEst] Too few samples -- using heuristic"); return
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        Y = torch.tensor(labels, dtype=torch.float32).to(DEVICE)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
        self.mlp.train()
        for ep in range(300):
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
                raw.reshape(-1,1), labels, cv=5
            )
            self.iso = IsotonicRegression(out_of_bounds="clip")
            self.iso.fit(raw.reshape(-1,1), labels)
            mae_before = float(np.abs(raw - labels).mean())
            mae_after  = float(np.abs(cv_preds - labels).mean())
            print(f"[SevEst] MAE raw={mae_before:.4f}  calibrated={mae_after:.4f}")
        except Exception as e:
            print(f"[SevEst] Isotonic failed: {e}")
            self.iso = None
        self.fitted = True
        final_mae = float(np.abs(self._predict_np(feats) - labels).mean())
        print(f"[SevEst] Final train MAE={final_mae:.4f}")

    def _predict_np(self, feats: np.ndarray) -> np.ndarray:
        X = torch.tensor(feats,dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        if self.iso is not None:
            raw = self.iso.predict(raw.reshape(-1,1))
        return np.clip(raw, -5.0, 0.0)

    def from_cv(self, st: Dict) -> float:
        if not self.fitted:
            f = DiffAnalyzer.features(st)
            v = (f*np.array([0.35,0.30,0.20,0.15,0.0,0.0,0.0,0.0])).sum()
            return float(max(-5., -5.*v))
        return float(self._predict_np(DiffAnalyzer.features(st).reshape(1,-1))[0])

    def fuse(self, cv_sev, vlm_sev):
        if vlm_sev is None: return cv_sev
        return float(max(-5.,min(0., 0.30*cv_sev + 0.70*vlm_sev)))


# ==============================================================================
# SEC 7 -- HIERARCHICAL ANOMALY TRANSFORMER (HAT) -- THE NOVEL ARCHITECTURE
# ==============================================================================

# ------------------------------------------------------------------------------
# 7a. Hierarchical Cross-Reference Attention (HCRA) -- per-scale module
# ------------------------------------------------------------------------------

class HierarchicalCrossReferenceAttention(nn.Module):
    """
    Bidirectional cross-attention between src and enh features at a single scale.

    Key operation -- Difference Pooling:
        D_l = softmax(Q_enh * K_src^T) * V_src - V_enh

    This captures what changed between src and enh: the attention-weighted
    reconstruction of src minus the actual enh features. Anomalous regions
    produce large difference signals because the enh features cannot be
    reconstructed from src features at those locations.
    """
    def __init__(self, dim, num_heads=HAT_NUM_HEADS, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5

        # enh queries attending to src keys/values (what does enh expect from src?)
        self.q_enh = nn.Linear(dim, dim)
        self.k_src = nn.Linear(dim, dim)
        self.v_src = nn.Linear(dim, dim)

        # src queries attending to enh keys/values (what does src expect from enh?)
        self.q_src = nn.Linear(dim, dim)
        self.k_enh = nn.Linear(dim, dim)
        self.v_enh = nn.Linear(dim, dim)

        # Difference fusion
        self.diff_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)
        self.ffn  = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src_feat, enh_feat):
        """
        Args:
            src_feat: (B, N, D) source features at this scale
            enh_feat: (B, N, D) enhanced features at this scale
        Returns:
            diff_feat: (B, N, D) difference features highlighting anomalies
        """
        B, N, D = src_feat.shape

        # -- Difference Pooling: enh attends to src --
        # D_fwd = softmax(Q_enh * K_src^T) * V_src - V_enh
        q_e = self.q_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k_s = self.k_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v_s = self.v_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_e2s = torch.matmul(q_e, k_s.transpose(-2, -1)) * self.scale
        attn_e2s = F.softmax(attn_e2s, dim=-1)
        attn_e2s = self.dropout(attn_e2s)

        # Attention-weighted src reconstruction
        src_recon = torch.matmul(attn_e2s, v_s)  # (B, H, N, d)
        src_recon = src_recon.transpose(1, 2).reshape(B, N, D)

        # Difference: what src provides minus what enh actually has
        diff_fwd = src_recon - enh_feat  # (B, N, D)

        # -- Reverse: src attends to enh --
        # D_rev = softmax(Q_src * K_enh^T) * V_enh - V_src
        q_s = self.q_src(src_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k_e = self.k_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v_e = self.v_enh(enh_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn_s2e = torch.matmul(q_s, k_e.transpose(-2, -1)) * self.scale
        attn_s2e = F.softmax(attn_s2e, dim=-1)
        attn_s2e = self.dropout(attn_s2e)

        enh_recon = torch.matmul(attn_s2e, v_e)
        enh_recon = enh_recon.transpose(1, 2).reshape(B, N, D)

        diff_rev = enh_recon - src_feat  # (B, N, D)

        # -- Fuse bidirectional differences --
        diff_cat = torch.cat([diff_fwd, diff_rev], dim=-1)  # (B, N, 2D)
        diff_feat = self.norm(self.diff_proj(diff_cat))

        # FFN
        diff_feat = self.norm2(diff_feat + self.ffn(diff_feat))

        return diff_feat


# ------------------------------------------------------------------------------
# 7b. Feature Pyramid Network (FPN) for multi-scale difference fusion
# ------------------------------------------------------------------------------

class AnomalyFPN(nn.Module):
    """
    FPN-style top-down pathway to merge multi-scale difference features.

    Takes difference features from 4 scales (layers 3,6,9,12) and produces
    a unified multi-scale representation. The top-down pathway allows
    high-level semantic information to guide low-level spatial precision.

    Scale-specific anomaly routing:
        - Level 0 (layer 3):  texture/color anomalies
        - Level 1 (layer 6):  fine structure anomalies
        - Level 2 (layer 9):  coarse structure anomalies
        - Level 3 (layer 12): generation/semantic anomalies
    """
    def __init__(self, in_dim=HAT_HIDDEN_DIM, fpn_dim=HAT_FPN_CHANNELS, num_levels=4):
        super().__init__()
        self.num_levels = num_levels

        # Lateral connections (1x1 proj to fpn_dim)
        self.lateral_convs = nn.ModuleList([
            nn.Linear(in_dim, fpn_dim) for _ in range(num_levels)
        ])

        # Top-down merge layers
        self.merge_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fpn_dim, fpn_dim),
                nn.GELU(),
                nn.LayerNorm(fpn_dim),
            ) for _ in range(num_levels - 1)
        ])

        # Scale-specific anomaly type routing heads
        # Each scale has a small projection that weights anomaly types differently
        self.scale_route = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fpn_dim, fpn_dim),
                nn.GELU(),
                nn.LayerNorm(fpn_dim),
            ) for _ in range(num_levels)
        ])

        # Final output projection: merge all scales to a single representation
        self.output_proj = nn.Sequential(
            nn.Linear(fpn_dim * num_levels, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
        )

    def forward(self, multi_scale_diffs):
        """
        Args:
            multi_scale_diffs: list of (B, N, D) tensors, one per scale level
                               ordered from low-level (layer 3) to high-level (layer 12)
        Returns:
            fused_feat: (B, N, D) unified multi-scale anomaly features
        """
        assert len(multi_scale_diffs) == self.num_levels

        # Lateral projections
        laterals = [conv(feat) for conv, feat in
                    zip(self.lateral_convs, multi_scale_diffs)]

        # Top-down pathway: from highest level to lowest
        for i in range(self.num_levels - 2, -1, -1):
            # Add upsampled higher-level features (same spatial size for ViT)
            laterals[i] = self.merge_layers[i](laterals[i] + laterals[i + 1])

        # Scale-specific routing
        routed = [route(lat) for route, lat in zip(self.scale_route, laterals)]

        # Concatenate all scales and project
        concat = torch.cat(routed, dim=-1)  # (B, N, fpn_dim * num_levels)
        fused_feat = self.output_proj(concat)  # (B, N, D)

        return fused_feat


# ------------------------------------------------------------------------------
# 7c. Anomaly-Aware Query Tokens + Transformer Decoder
# ------------------------------------------------------------------------------

class AnomalyQueryDecoder(nn.Module):
    """
    DETR-style transformer decoder with anomaly-aware query tokens.

    Query structure:
        - 5 category-specific queries: one per anomaly type, these learn to
          attend to their specific anomaly patterns
        - 20 spatial queries: learnable position-aware queries for bbox prediction
        - Total: 25 queries

    Each query predicts: bbox (4), category (5), confidence (1), severity (1)
    """
    def __init__(self, hidden_dim=HAT_HIDDEN_DIM, num_queries=HAT_NUM_QUERIES,
                 num_cats=NUM_CATS, num_dec_layers=HAT_DEC_LAYERS,
                 num_heads=HAT_NUM_HEADS, dropout=0.1):
        super().__init__()
        self.num_queries    = num_queries
        self.num_cats       = num_cats
        self.num_dec_layers = num_dec_layers

        # Learnable query embeddings
        # First 5 = category-specific, next 20 = spatial
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # Positional encoding for the memory (anomaly features)
        # We use a learned 1D positional encoding for the patch sequence
        # Max patches for DINOv2-B at 518px: (518/14)^2 = 37^2 = 1369
        self.memory_pos = nn.Embedding(2048, hidden_dim)

        # Transformer decoder layers
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for better training stability
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)

        # Detection heads
        # Bbox head: predicts normalized cx, cy, w, h
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 4),
            nn.Sigmoid(),
        )

        # Category head: predicts 5-class logits
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_cats),
        )

        # Confidence head: objectness score
        self.conf_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # Severity head: regression in [-5, 0]
        self.sev_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # Image-level binary prediction head (aggregated from all queries)
        self.binary_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, memory):
        """
        Args:
            memory: (B, N, D) fused multi-scale anomaly features
        Returns:
            dict with predictions from all queries
        """
        B, N, D = memory.shape

        # Query embeddings
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # (B, Q, D)

        # Memory positional encoding
        pos_idx = torch.arange(N, device=memory.device)
        mem_pos = self.memory_pos(pos_idx).unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
        memory_with_pos = memory + mem_pos

        # Transformer decoder: queries cross-attend to memory
        decoded = self.decoder(queries, memory_with_pos)  # (B, Q, D)

        # Prediction heads
        bboxes     = self.bbox_head(decoded)                           # (B, Q, 4)
        cls_logits = self.cls_head(decoded)                            # (B, Q, C)
        confidence = self.conf_head(decoded).squeeze(-1)               # (B, Q)
        severity   = torch.tanh(self.sev_head(decoded).squeeze(-1)) * 2.5 - 2.5  # [-5, 0]

        # Image-level binary: aggregate query features via attention pooling
        query_pool = decoded.mean(dim=1)  # (B, D)
        binary_logit = self.binary_head(query_pool).squeeze(-1)  # (B,)

        return {
            "bboxes":       bboxes,
            "cls_logits":   cls_logits,
            "confidence":   confidence,
            "severity":     severity,
            "binary_logit": binary_logit,
            "decoded":      decoded,
        }


# ------------------------------------------------------------------------------
# 7d. Complete HAT Model
# ------------------------------------------------------------------------------

class HierarchicalAnomalyTransformer(nn.Module):
    """
    Complete Hierarchical Anomaly Transformer (HAT).

    End-to-end model for reference-based face anomaly detection.

    Pipeline:
        1. DINOv2-B backbone extracts features at 4 scales (layers 3,6,9,12)
        2. HCRA computes cross-reference differences at each scale
        3. FPN merges multi-scale differences top-down
        4. Transformer decoder with anomaly-aware queries produces predictions
    """
    def __init__(self):
        super().__init__()

        # Shared DINOv2-B backbone (frozen initially)
        print("[HAT] Loading DINOv2-B backbone ...")
        try:
            self.backbone = torch.hub.load('facebookresearch/dinov2', DINO_MODEL)
        except Exception as e:
            print(f"[HAT] Failed to load {DINO_MODEL}: {e}")
            print("[HAT] Falling back to dinov2_vitb14 ...")
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        dino_dim = self.backbone.embed_dim  # 768 for vitb14

        # Per-scale cross-reference attention modules
        self.hcra_layers = nn.ModuleList([
            HierarchicalCrossReferenceAttention(dino_dim, HAT_NUM_HEADS)
            for _ in range(len(HAT_EXTRACT_LAYERS))
        ])

        # FPN for multi-scale fusion
        self.fpn = AnomalyFPN(
            in_dim=dino_dim,
            fpn_dim=HAT_FPN_CHANNELS,
            num_levels=len(HAT_EXTRACT_LAYERS),
        )

        # Transformer decoder with anomaly-aware queries
        self.decoder = AnomalyQueryDecoder(
            hidden_dim=dino_dim,
            num_queries=HAT_NUM_QUERIES,
            num_cats=NUM_CATS,
            num_dec_layers=HAT_DEC_LAYERS,
        )

        self._extract_layers = HAT_EXTRACT_LAYERS
        print(f"[HAT] Architecture ready | dim={dino_dim} | "
              f"scales={HAT_EXTRACT_LAYERS} | queries={HAT_NUM_QUERIES}")

    def _extract_multiscale(self, img_tensor):
        """
        Extract multi-scale features from DINOv2 intermediate layers.

        Args:
            img_tensor: (B, 3, H, W)
        Returns:
            list of (B, N, D) features, one per extraction layer
        """
        # get_intermediate_layers returns a tuple of tensors
        # Each tensor: (B, N, D) where N = num_patches
        features = self.backbone.get_intermediate_layers(
            img_tensor, n=self._extract_layers, reshape=False
        )
        return list(features)

    def forward(self, src_img, enh_img):
        """
        Args:
            src_img: (B, 3, H, W) source face crop tensor
            enh_img: (B, 3, H, W) enhanced face crop tensor
        Returns:
            dict with bboxes, cls_logits, confidence, severity, binary_logit
        """
        # 1. Multi-scale feature extraction (shared backbone)
        with torch.no_grad():
            src_features = self._extract_multiscale(src_img)  # list of (B, N, D)
            enh_features = self._extract_multiscale(enh_img)  # list of (B, N, D)

        # 2. Hierarchical Cross-Reference Attention at each scale
        diff_features = []
        for i, (src_f, enh_f, hcra) in enumerate(
                zip(src_features, enh_features, self.hcra_layers)):
            diff_f = hcra(src_f, enh_f)  # (B, N, D)
            diff_features.append(diff_f)

        # 3. FPN fusion of multi-scale differences
        fused = self.fpn(diff_features)  # (B, N, D)

        # 4. Transformer decoder with anomaly-aware queries
        out = self.decoder(fused)

        return out

    def unfreeze_backbone_last_n(self, n=4):
        """
        Unfreeze the last n transformer blocks of the DINOv2 backbone
        for Phase 2 fine-tuning.
        """
        # DINOv2-B has 12 blocks
        total_blocks = len(self.backbone.blocks)
        for i in range(total_blocks - n, total_blocks):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = True
        # Also unfreeze the final norm
        if hasattr(self.backbone, 'norm'):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True
        unfrozen = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"[HAT] Unfroze last {n} backbone blocks ({unfrozen:,} params)")


# ==============================================================================
# SEC 8 -- HAT LOSS FUNCTIONS
# ==============================================================================

def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU between two sets of boxes in (cx, cy, w, h) format.

    Args:
        boxes1: (M, 4) normalized cx, cy, w, h
        boxes2: (M, 4) normalized cx, cy, w, h (matched pairs)
    Returns:
        giou: (M,) generalized IoU values
    """
    # Convert to x1, y1, x2, y2
    b1_x1 = boxes1[:, 0] - boxes1[:, 2] / 2
    b1_y1 = boxes1[:, 1] - boxes1[:, 3] / 2
    b1_x2 = boxes1[:, 0] + boxes1[:, 2] / 2
    b1_y2 = boxes1[:, 1] + boxes1[:, 3] / 2

    b2_x1 = boxes2[:, 0] - boxes2[:, 2] / 2
    b2_y1 = boxes2[:, 1] - boxes2[:, 3] / 2
    b2_x2 = boxes2[:, 0] + boxes2[:, 2] / 2
    b2_y2 = boxes2[:, 1] + boxes2[:, 3] / 2

    # Intersection
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * \
                 torch.clamp(inter_y2 - inter_y1, min=0)

    # Union
    area1 = boxes1[:, 2] * boxes1[:, 3]
    area2 = boxes2[:, 2] * boxes2[:, 3]
    union = area1 + area2 - inter_area + 1e-7

    iou_val = inter_area / union

    # Enclosing box
    enc_x1 = torch.min(b1_x1, b2_x1)
    enc_y1 = torch.min(b1_y1, b2_y1)
    enc_x2 = torch.max(b1_x2, b2_x2)
    enc_y2 = torch.max(b1_y2, b2_y2)
    enc_area = (enc_x2 - enc_x1) * (enc_y2 - enc_y1) + 1e-7

    giou = iou_val - (enc_area - union) / enc_area

    return giou


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """
    Focal loss for classification.

    Args:
        logits: (M, C) raw class logits
        targets: (M,) integer class labels
    Returns:
        scalar loss
    """
    ce = F.cross_entropy(logits, targets, reduction='none')
    pt = torch.exp(-ce)
    loss = alpha * (1 - pt) ** gamma * ce
    return loss.mean()


def compute_hat_loss(out, gt_boxes, gt_cats, gt_sevs, num_boxes, has_anomaly):
    """
    Multi-task loss with Hungarian matching.

    L = L_bbox (GIoU + L1) + L_cls (focal) + L_sev (smooth L1)
        + L_binary (BCE for image-level)

    Args:
        out: dict from HAT forward pass
        gt_boxes:    (B, max_boxes, 4) cx, cy, w, h normalized
        gt_cats:     (B, max_boxes) integer category labels (-1 = padding)
        gt_sevs:     (B, max_boxes) severity values
        num_boxes:   (B,) number of valid GT boxes per sample
        has_anomaly: (B,) binary label
    Returns:
        total_loss, loss_dict
    """
    pred_boxes = out["bboxes"]       # (B, Q, 4)
    pred_cls   = out["cls_logits"]   # (B, Q, C)
    pred_conf  = out["confidence"]   # (B, Q)
    pred_sev   = out["severity"]     # (B, Q)
    pred_bin   = out["binary_logit"] # (B,)

    B, Q, _ = pred_boxes.shape
    device  = pred_boxes.device

    total_bbox = torch.tensor(0., device=device)
    total_giou = torch.tensor(0., device=device)
    total_cls  = torch.tensor(0., device=device)
    total_sev  = torch.tensor(0., device=device)
    total_conf = torch.tensor(0., device=device)
    matched_count = 0

    for b in range(B):
        n = int(num_boxes[b].item())

        if n == 0:
            # No GT: all confidences should be 0
            total_conf = total_conf + F.binary_cross_entropy_with_logits(
                pred_conf[b], torch.zeros(Q, device=device))
            continue

        gt_b = gt_boxes[b, :n]  # (n, 4)
        gt_c = gt_cats[b, :n]   # (n,)
        gt_s = gt_sevs[b, :n]   # (n,)

        # -- Hungarian Matching --
        # Cost matrix: L1 distance + class probability cost
        with torch.no_grad():
            cost_l1  = torch.cdist(pred_boxes[b], gt_b, p=1)   # (Q, n)
            cost_cls = -pred_cls[b].softmax(-1)[:, gt_c]       # (Q, n)

            # GIoU cost (negative because we want to maximize IoU)
            cost_giou = torch.zeros(Q, n, device=device)
            for j in range(n):
                gt_expanded = gt_b[j:j+1].expand(Q, -1)
                cost_giou[:, j] = -generalized_box_iou(pred_boxes[b], gt_expanded)

            cost = (LOSS_W_L1 * cost_l1 +
                    LOSS_W_CLS * cost_cls +
                    LOSS_W_BBOX * cost_giou)

        cost_np = cost.detach().cpu().numpy()
        row_idx, col_idx = linear_sum_assignment(cost_np)

        if len(row_idx) > 0:
            row_idx_t = torch.tensor(row_idx, dtype=torch.long, device=device)
            col_idx_t = torch.tensor(col_idx, dtype=torch.long, device=device)

            # Matched bbox loss (L1 + GIoU)
            matched_pred = pred_boxes[b][row_idx_t]
            matched_gt   = gt_b[col_idx_t]
            loss_l1 = F.l1_loss(matched_pred, matched_gt)
            loss_giou = (1 - generalized_box_iou(matched_pred, matched_gt)).mean()

            # Classification loss (focal)
            matched_cls_pred = pred_cls[b][row_idx_t]
            matched_cls_gt   = gt_c[col_idx_t]
            loss_cls = focal_loss(matched_cls_pred, matched_cls_gt)

            # Severity loss (smooth L1)
            matched_sev_pred = pred_sev[b][row_idx_t]
            matched_sev_gt   = gt_s[col_idx_t]
            loss_sev = F.smooth_l1_loss(matched_sev_pred, matched_sev_gt)

            total_bbox = total_bbox + loss_l1
            total_giou = total_giou + loss_giou
            total_cls  = total_cls + loss_cls
            total_sev  = total_sev + loss_sev
            matched_count += 1

        # Confidence loss: matched = 1, unmatched = 0
        conf_target = torch.zeros(Q, device=device)
        if len(row_idx) > 0:
            conf_target[row_idx_t] = 1.0
        total_conf = total_conf + F.binary_cross_entropy_with_logits(
            pred_conf[b], conf_target)

    # Average over batch
    if matched_count > 0:
        total_bbox = total_bbox / matched_count
        total_giou = total_giou / matched_count
        total_cls  = total_cls  / matched_count
        total_sev  = total_sev  / matched_count
    total_conf = total_conf / B

    # Binary image-level loss
    bin_target = has_anomaly.float().to(device)
    loss_bin = F.binary_cross_entropy_with_logits(pred_bin, bin_target)

    # Weighted total
    total_loss = (LOSS_W_BBOX * total_giou +
                  LOSS_W_L1 * total_bbox +
                  LOSS_W_CLS * total_cls +
                  LOSS_W_SEV * total_sev +
                  total_conf +
                  LOSS_W_BIN * loss_bin)

    loss_dict = {
        "bbox_l1": total_bbox.item(),
        "giou":    total_giou.item(),
        "cls":     total_cls.item(),
        "sev":     total_sev.item(),
        "conf":    total_conf.item(),
        "binary":  loss_bin.item(),
        "total":   total_loss.item(),
    }

    return total_loss, loss_dict


# ==============================================================================
# SEC 9 -- HAT DATASET
# ==============================================================================

class HATDataset(Dataset):
    """
    Dataset for training the Hierarchical Anomaly Transformer.

    Produces face-cropped image pairs (src_crop, enh_crop) with bbox labels
    relative to the face crop. Supports augmentation and balanced sampling.
    """
    def __init__(self, csv_path, src_dir, enh_dir, face_det,
                 img_size=HAT_IMG_SIZE, augment=False):
        self.records   = []
        self.img_size  = img_size
        self.face_det  = face_det
        self.augment   = augment

        labels = load_csv(csv_path)
        for oid, anns in labels.items():
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if sp and ep:
                self.records.append({
                    "oid": oid, "src": sp, "enh": ep,
                    "anns": anns, "has_anomaly": bool(anns)
                })

        self.pos_indices = [i for i, r in enumerate(self.records) if r["has_anomaly"]]
        self.neg_indices = [i for i, r in enumerate(self.records) if not r["has_anomaly"]]
        print(f"[HAT-Data] {len(self.records)} total | "
              f"{len(self.pos_indices)} pos | {len(self.neg_indices)} neg")

    def __len__(self):
        return len(self.records)

    def get_sample_weights(self):
        """
        Compute per-sample weights for balanced sampling.
        Oversamples positive samples to achieve BALANCED_POS_RATIO.
        """
        n_pos = max(1, len(self.pos_indices))
        n_neg = max(1, len(self.neg_indices))
        # Weight such that pos_weight * n_pos = neg_weight * n_neg for 50/50
        pos_weight = 1.0 / (2.0 * n_pos)
        neg_weight = 1.0 / (2.0 * n_neg)
        weights = []
        for r in self.records:
            weights.append(pos_weight if r["has_anomaly"] else neg_weight)
        return weights

    def __getitem__(self, idx):
        rec = self.records[idx]
        src = cv2.imread(rec["src"])
        enh = cv2.imread(rec["enh"])
        if src is None or enh is None:
            return self._empty_sample()

        enh = align(src, enh)
        H, W = enh.shape[:2]

        # Detect face and crop with padding
        face_xy = self.face_det.best_xyxy(enh)
        if face_xy is None:
            face_xy = self.face_det.heuristic(H, W)

        x1, y1, x2, y2 = [int(v) for v in face_xy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)

        # Expand crop for context
        pad = int((x2 - x1) * 0.15)
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)

        crop_h, crop_w = y2 - y1, x2 - x1
        if crop_h < 32 or crop_w < 32:
            return self._empty_sample()

        src_crop = src[y1:y2, x1:x2]
        enh_crop = enh[y1:y2, x1:x2]

        # Build GT targets BEFORE augmentation (in crop-normalized coords)
        gt_bboxes = []
        gt_cats   = []
        gt_sevs   = []

        for ann in (rec["anns"] or []):
            lbl = ann.get("label", {})
            cat = cn2id(lbl.get("画质问题", "结构失真"))
            sev = float(lbl.get("严重程度打分", "-2") or "-2")
            sev = max(-5., min(0., sev))
            reg = lbl.get("region")

            if reg:
                bxywh = region_to_xywh(reg)
                bxyxy = xywh2xyxy(bxywh)
                # Convert to crop coordinates
                bxyxy = [bxyxy[0] - x1, bxyxy[1] - y1, bxyxy[2] - x1, bxyxy[3] - y1]
                # Normalize to cx, cy, w, h
                cx = ((bxyxy[0] + bxyxy[2]) / 2) / crop_w
                cy = ((bxyxy[1] + bxyxy[3]) / 2) / crop_h
                bw = (bxyxy[2] - bxyxy[0]) / crop_w
                bh = (bxyxy[3] - bxyxy[1]) / crop_h
                # Clamp to valid range
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                bw = max(0.01, min(1.0, bw))
                bh = max(0.01, min(1.0, bh))
                if 0 < cx < 1 and 0 < cy < 1:
                    gt_bboxes.append([cx, cy, bw, bh])
                    gt_cats.append(cat)
                    gt_sevs.append(sev)
            else:
                # No region: default to center of face crop
                gt_bboxes.append([0.5, 0.5, 0.8, 0.8])
                gt_cats.append(cat)
                gt_sevs.append(sev)

        # Augmentation (with synchronized bbox transforms)
        if self.augment:
            src_crop, enh_crop, gt_bboxes = self._augment_pair(
                src_crop, enh_crop, gt_bboxes)

        src_tensor = self._to_tensor(src_crop)
        enh_tensor = self._to_tensor(enh_crop)

        has_anomaly = len(gt_bboxes) > 0

        # Pad to fixed number of boxes
        max_boxes = MAX_BBOXES
        num_valid = min(len(gt_bboxes), max_boxes)
        while len(gt_bboxes) < max_boxes:
            gt_bboxes.append([0, 0, 0, 0])
            gt_cats.append(-1)
            gt_sevs.append(0)

        return {
            "src":         src_tensor,
            "enh":         enh_tensor,
            "gt_bboxes":   torch.tensor(gt_bboxes[:max_boxes], dtype=torch.float32),
            "gt_cats":     torch.tensor(gt_cats[:max_boxes], dtype=torch.long),
            "gt_sevs":     torch.tensor(gt_sevs[:max_boxes], dtype=torch.float32),
            "has_anomaly": torch.tensor(float(has_anomaly)),
            "num_boxes":   torch.tensor(num_valid),
            "face_xyxy":   torch.tensor([x1, y1, x2, y2], dtype=torch.float32),
            "img_size":    torch.tensor([H, W], dtype=torch.float32),
        }

    def _to_tensor(self, img_bgr):
        """Convert BGR image to normalized tensor for DINOv2."""
        img = cv2.resize(img_bgr, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

    def _augment_pair(self, src_crop, enh_crop, gt_bboxes):
        """
        Apply synchronized augmentations to both src and enh crops,
        AND transform the GT bboxes accordingly.

        gt_bboxes: list of [cx, cy, w, h] in normalized [0,1] coords.
        Returns: (src_crop, enh_crop, gt_bboxes_transformed)
        """
        h, w = src_crop.shape[:2]

        # Horizontal flip (50% chance)
        if random.random() < 0.5:
            src_crop = cv2.flip(src_crop, 1)
            enh_crop = cv2.flip(enh_crop, 1)
            # Mirror bbox x-coordinates: cx -> 1 - cx
            gt_bboxes = [[1.0 - cx, cy, bw, bh]
                         for cx, cy, bw, bh in gt_bboxes]

        # Random crop (90-100% of area)
        if random.random() < 0.5:
            scale = random.uniform(0.90, 1.0)
            new_h, new_w = int(h * scale), int(w * scale)
            top  = random.randint(0, h - new_h)
            left = random.randint(0, w - new_w)
            src_crop = src_crop[top:top+new_h, left:left+new_w]
            enh_crop = enh_crop[top:top+new_h, left:left+new_w]
            # Transform bboxes: shift by (left, top) and rescale
            new_bboxes = []
            for cx, cy, bw, bh in gt_bboxes:
                # Convert normalized -> pixel -> shifted -> re-normalized
                px_cx = cx * w - left
                px_cy = cy * h - top
                px_w  = bw * w
                px_h  = bh * h
                ncx = px_cx / new_w
                ncy = px_cy / new_h
                nbw = px_w / new_w
                nbh = px_h / new_h
                # Keep only if still mostly inside
                ncx = max(0.0, min(1.0, ncx))
                ncy = max(0.0, min(1.0, ncy))
                nbw = max(0.01, min(1.0, nbw))
                nbh = max(0.01, min(1.0, nbh))
                if 0 < ncx < 1 and 0 < ncy < 1:
                    new_bboxes.append([ncx, ncy, nbw, nbh])
                else:
                    new_bboxes.append([ncx, ncy, nbw, nbh])  # keep for matching
            gt_bboxes = new_bboxes

        # Mild color jitter (only on enhanced, to simulate input variation)
        if random.random() < 0.3:
            alpha = random.uniform(0.95, 1.05)
            beta  = random.uniform(-5, 5)
            enh_crop = np.clip(enh_crop * alpha + beta, 0, 255).astype(np.uint8)

        return src_crop, enh_crop, gt_bboxes

    def _empty_sample(self):
        s = self.img_size
        return {
            "src":         torch.zeros(3, s, s),
            "enh":         torch.zeros(3, s, s),
            "gt_bboxes":   torch.zeros(MAX_BBOXES, 4),
            "gt_cats":     torch.full((MAX_BBOXES,), -1, dtype=torch.long),
            "gt_sevs":     torch.zeros(MAX_BBOXES),
            "has_anomaly": torch.tensor(0.0),
            "num_boxes":   torch.tensor(0),
            "face_xyxy":   torch.zeros(4),
            "img_size":    torch.tensor([float(s), float(s)]),
        }


# ==============================================================================
# SEC 10 -- HAT TRAINING
# ==============================================================================

def train_hat(model, train_ds, val_ds):
    """
    Two-phase training strategy for HAT.

    Phase 1 (HAT_PHASE1_EPOCHS): Train detection head only, backbone frozen.
        - Higher LR, faster convergence of head parameters
        - Balanced sampling to handle class imbalance

    Phase 2 (HAT_PHASE2_EPOCHS): Fine-tune last 4 backbone layers + head.
        - Lower LR for backbone, standard LR for head
        - Enables the backbone to adapt to anomaly-specific features
    """
    # -- Balanced sampler --
    sample_weights = train_ds.get_sample_weights()
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=HAT_BATCH_SIZE, sampler=sampler,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=HAT_BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    best_val_loss = float("inf")
    total_epochs  = HAT_PHASE1_EPOCHS + HAT_PHASE2_EPOCHS

    # =========================================================================
    # PHASE 1: Head-only training (backbone frozen)
    # =========================================================================
    print(f"\n[HAT] Phase 1: Head-only training ({HAT_PHASE1_EPOCHS} epochs)")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[HAT] Trainable params (Phase 1): {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=HAT_LR, weight_decay=1e-4)

    # Proper warmup + cosine schedule via LambdaLR
    def lr_lambda_phase1(epoch_idx):
        """Linear warmup for HAT_WARMUP_EPOCHS, then cosine decay."""
        if epoch_idx < HAT_WARMUP_EPOCHS:
            return (epoch_idx + 1) / HAT_WARMUP_EPOCHS
        progress = (epoch_idx - HAT_WARMUP_EPOCHS) / max(1, HAT_PHASE1_EPOCHS - HAT_WARMUP_EPOCHS)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_phase1)

    for epoch in range(1, HAT_PHASE1_EPOCHS + 1):
        model.train()
        # Keep backbone in eval mode (frozen)
        model.backbone.eval()

        epoch_loss = 0
        n_batches  = 0

        for batch in tqdm(train_loader, desc=f"HAT Ph1 Ep{epoch}/{HAT_PHASE1_EPOCHS}"):
            src        = batch["src"].to(DEVICE)
            enh        = batch["enh"].to(DEVICE)
            gt_boxes   = batch["gt_bboxes"].to(DEVICE)
            gt_cats    = batch["gt_cats"].to(DEVICE)
            gt_sevs    = batch["gt_sevs"].to(DEVICE)
            num_boxes  = batch["num_boxes"]
            has_anom   = batch["has_anomaly"].to(DEVICE)

            out = model(src, enh)
            loss, loss_dict = compute_hat_loss(
                out, gt_boxes, gt_cats, gt_sevs, num_boxes, has_anom
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()

        avg_train = epoch_loss / max(1, n_batches)

        # Validation
        avg_val, val_dict = _validate_hat(model, val_loader)
        print(f"  Ep{epoch}: train={avg_train:.4f}  val={avg_val:.4f}  "
              f"[giou={val_dict['giou']:.3f} cls={val_dict['cls']:.3f} "
              f"bin={val_dict['binary']:.3f}]")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), HAT_CKPT)
            print(f"  -> Saved (val={avg_val:.4f})")

    # =========================================================================
    # PHASE 2: Backbone fine-tuning (last 4 layers + head)
    # =========================================================================
    print(f"\n[HAT] Phase 2: Backbone fine-tune ({HAT_PHASE2_EPOCHS} epochs)")

    # Load best Phase 1 checkpoint
    if os.path.exists(HAT_CKPT):
        model.load_state_dict(torch.load(HAT_CKPT, map_location=DEVICE, weights_only=False))
        print("[HAT] Loaded best Phase 1 checkpoint")

    # Unfreeze last 4 backbone blocks
    model.unfreeze_backbone_last_n(4)

    # Separate param groups with different LRs
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params     = [p for n, p in model.named_parameters()
                       if p.requires_grad and 'backbone' not in n]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": HAT_BACKBONE_LR},
        {"params": head_params,     "lr": HAT_LR * 0.5},  # Slightly lower for stability
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=HAT_PHASE2_EPOCHS, eta_min=HAT_BACKBONE_LR * 0.01
    )

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[HAT] Trainable params (Phase 2): {total_trainable:,}")

    for epoch in range(1, HAT_PHASE2_EPOCHS + 1):
        model.train()
        # Backbone blocks that are unfrozen should be in train mode
        # But frozen blocks stay in eval
        for i, block in enumerate(model.backbone.blocks):
            if any(p.requires_grad for p in block.parameters()):
                block.train()
            else:
                block.eval()

        epoch_loss = 0
        n_batches  = 0

        for batch in tqdm(train_loader, desc=f"HAT Ph2 Ep{epoch}/{HAT_PHASE2_EPOCHS}"):
            src        = batch["src"].to(DEVICE)
            enh        = batch["enh"].to(DEVICE)
            gt_boxes   = batch["gt_bboxes"].to(DEVICE)
            gt_cats    = batch["gt_cats"].to(DEVICE)
            gt_sevs    = batch["gt_sevs"].to(DEVICE)
            num_boxes  = batch["num_boxes"]
            has_anom   = batch["has_anomaly"].to(DEVICE)

            # In Phase 2, backbone is partially unfrozen, so we need gradients
            # Override the no_grad in forward by calling sub-components directly
            src_features = model._extract_multiscale_with_grad(src)
            enh_features = model._extract_multiscale_with_grad(enh)

            diff_features = []
            for i, (src_f, enh_f, hcra) in enumerate(
                    zip(src_features, enh_features, model.hcra_layers)):
                diff_f = hcra(src_f, enh_f)
                diff_features.append(diff_f)

            fused = model.fpn(diff_features)
            out = model.decoder(fused)

            loss, loss_dict = compute_hat_loss(
                out, gt_boxes, gt_cats, gt_sevs, num_boxes, has_anom
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_train = epoch_loss / max(1, n_batches)

        # Validation
        avg_val, val_dict = _validate_hat(model, val_loader)
        print(f"  Ep{epoch}: train={avg_train:.4f}  val={avg_val:.4f}  "
              f"[giou={val_dict['giou']:.3f} cls={val_dict['cls']:.3f} "
              f"bin={val_dict['binary']:.3f}]")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), HAT_CKPT)
            print(f"  -> Saved (val={avg_val:.4f})")

    print(f"[HAT] Training complete. Best val_loss={best_val_loss:.4f}")


def _validate_hat(model, val_loader):
    """Run validation and return average loss."""
    model.eval()
    total_loss = 0
    n_batches  = 0
    agg_dict   = defaultdict(float)

    with torch.no_grad():
        for batch in val_loader:
            src        = batch["src"].to(DEVICE)
            enh        = batch["enh"].to(DEVICE)
            gt_boxes   = batch["gt_bboxes"].to(DEVICE)
            gt_cats    = batch["gt_cats"].to(DEVICE)
            gt_sevs    = batch["gt_sevs"].to(DEVICE)
            num_boxes  = batch["num_boxes"]
            has_anom   = batch["has_anomaly"].to(DEVICE)

            out = model(src, enh)
            loss, loss_dict = compute_hat_loss(
                out, gt_boxes, gt_cats, gt_sevs, num_boxes, has_anom
            )
            total_loss += loss.item()
            for k, v in loss_dict.items():
                agg_dict[k] += v
            n_batches += 1

    avg = total_loss / max(1, n_batches)
    for k in agg_dict:
        agg_dict[k] /= max(1, n_batches)
    return avg, dict(agg_dict)


# -- Add Phase 2 helper method to HAT model --
def _extract_multiscale_with_grad(self, img_tensor):
    """
    Same as _extract_multiscale but allows gradient flow through
    unfrozen backbone blocks (for Phase 2 fine-tuning).
    """
    features = self.backbone.get_intermediate_layers(
        img_tensor, n=self._extract_layers, reshape=False
    )
    return list(features)

# Monkey-patch onto the model class
HierarchicalAnomalyTransformer._extract_multiscale_with_grad = _extract_multiscale_with_grad


# ==============================================================================
# SEC 11 -- HAT INFERENCE DETECTOR
# ==============================================================================

class HATDetector:
    """Inference wrapper for the Hierarchical Anomaly Transformer."""

    def __init__(self, model_path, face_det, img_size=HAT_IMG_SIZE):
        self.face_det = face_det
        self.img_size = img_size
        self.model    = None

        if os.path.exists(model_path):
            print("[HAT] Loading model ...")
            self.model = HierarchicalAnomalyTransformer().to(DEVICE)
            self.model.load_state_dict(
                torch.load(model_path, map_location=DEVICE, weights_only=False))
            self.model.eval()
            print("[HAT] Ready")
        else:
            print("[HAT] No checkpoint found -- will use heuristic fallback")

    def detect(self, src_bgr, enh_bgr, W, H):
        """
        Returns (boxes_norm, scores, labels) for WBF.
        boxes_norm: [[x1n,y1n,x2n,y2n], ...] normalized to full image size.
        """
        if self.model is None:
            return [], [], []

        enh_r = align(src_bgr, enh_bgr)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        x1, y1, x2, y2 = [int(v) for v in face_xy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        pad = int((x2 - x1) * 0.15)
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)

        crop_h, crop_w = y2 - y1, x2 - x1
        if crop_h < 32 or crop_w < 32:
            return [], [], []

        src_tensor = self._to_tensor(src_bgr[y1:y2, x1:x2]).unsqueeze(0).to(DEVICE)
        enh_tensor = self._to_tensor(enh_r[y1:y2, x1:x2]).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = self.model(src_tensor, enh_tensor)

        pred_boxes = out["bboxes"][0].cpu().numpy()       # (Q, 4) cx,cy,w,h
        pred_conf  = torch.sigmoid(out["confidence"][0]).cpu().numpy()  # (Q,)
        pred_cls   = out["cls_logits"][0].cpu().numpy()   # (Q, C)
        pred_bin   = torch.sigmoid(out["binary_logit"][0]).item()

        # If image-level says no anomaly with high confidence, skip
        if pred_bin < 0.3:
            return [], [], []

        bxs, scs, lbs = [], [], []
        for i in range(len(pred_conf)):
            if pred_conf[i] < HAT_CONF_FLOOR:
                continue

            cx, cy, bw, bh = pred_boxes[i]
            # Convert from crop-normalized (cx,cy,w,h) to image-normalized (x1,y1,x2,y2)
            img_x1 = (x1 + (cx - bw / 2) * crop_w) / W
            img_y1 = (y1 + (cy - bh / 2) * crop_h) / H
            img_x2 = (x1 + (cx + bw / 2) * crop_w) / W
            img_y2 = (y1 + (cy + bh / 2) * crop_h) / H

            img_x1 = max(0, min(1, img_x1))
            img_y1 = max(0, min(1, img_y1))
            img_x2 = max(0, min(1, img_x2))
            img_y2 = max(0, min(1, img_y2))

            if img_x2 - img_x1 < 0.01 or img_y2 - img_y1 < 0.01:
                continue

            cat = int(np.argmax(pred_cls[i]))
            # Boost confidence with image-level prediction
            boosted_conf = float(pred_conf[i]) * (0.5 + 0.5 * pred_bin)
            bxs.append([img_x1, img_y1, img_x2, img_y2])
            scs.append(boosted_conf)
            lbs.append(float(cat))

        return bxs, scs, lbs

    def _to_tensor(self, img_bgr):
        img = cv2.resize(img_bgr, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)


# ==============================================================================
# SEC 12 -- YOLO DATASET BUILDER
# ==============================================================================

def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det, split="train"):
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0

    for oid, anns in tqdm(labels.items(), desc=f"YOLO {split}"):
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not sp or not ep: skipped += 1; continue
        src = load_bgr(sp); enh = load_bgr(ep)
        if src is None or enh is None: skipped += 1; continue
        enh_r = align(src, enh); H, W = enh_r.shape[:2]
        canvas = np.concatenate([src, enh_r], axis=1)
        cH, cW = canvas.shape[:2]
        cv2.imwrite(str(img_dir/f"{oid}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        yolo_lines = []
        if anns:
            for ann in anns:
                lbl = ann.get("label", {})
                cat_id = cn2id(lbl.get("画质问题","结构失真"))
                region = lbl.get("region")
                if region:
                    bxywh = region_to_xywh(region); bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)
                else:
                    fxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
                    bxywh = list(xyxy2xywh(fxy)); bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)
                cx = (bxywh[0] + bxywh[2]/2) / cW
                cy = (bxywh[1] + bxywh[3]/2) / cH
                nw = bxywh[2] / cW; nh = bxywh[3] / cH
                if nw > 0.001 and nh > 0.001:
                    yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        with open(str(lbl_dir/f"{oid}.txt"), "w") as f:
            f.write("\n".join(yolo_lines))
    print(f"[YOLO {split}] {len(labels)-skipped} images | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {
        "path": str(Path(out_dir).resolve()),
        "train": "train/images", "val": "val/images",
        "nc": NUM_CATS,
        "names": [CAT_ID2EN[i] for i in range(NUM_CATS)],
    }
    p = str(Path(out_dir)/"data.yaml")
    with open(p, "w") as f: yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8x for {YOLO_EPOCHS} epochs ...")
    model = YOLO("yolov8x.pt")
    model.train(
        data=yaml_path, epochs=YOLO_EPOCHS, imgsz=YOLO_IMGSZ, batch=YOLO_BATCH,
        lr0=1e-3, lrf=0.01, momentum=0.937, weight_decay=5e-4,
        warmup_epochs=3, cos_lr=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.3,
        fliplr=0.5, flipud=0.0, mosaic=0.5, mixup=0.1, copy_paste=0.0,
        device=0, workers=4, project=WORK_DIR, name="yolo_run",
        exist_ok=True, val=True, save=True, patience=15, amp=True, verbose=False,
    )
    best = f"{WORK_DIR}/yolo_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[YOLO] Best checkpoint saved -> {ckpt_path}")
    else:
        last = f"{WORK_DIR}/yolo_run/weights/last.pt"
        if os.path.exists(last):
            shutil.copy(last, ckpt_path)
    return ckpt_path


# ==============================================================================
# SEC 13 -- VLM PROMPT & DATASET
# ==============================================================================

SYSTEM_P = (
    "You are an expert image quality analyst specializing in detecting facial anomalies "
    "introduced by AI face enhancement. You compare original and enhanced face images."
)

USER_P = """\
Two images are provided:
- Image 1 = ORIGINAL (before enhancement)
- Image 2 = ENHANCED (after AI face enhancement)

Detect every facial anomaly introduced in Image 2.

CATEGORIES:
0 - Erroneous Generation: Wrong identity / hallucinated features on blurry input
1 - Structural Distortion: Unnatural anatomy, distorted shape, face-neck misalignment
2 - Facial Artifacts: Ghosting, smearing, color blobs, dirty patches
3 - Facial Texture Abnormality: Over-smoothed plastic skin OR fake synthesized detail
4 - Facial Color Difference: Skin tone mismatch face vs original / face vs neck

BBOX: [x_min, y_min, width, height] in absolute pixels of Image 2.
SEVERITY: float [-5.0, 0.0]  (-5=catastrophic, -3=severe, -2=moderate, -1=minor)

OUTPUT: Valid JSON only -- no markdown, no prose. Max 5 detections.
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
        return json.dumps({"has_anomaly": False, "detections": []})
    dets = []
    for ann in anns:
        lbl = ann.get("label", {})
        cat = cn2id(lbl.get("画质问题","结构失真"))
        sev = float(lbl.get("严重程度打分","-2") or "-2")
        sev = max(-5., min(0., sev))
        reg = lbl.get("region")
        bbox = clamp_xywh(region_to_xywh(reg), img_w, img_h) if reg else [0., 0., float(img_w), float(img_h)]
        dets.append({"category_id": cat, "confidence": 0.95,
                     "severity": round(sev, 1),
                     "bbox": [round(v, 1) for v in bbox]})
    return json.dumps({"has_anomaly": True, "detections": dets}, ensure_ascii=False)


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
        tgt = build_gt_json(anns, W, H)
        rec = dict(src=sp, enh=ep, tgt=tgt, has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a = int(max_n * 0.60); n_n = max_n - n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
    recs = anom[:n_a] + norm[:n_n]; random.shuffle(recs)
    print(f"[VLM-Data] anom={min(len(anom),n_a)} norm={min(len(norm),n_n)} total={len(recs)}")
    return recs


# ==============================================================================
# SEC 14 -- VLM LoRA FINE-TUNING
# ==============================================================================

def load_base(model_id):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    print(f"[VLM] Loading {model_id} ...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="auto"
    )
    proc = AutoProcessor.from_pretrained(
        model_id, min_pixels=128*28*28, max_pixels=512*28*28
    )
    return model, proc


def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
                     target_modules=LORA_TARGETS, lora_dropout=LORA_DROPOUT,
                     bias="none", task_type=TaskType.CAUSAL_LM)
    m = get_peft_model(model, cfg); m.print_trainable_parameters(); return m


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
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if pvi:
        imgs, vids = pvi(msgs)
        inputs = proc(text=[text], images=imgs, videos=vids,
                      padding=True, return_tensors="pt")
    else:
        pils = [Image.open(rec["src"]).convert("RGB"),
                Image.open(rec["enh"]).convert("RGB")]
        inputs = proc(text=[text], images=pils, padding=True, return_tensors="pt")

    seq_len = inputs["input_ids"].shape[1]
    if seq_len > max_len:
        raise ValueError(f"seq_len={seq_len} > max_len={max_len}")

    ids = inputs["input_ids"][0]
    ids_list = ids.tolist()
    asst_tok = proc.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
    labels = [-100] * len(ids_list)
    for i in range(len(ids_list) - len(asst_tok)):
        if ids_list[i:i+len(asst_tok)] == asst_tok:
            for j in range(i + len(asst_tok), len(ids_list)):
                labels[j] = ids_list[j]
            break

    return {
        "input_ids":      ids.unsqueeze(0),
        "attention_mask": inputs["attention_mask"],
        "labels":         torch.tensor(labels, dtype=torch.long).unsqueeze(0),
        "pixel_values":   inputs.get("pixel_values"),
        "image_grid_thw": inputs.get("image_grid_thw"),
    }


def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup
    model.train()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=VLM_LR, weight_decay=0.01)
    steps_ep    = max(1, len(train_recs) // (VLM_BATCH * GRAD_ACCUM))
    total_steps = steps_ep * VLM_EPOCHS
    warmup      = max(1, int(total_steps * 0.05))
    scheduler   = get_cosine_schedule_with_warmup(optimizer, warmup, total_steps)

    print(f"[VLM-Train] {len(train_recs)} train  {len(val_recs)} val  "
          f"steps/ep={steps_ep}  total={total_steps}")

    best_vl = float("inf")
    for epoch in range(1, VLM_EPOCHS + 1):
        random.shuffle(train_recs)
        optimizer.zero_grad(); step = 0; ep_loss = 0.

        for si in tqdm(range(steps_ep), desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                idx = (si * GRAD_ACCUM + mi) % len(train_recs)
                try:
                    b = _make_inputs(train_recs[idx], proc, VLM_MAX_LEN)
                    b_gpu = {k: v.to(DEVICE) for k, v in b.items() if v is not None}
                    out   = model(**b_gpu)
                    loss  = out.loss / GRAD_ACCUM
                    loss.backward(); ep_loss += loss.item()
                except Exception:
                    continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step += 1

            if step % 50 == 0:
                print(f"  step={step}  loss={ep_loss/max(1,step):.4f}  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

        # Validation
        model.eval(); vl_list = []
        for rec in val_recs[:min(40, len(val_recs))]:
            try:
                b = _make_inputs(rec, proc, VLM_MAX_LEN)
                b_gpu = {k: v.to(DEVICE) for k, v in b.items() if v is not None}
                with torch.no_grad():
                    vl_list.append(model(**b_gpu).loss.item())
            except:
                pass
        model.train()
        if vl_list:
            vl = float(np.mean(vl_list))
            print(f"  [Ep{epoch}] val_loss={vl:.4f}")
            if vl < best_vl:
                best_vl = vl
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir); proc.save_pretrained(out_dir)
                print(f"  -> Saved (val_loss={vl:.4f})")
        else:
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir); proc.save_pretrained(out_dir)

    print(f"[VLM-Train] Done  best_val_loss={best_vl:.4f}")


# ==============================================================================
# SEC 15 -- WEIGHTED BOX FUSION
# ==============================================================================

def wbf_fuse(
    boxes_list:  List[List[List[float]]],
    scores_list: List[List[float]],
    labels_list: List[List[int]],
    W: int, H: int,
    weights=WBF_WEIGHTS,
    iou_thr=WBF_IOU_THRESH,
    skip_thr=WBF_SKIP_BOX,
) -> List[Dict]:
    """Run Weighted Box Fusion across multiple detectors."""
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        return _nms_fallback(boxes_list, scores_list, labels_list, W, H)

    valid = [(b, s, l, w) for (b, s, l), w in zip(zip(boxes_list, scores_list, labels_list), weights) if b]
    if not valid:
        return []
    bx, sc, lb, wts = zip(*valid)

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        list(bx), list(sc), list(lb),
        weights=wts, iou_thr=iou_thr, skip_box_thr=skip_thr,
    )

    results = []
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1, y1, x2, y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        bxywh = clamp_xywh([x1, y1, x2-x1, y2-y1], W, H)
        results.append(dict(bbox_xywh=bxywh, score=float(score),
                            category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


def _nms_fallback(boxes_list, scores_list, labels_list, W, H):
    """Simple greedy NMS if ensemble_boxes not available."""
    all_dets = []
    for bxs, scs, lbs in zip(boxes_list, scores_list, labels_list):
        for b, s, l in zip(bxs, scs, lbs):
            x1, y1, x2, y2 = b[0]*W, b[1]*H, b[2]*W, b[3]*H
            all_dets.append(dict(bbox_xywh=[x1, y1, x2-x1, y2-y1],
                                 score=s, category_id=int(round(l))))
    all_dets.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for d in all_dets:
        if not any(iou(d["bbox_xywh"], k["bbox_xywh"]) > WBF_IOU_THRESH for k in kept):
            kept.append(d)
        if len(kept) >= MAX_BBOXES: break
    return kept


# ==============================================================================
# SEC 16 -- INFERENCE MODELS (YOLO + VLM)
# ==============================================================================

class YOLODetector:
    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO] Loaded {ckpt}")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        H, W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)
        canvas = np.concatenate([src_bgr, enh_r], axis=1)

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0]); lb = int(box.cls[0])
                x1r = x1 - W; x2r = x2 - W
                if x2r <= 0 or x1r >= W: continue
                x1r = max(0., x1r); x2r = min(float(W), x2r)
                y1 = max(0., y1); y2 = min(float(H), y2)
                if x2r - x1r < 4 or y2 - y1 < 4: continue
                bxs.append([x1r/W, y1/H, x2r/W, y2/H])
                scs.append(sc); lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(canvas)

        if tta:
            canvas_flip = cv2.flip(canvas, 1)
            fb, fs, fl = _run(canvas_flip)
            fb_unflipped = []
            for b in fb:
                x1n, y1n, x2n, y2n = b
                fb_unflipped.append([1-x2n, y1n, 1-x1n, y2n])
            fb2, fs2, fl2 = [], [], []
            for b, s, l in zip(fb_unflipped, fs, fl):
                if b[2] > 0.5 and b[0] >= 0.5:
                    x1r = (b[0]-0.5)*2; x2r = (b[2]-0.5)*2
                    fb2.append([x1r, b[1], x2r, b[3]])
                    fs2.append(s*0.9); fl2.append(l)
            bxs += fb2; scs += fs2; lbs += fl2

        return bxs, scs, lbs


class VLMDetector:
    def __init__(self, lora_dir, base_id=BASE_MODEL_ID):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        try:
            from qwen_vl_utils import process_vision_info as pvi
            self._pvi = pvi
        except ImportError:
            self._pvi = None

        print("[VLM-Inf] Loading ...")
        t0 = time.time()
        if os.path.isdir(lora_dir) and os.path.exists(f"{lora_dir}/adapter_config.json"):
            from peft import PeftModel
            base = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
            m = PeftModel.from_pretrained(base, lora_dir)
            self.model = m.merge_and_unload()
            print("[VLM-Inf] LoRA merged")
        else:
            print("[VLM-Inf] No LoRA -- zero-shot base")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                base_id, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map="auto")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            lora_dir if os.path.isdir(lora_dir) else base_id,
            min_pixels=128*28*28, max_pixels=768*28*28)
        print(f"[VLM-Inf] Ready {time.time()-t0:.1f}s")

    def detect(self, src_path, enh_path, W, H):
        """Returns (boxes_norm, scores, labels, severities_dict, has_anomaly)."""
        msgs = [{"role":"user","content":[
            {"type":"text","text":"ORIGINAL image:"},
            {"type":"image","image":f"file://{src_path}"},
            {"type":"text","text":"ENHANCED image:"},
            {"type":"image","image":f"file://{enh_path}"},
            {"type":"text","text":USER_P},
        ]}]
        text = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        if self._pvi:
            imgs, vids = self._pvi(msgs)
            inputs = self.processor(text=[text], images=imgs, videos=vids,
                                    padding=True, return_tensors="pt").to(DEVICE)
        else:
            pils = [Image.open(src_path).convert("RGB"),
                    Image.open(enh_path).convert("RGB")]
            inputs = self.processor(text=[text], images=pils,
                                    padding=True, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=512, do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        raw = self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)[0]
        parsed = self._parse(raw)

        bxs, scs, lbs, sevs = [], [], [], {}
        for d in parsed.get("detections", []):
            sc = float(d.get("confidence", 0.5))
            if sc < VLM_CONF_FLOOR: continue
            lb = int(d.get("category_id", 1))
            sev = float(d.get("severity", -2.0))
            raw_bbox = d.get("bbox")
            if raw_bbox and len(raw_bbox) == 4:
                bx = clamp_xywh(raw_bbox, W, H)
                x1n, y1n = bx[0]/W, bx[1]/H
                x2n, y2n = (bx[0]+bx[2])/W, (bx[1]+bx[3])/H
            else:
                x1n, y1n, x2n, y2n = 0., 0., 1., 1.
            bxs.append([x1n, y1n, x2n, y2n])
            scs.append(sc); lbs.append(float(lb))
            key = (round(x1n, 3), round(y1n, 3)); sevs[key] = sev

        return bxs, scs, lbs, sevs, parsed.get("has_anomaly", False)

    @staticmethod
    def _parse(text):
        text = re.sub(r"```[a-z]*", "", text).replace("```", "").strip()
        for pat in [r'\{[^{}]*"has_anomaly"[^{}]*\}',
                    r'\{.*?"has_anomaly".*?\}', r'\{.*\}']:
            m = re.search(pat, text, re.DOTALL)
            if m:
                try:
                    o = json.loads(m.group())
                    if "has_anomaly" in o:
                        o.setdefault("detections", []); return o
                except:
                    pass
        kw = text.lower()
        has = any(w in kw for w in ("anomal","distort","artifact","abnormal","plastic"))
        return {"has_anomaly": has, "detections": []}


# ==============================================================================
# SEC 17 -- MASTER INFERENCE PIPELINE
# ==============================================================================

class MasterPipeline:
    """
    4-way fusion pipeline: YOLO + VLM + CV + HAT
    HAT is the primary detector (weight=0.55), others provide diversity.
    """
    def __init__(self, yolo, vlm, hat_det, face_det, diff_an, sev_est, use_tta=True):
        self.yolo     = yolo
        self.vlm      = vlm
        self.hat      = hat_det
        self.face_det = face_det
        self.diff_an  = diff_an
        self.sev_est  = sev_est
        self.use_tta  = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0,
                     bboxes=[], category_ids=[], scores=[], severities=[])
        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: return empty

        enh_r = self.diff_an.align(src, enh)
        H, W = enh_r.shape[:2]
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # -- Track A: YOLO --
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(src, enh_r, tta=self.use_tta)
        except Exception:
            y_bxs, y_scs, y_lbs = [], [], []

        # -- Track B: VLM --
        try:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = self.vlm.detect(
                src_path, enh_path, W, H)
        except Exception:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = [], [], [], {}, False

        # -- Track C: CV Diff --
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            regs = self.diff_an.localize(src, enh_r, face_xy, top_k=5)
            for reg in regs:
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                cat = self.diff_an.heuristic_cat(st)
                conf = min(0.78, reg["mean_diff"]/50. + 0.20)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(float(conf)); c_lbs.append(float(cat))

        # -- Track D: HAT (Primary) --
        try:
            h_bxs, h_scs, h_lbs = self.hat.detect(src, enh_r, W, H)
        except Exception:
            h_bxs, h_scs, h_lbs = [], [], []

        # -- Anomaly status (high recall) --
        has_anomaly = (
            vlm_anom or
            bool(y_bxs) or
            bool(h_bxs) or
            (cv_anom and cv_score > CV_DIFF_THRESH)
        )
        if not has_anomaly:
            return empty

        # -- WBF Fusion (4-way) --
        fused = wbf_fuse(
            [y_bxs, v_bxs, c_bxs, h_bxs],
            [y_scs, v_scs, c_scs, h_scs],
            [y_lbs, v_lbs, c_lbs, h_lbs],
            W, H,
        )

        if not fused:
            # Fallback: full face bbox
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            cat = self.diff_an.heuristic_cat(st)
            sev = self.sev_est.from_cv(st)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                          score=max(0.30, cv_score/50. + 0.25),
                          category_id=cat, _sev=sev)]

        # -- Build output --
        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh  = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy  = xywh2xyxy(bxywh)
            st     = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            x1n = round(bxywh[0]/W, 3)
            y1n = round(bxywh[1]/H, 3)
            vlm_sev = v_sevs.get((x1n, y1n))
            severity = d.get("_sev") or self.sev_est.fuse(cv_sev, vlm_sev)

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ==============================================================================
# SEC 18 -- EVALUATION
# ==============================================================================

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels = load_csv(VAL_CSV)
    oids   = list(labels.keys())[:max_n]
    TP = FP = FN = 0
    for oid in tqdm(oids, desc="Val"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt = 1 if labels[oid] else 0
        pr = pipeline.process(sp, ep, oid)["anomaly_status"]
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP / (TP+FP+1e-9); r = TP / (TP+FN+1e-9)
    f1 = 2*p*r / (p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f} (TP={TP} FP={FP} FN={FN})\n")


# ==============================================================================
# SEC 19 -- SEVERITY TRAINING DATA COLLECTOR
# ==============================================================================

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
        enh_r = diff_an.align(src, enh); H, W = enh_r.shape[:2]
        face_xy = face_det.best_xyxy(enh_r) or face_det.heuristic(H, W)
        for ann in anns:
            lbl = ann.get("label", {})
            sev = float(lbl.get("严重程度打分","-2") or "-2")
            reg = lbl.get("region")
            bbox_xyxy = xywh2xyxy(clamp_xywh(region_to_xywh(reg), W, H)) if reg else face_xy
            st = diff_an.region_stats(src, enh_r, bbox_xyxy)
            if not st["valid"]: continue
            feats.append(DiffAnalyzer.features(st))
            targets.append(float(max(-5., min(0., sev))))
    if not feats:
        return np.zeros((0,8), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, np.float32)


# ==============================================================================
# SEC 20 -- MAIN
# ==============================================================================

def main():
    print("\n" + "="*65)
    print("  EXP005 -- Hierarchical Anomaly Transformer (HAT)")
    print("  NTIRE CVPR 2026  |  NeurIPS 2026 Oral Target")
    print("  4-way Fusion: YOLO + VLM + CV + HAT")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an  = DiffAnalyzer()
    sev_est  = SeverityEstimator()

    # ==========================================================================
    # PHASE 1 -- Severity Regressor Training
    # ==========================================================================
    print("\n" + "-"*50)
    print("PHASE 1: Severity Regressor Training")
    print("-"*50)
    if os.path.exists(TRAIN_CSV):
        feats, sev_labels = collect_sev_data(
            TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det, max_n=3000)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(
                VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det, max_n=1000)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sev_labels = np.concatenate([sev_labels, sv])
        sev_est.train(feats, sev_labels)

    # ==========================================================================
    # PHASE 2 -- YOLO Fine-tuning
    # ==========================================================================
    print("\n" + "-"*50)
    print("PHASE 2: YOLOv8x Fine-tuning")
    print("-"*50)
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                           YOLO_DATA_DIR, face_det, split="train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                               YOLO_DATA_DIR, face_det, split="val")
        else:
            shutil.copytree(f"{YOLO_DATA_DIR}/train", f"{YOLO_DATA_DIR}/val",
                            dirs_exist_ok=True)
        yaml_path = write_yolo_yaml(YOLO_DATA_DIR)
        train_yolo(yaml_path, YOLO_CKPT)
    else:
        print("[Skip] No train CSV -- YOLO will use pretrained weights")
        if not os.path.exists(YOLO_CKPT):
            from ultralytics import YOLO
            YOLO("yolov8x.pt")
    yolo_ckpt_use = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8x.pt"

    # ==========================================================================
    # PHASE 3 -- HAT Training (NOVEL -- Hierarchical Anomaly Transformer)
    # ==========================================================================
    print("\n" + "-"*50)
    print("PHASE 3: Hierarchical Anomaly Transformer (HAT) Training")
    print("-"*50)
    if os.path.exists(TRAIN_CSV):
        train_ds = HATDataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                              face_det, img_size=HAT_IMG_SIZE, augment=True)
        val_ds = (HATDataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                             face_det, img_size=HAT_IMG_SIZE, augment=False)
                  if os.path.exists(VAL_CSV) else train_ds)

        hat_model = HierarchicalAnomalyTransformer().to(DEVICE)

        total_params   = sum(p.numel() for p in hat_model.parameters())
        trainable      = sum(p.numel() for p in hat_model.parameters() if p.requires_grad)
        print(f"[HAT] Total params: {total_params:,} | Trainable: {trainable:,}")

        train_hat(hat_model, train_ds, val_ds)

        del hat_model
        torch.cuda.empty_cache()
        print("[HAT] Memory freed")

    # ==========================================================================
    # PHASE 4 -- VLM LoRA Fine-tuning
    # ==========================================================================
    print("\n" + "-"*50)
    print("PHASE 4: Qwen2-VL-7B LoRA Fine-tuning")
    print("-"*50)
    if os.path.exists(TRAIN_CSV):
        all_recs = build_vlm_records(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                                     max_n=MAX_TRAIN_SAMP)
        if os.path.exists(VAL_CSV):
            val_extra = build_vlm_records(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                          max_n=500)
        else:
            val_extra = []
        sp = int(len(all_recs) * 0.92)
        train_recs = all_recs[:sp]
        val_recs   = all_recs[sp:] + val_extra[:50]

        base, proc = load_base(BASE_MODEL_ID)
        lora_m     = apply_lora(base)
        run_vlm_training(lora_m, proc, train_recs, val_recs, VLM_CKPT_DIR)
        del lora_m, base; torch.cuda.empty_cache()
        print("[VLM-Train] Memory freed")

    # ==========================================================================
    # PHASE 5 -- Build Inference Pipeline
    # ==========================================================================
    print("\n" + "-"*50)
    print("PHASE 5: Inference (4-way: YOLO + VLM + CV + HAT)")
    print("-"*50)

    yolo_det = YOLODetector(yolo_ckpt_use)
    vlm_det  = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)
    hat_det  = HATDetector(HAT_CKPT, face_det, img_size=HAT_IMG_SIZE)

    pipeline = MasterPipeline(
        yolo_det, vlm_det, hat_det, face_det, diff_an, sev_est, use_tta=True
    )

    # Validation check
    evaluate(pipeline, max_n=80)

    # Test inference
    test_oids = get_test_oids(TEST_SRC_DIR)
    print(f"[Test] {len(test_oids)} samples\n")
    predictions, errors = [], 0

    for oid in tqdm(test_oids, desc="Test"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png","_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception as ex:
            print(f"\n[Error] {oid}: {ex}")
            pred = dict(object_id=oid, anomaly_status=0,
                        bboxes=[], category_ids=[], scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    # Summary
    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    n_box  = sum(len(p["bboxes"]) for p in predictions)
    cat_d  = defaultdict(int)
    for p in predictions:
        for c in p["category_ids"]: cat_d[c] += 1

    print("\n" + "="*65)
    print("  COMPLETE -- EXP005 Hierarchical Anomaly Transformer (HAT)")
    print(f"  Output       : {OUTPUT_PATH}")
    print(f"  Total        : {len(predictions)}")
    print(f"  Anomaly      : {n_anom}  ({100*n_anom/max(1,len(predictions)):.1f}%)")
    print(f"  Total boxes  : {n_box}")
    print(f"  Errors       : {errors}")
    for k, v in sorted(cat_d.items()):
        print(f"  [{k}] {CAT_ID2EN[k]}: {v}")
    print("="*65)


if __name__ == "__main__":
    main()
