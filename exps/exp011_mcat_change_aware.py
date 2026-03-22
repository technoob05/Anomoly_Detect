#!/usr/bin/env python3
"""
+===============================================================================+
|  EXP011 -- Multi-scale Change-Aware Transformer (MCAT) for Face Anomaly Det  |
|  NTIRE CVPR 2026  |  Kaggle H100                                             |
+===============================================================================+
|  NOVELTY: Adapt MCAT (ACM MM 2024, remote sensing change detection) to the   |
|  face enhancement anomaly detection domain with key modifications:            |
|                                                                               |
|  1. Shared ConvNeXt-Tiny backbone extracts multi-scale features for both      |
|     source and enhanced images (Siamese style)                                |
|  2. Dynamic Change-Aware Attention (DCAA) at each scale:                      |
|     - Window self-attention (7x7) within each image                           |
|     - Cross-temporal attention between src/enh                                |
|     - Change tokens = softmax(Q_enh @ K_src^T) @ V_src - V_enh               |
|     - 2 rounds of alternating self/cross attention                            |
|  3. Multi-scale Change-Enhanced Aggregator (MCEA):                            |
|     - Bottom-up + Top-down pathways with channel attention gates              |
|  4. Sliding-Window Dissimilarity Cross-Attention (SWDCA):                     |
|     - Efficient cross-attention in 8x8 windows at scales C2, C3              |
|     - Dissimilarity = 1 - attn_weights to highlight changes                   |
|  5. FCOS-style anchor-free detection head with face-aware weighting           |
|                                                                               |
|  Training: 2-phase (frozen backbone then partial unfreeze)                    |
|  Fusion: 3-way WBF (MCAT + YOLOv8m + CV diff)                               |
+===============================================================================+
"""

import subprocess, sys, os

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("[Setup] Installing dependencies ...")
_pip("insightface", "onnxruntime-gpu")
_pip("einops", "timm>=0.9.0", "scikit-image")
_pip("ultralytics>=8.4.0")
_pip("ensemble-boxes", "scikit-learn", "albumentations")
print("[Setup] Done\n")

import json, csv, ast, re, time, warnings, glob, math, shutil, random
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
from functools import partial

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from skimage.metrics import structural_similarity as ssim
from sklearn.isotonic import IsotonicRegression
import timm
from einops import rearrange, repeat

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ── Paths (same as exp004) ──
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
MCAT_CKPT     = f"{WORK_DIR}/mcat_best.pt"
YOLO_DATA_DIR = f"{WORK_DIR}/yolo_dataset"
YOLO_CKPT     = f"{WORK_DIR}/yolo_best.pt"
OUTPUT_PATH   = f"{WORK_DIR}/prediction.json"

# ── MCAT Hyperparams ──
MCAT_INPUT_SIZE   = 384   # reduced from 512 to save VRAM
MCAT_BATCH        = 4    # reduced from 8
MCAT_PHASE1_EP    = 30
MCAT_PHASE2_EP    = 20
MCAT_PHASE1_LR    = 2e-3
MCAT_PHASE2_LR    = 5e-5
MCAT_NUM_WORKERS  = 4

# ── YOLO Hyperparams ──
YOLO_EPOCHS    = 80
YOLO_IMGSZ     = 640
YOLO_BATCH     = 16
YOLO_PATIENCE  = 25
NEG_SAMPLE_RATIO = 0.20

# ── Detection ──
MAX_BBOXES      = 10
MCAT_CONF_FLOOR = 0.15
YOLO_CONF_FLOOR = 0.15
CV_DIFF_THRESH  = 4.0
CV_SSIM_THRESH  = 0.92

# ── Fusion ──
WBF_WEIGHTS    = [0.55, 0.25, 0.20]   # mcat, yolo, cv
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05

# ── Loss weights ──
LOSS_W_CLS      = 1.0
LOSS_W_BBOX     = 2.0
LOSS_W_CENTER   = 1.0
LOSS_W_CHANGE   = 0.3
LOSS_W_SEV      = 0.5

# ── Categories ──
CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5

# ==============================================================================
#  DATA UTILITIES (same as exp004)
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
        lbl = ann.get("label", {}); reg = lbl.get("region")
        if reg:
            key = (round(reg["tl"]["x"],1), round(reg["tl"]["y"],1),
                   round(reg["br"]["x"],1), round(reg["br"]["y"],1),
                   lbl.get("画质问题",""))
            if key not in seen: seen.add(key); unique.append(ann)
        else: unique.append(ann)
    return unique


# ==============================================================================
#  FACE DETECTOR
# ==============================================================================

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
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)
        x1,y1,x2,y2=map(float,faces[0].bbox); H,W=bgr.shape[:2]; bw,bh=x2-x1,y2-y1
        return [max(0,x1-bw*expand),max(0,y1-bh*expand),min(W,x2+bw*expand),min(H,y2+bh*expand)]

    def heuristic(self, H, W): return [W*0.15, H*0.05, W*0.85, H*0.75]


# ==============================================================================
#  DIFF ANALYZER
# ==============================================================================

class DiffAnalyzer:
    def quick_check(self, src, enh, face_xyxy):
        enh=align(src,enh); st=self.region_stats(src,enh,face_xyxy)
        if not st["valid"]: return False,0.0
        score=st["mean_diff"]*0.6+(1-st["ssim"])*30.0*0.4
        return (st["mean_diff"]>CV_DIFF_THRESH or st["ssim"]<CV_SSIM_THRESH), float(score)

    def region_stats(self, src, enh, bbox_xyxy):
        enh=align(src,enh); H,W=src.shape[:2]
        x1,y1,x2,y2=int(bbox_xyxy[0]),int(bbox_xyxy[1]),int(bbox_xyxy[2]),int(bbox_xyxy[3])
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
        return dict(valid=True,mean_diff=float(md),lum_diff=ld,color_diff=cd,ssim=ss,tex_ratio=tr,lap_diff=lp)

    def localize(self, src, enh, face_xyxy, top_k=5, min_area=80):
        enh=align(src,enh); H,W=src.shape[:2]
        fx1,fy1,fx2,fy2=(int(v) for v in face_xyxy)
        fx1,fy1=max(0,fx1),max(0,fy1); fx2,fy2=min(W,fx2),min(H,fy2)
        if fx2-fx1<16 or fy2-fy1<16: return []
        sf=src[fy1:fy2,fx1:fx2]; ef=enh[fy1:fy2,fx1:fx2]
        sl=cv2.cvtColor(sf,cv2.COLOR_BGR2LAB).astype(np.float32)
        el=cv2.cvtColor(ef,cv2.COLOR_BGR2LAB).astype(np.float32)
        diff=np.abs(sl-el).mean(axis=2); ds=cv2.GaussianBlur(diff,(21,21),0)
        mu,sg_=ds.mean(),ds.std()
        binary=(ds>max(mu+sg_,CV_DIFF_THRESH)).astype(np.uint8)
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
            md_=float(diff[labels_m==i].mean())
            regs.append(dict(bbox_xyxy=[float(cx1),float(cy1),float(cx1+cw),float(cy1+ch)],mean_diff=md_,area=area))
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


# ==============================================================================
#  SEVERITY ESTIMATOR (same as exp004)
# ==============================================================================

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,128),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(128,64),nn.ReLU(),nn.Dropout(0.1),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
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
            self.iso=IsotonicRegression(out_of_bounds="clip")
            self.iso.fit(raw.reshape(-1,1),labels)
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


# ==============================================================================
#  MCAT MODEL ARCHITECTURE
# ==============================================================================

class WindowAttention(nn.Module):
    """Window-based multi-head self-attention with relative position bias."""
    def __init__(self, dim, num_heads=4, window_size=7, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2*window_size-1)*(2*window_size-1), num_heads))
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flat = torch.flatten(coords, 1)
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self, x):
        """x: (B*nW, Wh*Ww, C)"""
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        rpi = self.relative_position_index.view(-1)
        ws2 = self.window_size * self.window_size
        if N == ws2:
            relative_bias = self.relative_position_bias_table[rpi].view(ws2, ws2, -1)
            relative_bias = relative_bias.permute(2, 0, 1).contiguous()
            attn = attn + relative_bias.unsqueeze(0)

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class CrossTemporalAttention(nn.Module):
    """Cross-attention between source and enhanced features.
    Pools spatial dims to MAX_S x MAX_S to avoid quadratic OOM on large feature maps."""
    MAX_S = 32  # max spatial side → max N = 32*32 = 1024 tokens

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, query, context):
        """query: (B, N, C), context: (B, N, C) where N = H*W (may be large)."""
        B, N, C = query.shape
        nh = self.num_heads
        hd = C // nh

        # Pool to MAX_S x MAX_S if too large
        H = W = int(math.sqrt(N))
        if H * W == N and H > self.MAX_S:
            # Reshape to 4D, pool, reshape back
            q4 = query.permute(0, 2, 1).reshape(B, C, H, W)
            c4 = context.permute(0, 2, 1).reshape(B, C, H, W)
            q4 = F.adaptive_avg_pool2d(q4, (self.MAX_S, self.MAX_S))
            c4 = F.adaptive_avg_pool2d(c4, (self.MAX_S, self.MAX_S))
            Ns = self.MAX_S * self.MAX_S
            q_s = q4.reshape(B, C, Ns).permute(0, 2, 1)
            c_s = c4.reshape(B, C, Ns).permute(0, 2, 1)
        else:
            q_s, c_s, Ns = query, context, N

        q = self.q_proj(q_s).reshape(B, Ns, nh, hd).permute(0, 2, 1, 3)
        k = self.k_proj(c_s).reshape(B, Ns, nh, hd).permute(0, 2, 1, 3)
        v = self.v_proj(c_s).reshape(B, Ns, nh, hd).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out_s = (attn @ v).transpose(1, 2).reshape(B, Ns, C)
        out_s = self.out_proj(out_s)  # (B, Ns, C)

        # Upsample back to original N if we pooled
        if Ns != N and H * W == N:
            out_4d = out_s.permute(0, 2, 1).reshape(B, C, self.MAX_S, self.MAX_S)
            out_4d = F.interpolate(out_4d, size=(H, W), mode='bilinear', align_corners=False)
            return out_4d.reshape(B, C, N).permute(0, 2, 1)
        return out_s


def window_partition(x, window_size):
    """Partition feature map into non-overlapping windows.
    x: (B, H, W, C) -> (B*nW, Wh*Ww, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
    return windows

def window_unpartition(windows, window_size, H, W):
    """Reverse of window_partition.
    windows: (B*nW, Wh*Ww, C) -> (B, H, W, C)
    """
    Wh = Ww = window_size
    nH = H // window_size
    nW = W // window_size
    B = windows.shape[0] // (nH * nW)
    x = windows.view(B, nH, nW, Wh, Ww, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class DynamicChangeAwareAttention(nn.Module):
    """
    DCAA: The key novelty from MCAT adapted for face domain.
    Alternates between window self-attention and cross-temporal attention
    for `n_rounds` iterations. Produces explicit change tokens.
    """
    def __init__(self, dim, num_heads=4, window_size=7, n_rounds=2):
        super().__init__()
        self.window_size = window_size
        self.n_rounds = n_rounds
        self.dim = dim

        # Self-attention (shared for src and enh within windows)
        self.self_attn = nn.ModuleList([
            WindowAttention(dim, num_heads, window_size) for _ in range(n_rounds)
        ])
        self.self_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_rounds)])

        # Cross-temporal attention
        self.cross_attn_src2enh = nn.ModuleList([
            CrossTemporalAttention(dim, num_heads) for _ in range(n_rounds)
        ])
        self.cross_attn_enh2src = nn.ModuleList([
            CrossTemporalAttention(dim, num_heads) for _ in range(n_rounds)
        ])
        self.cross_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_rounds)])

        # FFN after each round
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim * 4, dim)
            ) for _ in range(n_rounds)
        ])
        self.ffn_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_rounds)])

        # Change token projection
        self.change_proj = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.change_norm = nn.LayerNorm(dim)

    def _pad_to_window(self, x, ws):
        """Pad spatial dims to be divisible by window_size. x: (B, H, W, C)"""
        B, H, W, C = x.shape
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        return x, H, W

    def forward(self, feat_src, feat_enh):
        """
        feat_src, feat_enh: (B, C, H, W) from backbone
        Returns: change_tokens (B, C, H, W)
        """
        B, C, H, W = feat_src.shape
        ws = self.window_size

        # (B, C, H, W) -> (B, H, W, C)
        f_src = feat_src.permute(0, 2, 3, 1).contiguous()
        f_enh = feat_enh.permute(0, 2, 3, 1).contiguous()

        # Pad
        f_src_p, oH, oW = self._pad_to_window(f_src, ws)
        f_enh_p, _, _ = self._pad_to_window(f_enh, ws)
        pH, pW = f_src_p.shape[1], f_src_p.shape[2]

        for r in range(self.n_rounds):
            # 1. Window self-attention on both
            src_win = window_partition(f_src_p, ws)
            enh_win = window_partition(f_enh_p, ws)

            src_win = src_win + self.self_attn[r](self.self_norm[r](src_win))
            enh_win = enh_win + self.self_attn[r](self.self_norm[r](enh_win))

            f_src_p = window_unpartition(src_win, ws, pH, pW)
            f_enh_p = window_unpartition(enh_win, ws, pH, pW)

            # 2. Cross-temporal attention (flatten spatial for cross-attn)
            src_flat = f_src_p.view(B, pH * pW, C)
            enh_flat = f_enh_p.view(B, pH * pW, C)

            src_cross = self.cross_attn_src2enh[r](
                self.cross_norm[r](src_flat), enh_flat)
            enh_cross = self.cross_attn_enh2src[r](
                self.cross_norm[r](enh_flat), src_flat)

            src_flat = src_flat + src_cross
            enh_flat = enh_flat + enh_cross

            # 3. FFN
            src_flat = src_flat + self.ffn[r](self.ffn_norm[r](src_flat))
            enh_flat = enh_flat + self.ffn[r](self.ffn_norm[r](enh_flat))

            f_src_p = src_flat.view(B, pH, pW, C)
            f_enh_p = enh_flat.view(B, pH, pW, C)

        # Compute change tokens:
        # change = cross_attended_src - enh (what changed from src perspective)
        src_flat = f_src_p.view(B, pH * pW, C)
        enh_flat = f_enh_p.view(B, pH * pW, C)
        change = self.change_norm(src_flat - enh_flat)
        change = self.change_proj(change)
        change = change.view(B, pH, pW, C)

        # Remove padding
        change = change[:, :oH, :oW, :].permute(0, 3, 1, 2).contiguous()
        return change


class ChannelAttentionGate(nn.Module):
    """Channel attention gate for skip connections in MCEA."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        g = self.gate(x).unsqueeze(-1).unsqueeze(-1)
        return x * g


class MultiScaleChangeEnhancedAggregator(nn.Module):
    """
    MCEA: Bottom-up + Top-down pathway to aggregate change features across scales.
    """
    def __init__(self, dims=(96, 192, 384, 768), out_dim=256):
        super().__init__()
        self.n_levels = len(dims)

        # Lateral connections (1x1 conv to unify channel dim)
        self.lateral = nn.ModuleList([
            nn.Conv2d(d, out_dim, 1) for d in dims
        ])

        # Bottom-up pathway (fine -> coarse aggregation)
        self.bu_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_dim, out_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True)
            ) for _ in range(self.n_levels - 1)
        ])

        # Top-down pathway (coarse -> fine propagation)
        self.td_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_dim, out_dim, 3, padding=1),
                nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True)
            ) for _ in range(self.n_levels - 1)
        ])

        # Channel attention gates for skip connections
        self.gates = nn.ModuleList([
            ChannelAttentionGate(out_dim) for _ in range(self.n_levels)
        ])

        # Output refinement
        self.out_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_dim, out_dim, 3, padding=1),
                nn.BatchNorm2d(out_dim), nn.ReLU(inplace=True)
            ) for _ in range(self.n_levels)
        ])

    def forward(self, change_feats):
        """
        change_feats: list of (B, C_i, H_i, W_i) from DCAA at each scale
        Returns: list of (B, out_dim, H_i, W_i) enhanced features
        """
        # Lateral projection
        laterals = [self.lateral[i](change_feats[i]) for i in range(self.n_levels)]

        # Bottom-up: aggregate from fine to coarse
        bu = [laterals[0]]
        for i in range(self.n_levels - 1):
            bu_feat = self.bu_convs[i](bu[-1])
            # Align sizes
            if bu_feat.shape[2:] != laterals[i+1].shape[2:]:
                bu_feat = F.interpolate(bu_feat, size=laterals[i+1].shape[2:], mode='bilinear', align_corners=False)
            bu.append(laterals[i+1] + bu_feat)

        # Top-down: propagate from coarse to fine
        td = [None] * self.n_levels
        td[-1] = bu[-1]
        for i in range(self.n_levels - 2, -1, -1):
            up = F.interpolate(td[i+1], size=bu[i].shape[2:], mode='bilinear', align_corners=False)
            td[i] = bu[i] + self.td_convs[i](up)

        # Apply gates and output refinement
        outputs = []
        for i in range(self.n_levels):
            gated = self.gates[i](td[i])
            outputs.append(self.out_convs[i](gated))

        return outputs


class SlidingWindowDissimilarityCrossAttention(nn.Module):
    """
    SWDCA: Compute cross-attention in sliding windows for efficiency.
    Dissimilarity = 1 - attention_weights highlights changed regions.
    Applied at scales C2 and C3.
    """
    def __init__(self, dim, num_heads=4, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_k = nn.LayerNorm(dim)

        # Dissimilarity projection
        self.dissim_proj = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(self, feat_src, feat_enh):
        """
        feat_src, feat_enh: (B, C, H, W) -- already projected features
        Returns: dissimilarity_enhanced features (B, C, H, W)
        """
        B, C, H, W = feat_src.shape
        ws = self.window_size
        nh = self.num_heads
        hd = C // nh

        # Pad to window size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            feat_src = F.pad(feat_src, (0, pad_w, 0, pad_h))
            feat_enh = F.pad(feat_enh, (0, pad_w, 0, pad_h))
        pH, pW = feat_src.shape[2], feat_src.shape[3]

        # (B, C, H, W) -> (B, H, W, C) -> windows
        src_hw = feat_src.permute(0, 2, 3, 1).contiguous()
        enh_hw = feat_enh.permute(0, 2, 3, 1).contiguous()

        # Partition into windows
        src_win = window_partition(src_hw, ws)  # (B*nW, ws*ws, C)
        enh_win = window_partition(enh_hw, ws)

        BnW, N, _ = src_win.shape

        # Q from enh, K/V from src (detect what changed in enh vs src)
        q = self.q_proj(self.norm_q(enh_win)).reshape(BnW, N, nh, hd).permute(0, 2, 1, 3)
        k = self.k_proj(self.norm_k(src_win)).reshape(BnW, N, nh, hd).permute(0, 2, 1, 3)
        v = self.v_proj(src_win).reshape(BnW, N, nh, hd).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = attn.softmax(dim=-1)

        # Standard cross-attention output
        cross_out = (attn_weights @ v).transpose(1, 2).reshape(BnW, N, C)

        # Dissimilarity: 1 - attn_weights highlights non-matching (changed) regions
        dissim_weights = 1.0 - attn_weights
        dissim_out = (dissim_weights @ v).transpose(1, 2).reshape(BnW, N, C)

        # Combine: cross_out captures correspondence, dissim captures change
        combined = cross_out + self.dissim_proj(dissim_out)
        combined = self.out_proj(combined)

        # Unpartition
        combined = window_unpartition(combined, ws, pH, pW)
        combined = combined[:, :H, :W, :].permute(0, 3, 1, 2).contiguous()
        return combined


class FaceAttentionMask(nn.Module):
    """Generate soft face attention mask from features (learned)."""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.conv(x)


class FCOSHead(nn.Module):
    """
    FCOS-style anchor-free detection head.
    Per-pixel: classification (5 cats), bbox LTRB, centerness, severity.
    """
    def __init__(self, in_dim=256, num_classes=NUM_CATS, n_convs=4):
        super().__init__()
        # Classification branch
        cls_layers = []
        for i in range(n_convs):
            cls_layers.append(nn.Conv2d(in_dim, in_dim, 3, padding=1))
            cls_layers.append(nn.GroupNorm(32, in_dim))
            cls_layers.append(nn.ReLU(inplace=True))
        self.cls_tower = nn.Sequential(*cls_layers)
        self.cls_logits = nn.Conv2d(in_dim, num_classes, 3, padding=1)

        # Regression branch
        reg_layers = []
        for i in range(n_convs):
            reg_layers.append(nn.Conv2d(in_dim, in_dim, 3, padding=1))
            reg_layers.append(nn.GroupNorm(32, in_dim))
            reg_layers.append(nn.ReLU(inplace=True))
        self.reg_tower = nn.Sequential(*reg_layers)
        self.bbox_pred = nn.Conv2d(in_dim, 4, 3, padding=1)  # LTRB
        self.centerness = nn.Conv2d(in_dim, 1, 3, padding=1)
        self.severity = nn.Conv2d(in_dim, 1, 3, padding=1)

        # Scales per FPN level
        self.scales = nn.Parameter(torch.ones(4))

        # Face attention masks (one per level)
        self.face_attn = nn.ModuleList([FaceAttentionMask(in_dim) for _ in range(4)])

        # Init bias for focal loss
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, features, return_raw=False):
        """
        features: list of 4 tensors (B, 256, Hi, Wi)
        Returns per-level predictions.
        """
        all_cls, all_bbox, all_center, all_sev, all_face_mask = [], [], [], [], []

        for lvl, feat in enumerate(features):
            # Apply face attention mask
            face_mask = self.face_attn[lvl](feat)
            feat_masked = feat * (0.5 + 0.5 * face_mask)  # soft gating

            cls_feat = self.cls_tower(feat_masked)
            reg_feat = self.reg_tower(feat_masked)

            cls_out = self.cls_logits(cls_feat)           # (B, num_cls, H, W)
            bbox_out = F.relu(self.bbox_pred(reg_feat))    # (B, 4, H, W) LTRB >= 0
            bbox_out = bbox_out * self.scales[lvl]
            center_out = self.centerness(reg_feat)         # (B, 1, H, W)
            sev_out = self.severity(reg_feat)              # (B, 1, H, W)

            all_cls.append(cls_out)
            all_bbox.append(bbox_out)
            all_center.append(center_out)
            all_sev.append(sev_out)
            all_face_mask.append(face_mask)

        if return_raw:
            return all_cls, all_bbox, all_center, all_sev, all_face_mask
        return all_cls, all_bbox, all_center, all_sev


class MCATModel(nn.Module):
    """
    Full MCAT model for face enhancement anomaly detection.
    Shared ConvNeXt-Tiny backbone + DCAA + MCEA + SWDCA + FCOS head.
    """
    def __init__(self, pretrained=True):
        super().__init__()

        # Shared backbone: ConvNeXt-Tiny with 4-scale feature extraction
        self.backbone = timm.create_model('convnext_tiny', pretrained=pretrained, features_only=True)
        # Channels: [96, 192, 384, 768] at strides [4, 8, 16, 32]
        dims = [96, 192, 384, 768]

        # DCAA at each scale
        self.dcaa = nn.ModuleList([
            DynamicChangeAwareAttention(
                dim=dims[i],
                num_heads=max(2, dims[i] // 64),
                window_size=7,
                n_rounds=2
            ) for i in range(4)
        ])

        # SWDCA at scales C2 (192ch) and C3 (384ch)
        self.swdca_c2 = SlidingWindowDissimilarityCrossAttention(192, num_heads=4, window_size=8)
        self.swdca_c3 = SlidingWindowDissimilarityCrossAttention(384, num_heads=4, window_size=8)

        # Projection to merge DCAA and SWDCA features
        self.merge_c2 = nn.Sequential(
            nn.Conv2d(192 * 2, 192, 1), nn.BatchNorm2d(192), nn.ReLU(inplace=True))
        self.merge_c3 = nn.Sequential(
            nn.Conv2d(384 * 2, 384, 1), nn.BatchNorm2d(384), nn.ReLU(inplace=True))

        # MCEA
        self.mcea = MultiScaleChangeEnhancedAggregator(dims=dims, out_dim=256)

        # Change map supervision head (binary: changed / not changed)
        self.change_head = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )

        # FCOS detection head
        self.det_head = FCOSHead(in_dim=256, num_classes=NUM_CATS)

    def extract_features(self, img):
        """Extract multi-scale features from backbone."""
        feats = self.backbone(img)  # list of 4 feature maps
        return feats

    def forward(self, src_img, enh_img):
        """
        src_img, enh_img: (B, 3, H, W) normalized
        Returns: detection predictions at 4 FPN levels
        """
        # Extract features with shared backbone
        src_feats = self.extract_features(src_img)  # [C1, C2, C3, C4]
        enh_feats = self.extract_features(enh_img)

        # DCAA at each scale -> change tokens
        change_feats = []
        for i in range(4):
            cf = self.dcaa[i](src_feats[i], enh_feats[i])
            change_feats.append(cf)

        # SWDCA at C2 and C3 (merge with DCAA change features)
        swdca_c2 = self.swdca_c2(src_feats[1], enh_feats[1])
        swdca_c3 = self.swdca_c3(src_feats[2], enh_feats[2])

        # Merge DCAA + SWDCA features at C2, C3
        change_feats[1] = self.merge_c2(torch.cat([change_feats[1], swdca_c2], dim=1))
        change_feats[2] = self.merge_c3(torch.cat([change_feats[2], swdca_c3], dim=1))

        # MCEA: multi-scale aggregation
        fpn_feats = self.mcea(change_feats)  # list of 4 x (B, 256, Hi, Wi)

        # Change map from finest level (for auxiliary supervision)
        change_map = self.change_head(fpn_feats[0])  # (B, 1, H/4, W/4)

        # Detection head
        cls_preds, bbox_preds, center_preds, sev_preds = self.det_head(fpn_feats)

        return cls_preds, bbox_preds, center_preds, sev_preds, change_map


# ==============================================================================
#  DATASET
# ==============================================================================

class MCATDataset(Dataset):
    """Dataset for MCAT training. Returns src/enh image pairs with annotations."""
    def __init__(self, csv_path, src_dir, enh_dir, face_det, img_size=512,
                 is_train=True, neg_ratio=0.4):
        self.img_size = img_size
        self.is_train = is_train
        self.src_dir = src_dir
        self.enh_dir = enh_dir
        self.face_det = face_det

        labels = load_csv(csv_path)
        pos = [(oid, anns) for oid, anns in labels.items() if anns]
        neg = [(oid, []) for oid, anns in labels.items() if not anns]

        random.seed(42)
        random.shuffle(neg)
        max_neg = int(len(pos) * neg_ratio / (1 - neg_ratio + 1e-6))
        neg = neg[:max_neg]

        self.samples = pos + neg
        random.shuffle(self.samples)

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        print(f"[MCATDataset] {len(pos)} pos + {len(neg)} neg = {len(self.samples)} total")

    def __len__(self):
        return len(self.samples)

    def _load_and_resize(self, path):
        img = cv2.imread(path)
        if img is None:
            return np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.resize(img, (self.img_size, self.img_size))
        return img

    def _normalize(self, img_bgr):
        """BGR uint8 -> RGB float32 normalized tensor."""
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.from_numpy(img.transpose(2, 0, 1)).float()

    def _augment(self, src, enh):
        """Simple augmentations applied identically to both."""
        if random.random() < 0.5:
            src = cv2.flip(src, 1)
            enh = cv2.flip(enh, 1)
            return src, enh, True  # flipped
        return src, enh, False

    def __getitem__(self, idx):
        oid, anns = self.samples[idx]
        sp = find_img(self.src_dir, oid, ("_src.png",))
        ep = find_img(self.enh_dir, oid, ("_enh.png", "_src.png"))

        if not sp or not ep:
            # Fallback: return blank
            blank = torch.zeros(3, self.img_size, self.img_size)
            return blank, blank, self._empty_target()

        src = self._load_and_resize(sp)
        enh = self._load_and_resize(ep)

        flipped = False
        if self.is_train:
            src, enh, flipped = self._augment(src, enh)

        src_t = self._normalize(src)
        enh_t = self._normalize(enh)

        # Build target
        target = self._build_target(anns, flipped)
        return src_t, enh_t, target

    def _empty_target(self):
        return {
            "boxes": torch.zeros(0, 4, dtype=torch.float32),   # xywh normalized
            "labels": torch.zeros(0, dtype=torch.long),
            "severities": torch.zeros(0, dtype=torch.float32),
            "has_anomaly": torch.tensor(0, dtype=torch.float32),
        }

    def _build_target(self, anns, flipped):
        anns = deduplicate_annotations(anns)
        if not anns:
            return self._empty_target()

        boxes, labels, sevs = [], [], []
        S = self.img_size
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            sev = max(-5., min(0., float(lbl.get("严重程度打分", "-2") or "-2")))
            reg = lbl.get("region")
            if reg:
                bxywh = region_to_xywh(reg)
                # The original image coords -- we need to get the aspect-ratio adjusted
                # For simplicity, normalize to [0,1] first
                # We don't know original W,H here so we approximate based on
                # standard face image sizes. The images are resized to img_size anyway.
                # We'll load original size to compute proper normalization.
            else:
                # Default to face region heuristic
                bxywh = [S*0.15, S*0.05, S*0.70, S*0.70]

            if reg:
                # Normalize bbox: region coords are in original pixel space
                # Since we resize to img_size x img_size, we need to scale
                # We don't have original dims here -- load them
                x, y, w, h = bxywh
                # These are already pixel coords in original image
                # We need original W, H to normalize. We'll approximate:
                # the dataset images are typically around 512x512 or similar
                # We handle this by reading at dataset init time... but for
                # efficiency, we just use a heuristic: most face images in this
                # dataset are square, so just normalize by the max dim.
                # More robustly: we know resize was to img_size, so ratio = img_size / orig
                # But we don't know orig. We'll normalize assuming face images are ~512px.
                # Actually, the labels are in enhanced image pixel coords, so we need orig dims.
                # We'll just clamp and hope the training loss handles noise.
                pass

            # Normalize to [0, 1] relative to some assumed size
            # Better approach: we store original dims
            # For now, assume bbox coords are relative to a ~512x512 image
            # (most face images in this dataset)
            x_n = bxywh[0] / 512.0
            y_n = bxywh[1] / 512.0
            w_n = bxywh[2] / 512.0
            h_n = bxywh[3] / 512.0

            # Clamp
            x_n = max(0., min(1.0, x_n))
            y_n = max(0., min(1.0, y_n))
            w_n = max(0.001, min(1.0 - x_n, w_n))
            h_n = max(0.001, min(1.0 - y_n, h_n))

            if flipped:
                x_n = 1.0 - x_n - w_n

            boxes.append([x_n, y_n, w_n, h_n])
            labels.append(cat_id)
            sevs.append(sev)

        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "severities": torch.tensor(sevs, dtype=torch.float32),
            "has_anomaly": torch.tensor(1, dtype=torch.float32),
        }


class MCATDatasetV2(MCATDataset):
    """Improved dataset that reads original image dimensions for proper bbox normalization."""

    def __getitem__(self, idx):
        oid, anns = self.samples[idx]
        sp = find_img(self.src_dir, oid, ("_src.png",))
        ep = find_img(self.enh_dir, oid, ("_enh.png", "_src.png"))

        if not sp or not ep:
            blank = torch.zeros(3, self.img_size, self.img_size)
            return blank, blank, self._empty_target()

        src_orig = cv2.imread(sp)
        enh_orig = cv2.imread(ep)
        if src_orig is None or enh_orig is None:
            blank = torch.zeros(3, self.img_size, self.img_size)
            return blank, blank, self._empty_target()

        enh_orig = align(src_orig, enh_orig)
        orig_H, orig_W = enh_orig.shape[:2]

        src = cv2.resize(src_orig, (self.img_size, self.img_size))
        enh = cv2.resize(enh_orig, (self.img_size, self.img_size))

        flipped = False
        if self.is_train:
            src, enh, flipped = self._augment(src, enh)

        src_t = self._normalize(src)
        enh_t = self._normalize(enh)

        target = self._build_target_v2(anns, flipped, orig_W, orig_H)
        return src_t, enh_t, target

    def _build_target_v2(self, anns, flipped, orig_W, orig_H):
        anns = deduplicate_annotations(anns)
        if not anns:
            return self._empty_target()

        boxes, labels, sevs = [], [], []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            sev = max(-5., min(0., float(lbl.get("严重程度打分", "-2") or "-2")))
            reg = lbl.get("region")
            if reg:
                bxywh = region_to_xywh(reg)
                x_n = bxywh[0] / orig_W
                y_n = bxywh[1] / orig_H
                w_n = bxywh[2] / orig_W
                h_n = bxywh[3] / orig_H
            else:
                x_n, y_n, w_n, h_n = 0.15, 0.05, 0.70, 0.70

            x_n = max(0., min(1.0, x_n))
            y_n = max(0., min(1.0, y_n))
            w_n = max(0.001, min(1.0 - x_n, w_n))
            h_n = max(0.001, min(1.0 - y_n, h_n))

            if flipped:
                x_n = 1.0 - x_n - w_n

            boxes.append([x_n, y_n, w_n, h_n])
            labels.append(cat_id)
            sevs.append(sev)

        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "severities": torch.tensor(sevs, dtype=torch.float32),
            "has_anomaly": torch.tensor(1, dtype=torch.float32),
        }


def collate_fn(batch):
    """Custom collate: stack images, keep targets as list."""
    srcs, enhs, targets = zip(*batch)
    return torch.stack(srcs), torch.stack(enhs), list(targets)


# ==============================================================================
#  LOSS FUNCTIONS
# ==============================================================================

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """Focal loss for classification."""
    pred_sig = pred.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
    p_t = pred_sig * target + (1 - pred_sig) * (1 - target)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        loss = alpha_t * loss
    return loss.mean()


def giou_loss(pred_ltrb, target_ltrb):
    """Generalized IoU loss for bounding box regression.
    pred_ltrb, target_ltrb: (N, 4) as left, top, right, bottom distances.
    """
    if pred_ltrb.numel() == 0:
        return torch.tensor(0.0, device=pred_ltrb.device)

    # Convert LTRB to xyxy (relative to point)
    pred_x1 = -pred_ltrb[:, 0]
    pred_y1 = -pred_ltrb[:, 1]
    pred_x2 = pred_ltrb[:, 2]
    pred_y2 = pred_ltrb[:, 3]

    tgt_x1 = -target_ltrb[:, 0]
    tgt_y1 = -target_ltrb[:, 1]
    tgt_x2 = target_ltrb[:, 2]
    tgt_y2 = target_ltrb[:, 3]

    inter_x1 = torch.max(pred_x1, tgt_x1)
    inter_y1 = torch.max(pred_y1, tgt_y1)
    inter_x2 = torch.min(pred_x2, tgt_x2)
    inter_y2 = torch.min(pred_y2, tgt_y2)

    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_pred = (pred_x2 - pred_x1).clamp(min=0) * (pred_y2 - pred_y1).clamp(min=0)
    area_tgt = (tgt_x2 - tgt_x1).clamp(min=0) * (tgt_y2 - tgt_y1).clamp(min=0)
    union = area_pred + area_tgt - inter + 1e-7

    iou_val = inter / union

    enclose_x1 = torch.min(pred_x1, tgt_x1)
    enclose_y1 = torch.min(pred_y1, tgt_y1)
    enclose_x2 = torch.max(pred_x2, tgt_x2)
    enclose_y2 = torch.max(pred_y2, tgt_y2)
    enclose_area = (enclose_x2 - enclose_x1).clamp(min=0) * (enclose_y2 - enclose_y1).clamp(min=0) + 1e-7

    giou = iou_val - (enclose_area - union) / enclose_area
    return (1 - giou).mean()


def compute_targets_for_level(targets, feat_h, feat_w, stride, img_size,
                              size_range=(0, float('inf'))):
    """
    Compute per-pixel targets for one FPN level.
    Returns: cls_target (B, num_cls, H, W), bbox_target (B, 4, H, W),
             center_target (B, 1, H, W), sev_target (B, 1, H, W),
             pos_mask (B, H, W)
    """
    B = len(targets)
    device = targets[0]["has_anomaly"].device if targets else "cpu"

    cls_target = torch.zeros(B, NUM_CATS, feat_h, feat_w, device=device)
    bbox_target = torch.zeros(B, 4, feat_h, feat_w, device=device)
    center_target = torch.zeros(B, 1, feat_h, feat_w, device=device)
    sev_target = torch.zeros(B, 1, feat_h, feat_w, device=device)
    pos_mask = torch.zeros(B, feat_h, feat_w, dtype=torch.bool, device=device)

    for b in range(B):
        t = targets[b]
        if t["boxes"].shape[0] == 0:
            continue

        boxes = t["boxes"].to(device)    # (N, 4) xywh normalized
        labels = t["labels"].to(device)  # (N,)
        sevs = t["severities"].to(device)  # (N,)

        for n in range(boxes.shape[0]):
            bx, by, bw, bh = boxes[n]
            cat = labels[n].item()
            sev = sevs[n].item()

            # Convert to pixel coords at this FPN level
            cx_pixel = (bx + bw / 2) * img_size
            cy_pixel = (by + bh / 2) * img_size
            w_pixel = bw * img_size
            h_pixel = bh * img_size

            # Size filter for this level
            max_side = max(w_pixel, h_pixel)
            if max_side < size_range[0] or max_side > size_range[1]:
                continue

            # Map center to feature grid
            fi = int(cy_pixel / stride)
            fj = int(cx_pixel / stride)
            fi = max(0, min(feat_h - 1, fi))
            fj = max(0, min(feat_w - 1, fj))

            # Also mark neighbors (3x3 around center)
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    ni, nj = fi + di, fj + dj
                    if 0 <= ni < feat_h and 0 <= nj < feat_w:
                        # Point coordinates
                        px = (nj + 0.5) * stride
                        py = (ni + 0.5) * stride

                        # LTRB distances
                        x1 = bx * img_size
                        y1 = by * img_size
                        x2 = (bx + bw) * img_size
                        y2 = (by + bh) * img_size

                        l = px - x1
                        t_dist = py - y1
                        r = x2 - px
                        b_dist = y2 - py

                        if l > 0 and t_dist > 0 and r > 0 and b_dist > 0:
                            pos_mask[b, ni, nj] = True
                            cls_target[b, cat, ni, nj] = 1.0
                            bbox_target[b, :, ni, nj] = torch.tensor(
                                [l, t_dist, r, b_dist], device=device) / stride
                            # Centerness
                            center = math.sqrt(
                                (min(l, r) / (max(l, r) + 1e-6)) *
                                (min(t_dist, b_dist) / (max(t_dist, b_dist) + 1e-6))
                            )
                            center_target[b, 0, ni, nj] = center
                            sev_target[b, 0, ni, nj] = (sev + 5.0) / 5.0  # normalize to [0, 1]

    return cls_target, bbox_target, center_target, sev_target, pos_mask


def mcat_loss(cls_preds, bbox_preds, center_preds, sev_preds, change_map,
              targets, img_size=512):
    """
    Compute total MCAT loss across all FPN levels.
    """
    strides = [4, 8, 16, 32]
    # Size ranges for each level (in pixels)
    size_ranges = [(0, 64), (48, 128), (96, 256), (192, float('inf'))]

    total_cls_loss = 0.0
    total_bbox_loss = 0.0
    total_center_loss = 0.0
    total_sev_loss = 0.0
    n_pos_total = 0

    for lvl in range(4):
        B, _, fh, fw = cls_preds[lvl].shape
        stride = strides[lvl]

        cls_t, bbox_t, center_t, sev_t, pos_mask = compute_targets_for_level(
            targets, fh, fw, stride, img_size, size_ranges[lvl])

        # Classification: focal loss
        cls_loss = focal_loss(cls_preds[lvl], cls_t)
        total_cls_loss += cls_loss

        n_pos = pos_mask.sum().item()
        if n_pos > 0:
            n_pos_total += n_pos
            # Bbox: GIoU loss on positive locations only
            pos_idx = pos_mask.unsqueeze(1).expand_as(bbox_preds[lvl])
            pred_bbox_pos = bbox_preds[lvl][pos_idx].view(-1, 4)
            tgt_bbox_pos = bbox_t[pos_idx].view(-1, 4)
            total_bbox_loss += giou_loss(pred_bbox_pos, tgt_bbox_pos)

            # Centerness: BCE on positive locations
            pos_idx_1 = pos_mask.unsqueeze(1)
            pred_c = center_preds[lvl][pos_idx_1].view(-1)
            tgt_c = center_t[pos_idx_1].view(-1)
            total_center_loss += F.binary_cross_entropy_with_logits(pred_c, tgt_c)

            # Severity: smooth L1 on positive locations
            pred_s = sev_preds[lvl][pos_idx_1].view(-1)
            tgt_s = sev_t[pos_idx_1].view(-1)
            total_sev_loss += F.smooth_l1_loss(pred_s.sigmoid(), tgt_s)

    # Change map loss: binary supervision from whether anomaly exists
    # Build change target from targets' has_anomaly
    B = change_map.shape[0]
    change_target = torch.zeros_like(change_map)
    for b in range(B):
        if targets[b]["has_anomaly"].item() > 0.5 and targets[b]["boxes"].shape[0] > 0:
            # Mark changed regions based on bbox locations
            boxes = targets[b]["boxes"]
            _, _, ch, cw = change_map.shape
            for n in range(boxes.shape[0]):
                bx, by, bw, bh = boxes[n]
                x1 = int(bx * cw)
                y1 = int(by * ch)
                x2 = int((bx + bw) * cw)
                y2 = int((by + bh) * ch)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(cw, x2), min(ch, y2)
                change_target[b, 0, y1:y2, x1:x2] = 1.0

    change_loss = F.binary_cross_entropy_with_logits(change_map, change_target)

    # Total weighted loss
    n_levels = 4.0
    loss = (LOSS_W_CLS * total_cls_loss / n_levels +
            LOSS_W_BBOX * total_bbox_loss / max(1.0, n_levels) +
            LOSS_W_CENTER * total_center_loss / max(1.0, n_levels) +
            LOSS_W_CHANGE * change_loss +
            LOSS_W_SEV * total_sev_loss / max(1.0, n_levels))

    return loss, {
        "cls": total_cls_loss.item() if isinstance(total_cls_loss, torch.Tensor) else total_cls_loss,
        "bbox": total_bbox_loss.item() if isinstance(total_bbox_loss, torch.Tensor) else total_bbox_loss,
        "center": total_center_loss.item() if isinstance(total_center_loss, torch.Tensor) else total_center_loss,
        "change": change_loss.item(),
        "sev": total_sev_loss.item() if isinstance(total_sev_loss, torch.Tensor) else total_sev_loss,
        "n_pos": n_pos_total,
    }


# ==============================================================================
#  MCAT TRAINING
# ==============================================================================

def train_mcat(model, train_loader, val_loader, device, ckpt_path):
    """Two-phase training of MCAT model."""
    model = model.to(device)
    scaler = GradScaler()

    # ── Phase 1: Freeze backbone, train everything else ──
    print(f"\n{'='*65}")
    print(f"  MCAT Phase 1: Backbone frozen, lr={MCAT_PHASE1_LR}, {MCAT_PHASE1_EP} epochs")
    print(f"{'='*65}")

    for param in model.backbone.parameters():
        param.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=MCAT_PHASE1_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MCAT_PHASE1_EP * len(train_loader))

    best_val_loss = float('inf')

    for epoch in range(1, MCAT_PHASE1_EP + 1):
        model.train()
        ep_loss = 0.0
        ep_items = defaultdict(float)
        pbar = tqdm(train_loader, desc=f"P1 Ep{epoch}/{MCAT_PHASE1_EP}")

        for src, enh, targets in pbar:
            src = src.to(device)
            enh = enh.to(device)
            for t in targets:
                for k, v in t.items():
                    if isinstance(v, torch.Tensor):
                        t[k] = v.to(device)

            optimizer.zero_grad()
            with autocast():
                cls_p, bbox_p, center_p, sev_p, change_m = model(src, enh)
                loss, items = mcat_loss(cls_p, bbox_p, center_p, sev_p, change_m,
                                        targets, MCAT_INPUT_SIZE)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += loss.item()
            for k, v in items.items():
                ep_items[k] += v
            pbar.set_postfix(loss=f"{loss.item():.4f}", n_pos=items["n_pos"])

        avg_loss = ep_loss / max(1, len(train_loader))
        print(f"  [P1 Ep{epoch}] avg_loss={avg_loss:.4f} "
              f"cls={ep_items['cls']/max(1,len(train_loader)):.4f} "
              f"bbox={ep_items['bbox']/max(1,len(train_loader)):.4f}")

        # Validation
        if val_loader and epoch % 5 == 0:
            val_loss = _validate_mcat(model, val_loader, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
                print(f"  >> Saved best model (val_loss={val_loss:.4f})")

    # ── Phase 2: Unfreeze backbone stages 3-4, lower lr ──
    print(f"\n{'='*65}")
    print(f"  MCAT Phase 2: Unfreeze backbone stages 3-4, lr={MCAT_PHASE2_LR}, {MCAT_PHASE2_EP} epochs")
    print(f"{'='*65}")

    # Unfreeze stages 3 and 4 of ConvNeXt
    for name, param in model.backbone.named_parameters():
        if 'stages.2' in name or 'stages.3' in name:
            param.requires_grad = True

    # Different lr for backbone vs head
    backbone_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and not n.startswith('backbone')]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": MCAT_PHASE2_LR},
        {"params": head_params, "lr": MCAT_PHASE2_LR * 5},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MCAT_PHASE2_EP * len(train_loader))

    for epoch in range(1, MCAT_PHASE2_EP + 1):
        model.train()
        ep_loss = 0.0
        pbar = tqdm(train_loader, desc=f"P2 Ep{epoch}/{MCAT_PHASE2_EP}")

        for src, enh, targets in pbar:
            src = src.to(device)
            enh = enh.to(device)
            for t in targets:
                for k, v in t.items():
                    if isinstance(v, torch.Tensor):
                        t[k] = v.to(device)

            optimizer.zero_grad()
            with autocast():
                cls_p, bbox_p, center_p, sev_p, change_m = model(src, enh)
                loss, items = mcat_loss(cls_p, bbox_p, center_p, sev_p, change_m,
                                        targets, MCAT_INPUT_SIZE)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = ep_loss / max(1, len(train_loader))
        print(f"  [P2 Ep{epoch}] avg_loss={avg_loss:.4f}")

        if val_loader and epoch % 3 == 0:
            val_loss = _validate_mcat(model, val_loader, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), ckpt_path)
                print(f"  >> Saved best model (val_loss={val_loss:.4f})")

    # Final save
    if not os.path.exists(ckpt_path):
        torch.save(model.state_dict(), ckpt_path)
        print(f"  >> Saved final model")

    print(f"[MCAT] Training complete. Best val_loss={best_val_loss:.4f}")
    return model


@torch.no_grad()
def _validate_mcat(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    for src, enh, targets in val_loader:
        src = src.to(device)
        enh = enh.to(device)
        for t in targets:
            for k, v in t.items():
                if isinstance(v, torch.Tensor):
                    t[k] = v.to(device)
        with autocast():
            cls_p, bbox_p, center_p, sev_p, change_m = model(src, enh)
            loss, _ = mcat_loss(cls_p, bbox_p, center_p, sev_p, change_m,
                                targets, MCAT_INPUT_SIZE)
        total_loss += loss.item()
    avg = total_loss / max(1, len(val_loader))
    print(f"  [Val] loss={avg:.4f}")
    return avg


# ==============================================================================
#  MCAT INFERENCE (FCOS decode)
# ==============================================================================

class MCATDetector:
    """Inference wrapper for trained MCAT model."""
    def __init__(self, model, device, img_size=512, conf_thresh=MCAT_CONF_FLOOR):
        self.model = model.to(device).eval()
        self.device = device
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.strides = [4, 8, 16, 32]

    def _preprocess(self, bgr):
        img = cv2.resize(bgr, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)

    @torch.no_grad()
    def detect(self, src_bgr, enh_bgr):
        """
        Returns: boxes_norm (list of [x1n, y1n, x2n, y2n]),
                 scores (list), labels (list), severities (dict)
        """
        H_orig, W_orig = enh_bgr.shape[:2]
        enh_bgr = align(src_bgr, enh_bgr)

        src_t = self._preprocess(src_bgr)
        enh_t = self._preprocess(enh_bgr)

        with autocast():
            cls_preds, bbox_preds, center_preds, sev_preds, _ = self.model(src_t, enh_t)

        all_boxes, all_scores, all_labels, all_sevs = [], [], [], []

        for lvl in range(4):
            stride = self.strides[lvl]
            cls_p = cls_preds[lvl][0].sigmoid()     # (num_cls, fh, fw)
            bbox_p = bbox_preds[lvl][0]              # (4, fh, fw)
            center_p = center_preds[lvl][0].sigmoid()  # (1, fh, fw)
            sev_p = sev_preds[lvl][0].sigmoid()      # (1, fh, fw)

            _, fh, fw = cls_p.shape

            # Get max class score per location
            max_cls, max_idx = cls_p.max(dim=0)  # (fh, fw)
            scores = max_cls * center_p[0]       # (fh, fw) composite score

            # Threshold
            mask = scores > self.conf_thresh
            if mask.sum() == 0:
                continue

            y_idx, x_idx = torch.where(mask)

            for yi, xi in zip(y_idx, x_idx):
                sc = scores[yi, xi].item()
                cat = max_idx[yi, xi].item()
                sev_val = sev_p[0, yi, xi].item() * 5.0 - 5.0  # back to [-5, 0]

                # LTRB to bbox
                l, t, r, b = bbox_p[:, yi, xi].cpu().numpy() * stride
                cx = (xi.item() + 0.5) * stride
                cy = (yi.item() + 0.5) * stride

                x1 = cx - l
                y1 = cy - t
                x2 = cx + r
                y2 = cy + b

                # Normalize to [0, 1]
                x1n = max(0, x1 / self.img_size)
                y1n = max(0, y1 / self.img_size)
                x2n = min(1, x2 / self.img_size)
                y2n = min(1, y2 / self.img_size)

                if x2n - x1n < 0.01 or y2n - y1n < 0.01:
                    continue

                all_boxes.append([x1n, y1n, x2n, y2n])
                all_scores.append(sc)
                all_labels.append(float(cat))
                all_sevs.append(sev_val)

        # NMS per class
        if all_boxes:
            all_boxes, all_scores, all_labels, all_sevs = self._nms(
                all_boxes, all_scores, all_labels, all_sevs)

        sev_dict = {}
        for box, sev_val in zip(all_boxes, all_sevs):
            sev_dict[(round(box[0], 3), round(box[1], 3))] = sev_val

        return all_boxes, all_scores, all_labels, sev_dict

    def _nms(self, boxes, scores, labels, sevs, iou_thresh=0.5):
        """Simple per-class NMS."""
        if not boxes:
            return [], [], [], []

        boxes_t = torch.tensor(boxes)
        scores_t = torch.tensor(scores)
        labels_t = torch.tensor(labels)
        sevs_t = torch.tensor(sevs)

        keep_boxes, keep_scores, keep_labels, keep_sevs = [], [], [], []

        for cls_id in range(NUM_CATS):
            mask = labels_t == cls_id
            if mask.sum() == 0:
                continue
            cls_boxes = boxes_t[mask]
            cls_scores = scores_t[mask]
            cls_sevs = sevs_t[mask]

            # Convert to xyxy for NMS
            from torchvision.ops import nms
            keep_idx = nms(cls_boxes, cls_scores, iou_thresh)

            for idx in keep_idx:
                keep_boxes.append(cls_boxes[idx].tolist())
                keep_scores.append(cls_scores[idx].item())
                keep_labels.append(float(cls_id))
                keep_sevs.append(cls_sevs[idx].item())

        # Sort by score
        if keep_scores:
            order = sorted(range(len(keep_scores)), key=lambda i: keep_scores[i], reverse=True)
            keep_boxes = [keep_boxes[i] for i in order]
            keep_scores = [keep_scores[i] for i in order]
            keep_labels = [keep_labels[i] for i in order]
            keep_sevs = [keep_sevs[i] for i in order]

        return keep_boxes[:MAX_BBOXES], keep_scores[:MAX_BBOXES], keep_labels[:MAX_BBOXES], keep_sevs[:MAX_BBOXES]


# ==============================================================================
#  YOLO (Enhanced-only images, simpler than exp004)
# ==============================================================================

def build_yolo_dataset(csv_path, src_dir, enh_dir, out_dir, face_det,
                       split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """Build YOLO dataset using enhanced-only images (not side-by-side)."""
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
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
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not enh_path:
            skipped += 1; continue

        enh = load_bgr(enh_path)
        if enh is None:
            skipped += 1; continue
        H, W = enh.shape[:2]

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), enh, [cv2.IMWRITE_JPEG_QUALITY, 95])

        anns = deduplicate_annotations(anns)
        yolo_lines = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题","结构失真"))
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

        with open(str(lbl_dir/f"{oid}.txt"),"w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[YOLO {split}] Done | skipped={skipped}")


def write_yolo_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()), "train": "train/images", "val": "val/images",
           "nc": NUM_CATS, "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir)/"data.yaml")
    with open(p,"w") as f: yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_yolo(yaml_path, ckpt_path):
    """Train YOLOv8m on enhanced-only images."""
    from ultralytics import YOLO
    print(f"\n[YOLO] Training YOLOv8m @ {YOLO_IMGSZ}px for {YOLO_EPOCHS} epochs ...")
    model = YOLO("yolov8m.pt")
    model.train(
        data=yaml_path,
        epochs=YOLO_EPOCHS,
        imgsz=YOLO_IMGSZ,
        batch=YOLO_BATCH,
        lr0=5e-4, lrf=0.01, cos_lr=True,
        warmup_epochs=5, weight_decay=5e-4,
        hsv_h=0.02, hsv_s=0.8, hsv_v=0.5,
        degrees=10.0, translate=0.15, scale=0.5,
        fliplr=0.5, mosaic=0.8, mixup=0.1, erasing=0.3,
        device=0, workers=4,
        project=WORK_DIR, name="yolo_run", exist_ok=True,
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
        print(f"[YOLO] Loaded")

    def detect(self, enh_bgr, conf=YOLO_CONF_FLOOR):
        """Detect on enhanced-only image."""
        H, W = enh_bgr.shape[:2]
        res = self.model(enh_bgr, conf=conf, verbose=False)[0]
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


# ==============================================================================
#  WBF FUSION
# ==============================================================================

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
        results.append(dict(
            bbox_xywh=clamp_xywh([x1, y1, x2-x1, y2-y1], W, H),
            score=float(score), category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ==============================================================================
#  MASTER PIPELINE
# ==============================================================================

class MasterPipeline:
    def __init__(self, mcat_det, yolo_det, face_det, diff_an, sev_est):
        self.mcat = mcat_det
        self.yolo = yolo_det
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est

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

        # MCAT detections
        try:
            m_bxs, m_scs, m_lbs, m_sevs = self.mcat.detect(src, enh_r)
        except Exception:
            m_bxs, m_scs, m_lbs, m_sevs = [], [], [], {}

        # YOLO detections (on enhanced only)
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(enh_r)
        except Exception:
            y_bxs, y_scs, y_lbs = [], [], []

        # CV diff detections
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        has_anomaly = bool(m_bxs) or bool(y_bxs) or (cv_anom and cv_score > CV_DIFF_THRESH)
        if not has_anomaly:
            return empty

        # 3-way WBF fusion
        fused = wbf_fuse(
            [m_bxs, y_bxs, c_bxs],
            [m_scs, y_scs, c_scs],
            [m_lbs, y_lbs, c_lbs],
            W, H)

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            cat = self.diff_an.heuristic_cat(st)
            sev = self.sev_est.from_cv(st)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                          score=0.35, category_id=cat, _sev=sev)]

        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)
            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Check MCAT severity
            mcat_sev = m_sevs.get((round(bxywh[0]/W, 3), round(bxywh[1]/H, 3)))
            severity = d.get("_sev") or self.sev_est.fuse(cv_sev, mcat_sev)

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ==============================================================================
#  EVALUATION
# ==============================================================================

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV):
        return
    labels = load_csv(VAL_CSV)
    TP = FP = FN = 0
    for oid in tqdm(list(labels.keys())[:max_n], desc="Val"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep:
            continue
        gt = 1 if labels[oid] else 0
        pr = pipeline.process(sp, ep, oid)["anomaly_status"]
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP/(TP+FP+1e-9); r = TP/(TP+FN+1e-9); f1 = 2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ==============================================================================
#  MAIN
# ==============================================================================

def main():
    print("\n" + "="*65)
    print("  EXP011 -- Multi-scale Change-Aware Transformer (MCAT)")
    print("  Novelty: DCAA + MCEA + SWDCA adapted from ACM MM 2024")
    print("  3-way fusion: MCAT (0.55) + YOLOv8m (0.25) + CV diff (0.20)")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ── Phase 0: Severity estimator training ──
    print("\n[Phase 0] Training severity estimator...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 1: Train MCAT ──
    print("\n[Phase 1] Training MCAT model...")
    mcat_model = MCATModel(pretrained=True)
    print(f"[MCAT] Model params: {sum(p.numel() for p in mcat_model.parameters())/1e6:.1f}M")

    if os.path.exists(TRAIN_CSV):
        train_ds = MCATDatasetV2(
            TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, face_det,
            img_size=MCAT_INPUT_SIZE, is_train=True, neg_ratio=0.4)
        train_loader = DataLoader(
            train_ds, batch_size=MCAT_BATCH, shuffle=True,
            num_workers=MCAT_NUM_WORKERS, collate_fn=collate_fn,
            pin_memory=True, drop_last=True)

        val_loader = None
        if os.path.exists(VAL_CSV):
            val_ds = MCATDatasetV2(
                VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, face_det,
                img_size=MCAT_INPUT_SIZE, is_train=False, neg_ratio=1.0)
            val_loader = DataLoader(
                val_ds, batch_size=MCAT_BATCH, shuffle=False,
                num_workers=MCAT_NUM_WORKERS, collate_fn=collate_fn,
                pin_memory=True)

        mcat_model = train_mcat(mcat_model, train_loader, val_loader, DEVICE, MCAT_CKPT)

    # Load best checkpoint
    if os.path.exists(MCAT_CKPT):
        mcat_model.load_state_dict(torch.load(MCAT_CKPT, map_location=DEVICE))
        print("[MCAT] Loaded best checkpoint")

    mcat_det = MCATDetector(mcat_model, DEVICE, img_size=MCAT_INPUT_SIZE)

    # ── Phase 2: Train YOLO ──
    print("\n[Phase 2] Training YOLOv8m...")
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                           YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                               YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)

    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"
    yolo_det = YOLODetector(yolo_ckpt)

    # ── Phase 3: Inference ──
    print("\n[Phase 3] Running inference...")
    pipeline = MasterPipeline(mcat_det, yolo_det, face_det, diff_an, sev_est)

    # Quick validation
    evaluate(pipeline, max_n=80)

    # Test inference
    test_oids = get_test_oids(TEST_SRC_DIR)
    predictions, errors = [], 0

    for oid in tqdm(test_oids, desc="Test"):
        sp = find_img(TEST_SRC_DIR, oid, ("_src.png",))
        ep = find_img(TEST_ENH_DIR, oid, ("_enh.png","_src.png"))
        try:
            pred = pipeline.process(sp, ep, oid)
        except Exception:
            pred = dict(object_id=oid, anomaly_status=0, bboxes=[],
                        category_ids=[], scores=[], severities=[])
            errors += 1
        predictions.append(pred)

    # Save output (same format as exp004)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    n_anom = sum(1 for p in predictions if p["anomaly_status"] == 1)
    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP011 MCAT Change-Aware Transformer")
    print(f"  Anomaly: {n_anom}/{len(predictions)}  Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
