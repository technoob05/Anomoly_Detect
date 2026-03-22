#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║  EXP007 — Reference-Guided Patch Anomaly Detection via DINOv2               ║
║  NTIRE CVPR 2026  |  Kaggle H100                                            ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  NOVELTY (NeurIPS-grade):                                                   ║
║                                                                              ║
║  Use DINOv2-B (frozen) to extract dense patch-level features from both      ║
║  source and enhanced images. Compute patch-wise cosine distance to create   ║
║  an "anomaly map". Train a lightweight FCOS-style detection head on these   ║
║  anomaly maps.                                                               ║
║                                                                              ║
║  Architecture:                                                               ║
║    1. DINOv2-B backbone (frozen) → multi-scale patch features               ║
║    2. Cross-Reference Module: cosine dist + feature diff                     ║
║    3. FPN Neck: 4-scale feature pyramid                                      ║
║    4. FCOS Head: anchor-free detection (cls + bbox + centerness + severity)  ║
║                                                                              ║
║  Fusion: 4-way WBF [dinov2=0.50, yolo=0.25, vlm=0.15, cv=0.10]            ║
║                                                                              ║
║  Target: S_det (mAP@[.5:.95]) >> 0.019 baseline                            ║
╚═══════════════════════════════════════════════════════════════════════════════╝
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
_pip("scipy")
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# ══════════════════════════════════════════════════════════════════════════════
# PATHS & CONSTANTS (same as exp004)
# ══════════════════════════════════════════════════════════════════════════════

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
DINO_CKPT     = f"{WORK_DIR}/dinov2_detector.pt"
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

YOLO_EPOCHS    = 80
YOLO_IMGSZ     = 1024
YOLO_BATCH     = 8
YOLO_PATIENCE  = 25
NEG_SAMPLE_RATIO = 0.20

# DINOv2 detection settings
DINO_IMG_SIZE  = 518       # Must be divisible by 14 → 518/14 = 37
DINO_PATCH     = 14
DINO_GRID      = DINO_IMG_SIZE // DINO_PATCH   # 37
DINO_FEAT_DIM  = 768       # ViT-B
DINO_EXTRACT_LAYERS = [3, 6, 9, 11]  # Multi-scale
DINO_PHASE1_EP = 30
DINO_PHASE2_EP = 20
DINO_PHASE1_LR = 1e-3
DINO_PHASE2_LR = 1e-5
DINO_TRAIN_BATCH = 4
DINO_MAX_DETS  = 50        # Max detections per image during training

MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.10
YOLO_CONF_FLOOR = 0.10
CV_DIFF_THRESH  = 4.0
CV_SSIM_THRESH  = 0.92

# 4-way WBF weights: [dinov2, yolo, vlm, cv]
WBF_WEIGHTS    = [0.50, 0.25, 0.15, 0.10]
WBF_IOU_THRESH = 0.35
WBF_SKIP_BOX   = 0.05

CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5

# ══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES (same as exp004)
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


# ══════════════════════════════════════════════════════════════════════════════
# FACE DETECTOR (same as exp004)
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
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)
        x1,y1,x2,y2=map(float,faces[0].bbox); H,W=bgr.shape[:2]; bw,bh=x2-x1,y2-y1
        return [max(0,x1-bw*expand),max(0,y1-bh*expand),min(W,x2+bw*expand),min(H,y2+bh*expand)]

    def heuristic(self, H, W): return [W*0.15, H*0.05, W*0.85, H*0.75]


# ══════════════════════════════════════════════════════════════════════════════
# DIFF ANALYZER (same as exp004)
# ══════════════════════════════════════════════════════════════════════════════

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
            md=float(diff[labels_m==i].mean())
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


# ══════════════════════════════════════════════════════════════════════════════
# SEVERITY ESTIMATOR (same as exp004)
# ══════════════════════════════════════════════════════════════════════════════

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64,32), nn.ReLU(), nn.Linear(32,1))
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


# ══════════════════════════════════════════════════════════════════════════════
# *** NOVEL: DINOv2 PATCH ANOMALY DETECTOR ***
# ══════════════════════════════════════════════════════════════════════════════

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1)

def load_dinov2_backbone():
    """Load DINOv2-B with register tokens, frozen."""
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg', pretrained=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def extract_multiscale_features(backbone, x, layers=DINO_EXTRACT_LAYERS):
    """
    Extract patch features at multiple intermediate layers.
    x: (B, 3, 518, 518) normalized
    Returns: list of (B, C, H_grid, W_grid) tensors, one per layer.
    """
    B = x.shape[0]
    grid_h = grid_w = DINO_GRID  # 37

    # Register forward hooks for intermediate layers
    features = {}
    hooks = []

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            features[layer_idx] = output
        return hook_fn

    for li in layers:
        h = backbone.blocks[li].register_forward_hook(make_hook(li))
        hooks.append(h)

    # Forward pass
    with torch.no_grad():
        _ = backbone(x)

    # Remove hooks
    for h in hooks:
        h.remove()

    # Extract patch tokens (skip CLS + register tokens)
    # DINOv2 with registers: output is [CLS, reg1, reg2, ..., patch1, patch2, ...]
    # Number of register tokens = 4 for dinov2_vitb14_reg
    n_reg = 4
    n_prefix = 1 + n_reg  # CLS + registers

    multi_feats = []
    for li in layers:
        feat = features[li]  # (B, N, C) where N = 1 + n_reg + H*W
        patch_tokens = feat[:, n_prefix:, :]  # (B, H*W, C)
        # Reshape to spatial grid
        patch_tokens = patch_tokens.reshape(B, grid_h, grid_w, -1).permute(0,3,1,2)  # (B, C, H, W)
        multi_feats.append(patch_tokens)

    return multi_feats


class CrossReferenceModule(nn.Module):
    """
    Compute anomaly features by comparing src and enh patch features.
    For each scale: cosine_dist + feature_diff + enh features -> reduced channels.
    """
    def __init__(self, in_dim=DINO_FEAT_DIM, out_dim=256):
        super().__init__()
        # Input: [F_enh(C), F_diff(C), cosine_dist(1)] -> out_dim
        self.reduce = nn.Sequential(
            nn.Conv2d(in_dim * 2 + 1, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, f_src, f_enh):
        """
        f_src, f_enh: (B, C, H, W)
        Returns: (B, out_dim, H, W) anomaly features
        """
        # Cosine distance map
        f_src_norm = F.normalize(f_src, dim=1, eps=1e-6)
        f_enh_norm = F.normalize(f_enh, dim=1, eps=1e-6)
        cos_sim = (f_src_norm * f_enh_norm).sum(dim=1, keepdim=True)  # (B,1,H,W)
        cos_dist = 1.0 - cos_sim  # (B,1,H,W)

        # Feature difference
        f_diff = f_enh - f_src  # (B,C,H,W)

        # Concatenate: [F_enh, F_diff, cos_dist]
        cat = torch.cat([f_enh, f_diff, cos_dist], dim=1)  # (B, 2C+1, H, W)
        return self.reduce(cat)


class FPNNeck(nn.Module):
    """
    Feature Pyramid Network for 4 scales.
    Since DINOv2 gives same-resolution features at all layers,
    we create multi-scale by applying strided convolutions for downsampling
    and the FPN merges them top-down.
    """
    def __init__(self, in_dim=256, out_dim=256):
        super().__init__()
        # Scale adapters: create 4 different resolutions from the 4 same-size inputs
        # Scale 0 (finest): 2x upsample -> 74x74
        # Scale 1: keep at 37x37
        # Scale 2: stride 2 -> 19x19
        # Scale 3 (coarsest): stride 4 -> 10x10
        self.scale_adapters = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(in_dim, in_dim, 2, stride=2, bias=False),
                nn.BatchNorm2d(in_dim), nn.GELU()),
            nn.Identity(),
            nn.Sequential(
                nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(in_dim), nn.GELU()),
            nn.Sequential(
                nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(in_dim), nn.GELU(),
                nn.Conv2d(in_dim, in_dim, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(in_dim), nn.GELU()),
        ])

        # Lateral connections (1x1 convs)
        self.laterals = nn.ModuleList([
            nn.Conv2d(in_dim, out_dim, 1) for _ in range(4)
        ])

        # Top-down smooth convs
        self.smooth = nn.ModuleList([
            nn.Sequential(nn.Conv2d(out_dim, out_dim, 3, padding=1, bias=False),
                          nn.BatchNorm2d(out_dim), nn.GELU())
            for _ in range(4)
        ])

    def forward(self, features):
        """
        features: list of 4 tensors, each (B, in_dim, 37, 37) from cross-ref module
        Returns: list of 4 tensors at different scales
        """
        # Create multi-scale features
        scaled = [adapter(f) for adapter, f in zip(self.scale_adapters, features)]

        # Lateral connections
        laterals = [lat(s) for lat, s in zip(self.laterals, scaled)]

        # Top-down pathway (coarse to fine)
        for i in range(2, -1, -1):  # 2,1,0
            h, w = laterals[i].shape[2:]
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i+1], size=(h, w), mode='bilinear', align_corners=False)

        # Smooth
        outputs = [smooth(lat) for smooth, lat in zip(self.smooth, laterals)]
        return outputs


class FCOSHead(nn.Module):
    """
    FCOS-style anchor-free detection head.
    Per-pixel predictions: classification, bbox (ltrb), centerness, severity.
    """
    def __init__(self, in_dim=256, num_classes=NUM_CATS, num_convs=4):
        super().__init__()

        # Shared classification tower
        cls_tower = []
        for i in range(num_convs):
            cls_tower.append(nn.Conv2d(in_dim, in_dim, 3, padding=1, bias=False))
            cls_tower.append(nn.GroupNorm(32, in_dim))
            cls_tower.append(nn.GELU())
        self.cls_tower = nn.Sequential(*cls_tower)

        # Shared regression tower
        reg_tower = []
        for i in range(num_convs):
            reg_tower.append(nn.Conv2d(in_dim, in_dim, 3, padding=1, bias=False))
            reg_tower.append(nn.GroupNorm(32, in_dim))
            reg_tower.append(nn.GELU())
        self.reg_tower = nn.Sequential(*reg_tower)

        # Output heads
        self.cls_logits = nn.Conv2d(in_dim, num_classes, 3, padding=1)
        self.bbox_pred = nn.Conv2d(in_dim, 4, 3, padding=1)  # ltrb
        self.centerness = nn.Conv2d(in_dim, 1, 3, padding=1)
        self.severity = nn.Conv2d(in_dim, 1, 3, padding=1)

        # Scale parameters for each FPN level (learnable)
        self.scales = nn.Parameter(torch.ones(4) * 1.0)

        # Initialize bias for classification (focal loss prior)
        prior_prob = 0.01
        bias_init = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_init)

    def forward(self, features):
        """
        features: list of 4 FPN outputs
        Returns: dict with cls, bbox, centerness, severity predictions per level
        """
        all_cls, all_bbox, all_center, all_sev = [], [], [], []

        for i, feat in enumerate(features):
            cls_feat = self.cls_tower(feat)
            reg_feat = self.reg_tower(feat)

            cls_out = self.cls_logits(cls_feat)         # (B, num_cls, H, W)
            bbox_out = self.bbox_pred(reg_feat)          # (B, 4, H, W)
            center_out = self.centerness(cls_feat)       # (B, 1, H, W)
            sev_out = self.severity(reg_feat)            # (B, 1, H, W)

            # Scale bbox predictions per level
            bbox_out = F.relu(bbox_out) * self.scales[i]

            all_cls.append(cls_out)
            all_bbox.append(bbox_out)
            all_center.append(center_out)
            all_sev.append(sev_out)

        return all_cls, all_bbox, all_center, all_sev


class DINOv2AnomalyDetector(nn.Module):
    """
    Full DINOv2-based anomaly detector.
    DINOv2 backbone (frozen) + Cross-Reference + FPN + FCOS Head.
    """
    def __init__(self):
        super().__init__()
        self.backbone = load_dinov2_backbone()
        self.cross_refs = nn.ModuleList([CrossReferenceModule(DINO_FEAT_DIM, 256)
                                          for _ in DINO_EXTRACT_LAYERS])
        self.fpn = FPNNeck(256, 256)
        self.head = FCOSHead(256, NUM_CATS)

        # Strides for each FPN level (relative to 518 input)
        # level 0: 518/74 ~ 7,  level 1: 518/37 = 14,  level 2: 518/19 ~ 27.3,  level 3: 518/10 ~ 51.8
        self.fpn_strides = [7.0, 14.0, 27.3, 51.8]

        # Size ranges for assigning targets to FPN levels
        self.size_ranges = [(-1, 64), (64, 128), (128, 256), (256, 1e8)]

    def extract_features(self, src_img, enh_img):
        """
        src_img, enh_img: (B, 3, 518, 518) normalized with ImageNet stats
        Returns: list of 4 anomaly feature maps
        """
        src_feats = extract_multiscale_features(self.backbone, src_img)
        enh_feats = extract_multiscale_features(self.backbone, enh_img)

        anomaly_feats = []
        for i, (sf, ef) in enumerate(zip(src_feats, enh_feats)):
            af = self.cross_refs[i](sf, ef)
            anomaly_feats.append(af)

        return anomaly_feats

    def forward(self, src_img, enh_img):
        """Full forward pass."""
        anomaly_feats = self.extract_features(src_img, enh_img)
        fpn_feats = self.fpn(anomaly_feats)
        cls_preds, bbox_preds, center_preds, sev_preds = self.head(fpn_feats)
        return cls_preds, bbox_preds, center_preds, sev_preds

    def get_locations(self, feat_sizes, device):
        """Generate grid locations for each FPN level."""
        all_locations = []
        for level, (h, w) in enumerate(feat_sizes):
            stride = self.fpn_strides[level]
            shifts_x = torch.arange(0, w, dtype=torch.float32, device=device) * stride + stride / 2
            shifts_y = torch.arange(0, h, dtype=torch.float32, device=device) * stride + stride / 2
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
            locations = torch.stack([shift_x.reshape(-1), shift_y.reshape(-1)], dim=1)
            all_locations.append(locations)
        return all_locations

    def unfreeze_last_layers(self, n=2):
        """Unfreeze the last n DINOv2 blocks for phase 2 fine-tuning."""
        total_blocks = len(self.backbone.blocks)
        for i in range(total_blocks - n, total_blocks):
            for p in self.backbone.blocks[i].parameters():
                p.requires_grad = True
        # Also unfreeze norm
        if hasattr(self.backbone, 'norm'):
            for p in self.backbone.norm.parameters():
                p.requires_grad = True
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[DINOv2] Unfroze last {n} blocks. Trainable params: {n_trainable/1e6:.2f}M")


# ══════════════════════════════════════════════════════════════════════════════
# LOSSES
# ══════════════════════════════════════════════════════════════════════════════

def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    """
    Focal loss for classification.
    pred: (N, C) logits
    target: (N,) class indices, -1 for ignore
    """
    num_classes = pred.shape[1]
    valid = target >= 0
    if valid.sum() == 0:
        return pred.sum() * 0.0

    pred_v = pred[valid]
    target_v = target[valid]

    # One-hot
    target_oh = torch.zeros_like(pred_v)
    pos = target_v > 0  # class 0 is first anomaly class, but we use 0 as bg sometimes
    # Actually in FCOS, positive samples have class 0..(C-1), negative have special label
    # We handle: target_v contains class id for positives, or NUM_CATS for background
    bg_mask = target_v == NUM_CATS
    fg_mask = ~bg_mask

    if fg_mask.sum() > 0:
        target_oh[fg_mask] = 0
        target_oh[fg_mask, target_v[fg_mask].long()] = 1

    p = pred_v.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred_v, target_oh, reduction='none')
    p_t = p * target_oh + (1 - p) * (1 - target_oh)
    loss = ce * ((1 - p_t) ** gamma)

    # Alpha weighting
    alpha_t = alpha * target_oh + (1 - alpha) * (1 - target_oh)
    loss = alpha_t * loss

    return loss.sum() / max(1, fg_mask.sum().item())


def giou_loss(pred_ltrb, target_ltrb):
    """GIoU loss for bbox regression. Both (N, 4) in ltrb format."""
    if pred_ltrb.shape[0] == 0:
        return pred_ltrb.sum() * 0.0

    # Convert ltrb to boxes: given location (cx, cy), box = (cx-l, cy-t, cx+r, cy+b)
    # But here we just compute IoU between ltrb predictions directly
    pred_area = (pred_ltrb[:, 0] + pred_ltrb[:, 2]) * (pred_ltrb[:, 1] + pred_ltrb[:, 3])
    target_area = (target_ltrb[:, 0] + target_ltrb[:, 2]) * (target_ltrb[:, 1] + target_ltrb[:, 3])

    w_inter = torch.min(pred_ltrb[:, 0], target_ltrb[:, 0]) + torch.min(pred_ltrb[:, 2], target_ltrb[:, 2])
    h_inter = torch.min(pred_ltrb[:, 1], target_ltrb[:, 1]) + torch.min(pred_ltrb[:, 3], target_ltrb[:, 3])
    inter = w_inter.clamp(min=0) * h_inter.clamp(min=0)

    union = pred_area + target_area - inter + 1e-6
    iou_val = inter / union

    # Enclosing box
    w_enc = torch.max(pred_ltrb[:, 0], target_ltrb[:, 0]) + torch.max(pred_ltrb[:, 2], target_ltrb[:, 2])
    h_enc = torch.max(pred_ltrb[:, 1], target_ltrb[:, 1]) + torch.max(pred_ltrb[:, 3], target_ltrb[:, 3])
    enc_area = w_enc * h_enc + 1e-6

    giou = iou_val - (enc_area - union) / enc_area
    return (1 - giou).mean()


# ══════════════════════════════════════════════════════════════════════════════
# DATASET FOR DINOv2 DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class AnomalyDetDataset(Dataset):
    """
    Dataset for training DINOv2 anomaly detector.
    Returns src/enh image pair + bbox targets.
    """
    def __init__(self, csv_path, src_dir, enh_dir, img_size=DINO_IMG_SIZE,
                 augment=True, oversample_pos=3):
        self.img_size = img_size
        self.augment = augment
        self.labels = load_csv(csv_path)

        self.samples = []  # (oid, src_path, enh_path, annotations)
        pos_samples = []
        neg_samples = []

        for oid, anns in self.labels.items():
            sp = find_img(src_dir, oid, ("_src.png",))
            ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
            if not sp or not ep: continue

            anns = deduplicate_annotations(anns)
            item = (oid, sp, ep, anns)
            if anns:
                pos_samples.append(item)
            else:
                neg_samples.append(item)

        # Oversample positives
        random.seed(42)
        for _ in range(oversample_pos):
            self.samples.extend(pos_samples)
        # Add subset of negatives
        random.shuffle(neg_samples)
        max_neg = len(pos_samples) // 2
        self.samples.extend(neg_samples[:max_neg])
        random.shuffle(self.samples)

        print(f"[DinoDataset] {len(pos_samples)} pos x{oversample_pos} + "
              f"{min(len(neg_samples), max_neg)} neg = {len(self.samples)} total")

    def __len__(self): return len(self.samples)

    def _preprocess_image(self, bgr):
        """Resize to 518x518, convert to RGB tensor, normalize with ImageNet stats."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        # Normalize
        tensor = (tensor - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        return tensor

    def __getitem__(self, idx):
        oid, sp, ep, anns = self.samples[idx]

        src = load_bgr(sp)
        enh = load_bgr(ep)
        if src is None or enh is None:
            # Return empty sample
            dummy = torch.zeros(3, self.img_size, self.img_size)
            return dummy, dummy, torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0)

        enh = align(src, enh)
        orig_H, orig_W = enh.shape[:2]

        # Simple augmentation
        if self.augment and random.random() < 0.5:
            # Horizontal flip
            src = cv2.flip(src, 1)
            enh = cv2.flip(enh, 1)
            # Flip bbox x coords
            new_anns = []
            for ann in anns:
                ann = dict(ann)  # shallow copy
                lbl = dict(ann.get("label", {}))
                reg = lbl.get("region")
                if reg:
                    tl_x = orig_W - reg["br"]["x"]
                    br_x = orig_W - reg["tl"]["x"]
                    reg = {"tl": {"x": tl_x, "y": reg["tl"]["y"]},
                           "br": {"x": br_x, "y": reg["br"]["y"]}}
                    lbl["region"] = reg
                ann["label"] = lbl
                new_anns.append(ann)
            anns = new_anns

        src_tensor = self._preprocess_image(src)
        enh_tensor = self._preprocess_image(enh)

        # Parse bbox targets: (x,y,w,h) in pixels of ORIGINAL image -> scale to 518
        boxes = []
        cats = []
        sevs = []
        for ann in anns:
            lbl = ann.get("label", {})
            cat_id = cn2id(lbl.get("画质问题", "结构失真"))
            sev = float(lbl.get("严重程度打分", "-2") or "-2")
            sev = max(-5.0, min(0.0, sev))

            reg = lbl.get("region")
            if reg:
                xywh = region_to_xywh(reg)
                xywh = clamp_xywh(xywh, orig_W, orig_H)
            else:
                # Use full image face region as fallback
                xywh = [orig_W * 0.15, orig_H * 0.05, orig_W * 0.70, orig_H * 0.70]

            # Scale to 518x518
            sx = self.img_size / orig_W
            sy = self.img_size / orig_H
            scaled_box = [xywh[0]*sx, xywh[1]*sy, xywh[2]*sx, xywh[3]*sy]
            boxes.append(scaled_box)
            cats.append(cat_id)
            sevs.append(sev)

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)     # (N, 4) xywh
            cats_t = torch.tensor(cats, dtype=torch.long)           # (N,)
            sevs_t = torch.tensor(sevs, dtype=torch.float32)        # (N,)
        else:
            boxes_t = torch.zeros(0, 4, dtype=torch.float32)
            cats_t = torch.zeros(0, dtype=torch.long)
            sevs_t = torch.zeros(0, dtype=torch.float32)

        return src_tensor, enh_tensor, boxes_t, cats_t, sevs_t


def collate_fn(batch):
    """Custom collate: images stack, targets as lists."""
    src_imgs, enh_imgs, boxes_list, cats_list, sevs_list = zip(*batch)
    src_imgs = torch.stack(src_imgs, 0)
    enh_imgs = torch.stack(enh_imgs, 0)
    return src_imgs, enh_imgs, list(boxes_list), list(cats_list), list(sevs_list)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING UTILITIES FOR FCOS
# ══════════════════════════════════════════════════════════════════════════════

def compute_targets_per_level(locations, gt_boxes_xywh, gt_labels, stride, size_range, img_size):
    """
    Assign targets to locations for one FPN level using FCOS rules.
    locations: (M, 2) pixel coords of grid points
    gt_boxes_xywh: (N, 4) xywh in pixel coords of 518 image
    gt_labels: (N,) class ids
    Returns: cls_targets (M,), reg_targets (M,4), centerness_targets (M,)
    """
    M = locations.shape[0]
    N = gt_boxes_xywh.shape[0]

    cls_targets = torch.full((M,), NUM_CATS, dtype=torch.long, device=locations.device)  # BG class
    reg_targets = torch.zeros(M, 4, dtype=torch.float32, device=locations.device)
    center_targets = torch.zeros(M, dtype=torch.float32, device=locations.device)

    if N == 0:
        return cls_targets, reg_targets, center_targets

    # Convert xywh -> xyxy
    gt_x1 = gt_boxes_xywh[:, 0]
    gt_y1 = gt_boxes_xywh[:, 1]
    gt_x2 = gt_boxes_xywh[:, 0] + gt_boxes_xywh[:, 2]
    gt_y2 = gt_boxes_xywh[:, 1] + gt_boxes_xywh[:, 3]

    # Compute ltrb for all (location, gt_box) pairs
    # locations: (M, 2), gt_boxes: (N, 4)
    loc_x = locations[:, 0:1]  # (M, 1)
    loc_y = locations[:, 1:2]  # (M, 1)

    l = loc_x - gt_x1.unsqueeze(0)  # (M, N)
    t = loc_y - gt_y1.unsqueeze(0)
    r = gt_x2.unsqueeze(0) - loc_x
    b = gt_y2.unsqueeze(0) - loc_y

    ltrb = torch.stack([l, t, r, b], dim=2)  # (M, N, 4)

    # Location must be inside the box
    is_inside = ltrb.min(dim=2).values > 0  # (M, N)

    # Size constraint for this FPN level
    max_ltrb = ltrb.max(dim=2).values  # (M, N)
    is_in_range = (max_ltrb >= size_range[0]) & (max_ltrb < size_range[1])

    # Valid assignments
    valid = is_inside & is_in_range  # (M, N)

    # For each location, find the GT with smallest area (among valid ones)
    gt_areas = gt_boxes_xywh[:, 2] * gt_boxes_xywh[:, 3]  # (N,)
    gt_areas_expanded = gt_areas.unsqueeze(0).expand(M, N)

    # Set invalid to large area
    gt_areas_expanded = torch.where(valid, gt_areas_expanded, torch.tensor(1e8, device=locations.device))
    min_area_idx = gt_areas_expanded.argmin(dim=1)  # (M,)

    # Check if any valid assignment exists
    has_valid = valid.any(dim=1)  # (M,)

    # Gather targets
    for i in range(M):
        if has_valid[i]:
            j = min_area_idx[i]
            cls_targets[i] = gt_labels[j]
            reg_targets[i] = ltrb[i, j]
            # Centerness
            lr = torch.min(ltrb[i, j, 0], ltrb[i, j, 2]) / (torch.max(ltrb[i, j, 0], ltrb[i, j, 2]) + 1e-6)
            tb = torch.min(ltrb[i, j, 1], ltrb[i, j, 3]) / (torch.max(ltrb[i, j, 1], ltrb[i, j, 3]) + 1e-6)
            center_targets[i] = torch.sqrt(lr * tb)

    return cls_targets, reg_targets, center_targets


def compute_targets_batch(model, cls_preds, gt_boxes_list, gt_labels_list):
    """
    Compute FCOS targets for a batch.
    Returns per-level targets.
    """
    device = cls_preds[0].device
    B = cls_preds[0].shape[0]

    feat_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
    locations = model.get_locations(feat_sizes, device)

    all_cls, all_reg, all_center = [], [], []

    for level in range(len(cls_preds)):
        level_cls = []
        level_reg = []
        level_center = []

        for b in range(B):
            ct, rt, cet = compute_targets_per_level(
                locations[level],
                gt_boxes_list[b].to(device),
                gt_labels_list[b].to(device),
                model.fpn_strides[level],
                model.size_ranges[level],
                DINO_IMG_SIZE
            )
            level_cls.append(ct)
            level_reg.append(rt)
            level_center.append(cet)

        all_cls.append(torch.stack(level_cls))       # (B, M)
        all_reg.append(torch.stack(level_reg))       # (B, M, 4)
        all_center.append(torch.stack(level_center)) # (B, M)

    return all_cls, all_reg, all_center


def compute_loss(model, cls_preds, bbox_preds, center_preds, sev_preds,
                 gt_boxes_list, gt_labels_list, gt_sevs_list):
    """
    Compute total FCOS loss.
    """
    device = cls_preds[0].device

    # Compute targets
    target_cls, target_reg, target_center = compute_targets_batch(
        model, cls_preds, gt_boxes_list, gt_labels_list)

    total_cls_loss = 0.0
    total_reg_loss = 0.0
    total_center_loss = 0.0
    total_sev_loss = 0.0
    total_pos = 0

    for level in range(len(cls_preds)):
        B, C, H, W = cls_preds[level].shape

        # Reshape predictions
        cls_pred = cls_preds[level].permute(0, 2, 3, 1).reshape(B, -1, C)  # (B, HW, C)
        bbox_pred = bbox_preds[level].permute(0, 2, 3, 1).reshape(B, -1, 4)
        center_pred = center_preds[level].squeeze(1).reshape(B, -1)         # (B, HW)
        sev_pred = sev_preds[level].squeeze(1).reshape(B, -1)

        t_cls = target_cls[level]      # (B, HW)
        t_reg = target_reg[level]      # (B, HW, 4)
        t_center = target_center[level] # (B, HW)

        for b in range(B):
            # Classification loss (all locations)
            total_cls_loss += focal_loss(cls_pred[b], t_cls[b])

            # Positive mask
            pos_mask = t_cls[b] != NUM_CATS
            n_pos = pos_mask.sum().item()
            total_pos += n_pos

            if n_pos > 0:
                # Regression loss (only positives)
                total_reg_loss += giou_loss(bbox_pred[b][pos_mask], t_reg[b][pos_mask])
                total_reg_loss += F.l1_loss(bbox_pred[b][pos_mask], t_reg[b][pos_mask])

                # Centerness loss
                total_center_loss += F.binary_cross_entropy_with_logits(
                    center_pred[b][pos_mask], t_center[b][pos_mask])

                # Severity loss: average severity target mapped to positive locations
                if len(gt_sevs_list[b]) > 0:
                    avg_sev = gt_sevs_list[b].to(device).mean()
                    sev_target = torch.full_like(sev_pred[b][pos_mask], avg_sev.item())
                    total_sev_loss += F.smooth_l1_loss(sev_pred[b][pos_mask], sev_target)

    n_levels = len(cls_preds)
    B = cls_preds[0].shape[0]
    norm = max(1, total_pos)

    loss = (total_cls_loss / max(1, n_levels * B)
            + 1.5 * total_reg_loss / norm
            + total_center_loss / norm
            + 0.5 * total_sev_loss / norm)

    return loss


# ══════════════════════════════════════════════════════════════════════════════
# DINOv2 DETECTOR TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_dinov2_detector():
    """Two-phase training of DINOv2 anomaly detector."""
    print("\n" + "="*65)
    print("  Training DINOv2 Patch Anomaly Detector")
    print("="*65)

    # Build dataset
    if not os.path.exists(TRAIN_CSV):
        print("[DINOv2] No training data found, skipping")
        return None

    train_ds = AnomalyDetDataset(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                                  augment=True, oversample_pos=3)
    train_loader = DataLoader(train_ds, batch_size=DINO_TRAIN_BATCH,
                              shuffle=True, num_workers=4, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)

    val_ds = None
    val_loader = None
    if os.path.exists(VAL_CSV):
        val_ds = AnomalyDetDataset(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                    augment=False, oversample_pos=1)
        val_loader = DataLoader(val_ds, batch_size=DINO_TRAIN_BATCH,
                                shuffle=False, num_workers=2, pin_memory=True,
                                collate_fn=collate_fn)

    # Build model
    model = DINOv2AnomalyDetector().to(DEVICE)

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DINOv2] Total params: {total_params/1e6:.1f}M | Trainable: {trainable_params/1e6:.1f}M")

    scaler = GradScaler()
    best_val_loss = float('inf')

    # ── Phase 1: Train head only (backbone frozen) ──
    print(f"\n--- Phase 1: Train detection head ({DINO_PHASE1_EP} epochs, lr={DINO_PHASE1_LR}) ---")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=DINO_PHASE1_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=DINO_PHASE1_EP, eta_min=1e-5)

    for epoch in range(1, DINO_PHASE1_EP + 1):
        model.train()
        # Keep backbone in eval mode for BN stats
        model.backbone.eval()

        epoch_loss = 0.0
        n_batches = 0

        for batch_idx, (src_imgs, enh_imgs, boxes_list, cats_list, sevs_list) in enumerate(
                tqdm(train_loader, desc=f"P1 Ep{epoch}/{DINO_PHASE1_EP}", leave=False)):

            src_imgs = src_imgs.to(DEVICE)
            enh_imgs = enh_imgs.to(DEVICE)

            optimizer.zero_grad()

            with autocast():
                cls_preds, bbox_preds, center_preds, sev_preds = model(src_imgs, enh_imgs)
                loss = compute_loss(model, cls_preds, bbox_preds, center_preds, sev_preds,
                                    boxes_list, cats_list, sevs_list)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg_loss = epoch_loss / max(1, n_batches)

        # Validation
        val_loss_str = ""
        if val_loader and epoch % 5 == 0:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for src_imgs, enh_imgs, boxes_list, cats_list, sevs_list in val_loader:
                    src_imgs = src_imgs.to(DEVICE)
                    enh_imgs = enh_imgs.to(DEVICE)
                    with autocast():
                        cls_p, bbox_p, center_p, sev_p = model(src_imgs, enh_imgs)
                        vl = compute_loss(model, cls_p, bbox_p, center_p, sev_p,
                                          boxes_list, cats_list, sevs_list)
                    if not (torch.isnan(vl) or torch.isinf(vl)):
                        val_loss += vl.item()
                        n_val += 1
            if n_val > 0:
                avg_vl = val_loss / n_val
                val_loss_str = f" | val_loss={avg_vl:.4f}"
                if avg_vl < best_val_loss:
                    best_val_loss = avg_vl
                    torch.save(model.state_dict(), DINO_CKPT)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep{epoch:3d} | loss={avg_loss:.4f}{val_loss_str}")

    # ── Phase 2: Unfreeze last 2 DINOv2 blocks ──
    print(f"\n--- Phase 2: Fine-tune backbone ({DINO_PHASE2_EP} epochs, lr={DINO_PHASE2_LR}) ---")
    model.unfreeze_last_layers(n=2)

    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters()
                    if 'backbone' in n and p.requires_grad], 'lr': DINO_PHASE2_LR},
        {'params': [p for n, p in model.named_parameters()
                    if 'backbone' not in n and p.requires_grad], 'lr': DINO_PHASE2_LR * 10},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=DINO_PHASE2_EP, eta_min=1e-7)

    for epoch in range(1, DINO_PHASE2_EP + 1):
        model.train()

        epoch_loss = 0.0
        n_batches = 0

        for src_imgs, enh_imgs, boxes_list, cats_list, sevs_list in tqdm(
                train_loader, desc=f"P2 Ep{epoch}/{DINO_PHASE2_EP}", leave=False):

            src_imgs = src_imgs.to(DEVICE)
            enh_imgs = enh_imgs.to(DEVICE)

            optimizer.zero_grad()

            with autocast():
                cls_preds, bbox_preds, center_preds, sev_preds = model(src_imgs, enh_imgs)
                loss = compute_loss(model, cls_preds, bbox_preds, center_preds, sev_preds,
                                    boxes_list, cats_list, sevs_list)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, n_batches)

        # Validation
        val_loss_str = ""
        if val_loader and epoch % 5 == 0:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for src_imgs, enh_imgs, boxes_list, cats_list, sevs_list in val_loader:
                    src_imgs = src_imgs.to(DEVICE)
                    enh_imgs = enh_imgs.to(DEVICE)
                    with autocast():
                        cls_p, bbox_p, center_p, sev_p = model(src_imgs, enh_imgs)
                        vl = compute_loss(model, cls_p, bbox_p, center_p, sev_p,
                                          boxes_list, cats_list, sevs_list)
                    if not (torch.isnan(vl) or torch.isinf(vl)):
                        val_loss += vl.item()
                        n_val += 1
            if n_val > 0:
                avg_vl = val_loss / n_val
                val_loss_str = f" | val_loss={avg_vl:.4f}"
                if avg_vl < best_val_loss:
                    best_val_loss = avg_vl
                    torch.save(model.state_dict(), DINO_CKPT)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep{epoch:3d} | loss={avg_loss:.4f}{val_loss_str}")

    # Save final if no val
    if not val_loader:
        torch.save(model.state_dict(), DINO_CKPT)

    print(f"[DINOv2] Training complete. Best val loss: {best_val_loss:.4f}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# DINOv2 INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

class DINOv2Detector:
    """Wrapper for inference with trained DINOv2 anomaly detector."""

    def __init__(self, ckpt_path, conf_thresh=0.15, nms_thresh=0.5):
        self.model = DINOv2AnomalyDetector().to(DEVICE)
        if os.path.exists(ckpt_path):
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            self.model.load_state_dict(state)
            print(f"[DINOv2Det] Loaded from {ckpt_path}")
        else:
            print(f"[DINOv2Det] WARNING: No checkpoint at {ckpt_path}, using random weights")
        self.model.eval()
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

    def _preprocess(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (DINO_IMG_SIZE, DINO_IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        return tensor

    @torch.no_grad()
    def detect(self, src_bgr, enh_bgr, orig_W=None, orig_H=None):
        """
        Run detection on a src/enh pair.
        Returns: boxes_norm (list of [x1n,y1n,x2n,y2n]), scores, labels
                 in normalized [0,1] coords.
        """
        if orig_W is None: orig_W = enh_bgr.shape[1]
        if orig_H is None: orig_H = enh_bgr.shape[0]

        enh_bgr = align(src_bgr, enh_bgr)

        src_t = self._preprocess(src_bgr).unsqueeze(0).to(DEVICE)
        enh_t = self._preprocess(enh_bgr).unsqueeze(0).to(DEVICE)

        with autocast():
            cls_preds, bbox_preds, center_preds, sev_preds = self.model(src_t, enh_t)

        # Decode predictions from all levels
        all_boxes = []
        all_scores = []
        all_labels = []
        all_sevs = []

        feat_sizes = [(p.shape[2], p.shape[3]) for p in cls_preds]
        locations = self.model.get_locations(feat_sizes, DEVICE)

        for level in range(len(cls_preds)):
            cls_p = cls_preds[level][0].permute(1, 2, 0).reshape(-1, NUM_CATS).sigmoid()  # (M, C)
            bbox_p = bbox_preds[level][0].permute(1, 2, 0).reshape(-1, 4)                 # (M, 4) ltrb
            center_p = center_preds[level][0].reshape(-1).sigmoid()                        # (M,)
            sev_p = sev_preds[level][0].reshape(-1)                                        # (M,)
            locs = locations[level]                                                         # (M, 2)

            # Combine class score with centerness
            scores = cls_p * center_p.unsqueeze(1)  # (M, C)
            max_scores, max_labels = scores.max(dim=1)  # (M,)

            # Filter by confidence
            keep = max_scores > self.conf_thresh
            if keep.sum() == 0:
                continue

            k_scores = max_scores[keep]
            k_labels = max_labels[keep]
            k_ltrb = bbox_p[keep]
            k_locs = locs[keep]
            k_sevs = sev_p[keep]

            # Convert ltrb + location -> xyxy in 518x518 space
            x1 = k_locs[:, 0] - k_ltrb[:, 0]
            y1 = k_locs[:, 1] - k_ltrb[:, 1]
            x2 = k_locs[:, 0] + k_ltrb[:, 2]
            y2 = k_locs[:, 1] + k_ltrb[:, 3]

            # Normalize to [0,1]
            x1n = (x1 / DINO_IMG_SIZE).clamp(0, 1)
            y1n = (y1 / DINO_IMG_SIZE).clamp(0, 1)
            x2n = (x2 / DINO_IMG_SIZE).clamp(0, 1)
            y2n = (y2 / DINO_IMG_SIZE).clamp(0, 1)

            boxes_level = torch.stack([x1n, y1n, x2n, y2n], dim=1)

            all_boxes.append(boxes_level)
            all_scores.append(k_scores)
            all_labels.append(k_labels)
            all_sevs.append(k_sevs)

        if not all_boxes:
            return [], [], [], {}

        all_boxes = torch.cat(all_boxes, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_sevs = torch.cat(all_sevs, dim=0)

        # Per-class NMS
        keep_indices = []
        for c in range(NUM_CATS):
            c_mask = all_labels == c
            if c_mask.sum() == 0: continue
            c_boxes = all_boxes[c_mask]
            c_scores = all_scores[c_mask]
            c_indices = torch.where(c_mask)[0]

            # NMS
            from torchvision.ops import nms
            nms_keep = nms(c_boxes, c_scores, self.nms_thresh)
            keep_indices.extend(c_indices[nms_keep].tolist())

        if not keep_indices:
            return [], [], [], {}

        keep_indices = sorted(keep_indices, key=lambda i: all_scores[i].item(), reverse=True)
        keep_indices = keep_indices[:MAX_BBOXES]

        boxes_out = []
        scores_out = []
        labels_out = []
        sevs_out = {}

        for i in keep_indices:
            box = all_boxes[i].cpu().tolist()
            sc = all_scores[i].item()
            lb = all_labels[i].item()
            sv = all_sevs[i].item()

            boxes_out.append(box)
            scores_out.append(sc)
            labels_out.append(float(lb))
            sevs_out[(round(box[0], 3), round(box[1], 3))] = max(-5.0, min(0.0, sv))

        return boxes_out, scores_out, labels_out, sevs_out


# ══════════════════════════════════════════════════════════════════════════════
# YOLO (enhanced-only, not side-by-side)
# ══════════════════════════════════════════════════════════════════════════════

def build_yolo_dataset_enhanced(csv_path, src_dir, enh_dir, out_dir, face_det,
                                 split="train", neg_ratio=NEG_SAMPLE_RATIO):
    """
    Build YOLO dataset using enhanced-only images (NOT side-by-side).
    This is better for YOLO which expects single-image input.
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
    print(f"[YOLO-enh {split}] {len(pos_oids)} pos + {len(neg_oids)} neg = {len(selected)} total")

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

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR):
        """Detect on enhanced-only image."""
        H, W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)

        res = self.model(enh_r, conf=conf, verbose=False)[0]
        bxs, scs, lbs = [], [], []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            sc = float(box.conf[0])
            lb = int(box.cls[0])
            x1 = max(0., float(x1)); y1 = max(0., float(y1))
            x2 = min(float(W), float(x2)); y2 = min(float(H), float(y2))
            if x2 - x1 < 4 or y2 - y1 < 4: continue
            bxs.append([x1/W, y1/H, x2/W, y2/H])
            scs.append(sc)
            lbs.append(float(lb))
        return bxs, scs, lbs


# ══════════════════════════════════════════════════════════════════════════════
# VLM DETECTOR (same as exp004)
# ══════════════════════════════════════════════════════════════════════════════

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
- Be precise with bounding boxes -- they should tightly encompass each anomaly region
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
        try: from qwen_vl_utils import process_vision_info as pvi; self._pvi = pvi
        except: self._pvi = None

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

    def detect(self, src_path, enh_path, W, H):
        msgs = [{"role":"user","content":[
            {"type":"text","text":"ORIGINAL image:"},
            {"type":"image","image":f"file://{src_path}"},
            {"type":"text","text":"ENHANCED image:"},
            {"type":"image","image":f"file://{enh_path}"},
            {"type":"text","text":USER_P}]}]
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
        text = re.sub(r"```[a-z]*","",text).replace("```","").strip()
        for pat in [r'\{[^{}]*"has_anomaly"[^{}]*\}', r'\{.*?"has_anomaly".*?\}', r'\{.*\}']:
            m = re.search(pat, text, re.DOTALL)
            if m:
                try:
                    o = json.loads(m.group())
                    if "has_anomaly" in o:
                        o.setdefault("detections", [])
                        return o
                except: pass
        return {"has_anomaly": any(w in text.lower() for w in ("anomal","distort","artifact")),
                "detections": []}


# VLM Training
def build_vlm_records(csv_path, src_dir, enh_dir, max_n=MAX_TRAIN_SAMP):
    labels = load_csv(csv_path); anom, norm = [], []
    for oid, anns in labels.items():
        sp = find_img(src_dir, oid, ("_src.png",))
        ep = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        img = load_bgr(ep)
        if img is None: continue
        H, W = img.shape[:2]
        if not anns:
            tgt = json.dumps({"has_anomaly":False, "detections":[]})
        else:
            dets = []
            for ann in deduplicate_annotations(anns):
                lbl = ann.get("label",{})
                cat = cn2id(lbl.get("画质问题","结构失真"))
                sev = max(-5., min(0., float(lbl.get("严重程度打分","-2") or "-2")))
                reg = lbl.get("region")
                bbox = clamp_xywh(region_to_xywh(reg), W, H) if reg else [0.,0.,float(W),float(H)]
                dets.append({"category_id":cat, "confidence":0.95,
                             "severity":round(sev,1),
                             "bbox":[round(v,1) for v in bbox]})
            tgt = json.dumps({"has_anomaly":True, "detections":dets}, ensure_ascii=False)
        rec = dict(src=sp, enh=ep, tgt=tgt, has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a = int(max_n*0.60); n_n = max_n - n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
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
    try: from qwen_vl_utils import process_vision_info as pvi
    except: pvi = None
    msgs = [
        {"role":"user","content":[
            {"type":"text","text":"ORIGINAL:"},
            {"type":"image","image":f"file://{rec['src']}"},
            {"type":"text","text":"ENHANCED:"},
            {"type":"image","image":f"file://{rec['enh']}"},
            {"type":"text","text":USER_P}]},
        {"role":"assistant","content":[{"type":"text","text":rec["tgt"]}]}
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
    ids = inputs["input_ids"][0]; ids_list = ids.tolist()
    asst_tok = proc.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
    labels_t = [-100]*len(ids_list)
    for i in range(len(ids_list)-len(asst_tok)):
        if ids_list[i:i+len(asst_tok)] == asst_tok:
            for j in range(i+len(asst_tok), len(ids_list)):
                labels_t[j] = ids_list[j]
            break
    return {"input_ids": ids.unsqueeze(0), "attention_mask": inputs["attention_mask"],
            "labels": torch.tensor(labels_t, dtype=torch.long).unsqueeze(0),
            "pixel_values": inputs.get("pixel_values"),
            "image_grid_thw": inputs.get("image_grid_thw")}


def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup
    model.train()
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                      lr=VLM_LR, weight_decay=0.01)
    steps_ep = max(1, len(train_recs)//(VLM_BATCH*GRAD_ACCUM))
    total = steps_ep * VLM_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(total*0.05)), total)
    best_vl = float("inf")

    for epoch in range(1, VLM_EPOCHS+1):
        random.shuffle(train_recs); optimizer.zero_grad(); step = 0; ep_loss = 0.
        for si in tqdm(range(steps_ep), desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                try:
                    b = _make_inputs(train_recs[(si*GRAD_ACCUM+mi)%len(train_recs)], proc, VLM_MAX_LEN)
                    loss = model(**{k:v.to(DEVICE) for k,v in b.items() if v is not None}).loss / GRAD_ACCUM
                    loss.backward(); ep_loss += loss.item()
                except: continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step += 1

        model.eval(); vl_list = []
        for rec in val_recs[:40]:
            try:
                with torch.no_grad():
                    vl_list.append(model(**{k:v.to(DEVICE) for k,v in _make_inputs(rec,proc,VLM_MAX_LEN).items()
                                            if v is not None}).loss.item())
            except: pass
        model.train()
        if vl_list:
            vl = float(np.mean(vl_list))
            if vl < best_vl:
                best_vl = vl
                os.makedirs(out_dir, exist_ok=True)
                model.save_pretrained(out_dir)
                proc.save_pretrained(out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# 4-WAY WBF FUSION
# ══════════════════════════════════════════════════════════════════════════════

def wbf_fuse_4way(boxes_list, scores_list, labels_list, W, H):
    """4-way WBF: [dinov2, yolo, vlm, cv]."""
    try: from ensemble_boxes import weighted_boxes_fusion
    except: return []

    valid = [(b,s,l) for b,s,l in zip(boxes_list, scores_list, labels_list) if b]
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
            category_id=int(round(label))))
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:MAX_BBOXES]


# ══════════════════════════════════════════════════════════════════════════════
# MASTER PIPELINE (4-way fusion)
# ══════════════════════════════════════════════════════════════════════════════

class MasterPipeline:
    def __init__(self, dino_det, yolo_det, vlm_det, face_det, diff_an, sev_est):
        self.dino = dino_det
        self.yolo = yolo_det
        self.vlm = vlm_det
        self.face_det = face_det
        self.diff_an = diff_an
        self.sev_est = sev_est

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0, bboxes=[], category_ids=[],
                     scores=[], severities=[])

        src = load_bgr(src_path)
        enh = load_bgr(enh_path)
        if src is None or enh is None:
            return empty

        H, W = enh.shape[:2]
        enh_r = align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H, W)

        # ── Detector 1: DINOv2 ──
        try:
            d_bxs, d_scs, d_lbs, d_sevs = self.dino.detect(src, enh_r, W, H)
        except:
            d_bxs, d_scs, d_lbs, d_sevs = [], [], [], {}

        # ── Detector 2: YOLO ──
        try:
            y_bxs, y_scs, y_lbs = self.yolo.detect(src, enh_r)
        except:
            y_bxs, y_scs, y_lbs = [], [], []

        # ── Detector 3: VLM ──
        try:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = self.vlm.detect(src_path, enh_path, W, H)
        except:
            v_bxs, v_scs, v_lbs, v_sevs, vlm_anom = [], [], [], {}, False

        # ── Detector 4: CV Diff ──
        cv_anom, cv_score = self.diff_an.quick_check(src, enh_r, face_xy)
        c_bxs, c_scs, c_lbs = [], [], []
        if cv_anom:
            for reg in self.diff_an.localize(src, enh_r, face_xy):
                bxy = reg["bbox_xyxy"]
                st = self.diff_an.region_stats(src, enh_r, bxy)
                c_bxs.append([bxy[0]/W, bxy[1]/H, bxy[2]/W, bxy[3]/H])
                c_scs.append(min(0.78, reg["mean_diff"]/50. + 0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        # ── Decision: is anomalous? ──
        has_anomaly = (vlm_anom or bool(d_bxs) or bool(y_bxs)
                       or (cv_anom and cv_score > CV_DIFF_THRESH))
        if not has_anomaly:
            return empty

        # ── 4-way WBF fusion ──
        fused = wbf_fuse_4way(
            [d_bxs, y_bxs, v_bxs, c_bxs],
            [d_scs, y_scs, v_scs, c_scs],
            [d_lbs, y_lbs, v_lbs, c_lbs],
            W, H)

        if not fused:
            st = self.diff_an.region_stats(src, enh_r, face_xy)
            fused = [dict(
                bbox_xywh=clamp_xywh(xyxy2xywh(face_xy), W, H),
                score=0.35,
                category_id=self.diff_an.heuristic_cat(st),
                _sev=self.sev_est.from_cv(st))]

        result = {**empty, "anomaly_status": 1}
        for d in fused[:MAX_BBOXES]:
            bxywh = clamp_xywh(d["bbox_xywh"], W, H)
            bxyxy = xywh2xyxy(bxywh)

            st = self.diff_an.region_stats(src, enh_r, bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Check DINOv2 severity
            dino_sev = d_sevs.get((round(bxywh[0]/W, 3), round(bxywh[1]/H, 3)))
            vlm_sev = v_sevs.get((round(bxywh[0]/W, 3), round(bxywh[1]/H, 3)))

            # Fuse severity: prioritize DINOv2 > VLM > CV
            if dino_sev is not None and vlm_sev is not None:
                severity = 0.40 * dino_sev + 0.35 * vlm_sev + 0.25 * cv_sev
            elif dino_sev is not None:
                severity = 0.55 * dino_sev + 0.45 * cv_sev
            elif vlm_sev is not None:
                severity = self.sev_est.fuse(cv_sev, vlm_sev)
            else:
                severity = d.get("_sev") or cv_sev

            severity = max(-5.0, min(0.0, severity))

            result["bboxes"].append([round(v, 2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]), 4))
            result["severities"].append(round(float(severity), 4))

        return result


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(pipeline, max_n=100):
    if not os.path.exists(VAL_CSV): return
    labels = load_csv(VAL_CSV); TP = FP = FN = 0
    for oid in tqdm(list(labels.keys())[:max_n], desc="Val"):
        sp = find_img(VAL_SRC_DIR, oid, ("_src.png",))
        ep = find_img(VAL_ENH_DIR, oid, ("_enh.png","_src.png"))
        if not sp or not ep: continue
        gt = 1 if labels[oid] else 0
        pr = pipeline.process(sp, ep, oid)["anomaly_status"]
        if pr == 1 and gt == 1: TP += 1
        elif pr == 1 and gt == 0: FP += 1
        elif pr == 0 and gt == 1: FN += 1
    p = TP/(TP+FP+1e-9); r = TP/(TP+FN+1e-9); f1 = 2*p*r/(p+r+1e-9)
    print(f"\n[Val] P={p:.4f} R={r:.4f} F1={f1:.4f}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*65)
    print("  EXP007 -- Reference-Guided Patch Anomaly Detection via DINOv2")
    print("  Novel: DINOv2-B cross-reference + FCOS head + 4-way WBF")
    print("="*65 + "\n")

    face_det = FaceDetector()
    diff_an = DiffAnalyzer()
    sev_est = SeverityEstimator()

    # ── Phase 1: Severity MLP ──
    print("\n[Phase 1] Training Severity MLP ...")
    if os.path.exists(TRAIN_CSV):
        feats, sl = collect_sev_data(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR, diff_an, face_det)
        if os.path.exists(VAL_CSV):
            fv, sv = collect_sev_data(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, diff_an, face_det)
            if len(fv):
                feats = np.concatenate([feats, fv])
                sl = np.concatenate([sl, sv])
        sev_est.train(feats, sl)

    # ── Phase 2: DINOv2 Anomaly Detector (NOVEL) ──
    print("\n[Phase 2] Training DINOv2 Anomaly Detector ...")
    dino_model = train_dinov2_detector()
    if dino_model is not None:
        del dino_model
        torch.cuda.empty_cache()

    # ── Phase 3: YOLO (enhanced-only images) ──
    print("\n[Phase 3] Training YOLOv8m ...")
    if os.path.exists(TRAIN_CSV):
        build_yolo_dataset_enhanced(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR,
                                     YOLO_DATA_DIR, face_det, "train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset_enhanced(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR,
                                         YOLO_DATA_DIR, face_det, "val", neg_ratio=1.0)
        train_yolo(write_yolo_yaml(YOLO_DATA_DIR), YOLO_CKPT)
    yolo_ckpt = YOLO_CKPT if os.path.exists(YOLO_CKPT) else "yolov8m.pt"

    # ── Phase 4: VLM (Qwen2-VL) ──
    print("\n[Phase 4] Training VLM ...")
    if os.path.exists(TRAIN_CSV):
        recs = build_vlm_records(TRAIN_CSV, TRAIN_SRC_DIR, TRAIN_ENH_DIR)
        val_extra = (build_vlm_records(VAL_CSV, VAL_SRC_DIR, VAL_ENH_DIR, max_n=500)
                     if os.path.exists(VAL_CSV) else [])
        sp = int(len(recs)*0.92)
        random.shuffle(recs)
        base, proc = load_base(BASE_MODEL_ID)
        lora_m = apply_lora(base)
        run_vlm_training(lora_m, proc, recs[:sp], recs[sp:]+val_extra[:50], VLM_CKPT_DIR)
        del lora_m, base
        torch.cuda.empty_cache()

    # ── Phase 5: Inference ──
    print("\n[Phase 5] Building inference pipeline ...")
    dino_det = DINOv2Detector(DINO_CKPT, conf_thresh=0.15)
    yolo_det = YOLODetector(yolo_ckpt)
    vlm_det = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)

    pipeline = MasterPipeline(dino_det, yolo_det, vlm_det, face_det, diff_an, sev_est)

    # Quick validation
    evaluate(pipeline, max_n=80)

    # ── Phase 6: Test inference ──
    print("\n[Phase 6] Running test inference ...")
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
    n_total = len(predictions)
    avg_dets = np.mean([len(p["bboxes"]) for p in predictions if p["anomaly_status"] == 1]) if n_anom > 0 else 0

    print(f"\n{'='*65}")
    print(f"  COMPLETE -- EXP007 DINOv2 Patch Anomaly Detection")
    print(f"  Anomaly: {n_anom}/{n_total} | Avg dets/anom: {avg_dets:.1f} | Errors: {errors}")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
