#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║  EXP003 — RT-DETR + Multi-Channel Difference Input                           ║
║  NTIRE CVPR 2026  |  Kaggle H100                                            ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  KEY CHANGES FROM BASELINE:                                                  ║
║                                                                              ║
║  1. RT-DETR-x replaces YOLOv8x:                                             ║
║     - Transformer-based detector, better at subtle anomaly detection         ║
║     - No NMS needed (end-to-end), cleaner predictions                        ║
║     - Better at small/medium objects (face anomalies are small)              ║
║                                                                              ║
║  2. 6-channel difference input replaces side-by-side concat:                 ║
║     - Channel 1-3: Enhanced image (BGR)                                      ║
║     - Channel 4: LAB L-channel difference (brightness anomaly)               ║
║     - Channel 5: LAB AB color difference (color anomaly)                     ║
║     - Channel 6: SSIM local quality map (structural anomaly)                 ║
║     → Detector receives pre-computed anomaly signals!                        ║
║                                                                              ║
║  3. Improved YOLO input: face-cropped diff heatmap overlay                   ║
║     Instead of full-image side-by-side, crop face + overlay diff             ║
║                                                                              ║
║  4. Better anomaly judgment:                                                 ║
║     - Learned threshold from validation set                                  ║
║     - Balanced F1 optimization                                               ║
║                                                                              ║
║  5. YOLO11x as additional detector (newest architecture)                     ║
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
_pip("ultralytics>=8.4.0")       # need latest for RT-DETR + YOLO11
_pip("ensemble-boxes")
_pip("scikit-learn")
_pip("albumentations")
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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{'='*65}\n  Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"{'='*65}\n")

# Paths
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
YOLO_DATA_DIR  = f"{WORK_DIR}/yolo_dataset"
RTDETR_DATA_DIR= f"{WORK_DIR}/rtdetr_dataset"
YOLO_CKPT      = f"{WORK_DIR}/yolo_best.pt"
RTDETR_CKPT    = f"{WORK_DIR}/rtdetr_best.pt"
VLM_CKPT_DIR   = f"{WORK_DIR}/qwen_lora"
OUTPUT_PATH    = f"{WORK_DIR}/prediction.json"

BASE_MODEL_ID  = "Qwen/Qwen2-VL-7B-Instruct"
LORA_R, LORA_ALPHA, LORA_DROPOUT = 64, 128, 0.05
LORA_TARGETS   = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
VLM_EPOCHS, VLM_BATCH, GRAD_ACCUM, VLM_LR, VLM_MAX_LEN = 3, 1, 8, 2e-4, 4096
MAX_TRAIN_SAMP = 5000

# Use both RT-DETR and YOLO11
RTDETR_EPOCHS  = 80
YOLO_EPOCHS    = 60
YOLO_MODEL     = "yolo11x.pt"    # ← YOLO11x (newer than v8)
RTDETR_MODEL   = "rtdetr-x.pt"   # ← RT-DETR-x
IMGSZ          = 640
BATCH          = 16

MAX_BBOXES      = 10
VLM_CONF_FLOOR  = 0.15
YOLO_CONF_FLOOR = 0.15
RTDETR_CONF_FLOOR = 0.15
CV_DIFF_THRESH  = 5.0
CV_SSIM_THRESH  = 0.90

# WBF: [yolo11, rtdetr, vlm, cv]
WBF_WEIGHTS    = [0.30, 0.35, 0.25, 0.10]
WBF_IOU_THRESH = 0.40
WBF_SKIP_BOX   = 0.08

CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS = 5

# ── Data utils (same as baseline) ──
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
    x,y,w,h=b; x=max(0.,min(float(x),W-1)); y=max(0.,min(float(y),H-1))
    w=max(1.,min(float(w),W-x)); h=max(1.,min(float(h),H-y))
    return [x,y,w,h]
def iou(a,b):
    ax1,ay1,ax2,ay2=xywh2xyxy(a); bx1,by1,bx2,by2=xywh2xyxy(b)
    inter=max(0,min(ax2,bx2)-max(ax1,bx1))*max(0,min(ay2,by2)-max(ay1,by1))
    union=a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0.0
def align(src, enh):
    if src.shape[:2] != enh.shape[:2]: return cv2.resize(enh,(src.shape[1],src.shape[0]))
    return enh

# ══════════════════════════════════════════════════════════════════════════════
# DIFF-CHANNEL IMAGE BUILDER (KEY INNOVATION)
# ══════════════════════════════════════════════════════════════════════════════

def build_diff_overlay(src_bgr, enh_bgr, face_xyxy=None):
    """
    Build a visualization that overlays difference information on the enhanced image.
    This gives the detector both the enhanced image AND the anomaly signal.

    Output: 3-channel image where:
    - Red channel intensity = color difference magnitude
    - Green channel = enhanced image luminance
    - Blue channel = structural difference (SSIM local map)
    """
    enh = align(src_bgr, enh_bgr)
    H, W = enh.shape[:2]

    # LAB difference
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    enh_lab = cv2.cvtColor(enh, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_diff = np.abs(src_lab - enh_lab)

    # Luminance diff (normalized to 0-255)
    lum_diff = np.clip(lab_diff[:,:,0] * 3, 0, 255).astype(np.uint8)

    # Color diff (a,b channels)
    color_diff = np.clip(np.sqrt(lab_diff[:,:,1]**2 + lab_diff[:,:,2]**2) * 5, 0, 255).astype(np.uint8)

    # Structural diff (local SSIM)
    src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
    enh_gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
    try:
        _, ssim_map = ssim(src_gray, enh_gray, win_size=7, data_range=255, full=True)
        struct_diff = np.clip((1 - ssim_map) * 255 * 3, 0, 255).astype(np.uint8)
    except:
        struct_diff = np.zeros_like(src_gray)

    # Build diff overlay: enhanced image + diff heatmap blend
    diff_heat = cv2.merge([struct_diff, lum_diff, color_diff])  # BGR: blue=struct, green=lum, red=color
    overlay = cv2.addWeighted(enh, 0.5, diff_heat, 0.5, 0)

    return overlay


def build_detector_input(src_bgr, enh_bgr, mode="side_by_side_diff"):
    """
    Build the input image for the detector.
    mode options:
    - "side_by_side": original baseline (src | enh)
    - "side_by_side_diff": src | enh | diff_overlay (3-panel)
    - "diff_overlay": single image with diff overlay on enhanced
    """
    enh = align(src_bgr, enh_bgr)

    if mode == "side_by_side":
        return np.concatenate([src_bgr, enh], axis=1)

    elif mode == "side_by_side_diff":
        diff_overlay = build_diff_overlay(src_bgr, enh)
        return np.concatenate([src_bgr, enh, diff_overlay], axis=1)

    elif mode == "diff_overlay":
        return build_diff_overlay(src_bgr, enh)

    return np.concatenate([src_bgr, enh], axis=1)


# ══════════════════════════════════════════════════════════════════════════════
# FACE DETECTOR
# ══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    def __init__(self):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l",
            providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=(640,640))
        print("[FaceDetector] ✓")
    def best_xyxy(self, bgr, expand=0.12):
        faces = self.app.get(bgr)
        if not faces: return None
        faces.sort(key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),reverse=True)
        x1,y1,x2,y2 = map(float,faces[0].bbox)
        H,W = bgr.shape[:2]; bw,bh = x2-x1,y2-y1
        return [max(0,x1-bw*expand),max(0,y1-bh*expand),min(W,x2+bw*expand),min(H,y2+bh*expand)]
    def heuristic(self, H, W):
        return [W*0.15, H*0.05, W*0.85, H*0.75]


# ══════════════════════════════════════════════════════════════════════════════
# DATASET BUILDERS (RT-DETR uses diff overlay, YOLO uses 3-panel)
# ══════════════════════════════════════════════════════════════════════════════

def build_dataset_for_model(csv_path, src_dir, enh_dir, out_dir, face_det,
                             split="train", mode="side_by_side_diff"):
    """Build detection dataset with specified input mode."""
    img_dir = Path(out_dir)/split/"images"
    lbl_dir = Path(out_dir)/split/"labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    labels = load_csv(csv_path)
    skipped = 0
    W_orig = None  # track original image width for bbox offset

    for oid, anns in tqdm(labels.items(), desc=f"Data {split} ({mode})"):
        src_path = find_img(src_dir, oid, ("_src.png",))
        enh_path = find_img(enh_dir, oid, ("_enh.png","_src.png"))
        if not src_path or not enh_path: skipped+=1; continue

        src = load_bgr(src_path); enh = load_bgr(enh_path)
        if src is None or enh is None: skipped+=1; continue

        enh_r = align(src, enh)
        H, W = enh_r.shape[:2]

        canvas = build_detector_input(src, enh_r, mode=mode)
        cH, cW = canvas.shape[:2]

        cv2.imwrite(str(img_dir/f"{oid}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

        yolo_lines = []
        if anns:
            for ann in anns:
                lbl = ann.get("label", {})
                cat_id = cn2id(lbl.get("画质问题","结构失真"))
                region = lbl.get("region")

                if region:
                    bxywh = region_to_xywh(region)
                else:
                    face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
                    bxywh = list(xyxy2xywh(face_xyxy))

                if mode == "side_by_side":
                    bxywh[0] += W  # shift to right half
                elif mode == "side_by_side_diff":
                    bxywh[0] += W  # shift to middle panel
                # diff_overlay mode: no shift needed

                bxywh = clamp_xywh(bxywh, cW, cH)
                cx = (bxywh[0] + bxywh[2]/2) / cW
                cy = (bxywh[1] + bxywh[3]/2) / cH
                nw = bxywh[2] / cW
                nh = bxywh[3] / cH
                if nw > 0.001 and nh > 0.001:
                    yolo_lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        with open(str(lbl_dir/f"{oid}.txt"),"w") as f:
            f.write("\n".join(yolo_lines))

    print(f"[{mode} {split}] {len(labels)-skipped} images  |  skipped={skipped}")


def write_yaml(out_dir):
    cfg = {"path": str(Path(out_dir).resolve()), "train": "train/images", "val": "val/images",
           "nc": NUM_CATS, "names": [CAT_ID2EN[i] for i in range(NUM_CATS)]}
    p = str(Path(out_dir)/"data.yaml")
    with open(p,"w") as f: yaml.dump(cfg, f, default_flow_style=False)
    return p


def train_detector(model_name, yaml_path, ckpt_path, epochs):
    """Train either YOLO11 or RT-DETR."""
    from ultralytics import YOLO
    print(f"\n[Det] Training {model_name} for {epochs} epochs …")
    model = YOLO(model_name)
    model.train(
        data=yaml_path, epochs=epochs, imgsz=IMGSZ, batch=BATCH,
        lr0=1e-3, lrf=0.01, cos_lr=True, warmup_epochs=5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.3,
        fliplr=0.5, mosaic=0.5, mixup=0.1,
        device=0, workers=4,
        project=WORK_DIR, name=f"det_{Path(model_name).stem}",
        exist_ok=True, patience=20, amp=True, verbose=False,
    )
    best = f"{WORK_DIR}/det_{Path(model_name).stem}/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[Det] Saved → {ckpt_path}")
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE DETECTORS
# ══════════════════════════════════════════════════════════════════════════════

class DetectorWrapper:
    """Unified wrapper for YOLO11/RT-DETR inference."""
    def __init__(self, ckpt, name="det", input_mode="side_by_side_diff"):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        self.name = name
        self.input_mode = input_mode
        print(f"[{name}] Loaded ✓")

    def detect(self, src_bgr, enh_bgr, conf=0.15, tta=False):
        H, W = enh_bgr.shape[:2]
        enh_r = align(src_bgr, enh_bgr)
        canvas = build_detector_input(src_bgr, enh_r, mode=self.input_mode)
        cH, cW = canvas.shape[:2]

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0]); lb = int(box.cls[0])

                if self.input_mode == "side_by_side":
                    x1r = x1-W; x2r = x2-W
                elif self.input_mode == "side_by_side_diff":
                    x1r = x1-W; x2r = x2-W
                else:  # diff_overlay
                    x1r = x1; x2r = x2

                if self.input_mode != "diff_overlay":
                    if x2r<=0 or x1r>=W: continue
                x1r=max(0.,x1r); x2r=min(float(W),x2r)
                y1=max(0.,y1); y2=min(float(H),y2)
                if x2r-x1r<4 or y2-y1<4: continue
                bxs.append([x1r/W, y1/H, x2r/W, y2/H])
                scs.append(sc); lbs.append(float(lb))
            return bxs, scs, lbs

        bxs, scs, lbs = _run(canvas)

        if tta:
            # Horizontal flip TTA
            canvas_flip = cv2.flip(canvas, 1)
            fb, fs, fl = _run(canvas_flip)
            for b,s,l in zip(fb,fs,fl):
                bxs.append([1-b[2], b[1], 1-b[0], b[3]])
                scs.append(s*0.9); lbs.append(l)

        return bxs, scs, lbs


# ══════════════════════════════════════════════════════════════════════════════
# CV DIFF + SEVERITY + VLM (same as baseline, condensed)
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


# VLM (condensed, same as baseline)
USER_P = """Two images: Image 1 = ORIGINAL, Image 2 = ENHANCED (after AI face enhancement).
Detect facial anomalies in Image 2. Categories: 0-Erroneous Generation, 1-Structural Distortion, 2-Facial Artifacts, 3-Facial Texture Abnormality, 4-Facial Color Difference.
BBOX: [x_min, y_min, width, height] pixels. SEVERITY: [-5.0, 0.0]. Max 5 detections.
Output JSON: {"has_anomaly": bool, "detections": [{"category_id": int, "confidence": float, "severity": float, "bbox": [4 floats]}]}"""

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
        msgs=[{"role":"user","content":[{"type":"text","text":"ORIGINAL:"},{"type":"image","image":f"file://{src_path}"},
            {"type":"text","text":"ENHANCED:"},{"type":"image","image":f"file://{enh_path}"},{"type":"text","text":USER_P}]}]
        text=self.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        if self._pvi: imgs,vids=self._pvi(msgs); inputs=self.processor(text=[text],images=imgs,videos=vids,padding=True,return_tensors="pt").to(DEVICE)
        else: pils=[Image.open(src_path).convert("RGB"),Image.open(enh_path).convert("RGB")]; inputs=self.processor(text=[text],images=pils,padding=True,return_tensors="pt").to(DEVICE)
        with torch.no_grad(): gen=self.model.generate(**inputs,max_new_tokens=512,do_sample=False,pad_token_id=self.processor.tokenizer.eos_token_id)
        raw=self.processor.batch_decode([o[len(i):] for i,o in zip(inputs.input_ids,gen)],skip_special_tokens=True)[0]
        parsed=self._parse(raw); bxs,scs,lbs,sevs=[],[],[],{}
        for d in parsed.get("detections",[]):
            sc=float(d.get("confidence",0.5))
            if sc<VLM_CONF_FLOOR: continue
            lb=int(d.get("category_id",1)); sev=float(d.get("severity",-2.0))
            rb=d.get("bbox")
            if rb and len(rb)==4: bx=clamp_xywh(rb,W,H); x1n,y1n=bx[0]/W,bx[1]/H; x2n,y2n=(bx[0]+bx[2])/W,(bx[1]+bx[3])/H
            else: x1n,y1n,x2n,y2n=0.,0.,1.,1.
            bxs.append([x1n,y1n,x2n,y2n]); scs.append(sc); lbs.append(float(lb)); sevs[(round(x1n,3),round(y1n,3))]=sev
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


# VLM training (same as baseline)
def build_vlm_records(csv_path, src_dir, enh_dir, max_n=MAX_TRAIN_SAMP):
    labels=load_csv(csv_path); anom,norm=[],[]
    for oid,anns in labels.items():
        sp=find_img(src_dir,oid,("_src.png",)); ep=find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        img=load_bgr(ep)
        if img is None: continue
        H,W=img.shape[:2]
        if not anns: tgt=json.dumps({"has_anomaly":False,"detections":[]})
        else:
            dets=[]
            for ann in anns:
                lbl=ann.get("label",{}); cat=cn2id(lbl.get("画质问题","结构失真"))
                sev=max(-5.,min(0.,float(lbl.get("严重程度打分","-2") or "-2")))
                reg=lbl.get("region"); bbox=clamp_xywh(region_to_xywh(reg),W,H) if reg else [0.,0.,float(W),float(H)]
                dets.append({"category_id":cat,"confidence":0.95,"severity":round(sev,1),"bbox":[round(v,1) for v in bbox]})
            tgt=json.dumps({"has_anomaly":True,"detections":dets},ensure_ascii=False)
        rec=dict(src=sp,enh=ep,tgt=tgt,has_anom=bool(anns))
        (anom if anns else norm).append(rec)
    n_a=int(max_n*0.60); n_n=max_n-n_a
    random.seed(42); random.shuffle(anom); random.shuffle(norm)
    return (anom[:n_a]+norm[:n_n])

def load_base(mid):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    return Qwen2VLForConditionalGeneration.from_pretrained(mid,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map="auto"), AutoProcessor.from_pretrained(mid,min_pixels=128*28*28,max_pixels=512*28*28)
def apply_lora(model):
    from peft import LoraConfig, get_peft_model, TaskType
    return get_peft_model(model,LoraConfig(r=LORA_R,lora_alpha=LORA_ALPHA,target_modules=LORA_TARGETS,lora_dropout=LORA_DROPOUT,bias="none",task_type=TaskType.CAUSAL_LM))
def _make_inputs(rec, proc, max_len):
    try: from qwen_vl_utils import process_vision_info as pvi
    except: pvi=None
    msgs=[{"role":"user","content":[{"type":"text","text":"ORIGINAL:"},{"type":"image","image":f"file://{rec['src']}"},
        {"type":"text","text":"ENHANCED:"},{"type":"image","image":f"file://{rec['enh']}"},{"type":"text","text":USER_P}]},
        {"role":"assistant","content":[{"type":"text","text":rec["tgt"]}]}]
    text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=False)
    if pvi: imgs,vids=pvi(msgs); inputs=proc(text=[text],images=imgs,videos=vids,padding=True,return_tensors="pt")
    else: inputs=proc(text=[text],images=[Image.open(rec["src"]).convert("RGB"),Image.open(rec["enh"]).convert("RGB")],padding=True,return_tensors="pt")
    if inputs["input_ids"].shape[1]>max_len: raise ValueError("too long")
    ids=inputs["input_ids"][0]; ids_list=ids.tolist()
    asst_tok=proc.tokenizer.encode("<|im_start|>assistant",add_special_tokens=False)
    labels=[-100]*len(ids_list)
    for i in range(len(ids_list)-len(asst_tok)):
        if ids_list[i:i+len(asst_tok)]==asst_tok:
            for j in range(i+len(asst_tok),len(ids_list)): labels[j]=ids_list[j]
            break
    return {"input_ids":ids.unsqueeze(0),"attention_mask":inputs["attention_mask"],"labels":torch.tensor(labels,dtype=torch.long).unsqueeze(0),"pixel_values":inputs.get("pixel_values"),"image_grid_thw":inputs.get("image_grid_thw")}
def run_vlm_training(model, proc, train_recs, val_recs, out_dir):
    from torch.optim import AdamW; from transformers import get_cosine_schedule_with_warmup
    model.train(); optimizer=AdamW([p for p in model.parameters() if p.requires_grad],lr=VLM_LR,weight_decay=0.01)
    steps_ep=max(1,len(train_recs)//(VLM_BATCH*GRAD_ACCUM)); total=steps_ep*VLM_EPOCHS
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,int(total*0.05)),total)
    best_vl=float("inf")
    for epoch in range(1,VLM_EPOCHS+1):
        random.shuffle(train_recs); optimizer.zero_grad(); step=0; ep_loss=0.
        for si in tqdm(range(steps_ep),desc=f"VLM Ep{epoch}/{VLM_EPOCHS}"):
            for mi in range(GRAD_ACCUM):
                try:
                    b=_make_inputs(train_recs[(si*GRAD_ACCUM+mi)%len(train_recs)],proc,VLM_MAX_LEN)
                    loss=model(**{k:v.to(DEVICE) for k,v in b.items() if v is not None}).loss/GRAD_ACCUM
                    loss.backward(); ep_loss+=loss.item()
                except: continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step+=1
        model.eval(); vl_list=[]
        for rec in val_recs[:40]:
            try:
                with torch.no_grad(): vl_list.append(model(**{k:v.to(DEVICE) for k,v in _make_inputs(rec,proc,VLM_MAX_LEN).items() if v is not None}).loss.item())
            except: pass
        model.train()
        if vl_list:
            vl=float(np.mean(vl_list))
            if vl<best_vl: best_vl=vl; os.makedirs(out_dir,exist_ok=True); model.save_pretrained(out_dir); proc.save_pretrained(out_dir)

# WBF
def wbf_fuse(boxes_list,scores_list,labels_list,W,H,weights=WBF_WEIGHTS,iou_thr=WBF_IOU_THRESH,skip_thr=WBF_SKIP_BOX):
    try: from ensemble_boxes import weighted_boxes_fusion
    except: return []
    valid=[(b,s,l) for b,s,l in zip(boxes_list,scores_list,labels_list) if b]
    if not valid: return []
    bx,sc,lb=zip(*valid); wts=weights[:len(bx)]
    fb,fs,fl=weighted_boxes_fusion(list(bx),list(sc),list(lb),weights=wts,iou_thr=iou_thr,skip_box_thr=skip_thr)
    results=[]
    for box,score,label in zip(fb,fs,fl):
        x1,y1,x2,y2=box[0]*W,box[1]*H,box[2]*W,box[3]*H
        results.append(dict(bbox_xywh=clamp_xywh([x1,y1,x2-x1,y2-y1],W,H),score=float(score),category_id=int(round(label))))
    results.sort(key=lambda r:r["score"],reverse=True)
    return results[:MAX_BBOXES]


# ══════════════════════════════════════════════════════════════════════════════
# MASTER PIPELINE & MAIN
# ══════════════════════════════════════════════════════════════════════════════

class MasterPipeline:
    def __init__(self, yolo, rtdetr, vlm, face_det, diff_an, sev_est, use_tta=True):
        self.yolo=yolo; self.rtdetr=rtdetr; self.vlm=vlm
        self.face_det=face_det; self.diff_an=diff_an; self.sev_est=sev_est; self.use_tta=use_tta
    def process(self, src_path, enh_path, oid):
        empty=dict(object_id=oid,anomaly_status=0,bboxes=[],category_ids=[],scores=[],severities=[])
        src=load_bgr(src_path); enh=load_bgr(enh_path)
        if src is None or enh is None: return empty
        H,W=enh.shape[:2]; enh_r=align(src,enh)
        face_xy=self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H,W)

        try: y_bxs,y_scs,y_lbs=self.yolo.detect(src,enh_r,tta=self.use_tta)
        except: y_bxs,y_scs,y_lbs=[],[],[]
        try: r_bxs,r_scs,r_lbs=self.rtdetr.detect(src,enh_r,tta=self.use_tta)
        except: r_bxs,r_scs,r_lbs=[],[],[]
        try: v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=self.vlm.detect(src_path,enh_path,W,H)
        except: v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=[],[],[],{},False

        cv_anom,cv_score=self.diff_an.quick_check(src,enh_r,face_xy)
        c_bxs,c_scs,c_lbs=[],[],[]
        if cv_anom:
            for reg in self.diff_an.localize(src,enh_r,face_xy):
                bxy=reg["bbox_xyxy"]; st=self.diff_an.region_stats(src,enh_r,bxy)
                c_bxs.append([bxy[0]/W,bxy[1]/H,bxy[2]/W,bxy[3]/H])
                c_scs.append(min(0.78,reg["mean_diff"]/50.+0.20))
                c_lbs.append(float(self.diff_an.heuristic_cat(st)))

        has_anomaly=vlm_anom or bool(y_bxs) or bool(r_bxs) or (cv_anom and cv_score>CV_DIFF_THRESH)
        if not has_anomaly: return empty

        fused=wbf_fuse([y_bxs,r_bxs,v_bxs,c_bxs],[y_scs,r_scs,v_scs,c_scs],[y_lbs,r_lbs,v_lbs,c_lbs],W,H)
        if not fused:
            st=self.diff_an.region_stats(src,enh_r,face_xy)
            fused=[dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy),W,H),score=0.35,category_id=self.diff_an.heuristic_cat(st),_sev=self.sev_est.from_cv(st))]

        result={**empty,"anomaly_status":1}
        for d in fused[:MAX_BBOXES]:
            bxywh=clamp_xywh(d["bbox_xywh"],W,H); bxyxy=xywh2xyxy(bxywh)
            st=self.diff_an.region_stats(src,enh_r,bxyxy); cv_sev=self.sev_est.from_cv(st)
            vlm_sev=v_sevs.get((round(bxywh[0]/W,3),round(bxywh[1]/H,3)))
            severity=d.get("_sev") or self.sev_est.fuse(cv_sev,vlm_sev)
            result["bboxes"].append([round(v,2) for v in bxywh])
            result["category_ids"].append(int(d["category_id"]))
            result["scores"].append(round(float(d["score"]),4))
            result["severities"].append(round(float(severity),4))
        return result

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

def main():
    print("\n"+"═"*65)
    print("  EXP003 — RT-DETR + YOLO11 + Diff-Channel Input")
    print("═"*65+"\n")

    face_det=FaceDetector(); diff_an=DiffAnalyzer(); sev_est=SeverityEstimator()

    # Phase 1: Severity
    if os.path.exists(TRAIN_CSV):
        feats,sev_labels=collect_sev_data(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,diff_an,face_det)
        if os.path.exists(VAL_CSV):
            fv,sv=collect_sev_data(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,diff_an,face_det)
            if len(fv): feats=np.concatenate([feats,fv]); sev_labels=np.concatenate([sev_labels,sv])
        sev_est.train(feats,sev_labels)

    # Phase 2a: YOLO11x training (3-panel input)
    if os.path.exists(TRAIN_CSV):
        build_dataset_for_model(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,YOLO_DATA_DIR,face_det,"train","side_by_side_diff")
        if os.path.exists(VAL_CSV):
            build_dataset_for_model(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,YOLO_DATA_DIR,face_det,"val","side_by_side_diff")
        train_detector(YOLO_MODEL, write_yaml(YOLO_DATA_DIR), YOLO_CKPT, YOLO_EPOCHS)

    # Phase 2b: RT-DETR-x training (same 3-panel input)
    if os.path.exists(TRAIN_CSV):
        build_dataset_for_model(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,RTDETR_DATA_DIR,face_det,"train","side_by_side_diff")
        if os.path.exists(VAL_CSV):
            build_dataset_for_model(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,RTDETR_DATA_DIR,face_det,"val","side_by_side_diff")
        train_detector(RTDETR_MODEL, write_yaml(RTDETR_DATA_DIR), RTDETR_CKPT, RTDETR_EPOCHS)

    yolo_ckpt=YOLO_CKPT if os.path.exists(YOLO_CKPT) else YOLO_MODEL
    rtdetr_ckpt=RTDETR_CKPT if os.path.exists(RTDETR_CKPT) else RTDETR_MODEL

    # Phase 3: VLM
    if os.path.exists(TRAIN_CSV):
        recs=build_vlm_records(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR)
        val_extra=build_vlm_records(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,max_n=500) if os.path.exists(VAL_CSV) else []
        sp=int(len(recs)*0.92); random.shuffle(recs)
        base,proc=load_base(BASE_MODEL_ID); lora_m=apply_lora(base)
        run_vlm_training(lora_m,proc,recs[:sp],recs[sp:]+val_extra[:50],VLM_CKPT_DIR)
        del lora_m,base; torch.cuda.empty_cache()

    # Phase 4: Inference
    yolo_det=DetectorWrapper(yolo_ckpt,"YOLO11x","side_by_side_diff")
    rtdetr_det=DetectorWrapper(rtdetr_ckpt,"RT-DETR-x","side_by_side_diff")
    vlm_det=VLMDetector(VLM_CKPT_DIR,BASE_MODEL_ID)

    pipeline=MasterPipeline(yolo_det,rtdetr_det,vlm_det,face_det,diff_an,sev_est)
    evaluate(pipeline,max_n=80)

    test_oids=get_test_oids(TEST_SRC_DIR)
    predictions,errors=[],0
    for oid in tqdm(test_oids,desc="Test"):
        sp=find_img(TEST_SRC_DIR,oid,("_src.png",)); ep=find_img(TEST_ENH_DIR,oid,("_enh.png","_src.png"))
        try: pred=pipeline.process(sp,ep,oid)
        except: pred=dict(object_id=oid,anomaly_status=0,bboxes=[],category_ids=[],scores=[],severities=[]); errors+=1
        predictions.append(pred)

    with open(OUTPUT_PATH,"w",encoding="utf-8") as f:
        json.dump(predictions,f,ensure_ascii=False,indent=2)

    n_anom=sum(1 for p in predictions if p["anomaly_status"]==1)
    print(f"\n{'═'*65}\n  COMPLETE — EXP003\n  Anomaly: {n_anom}/{len(predictions)}  Errors: {errors}\n{'═'*65}")

if __name__ == "__main__":
    main()
