#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║  MAXIMUM SCORE — Anomaly Detection of Face Enhancement for UGC Images        ║
║  NTIRE CVPR 2026  |  H100 80GB                                               ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  Strategy per metric:                                                         ║
║                                                                               ║
║  S_jug  (F1 binary)   → 3-way ensemble vote: VLM + YOLO + CV                 ║
║                          low threshold → high recall → high F1               ║
║                                                                               ║
║  S_det  (mAP@.5:.95)  → YOLOv8 fine-tuned (precise bbox, high IoU)          ║
║                          + LoRA Qwen2-VL-7B (semantic category)              ║
║                          → fused via Weighted Box Fusion (WBF)               ║
║                          + Test-Time Augmentation (TTA, hflip)               ║
║                                                                               ║
║  S_reg  (MAE sev)     → MLP severity regressor trained on GT labels          ║
║                          + isotonic regression calibration                   ║
║                          + VLM severity fused via learned weights            ║
╠═══════════════════════════════════════════════════════════════════════════════╣
║  Models:                                                                      ║
║    Track A — Qwen2-VL-7B-Instruct  (LoRA r=64, 3 epochs)                    ║
║    Track B — YOLOv8x  (fine-tuned on anomaly bboxes, 50 epochs)              ║
║    Track C — CV Diff  (LAB + SSIM + Laplacian, zero-param)                  ║
║  Fusion  — Weighted Box Fusion (WBF) with score-based weights                ║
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
_pip("ultralytics>=8.2.0")          # YOLOv8
_pip("ensemble-boxes")              # Weighted Box Fusion
_pip("scikit-learn")
_pip("albumentations")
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
YOLO_EPOCHS    = 50
YOLO_IMGSZ     = 640
YOLO_BATCH     = 16

# — Inference —
MAX_BBOXES     = 10
VLM_CONF_FLOOR = 0.20
YOLO_CONF_FLOOR= 0.25
CV_DIFF_THRESH = 6.0
CV_SSIM_THRESH = 0.89

# — WBF weights: [yolo, vlm, cv] —
WBF_WEIGHTS    = [0.45, 0.40, 0.15]
WBF_IOU_THRESH = 0.45
WBF_SKIP_BOX   = 0.10

# — Category —
CAT_CN2ID = {"错误生成模糊人像":0,"结构失真":1,"面部伪影":2,"面部纹理异常":3,"面部色差":4}
CAT_ID2EN = {0:"Erroneous Generation",1:"Structural Distortion",
             2:"Facial Artifacts",3:"Facial Texture Abnormalities",4:"Facial Color Difference"}
NUM_CATS   = 5

# ══════════════════════════════════════════════════════════════════════════════
# SEC 3 — DATA UTILITIES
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
    """Both xywh format"""
    ax1,ay1,ax2,ay2 = xywh2xyxy(a)
    bx1,by1,bx2,by2 = xywh2xyxy(b)
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    union = a[2]*a[3]+b[2]*b[3]-inter
    return inter/union if union>0 else 0.0

# ══════════════════════════════════════════════════════════════════════════════
# SEC 4 — FACE DETECTOR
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
# SEC 5 — CV DIFF ANALYZER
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
            min(st["mean_diff"]/30.,1.),   # extra: sensitive to moderate diffs
            float(st["ssim"]<0.80),         # binary flag
        ],np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# SEC 6 — SEVERITY ESTIMATOR  (MLP + Isotonic Calibration)
# ══════════════════════════════════════════════════════════════════════════════

class SeverityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128,64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64,32), nn.ReLU(),
            nn.Linear(32,1),
        )
    def forward(self,x): return self.net(x).squeeze(-1)  # raw, uncalibrated


class SeverityEstimator:
    def __init__(self):
        self.mlp       = SeverityMLP().to(DEVICE)
        self.iso       = None   # isotonic calibrator
        self.fitted    = False

    def train(self, feats: np.ndarray, labels: np.ndarray):
        if len(feats) < 20:
            print("[SevEst] Too few samples — using heuristic"); return
        X = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
        Y = torch.tensor(labels, dtype=torch.float32).to(DEVICE)
        opt = torch.optim.AdamW(self.mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
        self.mlp.train()
        for ep in range(300):
            opt.zero_grad()
            pred = self.mlp(X)
            # Huber loss — robust to outlier severity scores
            loss = F.huber_loss(pred, Y, delta=1.0)
            loss.backward(); opt.step(); sch.step()
        self.mlp.eval()

        # Isotonic calibration via cross-val predictions
        with torch.no_grad():
            raw = self.mlp(X).cpu().numpy()
        try:
            cv_preds = cross_val_predict(
                IsotonicRegression(out_of_bounds="clip"),
                raw.reshape(-1,1), labels, cv=5
            )
            # fit final isotonic on full data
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


# ══════════════════════════════════════════════════════════════════════════════
# SEC 7 — YOLO DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_yolo_dataset(
    csv_path, src_dir, enh_dir, out_dir,
    face_det: FaceDetector, split="train"
):
    """
    Creates YOLO-format dataset from DIFF images.
    Input to YOLO = concat(src, enh) side-by-side to capture the diff signal.
    Each annotation bbox maps to 1 of 5 anomaly categories.
    """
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

        enh_r = DiffAnalyzer.align(src, enh)
        H, W  = enh_r.shape[:2]

        # Side-by-side concat: left=src, right=enh
        # YOLO sees both images → learns diff patterns
        canvas = np.concatenate([src, enh_r], axis=1)   # (H, 2W, 3)
        cH, cW = canvas.shape[:2]

        # Save image
        img_path = str(img_dir/f"{oid}.jpg")
        cv2.imwrite(img_path, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Write labels — bboxes are on the RIGHT half (enhanced image)
        yolo_lines = []
        if anns:
            for ann in anns:
                lbl = ann.get("label", {})
                cat_cn  = lbl.get("画质问题","结构失真")
                cat_id  = cn2id(cat_cn)
                region  = lbl.get("region")
                if region:
                    bxywh = region_to_xywh(region)
                    # Shift x to right half: x_in_canvas = x_orig + W
                    bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)
                else:
                    face_xyxy = face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
                    bxywh = list(xyxy2xywh(face_xyxy))
                    bxywh[0] += W
                    bxywh = clamp_xywh(bxywh, cW, cH)

                # Convert to YOLO normalized xywh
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
        warmup_epochs=3,
        cos_lr=True,
        # Augmentation
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,      # only hflip (face is symmetric)
        flipud=0.0,
        mosaic=0.5,
        mixup=0.1,
        copy_paste=0.0,
        # Other
        device=0,
        workers=4,
        project=WORK_DIR,
        name="yolo_run",
        exist_ok=True,
        val=True,
        save=True,
        patience=15,
        amp=True,
        verbose=False,
    )
    best = f"{WORK_DIR}/yolo_run/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, ckpt_path)
        print(f"[YOLO] Best checkpoint saved → {ckpt_path}")
    else:
        # Try last
        last = f"{WORK_DIR}/yolo_run/weights/last.pt"
        if os.path.exists(last):
            shutil.copy(last, ckpt_path)
            print(f"[YOLO] Last checkpoint saved → {ckpt_path}")
    return ckpt_path


# ══════════════════════════════════════════════════════════════════════════════
# SEC 8 — VLM PROMPT & DATASET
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


# ══════════════════════════════════════════════════════════════════════════════
# SEC 9 — VLM LORA FINE-TUNING
# ══════════════════════════════════════════════════════════════════════════════

def load_base(model_id):
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    print(f"[VLM] Loading {model_id} …")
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
                except Exception as ex:
                    continue
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(); step+=1

            if step%50==0:
                print(f"  step={step}  loss={ep_loss/max(1,step):.4f}  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}")

        # Validation loss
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
# SEC 10 — WEIGHTED BOX FUSION
# ══════════════════════════════════════════════════════════════════════════════

def wbf_fuse(
    boxes_list:  List[List[List[float]]],   # each: [[x1,y1,x2,y2 normalized],...]
    scores_list: List[List[float]],
    labels_list: List[List[int]],
    W: int, H: int,
    weights=WBF_WEIGHTS,
    iou_thr=WBF_IOU_THRESH,
    skip_thr=WBF_SKIP_BOX,
) -> List[Dict]:
    """
    Run Weighted Box Fusion across multiple detectors.
    Returns list of {bbox_xywh, score, category_id}.
    """
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError:
        # Simple NMS fallback
        return _nms_fallback(boxes_list, scores_list, labels_list, W, H)

    # Filter empty
    valid = [(b,s,l) for b,s,l in zip(boxes_list,scores_list,labels_list) if b]
    if not valid:
        return []
    bx, sc, lb = zip(*valid)
    wts = weights[:len(bx)] if len(bx)<=len(weights) else [1.0]*len(bx)

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        list(bx), list(sc), list(lb),
        weights=wts,
        iou_thr=iou_thr,
        skip_box_thr=skip_thr,
    )

    results = []
    for box, score, label in zip(fused_boxes, fused_scores, fused_labels):
        x1,y1,x2,y2 = box[0]*W, box[1]*H, box[2]*W, box[3]*H
        bxywh = clamp_xywh([x1,y1,x2-x1,y2-y1], W, H)
        results.append(dict(bbox_xywh=bxywh, score=float(score),
                            category_id=int(round(label))))
    results.sort(key=lambda r:r["score"],reverse=True)
    return results[:MAX_BBOXES]


def _nms_fallback(boxes_list, scores_list, labels_list, W, H):
    """Simple greedy NMS if ensemble_boxes not available."""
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
# SEC 11 — INFERENCE MODELS
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    def __init__(self, ckpt):
        from ultralytics import YOLO
        self.model = YOLO(ckpt)
        print(f"[YOLO] Loaded {ckpt} ✓")

    def detect(self, src_bgr, enh_bgr, conf=YOLO_CONF_FLOOR, tta=False):
        """
        Returns (boxes_norm, scores, labels) for WBF.
        boxes_norm: [[x1n,y1n,x2n,y2n], ...]  normalized to enh image size
        """
        H,W = enh_bgr.shape[:2]
        enh_r = DiffAnalyzer.align(src_bgr, enh_bgr)
        canvas = np.concatenate([src_bgr, enh_r], axis=1)  # side-by-side
        cH,cW = canvas.shape[:2]

        def _run(img):
            res = self.model(img, conf=conf, verbose=False)[0]
            bxs, scs, lbs = [], [], []
            for box in res.boxes:
                x1,y1,x2,y2 = box.xyxy[0].cpu().numpy()
                sc = float(box.conf[0]); lb = int(box.cls[0])
                # Boxes are on canvas; shift back to enh coordinates (right half)
                x1r = x1-W; x2r = x2-W
                if x2r<=0 or x1r>=W: continue   # outside enhanced half
                x1r=max(0.,x1r); x2r=min(float(W),x2r)
                y1=max(0.,y1); y2=min(float(H),y2)
                if x2r-x1r<4 or y2-y1<4: continue
                bxs.append([x1r/W, y1/H, x2r/W, y2/H])
                scs.append(sc); lbs.append(float(lb))
            return bxs, scs, lbs

        bxs,scs,lbs = _run(canvas)

        if tta:
            # Horizontal flip TTA
            canvas_flip = cv2.flip(canvas,1)
            fb,fs,fl = _run(canvas_flip)
            # Un-flip x coords
            fb_unflipped = []
            for b in fb:
                x1n,y1n,x2n,y2n = b
                # flip on full canvas width
                fb_unflipped.append([1-x2n, y1n, 1-x1n, y2n])
            # Only keep right-half boxes (x1n > 0.5)
            fb2,fs2,fl2=[],[],[]
            for b,s,l in zip(fb_unflipped,fs,fl):
                if b[2]>0.5 and b[0]>=0.5:
                    # normalize to enh half
                    x1r=(b[0]-0.5)*2; x2r=(b[2]-0.5)*2
                    fb2.append([x1r,b[1],x2r,b[3]]); fs2.append(s*0.9); fl2.append(l)
            bxs+=fb2; scs+=fs2; lbs+=fl2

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
        """Returns (boxes_norm, scores, labels, severities_dict)"""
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


# ══════════════════════════════════════════════════════════════════════════════
# SEC 12 — MASTER INFERENCE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class MasterPipeline:

    def __init__(self, yolo: YOLODetector, vlm: VLMDetector,
                 face_det: FaceDetector, diff_an: DiffAnalyzer,
                 sev_est: SeverityEstimator, use_tta=True):
        self.yolo     = yolo
        self.vlm      = vlm
        self.face_det = face_det
        self.diff_an  = diff_an
        self.sev_est  = sev_est
        self.use_tta  = use_tta

    def process(self, src_path, enh_path, oid):
        empty = dict(object_id=oid, anomaly_status=0,
                     bboxes=[], category_ids=[], scores=[], severities=[])
        src=load_bgr(src_path); enh=load_bgr(enh_path)
        if src is None or enh is None: return empty

        H,W     = enh.shape[:2]
        enh_r   = self.diff_an.align(src, enh)
        face_xy = self.face_det.best_xyxy(enh_r) or self.face_det.heuristic(H,W)

        # ── Track A: YOLO ──────────────────────────────────────────────────
        try:
            y_bxs,y_scs,y_lbs = self.yolo.detect(src,enh_r,tta=self.use_tta)
        except Exception as ex:
            print(f"  [YOLO skip] {ex}"); y_bxs,y_scs,y_lbs=[],[],[]

        # ── Track B: VLM ───────────────────────────────────────────────────
        try:
            v_bxs,v_scs,v_lbs,v_sevs,vlm_anom = self.vlm.detect(src_path,enh_path,W,H)
        except Exception as ex:
            print(f"  [VLM skip] {ex}"); v_bxs,v_scs,v_lbs,v_sevs,vlm_anom=[],[],[],{},False

        # ── Track C: CV ────────────────────────────────────────────────────
        cv_anom,cv_score = self.diff_an.quick_check(src,enh_r,face_xy)
        c_bxs,c_scs,c_lbs = [],[],[]
        if cv_anom:
            regs = self.diff_an.localize(src,enh_r,face_xy,top_k=5)
            for reg in regs:
                bxy=reg["bbox_xyxy"]
                bxywh=xyxy2xywh(bxy)
                st=self.diff_an.region_stats(src,enh_r,bxy)
                cat=self.diff_an.heuristic_cat(st)
                conf=min(0.78,reg["mean_diff"]/50.+0.20)
                c_bxs.append([bxy[0]/W,bxy[1]/H,bxy[2]/W,bxy[3]/H])
                c_scs.append(float(conf)); c_lbs.append(float(cat))

        # ── Anomaly status (high recall) ───────────────────────────────────
        has_anomaly = (
            vlm_anom or
            bool(y_bxs) or
            (cv_anom and cv_score > CV_DIFF_THRESH)
        )
        if not has_anomaly:
            return empty

        # ── WBF Fusion ─────────────────────────────────────────────────────
        fused = wbf_fuse(
            [y_bxs, v_bxs, c_bxs],
            [y_scs, v_scs, c_scs],
            [y_lbs, v_lbs, c_lbs],
            W, H,
        )

        if not fused:
            # No boxes passed WBF threshold → full face fallback
            st  = self.diff_an.region_stats(src,enh_r,face_xy)
            cat = self.diff_an.heuristic_cat(st)
            sev = self.sev_est.from_cv(st)
            fused = [dict(bbox_xywh=clamp_xywh(xyxy2xywh(face_xy),W,H),
                          score=max(0.30,cv_score/50.+0.25), category_id=cat,
                          _sev=sev)]

        # ── Build output ───────────────────────────────────────────────────
        result = {**empty, "anomaly_status":1}
        for d in fused[:MAX_BBOXES]:
            bxywh  = clamp_xywh(d["bbox_xywh"],W,H)
            bxyxy  = xywh2xyxy(bxywh)
            st     = self.diff_an.region_stats(src,enh_r,bxyxy)
            cv_sev = self.sev_est.from_cv(st)

            # Look up VLM severity for this box location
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
# SEC 13 — EVALUATION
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


# ══════════════════════════════════════════════════════════════════════════════
# SEC 14 — SEVERITY TRAINING DATA COLLECTOR
# ══════════════════════════════════════════════════════════════════════════════

def collect_sev_data(csv_path,src_dir,enh_dir,diff_an,face_det,max_n=2000):
    labels=load_csv(csv_path); feats,targets=[],[]
    for oid,anns in tqdm(list(labels.items())[:max_n],desc="SevData"):
        if not anns: continue
        sp=find_img(src_dir,oid,("_src.png",))
        ep=find_img(enh_dir,oid,("_enh.png","_src.png"))
        if not sp or not ep: continue
        src=load_bgr(sp); enh=load_bgr(ep)
        if src is None or enh is None: continue
        enh_r=diff_an.align(src,enh); H,W=enh_r.shape[:2]
        face_xy=face_det.best_xyxy(enh_r) or face_det.heuristic(H,W)
        for ann in anns:
            lbl=ann.get("label",{})
            sev=float(lbl.get("严重程度打分","-2") or "-2")
            reg=lbl.get("region")
            bbox_xyxy=xywh2xyxy(clamp_xywh(region_to_xywh(reg),W,H)) if reg else face_xy
            st=diff_an.region_stats(src,enh_r,bbox_xyxy)
            if not st["valid"]: continue
            feats.append(DiffAnalyzer.features(st))
            targets.append(float(max(-5.,min(0.,sev))))
    if not feats:
        return np.zeros((0,8),np.float32),np.zeros(0,np.float32)
    return np.stack(feats),np.array(targets,np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# SEC 15 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n"+"═"*65)
    print("  MAXIMUM SCORE — NTIRE CVPR 2026  (v3)")
    print("  YOLOv8 + LoRA Qwen2-VL + WBF Ensemble + TTA + Calibration")
    print("═"*65+"\n")

    face_det = FaceDetector()
    diff_an  = DiffAnalyzer()
    sev_est  = SeverityEstimator()

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 — Severity Regressor
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 1: Severity Regressor Training")
    print("─"*50)
    if os.path.exists(TRAIN_CSV):
        feats, sev_labels = collect_sev_data(
            TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,diff_an,face_det,max_n=3000)
        if os.path.exists(VAL_CSV):
            fv,sv=collect_sev_data(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,
                                   diff_an,face_det,max_n=1000)
            if len(fv):
                feats=np.concatenate([feats,fv])
                sev_labels=np.concatenate([sev_labels,sv])
        sev_est.train(feats, sev_labels)

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 2 — YOLO Fine-tuning
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 2: YOLOv8x Fine-tuning")
    print("─"*50)
    if os.path.exists(TRAIN_CSV):
        # Build YOLO datasets
        build_yolo_dataset(TRAIN_CSV,TRAIN_SRC_DIR,TRAIN_ENH_DIR,
                           YOLO_DATA_DIR,face_det,split="train")
        if os.path.exists(VAL_CSV):
            build_yolo_dataset(VAL_CSV,VAL_SRC_DIR,VAL_ENH_DIR,
                               YOLO_DATA_DIR,face_det,split="val")
        else:
            # Copy small portion of train as val
            shutil.copytree(f"{YOLO_DATA_DIR}/train",f"{YOLO_DATA_DIR}/val",
                            dirs_exist_ok=True)
        yaml_path = write_yolo_yaml(YOLO_DATA_DIR)
        train_yolo(yaml_path, YOLO_CKPT)
    else:
        print("[Skip] No train CSV — YOLO will use pretrained weights")
        if not os.path.exists(YOLO_CKPT):
            from ultralytics import YOLO
            YOLO("yolov8x.pt")   # just download
            YOLO_CKPT_USE = "yolov8x.pt"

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
        print("[VLM-Train] Memory freed ✓")

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 4 — Build Inference Pipeline
    # ═══════════════════════════════════════════════════════════════════════
    print("\n"+"─"*50)
    print("PHASE 4: Inference")
    print("─"*50)

    yolo_det = YOLODetector(yolo_ckpt_use)
    vlm_det  = VLMDetector(VLM_CKPT_DIR, BASE_MODEL_ID)
    pipeline = MasterPipeline(yolo_det, vlm_det, face_det, diff_an, sev_est,
                              use_tta=True)

    # Validation check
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

    # Summary
    n_anom = sum(1 for p in predictions if p["anomaly_status"]==1)
    n_box  = sum(len(p["bboxes"]) for p in predictions)
    cat_d  = defaultdict(int)
    for p in predictions:
        for c in p["category_ids"]: cat_d[c]+=1

    print("\n"+"═"*65)
    print("  COMPLETE")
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