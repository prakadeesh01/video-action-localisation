# 🎬 Spatio-Temporal Action Localisation with VideoMAE + DETR

A deep learning system for **spatio-temporal action localisation in video** - detecting *what action is happening*, *where the actor is* (bounding box), and *when* - using a frozen **VideoMAE** backbone extended with a **DETR-style transformer decoder**.

Trained and evaluated on [JHMDB](http://jhmdb.is.tue.mpg.de/) (21 action classes). The classification backbone was first fine-tuned on HMDB (25 classes), where **VideoMAE achieved 93.08% Top-1 accuracy** in a three-way comparison against TimeSFormer and ViViT.

---

## 🏗️ Architecture

```
Video clip (T frames, 224×224)
        │
        ▼
┌──────────────────────┐
│  VideoMAE Backbone   │  ← frozen, pre-trained on Kinetics-400,
│ (ViT-Base, 16 frames)│    fine-tuned on HMDB for classification
└──────────┬───────────┘
           │ spatiotemporal patch tokens  (B, T_eff × S, 768)
           │ + additive PE(t, s)
           ▼
┌──────────────────────┐
│ DETR Transformer     │  ← 3 decoder layers, 10 learnable action queries
│ Decoder              │
└──────────┬───────────┘
           │
    ┌──────┼──────┐
    ▼      ▼      ▼
 Class   Box    Temporal
 head   tubelet  extent
 (21+1) (cx,cy,  (t_start,
         w,h)    t_end)
```

The decoder attends to all patches across all temporal slices in one pass - no two-stage pipeline, no anchors.

---

## 📊 Results

### Action Classification (VideoMAE on HMDB, 25 classes)

| Model        | Top-1 Acc  | Top-5 Acc  | Macro F1   |
|--------------|------------|------------|------------|
| TimeSFormer  | 87.77%     | 96.81%     | 87.54%     |
| **VideoMAE** | **93.08%** | **98.94%** | **93.16%** |
| ViViT        | 88.83%     | 98.40%     | 88.97%     |

Statistical robustness (VideoMAE, 3 seeds): **Top-1: 90.78% ± 1.40%**

### Spatio-Temporal Localisation (DETR head on JHMDB, 21 classes)

| Metric                | Value  |
|-----------------------|--------|
| Frame-level mAP@0.5   | 0.6667 |
| Video-level mAP@0.5   | 0.8009 |

**Per-class frame-AP (top 5):** brush_hair 0.91 · golf 0.91 · pick 0.91 · pour 0.91 · pullup 0.91  
**Per-class frame-AP (bottom 5):** walk 0.45 · kick_ball 0.27 · throw 0.18 · wave 0.18

---

## 📁 Repository Structure

```
├── configs/
│   ├── base.yaml               # shared training hyperparameters
│   ├── config_utils.py
│   ├── timesformer.yaml
│   ├── videomae.yaml           # ← best classifier config
│   └── vivit.yaml
├── data/
│   ├── hmdb_dataset.py         # HMDB frame-folder loader
│   └── jhmdb_dataset.py        # JHMDB loader with bbox & official splits
├── models/
│   ├── timesformer.py
│   ├── videomae.py
│   ├── vivit.py
│   └── detection/
│       ├── detr_head.py        # DETR-style localisation head
│       └── tublar_utils.py     # tube linking (greedy IoU)
├── training/
│   ├── trainer.py              # unified Trainer class
│   ├── losses.py               # Hungarian matching + set prediction loss
│   ├── lr_scheduler.py
│   ├── optimizer.py
│   └── early_stopping.py
├── evaluation/
│   ├── metrics.py              # Top-1/5, F1, confusion matrix
│   ├── localisation_metrics.py # frame-mAP, video-mAP, IoU
│   └── plots.py                # training curves, t-SNE, attention maps
├── scripts/
│   ├── train_classifier.py
│   ├── evaluate_classifier.py
│   ├── train_localisation.py
│   ├── evaluate_localisation.py
│   ├── run_ablation.py
│   ├── multi_seed_evaluation.py
│   ├── interpretability.py
│   └── download_checkpoints.py
├── outputs/                    # generated figures & metrics JSON
├── checkpoints/                # model weights (see Download section)
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/prakadeesh01/video-action-localisation.git
cd video-action-localisation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare datasets

**HMDB_simp** - one subfolder per class, each containing frame-folder videos:
```
HMDB_simp/
  brush_hair/
    video001/  ← JPG frames (00001.jpg, 00002.jpg, ...)
    video002/
  ...
```

**JHMDB_simp** - official layout:
```
JHMDB_simp/
  JHMDB_video/   ← .avi video files
  joint_positions/  ← .mat bounding-box annotations
  splits/           ← official train/test split .txt files
```

### 3. Download pre-trained checkpoints

```bash
pip install gdown
python scripts/download_checkpoints.py
```

Or download manually from [Google Drive](https://drive.google.com/drive/folders/1Mkc-oGEpYJWppDfeve_cSM9DPu91Hbg-?usp=sharing) into `checkpoints/`.

| File | Description |
|------|-------------|
| `videomae_best.pt` | VideoMAE fine-tuned on HMDB (93.08% Top-1) |
| `detr_best.pt` | DETR localisation head on JHMDB |
| `timesformer_best.pt` | TimeSFormer fine-tuned on HMDB |
| `vivit_best.pt` | ViViT fine-tuned on HMDB |

### 4. Train

```bash
# Fine-tune VideoMAE classifier on HMDB
python scripts/train_classifier.py --config configs/videomae.yaml

# Train DETR localisation head on JHMDB (frozen VideoMAE backbone)
python scripts/train_localisation.py --jhmdb_root JHMDB_simp --epochs 30
```

### 5. Evaluate

```bash
# Classification metrics
python scripts/evaluate_classifier.py \
    --model_name videomae \
    --checkpoint checkpoints/videomae_best.pt \
    --config configs/videomae.yaml

# Localisation metrics (frame-mAP, video-mAP, qualitative strips)
python scripts/evaluate_localisation.py \
    --checkpoint checkpoints/detr_best.pt \
    --jhmdb_root JHMDB_simp
```

### 6. Other experiments

```bash
# Ablation study (temporal sampling, augmentation, LR scheduler)
python scripts/run_ablation.py

# Multi-seed robustness check (3 seeds)
python scripts/multi_seed_evaluation.py

# Attention maps, t-SNE, temporal contribution plots
python scripts/interpretability.py
```

---

## 🔬 Ablation Summary (VideoMAE)

| Factor | Variant | Top-1 |
|--------|---------|-------|
| Temporal sampling | uniform (baseline) | 89.89% |
| | random | 89.89% |
| | dense | 85.64% |
| Data augmentation | none (baseline) | 89.89% |
| | **spatial** | **93.09%** |
| | temporal | 89.89% |
| LR scheduler | cosine (baseline) | 89.89% |
| | step | 88.30% |
| | warmup_cosine | 92.02% |

Spatial augmentation (random flip, crop, brightness) gives the largest gain (+3.2% absolute).

---

## 🌐 Live Demo

Try the model on your own video at the [Hugging Face Spaces demo](https://huggingface.co/spaces/pragi007/video_action_localisation_server).

---

## 📚 References

- Tong et al., *Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training* (VideoMAE), NeurIPS 2022
- Carion et al., *End-to-End Object Detection with Transformers* (DETR), ECCV 2020
- Bertasius et al., *Is Space-Time Attention All You Need for Video Understanding?* (TimeSFormer), ICML 2021
- Arnab et al., *A Video Vision Transformer* (ViViT), ICCV 2021
- Jhuang et al., *Towards Understanding Action Recognition* (JHMDB), ICCV 2013

---

## 📄 License

MIT License - see [LICENSE](LICENSE).
