# 🎯 Visual Recognition Projects

Two end-to-end object detection projects built with YOLO models for a Visual Recognition course.

### 👥 Team Members
- [Ahmed Agamy](https://www.linkedin.com/in/ahmed-agamy-93138b256/)
- [Adham Moatez](https://www.linkedin.com/in/adham-moatez-470160256/)
- [Ahmed Mourad](https://www.linkedin.com/in/ahmadmourad/)
- [Marwan Tarek](https://www.linkedin.com/in/marwan-tarek-4637a419b/)

---

## 🌊 Project 1 — Deep Sea Creature Detection with YOLO11

### Overview
Fine-tuned a **YOLO11 Nano** model to detect 7 underwater species in real-time from aquarium footage. The model handles challenging underwater conditions including glass reflections, variable lighting, and varying object densities.

### Dataset
- **Source:** [Aquarium Combined](https://universe.roboflow.com/brad-dwyer/aquarium-combined) (Roboflow)
- **Size:** 600+ images
- **Classes:** `fish`, `jellyfish`, `penguin`, `puffin`, `shark`, `starfish`, `stingray`

### Challenges
- Glass reflections distorting visual features
- Dark and bright lighting zones within the same frame
- Fish appearing at varying distances from the camera
- Scenes ranging from a single fish to entire schools

### Model & Training
| Parameter | Value |
|-----------|-------|
| Base Model | `yolo11n.pt` (YOLO11 Nano) |
| Epochs | 50 |
| Image Size | 640px |
| Confidence Threshold | 0.25 |

### Pipeline
1. Download dataset from Roboflow in YOLO11 format
2. Fine-tune `yolo11n.pt` on the 7-class aquarium dataset
3. Evaluate with mAP50-95, Precision, Recall, and confusion matrix
4. Run inference on test images with bounding box visualization
5. Process real-time underwater video streams with frame-by-frame detection

### Results
- Full validation metrics (mAP50-95, Precision, Recall) per class
- Confusion matrix analysis
- Real-time inference on 3 underwater video streams

---

## ⚽ Project 2 — Football Player Detection with YOLOv8

### Overview
Built a complete pipeline to detect **players, goalkeepers, referees, and the ball** in football footage using YOLOv8s. The main challenge was severe class imbalance — the ball was ~23x rarer than players in the dataset — addressed through targeted augmentation and loss tuning.

### Dataset
- **Source:** [Football Players Detection v17](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) (Roboflow)
- **Classes:** `ball`, `goalkeeper`, `player`, `referee`
- **Class Distribution:** `player` ~7,427 instances vs `ball` ~327 instances

### Challenges
- Extreme class imbalance (ball is tiny and rare)
- Small object detection at broadcast resolution
- Distinguishing referees from players under similar lighting

### Model & Training
| Parameter | Value | Reason |
|-----------|-------|--------|
| Base Model | `yolov8s.pt` (11M params) | Better feature extraction than nano |
| Image Size | 1280px | More pixels per small object (ball) |
| Batch Size | 8 | Required to fit 1280px in 16GB VRAM |
| Optimizer | AdamW | Smoother convergence for fine-tuning |
| LR Schedule | Cosine decay | Avoids sharp loss spikes |
| `copy_paste` | 0.5 | Synthesizes extra ball/goalkeeper instances |
| `mosaic` | 1.0 | Combines 4 images — boosts small-object recall |
| `mixup` | 0.2 | Improves generalization |
| `box` loss | 10.0 | Forces tighter localization of small objects |
| `cls` loss | 1.5 | More gradient for minority classes |
| Patience | 20 | Early stopping |

### Pipeline
1. Analyze class distribution (pie chart across train/valid/test splits)
2. Load pre-trained `yolov8s.pt`
3. Fine-tune with augmentation and loss tuning for class imbalance
4. Visualize training curves (box loss, class loss, DFL loss, mAP)
5. Evaluate on validation set with per-class metrics
6. Run batch inference on test images
7. Visualize predictions with per-class color-coded bounding boxes

### Results
| Metric | Baseline (yolov8n) | Fine-tuned (yolov8s) | Improvement |
|--------|-------------------|----------------------|-------------|
| Overall mAP50 | 0.729 | **0.891** | +22% |
| Ball mAP50 | 0.212 | **0.657** | +210% |

### Bounding Box Color Coding
| Class | Color |
|-------|-------|
| Ball | 🔴 Red |
| Goalkeeper | ⚫ Black |
| Player | 🔵 Blue |
| Referee | 🟤 Brown |

---

## 🛠️ Requirements

```bash
pip install ultralytics roboflow
```

**Hardware:** Both notebooks were developed and trained on a **Kaggle T4 GPU** (16 GB VRAM).

---

## 📁 Project Structure

```
├── deep_sea_Visual_finalproject.ipynb   # Deep sea creature detection
├── FootBall_Yolo_Detection_Documented.ipynb  # Football player detection
└── README.md
```
