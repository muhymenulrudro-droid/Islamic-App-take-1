# Islamic Emotion Recognition App

A real-time facial emotion recognition system that integrates deep learning with Islamic teachings — detecting the user's emotion via webcam and displaying a contextually relevant Hadith or Quranic verse.

---

## Problem

Facial Emotion Recognition (FER) across 7 classes: **angry, disgust, fear, happy, sad, surprise, neutral**, trained on the FER-2013 dataset [Goodfellow et al., 2013].

## Algorithms

| Algorithm | Description |
|---|---|
| **ResNet18** (Baseline) | Transfer learning, frozen backbone, plain CrossEntropy |
| **ResNet18** (Modified) | + Class-balanced loss + Label smoothing + Partial fine-tuning |
| **MobileNetV2** (Baseline) | Transfer learning, frozen backbone, plain CrossEntropy |
| **MobileNetV2** (Modified) | + Class-balanced loss + Label smoothing + Partial fine-tuning |

---

## Prerequisites

- Python 3.8+
- GPU recommended (CUDA) — CPU also supported
- Webcam for real-time inference

---

## Quick Start — Reproduce All Experiments

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the master script (downloads data + trains all 4 variants + generates plots)

```bash
python run_all.py --epochs 10
```

This single command:
1. Downloads and processes the FER-2013 dataset
2. Trains all 4 model variants (ResNet18 baseline/modified, MobileNetV2 baseline/modified)
3. Saves comparison plots to `results/`

#### Quick test (2 epochs):
```bash
python run_all.py --epochs 2
```

---

## Step-by-Step Execution (Manual)

### Step 1: Data Curation
```bash
python data_curation.py
```
Downloads FER-2013, converts CSV to image folders, creates Islamic dataset JSON.

> **Note**: If download fails, manually download `fer2013.csv` from [Kaggle FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) and place it in `data/`, then re-run.

### Step 2: Run Experiments
```bash
python experiment.py --epochs 10
```
Trains all 4 variants and saves results to `results/`.

### Step 3: Real-Time Inference
```bash
python real_time_inference.py
```
Opens webcam, detects face, predicts emotion, displays Islamic reminder. Press `q` to quit.

### Optional: Browser-based Gradio Demo
```bash
python gradio_demo.py
```
Launches a browser-based webcam demo using Gradio. Allow webcam access and the app will display the detected emotion along with a matching Hadith or verse.

---

## Output Artifacts

After running `run_all.py`, the following are generated:

| File | Description |
|---|---|
| `results/metrics.csv` | Per-epoch train loss, train acc, val acc for all 4 variants |
| `results/accuracy_comparison.png` | Validation accuracy curves |
| `results/loss_comparison.png` | Training loss curves |
| `results/final_accuracy_bar.png` | Bar chart of final validation accuracy |
| `data/islamic_dataset.json` | Islamic Hadith/verse dataset (emotion → text) |

---

## Project Structure

```
Islamic App take 1/
├── run_all.py               ← Master script (start here)
├── data_curation.py         ← Step 1: Download & prepare data
├── experiment.py            ← Step 2: Train 4 variants + generate plots
├── model_training.py        ← Model builder and trainer (used by experiment.py)
├── face_preprocessing.py    ← Haar Cascade face detection + preprocessing
├── real_time_inference.py   ← Step 3: Real-time webcam app
├── requirements.txt         ← Python dependencies
├── data/
│   ├── train/               ← FER-2013 training images (by emotion)
│   ├── test/                ← FER-2013 test images (by emotion)
│   └── islamic_dataset.json ← Emotion → Hadith/verse mapping
├── results/                 ← Generated plots and CSV (after running experiments)
└── docs/
    ├── problem_definition.md   ← Req 1: Problem + hardness analysis
    ├── literature_review.md    ← Req 2: Algorithms + academic references
    ├── algorithm_explanation.md← Req 3: ResNet18 & MobileNetV2 step-by-step
    └── modifications.md        ← Req 4: Modifications + reasoning
```

---

## Dataset

**FER-2013** — Goodfellow, I. J., et al. (2013). *Challenges in representation learning.* ICML 2013 Workshop.

Available at: [https://www.kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)

- 35,887 grayscale face images (48×48 pixels)
- 7 emotion classes
- Split: 28,709 train / 7,178 test

---

## References

- He, K., et al. (2016). *Deep residual learning for image recognition.* CVPR 2016.
- Sandler, M., et al. (2018). *MobileNetV2: Inverted residuals and linear bottlenecks.* CVPR 2018.
- Viola, P., & Jones, M. (2001). *Rapid object detection using a boosted cascade of simple features.* CVPR 2001.
- Cui, Y., et al. (2019). *Class-balanced loss based on effective number of samples.* CVPR 2019.
- Szegedy, C., et al. (2016). *Rethinking the inception architecture for computer vision.* CVPR 2016.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| No face detected | Ensure good lighting; face clearly visible |
| Model not found | Run training step first |
| Webcam not working | Check camera permissions; try camera index 1 in `real_time_inference.py` |
| Slow training | Use GPU (CUDA); reduce `--epochs` for testing |
| FER-2013 download fails | Download manually from Kaggle, place in `data/fer2013.csv` |