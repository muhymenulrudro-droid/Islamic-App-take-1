# Requirement 3: Algorithm Explanation — Step-by-Step

This document explains the two chosen algorithms — **ResNet18** and **MobileNetV2** — in detail, with step-by-step descriptions suitable for presentation slides.

---

## Algorithm 1: ResNet18 (Deep Residual Network)

### Background
Plain deep CNNs suffer from the **vanishing gradient problem**: as depth increases, gradients approach zero during backpropagation and the network fails to learn. ResNet solves this with **residual (skip) connections**.

---

### Step-by-Step: ResNet18 Architecture

```
INPUT IMAGE (224×224×3)
        │
        ▼
┌─────────────────────────────────────┐
│  Conv1: 7×7, 64 filters, stride=2  │  → 112×112×64
│  BatchNorm + ReLU                   │
│  MaxPool: 3×3, stride=2            │  → 56×56×64
└─────────────────────────────────────┘
        │
        ▼
┌─── Layer 1 (2× Residual Blocks) ───┐
│  [Conv 3×3, 64] → [Conv 3×3, 64]  │
│  + Identity Shortcut               │  → 56×56×64
└─────────────────────────────────────┘
        │
        ▼
┌─── Layer 2 (2× Residual Blocks) ───┐
│  [Conv 3×3, 128] → [Conv 3×3,128] │
│  + Projection Shortcut (1×1 conv)  │  → 28×28×128
└─────────────────────────────────────┘
        │
        ▼
┌─── Layer 3 (2× Residual Blocks) ───┐
│  [Conv 3×3, 256] → [Conv 3×3,256] │
│  + Projection Shortcut             │  → 14×14×256
└─────────────────────────────────────┘
        │
        ▼
┌─── Layer 4 (2× Residual Blocks) ───┐  ← optionally fine-tuned
│  [Conv 3×3, 512] → [Conv 3×3,512] │
│  + Projection Shortcut             │  → 7×7×512
└─────────────────────────────────────┘
        │
        ▼
  Global Average Pool                   → 512-dim vector
        │
        ▼
  [Dropout(0.3)]
        │
        ▼
  Fully Connected: 512 → 7             → Emotion logits
        │
        ▼
  Softmax → Predicted Emotion Label
```

### The Residual Block (Core Idea)

```
   x ──────────────────────────────────┐
   │                                   │  (Identity / Skip)
   ▼                                   │
Conv 3×3 → BatchNorm → ReLU           │
   │                                   │
   ▼                                   │
Conv 3×3 → BatchNorm                  │
   │                                   │
   └────────────────── + ──────────────┘
                        │
                       ReLU
                        │
                    Output F(x) + x
```

**Key equation**: Output = F(x) + x  
- x = input (identity shortcut)  
- F(x) = learned residual (two conv layers)  
- The network only needs to learn the residual F(x) = output - x, which is easier than learning the full mapping

---

### How Transfer Learning is Applied

**Step 1**: Load ResNet18 pre-trained on ImageNet (1.28M images, 1000 classes).

**Step 2**: **Freeze** all backbone parameters (Layers 1–4) — their weights are kept fixed.

**Step 3**: **Replace** the final FC layer: Linear(512 → 1000) → Dropout(0.3) + Linear(512 → 7).

**Step 4**: Train only the new head using the FER-2013 dataset.

**Step 5 (Modified only)**: Unfreeze Layer 4 for partial fine-tuning to adapt to low-resolution face images.

---

## Algorithm 2: MobileNetV2 (Efficient Mobile CNN)

### Background
MobileNetV2 was designed for **mobile and embedded** devices. Its key innovation is the **Inverted Residual Block with Linear Bottleneck**, which achieves near-ResNet accuracy at a fraction of the computational cost.

---

### Key Concepts

#### Depthwise Separable Convolution
Standard convolution on an m × m × c input with k filters:  
→ Cost: m² · k · c · n (n = output channels)

MobileNet factorizes this into:
1. **Depthwise**: Apply 1 filter per input channel → Cost: m² · c · k²
2. **Pointwise (1×1)**: Combine → Cost: m² · c · n

**Total cost reduction**: ~8–9× fewer operations

#### Inverted Residual Block (core building block)

```
   Input (low-dim)
        │
        ▼
   1×1 Conv (Expand: ×6)    ← Pointwise expansion
   BatchNorm + ReLU6
        │
        ▼
   3×3 Depthwise Conv        ← Spatial filtering (per-channel)
   BatchNorm + ReLU6
        │
        ▼
   1×1 Conv (Project)        ← Pointwise projection (no activation!)
   BatchNorm  [LINEAR]
        │
   + ──┘ (shortcut if dims match)
        │
        ▼
   Output (low-dim)
```

**Why "Inverted"?** Standard residuals go wide → narrow → wide. MobileNetV2 goes narrow → wide → narrow (inverted).  
**Why "Linear Bottleneck"?** The final projection has NO ReLU — applying ReLU to low-dimensional features destroys information.

---

### Step-by-Step: MobileNetV2 Architecture

```
INPUT IMAGE (224×224×3)
        │
        ▼
Conv2d 3×3, 32, stride=2             → 112×112×32
ReLU6
        │
        ▼
InvResBlock ×1  (t=1, c=16, s=1)    → 112×112×16
        │
        ▼
InvResBlock ×2  (t=6, c=24, s=2)    → 56×56×24
        │
        ▼
InvResBlock ×3  (t=6, c=32, s=2)    → 28×28×32
        │
        ▼
InvResBlock ×4  (t=6, c=64, s=2)    → 14×14×64
        │
        ▼
InvResBlock ×3  (t=6, c=96, s=1)    → 14×14×96
        │
        ▼
InvResBlock ×3  (t=6, c=160, s=2)   → 7×7×160
        │
        ▼
InvResBlock ×1  (t=6, c=320, s=1)   → 7×7×320  ← optionally fine-tuned
        │
        ▼
Conv2d 1×1, 1280                     → 7×7×1280
ReLU6
        │
        ▼
Global Average Pool                  → 1280-dim vector
        │
        ▼
[Dropout(0.3)]
        │
        ▼
Linear: 1280 → 7                     → Emotion logits
        │
        ▼
Softmax → Predicted Emotion Label
```

t = expansion factor, c = output channels, s = stride

---

### How Transfer Learning is Applied

**Step 1**: Load MobileNetV2 pre-trained on ImageNet.

**Step 2**: **Freeze** all feature layers (`model.features`).

**Step 3**: **Replace** classifier: Linear(1280 → 1000) → Dropout(0.3) + Linear(1280 → 7).

**Step 4**: Train only the new head.

**Step 5 (Modified only)**: Unfreeze the last inverted residual block (`features[-1]`) for partial fine-tuning.

---

## Comparison: ResNet18 vs. MobileNetV2

| Property | ResNet18 | MobileNetV2 |
|---|---|---|
| Parameters | ~11.2M | ~3.4M |
| FLOPs (224×224) | ~1.8 GFLOPs | ~0.3 GFLOPs |
| ImageNet Top-1 | 69.8% | 71.8% |
| Core Block | Residual Block | Inverted Residual |
| Convolutions | Standard | Depthwise Separable |
| Speed (CPU) | Slower | ~5× faster |
| Best for | Accuracy-focused | Speed-constrained (webcam) |

---

## Pipeline Summary

```
Webcam Frame
     │
     ▼
Haar Cascade Face Detection
     │
     ▼
Crop + Resize (224×224) + Normalize
     │
     ▼
ResNet18 or MobileNetV2 (Transfer Learning)
     │
     ▼
Emotion Prediction (7 classes)
     │
     ▼
Lookup Islamic Hadith/Verse for emotion
     │
     ▼
Display on screen
```
